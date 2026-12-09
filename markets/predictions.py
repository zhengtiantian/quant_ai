"""Checkable predictions from the briefs, and their scores.

A brief may end with predictions, one JSON object per line:

    {"symbol": "8035.T", "date": "2026-10-23", "op": "<=", "threshold": -3, "confidence": 0.7,
     "zh": "东京电子 10/23 收盘跌超 3%", "en": "Tokyo Electron closes down more than 3% on 10/23"}

which reads: the symbol's day change on that trading date (close vs the previous close, in %)
satisfies `op threshold`. op is one of >=, <=, abs>= (a move at least this big either way),
abs<= (a move at most this big). Only symbols the brief was shown are accepted, so each can be
scored from CNBC's daily bars without guessing what a name meant.

A call must be about a session that has not opened yet when the brief is written: a US close
predicted at 14:43 Dublin, with the stock already down 10% at the open, would be half known
and would flatter the score. Such calls are dropped.

Scoring runs after the target exchange has closed on that date. A prediction whose date had no
trading (a holiday) is voided after a few days. The scorecard reports the hit rate and the Brier
score of the stated confidence (0 is perfect, 0.25 is what always saying 50% earns), overall,
by brief kind, and by confidence bucket: a well-calibrated 70% should come true about 70% of
the time. That is the point: without the score, every confident-sounding call reads as right.
"""

import json
import re
import sqlite3
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

from . import global_markets, portfolio as pf, us_calendar
from .config import DB_PATH, connect_db

BARS_URL = "https://ts-api.cnbc.com/harmony/app/bars/{sym}/1D/{start}000000/{end}235959/adjusted/EST5EDT.json"
OPS = (">=", "<=", "abs>=", "abs<=")
ACTIVE_KINDS = ("asia_europe", "us", "outlook", "flash")
SCORE_DELAY = 30 * 60          # seconds after the close before scoring (bars settle)
VOID_AFTER_DAYS = 4
MAX_PER_BRIEF = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY, brief_id INTEGER NOT NULL, kind TEXT NOT NULL, symbol TEXT NOT NULL,
    name TEXT, exchange TEXT NOT NULL, target_date TEXT NOT NULL, op TEXT NOT NULL, threshold REAL NOT NULL,
    confidence REAL, text_zh TEXT, text_en TEXT, status TEXT NOT NULL DEFAULT 'pending',
    actual REAL, scored_at REAL, note TEXT, created_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS idx_pred_status ON predictions(status, target_date);
CREATE INDEX IF NOT EXISTS idx_pred_brief ON predictions(brief_id);
"""


def _conn(path: Optional[Path] = None) -> sqlite3.Connection:
    return connect_db(path, schema_tag="predictions", schema_fn=lambda c: c.executescript(SCHEMA))


# ---------------------------------------------------------------- what may be predicted

US_INDEX_SYMBOLS = {".SPX": "S&P 500", ".IXIC": "Nasdaq Composite", ".DJI": "Dow Jones", ".SOX": "Philadelphia Semiconductor",
                    ".RUT": "Russell 2000", ".VIX": "VIX"}


def universe(us_symbols: Iterable[str] = ()) -> Dict[str, Tuple[str, str]]:
    """symbol -> (name, exchange code) for everything a prediction may name. Korean stocks are
    left out (CNBC has no bars for them); their indices stand in."""
    out = {sym: (name, ex) for sym, name, ex, _ in global_markets.GLOBAL_ITEMS if not sym.startswith(global_markets.NAVER_PREFIX)}
    out.update({s: (n, "US") for s, n in US_INDEX_SYMBOLS.items()})
    out.update({s: (s, "US") for s in us_symbols if re.fullmatch(r"[A-Z][A-Z.\-]{0,9}", s or "")})
    return out


def parse_block(text: str, allowed: Dict[str, Tuple[str, str]], issued: date,
                issued_ts: Optional[float] = None,
                existing_keys: Optional[Iterable[Tuple[str, str]]] = None) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Valid predictions and the reasons others were dropped. issued_ts: when the brief was
    written; a call on a session that had already opened by then is dropped."""
    good, dropped = [], []
    seen_external = {(str(s), str(d)) for s, d in (existing_keys or ())}
    seen_local = set()
    for line in (text or "").splitlines():
        line = line.strip().strip(",")
        if not line.startswith("{"):
            continue
        try:
            p = json.loads(line)
            sym = str(p["symbol"]).strip()
            target = date.fromisoformat(str(p["date"]))
            op = str(p["op"]).strip()
            threshold = float(p["threshold"])
            conf = p.get("confidence")
            conf = None if conf is None else min(1.0, max(0.0, float(conf)))
        except (ValueError, KeyError, TypeError) as e:
            dropped.append(f"unreadable: {line[:80]} ({e})")
            continue
        if sym not in allowed:
            dropped.append(f"{sym}: not a symbol the brief was given")
        elif op not in OPS:
            dropped.append(f"{sym}: unknown op {op!r}")
        elif op.startswith("abs") and threshold < 0:
            dropped.append(f"{sym}: abs threshold must be positive")
        elif op == ">=" and threshold <= -3.0:
            dropped.append(f"{sym}: uninformative reverse threshold {op} {threshold}")
        elif op == "<=" and threshold >= 3.0:
            dropped.append(f"{sym}: uninformative reverse threshold {op} {threshold}")
        elif op == "abs<=" and threshold >= 10.0:
            dropped.append(f"{sym}: uninformative wide abs<= threshold {threshold}")
        elif not (issued <= target <= issued + timedelta(days=10)):
            dropped.append(f"{sym}: date {target} is not within 10 days")
        elif target.weekday() >= 5:
            dropped.append(f"{sym}: {target} is a weekend")
        elif allowed[sym][1] == "US" and not us_calendar.is_trading_day(target):
            dropped.append(f"{sym}: {target} is a US market holiday")
        elif issued_ts is not None and _open_ts(allowed[sym][1], target) <= issued_ts:
            dropped.append(f"{sym}: the {target} session had already opened")
        elif (sym, target.isoformat()) in seen_external:
            dropped.append(f"{sym}: duplicate call for {target} already predicted today")
        elif (sym, target.isoformat(), op) in seen_local:
            dropped.append(f"{sym}: duplicate {op} call for {target} in brief")
        else:
            seen_local.add((sym, target.isoformat(), op))
            name, ex = allowed[sym]
            good.append({"symbol": sym, "name": name, "exchange": ex, "target_date": target.isoformat(), "op": op,
                         "threshold": threshold, "confidence": conf, "text_zh": str(p.get("zh") or "")[:200],
                         "text_en": str(p.get("en") or "")[:200]})
        if len(good) >= MAX_PER_BRIEF:
            break
    return good, dropped


def save(brief_id: int, kind: str, preds: List[Dict[str, Any]], path: Optional[Path] = None) -> None:
    """Replace the brief's predictions (a rewritten brief replaces its calls)."""
    conn = _conn(path)
    try:
        conn.execute("DELETE FROM predictions WHERE brief_id = ?", (brief_id,))
        now = time.time()
        conn.executemany(
            "INSERT INTO predictions(brief_id, kind, symbol, name, exchange, target_date, op, threshold, confidence, "
            "text_zh, text_en, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(brief_id, kind, p["symbol"], p["name"], p["exchange"], p["target_date"], p["op"], p["threshold"],
              p["confidence"], p["text_zh"], p["text_en"], now) for p in preds])
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------- scoring

def _session_ts(exchange: str, target: date, which: str) -> float:
    if exchange == "US":
        tz, hours = ZoneInfo("America/New_York"), ("09:30", f"{us_calendar.close_hour(target):02d}:00")
    else:
        _, _, tzname, o, c = global_markets.EXCHANGES[exchange]
        tz, hours = ZoneInfo(tzname), (o, c)
    h, m = map(int, hours[0 if which == "open" else 1].split(":"))
    return datetime(target.year, target.month, target.day, h, m, tzinfo=tz).timestamp()


def _open_ts(exchange: str, target: date) -> float:
    return _session_ts(exchange, target, "open")


def _close_ts(exchange: str, target: date) -> float:
    return _session_ts(exchange, target, "close")


def void_already_open(path: Optional[Path] = None) -> int:
    """Void pending calls on sessions that had opened before their brief was written (for calls
    stored before parse_block checked it)."""
    conn = _conn(path)
    try:
        rows = [dict(r) for r in conn.execute(
            "SELECT p.id, p.exchange, p.target_date, b.started_at FROM predictions p JOIN briefs b ON b.id = p.brief_id "
            "WHERE p.status = 'pending'")]
        bad = [r["id"] for r in rows if r["started_at"] and _open_ts(r["exchange"], date.fromisoformat(r["target_date"])) <= r["started_at"]]
        conn.executemany("UPDATE predictions SET status = 'void', note = 'session had already opened when the brief was written' "
                         "WHERE id = ?", [(i,) for i in bad])
        conn.commit()
    finally:
        conn.close()
    return len(bad)


def day_change(symbol: str, target: date) -> Optional[float]:
    """Close-to-close change on that date in %, from CNBC daily bars; None if it did not trade."""
    start = (target - timedelta(days=12)).strftime("%Y%m%d")
    end = (target + timedelta(days=1)).strftime("%Y%m%d")
    d = pf._get_json(BARS_URL.format(sym=symbol, start=start, end=end))
    bars = ((d.get("barData") or {}).get("priceBars")) or []
    bars = sorted(bars, key=lambda b: b["tradeTime"])
    key = target.strftime("%Y%m%d")
    for i, b in enumerate(bars):
        if b["tradeTime"].startswith(key) and i > 0:
            prev, close = float(bars[i - 1]["close"]), float(b["close"])
            return (close / prev - 1) * 100 if prev else None
    return None


def holds(op: str, threshold: float, actual: float) -> bool:
    return {">=": actual >= threshold, "<=": actual <= threshold,
            "abs>=": abs(actual) >= threshold, "abs<=": abs(actual) <= threshold}[op]


def score_due(path: Optional[Path] = None, now: Optional[float] = None) -> int:
    now = now or time.time()
    conn = _conn(path)
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM predictions WHERE status = 'pending'")]
    finally:
        conn.close()
    bar_cache: Dict[Tuple[str, date], Optional[float]] = {}
    updates: List[Tuple[str, Optional[float], float, Optional[str], int]] = []
    for p in rows:
        target = date.fromisoformat(p["target_date"])
        if now < _close_ts(p["exchange"], target) + SCORE_DELAY:
            continue
        cache_key = (p["symbol"], target)
        if cache_key in bar_cache:
            actual = bar_cache[cache_key]
        else:
            try:
                actual = day_change(p["symbol"], target)
            except Exception:  # noqa: BLE001 - retried on the next pass
                continue
            bar_cache[cache_key] = actual
        if actual is None:
            if now > _close_ts(p["exchange"], target) + VOID_AFTER_DAYS * 86400:
                status, note = "void", "no trading on that date"
            else:
                continue
        else:
            status, note = ("hit" if holds(p["op"], p["threshold"], actual) else "miss"), None
        updates.append((status, None if actual is None else round(actual, 3), now, note, p["id"]))
    if updates:
        conn = _conn(path)
        try:
            conn.executemany(
                "UPDATE predictions SET status = ?, actual = ?, scored_at = ?, note = ? WHERE id = ?",
                updates,
            )
            conn.commit()
        finally:
            conn.close()
    return len(updates)


# ---------------------------------------------------------------- reading & calibration

def _has_briefs_table(conn: sqlite3.Connection) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'briefs'").fetchone())


def _horizon_bucket(row: Dict[str, Any]) -> Optional[str]:
    bsd = row.get("brief_session_date")
    td = row.get("target_date")
    if not bsd or not td:
        return None
    try:
        diff = (date.fromisoformat(td) - date.fromisoformat(bsd)).days
    except ValueError:
        return None
    if diff <= 0:
        return "T+0"
    if diff == 1:
        return "T+1"
    return "T+2+"


def existing_calls_for_date(session_date: str, path: Optional[Path] = None,
                            exclude_brief_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Active-kind calls already emitted on `session_date` (to avoid cross-brief duplicate calls)."""
    conn = _conn(path)
    try:
        if not _has_briefs_table(conn):
            return []
        marks = ",".join("?" for _ in ACTIVE_KINDS)
        sql = (f"SELECT p.symbol, p.target_date, p.op, p.threshold, p.kind, b.topic "
               f"FROM predictions p JOIN briefs b ON b.id = p.brief_id "
               f"WHERE b.session_date = ? AND p.kind IN ({marks}) AND p.status != 'void'")
        args: List[Any] = [session_date, *ACTIVE_KINDS]
        if exclude_brief_id is not None:
            sql += " AND b.id != ?"
            args.append(int(exclude_brief_id))
        return [dict(r) for r in conn.execute(sql + " ORDER BY p.id ASC", args)]
    finally:
        conn.close()


def calibration_feedback(kind: str, path: Optional[Path] = None, lookback_days: int = 60) -> Optional[str]:
    """Concise historical calibration note (by kind, horizon, and operator) fed back into brief prompts."""
    cutoff = time.time() - lookback_days * 86400
    conn = _conn(path)
    try:
        has_briefs = _has_briefs_table(conn)
        marks = ",".join("?" for _ in ACTIVE_KINDS)
        if has_briefs:
            sql = (f"SELECT p.*, b.session_date AS brief_session_date FROM predictions p "
                   f"LEFT JOIN briefs b ON b.id = p.brief_id "
                   f"WHERE p.kind IN ({marks}) AND p.status IN ('hit', 'miss') AND p.created_at >= ?")
        else:
            sql = (f"SELECT p.*, NULL AS brief_session_date FROM predictions p "
                   f"WHERE p.kind IN ({marks}) AND p.status IN ('hit', 'miss') AND p.created_at >= ?")
        rows = [dict(r) for r in conn.execute(sql, (*ACTIVE_KINDS, cutoff))]
    finally:
        conn.close()
    if len(rows) < 10:
        return None
    ov = _stats(rows)
    lines = [
        f"Last {lookback_days}d overall (active briefs, n={ov['scored']}): "
        f"hit {ov['hit_rate'] * 100:.1f}% vs mean conf {(ov['mean_confidence'] or 0) * 100:.1f}%, "
        f"Brier {(ov['brier'] or 0):.3f}."
    ]
    kind_rows = [r for r in rows if r["kind"] == kind]
    if len(kind_rows) >= 5:
        ks = _stats(kind_rows)
        gap = (ks["hit_rate"] or 0) - (ks["mean_confidence"] or 0)
        warn = " [OVERCONFIDENT]" if gap <= -0.05 else ""
        lines.append(
            f"Current brief kind `{kind}` (n={ks['scored']}): hit {ks['hit_rate'] * 100:.1f}% "
            f"vs mean conf {(ks['mean_confidence'] or 0) * 100:.1f}%, Brier {(ks['brier'] or 0):.3f}{warn}."
        )
        bucket_notes = []
        for lo in (0.5, 0.6, 0.7, 0.8):
            hi = lo + 0.1 + (1e-9 if lo == 0.8 else 0)
            b = [r for r in kind_rows if r["confidence"] is not None and lo <= r["confidence"] < hi]
            if len(b) >= 4:
                bs = _stats(b)
                bgap = (bs["hit_rate"] or 0) - (bs["mean_confidence"] or 0)
                tag = f" (gap {bgap * 100:+.0f}pp)" if bgap <= -0.05 else ""
                bucket_notes.append(f"{int(lo * 100)}-{int(lo * 100 + 10)}%: {bs['hit_rate'] * 100:.0f}% (n={bs['scored']}){tag}")
        if bucket_notes:
            lines.append("  Confidence buckets for this kind: " + "; ".join(bucket_notes))
    hz_parts = []
    for hb in ("T+0", "T+1", "T+2+"):
        hr_rows = [r for r in rows if _horizon_bucket(r) == hb]
        if len(hr_rows) >= 5:
            hs = _stats(hr_rows)
            hgap = (hs["hit_rate"] or 0) - (hs["mean_confidence"] or 0)
            flag = " [OVERCONFIDENT]" if hgap <= -0.05 or (hs["brier"] or 0) >= 0.25 else ""
            hz_parts.append(
                f"{hb}: hit {hs['hit_rate'] * 100:.0f}% vs conf {(hs['mean_confidence'] or 0) * 100:.0f}% "
                f"(Brier {(hs['brier'] or 0):.3f}, n={hs['scored']}){flag}"
            )
    if hz_parts:
        lines.append("By horizon: " + " | ".join(hz_parts))
    op_parts = []
    for op in OPS:
        orows = [r for r in rows if r["op"] == op]
        if len(orows) >= 5:
            os_ = _stats(orows)
            ogap = (os_["hit_rate"] or 0) - (os_["mean_confidence"] or 0)
            flag = " [WEAK]" if ogap <= -0.05 or (os_["brier"] or 0) >= 0.24 else ""
            op_parts.append(
                f"`{op}`: hit {os_['hit_rate'] * 100:.0f}% vs conf {(os_['mean_confidence'] or 0) * 100:.0f}% "
                f"(Brier {(os_['brier'] or 0):.3f}){flag}"
            )
    if op_parts:
        lines.append("By operator: " + " | ".join(op_parts))
    lines.append(
        "Rule: lower stated confidence on historically overconfident slices (especially T+2+, outlook, and `abs<=`), "
        "avoid multi-day calls without a dated catalyst, and prefer directional/informative thresholds."
    )
    return "\n".join(lines)


def for_brief(brief_id: int, path: Optional[Path] = None) -> List[Dict[str, Any]]:
    conn = _conn(path)
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM predictions WHERE brief_id = ? ORDER BY target_date, id", (brief_id,))]
    finally:
        conn.close()


def _stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = [r for r in rows if r["status"] in ("hit", "miss")]
    hits = sum(r["status"] == "hit" for r in scored)
    with_conf = [r for r in scored if r["confidence"] is not None]
    brier = (sum((r["confidence"] - (r["status"] == "hit")) ** 2 for r in with_conf) / len(with_conf)) if with_conf else None
    return {"total": len(rows), "scored": len(scored), "hits": hits, "pending": sum(r["status"] == "pending" for r in rows),
            "hit_rate": hits / len(scored) if scored else None, "brier": brier,
            "mean_confidence": (sum(r["confidence"] for r in with_conf) / len(with_conf)) if with_conf else None}


def scorecard(path: Optional[Path] = None, recent: int = 40, include_legacy: bool = False) -> Dict[str, Any]:
    conn = _conn(path)
    try:
        if _has_briefs_table(conn):
            all_rows = [dict(r) for r in conn.execute(
                "SELECT p.*, b.session_date AS brief_session_date FROM predictions p "
                "LEFT JOIN briefs b ON b.id = p.brief_id ORDER BY p.target_date DESC, p.id DESC"
            )]
        else:
            all_rows = [dict(r) for r in conn.execute("SELECT *, NULL AS brief_session_date FROM predictions ORDER BY target_date DESC, id DESC")]
    finally:
        conn.close()
    legacy_excluded = sum(1 for r in all_rows if r["kind"] not in ACTIVE_KINDS)
    rows = all_rows if include_legacy else [r for r in all_rows if r["kind"] in ACTIVE_KINDS]

    buckets = []
    for lo in (0.5, 0.6, 0.7, 0.8, 0.9):
        b = [r for r in rows if r["confidence"] is not None and lo <= r["confidence"] < lo + 0.1 + (1e-9 if lo == 0.9 else 0)]
        s = _stats(b)
        gap = (s["hit_rate"] - s["mean_confidence"]) if (s["hit_rate"] is not None and s["mean_confidence"] is not None) else None
        buckets.append({
            "range": f"{int(lo * 100)}-{int(lo * 100) + 10}%",
            "scored": s["scored"],
            "hit_rate": s["hit_rate"],
            "mean_confidence": s["mean_confidence"],
            "gap": gap,
        })

    # Deduplicate identical calls across briefs (keep earliest call by id) to measure true independent accuracy.
    dedup_map: Dict[Tuple[str, str, str, float], Dict[str, Any]] = {}
    for r in sorted(rows, key=lambda x: x["id"]):
        dedup_map.setdefault((r["symbol"], r["target_date"], r["op"], r["threshold"]), r)
    deduped_rows = list(dedup_map.values())

    cutoff_30d = time.time() - 30 * 86400
    recent_30d = [r for r in rows if (r.get("scored_at") or r.get("created_at") or 0) >= cutoff_30d]

    by_horizon: Dict[str, Dict[str, Any]] = {}
    for hb in ("T+0", "T+1", "T+2+"):
        hrows = [r for r in rows if _horizon_bucket(r) == hb]
        if hrows:
            by_horizon[hb] = _stats(hrows)

    by_op = {op: _stats([r for r in rows if r["op"] == op]) for op in OPS if any(r["op"] == op for r in rows)}

    return {
        "overall": _stats(rows),
        "deduped_overall": _stats(deduped_rows),
        "rolling_30d": _stats(recent_30d),
        "by_kind": {k: _stats([r for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})},
        "by_horizon": by_horizon,
        "by_op": by_op,
        "calibration": buckets,
        "legacy_excluded": legacy_excluded,
        "recent": rows[:recent],
    }

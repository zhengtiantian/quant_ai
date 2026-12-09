"""Layer 2 of the advice stack: the portfolio risk gate (PROJECT_PLAN Q.12, 2026-10-31).

Signals (layer 1: the earnings pulse, the advisor's tested plans) say whether there is an edge;
execution (layer 3) says at what limit. This layer says whether the portfolio can take the order at
all, and how much of it. Its rules are fixed, not learned: with a few stocks and four reports a
year there is not the data to learn them, and a cap is a choice, not a prediction.

  shares    a sale cannot exceed the whole shares held
  cash      a buy needs the cash for its whole shares, and must leave MIN_CASH_PCT of the portfolio in
            cash (with no cash the dip rules can never act)
  symbol    a buy may not take one stock above MAX_SYMBOL_PCT of the portfolio (holdings + cash);
            a holding above it is trimmed back to it (trim_shares)
  cluster   the same for the semiconductor / memory / storage names together, MAX_CLUSTER_PCT
  falling   no buy while the stock has not stabilised after a >= 2 x ATR drop (in 2023-2026, 47%
            of such drops fell another 1 x ATR within three sessions)
  spacing   a buy sits at least MIN_SPACING_ATR x ATR below the cheapest open lot, EVENT_SPACING_ATR
            when a high-impact event is within 7 days (Q.10), PANIC_SPACING_ATR under market panic

Targets agreed with the user on 2026-10-31: 10% cash, chips / memory below 70%; the single-stock cap
30% (defaults env RISK_MAX_SYMBOL_PCT / RISK_MAX_CLUSTER_PCT / RISK_MIN_CASH_PCT, overridable in UI).
"""

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import DB_PATH, connect_db
from .lot_advisor import SEMI_MEMORY_CLUSTER

MAX_SYMBOL_PCT = float(os.getenv("RISK_MAX_SYMBOL_PCT", "30"))
MAX_CLUSTER_PCT = float(os.getenv("RISK_MAX_CLUSTER_PCT", "70"))
MIN_CASH_PCT = float(os.getenv("RISK_MIN_CASH_PCT", "10"))
DEFAULT_BUDGET_PCT = float(os.getenv("RISK_BUDGET_PCT", "5"))
MIN_SPACING_ATR, EVENT_SPACING_ATR, PANIC_SPACING_ATR = 1.5, 2.0, 3.0

SETTINGS_KEY = "risk_settings"
_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.\-/]{0,9}$")


def default_settings() -> Dict[str, Any]:
    return {
        "max_symbol_pct": MAX_SYMBOL_PCT,
        "max_cluster_pct": MAX_CLUSTER_PCT,
        "min_cash_pct": MIN_CASH_PCT,
        "budget_pct": float(os.getenv("RISK_BUDGET_PCT", str(DEFAULT_BUDGET_PCT))),
        "cluster_symbols": sorted(SEMI_MEMORY_CLUSTER),
    }


def _normalize_settings(raw: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cur = dict(base or default_settings())
    if "max_symbol_pct" in raw and raw["max_symbol_pct"] is not None:
        v = round(float(raw["max_symbol_pct"]), 1)
        if not 5.0 <= v <= 100.0:
            raise ValueError("max_symbol_pct must be between 5 and 100")
        cur["max_symbol_pct"] = v
    if "max_cluster_pct" in raw and raw["max_cluster_pct"] is not None:
        v = round(float(raw["max_cluster_pct"]), 1)
        if not 10.0 <= v <= 100.0:
            raise ValueError("max_cluster_pct must be between 10 and 100")
        cur["max_cluster_pct"] = v
    if "min_cash_pct" in raw and raw["min_cash_pct"] is not None:
        v = round(float(raw["min_cash_pct"]), 1)
        if not 0.0 <= v <= 80.0:
            raise ValueError("min_cash_pct must be between 0 and 80")
        cur["min_cash_pct"] = v
    if "budget_pct" in raw and raw["budget_pct"] is not None:
        v = round(float(raw["budget_pct"]), 1)
        if not 0.5 <= v <= 30.0:
            raise ValueError("budget_pct must be between 0.5 and 30")
        cur["budget_pct"] = v
    if "cluster_symbols" in raw and raw["cluster_symbols"] is not None:
        items = raw["cluster_symbols"]
        if isinstance(items, str):
            items = [x.strip() for x in items.split(",") if x.strip()]
        if not isinstance(items, list):
            raise ValueError("cluster_symbols must be a list of ticker symbols")
        norm: List[str] = []
        seen = set()
        for item in items:
            sym = re.sub(r"\s+", "", str(item or "")).upper()
            if not sym:
                continue
            if not _SYMBOL_RE.match(sym):
                raise ValueError(f"Invalid cluster ticker: {sym!r}")
            if sym not in seen:
                seen.add(sym)
                norm.append(sym)
        cur["cluster_symbols"] = sorted(norm)
    return cur


def get_settings(path: Optional[Path] = None) -> Dict[str, Any]:
    db_path = Path(path) if path is not None else DB_PATH
    if str(db_path) != ":memory:" and not db_path.exists():
        return default_settings()
    conn = connect_db(
        path,
        schema_tag="meta",
        schema_fn=lambda c: c.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"),
    )
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (SETTINGS_KEY,)).fetchone()
    finally:
        conn.close()
    if not row or not row["value"]:
        return default_settings()
    try:
        parsed = json.loads(row["value"])
        if isinstance(parsed, dict):
            return _normalize_settings(parsed, default_settings())
    except (ValueError, TypeError):
        pass
    return default_settings()


def set_settings(updates: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    if not isinstance(updates, dict):
        raise ValueError("settings payload must be an object")
    cur = get_settings(path)
    merged = _normalize_settings(updates, cur)
    conn = connect_db(
        path,
        immediate=True,
        schema_tag="meta",
        schema_fn=lambda c: c.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"),
    )
    try:
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (SETTINGS_KEY, json.dumps(merged)))
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
    return merged


def exposure(state: Dict[str, Any], settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Market values by symbol, the portfolio total (holdings + cash) and the cluster's share."""
    s = settings or default_settings()
    cluster_set = set(s.get("cluster_symbols") if s.get("cluster_symbols") is not None else SEMI_MEMORY_CLUSTER)
    max_sym = float(s.get("max_symbol_pct", MAX_SYMBOL_PCT))
    max_cls = float(s.get("max_cluster_pct", MAX_CLUSTER_PCT))
    min_cash = float(s.get("min_cash_pct", MIN_CASH_PCT))

    mv = {h["symbol"]: float(h.get("market_value") or 0.0) for h in state.get("holdings") or []}
    cash = float(state.get("cash") or 0.0)
    total = sum(mv.values()) + cash
    cluster = sum(v for sym, v in mv.items() if sym in cluster_set)
    pct = lambda v: round(v / total * 100, 1) if total > 0 else 0.0
    return {
        "mv": mv,
        "cash": cash,
        "total": total,
        "weights": {sym: pct(v) for sym, v in mv.items()},
        "cash_pct": pct(cash),
        "cluster_mv": cluster,
        "cluster_pct": pct(cluster),
        "max_symbol_pct": max_sym,
        "max_cluster_pct": max_cls,
        "min_cash_pct": min_cash,
        "cluster_symbols": sorted(cluster_set),
    }


def trim_shares(quantity: float, mv: float, total: float, cap_pct: float = MAX_SYMBOL_PCT) -> int:
    """Whole shares to sell so the holding is back at the cap at today's price (0 when within it)."""
    if total <= 0 or mv <= cap_pct / 100 * total or quantity <= 0:
        return 0
    return min(int(math.floor(quantity)), int(math.ceil(quantity * (1 - cap_pct / 100 * total / mv))))


def gate(order: Dict[str, Any], ex: Dict[str, Any], held: float = 0.0, atr: Optional[float] = None,
         lowest_lot: Optional[float] = None, stabilized: Optional[bool] = None, event_7d: bool = False,
         market_panic: bool = False, panic_reason: str = "", panic_reason_zh: str = "",
         settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """order {symbol, side, shares, limit}. Returns the order as the portfolio can take it: allowed,
    shares (possibly fewer), blocked_by (rule codes) and notes (one line each, shown to the user)."""
    s = settings or {}
    max_sym = float(s.get("max_symbol_pct", ex.get("max_symbol_pct", MAX_SYMBOL_PCT)))
    max_cls = float(s.get("max_cluster_pct", ex.get("max_cluster_pct", MAX_CLUSTER_PCT)))
    min_cash = float(s.get("min_cash_pct", ex.get("min_cash_pct", MIN_CASH_PCT)))
    cluster_set = set(s.get("cluster_symbols") if s.get("cluster_symbols") is not None else ex.get("cluster_symbols") or SEMI_MEMORY_CLUSTER)

    sym, side, limit = order["symbol"], order["side"], float(order["limit"])
    shares, blocked, notes, notes_zh = int(order["shares"]), [], [], []   # notes_zh: the same lines in Chinese
    if side == "sell":
        if shares > math.floor(held):
            shares = int(math.floor(held))
            notes.append(f"Only {shares} whole shares held")
            notes_zh.append(f"只持有 {shares} 整股")
        if shares <= 0:
            blocked.append("shares")
        return {**order, "shares": shares, "allowed": not blocked, "blocked_by": blocked, "notes": notes, "notes_zh": notes_zh}

    if market_panic:
        blocked.append("market_panic")
        notes.append("Market panic / sector stress active: dip-adds paused" + (f" ({panic_reason})" if panic_reason else ""))
        notes_zh.append("市场恐慌 / 板块踩踏压力中，暂缓抄底补仓" + (f"（{panic_reason_zh}）" if panic_reason_zh else ""))
    if stabilized is False:
        blocked.append("falling")
        notes.append("Not stabilised after a large drop: no buys yet")
        notes_zh.append("大跌后尚未企稳，暂不买入")
    if atr and lowest_lot:
        need = PANIC_SPACING_ATR if market_panic else (EVENT_SPACING_ATR if event_7d else MIN_SPACING_ATR)
        ceiling = round(lowest_lot - need * atr, 2)
        if limit > ceiling:
            blocked.append("spacing")
            notes.append(f"Too close to your cheapest lot (${lowest_lot:.2f}): buy at ${ceiling:.2f} or lower ({need:g} x ATR)")
            notes_zh.append(f"离你最便宜的一批（${lowest_lot:.2f}）太近：${ceiling:.2f} 或更低才买（{need:g} 倍 ATR）")
    total, mv = ex["total"], ex["mv"].get(sym, 0.0)
    fits = shares
    if limit > 0:
        spendable = ex["cash"] - min_cash / 100 * total
        fits = min(fits, max(0, int(spendable // limit)))
        if fits < shares:
            notes.append(f"Cash ${ex['cash']:,.2f} buys {fits} shares at ${limit:.2f} (keeping {min_cash:g}% in cash)")
            notes_zh.append(f"现金 ${ex['cash']:,.2f}，在 ${limit:.2f} 只能买 {fits} 股（保留 {min_cash:g}% 现金）")
        room = max_sym / 100 * total - mv
        if int(room // limit) < fits:
            fits = max(0, int(room // limit))
            notes.append(f"{sym} is {ex['weights'].get(sym, 0):.1f}% of the portfolio (cap {max_sym:g}%)")
            notes_zh.append(f"{sym} 占组合 {ex['weights'].get(sym, 0):.1f}%（上限 {max_sym:g}%）")
        if sym in cluster_set:
            room_c = max_cls / 100 * total - ex["cluster_mv"]
            if int(room_c // limit) < fits:
                fits = max(0, int(room_c // limit))
                notes.append(f"Chips / memory are {ex['cluster_pct']:.1f}% of the portfolio (cap {max_cls:g}%)")
                notes_zh.append(f"芯片 / 存储类占组合 {ex['cluster_pct']:.1f}%（上限 {max_cls:g}%）")
    if fits <= 0:
        blocked.append("size")
    return {**order, "shares": max(fits, 0), "allowed": not blocked, "blocked_by": blocked, "notes": notes, "notes_zh": notes_zh}


def summary(ex: Dict[str, Any]) -> List[str]:
    """The portfolio-level breaches, one line each."""
    max_sym = float(ex.get("max_symbol_pct", MAX_SYMBOL_PCT))
    max_cls = float(ex.get("max_cluster_pct", MAX_CLUSTER_PCT))
    min_cash = float(ex.get("min_cash_pct", MIN_CASH_PCT))
    out = [f"{s} is {w:.1f}% of the portfolio (cap {max_sym:g}%)" for s, w in sorted(ex["weights"].items(), key=lambda kv: -kv[1])
           if w > max_sym]
    if ex["cluster_pct"] > max_cls:
        out.append(f"Chips / memory are {ex['cluster_pct']:.1f}% of the portfolio (cap {max_cls:g}%)")
    if ex.get("cash_pct", 0.0) < min_cash:
        out.append(f"Cash is {ex.get('cash_pct', 0.0):.1f}% of the portfolio (target {min_cash:g}%)")
    return out


def summary_zh(ex: Dict[str, Any]) -> List[str]:
    """The same portfolio-level breaches in Chinese."""
    max_sym = float(ex.get("max_symbol_pct", MAX_SYMBOL_PCT))
    max_cls = float(ex.get("max_cluster_pct", MAX_CLUSTER_PCT))
    min_cash = float(ex.get("min_cash_pct", MIN_CASH_PCT))
    out = [f"{s} 占组合 {w:.1f}%（上限 {max_sym:g}%）" for s, w in sorted(ex["weights"].items(), key=lambda kv: -kv[1])
           if w > max_sym]
    if ex["cluster_pct"] > max_cls:
        out.append(f"芯片 / 存储类占组合 {ex['cluster_pct']:.1f}%（上限 {max_cls:g}%）")
    if ex.get("cash_pct", 0.0) < min_cash:
        out.append(f"现金仅占组合 {ex.get('cash_pct', 0.0):.1f}%（目标 {min_cash:g}%）")
    return out

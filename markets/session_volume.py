"""Today's trading volume across the US sessions (2026-12-04, at the user's request): it starts at 0 when
the trading day opens and adds up through its sessions until 20:00 ET; after that it stays at the day's
total until the next day opens. Since 2026-12-06 a day opens with its overnight session at 21:00 ET the
evening before (us_calendar), so the parts are overnight, pre-market, regular and after hours.

CNBC's quote carries the regular session's volume (`volume`, dated by `last_time`) and, in
ExtendedMktQuote, the volume of the pre-market or after-hours session so far. One batched request a
minute covers the followed stocks while a session is on, plus one after 20:00 for the final after-hours
figure. Each part of the day is kept in a small JSON file, so the pre-market total survives once CNBC
moves on to the regular session, and a restart loses nothing. The page only reads the file.

1-minute bars are not used: their after-hours volumes carry junk prints (INTC showed 757M shares in one
minute on 2026-12-03, several times its whole day).

Since 2026-12-21 every poll outside the regular session is also appended to a per-day series file, so
the chart can draw real overnight / pre-market / after-hours volume: two polls a minute apart differ by
what traded in that minute (minute_volumes). CNBC's extended quote runs one counter from 21:00 through
the overnight session into pre-market (it does not restart at 04:00) and a second one for after hours.
"""

from __future__ import annotations

import calendar
import json
import os
import threading
import time
import urllib.parse
from bisect import bisect_left
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import config
from . import portfolio as pf

FILE = Path(os.getenv("SESSION_VOLUME_FILE", str(config.DATA_DIR / "session_volume.json")))
EVERY = 60                 # seconds between requests while a session is on
SYMBOLS_TTL = 600          # the followed symbols are re-read every 10 minutes
PARTS = ("overnight", "pre", "regular", "post")
# How CNBC reports overnight trades is unknown before the first session (2026-12-06), so for the first
# weeks raw replies outside the regular session are kept (a few symbols every 10 minutes, capped) to check
# the parsing against: does pre-market volume start from 0 at 04:00 or carry the night's on?
SAMPLES = Path(os.getenv("SESSION_VOLUME_SAMPLES", str(config.DATA_DIR / "overnight_samples.jsonl")))
SAMPLE_EVERY, SAMPLE_SYMBOLS, SAMPLE_MAX_BYTES = 600, 4, 5_000_000
_sampled = {"at": 0.0}

# The per-minute series (see the docstring): one JSON line per poll, {"et", "session", "v": {symbol: n}},
# kept for SERIES_KEEP_DAYS days (enough for the 1M chart).
SERIES_DIR = Path(os.getenv("SESSION_VOLUME_SERIES", str(config.DATA_DIR / "session_volume_series")))
SERIES_KEEP_DAYS = 40
SERIES_PART = {"overnight": "overnight", "pre": "pre", "post": "post", "closed": "post"}
COUNTER = {"overnight": "am", "pre": "am", "post": "post"}
BASELINE_GRACE = 90        # a first reading this soon after its session opened counts from the opening
_series_cache: Dict[str, Any] = {}

_started = threading.Event()
_symbols = {"at": 0.0, "list": []}


def parse(row: Dict[str, Any], day: str, session: str = "regular") -> Dict[str, Optional[float]]:
    """{overnight, pre, regular, post} from one CNBC quote row for trading day `day` (YYYY-MM-DD) in the
    clock's `session`; a part not from that day is None. In the overnight session the extended quote is
    the night's when it is a trade from after the session opened (portfolio._overnight_trade)."""
    out: Dict[str, Optional[float]] = {p: None for p in PARTS}
    last_date = str(row.get("last_time") or "")[:10]
    if last_date == day:
        out["regular"] = pf._money(row.get("volume"))
    ext = row.get("ExtendedMktQuote") or {}
    if session == "overnight":
        if pf._overnight_trade(ext, pf.overnight_open(date.fromisoformat(day)), last_date):
            out["overnight"] = pf._money(ext.get("volume"))
    elif str(ext.get("last_time") or "")[:10] == day:
        part = {"PRE_MKT": "pre", "POST_MKT": "post"}.get(str(ext.get("type") or ""))
        if part:
            out[part] = pf._money(ext.get("volume"))
    return out


def merge(state: Dict[str, Any], day: str, parsed: Dict[str, Dict[str, Optional[float]]], now: float) -> Dict[str, Any]:
    """The stored day with the new figures in: a new trading day starts from nothing; a part only grows
    (a late or partial answer never lowers it); total is the sum of the parts known."""
    if state.get("day") != day:
        state = {"day": day, "symbols": {}}
    syms = state.setdefault("symbols", {})
    for sym, parts in parsed.items():
        rec = syms.setdefault(sym, {p: None for p in PARTS})
        for p in PARTS:
            v = parts.get(p)
            if v is not None and (rec.get(p) is None or v > rec[p]):
                rec[p] = v
        rec["total"] = sum(rec[p] or 0.0 for p in PARTS)
        rec["at"] = now
    state["at"] = now
    return state


def load(path: Optional[Path] = None) -> Dict[str, Any]:
    try:
        return json.loads((path or FILE).read_text())
    except (OSError, ValueError):
        return {}


def _save(state: Dict[str, Any], path: Optional[Path] = None) -> None:
    target = path or FILE
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(target)


def _fetch(symbols: List[str]) -> Dict[str, Dict[str, Any]]:
    d = pf._get_json(pf.CNBC_URL.format(syms=urllib.parse.quote("|".join(symbols))))
    return {str(q.get("symbol") or "").upper(): q
            for q in ((d.get("FormattedQuoteResult") or {}).get("FormattedQuote")) or []}


def _followed() -> List[str]:
    if time.time() - _symbols["at"] >= SYMBOLS_TTL or not _symbols["list"]:
        from . import volume
        g = volume.tracked_symbols()
        _symbols["list"], _symbols["at"] = g["holdings"] + g["watchlist"], time.time()
    return _symbols["list"]


def poll(symbols: List[str], fetch: Callable[[List[str]], Dict[str, Dict[str, Any]]] = _fetch,
         path: Optional[Path] = None, final: bool = False, series_dir: Optional[Path] = None) -> Dict[str, Any]:
    """One request for `symbols`, merged into the stored day and saved; final marks the after-20:00 pass."""
    day, session = pf.trading_day().isoformat(), pf.session_now()
    rows = fetch(symbols) if symbols else {}
    parsed = {s: parse(rows[s.upper()], day, session) for s in symbols if s.upper() in rows}
    if path is None and session != "regular":
        _sample(rows, symbols, session, day)
    if path is None or series_dir is not None:
        record(parsed, day, session, time.time(), series_dir)
    state = merge(load(path), day, parsed, time.time())
    if final:
        state["final"] = True
    _save(state, path)
    return state


def _et_epoch(now: float) -> int:
    """ET wall-clock time encoded as UTC epoch seconds, the way chart bars are stamped."""
    return calendar.timegm(datetime.fromtimestamp(now, pf.US_EAST).timetuple())


def record(parsed: Dict[str, Dict[str, Optional[float]]], day: str, session: str, now: float,
           directory: Optional[Path] = None) -> None:
    """Appends this poll's running figure for the clock's session to the day's series. A stock in the
    reply with no figure yet for the session has traded nothing in it so far: 0. Never raises."""
    part = SERIES_PART.get(session)
    if not part or not parsed:
        return
    try:
        target = directory or SERIES_DIR
        target.mkdir(parents=True, exist_ok=True)
        line = {"et": _et_epoch(now), "session": session,
                "v": {sym: (parts.get(part) or 0.0) for sym, parts in parsed.items()}}
        with (target / f"{day}.jsonl").open("a") as f:
            f.write(json.dumps(line) + "\n")
        _prune(target, day)
    except Exception as e:  # noqa: BLE001
        print(f"[session_volume] series skipped: {type(e).__name__}: {e}")


def _prune(target: Path, day: str) -> None:
    cutoff = date.fromordinal(date.fromisoformat(day).toordinal() - SERIES_KEEP_DAYS).isoformat()
    for f in target.glob("*.jsonl"):
        if f.stem < cutoff:
            f.unlink(missing_ok=True)


def _series(day: str, directory: Optional[Path] = None) -> Dict[str, Dict[str, List[List[float]]]]:
    """{symbol: {"am" | "post": [[et, running figure], ...]}} for trading day `day`, cached per file
    version."""
    f = (directory or SERIES_DIR) / f"{day}.jsonl"
    try:
        st = f.stat()
    except OSError:
        return {}
    key, version = str(f), (st.st_mtime_ns, st.st_size)
    hit = _series_cache.get(key)
    if hit and hit[0] == version:
        return hit[1]
    out: Dict[str, Dict[str, List[List[float]]]] = {}
    with f.open() as fh:
        for raw in fh:
            try:
                line = json.loads(raw)
            except ValueError:
                continue
            counter = "post" if line.get("session") == "closed" else COUNTER.get(line.get("session"))
            if not counter:
                continue
            for sym, v in (line.get("v") or {}).items():
                out.setdefault(sym.upper(), {}).setdefault(counter, []).append([line["et"], float(v or 0)])
    if len(_series_cache) > 64:
        _series_cache.clear()
    _series_cache[key] = (version, out)
    return out


def _spread(minutes: Dict[int, float], a: float, b: float, amount: float, lo: int, hi: int) -> None:
    """Adds `amount`, traded between readings at a and b, to the minutes it fell in (lo..hi): a gap of
    up to a minute and a half goes to the minute around its middle, a longer one is shared by overlap."""
    if amount <= 0:
        return
    def put(t: float, n: float) -> None:
        m = min(max(int(t // 60) * 60, lo), hi)
        minutes[m] = minutes.get(m, 0.0) + n
    if b - a <= 90:
        put((a + b) / 2, amount)
        return
    t = a
    while t < b:
        nxt = min((int(t // 60) + 1) * 60, b)
        put(t, amount * (nxt - t) / (b - a))
        t = nxt


def minute_volumes(symbol: str, day: date, directory: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Real volume per ET minute for `symbol` on trading day `day` from the series: {"am" | "post":
    {"start", "end", "minutes": [[minute, n], ...] sorted, "last": running figure}}. start (a minute)
    and end (the last reading) bound what the series knows; a first reading within BASELINE_GRACE of the
    session opening is counted from the opening, a later one is only a starting point. A lower reading
    than the one before (a stale answer) is skipped."""
    counters = _series(day.isoformat(), directory).get(symbol.upper()) or {}
    sessions = {s["session"]: s for s in pf._day_axis(day)["sessions"]}
    bounds = {"am": (sessions["overnight"]["start"], sessions["pre"]["end"]),
              "post": (sessions["post"]["start"], sessions["post"]["end"])}
    out: Dict[str, Dict[str, Any]] = {}
    for counter, points in counters.items():
        lo, end = bounds[counter]
        hi = end - 60
        points = sorted(points)
        minutes: Dict[int, float] = {}
        first_t, first_v = points[0]
        if first_t - lo <= BASELINE_GRACE:
            start = lo
            _spread(minutes, lo, first_t, first_v, lo, hi)
        else:   # the first difference lands in the minute around its middle (see _spread)
            start = int((first_t + 30) // 60) * 60
        prev_t, prev_v = first_t, first_v
        for t, v in points[1:]:
            if v < prev_v:
                continue
            _spread(minutes, prev_t, t, v - prev_v, lo, hi)
            prev_t, prev_v = t, v
        out[counter] = {"start": start, "end": min(int(prev_t), end), "last": prev_v,
                        "minutes": sorted([m, n] for m, n in minutes.items())}
    return out


def session_totals(symbol: str, day: date, directory: Optional[Path] = None,
                   path: Optional[Path] = None) -> Dict[str, float]:
    """Each session's volume for `symbol` on `day`, where known: after hours is the after-hours counter's
    last reading (from the series, else today's stored figure); the overnight session is the morning
    counter's last reading before 04:00 and pre-market the rest of it; the regular session is the stored
    day's (the quote's) figure."""
    out: Dict[str, float] = {}
    state = load(path)
    rec = (state.get("symbols") or {}).get(symbol.upper()) if state.get("day") == day.isoformat() else None
    counters = _series(day.isoformat(), directory).get(symbol.upper()) or {}
    pre_start = next(s["start"] for s in pf._day_axis(day)["sessions"] if s["session"] == "pre")
    am = sorted(counters.get("am") or [])
    night = [v for t, v in am if t < pre_start]
    if night:
        out["overnight"] = max(night)
        later = [v for t, v in am if t >= pre_start]
        if later:
            out["pre"] = max(max(later) - out["overnight"], 0.0)
    if counters.get("post"):
        out["post"] = max(v for _, v in counters["post"])
    elif rec and rec.get("post") is not None:
        out["post"] = float(rec["post"])
    if rec and rec.get("regular") is not None:
        out["regular"] = float(rec["regular"])
    return out


def window_volume(series: Dict[str, Any], start: int, end: int) -> float:
    """Volume in minutes [start, end) of one counter from minute_volumes."""
    mins = series["minutes"]
    keys = [m for m, _ in mins]
    i, j = bisect_left(keys, start), bisect_left(keys, end)
    return float(sum(n for _, n in mins[i:j]))


def _sample(rows: Dict[str, Dict[str, Any]], symbols: List[str], session: str, day: str) -> None:
    """Keep a few raw replies (see SAMPLES); never lets a failure reach the caller."""
    try:
        now = time.time()
        if now - _sampled["at"] < SAMPLE_EVERY or (SAMPLES.exists() and SAMPLES.stat().st_size > SAMPLE_MAX_BYTES):
            return
        _sampled["at"] = now
        keep = ("symbol", "last", "last_time", "change", "volume", "curmktstatus", "ExtendedMktQuote")
        with SAMPLES.open("a") as f:
            for s in symbols[:SAMPLE_SYMBOLS]:
                r = rows.get(s.upper())
                if r:
                    f.write(json.dumps({"at": now, "session": session, "trading_day": day,
                                        **{k: r.get(k) for k in keep}}) + "\n")
    except Exception as e:  # noqa: BLE001
        print(f"[session_volume] sample skipped: {type(e).__name__}: {e}")


def due(state: Dict[str, Any], session: str, day: str) -> Optional[str]:
    """"live" while a session is on, "final" once after 20:00 for the day's last after-hours figure, else None."""
    if session != "closed":
        return "live"
    if state.get("day") == day and not state.get("final"):
        return "final"
    return None


def snapshot(path: Optional[Path] = None) -> Dict[str, Any]:
    """What the page shows: the stored day plus the trading day and session the clock is in."""
    state = load(path)
    return {"day": state.get("day"), "trading_day": pf.trading_day().isoformat(), "session": pf.session_now(),
            "at": state.get("at"), "final": bool(state.get("final")), "symbols": state.get("symbols", {})}


def _loop() -> None:
    time.sleep(20)
    while True:
        try:
            kind = due(load(), pf.session_now(), pf.trading_day().isoformat())
            if kind:
                poll(_followed(), final=kind == "final")
        except Exception as e:  # noqa: BLE001 - the next minute tries again
            print(f"[session_volume] {type(e).__name__}: {e}")
        time.sleep(EVERY)


def start() -> None:
    if _started.is_set():
        return
    _started.set()
    threading.Thread(target=_loop, name="session-volume", daemon=True).start()

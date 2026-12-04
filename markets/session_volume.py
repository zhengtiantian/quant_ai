"""Today's trading volume across the US sessions (2026-12-04, at the user's request): it starts at 0 when
pre-market opens (04:00 ET) and adds up through pre-market, the regular session and after hours until
20:00 ET; after that it stays at the day's total until the next pre-market opens.

CNBC's quote carries the regular session's volume (`volume`, dated by `last_time`) and, in
ExtendedMktQuote, the volume of the pre-market or after-hours session so far. One batched request a
minute covers the followed stocks while a session is on, plus one after 20:00 for the final after-hours
figure. Each part of the day is kept in a small JSON file, so the pre-market total survives once CNBC
moves on to the regular session, and a restart loses nothing. The page only reads the file.

1-minute bars are not used: their after-hours volumes carry junk prints (INTC showed 757M shares in one
minute on 2026-12-03, several times its whole day).
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import config
from . import portfolio as pf

FILE = Path(os.getenv("SESSION_VOLUME_FILE", str(config.DATA_DIR / "session_volume.json")))
EVERY = 60                 # seconds between requests while a session is on
SYMBOLS_TTL = 600          # the followed symbols are re-read every 10 minutes
PARTS = ("pre", "regular", "post")

_started = threading.Event()
_symbols = {"at": 0.0, "list": []}


def parse(row: Dict[str, Any], day: str) -> Dict[str, Optional[float]]:
    """{pre, regular, post} from one CNBC quote row for trading day `day` (YYYY-MM-DD); a part not from
    that day is None."""
    out: Dict[str, Optional[float]] = {p: None for p in PARTS}
    if str(row.get("last_time") or "")[:10] == day:
        out["regular"] = pf._money(row.get("volume"))
    ext = row.get("ExtendedMktQuote") or {}
    if str(ext.get("last_time") or "")[:10] == day:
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
         path: Optional[Path] = None, final: bool = False) -> Dict[str, Any]:
    """One request for `symbols`, merged into the stored day and saved; final marks the after-20:00 pass."""
    day = pf.trading_day().isoformat()
    rows = fetch(symbols) if symbols else {}
    parsed = {s: parse(rows[s.upper()], day) for s in symbols if s.upper() in rows}
    state = merge(load(path), day, parsed, time.time())
    if final:
        state["final"] = True
    _save(state, path)
    return state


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

"""
The user's own US stock portfolio (moved here from job_agent's dashboard on 2026-10-22).

Trades are entered one by one (Revolut has no API for personal trading accounts); holdings,
average cost and P&L are derived from them, and prices come live from Nasdaq, including the
pre-market and after-hours sessions.

Cost methods, both always reported: average cost (a sale realises (price - average cost) x
quantity minus its fee and leaves the average of the remaining shares unchanged) and FIFO
(a sale takes the oldest lots first - the Irish CGT basis). Fractional shares are fine.

Quotes: api.nasdaq.com (no key; unofficial, so every failure falls back to the last quote
stored in the database rather than failing the page). Free Finnhub, used by quant_api, has no
extended-hours prices; Yahoo answered 429 when this was built (2026-10-20).

Storage is SQLite on the host (markets/config.py), so none of this needs Docker running.
"""

import http.client
import json
import re
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from datetime import time as dtime
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from . import backup, budget_link, global_markets, us_calendar
from .config import DB_PATH, connect_db, run_schema_once

US_EAST = ZoneInfo("America/New_York")
EPS = 1e-9
SNAP_EPS = 5e-9  # half of 1e-8 (Revolut 8-decimal share precision)

TX_TYPES = {"buy": "Buy", "sell": "Sell", "dividend": "Dividend", "fee": "Fee", "split": "Split"}
SESSIONS = {"overnight": "Overnight", "pre": "Pre-market", "regular": "Market open", "post": "After hours", "closed": "Closed"}
# The sessions outside the regular one (the overnight session from 2026-12-06, see us_calendar).
EXTENDED = ("overnight", "pre", "post")
# Seconds a quote stays fresh, by session. The page polls every REFRESH_SECONDS[session];
# while the market is closed it does not poll at all and wakes up when the next session opens.
# Held symbols refresh fast during the regular session; the watchlist is a once-a-minute glance.
QUOTE_TTL = {"regular": 5, "overnight": 30, "pre": 30, "post": 30, "closed": 3600}             # holdings
WATCH_TTL = {"regular": 5, "overnight": 30, "pre": 30, "post": 30, "closed": 3600}             # watchlist
REFRESH_SECONDS = {"regular": 5, "overnight": 30, "pre": 30, "post": 30, "closed": None}
# The user's waking hours (Dublin): every 5 s in the regular session. Pre-market and after hours
# were 5 s too (asked 2026-10-22) until Nasdaq blocked the client on 2026-11-10; they are back to
# the tables' 30 s (user's call, 2026-11-10). Outside the window the tables above apply.
FAST_ZONE = ZoneInfo("Europe/Dublin")
FAST_WINDOW = (dtime(10, 0), dtime(22, 0))
FAST_SECONDS = 5


def in_fast_window(now: Optional[datetime] = None) -> bool:
    t = (now or datetime.now(FAST_ZONE)).astimezone(FAST_ZONE).time()
    return FAST_WINDOW[0] <= t < FAST_WINDOW[1]


def refresh_interval(session: str, table: Dict[str, Any], now: Optional[datetime] = None) -> Any:
    """Seconds for this session: FAST_SECONDS inside the window during the regular session,
    otherwise the session's entry in `table` (None = do not poll)."""
    if session == "regular" and in_fast_window(now):
        return FAST_SECONDS
    return table.get(session)

NASDAQ = "https://api.nasdaq.com/api/quote/{sym}/{endpoint}?assetclass={cls}"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/126.0 Safari/537.36",
           "Accept": "application/json"}
# "overnight" is a guess at Nasdaq's label for the new session (not seen yet on 2026-12-06); an unknown
# status falls back to the clock anyway.
_STATUS_TO_SESSION = {"pre-market": "pre", "open": "regular", "after-hours": "post", "closed": "closed",
                      "overnight": "overnight", "overnight trading": "overnight"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY, trade_date TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
    quantity REAL NOT NULL DEFAULT 0, price REAL NOT NULL DEFAULT 0, fee REAL NOT NULL DEFAULT 0,
    currency TEXT NOT NULL DEFAULT 'USD', note TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS idx_tx_symbol ON transactions(symbol, trade_date);
CREATE TABLE IF NOT EXISTS watchlist (
    symbol TEXT PRIMARY KEY, note TEXT, sort INTEGER NOT NULL DEFAULT 0, created_at TEXT);
CREATE TABLE IF NOT EXISTS charts (
    symbol TEXT NOT NULL, range TEXT NOT NULL, data TEXT NOT NULL, fetched_at REAL NOT NULL,
    PRIMARY KEY (symbol, range));
CREATE TABLE IF NOT EXISTS global_quotes (
    symbol TEXT PRIMARY KEY, data TEXT NOT NULL, fetched_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS quotes (
    symbol TEXT PRIMARY KEY, asset_class TEXT, data TEXT NOT NULL, fetched_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS ref_prices (
    symbol TEXT NOT NULL, trading_day TEXT NOT NULL, ref_date TEXT, price REAL, fetched_at REAL NOT NULL,
    PRIMARY KEY (symbol, trading_day));
"""


def _conn(path: Optional[Path] = None) -> sqlite3.Connection:
    return connect_db(path)


# Cash available to invest, in USD, entered by hand on the Holdings page (Q.5, 2026-10-25). The
# holdings advisor sizes its buy ideas with it; at 0 a buy can only be a switch out of a holding.
CASH_KEY = "cash_usd"
CASH_MAX = 1e9


def get_cash(path: Optional[Path] = None) -> float:
    conn = connect_db(path, schema_tag="meta",
                      schema_fn=lambda c: c.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"))
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (CASH_KEY,)).fetchone()
    finally:
        conn.close()
    try:
        return float(row["value"]) if row else 0.0
    except (TypeError, ValueError):
        return 0.0


def set_cash(amount: Any, path: Optional[Path] = None) -> float:
    try:
        value = round(float(amount), 2)
    except (TypeError, ValueError):
        raise ValueError("cash must be a number")
    if not 0 <= value < CASH_MAX:
        raise ValueError("cash must be between 0 and 1,000,000,000")
    conn = connect_db(path, immediate=True, schema_tag="meta",
                      schema_fn=lambda c: c.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"))
    try:
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (CASH_KEY, str(value)))
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
    return value


def _ensure_portfolio_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    # request_id: the idempotency key of the save that created the row (added 2026-10-20).
    if "request_id" not in {r["name"] for r in conn.execute("PRAGMA table_info(transactions)")}:
        conn.execute("ALTER TABLE transactions ADD COLUMN request_id TEXT")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_tx_request ON transactions(request_id)")
    # budget_sync / budget_entry_id: a sale's profit was pushed to the budget's 股票 item (2026-10-20 to
    # 2026-10-27); kept so the sale pushed then still shows its →budget mark.
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(transactions)")}
    if "budget_sync" not in cols:
        conn.execute("ALTER TABLE transactions ADD COLUMN budget_sync INTEGER NOT NULL DEFAULT 0")
    if "budget_entry_id" not in cols:
        conn.execute("ALTER TABLE transactions ADD COLUMN budget_entry_id INTEGER")
    if "lot_allocations" not in cols:
        conn.execute("ALTER TABLE transactions ADD COLUMN lot_allocations TEXT")
    if "trade_time" not in cols:
        conn.execute("ALTER TABLE transactions ADD COLUMN trade_time TEXT")
    if "fx_rate_eur" not in cols:
        conn.execute("ALTER TABLE transactions ADD COLUMN fx_rate_eur REAL")


def init_db(path: Optional[Path] = None) -> None:
    conn = _conn(path)
    try:
        run_schema_once("portfolio", path, conn, _ensure_portfolio_schema)
    finally:
        conn.close()


def _write_conn(path: Optional[Path] = None) -> sqlite3.Connection:
    """A connection whose transaction starts with BEGIN IMMEDIATE: the write lock is taken
    before the books are read, so two saves cannot both pass the "do you hold enough shares"
    check against the same state. A second writer waits (busy timeout 30 s) instead."""
    return connect_db(path, immediate=True)


# ---------------------------------------------------------------- transactions

def _num(v, name: str, minimum: float = 0.0) -> float:
    try:
        x = float(str(v if v is not None else "").replace(",", "").replace("$", "").strip() or 0)
    except ValueError:
        raise ValueError(f"{name} is not a number")
    if x < minimum:
        raise ValueError(f"{name} cannot be less than {minimum:g}")
    return x


def _parse_trade_time(raw: Any) -> Optional[str]:
    text = str(raw or "").strip()
    if not text:
        return None
    m = re.fullmatch(r"(\d{2}):(\d{2})(?::(\d{2}))?", text)
    if not m:
        raise ValueError("Trade time must be HH:MM or HH:MM:SS")
    hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        raise ValueError("Trade time must be HH:MM or HH:MM:SS")
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def _parse_fx_rate(raw: Any) -> Optional[float]:
    if raw is None or str(raw).strip() == "":
        return None
    val = _num(raw, "FX rate (USD→EUR)")
    if val <= 0:
        raise ValueError("FX rate (USD→EUR) must be greater than 0")
    return round(val, 6)


def _tx_sort_key(t: Dict[str, Any]) -> tuple:
    tt = (t.get("trade_time") or "").strip()
    return (t["trade_date"], 0 if tt else 1, tt, int(t["id"]))


def _cash_delta(side: str, quantity: float, price: float, fee: float) -> float:
    if side == "buy":
        return -(quantity * price + fee)
    if side == "sell":
        return quantity * price - fee
    if side == "dividend":
        return price - fee
    if side == "fee":
        return -(price + fee)
    return 0.0


def _parse_lot_allocations(raw: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalise explicit sell-to-buy lot allocations: [{"buy_id": int, "quantity": float}, ...]."""
    if raw in (None, "", [], "{}"):
        return None
    if isinstance(raw, str):
        raw_s = raw.strip()
        if not raw_s:
            return None
        try:
            parsed = json.loads(raw_s)
        except json.JSONDecodeError as e:
            raise ValueError("Invalid lot_allocations JSON") from e
    elif isinstance(raw, list):
        parsed = raw
    else:
        raise ValueError("lot_allocations must be a list")
    if not isinstance(parsed, list):
        raise ValueError("lot_allocations must be a list")
    merged: Dict[int, float] = {}
    order: List[int] = []
    for item in parsed:
        if not isinstance(item, dict):
            raise ValueError("Each lot allocation must be an object")
        try:
            bid = int(item.get("buy_id"))
        except (TypeError, ValueError) as e:
            raise ValueError("Invalid buy_id in lot_allocations") from e
        if bid <= 0:
            raise ValueError("buy_id must be positive")
        q = _num(item.get("quantity"), "Allocated quantity")
        if q <= SNAP_EPS:
            continue
        if bid not in merged:
            merged[bid] = 0.0
            order.append(bid)
        merged[bid] = round(merged[bid] + q, 8)
    if not order:
        return None
    return [{"buy_id": bid, "quantity": merged[bid]} for bid in order]


def save_transaction(data: Dict[str, Any], path: Optional[Path] = None) -> int:
    side = data.get("side") or "buy"
    if side not in TX_TYPES:
        raise ValueError(f"Unknown type {side!r}")
    symbol = re.sub(r"\s+", "", str(data.get("symbol") or "")).upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.\-/]{0,9}", symbol):
        raise ValueError("Invalid ticker (e.g. NVDA, VOO, BRK.B)")
    try:
        trade_date = date.fromisoformat(str(data.get("trade_date") or "")).isoformat()
    except ValueError:
        raise ValueError("Date must be YYYY-MM-DD")
    trade_time = _parse_trade_time(data.get("trade_time"))
    fx_rate_eur = _parse_fx_rate(data.get("fx_rate_eur"))
    quantity = _num(data.get("quantity"), "Quantity")
    price = _num(
        data.get("price"),
        "Split ratio" if side == "split" else ("Price" if side in ("buy", "sell") else "Amount"),
    )
    # "Bought $100 worth at $8": the share count follows from the amount (Revolut buys by amount).
    if side in ("buy", "sell") and data.get("entry_mode") == "amount":
        amount = _num(data.get("amount"), "Amount")
        if amount <= 0 or price <= 0:
            raise ValueError("When entering by amount, both amount and price must be greater than 0")
        quantity = round(amount / price, 8)
    has_alloc_key = "lot_allocations" in data
    allocs = _parse_lot_allocations(data.get("lot_allocations")) if side == "sell" and has_alloc_key else None
    if side == "sell" and allocs:
        alloc_sum = round(sum(a["quantity"] for a in allocs), 8)
        if data.get("entry_mode") == "lots" or quantity <= SNAP_EPS:
            quantity = alloc_sum
        elif alloc_sum > quantity + 1e-6:
            raise ValueError(f"Selected lot shares ({alloc_sum:g}) exceed sell quantity ({quantity:g})")
    fee = _num(data.get("fee"), "Fee")
    if side in ("buy", "sell") and (quantity <= 0 or price <= 0):
        raise ValueError("Buy / sell quantity and price must both be greater than 0")
    if side in ("dividend", "fee"):
        quantity = 0.0
        if price <= 0:
            raise ValueError("Dividend / fee amount must be greater than 0")
    if side == "split":
        quantity = 0.0
        fee = 0.0
        if price <= 0 or abs(price - 1.0) <= 1e-9:
            raise ValueError("Split ratio must be > 0 and not 1")
    tid = int(data["id"]) if data.get("id") not in (None, "") else None
    request_id = str(data.get("request_id") or "").strip()[:64] or None
    sync_cash = bool(data.get("sync_cash"))
    note = str(data.get("note") or "").strip()
    conn = _write_conn(path)
    try:
        if tid:
            old = conn.execute(
                "SELECT symbol, side, quantity, price, fee, lot_allocations FROM transactions WHERE id=?",
                (tid,),
            ).fetchone()
            if not old:
                raise ValueError("This transaction no longer exists (it may have been deleted elsewhere). Refresh and try again")
            if side == "sell":
                if has_alloc_key:
                    alloc_json = json.dumps(allocs) if allocs else None
                elif old["side"] == "sell" and old["symbol"] == symbol and old["lot_allocations"]:
                    old_allocs = _parse_lot_allocations(old["lot_allocations"])
                    old_sum = sum(a["quantity"] for a in (old_allocs or []))
                    if old_sum > quantity + 1e-6:
                        if data.get("clear_lot_allocations"):
                            alloc_json = None
                        else:
                            raise ValueError("This sale has explicit lot allocations exceeding the new quantity; re-pair its lots in the Lots modal")
                    else:
                        alloc_json = old["lot_allocations"]
                else:
                    alloc_json = None
            else:
                alloc_json = None
            cash_delta = _cash_delta(side, quantity, price, fee) - _cash_delta(
                old["side"], old["quantity"], old["price"], old["fee"]
            )
            conn.execute(
                "UPDATE transactions SET trade_date=?, trade_time=?, symbol=?, side=?, quantity=?, price=?, fee=?, "
                "currency=?, note=?, fx_rate_eur=?, lot_allocations=? WHERE id=?",
                (trade_date, trade_time, symbol, side, quantity, price, fee, "USD", note, fx_rate_eur, alloc_json, tid),
            )
        else:
            # The same form submitted twice (double click, retry, two tabs) carries the same key.
            if request_id:
                row = conn.execute("SELECT id FROM transactions WHERE request_id = ?", (request_id,)).fetchone()
                if row:
                    conn.execute("ROLLBACK")
                    return row["id"]
            alloc_json = json.dumps(allocs) if (side == "sell" and allocs) else None
            cash_delta = _cash_delta(side, quantity, price, fee)
            tid = conn.execute(
                "INSERT INTO transactions (trade_date, trade_time, symbol, side, quantity, price, fee, currency, "
                "note, created_at, request_id, fx_rate_eur, lot_allocations) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    trade_date,
                    trade_time,
                    symbol,
                    side,
                    quantity,
                    price,
                    fee,
                    "USD",
                    note,
                    datetime.now().isoformat(sep=" ", timespec="seconds"),
                    request_id,
                    fx_rate_eur,
                    alloc_json,
                ),
            ).lastrowid
        # A sale larger than the position at that date would make the books meaningless.
        positions, problems = compute_holdings(_transactions(conn))
        if problems:
            raise ValueError(problems[0])
        # A sale that closes the position puts the stock on the watchlist (2026-12-06, at the user's request):
        # it leaves the holdings table and stays followed. One already watched keeps its note and place.
        if side == "sell" and symbol in positions and positions[symbol]["quantity"] <= EPS:
            sort = conn.execute("SELECT COALESCE(MAX(sort), 0) + 1 FROM watchlist").fetchone()[0]
            conn.execute("INSERT INTO watchlist(symbol, note, sort, created_at) VALUES (?, '', ?, ?) "
                         "ON CONFLICT(symbol) DO NOTHING",
                         (symbol, sort, datetime.now().isoformat(sep=" ", timespec="seconds")))
        if sync_cash and abs(cash_delta) > 1e-9:
            conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            crow = conn.execute("SELECT value FROM meta WHERE key = ?", (CASH_KEY,)).fetchone()
            try:
                cur_cash = float(crow["value"]) if crow else 0.0
            except (TypeError, ValueError):
                cur_cash = 0.0
            new_cash = max(0.0, round(cur_cash + cash_delta, 2))
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (CASH_KEY, str(new_cash)))
        conn.execute("COMMIT")
        return tid
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def delete_transaction(tid: int, path: Optional[Path] = None) -> None:
    """Deleting a row that is already gone is a no-op, so a repeated click is harmless."""
    conn = _write_conn(path)
    try:
        conn.execute("DELETE FROM transactions WHERE id = ?", (tid,))
        _, problems = compute_holdings(_transactions(conn))
        if problems:
            raise ValueError(f"After deleting it: {problems[0]}")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def add_watch(symbol: str, note: str = "", path: Optional[Path] = None) -> str:
    """Watch a symbol without holding it. No network here (a Nasdaq lookup takes seconds): the
    page fetches the price right after, and a symbol Nasdaq does not know shows as not found."""
    sym = re.sub(r"\s+", "", str(symbol or "")).upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.\-/]{0,9}", sym):
        raise ValueError("Invalid ticker (e.g. NVDA, VOO)")
    conn = _write_conn(path)
    try:
        sort = conn.execute("SELECT COALESCE(MAX(sort), 0) + 1 FROM watchlist").fetchone()[0]
        conn.execute("INSERT INTO watchlist(symbol, note, sort, created_at) VALUES (?, ?, ?, ?) "
                     "ON CONFLICT(symbol) DO UPDATE SET note = excluded.note",
                     (sym, str(note or "").strip(), sort, datetime.now().isoformat(sep=" ", timespec="seconds")))
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
    return sym


def remove_watch(symbol: str, path: Optional[Path] = None) -> None:
    conn = _write_conn(path)
    try:
        conn.execute("DELETE FROM watchlist WHERE symbol = ?", (str(symbol or "").upper(),))
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _transactions(conn) -> List[Dict[str, Any]]:
    return sorted([dict(r) for r in conn.execute("SELECT * FROM transactions")], key=_tx_sort_key)


def compute_holdings(txs: List[Dict[str, Any]]):
    """(positions by symbol, problems), in trade-date order, under three cost views at once:

    * average cost (the user's rule, the headline): a sale leaves the average unchanged and
      realises against it; only a buy changes the average.
    * FIFO (fifo_*): a sale consumes the oldest lots first, so the average of what remains
      moves. This is how disposals of shares are matched for Irish CGT.
    * Lot / order matcher (buy_orders, sell_orders, swing_realized, open_lots_avg, breakeven_price):
      each buy order carries an explicit status ('open' | 'partial' | 'closed'); a sale may
      target specific open buy orders via lot_allocations (any unallocated remainder falls back
      to FIFO), without altering the headline average cost or FIFO tax basis.
    Buy fees are part of a lot's cost; sell fees reduce that sale's realised gain."""
    pos: Dict[str, Dict[str, Any]] = {}
    problems: List[str] = []
    for t in sorted(txs, key=_tx_sort_key):
        p = pos.setdefault(
            t["symbol"],
            {
                "symbol": t["symbol"], "quantity": 0.0, "cost": 0.0, "realized": 0.0,
                "dividends": 0.0, "fees": 0.0, "first_date": t["trade_date"], "trades": 0,
                "lots": [], "fifo_realized": 0.0, "sales": {},
                "buy_orders": [], "sell_orders": [], "swing_realized": 0.0,
                "_buy_by_id": {}, "_fifo_orders": [], "_cycle_net_cash": 0.0,
            },
        )
        p["trades"] += 1
        p["fees"] += t["fee"]
        if t["side"] == "buy":
            unit_cost = (t["quantity"] * t["price"] + t["fee"]) / t["quantity"]
            p["quantity"] += t["quantity"]
            p["cost"] += t["quantity"] * t["price"] + t["fee"]
            p["lots"].append([t["quantity"], unit_cost])
            p["_cycle_net_cash"] += t["quantity"] * t["price"] + t["fee"]
            bo = {
                "id": t["id"],
                "trade_date": t["trade_date"],
                "symbol": t["symbol"],
                "quantity": t["quantity"],
                "price": t["price"],
                "fee": t["fee"],
                "unit_cost": unit_cost,
                "note": t.get("note") or "",
                "open_qty": t["quantity"],
                "closed_qty": 0.0,
                "_closed_qty": 0.0,
                "status": "open",
                "realized_pnl": 0.0,
                "matches": [],
                "fifo_open_qty": t["quantity"],
                "fifo_closed_qty": 0.0,
                "_fifo_closed_qty": 0.0,
                "fifo_status": "open",
                "fifo_realized_pnl": 0.0,
                "split_factor": 1.0,
            }
            p["buy_orders"].append(bo)
            p["_buy_by_id"][t["id"]] = bo
            p["_fifo_orders"].append(bo)
        elif t["side"] == "sell":
            if t["quantity"] > p["quantity"] + EPS:
                problems.append(f"{t['trade_date']}: selling {t['quantity']:g} {t['symbol']} shares, but only {p['quantity']:g} were held then")
                continue
            avg = p["cost"] / p["quantity"] if p["quantity"] > EPS else 0.0
            p["realized"] += t["quantity"] * (t["price"] - avg) - t["fee"]
            left, fifo_cost = t["quantity"], 0.0
            while left > EPS and p["lots"]:
                lot = p["lots"][0]
                take = min(lot[0], left)
                fifo_cost += take * lot[1]
                lot[0] -= take
                left -= take
                if lot[0] < EPS:
                    p["lots"].pop(0)
            p["fifo_realized"] += t["quantity"] * t["price"] - t["fee"] - fifo_cost

            # Per-order strict FIFO tracking for UI toggle inspection
            fifo_left = t["quantity"]
            while fifo_left > SNAP_EPS and p["_fifo_orders"]:
                fbo = p["_fifo_orders"][0]
                ftake = fbo["fifo_open_qty"] if abs(fifo_left - fbo["fifo_open_qty"]) <= SNAP_EPS else min(fbo["fifo_open_qty"], fifo_left)
                ff_fee = t["fee"] * (ftake / t["quantity"]) if t["quantity"] > EPS else 0.0
                fbo["fifo_realized_pnl"] += ftake * (t["price"] - fbo["unit_cost"]) - ff_fee
                fbo["fifo_open_qty"] -= ftake
                fbo["_fifo_closed_qty"] += ftake
                fifo_left -= ftake
                if fbo["fifo_open_qty"] < SNAP_EPS:
                    fbo["fifo_open_qty"] = 0.0
                    p["_fifo_orders"].pop(0)

            # Explicit lot matching (falling back to FIFO for any unassigned remainder)
            try:
                explicit_allocs = _parse_lot_allocations(t.get("lot_allocations"))
            except ValueError as err:
                problems.append(f"{t['trade_date']} {t['symbol']}: {err}")
                explicit_allocs = None
            rem_sell = t["quantity"]
            matched_cost = 0.0
            matched_lots: List[Dict[str, Any]] = []
            alloc_failed = False
            if explicit_allocs:
                alloc_sum = sum(a["quantity"] for a in explicit_allocs)
                if alloc_sum > t["quantity"] + 1e-6:
                    problems.append(
                        f"{t['trade_date']}: selected {alloc_sum:g} {t['symbol']} lot shares exceed sale quantity {t['quantity']:g}"
                    )
                    alloc_failed = True
                else:
                    for a in explicit_allocs:
                        bid, want = a["buy_id"], a["quantity"]
                        bo = p["_buy_by_id"].get(bid)
                        if bo is None:
                            problems.append(
                                f"{t['trade_date']}: sale references {t['symbol']} buy order #{bid}, which does not exist before this sale"
                            )
                            alloc_failed = True
                            break
                        if want > bo["open_qty"] + 1e-6:
                            problems.append(
                                f"{t['trade_date']}: cannot close {want:g} shares from {t['symbol']} buy #{bid} (@ ${bo['price']:g}), only {bo['open_qty']:g} shares open"
                            )
                            alloc_failed = True
                            break
                        take = bo["open_qty"] if abs(want - bo["open_qty"]) <= SNAP_EPS else min(want, bo["open_qty"], rem_sell)
                        fee_slice = t["fee"] * (take / t["quantity"]) if t["quantity"] > EPS else 0.0
                        pnl_slice = take * (t["price"] - bo["unit_cost"]) - fee_slice
                        matched_cost += take * bo["unit_cost"]
                        bo["open_qty"] -= take
                        bo["_closed_qty"] += take
                        if bo["open_qty"] < SNAP_EPS:
                            bo["open_qty"] = 0.0
                        bo["realized_pnl"] += pnl_slice
                        bo["matches"].append({
                            "sell_id": t["id"],
                            "trade_date": t["trade_date"],
                            "quantity": round(take, 8),
                            "sell_price": t["price"],
                            "pnl": round(pnl_slice, 4),
                            "explicit": True,
                        })
                        matched_lots.append({
                            "buy_id": bo["id"],
                            "buy_date": bo["trade_date"],
                            "buy_price": bo["price"],
                            "unit_cost": bo["unit_cost"],
                            "quantity": round(take, 8),
                            "pnl": round(pnl_slice, 4),
                            "explicit": True,
                        })
                        rem_sell -= take
            if not alloc_failed and rem_sell > SNAP_EPS:
                for bo in p["buy_orders"]:
                    if rem_sell <= SNAP_EPS:
                        break
                    if bo["open_qty"] <= SNAP_EPS:
                        continue
                    take = bo["open_qty"] if abs(rem_sell - bo["open_qty"]) <= SNAP_EPS else min(bo["open_qty"], rem_sell)
                    fee_slice = t["fee"] * (take / t["quantity"]) if t["quantity"] > EPS else 0.0
                    pnl_slice = take * (t["price"] - bo["unit_cost"]) - fee_slice
                    matched_cost += take * bo["unit_cost"]
                    bo["open_qty"] -= take
                    bo["_closed_qty"] += take
                    if bo["open_qty"] < SNAP_EPS:
                        bo["open_qty"] = 0.0
                    bo["realized_pnl"] += pnl_slice
                    bo["matches"].append({
                        "sell_id": t["id"],
                        "trade_date": t["trade_date"],
                        "quantity": round(take, 8),
                        "sell_price": t["price"],
                        "pnl": round(pnl_slice, 4),
                        "explicit": False,
                    })
                    matched_lots.append({
                        "buy_id": bo["id"],
                        "buy_date": bo["trade_date"],
                        "buy_price": bo["price"],
                        "unit_cost": bo["unit_cost"],
                        "quantity": round(take, 8),
                        "pnl": round(pnl_slice, 4),
                        "explicit": False,
                    })
                    rem_sell -= take

            swing_profit = t["quantity"] * t["price"] - t["fee"] - matched_cost
            swing_unit_cost = matched_cost / t["quantity"] if t["quantity"] > EPS else 0.0
            p["swing_realized"] += swing_profit
            p["_cycle_net_cash"] -= t["quantity"] * t["price"] - t["fee"]

            sale_info = {
                "avg_cost": avg,
                "profit": t["quantity"] * (t["price"] - avg) - t["fee"],
                "fifo_profit": t["quantity"] * t["price"] - t["fee"] - fifo_cost,
                "swing_unit_cost": swing_unit_cost,
                "swing_profit": swing_profit,
                "lot_allocations": explicit_allocs,
                "matched_lots": matched_lots,
            }
            p["sales"][t["id"]] = sale_info
            p["sell_orders"].append({
                "id": t["id"],
                "trade_date": t["trade_date"],
                "symbol": t["symbol"],
                "quantity": t["quantity"],
                "price": t["price"],
                "fee": t["fee"],
                "note": t.get("note") or "",
                **sale_info,
            })
            p["cost"] -= avg * t["quantity"]
            p["quantity"] -= t["quantity"]
            if p["quantity"] < EPS:
                p["quantity"], p["cost"], p["lots"] = 0.0, 0.0, []
                p["_fifo_orders"] = []
                p["_cycle_net_cash"] = 0.0
                for bo in p["buy_orders"]:
                    bo["_closed_qty"] += bo["open_qty"]
                    bo["_fifo_closed_qty"] += bo["fifo_open_qty"]
                    bo["open_qty"] = 0.0
                    bo["fifo_open_qty"] = 0.0
        elif t["side"] == "split":
            ratio = float(t["price"])
            if ratio <= 0:
                problems.append(f"{t['trade_date']} {t['symbol']}: invalid split ratio {ratio:g}")
                continue
            if p["quantity"] > EPS:
                p["quantity"] *= ratio
                for lot in p["lots"]:
                    lot[0] *= ratio
                    lot[1] /= ratio
                for bo in p["buy_orders"]:
                    bo["open_qty"] *= ratio
                    bo["_closed_qty"] *= ratio
                    bo["fifo_open_qty"] *= ratio
                    bo["_fifo_closed_qty"] *= ratio
                    bo["unit_cost"] /= ratio
                    bo["split_factor"] = bo.get("split_factor", 1.0) * ratio
        elif t["side"] == "dividend":
            p["dividends"] += t["price"] - t["fee"]
            if p["quantity"] > EPS:
                p["_cycle_net_cash"] -= t["price"] - t["fee"]
        else:   # fee
            p["realized"] -= t["price"] + t["fee"]
            p["fifo_realized"] -= t["price"] + t["fee"]
            p["swing_realized"] -= t["price"] + t["fee"]
            p["fees"] += t["price"]
            if p["quantity"] > EPS:
                p["_cycle_net_cash"] += t["price"] + t["fee"]
    for p in pos.values():
        p.pop("_buy_by_id", None)
        p.pop("_fifo_orders", None)
        cycle_net_cash = p.pop("_cycle_net_cash", 0.0)
        p["avg_cost"] = p["cost"] / p["quantity"] if p["quantity"] > EPS else None
        p["fifo_cost"] = sum(q * c for q, c in p["lots"])
        p["fifo_avg_cost"] = p["fifo_cost"] / p["quantity"] if p["quantity"] > EPS else None
        p["lots"] = [{"quantity": q, "unit_cost": c} for q, c in p["lots"]]
        for bo in p["buy_orders"]:
            bo["open_qty"] = round(bo["open_qty"], 8)
            bo["closed_qty"] = round(max(0.0, bo.pop("_closed_qty", 0.0)), 8)
            bo["status"] = "closed" if bo["open_qty"] <= SNAP_EPS else ("partial" if bo["closed_qty"] > SNAP_EPS else "open")
            bo["realized_pnl"] = round(bo["realized_pnl"], 4)
            bo["fifo_open_qty"] = round(bo["fifo_open_qty"], 8)
            bo["fifo_closed_qty"] = round(max(0.0, bo.pop("_fifo_closed_qty", 0.0)), 8)
            bo["fifo_status"] = "closed" if bo["fifo_open_qty"] <= SNAP_EPS else ("partial" if bo["fifo_closed_qty"] > SNAP_EPS else "open")
            bo["fifo_realized_pnl"] = round(bo["fifo_realized_pnl"], 4)
            bo["split_factor"] = round(bo.get("split_factor", 1.0), 8)
        p["open_lots_cost"] = sum(bo["open_qty"] * bo["unit_cost"] for bo in p["buy_orders"] if bo["open_qty"] > SNAP_EPS)
        p["open_lots_avg"] = p["open_lots_cost"] / p["quantity"] if p["quantity"] > EPS else None
        p["breakeven_price"] = max(0.0, cycle_net_cash / p["quantity"]) if p["quantity"] > EPS else None
        p["raw_breakeven_price"] = cycle_net_cash / p["quantity"] if p["quantity"] > EPS else None
    return pos, problems


# ---------------------------------------------------------------- quotes

def _money(s) -> Optional[float]:
    if s in (None, "", "N/A"):
        return None
    try:
        return float(str(s).replace("$", "").replace(",", "").replace("+", "").replace("%", "").strip())
    except ValueError:
        return None


REQUEST_TIMEOUT = 10        # seconds per socket operation
REQUEST_DEADLINE = 20       # seconds for the whole request
# On 2026-11-10 Nasdaq started answering every request from Python with 403 (curl from the same
# machine still got 200) after pre-market polling at 5 s. A 403 stops all Nasdaq requests for
# NASDAQ_BLOCK_SECONDS so the block is not fed; quotes come from CNBC meanwhile (fetch_quotes_cnbc).
NASDAQ_HOST = "api.nasdaq.com"
NASDAQ_BLOCK_SECONDS = 600
# On 2026-12-17 Nasdaq stopped answering instead of refusing: HTTP/2 resets and read timeouts. Every
# regular-session round waited 20-40 s on it before CNBC answered in 0.2 s, and the page sat on
# "Updating quotes…". A timeout or dropped connection now pauses Nasdaq too, for NASDAQ_STALL_SECONDS.
NASDAQ_STALL_SECONDS = 1800
# It was still not answering four days later, and each retry every 30 minutes cost the next quote round
# or chart 10-20 s. Each stall in a row doubles the pause, up to NASDAQ_STALL_MAX_SECONDS; any answer,
# even an HTTP error, resets the count (2026-12-21).
NASDAQ_STALL_MAX_SECONDS = 12 * 3600
_nasdaq_block = {"until": 0.0, "stalls": 0}


class NasdaqBlocked(RuntimeError):
    pass


def nasdaq_blocked() -> bool:
    return time.time() < _nasdaq_block["until"]


def _get_json(url: str) -> Dict[str, Any]:
    """The socket timeout only bounds each read: a server dribbling bytes kept one quote request
    alive for 15+ minutes on 2026-11-10 and with it every later refresh. The body is read in
    pieces against a wall-clock deadline instead."""
    nasdaq = urllib.parse.urlsplit(url).hostname == NASDAQ_HOST
    if nasdaq and nasdaq_blocked():
        raise NasdaqBlocked("Nasdaq paused (refused or not answering this client)")
    req = urllib.request.Request(url, headers=HEADERS)
    deadline = time.monotonic() + REQUEST_DEADLINE
    try:
        resp = urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT)
        with resp:
            parts = []
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no complete reply within {REQUEST_DEADLINE}s")
                chunk = resp.read1(65536)
                if not chunk:
                    break
                parts.append(chunk)
    except urllib.error.HTTPError as e:
        if nasdaq:
            _nasdaq_block["stalls"] = 0
            if e.code == 403:
                _nasdaq_block["until"] = time.time() + NASDAQ_BLOCK_SECONDS
        raise
    except (OSError, http.client.HTTPException):
        # timeouts, resets and refused connections (URLError is an OSError); other HTTP errors are verdicts
        if nasdaq:
            _nasdaq_stalled()
        raise
    if nasdaq:
        _nasdaq_block["stalls"] = 0
    return json.loads(b"".join(parts))


def _nasdaq_stalled() -> None:
    """Pause Nasdaq after a stall, twice as long as the last time if it stalled again on the first try
    after that pause. Requests already waiting when the pause began fail too; they leave it as it is."""
    now = time.time()
    if now < _nasdaq_block["until"]:
        return
    stalls = _nasdaq_block.get("stalls", 0) + 1
    _nasdaq_block["stalls"] = stalls
    _nasdaq_block["until"] = now + min(NASDAQ_STALL_SECONDS * 2 ** (stalls - 1), NASDAQ_STALL_MAX_SECONDS)


def _nasdaq(symbol: str, endpoint: str, cls: str) -> Optional[Dict[str, Any]]:
    url = NASDAQ.format(sym=urllib.parse.quote(symbol.replace(".", "/")), endpoint=endpoint, cls=cls)
    if endpoint == "extended-trading":
        url += "&markettype=post"
    d = _get_json(url)
    return d.get("data") if (d.get("status") or {}).get("rCode") == 200 else None


# Once after-hours trading ends (20:00 ET) the info reply drops the after-hours price and shows the
# regular close again until pre-market: on 2026-10-28 at 21:12 ET GOOGL read $324.89 there while it
# had last traded at $292.50 after hours (-10%), so a holding refreshed after 20:00 showed the close
# and one refreshed before showed the after-hours price. While closed, the last after-hours trade
# comes from the extended-trading page instead, which keeps it until the next session starts.
POST_CLOSE_TRADES = 10           # the median of the last trades, so one odd-lot print cannot set it
_DATE_RE = re.compile(r"[A-Z][a-z]{2} \d{1,2}, \d{4}")


def _parse_mdy(text: str) -> Optional[date]:
    m = _DATE_RE.search(text or "")
    if not m:
        return None
    try:
        return datetime.strptime(m.group(), "%b %d, %Y").date()
    except ValueError:
        return None


def _post_close_price(ext: Optional[Dict[str, Any]], primary: Dict[str, Any]) -> Optional[float]:
    """The last after-hours price from an extended-trading reply, or None when there is none or
    it belongs to another day than the regular close in `primary`."""
    if not isinstance(ext, dict):
        return None
    updated = _parse_mdy(" ".join(ext.get("lastUpdateInfo") or []))
    closed = _parse_mdy(str(primary.get("lastTradeTimestamp") or ""))
    if not updated or not closed or updated != closed:
        return None
    rows = ((ext.get("tradeDetailTable") or {}).get("rows") or [])[:POST_CLOSE_TRADES]
    prices = sorted(p for p in (_money(r.get("price")) for r in rows) if p)
    if prices:
        return prices[len(prices) // 2]
    info_rows = (ext.get("infoTable") or {}).get("rows") or []
    return _money(str(info_rows[0].get("consolidated") or "").split(" ")[0]) if info_rows else None


def _post_close_cutoff(now: Optional[datetime] = None) -> float:
    """Epoch seconds of the end of after-hours (20:00 ET, 17:00 after an early close) on the latest
    trading day."""
    t = (now or datetime.now(US_EAST)).astimezone(US_EAST)
    d = trading_day(t)
    return datetime(d.year, d.month, d.day, us_calendar.post_end_hour(d), 0, tzinfo=US_EAST).timestamp()


def session_now(now: Optional[datetime] = None) -> str:
    """US equity session by the clock and the market calendar (a holiday is closed like a weekend; an
    early-close day ends at 13:00 ET); Nasdaq's own status wins when known. Since 2026-12-06 the overnight
    session runs from 21:00 ET the evening before a trading day to 04:00; 20:00-21:00 is the only pause."""
    t = (now or datetime.now(US_EAST)).astimezone(US_EAST)
    d, hm = t.date(), t.hour * 60 + t.minute
    if hm >= us_calendar.OVERNIGHT_OPEN_HOUR * 60:
        return "overnight" if us_calendar.is_trading_day(date.fromordinal(d.toordinal() + 1)) else "closed"
    if not us_calendar.is_trading_day(d):
        return "closed"
    close = us_calendar.close_hour(d) * 60
    if hm < us_calendar.PRE_OPEN_HOUR * 60:
        return "overnight"
    if hm < 9 * 60 + 30:
        return "pre"
    if hm < close:
        return "regular"
    if hm < close + us_calendar.POST_HOURS * 60:
        return "post"
    return "closed"


def overnight_open(day: date) -> datetime:
    """When trading day `day`'s overnight session opens: 21:00 ET the calendar day before."""
    prev = date.fromordinal(day.toordinal() - 1)
    return datetime(prev.year, prev.month, prev.day, us_calendar.OVERNIGHT_OPEN_HOUR, tzinfo=US_EAST)


def seconds_until_next_session(now: Optional[datetime] = None) -> int:
    """Seconds until the next session opens. Every trading day starts with its overnight session, so
    from a pause, a weekend or a holiday that is 21:00 ET the evening before the next trading day."""
    t = (now or datetime.now(US_EAST)).astimezone(US_EAST)
    d = us_calendar.next_trading_day(t.date()) if us_calendar.is_trading_day(t.date()) else t.date()
    while not us_calendar.is_trading_day(d) or overnight_open(d) <= t:
        d = us_calendar.next_trading_day(d)
    return max(60, int((overnight_open(d) - t).total_seconds()))


def fetch_quote(symbol: str, asset_class: Optional[str] = None, known_prev_close: Optional[float] = None) -> Dict[str, Any]:
    """One live quote from Nasdaq. Raises on failure (the caller falls back to the stored one).

    Each Nasdaq call takes 1-3 s (measured 2026-10-20), so the calls run in parallel rather than
    one after another: the price and the previous close together, and when the asset class is
    not known yet, the stock and ETF variants together (sequentially an ETF took 6.5 s).
    The previous close changes once a day; a caller that already has today's passes it in."""
    classes = [asset_class] if asset_class else ["stocks", "etf"]
    calls = [(cls, "info") for cls in classes]
    if known_prev_close is None:
        calls += [(cls, "summary") for cls in classes]
    if session_now() == "closed":
        calls += [(cls, "extended-trading") for cls in classes]

    def call(item):
        cls, ep = item
        reply = None
        for _ in range(STALE_RETRIES if ep == "info" else 1):
            try:
                reply = _nasdaq(symbol, ep, cls)
            except Exception:  # noqa: BLE001 - a failed variant is simply not the answer
                reply = None
            if ep != "info" or not _frozen_reply(reply):
                break
        return item, reply

    with ThreadPoolExecutor(max_workers=len(calls)) as ex:
        replies = dict(ex.map(call, calls))
    for cls in classes + [c for c in ("stocks", "etf") if c not in classes]:
        info = replies.get((cls, "info"))
        if (cls, "info") not in replies and asset_class:
            info = call((cls, "info"))[1]          # the remembered class stopped answering
        if not info or not info.get("primaryData"):
            continue
        primary, secondary = info["primaryData"], info.get("secondaryData") or {}
        status = str(info.get("marketStatus") or "").strip().lower()
        session = _STATUS_TO_SESSION.get(status, session_now())
        prev_close = known_prev_close
        if prev_close is None:
            summary = replies.get((cls, "summary")) or {}
            prev_close = _money(((summary.get("summaryData") or {}).get("PreviousClose") or {}).get("value"))
        regular_price = _money(secondary.get("lastSalePrice"))
        prev_close = _prev_close_from_info(session, primary, secondary) or prev_close
        if _frozen_reply(info):
            raise StaleQuote(f"{symbol}: Nasdaq kept answering from a stale copy")
        price = _money(primary.get("lastSalePrice"))
        if price is None:
            raise ValueError(f"{symbol}: no price in Nasdaq reply")
        price, price_basis = _sane_extended_price(price, session, _money(primary.get("bidPrice")), _money(primary.get("askPrice")))
        session_change, session_change_pct = _money(primary.get("netChange")), _money(primary.get("percentageChange"))
        ext_reply = replies.get((cls, "extended-trading")) if session == "closed" else None
        if isinstance(ext_reply, dict):
            ext_d = _parse_mdy(" ".join(ext_reply.get("lastUpdateInfo") or []))
            pri_d = _parse_mdy(str(primary.get("lastTradeTimestamp") or ""))
            if ext_d and pri_d and ext_d > pri_d:
                raise StaleQuote(f"{symbol}: Nasdaq info ({pri_d}) is behind extended-trading ({ext_d})")
        post = _post_close_price(ext_reply, primary) if session == "closed" else None
        if post is not None:
            # Same shape as an after-hours quote: the regular close beside the price, the day measured
            # from the close before it, and the after-hours move as the session change.
            regular_price, close = price, price
            if session_change is not None:
                prev_close = round(close - session_change, 4)
            price, price_basis = post, "post_close"
            session_change = round(post - close, 4)
            session_change_pct = round(session_change / close * 100, 4) if close else None
            regular_time = primary.get("lastTradeTimestamp")
        else:
            regular_time = secondary.get("lastTradeTimestamp")
        return {
            "symbol": symbol, "asset_class": cls, "name": info.get("companyName") or symbol,
            "price": price, "session": session, "market_status": info.get("marketStatus"),
            "trade_time": primary.get("lastTradeTimestamp"),
            "session_change": session_change, "session_change_pct": session_change_pct,
            # During pre-market / after-hours Nasdaq puts the regular session's last price here.
            "regular_price": regular_price, "regular_time": regular_time,
            # A previous close read while the market is closed (overnight, after midnight ET) may
            # be the stale one above, so it is not reused for the rest of the ET day.
            "prev_close": prev_close,
            "prev_close_date": datetime.now(US_EAST).date().isoformat() if session != "closed" else None,
            "source": "nasdaq",
            "price_basis": price_basis, "volume": _money(primary.get("volume")),
        }
    raise ValueError(f"Nasdaq: symbol {symbol} not found")


# Nasdaq answers from several servers and one of them can be frozen: on 2026-10-21 at 9:50 ET it
# kept returning INTC $91.215 with bid/ask "N/A" and volume stuck at 10,644,128 while live replies
# had a bid/ask and a volume of 13.7M, and the lastTradeTimestamp looked current either way. During
# the regular session a live reply always carries a quote, so one without it is retried, and a batch
# row whose volume went backwards is fetched again on its own.
STALE_RETRIES = 3


class StaleQuote(ValueError):
    pass


# Nasdaq's summary PreviousClose is not reliable: some servers still answer with the day before
# yesterday's close. On 2026-10-23 it gave the 10-21 closes in pre-market (day P&L -1,600 instead
# of +200, the 10-22 drop counted twice) and again for INTC / STX / WDC after hours, while other
# replies had the right 10-22 values. The info reply carries the baseline itself, consistently
# with its own price: regular = last - change; after hours the regular session's last and change
# are in secondaryData; pre-market secondaryData holds yesterday's regular close. The summary is
# only the fallback (closed market, or a reply without these fields).
def _prev_close_from_info(session: str, primary: Dict[str, Any], secondary: Dict[str, Any]) -> Optional[float]:
    if session == "pre":
        # Pre-market primaryData is this morning's price and its change against the last close, a
        # consistent pair. secondaryData's "last close" is not: GOOGL on 2026-10-26 alternated
        # between $320.21 (-4.01, the 10-23 close) and $322.35 (+2.14, a stale replica) from one
        # reply to the next, both labelled "Closed at Oct 23 4:00 PM", so the day change flipped
        # between +0.6% and -0.0%. It is only the fallback.
        last, change = _money(primary.get("lastSalePrice")), _money(primary.get("netChange"))
        if last is not None and change is not None:
            return round(last - change, 4)
        return _money(secondary.get("lastSalePrice"))
    src = primary if session == "regular" else secondary if session == "post" else None
    if not src:
        return None
    last, change = _money(src.get("lastSalePrice")), _money(src.get("netChange"))
    if last is None or change is None:
        return None
    return round(last - change, 4)


# A second kind of bad replica, in every session: on 2026-11-03 in pre-market about a third of the
# info replies for TSM / MU / INTC / PLTR / SKHY were marked "Closed", had no bid/ask, yesterday's
# close as the price, a wrong change (MU -51.15 against +23.9) and a trade time of "Apr 2, 2027".
# The holdings then jumped between the pre-market price and yesterday's close from one refresh to
# the next. No real trade is dated after today, so such a reply is retried like the frozen one.
def _future_dated(ts: Any, now: Optional[datetime] = None) -> bool:
    m = _DATE_RE.search(str(ts or ""))
    if not m:
        return False
    try:
        d = datetime.strptime(m.group(), "%b %d, %Y").date()
    except ValueError:
        return False
    return d > (now or datetime.now(US_EAST)).astimezone(US_EAST).date()


def _frozen_reply(info: Optional[Dict[str, Any]]) -> bool:
    if not info or not info.get("primaryData"):
        return False
    if _future_dated(info["primaryData"].get("lastTradeTimestamp")):
        return True
    status = str(info.get("marketStatus") or "").strip().lower()
    if _STATUS_TO_SESSION.get(status) != "regular":
        return False
    p = info["primaryData"]
    return _money(p.get("bidPrice")) is None and _money(p.get("askPrice")) is None


# Pre-market / after-hours trading is thin and Nasdaq reports odd-lot and out-of-sequence prints as
# the last sale: TSM after hours on 2026-10-20 went $430.50, $430.40, then $399.55 (-6%) while the
# quote stayed $430.00 / $430.50. Outside the regular session the last sale is therefore checked
# against the quote and replaced by the bid/ask midpoint when it falls outside it.
EXT_QUOTE_TOLERANCE = 0.005      # a print up to 0.5% outside the bid/ask still counts
EXT_MAX_SPREAD = 0.02            # a quote wider than 2% of its midpoint is too thin to judge by


def _sane_extended_price(price: float, session: str, bid: Optional[float], ask: Optional[float]):
    if session not in EXTENDED or not bid or not ask or bid <= 0 or ask < bid:
        return price, "last"
    mid = (bid + ask) / 2
    if (ask - bid) / mid > EXT_MAX_SPREAD:
        return price, "last"
    if bid * (1 - EXT_QUOTE_TOLERANCE) <= price <= ask * (1 + EXT_QUOTE_TOLERANCE):
        return price, "last"
    return round(mid, 4), "mid"


# Regular session: one request for many symbols. Nasdaq's site watchlist endpoint answered 20 of
# 22 symbols in 1.7 s (2026-10-20) where per-symbol calls took 5-8 s for the same set. Whether it
# carries pre-market / after-hours prices is not verified yet, so those sessions stay per-symbol.
BATCH_SIZE = 25
_BATCH_MISSES: set = set()        # symbols the batch reply left out; fetched per symbol in parallel
_BATCH_STATUS = {"market open": "regular", "pre market": "pre", "pre-market": "pre", "after hours": "post",
                 "after-hours": "post", "market closed": "closed", "closed": "closed",
                 "overnight": "overnight", "overnight trading": "overnight"}


EXT_JUMP = 0.03                  # an unconfirmed extended-hours move larger than this waits one refresh


def _hold_back_jump(new: Dict[str, Any], old: Dict[str, Any]) -> Dict[str, Any]:
    """Outside the regular session, when no bid/ask vouched for the price, a jump of more than
    EXT_JUMP from the previous price is shown only once the next refresh confirms it."""
    if new.get("session") not in EXTENDED or new.get("price_basis") == "mid" or not old.get("price"):
        return new
    prev, cand = old["price"], new["price"]
    if abs(cand - prev) / prev <= EXT_JUMP:
        return {**new, "pending_jump": None}
    pending = old.get("pending_jump")
    if pending and abs(cand - pending) / pending <= 0.01:      # second sighting of the same level: real
        return {**new, "pending_jump": None}
    return {**new, "price": prev, "pending_jump": cand, "price_basis": "held"}


def fetch_quotes_batch(items: List[tuple]) -> Dict[str, Dict[str, Any]]:
    """{symbol: quote} for [(symbol, asset_class or None)], via the watchlist endpoint.
    Symbols missing from the reply are simply absent; the caller fetches them one by one."""
    def chunk_fetch(chunk):
        qs = "&".join("symbol=" + urllib.parse.quote(f"{s.lower().replace('.', '/')}|{cls or 'stocks'}") for s, cls in chunk)
        d = _get_json("https://api.nasdaq.com/api/quote/watchlist?" + qs)
        return d.get("data") or [] if (d.get("status") or {}).get("rCode") == 200 else []

    chunks = [items[i:i + BATCH_SIZE] for i in range(0, len(items), BATCH_SIZE)]
    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(chunks))) as ex:
        for part in ex.map(chunk_fetch, chunks):
            rows += part
    today = datetime.now(US_EAST).date().isoformat()
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        sym = str(r.get("symbol") or "").upper().replace("/", ".")
        price = _money(r.get("lastSalePrice"))
        if not sym or price is None or _future_dated(r.get("lastTradeTimestamp")):
            continue                               # a bad replica's row: fetched per symbol instead
        status = str(r.get("marketStatus") or "").strip().lower()
        prev = r.get("previousClosePrice")
        out[sym] = {
            "symbol": sym, "asset_class": "etf" if str(r.get("assetClass") or "").upper() == "ETF" else "stocks",
            "name": r.get("companyName") or sym, "price": price,
            "session": _BATCH_STATUS.get(status, session_now()), "market_status": r.get("marketStatus"),
            "trade_time": r.get("lastTradeTimestamp"),
            "session_change": _money(r.get("netChange")), "session_change_pct": _money(r.get("percentageChange")),
            "regular_price": None, "regular_time": None,
            "prev_close": _money(prev) if prev is not None else None, "prev_close_date": today, "source": "nasdaq-batch",
            "volume": _money(r.get("volume")),
        }
    return out


CNBC_URL = ("https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol?symbols={syms}"
            "&requestMethod=itv&noform=1&partnerId=2&fund=1&exthrs=1&output=json")
_CNBC_EXT_TYPES = ("PRE_MKT", "POST_MKT")


def fetch_quotes_cnbc(items: List[tuple]) -> Dict[str, Dict[str, Any]]:
    """{symbol: quote} in fetch_quote's shape from CNBC, for [(symbol, asset_class or None)] in one
    request: the fallback when Nasdaq does not answer. `last` is the regular session's price (dated
    by last_time); a pre-market / after-hours trade is in ExtendedMktQuote, used when it is from today.
    The session comes from the clock: CNBC says REG_MKT for a stock without a pre-market trade yet."""
    if not items:
        return {}
    d = _get_json(CNBC_URL.format(syms=urllib.parse.quote("|".join(s for s, _ in items))))
    rows = {str(q.get("symbol") or "").upper(): q
            for q in ((d.get("FormattedQuoteResult") or {}).get("FormattedQuote")) or []}
    today = datetime.now(US_EAST).date().isoformat()
    session = session_now()
    night_open = overnight_open(trading_day()) if session in ("overnight", "pre") else None
    out: Dict[str, Dict[str, Any]] = {}
    for s, cls in items:
        q = rows.get(s.upper()) or {}
        last = _money(q.get("last"))
        if str(q.get("code")) != "0" or last is None:
            continue
        change, change_pct = _money(q.get("change")), _money(q.get("change_pct"))
        last_date = str(q.get("last_time") or "")[:10]
        traded_today = last_date == today
        # Before today's open `last` is yesterday's close, the baseline itself; after it (and while
        # closed overnight / on weekends / on holidays), `last` is the latest regular close and
        # `last - change` is the prior regular close. In the overnight session `last` is the previous
        # trading day's close, the baseline of the day the session leads into.
        prev_close = round(last - change, 4) if (traded_today or session == "closed") and change is not None else last
        ext = q.get("ExtendedMktQuote") or {}
        ext_price = _money(ext.get("last"))
        ext_date = str(ext.get("last_time") or "")[:10]
        post_close = (ext_price is not None and ext.get("type") == "POST_MKT"
                      and (ext_date == today or (bool(ext_date) and ext_date == last_date)))
        if session == "overnight":
            # A trade since the session opened, whatever CNBC calls it; until there is one, the last
            # after-hours close stands, as when closed.
            night = ext_price is not None and _overnight_trade(ext, night_open, last_date)
            use_ext, closing = night or post_close, not night and post_close
        elif session == "closed":
            use_ext = closing = post_close
        else:
            # in pre-market, the night's last trade stands until the first pre-market one
            use_ext = (session != "regular" and ext_price is not None
                       and ((ext.get("type") in _CNBC_EXT_TYPES and ext_date == today)
                            or (session == "pre" and _overnight_trade(ext, night_open, last_date))))
            closing = False
        if use_ext:
            price, s_change, s_pct = ext_price, _money(ext.get("change")), _money(ext.get("change_pct"))
            regular_price, regular_time, trade_time = last, q.get("last_time"), ext.get("last_time")
        else:
            price, regular_time, trade_time = last, None, q.get("last_time")
            s_change, s_pct = (change, change_pct) if session in ("regular", "closed") or traded_today else (None, None)
            regular_price = last if session in EXTENDED else None
        out[s] = {
            "symbol": s, "asset_class": cls or "stocks", "name": q.get("name") or s,
            "price": price, "session": session, "market_status": q.get("curmktstatus"),
            "trade_time": trade_time, "session_change": s_change, "session_change_pct": s_pct,
            "regular_price": regular_price, "regular_time": regular_time,
            "prev_close": prev_close, "prev_close_date": today if session not in ("closed", "overnight") else None,
            "source": "cnbc", "price_basis": "post_close" if closing else "last",
            "volume": _money(q.get("volume")),
        }
    return out


def _cnbc_time(value: Any) -> Optional[datetime]:
    """CNBC's last_time as a datetime when it has the time of day ("2026-11-20T19:59:56.599-0500");
    None when it is a bare date ("2026-12-04", as on 2026-12-06) or missing."""
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            return datetime.strptime(str(value or ""), fmt)
        except ValueError:
            continue
    return None


# What CNBC calls an overnight trade is not known before the first session (2026-12-06), and on that
# Sunday its ExtendedMktQuote for AAPL / TSM was Friday's pre-market dated Saturday. So an extended quote
# counts as overnight only when it is from after the session opened: by its time when it has one, else
# by its date (on or after the opening evening), and an after-hours quote from the last regular session's
# own day is that session's close, not a night trade.
def _overnight_trade(ext: Dict[str, Any], opened: Optional[datetime], last_date: str) -> bool:
    if opened is None:
        return False
    ts = _cnbc_time(ext.get("last_time"))
    if ts is not None:
        return ts >= opened
    d = str(ext.get("last_time") or "")[:10]
    if not d or d < opened.date().isoformat():
        return False
    return not (ext.get("type") == "POST_MKT" and d == last_date)


# Per-symbol Nasdaq requests in one round are capped, and a symbol is asked on its own at most once
# per SINGLE_MIN_SECONDS (regular-session re-checks of a batch row that looked frozen, symbols the
# batch leaves out). What is left over goes to CNBC in one request.
SINGLE_MAX_PER_ROUND = 4
SINGLE_MIN_SECONDS = 30
_single_last: Dict[str, float] = {}


def _take_singles(cands: List[tuple], budget: List[int]) -> List[tuple]:
    now, picked = time.time(), []
    for t in cands:
        if budget[0] <= 0:
            break
        if now - _single_last.get(t[0], 0.0) < SINGLE_MIN_SECONDS:
            continue
        _single_last[t[0]] = now
        budget[0] -= 1
        picked.append(t)
    return picked


def get_quotes(symbols: List[str], force: bool = False, path: Optional[Path] = None,
               cached_only: bool = False, ttl_by_symbol: Optional[Dict[str, float]] = None) -> Dict[str, Dict[str, Any]]:
    """_get_quotes_raw plus the day's reference price on every quote (see ref_prices); cached_only
    never fetches one either."""
    out = _get_quotes_raw(symbols, force=force, path=path, cached_only=cached_only, ttl_by_symbol=ttl_by_symbol)
    refs = ref_prices(list(out), path=path, fetch=not cached_only)
    return {s: _with_ref(q, refs.get(s)) for s, q in out.items()}


def _get_quotes_raw(symbols: List[str], force: bool = False, path: Optional[Path] = None,
                    cached_only: bool = False, ttl_by_symbol: Optional[Dict[str, float]] = None) -> Dict[str, Dict[str, Any]]:
    """Quotes for the symbols, refreshed when older than their session's TTL; on any failure
    the last stored quote is served with stale=True and the error attached.

    cached_only: no network at all. Stored quotes are served as they are and a symbol never
    quoted comes back with pending=True. Used after a save, which must answer in milliseconds;
    the page fetches live prices right after."""
    if not symbols:
        return {}
    conn = _conn(path)
    try:
        stored = {r["symbol"]: dict(r) for r in conn.execute(
            f"SELECT * FROM quotes WHERE symbol IN ({','.join('?' * len(symbols))})", symbols)}
    finally:
        conn.close()
    now, clock_session = time.time(), session_now()
    closed_cutoff = _post_close_cutoff() if clock_session == "closed" else 0.0
    out: Dict[str, Dict[str, Any]] = {}
    todo = []
    for s in symbols:
        row = stored.get(s)
        if row:
            q = json.loads(row["data"])
            ttl = (ttl_by_symbol or {}).get(s, refresh_interval(clock_session, QUOTE_TTL) or 60)
            pre_close_stale = clock_session == "closed" and row["fetched_at"] < closed_cutoff
            if cached_only or (not force and not pre_close_stale and now - row["fetched_at"] < ttl):
                out[s] = {**q, "fetched_at": row["fetched_at"], "stale": False}
                continue
        known = None
        if row:
            q = json.loads(row["data"])
            if q.get("prev_close_date") == datetime.now(US_EAST).date().isoformat():
                known = q.get("prev_close")
        if cached_only:
            out[s] = {"symbol": s, "price": None, "stale": False, "pending": True}
            continue
        todo.append((s, row["asset_class"] if row else None, known))

    def work(item):
        s, cls, known = item
        try:
            return s, fetch_quote(s, cls, known), None
        except Exception as e:  # noqa: BLE001
            return s, None, f"{type(e).__name__}: {e}"

    results = []
    cnbc_tried = False
    if todo and clock_session in EXTENDED + ("closed",):
        # Overnight / pre-market / after hours / closed: CNBC first, one request for every symbol; it returns
        # the exact final 19:59 ET after-hours close in ExtendedMktQuote even overnight and on
        # weekends, avoiding Nasdaq's stale-replica info replies and per-symbol rate limits.
        cnbc_tried = True
        try:
            first = fetch_quotes_cnbc([(s, cls) for s, cls, _ in todo])
        except Exception:  # noqa: BLE001 - Nasdaq below is still tried
            first = {}
        results = [(s, first[s], None) for s, _, _ in todo if first.get(s)]
    done = {s for s, _, _ in results}
    nasdaq_todo = [] if nasdaq_blocked() else [t for t in todo if t[0] not in done]
    budget = [SINGLE_MAX_PER_ROUND]
    with ThreadPoolExecutor(max_workers=12) as ex:
        if nasdaq_todo and clock_session == "regular":
            # Symbols the batch endpoint has left out before (SPY, WDC on 2026-10-20) start their
            # per-symbol fetch alongside the batch instead of after it.
            known_missing = _take_singles([t for t in nasdaq_todo if t[0] in _BATCH_MISSES], budget)
            early = [ex.submit(work, t) for t in known_missing]
            asked = [t for t in nasdaq_todo if t[0] not in _BATCH_MISSES]
            try:
                batch = fetch_quotes_batch([(s, cls) for s, cls, _ in asked]) if asked else {}
            except Exception:  # noqa: BLE001 - the per-symbol path below covers everything then
                batch = {}
            # A row whose volume has not grown since the stored quote came from the frozen copy
            # (a live regular session trades within seconds; a thin stock just costs one extra call).
            def older(s):
                prev = json.loads(stored[s]["data"]).get("volume") if stored.get(s) else None
                new = batch[s].get("volume")
                return bool(prev and new and new <= prev)
            behind = {s for s in batch if older(s)}
            results += [(s, batch[s], None) for s, _, _ in asked if s in batch and s not in behind]
            late = [t for t in asked if t[0] not in batch or t[0] in behind]
            if batch:                                   # an empty reply is an outage, not a verdict
                _BATCH_MISSES.update(t[0] for t in late if t[0] not in batch)
            results += [f.result() for f in early] + list(ex.map(work, _take_singles(late, budget)))
        else:
            results += list(ex.map(work, _take_singles(nasdaq_todo, budget)))
    # Whatever Nasdaq did not price (blocked, failed, not found, over the per-symbol budget) is
    # asked of CNBC in one request, unless CNBC already answered first.
    by_sym = {s: (s, q, err) for s, q, err in results}
    missing = [(s, cls) for s, cls, _ in todo if not (by_sym.get(s) or (s, None, None))[1]]
    if missing:
        alt, alt_err = {}, None
        if not cnbc_tried:
            try:
                alt = fetch_quotes_cnbc(missing)
            except Exception as e:  # noqa: BLE001
                alt_err = f"CNBC {type(e).__name__}: {e}"
        for s, _ in missing:
            if alt.get(s):
                by_sym[s] = (s, alt[s], None)
            else:
                prev_err = (by_sym.get(s) or (s, None, "Nasdaq paused"))[2]
                by_sym[s] = (s, None, "; ".join(x for x in (prev_err, alt_err) if x) or None)
        results = list(by_sym.values())
    conn = _conn(path)
    try:
        for s, q, err in results:
            if q and stored.get(s):
                q = _hold_back_jump(q, json.loads(stored[s]["data"]))
            if q:
                conn.execute("INSERT INTO quotes(symbol, asset_class, data, fetched_at) VALUES (?, ?, ?, ?) "
                             "ON CONFLICT(symbol) DO UPDATE SET asset_class=excluded.asset_class, data=excluded.data, "
                             "fetched_at=excluded.fetched_at", (s, q["asset_class"], json.dumps(q), now))
                out[s] = {**q, "fetched_at": now, "stale": False}
            elif stored.get(s):
                out[s] = {**json.loads(stored[s]["data"]), "fetched_at": stored[s]["fetched_at"], "stale": True, "error": err}
            else:
                out[s] = {"symbol": s, "price": None, "stale": True, "error": err}
        conn.commit()
    finally:
        conn.close()
    return out


# ---------------------------------------------------------------- K-line charts
# 1D: the latest trading day's bars, from its overnight session (21:00 ET the evening before) to the end
# of after-hours. Longer ranges: daily OHLC, plus today's candle built from today's regular-session bars
# while it trades, since the daily rows stop at yesterday. CNBC first since 2026-12-21 (Nasdaq had not
# answered for four days and every retry cost the chart 10 s); Nasdaq only when CNBC has nothing.
#
# Bar sizes: a range asked for without one gets the first in CHART_INTERVALS, what the internal callers
# (risk budget, daily action, lot advice, hint scores) have always had: daily bars, 5-minute for 1d.
# The page asks for finer bars where CNBC keeps them: 1-minute bars go back ~30 days, 5-minute ~90,
# 30-minute ~30 and hourly ~3 months (measured 2026-12-21), so 6m, 1y and 5y stay daily.
CHART_RANGES = {"1d": None, "1w": 9, "1m": 31, "3m": 92, "6m": 183, "1y": 366, "5y": 1830}
CHART_INTERVALS = {"1d": ("5min", "1min"), "1w": ("5min",), "1m": ("1d", "30min"), "3m": ("1d", "1h"),
                   "6m": ("1d",), "1y": ("1d",), "5y": ("1d",)}
CNBC_INTERVAL = {"1min": "1M", "5min": "5M", "30min": "30M", "1h": "1H", "1d": "1D"}
INTERVAL_MINUTES = {"1min": 1, "5min": 5, "30min": 30, "1h": 60}
CHART_TTL = {"1min": 60, "5min": 60, "30min": 300, "1h": 300, "1d": 600}
WEEK_SESSIONS = 5           # trading days on the 1w chart
INTRADAY_BUCKET_MIN = 5


def _asset_class(symbol: str, path: Optional[Path] = None) -> Optional[str]:
    conn = _conn(path)
    try:
        row = conn.execute("SELECT asset_class FROM quotes WHERE symbol = ?", (symbol,)).fetchone()
    finally:
        conn.close()
    return row["asset_class"] if row else None


def _intraday(symbol: str, cls: str, minutes: int = INTRADAY_BUCKET_MIN) -> Dict[str, Any]:
    data = _nasdaq(symbol, "chart", cls + "&charttype=rs") or {}
    pts = [(p["x"] // 1000, float(p["y"]), float(p.get("w") or 0)) for p in data.get("chart") or [] if p.get("y") is not None]
    pts = _drop_spikes(pts)
    candles: List[Dict[str, Any]] = []
    step = minutes * 60
    for ts, price, vol in pts:
        b = ts - ts % step
        if candles and candles[-1]["time"] == b:
            c = candles[-1]
            c["high"], c["low"], c["close"] = max(c["high"], price), min(c["low"], price), price
            c["volume"] += vol
        else:
            candles.append({"time": b, "open": price, "high": price, "low": price, "close": price, "volume": vol})
    # Nasdaq's "x" is US-Eastern wall-clock time encoded as if it were UTC (the 4:00 AM point is
    # 04:00 UTC). Read it as UTC to get the ET clock; the chart shows it as ET the same way.
    for c in candles:
        c["session"] = _ts_session(c["time"])
    prev = _money(data.get("chartPrevClose")) if data.get("chartPrevClose") is not None else None
    return {"candles": candles, "prev_close": prev}


def _bar_session(hm: int, close_min: int = us_calendar.REGULAR_CLOSE_HOUR * 60) -> str:
    """The session of an intraday bar from its ET clock minute (overnight from 21:00 to 04:00, 2026-12-06);
    after an early close (13:00) the afternoon is after-hours."""
    if hm < us_calendar.PRE_OPEN_HOUR * 60 or hm >= us_calendar.OVERNIGHT_OPEN_HOUR * 60:
        return "overnight"
    return "pre" if hm < 570 else "post" if hm >= close_min else "regular"


def _ts_day(ts: int) -> date:
    """The trading day of a bar stamped with ET wall-clock time encoded as UTC: from 21:00 it is the next
    day's overnight session."""
    from datetime import timezone
    t = datetime.fromtimestamp(ts, timezone.utc)
    d = t.date()
    return date.fromordinal(d.toordinal() + 1) if t.hour >= us_calendar.OVERNIGHT_OPEN_HOUR else d


def _ts_session(ts: int) -> str:
    from datetime import timezone
    t = datetime.fromtimestamp(ts, timezone.utc)
    return _bar_session(t.hour * 60 + t.minute, us_calendar.close_hour(_ts_day(ts)) * 60)


def _day_axis(day: date) -> Dict[str, Any]:
    """The 1D chart's fixed time axis: the whole trading day, from its overnight session at 21:00 ET the
    evening before to the end of after-hours, split into its four sessions (ET wall-clock encoded as UTC,
    like the bars), so the chart fills in from the left as the day trades."""
    from datetime import timezone

    def at(d: date, hour: int, minute: int = 0) -> int:
        return int(datetime(d.year, d.month, d.day, hour, minute, tzinfo=timezone.utc).timestamp())
    eve = date.fromordinal(day.toordinal() - 1)
    close, post_end = us_calendar.close_hour(day), us_calendar.post_end_hour(day)
    bounds = [("overnight", at(eve, us_calendar.OVERNIGHT_OPEN_HOUR), at(day, us_calendar.PRE_OPEN_HOUR)),
              ("pre", at(day, us_calendar.PRE_OPEN_HOUR), at(day, 9, 30)),
              ("regular", at(day, 9, 30), at(day, close)),
              ("post", at(day, close), at(day, post_end))]
    return {"day": day.isoformat(), "start": bounds[0][1], "end": bounds[-1][2],
            "sessions": [{"session": s, "start": a, "end": b} for s, a, b in bounds]}


def _bar_day(t: str) -> str:
    """The trading day (YYYYMMDD) of a bar stamped YYYYMMDDHHMMSS in ET: a bar from 21:00 on is the next
    day's overnight session."""
    if int(t[8:10]) >= us_calendar.OVERNIGHT_OPEN_HOUR:
        return date.fromordinal(datetime.strptime(t[:8], "%Y%m%d").date().toordinal() + 1).strftime("%Y%m%d")
    return t[:8]


SPIKE = 0.02


def _drop_spikes(pts: List[tuple]) -> List[tuple]:
    """Remove isolated minute prints (the $411.51 among $429s at 4:55 PM): a point is dropped only
    when the minutes before it and the minutes after it agree with each other and it is more than
    SPIKE away from both. A real move changes the level on one side, so it is kept, and the first
    and last points (one side only) are never judged."""
    from statistics import median
    out = []
    for i, p in enumerate(pts):
        left = [q[1] for q in pts[max(0, i - 2):i]]
        right = [q[1] for q in pts[i + 1:i + 3]]
        if left and right:
            lm, rm = median(left), median(right)
            ref = (lm + rm) / 2
            if ref and abs(lm - rm) / ref <= SPIKE and abs(p[1] - lm) / lm > SPIKE and abs(p[1] - rm) / rm > SPIKE:
                continue
        out.append(p)
    return out


def _daily(symbol: str, cls: str, days: int) -> List[Dict[str, Any]]:
    today = datetime.now(US_EAST).date()
    frm = date.fromordinal(today.toordinal() - days)
    data = _nasdaq(symbol, f"historical", f"{cls}&fromdate={frm.isoformat()}&todate={today.isoformat()}&limit=9999") or {}
    rows = ((data.get("tradesTable") or {}).get("rows")) or []
    out = []
    for r in rows:
        try:
            d = datetime.strptime(r["date"], "%m/%d/%Y").date().isoformat()
        except (KeyError, ValueError):
            continue
        o, h, l, c = (_money(r.get(k)) for k in ("open", "high", "low", "close"))
        if None in (o, h, l, c):
            continue
        out.append({"time": d, "open": o, "high": h, "low": l, "close": c, "volume": _money(r.get("volume")) or 0})
    return sorted(out, key=lambda x: x["time"])


# Charts from CNBC when Nasdaq does not answer (blocked since 2026-11-10): real OHLC bars, 5-minute
# from 4:00 ET for the day and daily for the longer ranges. tradeTime is ET wall-clock time; it is
# encoded as if UTC, the convention Nasdaq's points use above, so the page reads both the same way.
CNBC_BARS_URL = "https://ts-api.cnbc.com/harmony/app/bars/{sym}/{interval}/{start}/{end}/adjusted/EST5EDT.json"


def _cnbc_bars(symbol: str, interval: str, start: date, end: date) -> List[Dict[str, Any]]:
    return _parse_cnbc_bars(_get_json(CNBC_BARS_URL.format(
        sym=urllib.parse.quote(symbol), interval=interval,
        start=start.strftime("%Y%m%d") + "000000", end=end.strftime("%Y%m%d") + "235959")))


def _parse_cnbc_bars(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for b in ((d.get("barData") or {}).get("priceBars")) or []:
        o, h, l, c = (_money(b.get(k)) for k in ("open", "high", "low", "close"))
        if None in (o, h, l, c) or not b.get("tradeTime"):
            continue
        out.append({"t": str(b["tradeTime"]), "open": o, "high": h, "low": l, "close": c, "volume": float(b.get("volume") or 0)})
    return out


# The bars behind CNBC's own quote-page charts: one URL per symbol and span, which CNBC usually answers
# from its cache in under a second, where a dated _cnbc_bars request took 3-10 s the first time each day
# (2026-12-21). 1D: the trading day's 1-minute bars from its overnight session (the same bars as
# _cnbc_bars 1M); 5D: 5-minute bars of the last five or so days; 1Y: two years of daily bars.
CNBC_CHART_URL = "https://ts-api.cnbc.com/harmony/app/charts/{span}.json?symbol={sym}"
CNBC_CHART_DAILY_DAYS = 366     # 1Y.json reaches back two years; ranges up to a year are cut from it


def _cnbc_chart(symbol: str, span: str) -> List[Dict[str, Any]]:
    """Bars of one of CNBC's quote-page charts. Its cache keeps an error reply for a minute (X-TTL 60): at
    the open on 2026-12-22 several symbols got "503 Backend fetch failed" over and over, and the slow
    dated bars behind it held charts up for tens of seconds. A reply without bars is asked once more with
    a query of its own, which passes the cache and reaches CNBC itself (0.4-3.5 s then)."""
    url = CNBC_CHART_URL.format(span=span, sym=urllib.parse.quote(symbol))
    bars = _parse_cnbc_bars(_get_json(url))
    if not bars:
        bars = _parse_cnbc_bars(_get_json(f"{url}&_={time.time_ns() // 1_000_000}"))
    return bars


def _as_candles(bars: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """CNBC intraday bars as chart candles with their session (ET wall-clock encoded as UTC). A stray
    print on a day that does not trade (one on Sunday 20:00, before the overnight session opens at 21:00,
    2026-12-21) is dropped: it would count as a trading day of its own."""
    from datetime import timezone
    out = []
    for b in bars:
        ts = int(datetime.strptime(b["t"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).timestamp())
        if not us_calendar.is_trading_day(_ts_day(ts)):
            continue
        out.append({"time": ts, "open": b["open"], "high": b["high"], "low": b["low"], "close": b["close"],
                    "volume": b["volume"], "session": _ts_session(ts)})
    return out


def _cnbc_candles(symbol: str, interval: str, start: date, end: date, retry: bool = True) -> List[Dict[str, Any]]:
    """Dated CNBC bars as candles. CNBC now and then answers an ordinary request with no bars at all (an
    hourly month, 2026-12-21), so an empty reply is asked once more."""
    bars = _cnbc_bars(symbol, CNBC_INTERVAL[interval], start, end)
    if not bars and retry:
        bars = _cnbc_bars(symbol, CNBC_INTERVAL[interval], start, end)
    return _as_candles(bars)


def _fold(candles: List[Dict[str, Any]], minutes: int) -> List[Dict[str, Any]]:
    """Merge candles into `minutes`-long ones on the ET clock, never across a session boundary."""
    step, out = minutes * 60, []
    for c in candles:
        b = c["time"] - c["time"] % step
        last = out[-1] if out else None
        if last and last["time"] == b and last["session"] == c["session"]:
            last["high"], last["low"], last["close"] = max(last["high"], c["high"]), min(last["low"], c["low"]), c["close"]
            last["volume"] += c["volume"]
        else:
            out.append({**c, "time": b})
    return out


def _extended_volume(symbol: str, candles: List[Dict[str, Any]], minutes: int) -> bool:
    """Real overnight / pre-market / after-hours volume (2026-12-21). CNBC's bars undercount the overnight
    session and pre-market (a half to a third of its quote) and carry junk prints after hours (one
    large-cap's after-hours minutes added up to 2.7B shares against 3.8M in its quote, near-multiples of
    one odd figure, with the real trades inside them). So a bar of an extended session takes its volume
    from the quote's per-minute readings (session_volume.minute_volumes) where they cover the whole bar
    (or it is the bar still trading); an after-hours bar they do not cover gets volume None (unknown,
    not drawn). A pre-market bar running
    into the regular session keeps CNBC's figure. Returns whether any after-hours volume is unknown."""
    from . import session_volume
    step, by_day, unknown = minutes * 60, {}, False
    now_et = session_volume._et_epoch(time.time())
    for c in candles:
        s = c.get("session")
        if s not in ("overnight", "pre", "post"):
            continue
        day = _ts_day(c["time"])
        if day not in by_day:
            try:
                by_day[day] = session_volume.minute_volumes(symbol, day)
            except Exception:  # noqa: BLE001 - no readings: as if none were taken
                by_day[day] = {}
            bounds = {x["session"]: x for x in _day_axis(day)["sessions"]}
            by_day[day]["_ends"] = {"am": bounds["pre"]["end"], "post": bounds["post"]["end"]}
        counter = "post" if s == "post" else "am"
        series, end = by_day[day].get(counter), by_day[day]["_ends"][counter]
        if counter == "am" and c["time"] + step > end:
            continue
        bar_end = min(c["time"] + step, end)
        # known when the readings cover the whole bar, or it is the bar still trading
        if series and series["start"] <= c["time"] <= series["end"] and (
                bar_end <= series["end"] + 60 or now_et - series["end"] < 180):
            c["volume"] = round(session_volume.window_volume(series, c["time"], bar_end))
        elif counter == "post":
            c["volume"], unknown = None, True
    return unknown


def _latest_day(candles: List[Dict[str, Any]]) -> tuple:
    day = max((_ts_day(c["time"]) for c in candles), default=None)
    return day, [c for c in candles if _ts_day(c["time"]) == day]


def _intraday_cnbc(symbol: str, path: Optional[Path] = None, interval: str = "5min") -> Dict[str, Any]:
    """The latest trading day with bars (today's once its overnight session has traded), as _intraday
    returns plus that day; a day's bars start with its overnight session the evening before. From
    CNBC's 1D chart, folded to `interval`; failing that, dated bars for the trading day and the evening
    before it (five days of 1-minute bars are ~5,000 rows), then for the last five days."""
    today = datetime.now(US_EAST).date()
    td = trading_day()
    try:
        day, candles = _latest_day(_as_candles(_cnbc_chart(symbol, "1D")))
        if candles and interval != "1min":
            candles = _fold(candles, INTERVAL_MINUTES[interval])
    except Exception:  # noqa: BLE001
        day, candles = None, []
    if not candles:
        day, candles = _latest_day(_cnbc_candles(symbol, interval, date.fromordinal(td.toordinal() - 1), max(today, td)))
    if not candles:
        day, candles = _latest_day(_cnbc_candles(symbol, interval, date.fromordinal(today.toordinal() - 5), today, retry=False))
    prev = None
    conn = _conn(path)
    try:
        row = conn.execute("SELECT data FROM quotes WHERE symbol = ?", (symbol,)).fetchone()
        if row and day == td:
            prev = json.loads(row["data"]).get("prev_close")
    finally:
        conn.close()
    return {"candles": candles, "prev_close": prev, "day": day}


def _week_cnbc(symbol: str) -> List[Dict[str, Any]]:
    """5-minute bars of the last WEEK_SESSIONS trading days, all four sessions: CNBC's 5D chart, else dated bars."""
    try:
        candles = _as_candles(_cnbc_chart(symbol, "5D"))
    except Exception:  # noqa: BLE001
        candles = []
    if not candles:
        today = datetime.now(US_EAST).date()
        candles = _cnbc_candles(symbol, "5min", date.fromordinal(today.toordinal() - CHART_RANGES["1w"]), today)
    keep = set(sorted({_ts_day(c["time"]) for c in candles})[-WEEK_SESSIONS:])
    return [c for c in candles if _ts_day(c["time"]) in keep]


def _multi_day_cnbc(symbol: str, rng: str, interval: str) -> List[Dict[str, Any]]:
    """Intraday bars over several days (1w, 1m, 3m on the page), all four sessions."""
    if rng == "1w":
        return _week_cnbc(symbol)
    today = datetime.now(US_EAST).date()
    return _cnbc_candles(symbol, interval, date.fromordinal(today.toordinal() - CHART_RANGES[rng]), today)


def _daily_cnbc(symbol: str, days: int) -> List[Dict[str, Any]]:
    today = datetime.now(US_EAST).date()
    frm = date.fromordinal(today.toordinal() - days)
    bars: List[Dict[str, Any]] = []
    if days <= CNBC_CHART_DAILY_DAYS:
        try:
            bars = [b for b in _cnbc_chart(symbol, "1Y") if b["t"][:8] >= frm.strftime("%Y%m%d")]
        except Exception:  # noqa: BLE001
            bars = []
    if not bars:
        bars = _cnbc_bars(symbol, "1D", frm, today)
    return [{"time": f"{b['t'][:4]}-{b['t'][4:6]}-{b['t'][6:8]}", "open": b["open"], "high": b["high"], "low": b["low"],
             "close": b["close"], "volume": b["volume"]} for b in bars]


def _regular_started(now: Optional[datetime] = None) -> bool:
    """Whether today's regular session has begun, so today's daily candle is to be built from its bars."""
    t = (now or datetime.now(US_EAST)).astimezone(US_EAST)
    return us_calendar.is_trading_day(t.date()) and (t.hour, t.minute) >= (9, 30)


def _regular_by_day_cnbc(symbol: str, start: date) -> Dict[str, List[Dict[str, Any]]]:
    """Regular-session bars from `start` to today, by trading day (ISO date). The latest day's from CNBC's
    1-minute 1D chart, where the 16:00 closing cross falls in the after-hours 16:00 bar. Earlier days from
    its 5D chart (else dated bars), whose last regular 5-minute bar holds that cross as well (on
    2026-12-21 ten times the rest of a large-cap's session put together, far above what CNBC's daily row
    said), so that bar's volume is left out."""
    today = datetime.now(US_EAST).date()
    out: Dict[str, List[Dict[str, Any]]] = {}
    try:
        minutes = _as_candles(_cnbc_chart(symbol, "1D"))
    except Exception:  # noqa: BLE001
        minutes = []
    for c in minutes:
        d = _ts_day(c["time"])
        if c["session"] == "regular" and d >= start:
            out.setdefault(d.isoformat(), []).append(c)
    if out and min(out) <= start.isoformat():
        return out
    try:
        candles = _as_candles(_cnbc_chart(symbol, "5D"))
    except Exception:  # noqa: BLE001
        candles = []
    if not candles or min(_ts_day(c["time"]) for c in candles) > start:
        candles = _cnbc_candles(symbol, "5min", start, today, retry=False)
    from datetime import timezone
    from_minutes = set(out)
    for c in candles:
        d = _ts_day(c["time"])
        if c["session"] != "regular" or d < start or d.isoformat() in from_minutes:
            continue
        close = int(datetime(d.year, d.month, d.day, us_calendar.close_hour(d), tzinfo=timezone.utc).timestamp())
        out.setdefault(d.isoformat(), []).append({**c, "volume": 0.0} if c["time"] >= close - 300 else c)
    return out


def _regular_today_nasdaq(symbol: str, cls: str) -> Dict[str, List[Dict[str, Any]]]:
    """Today's regular-session bars from Nasdaq's minute data. Before the open, on a weekend or a holiday
    that data is the last session's, which the daily bars already end with, so it gives nothing (until
    2026-11-26 it was added again under today's date, a second bar for the same session)."""
    from datetime import timezone
    today = datetime.now(US_EAST).date().isoformat()
    reg = [c for c in _intraday(symbol, cls)["candles"] if c["session"] == "regular"
           and datetime.fromtimestamp(c["time"], timezone.utc).date().isoformat() == today]
    return {today: reg} if reg else {}


def _append_sessions(candles: List[Dict[str, Any]], by_day: Dict[str, List[Dict[str, Any]]]) -> None:
    """Add a daily candle for each day with regular-session bars that the daily rows do not have yet
    (they stop at the last finished day, sometimes the one before); today's is marked partial."""
    today = datetime.now(US_EAST).date().isoformat()
    for d in sorted(by_day):
        reg = by_day[d]
        if reg and candles and d > candles[-1]["time"]:
            candles.append({"time": d, "open": reg[0]["open"], "high": max(c["high"] for c in reg),
                            "low": min(c["low"] for c in reg), "close": reg[-1]["close"],
                            "volume": sum(c["volume"] for c in reg), **({"partial": True} if d == today else {})})


def _build_chart(symbol: str, rng: str, interval: str, path: Optional[Path] = None) -> Dict[str, Any]:
    """Fetch a chart: CNBC first, then Nasdaq per asset class (skipped while it is paused)."""
    known = _asset_class(symbol, path)
    classes = [] if nasdaq_blocked() else ([known] if known else []) + [c for c in ("stocks", "etf") if c != known]
    last_err: Optional[Exception] = None
    base = {"symbol": symbol, "range": rng, "interval": interval}
    if rng == "1d":
        tries = [("cnbc", lambda: _intraday_cnbc(symbol, path, interval))]
        tries += [("nasdaq", lambda cls=cls: _intraday(symbol, cls, INTERVAL_MINUTES[interval])) for cls in classes]
        for source, get in tries:
            try:
                intraday = get()
            except Exception as e:  # noqa: BLE001
                last_err = e
                continue
            if not intraday["candles"]:
                continue
            day = intraday.pop("day", None) or _ts_day(intraday["candles"][-1]["time"])
            result = {**base, "source": source, **intraday, "axis": _day_axis(day)}
            result["post_volume_unknown"] = _extended_volume(symbol, result["candles"], INTERVAL_MINUTES[interval])
            try:
                from . import session_volume
                result["session_volume"] = session_volume.session_totals(symbol, day)
            except Exception:  # noqa: BLE001
                result["session_volume"] = {}
            ref = ref_prices([symbol], path=path).get(symbol)
            if ref:   # the baseline is the previous after-hours end, as the day's move
                result["close_prev"], result["prev_close"], result["ref_basis"] = result.get("prev_close"), ref["ref_price"], "post_close"
            return result
    elif interval != "1d":
        try:
            candles = _multi_day_cnbc(symbol, rng, interval)
            if candles:
                unknown = _extended_volume(symbol, candles, INTERVAL_MINUTES[interval])
                return {**base, "source": "cnbc", "candles": candles, "post_volume_unknown": unknown}
        except Exception as e:  # noqa: BLE001
            last_err = e
    else:
        today = datetime.now(US_EAST).date()
        started = _regular_started()
        # Today's session is fetched beside the daily rows while it trades; a finished day the daily rows
        # do not have yet (they lag by a day now and then) is fetched after them.
        recent_from = us_calendar.previous_trading_day(today)
        tries = [("cnbc", lambda: _daily_cnbc(symbol, CHART_RANGES[rng]), lambda d: _regular_by_day_cnbc(symbol, d))]
        tries += [("nasdaq", lambda cls=cls: _daily(symbol, cls, CHART_RANGES[rng]),
                   lambda d, cls=cls: _regular_today_nasdaq(symbol, cls)) for cls in classes]
        for source, get_daily, get_recent in tries:
            try:
                if started:
                    with ThreadPoolExecutor(2) as ex:
                        f_daily, f_recent = ex.submit(get_daily), ex.submit(get_recent, today)
                        candles = f_daily.result()
                        try:
                            recent = f_recent.result()
                        except Exception:  # noqa: BLE001 - the history stands without today's candle
                            recent = {}
                else:
                    candles, recent = get_daily(), {}
                if candles and source == "cnbc" and candles[-1]["time"] < recent_from.isoformat():
                    try:
                        recent = {**get_recent(date.fromordinal(date.fromisoformat(candles[-1]["time"]).toordinal() + 1)),
                                  **recent}
                    except Exception:  # noqa: BLE001
                        pass
            except Exception as e:  # noqa: BLE001
                last_err = e
                continue
            if not candles:
                continue
            _append_sessions(candles, recent)
            return {**base, "source": source, "candles": candles}
    raise ValueError(f"No chart data for {symbol}{f': {last_err}' if last_err else ''}")


def _chart_key(rng: str, interval: str) -> str:
    return rng if interval == CHART_INTERVALS[rng][0] else f"{rng}@{interval}"


def _store_chart(symbol: str, key: str, result: Dict[str, Any], path: Optional[Path] = None) -> None:
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _write_conn(path)
        conn.execute("INSERT INTO charts(symbol, range, data, fetched_at) VALUES (?, ?, ?, ?) ON CONFLICT(symbol, range) "
                     "DO UPDATE SET data=excluded.data, fetched_at=excluded.fetched_at",
                     (symbol, key, json.dumps(result), time.time()))
        conn.execute("COMMIT")
    except sqlite3.OperationalError as e:
        if conn is not None and conn.in_transaction:
            conn.execute("ROLLBACK")
        print(f"[portfolio] chart cache write skipped for {symbol} ({key}): {e}")
    except BaseException:
        if conn is not None and conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        if conn is not None:
            conn.close()


# The page gets an expired chart at once and a refresh starts behind it (2026-12-21): opening a chart had
# waited on two CNBC requests, 3-6 s each now and then. One refresh per chart at a time, at most
# CHART_REFRESH_SLOTS together (markets.db write lock); a failed one is not retried for CHART_RETRY_SECONDS.
# The page also fetches a stock's other ranges ahead (prefetch); since 2026-12-22 their refreshes have a
# slot of their own and are skipped, not queued, while it is taken: queued behind them (several stocks
# opened in a row), the chart being looked at had waited tens of seconds.
CHART_REFRESH_SLOTS = 2
CHART_PREFETCH_SLOTS = 1
CHART_RETRY_SECONDS = 60
_chart_refresh_lock = threading.Lock()
_chart_refresh_slots = threading.BoundedSemaphore(CHART_REFRESH_SLOTS)
_chart_prefetch_slots = threading.BoundedSemaphore(CHART_PREFETCH_SLOTS)
_chart_refreshing: Dict[tuple, float] = {}
_chart_refresh_failed: Dict[tuple, float] = {}


def _refresh_chart_later(symbol: str, rng: str, interval: str, path: Optional[Path] = None,
                         prefetch: bool = False) -> bool:
    """Start refreshing a stored chart in the background; whether a refresh is now under way. A prefetch
    refresh starts only while the prefetch slot is free."""
    k = (symbol, rng, interval, str(path))
    with _chart_refresh_lock:
        if k in _chart_refreshing:
            return True
        if time.time() - _chart_refresh_failed.get(k, 0.0) < CHART_RETRY_SECONDS:
            return False
        if prefetch and not _chart_prefetch_slots.acquire(blocking=False):
            return False
        _chart_refreshing[k] = time.time()

    def build_and_store() -> None:
        _store_chart(symbol, _chart_key(rng, interval), _build_chart(symbol, rng, interval, path), path)

    def run() -> None:
        ok = False
        try:
            if prefetch:
                try:
                    build_and_store()
                finally:
                    _chart_prefetch_slots.release()
            else:
                with _chart_refresh_slots:
                    build_and_store()
            ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[portfolio] chart refresh failed for {symbol} ({rng}, {interval}): {e}")
        finally:
            with _chart_refresh_lock:
                _chart_refreshing.pop(k, None)
                if ok:
                    _chart_refresh_failed.pop(k, None)
                else:
                    _chart_refresh_failed[k] = time.time()
    threading.Thread(target=run, name=f"chart-{symbol}-{rng}", daemon=True).start()
    return True


def get_chart(symbol: str, rng: str = "1d", path: Optional[Path] = None, interval: Optional[str] = None,
              stale_ok: bool = False, prefetch: bool = False) -> Dict[str, Any]:
    """A chart for one range, from the cache while it is fresh. With stale_ok (the page) an expired one
    comes back at once, marked refreshing while a background refresh brings it up to date; otherwise
    the caller waits for the new one. prefetch: the page fetching a range ahead (see CHART_PREFETCH_SLOTS)."""
    symbol = re.sub(r"\s+", "", str(symbol or "")).upper()
    if rng not in CHART_RANGES:
        raise ValueError(f"unknown range {rng!r}")
    interval = interval or CHART_INTERVALS[rng][0]
    if interval not in CHART_INTERVALS[rng]:
        raise ValueError(f"no {interval!r} bars for range {rng!r}")
    if not re.fullmatch(r"[A-Z][A-Z0-9.\-/]{0,9}", symbol):
        raise ValueError("bad symbol")
    key = _chart_key(rng, interval)
    conn = _conn(path)
    try:
        row = conn.execute("SELECT data, fetched_at FROM charts WHERE symbol = ? AND range = ?", (symbol, key)).fetchone()
    finally:
        conn.close()
    if row and time.time() - row["fetched_at"] < CHART_TTL[interval]:
        return {**json.loads(row["data"]), "cached": True}
    if row and stale_ok:
        return {**json.loads(row["data"]), "cached": True, "stale": True,
                "refreshing": _refresh_chart_later(symbol, rng, interval, path, prefetch=prefetch)}
    try:
        result = _build_chart(symbol, rng, interval, path)
    except ValueError:
        if row:
            return {**json.loads(row["data"]), "cached": True, "stale": True}
        raise
    _store_chart(symbol, key, result, path)
    return {**result, "cached": False}


def _usd_cny() -> Optional[float]:
    """USD -> CNY at the budget's rate (job_agent), so the two apps agree; None if unknown."""
    return budget_link.usd_cny()


# One background refresh at a time. The page never waits on Nasdaq (20 symbols took ~8 s
# synchronously on 2026-10-20): it gets the stored quotes at once, this thread brings them up
# to date, and the page polls again a couple of seconds later to pick the new prices up.
# A round older than this is taken as hung and a new one may start beside it; the hung round's
# ending then no longer touches the state (gen), so it cannot clear the new round's flag.
REFRESH_STUCK_SECONDS = 60
_refresh_lock = threading.Lock()
_refresh_state = {"running": False, "finished_at": 0.0, "started_at": 0.0, "gen": 0}


def refresh_in_background(symbols: List[str], force: bool = False, path: Optional[Path] = None,
                          ttl_by_symbol: Optional[Dict[str, float]] = None) -> bool:
    """Start refreshing these symbols' quotes unless a refresh is already running. True if one is."""
    with _refresh_lock:
        if _refresh_state["running"] and time.time() - _refresh_state["started_at"] < REFRESH_STUCK_SECONDS:
            return True
        if not symbols:
            return False
        _refresh_state.update(running=True, started_at=time.time(), gen=_refresh_state["gen"] + 1)
        gen = _refresh_state["gen"]

    def run():
        try:
            get_quotes(symbols, force=force, path=path, ttl_by_symbol=ttl_by_symbol)
        except Exception:  # noqa: BLE001 - a failed round leaves the stored quotes in place
            pass
        finally:
            with _refresh_lock:
                if _refresh_state["gen"] == gen:
                    _refresh_state["running"] = False
                    _refresh_state["finished_at"] = time.time()

    threading.Thread(target=run, name="portfolio-quotes", daemon=True).start()
    return True


# The day's move on the Holdings page (2026-11-12, at the user's request): in every
# session (pre-market, regular, after-hours, closed) the price is measured from the previous trading day's
# after-hours end, i.e. the close of its last 1-minute bar at or before 19:59 ET (CNBC bars include the
# extended sessions and stay available afterwards, so a Mac asleep at 20:00 loses nothing). Fetched once per
# symbol and trading day; when it cannot be had the previous regular close stands in (ref_basis says which).
# day_change / day_pnl keep their old meaning (vs the previous regular close) for the advisor, briefs and MCP.
REF_RETRY_SECONDS = 600


def trading_day(now: Optional[datetime] = None) -> date:
    """The trading day the clock is in. Since 2026-12-06 a trading day starts with its overnight session
    at 21:00 ET the evening before (Sunday 21:00 is Monday's), so: tomorrow from 21:00 when tomorrow
    trades, else today on a trading day, otherwise the trading day before (a holiday or a weekend).
    Until then it started at the 04:00 pre-market."""
    t = (now or datetime.now(US_EAST)).astimezone(US_EAST)
    d = t.date()
    nxt = date.fromordinal(d.toordinal() + 1)
    if t.hour >= us_calendar.OVERNIGHT_OPEN_HOUR and us_calendar.is_trading_day(nxt):
        return nxt
    if us_calendar.is_trading_day(d):
        return d
    return us_calendar.previous_trading_day(d)


def _post_end_price(symbol: str, day: date) -> Optional[Dict[str, Any]]:
    """The last 1-minute close at or before 19:59 ET on the latest day with bars before `day`."""
    bars = _cnbc_bars(symbol, "1M", date.fromordinal(day.toordinal() - 6), date.fromordinal(day.toordinal() - 1))
    best = None
    for b in bars:
        t = b["t"]
        if t[:8] < day.strftime("%Y%m%d") and t[8:12] <= "1959" and (best is None or t > best["t"]):
            best = b
    if not best:
        return None
    return {"ref_date": f"{best['t'][:4]}-{best['t'][4:6]}-{best['t'][6:8]}", "price": best["close"]}


def ref_prices(symbols: List[str], path: Optional[Path] = None, fetch: bool = True) -> Dict[str, Dict[str, Any]]:
    """{symbol: {ref_price, ref_date}} for the current trading day; symbols without one are left out.
    fetch=False: stored ones only (no network)."""
    day = trading_day()
    return _stored_refs(symbols, day.isoformat(), day, path, fetch)


def week_start(day: date) -> date:
    """The Monday of the week `day` is in."""
    return date.fromordinal(day.toordinal() - day.weekday())


# The week's move on the Holdings page (2026-12-03, at the user's request): measured from the after-hours end
# of the last trading day before the current trading week (last Friday, or Thursday when Friday is a holiday),
# the same 19:59 ET bar as the day's reference. The trading week is the one trading_day() is in, so on a
# weekend it is the week just ended (Friday vs the Friday before). Stored in ref_prices under "week:<Monday>".
def week_ref_prices(symbols: List[str], path: Optional[Path] = None, fetch: bool = True) -> Dict[str, Dict[str, Any]]:
    """{symbol: {ref_price, ref_date}}: the after-hours end before the current trading week."""
    monday = week_start(trading_day())
    return _stored_refs(symbols, f"week:{monday.isoformat()}", monday, path, fetch)


def _stored_refs(symbols: List[str], key: str, before: date, path: Optional[Path], fetch: bool) -> Dict[str, Dict[str, Any]]:
    """The after-hours end before `before` per symbol, stored in ref_prices under `key` (fetched once,
    a failed fetch retried after REF_RETRY_SECONDS)."""
    if not symbols:
        return {}
    day = before; now = time.time()
    conn = _conn(path)
    try:
        rows = {r["symbol"]: dict(r) for r in conn.execute(
            f"SELECT * FROM ref_prices WHERE trading_day = ? AND symbol IN ({','.join('?' * len(symbols))})", (key, *symbols))}
    finally:
        conn.close()
    todo = [s for s in symbols if s not in rows or (rows[s]["price"] is None and now - rows[s]["fetched_at"] >= REF_RETRY_SECONDS)] if fetch else []
    if todo:
        def one(sym):
            try:
                return sym, _post_end_price(sym, day)
            except Exception:  # noqa: BLE001 - retried after REF_RETRY_SECONDS; the previous close stands in
                return sym, None
        with ThreadPoolExecutor(max_workers=min(8, len(todo))) as ex:
            got = list(ex.map(one, todo))
        conn = _conn(path)
        try:
            for sym, r in got:
                rows[sym] = {"symbol": sym, "trading_day": key, "ref_date": (r or {}).get("ref_date"), "price": (r or {}).get("price"), "fetched_at": now}
                conn.execute("INSERT INTO ref_prices(symbol, trading_day, ref_date, price, fetched_at) VALUES (?, ?, ?, ?, ?) "
                             "ON CONFLICT(symbol, trading_day) DO UPDATE SET ref_date = excluded.ref_date, price = excluded.price, "
                             "fetched_at = excluded.fetched_at", (sym, key, rows[sym]["ref_date"], rows[sym]["price"], now))
            conn.commit()
        finally:
            conn.close()
    return {s: {"ref_price": r["price"], "ref_date": r["ref_date"]} for s, r in rows.items() if r.get("price")}


def _with_ref(q: Dict[str, Any], ref: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The quote plus ref_price / ref_date / ref_basis (post_close, or prev_close as the stand-in).
    The quote's own fields (prev_close, regular_price, session_change*) keep their meaning."""
    if ref:
        return {**q, **ref, "ref_basis": "post_close"}
    return {**q, "ref_price": q.get("prev_close"), "ref_date": None, "ref_basis": "prev_close" if q.get("prev_close") else None}


def get_state(force_quotes: bool = False, path: Optional[Path] = None, cached_quotes: bool = False,
              background_refresh: bool = False) -> Dict[str, Any]:
    """background_refresh: answer from stored quotes at once and, if any is out of date (or
    force_quotes), refresh them in a background thread; "refreshing" tells the page to poll soon."""
    if background_refresh:
        cached_quotes = True
    conn = _conn(path)
    try:
        txs = _transactions(conn)
        watch_rows = [dict(r) for r in conn.execute("SELECT * FROM watchlist ORDER BY sort, symbol")]
    finally:
        conn.close()
    positions, problems = compute_holdings(txs)
    # Each sale shows the average cost it realised against and its profit (average-cost rule, fee included).
    sales = {tid: sale for p in positions.values() for tid, sale in p["sales"].items()}
    txs = [
        {
            **t,
            "lot_allocations": sales[t["id"]]["lot_allocations"],
            "sale_avg_cost": sales[t["id"]]["avg_cost"],
            "sale_profit": sales[t["id"]]["profit"],
            "sale_fifo_profit": sales[t["id"]]["fifo_profit"],
            "sale_swing_cost": sales[t["id"]]["swing_unit_cost"],
            "sale_swing_profit": sales[t["id"]]["swing_profit"],
            "matched_lots": sales[t["id"]]["matched_lots"],
        }
        if t["id"] in sales
        else {**t, "lot_allocations": None}
        for t in txs
    ]
    open_syms = sorted(s for s, p in positions.items() if p["quantity"] > EPS)
    # A watched symbol that is now held shows in the holdings table only.
    watch_rows = [w for w in watch_rows if w["symbol"] not in open_syms]
    all_syms = open_syms + [w["symbol"] for w in watch_rows]
    quotes = get_quotes(all_syms, force=force_quotes and not cached_quotes, path=path, cached_only=cached_quotes)
    refreshing = False
    if background_refresh:
        clock = session_now()
        closed_cutoff = _post_close_cutoff() if clock == "closed" else 0.0
        ttl_by_symbol = {s: refresh_interval(clock, QUOTE_TTL) or 60 for s in open_syms}
        ttl_by_symbol.update({w["symbol"]: refresh_interval(clock, WATCH_TTL) or 60 for w in watch_rows})
        out_of_date = any(
            q.get("pending")
            or (clock == "closed" and (q.get("fetched_at") or 0) < closed_cutoff)
            or time.time() - (q.get("fetched_at") or 0) >= ttl_by_symbol.get(s, 60)
            for s, q in quotes.items()
        )
        if force_quotes or out_of_date:
            refreshing = refresh_in_background(all_syms, force=force_quotes, path=path, ttl_by_symbol=ttl_by_symbol)
    if cached_quotes and all_syms:   # the page's fast path: fetch the day's references once (stored after that)
        refs = ref_prices(all_syms, path=path)
        quotes = {s: _with_ref({k: v for k, v in q.items() if k not in ("ref_price", "ref_date", "ref_basis")}, refs.get(s))
                  if q.get("ref_basis") != "post_close" else q for s, q in quotes.items()}
    watchlist = []
    for w in watch_rows:
        q = quotes.get(w["symbol"]) or {}
        pc, price, ref = q.get("prev_close"), q.get("price"), q.get("ref_price")
        rc = price - ref if ref and price is not None else None
        watchlist.append({**w, "quote": q,
                          # the day is measured from the previous after-hours end (ref_price) everywhere
                          "day_change": rc, "day_change_pct": rc / ref * 100 if rc is not None else None,
                          "ref_change": rc, "ref_change_pct": rc / ref * 100 if rc is not None else None,
                          "close_change": price - pc if pc and price is not None else None,
                          "close_change_pct": (price - pc) / pc * 100 if pc and price is not None else None})

    try:   # the week's move is an extra: a busy database leaves it out rather than failing the page
        week_refs = week_ref_prices(open_syms, path=path)
    except sqlite3.OperationalError as e:
        print(f"[portfolio] week references skipped: {e}")
        week_refs = {}
    holdings, closed = [], []
    tot = {
        "market_value": 0.0, "cost": 0.0, "day_pnl": 0.0, "ref_pnl": 0.0, "close_pnl": 0.0,
        "realized": 0.0, "dividends": 0.0, "priced": 0, "fifo_cost": 0.0, "fifo_realized": 0.0,
        "fees": 0.0, "swing_realized": 0.0, "open_lots_cost": 0.0,
        "total_cost_all": 0.0, "total_fifo_cost_all": 0.0,
    }
    for s, p in positions.items():
        tot["realized"] += p["realized"]
        tot["fifo_realized"] += p["fifo_realized"]
        tot["dividends"] += p["dividends"]
        tot["fees"] += p["fees"]
        tot["swing_realized"] += p["swing_realized"]
        if p["quantity"] <= EPS:
            closed.append(p)
            continue
        tot["total_cost_all"] += p["cost"]
        tot["total_fifo_cost_all"] += p["fifo_cost"]
        q = quotes.get(s) or {}
        price = q.get("price")
        h = {
            **p,
            "quote": q,
            "buy_orders": [
                {
                    **bo,
                    "live_price": price,
                    "price_diff_pct": (price - bo["unit_cost"]) / bo["unit_cost"] * 100 if price is not None and bo["unit_cost"] > EPS else None,
                    "open_market_value": bo["open_qty"] * price if price is not None and bo["open_qty"] > SNAP_EPS else 0.0,
                    "open_cost": bo["open_qty"] * bo["unit_cost"] if bo["open_qty"] > SNAP_EPS else 0.0,
                    "open_pnl": bo["open_qty"] * (price - bo["unit_cost"]) if price is not None and bo["open_qty"] > SNAP_EPS else 0.0,
                    "open_pnl_pct": (price - bo["unit_cost"]) / bo["unit_cost"] * 100 if price is not None and bo["open_qty"] > SNAP_EPS and bo["unit_cost"] > EPS else None,
                }
                for bo in p["buy_orders"]
            ],
        }
        if price is not None:
            h["market_value"] = price * p["quantity"]
            h["open_lots_unrealized"] = h["market_value"] - p["open_lots_cost"]
            h["unrealized"] = h["market_value"] - p["cost"]
            h["unrealized_pct"] = h["unrealized"] / p["cost"] * 100 if p["cost"] > EPS else None
            h["fifo_unrealized"] = h["market_value"] - p["fifo_cost"]
            tot["fifo_cost"] += p["fifo_cost"]
            pc, ref = q.get("prev_close"), q.get("ref_price")
            # the day is measured from the previous after-hours end (ref_price) everywhere; close_* keep
            # the move against the previous regular close
            h["close_change"] = price - pc if pc else None
            h["close_change_pct"] = (price - pc) / pc * 100 if pc else None
            h["close_pnl"] = h["close_change"] * p["quantity"] if pc else None
            h["ref_change"] = h["day_change"] = price - ref if ref else None
            h["ref_change_pct"] = h["day_change_pct"] = (price - ref) / ref * 100 if ref else None
            h["ref_pnl"] = h["day_pnl"] = h["ref_change"] * p["quantity"] if ref else None
            # the week: from the after-hours end before this trading week (week_ref_prices), on today's shares
            wk = week_refs.get(s) or {}
            wref = wk.get("ref_price")
            h["week_ref_price"], h["week_ref_date"] = wref, wk.get("ref_date")
            h["week_change"] = price - wref if wref else None
            h["week_change_pct"] = (price - wref) / wref * 100 if wref else None
            h["week_pnl"] = h["week_change"] * p["quantity"] if wref else None
            tot["ref_pnl"] += h["ref_pnl"] or 0.0
            tot["close_pnl"] += h["close_pnl"] or 0.0
            tot["market_value"] += h["market_value"]
            tot["cost"] += p["cost"]
            tot["open_lots_cost"] += p["open_lots_cost"]
            tot["day_pnl"] += h["day_pnl"] or 0.0          # = ref_pnl
            tot["priced"] += 1
        holdings.append(h)
    tot["unpriced_count"] = len(holdings) - tot["priced"]
    for h in holdings:
        h["weight"] = h.get("market_value", 0) / tot["market_value"] * 100 if tot["market_value"] > EPS else None
    holdings.sort(key=lambda h: -(h.get("market_value") or 0))
    closed.sort(key=lambda p: p["symbol"])
    tot["unrealized"] = tot["market_value"] - tot["cost"]
    tot["fifo_unrealized"] = tot["market_value"] - tot["fifo_cost"]
    tot["unrealized_pct"] = tot["unrealized"] / tot["cost"] * 100 if tot["cost"] > EPS else None
    prev_value = tot["market_value"] - tot["day_pnl"]
    tot["day_pnl_pct"] = tot["day_pnl"] / prev_value * 100 if prev_value > EPS else None
    tot["ref_pnl_pct"] = tot["day_pnl_pct"]
    close_value = tot["market_value"] - tot["close_pnl"]
    tot["close_pnl_pct"] = tot["close_pnl"] / close_value * 100 if close_value > EPS else None
    bases = {h["quote"].get("ref_basis") for h in holdings if h.get("market_value")}
    tot["ref_basis"] = "post_close" if bases == {"post_close"} else "prev_close" if bases == {"prev_close"} else "mixed" if bases else None

    sessions = [q.get("session") for q in quotes.values() if q.get("session") and not q.get("stale")]
    session = max(set(sessions), key=sessions.count) if sessions else session_now()
    return {
        "transactions": sorted(txs, key=_tx_sort_key, reverse=True),
        "holdings": holdings, "closed": closed, "watchlist": watchlist, "totals": tot, "problems": problems,
        "session": session, "session_label": SESSIONS.get(session, session),
        "refresh_seconds": refresh_interval(session, REFRESH_SECONDS),
        "watch_refresh_seconds": refresh_interval(session, WATCH_TTL) if refresh_interval(session, REFRESH_SECONDS) else None,
        "next_session_in": seconds_until_next_session() if refresh_interval(session, REFRESH_SECONDS) is None else None,
        "us_time": datetime.now(US_EAST).strftime("%H:%M"), "usd_cny": _usd_cny(),
        "tx_types": TX_TYPES, "server_time": time.time(), "refreshing": refreshing, "cash": get_cash(path),
        "backup": backup.last_backup(),
        "global": global_markets.global_state(path, background=background_refresh),
        # the user's indices (Holdings page module), refreshed as often as the holdings (60 s when closed)
        "indices": global_markets.indices_live(path, max_age=refresh_interval(session, REFRESH_SECONDS) or 60,
                                               background=background_refresh),
    }


DUST_VALUE = 5.0  # USD; a position worth less is not followed (e.g. fractional leftover shares)


def followed(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [h for h in state.get("holdings") or [] if (h.get("market_value") or 0) >= DUST_VALUE]

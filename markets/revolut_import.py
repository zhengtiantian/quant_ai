"""Parse, preview, and atomically import Revolut Stock Statement CSV exports."""

import csv
import hashlib
import io
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import portfolio as pf

_MONEY_STRIP_RE = re.compile(r"[$€£,\sA-Za-z]+")
_DT_RE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:[T\s](\d{2}:\d{2}:\d{2}))?")


def _clean_float(raw: Any) -> Optional[float]:
    s = str(raw or "").strip()
    if not s or s.upper() in ("N/A", "NONE", "-"):
        return None
    s = _MONEY_STRIP_RE.sub("", s)
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_dt(raw: Any) -> tuple[Optional[str], Optional[str]]:
    s = str(raw or "").strip()
    m = _DT_RE.search(s)
    if not m:
        return None, None
    d_str, t_str = m.group(1), m.group(2)
    return d_str, t_str


def _col(row: Dict[str, str], *candidates: str) -> str:
    lowered = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    for cand in candidates:
        for k, v in lowered.items():
            if cand in k:
                return v
    return ""


def parse_revolut_csv(csv_text: str, *, invert_fx: bool = True) -> Dict[str, Any]:
    """Parse a Revolut Stock Statement CSV into normalized transaction dicts + ignored/errors."""
    cleaned = (csv_text or "").lstrip("\ufeff").strip()
    if not cleaned:
        return {"rows": [], "ignored": [], "errors": ["CSV text is empty"]}

    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        return {"rows": [], "ignored": [], "errors": ["Missing CSV header row"]}

    headers_lower = {h.strip().lower() for h in reader.fieldnames if h}
    if not any("date" in h for h in headers_lower) or not any("type" in h for h in headers_lower):
        return {"rows": [], "ignored": [], "errors": ["CSV must include Date and Type columns"]}

    rows: List[Dict[str, Any]] = []
    ignored: List[Dict[str, Any]] = []
    errors: List[str] = []

    for idx, raw_row in enumerate(reader, start=2):
        raw_date = _col(raw_row, "date")
        raw_ticker = re.sub(r"\s+", "", _col(raw_row, "ticker", "symbol")).upper()
        raw_type = _col(raw_row, "type").upper()
        raw_qty = _clean_float(_col(raw_row, "quantity"))
        raw_price = _clean_float(_col(raw_row, "price per share", "price"))
        raw_total = _clean_float(_col(raw_row, "total amount", "total"))
        raw_fx = _clean_float(_col(raw_row, "fx rate"))
        raw_ccy = _col(raw_row, "currency").upper() or "USD"

        if not raw_date and not raw_type:
            continue

        trade_date, trade_time = _parse_dt(raw_date)
        if not trade_date:
            errors.append(f"Row {idx}: invalid date {raw_date!r}")
            continue

        if any(k in raw_type for k in ("CASH TOP-UP", "CASH WITHDRAWAL", "TRANSFER")):
            ignored.append({"row": idx, "trade_date": trade_date, "type": raw_type, "reason": "Cash movement"})
            continue

        if raw_type.startswith("BUY"):
            side = "buy"
        elif raw_type.startswith("SELL"):
            side = "sell"
        elif "DIVIDEND" in raw_type:
            side = "dividend"
        elif "FEE" in raw_type:
            side = "fee"
        elif "SPLIT" in raw_type:
            # Revolut stock split rows rarely have explicit split ratio in a dedicated column; ignore if unparseable
            if raw_price and raw_price > 0 and abs(raw_price - 1.0) > 1e-9:
                side = "split"
            else:
                ignored.append({"row": idx, "trade_date": trade_date, "type": raw_type, "reason": "Split without explicit ratio"})
                continue
        else:
            ignored.append({"row": idx, "trade_date": trade_date, "type": raw_type, "reason": f"Unsupported type {raw_type}"})
            continue

        if not re.fullmatch(r"[A-Z][A-Z0-9.\-/]{0,9}", raw_ticker):
            errors.append(f"Row {idx}: missing/invalid ticker {raw_ticker!r}")
            continue

        quantity = 0.0
        price = 0.0
        fee = 0.0
        if side in ("buy", "sell"):
            if not raw_qty or raw_qty <= 0 or not raw_price or raw_price <= 0:
                errors.append(f"Row {idx} ({raw_ticker} {side}): invalid quantity or price")
                continue
            quantity = round(raw_qty, 8)
            price = round(raw_price, 6)
            trade_val = quantity * price
            if raw_total is not None and trade_val > 0:
                abs_tot = abs(raw_total)
                diff = (abs_tot - trade_val) if side == "buy" else (trade_val - abs_tot)
                if 0.005 < diff < trade_val * 0.20:
                    fee = round(diff, 4)
        elif side in ("dividend", "fee"):
            amt = abs(raw_total) if raw_total is not None else (abs(raw_price) if raw_price is not None else 0.0)
            if amt <= 0:
                errors.append(f"Row {idx} ({raw_ticker} {side}): invalid amount")
                continue
            price = round(amt, 4)
        elif side == "split":
            price = round(raw_price or 0.0, 6)

        fx_rate_eur: Optional[float] = None
        if raw_fx is not None and raw_fx > 0:
            fx_rate_eur = round(1.0 / raw_fx, 6) if invert_fx else round(raw_fx, 6)

        fp = f"{trade_date}|{trade_time or ''}|{raw_ticker}|{side}|{quantity:.8f}|{price:.6f}|{fee:.4f}"
        request_id = "rev:" + hashlib.sha256(fp.encode("utf-8")).hexdigest()[:24]

        rows.append({
            "row": idx,
            "trade_date": trade_date,
            "trade_time": trade_time,
            "symbol": raw_ticker,
            "side": side,
            "quantity": quantity,
            "price": price,
            "fee": fee,
            "currency": raw_ccy if raw_ccy == "USD" else "USD",
            "fx_rate_eur": fx_rate_eur,
            "request_id": request_id,
            "note": f"Revolut import ({raw_type.title()})",
        })

    return {"rows": rows, "ignored": ignored, "errors": errors}


def _is_fuzzy_duplicate(cand: Dict[str, Any], ex: Dict[str, Any]) -> bool:
    if cand["trade_date"] != ex["trade_date"] or cand["symbol"] != ex["symbol"] or cand["side"] != ex["side"]:
        return False
    if cand["side"] in ("buy", "sell"):
        return abs(cand["quantity"] - float(ex["quantity"])) < 1e-4 and abs(cand["price"] - float(ex["price"])) < 0.02
    return abs(cand["price"] - float(ex["price"])) < 0.02


def preview_revolut_import(
    csv_text: str,
    path: Optional[Path] = None,
    *,
    invert_fx: bool = True,
) -> Dict[str, Any]:
    parsed = parse_revolut_csv(csv_text, invert_fx=invert_fx)
    pf.init_db(path)
    conn = pf._conn(path)
    try:
        existing = pf._transactions(conn)
    finally:
        conn.close()

    existing_req_ids = {t.get("request_id") for t in existing if t.get("request_id")}
    seen_csv_req_ids: set[str] = set()

    to_import: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, Any]] = []

    for cand in parsed["rows"]:
        rid = cand["request_id"]
        if rid in existing_req_ids or rid in seen_csv_req_ids:
            duplicates.append({**cand, "reason": "Exact request_id match"})
            continue
        if any(_is_fuzzy_duplicate(cand, ex) for ex in existing):
            duplicates.append({**cand, "reason": "Matching existing trade on same date/symbol/side/qty/price"})
            continue
        seen_csv_req_ids.add(rid)
        to_import.append(cand)

    max_id = max((int(t["id"]) for t in existing), default=0)
    simulated = list(existing)
    for offset, r in enumerate(to_import, start=1):
        simulated.append({**r, "id": max_id + offset, "lot_allocations": None})
    _, validation_problems = pf.compute_holdings(simulated) if to_import else ({}, [])

    return {
        "to_import": to_import,
        "duplicates": duplicates,
        "ignored": parsed["ignored"],
        "errors": parsed["errors"],
        "validation_problems": validation_problems,
    }


def commit_revolut_import(
    csv_text: str,
    path: Optional[Path] = None,
    *,
    invert_fx: bool = True,
    sync_cash: bool = False,
) -> Dict[str, Any]:
    prev = preview_revolut_import(csv_text, path=path, invert_fx=invert_fx)
    if prev["errors"]:
        raise ValueError(prev["errors"][0])
    if prev["validation_problems"]:
        raise ValueError(prev["validation_problems"][0])

    to_import = prev["to_import"]
    if not to_import:
        return {
            "imported": 0,
            "duplicates": len(prev["duplicates"]),
            "ignored": len(prev["ignored"]),
        }

    pf.init_db(path)
    conn = pf._write_conn(path)
    try:
        now_ts = datetime.now().isoformat(sep=" ", timespec="seconds")
        cash_delta = 0.0
        inserted = 0
        for r in to_import:
            dup = conn.execute("SELECT id FROM transactions WHERE request_id = ?", (r["request_id"],)).fetchone()
            if dup:
                continue
            conn.execute(
                "INSERT INTO transactions (trade_date, trade_time, symbol, side, quantity, price, fee, currency, "
                "note, created_at, request_id, fx_rate_eur, lot_allocations) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    r["trade_date"],
                    r["trade_time"],
                    r["symbol"],
                    r["side"],
                    r["quantity"],
                    r["price"],
                    r["fee"],
                    "USD",
                    r["note"],
                    now_ts,
                    r["request_id"],
                    r["fx_rate_eur"],
                    None,
                ),
            )
            inserted += 1
            cash_delta += pf._cash_delta(r["side"], r["quantity"], r["price"], r["fee"])

        _, problems = pf.compute_holdings(pf._transactions(conn))
        if problems:
            raise ValueError(problems[0])

        if sync_cash and abs(cash_delta) > 1e-9:
            conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            crow = conn.execute("SELECT value FROM meta WHERE key = ?", (pf.CASH_KEY,)).fetchone()
            try:
                cur_cash = float(crow["value"]) if crow else 0.0
            except (TypeError, ValueError):
                cur_cash = 0.0
            new_cash = max(0.0, round(cur_cash + cash_delta, 2))
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (pf.CASH_KEY, str(new_cash)))

        conn.execute("COMMIT")
        return {
            "imported": inserted,
            "duplicates": len(prev["duplicates"]),
            "ignored": len(prev["ignored"]),
        }
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

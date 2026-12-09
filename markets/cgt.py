"""Irish Capital Gains Tax (CGT) FIFO calculator, ECB FX cache, and CSV exporter."""

import csv
import io
import json
import time
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import portfolio as pf
from .config import DB_PATH, connect_db

IRISH_ANNUAL_EXEMPTION_EUR = 1270.0
IRISH_CGT_RATE = 0.33
BED_AND_BREAKFAST_DAYS = 28
FX_LOOKBACK_DAYS = 7

_FX_SCHEMA = """
CREATE TABLE IF NOT EXISTS fx_rates (
    rate_date TEXT PRIMARY KEY,
    usd_to_eur REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'frankfurter',
    fetched_at REAL NOT NULL
);
"""


def _ensure_fx_schema(conn) -> None:
    conn.execute(_FX_SCHEMA)


def _default_fx_fetcher(url: str) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "quant_ai/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_usd_to_eur_rates(
    dates: List[str],
    path: Optional[Path] = None,
    fetcher: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Dict[str, float]:
    """Resolve USD->EUR FX rates per ISO date, caching in SQLite fx_rates and carrying prior business day forward."""
    valid_dates = sorted({d.strip() for d in dates if d and len(d.strip()) == 10})
    if not valid_dates:
        return {}
    # Validate ISO format
    parsed_dates: List[str] = []
    for d in valid_dates:
        try:
            date.fromisoformat(d)
            parsed_dates.append(d)
        except ValueError:
            continue
    if not parsed_dates:
        return {}

    conn = connect_db(path, schema_tag="fx_rates", schema_fn=_ensure_fx_schema)
    try:
        placeholders = ",".join("?" for _ in parsed_dates)
        rows = conn.execute(
            f"SELECT rate_date, usd_to_eur FROM fx_rates WHERE rate_date IN ({placeholders})",
            tuple(parsed_dates),
        ).fetchall()
        out: Dict[str, float] = {r["rate_date"]: float(r["usd_to_eur"]) for r in rows}
    finally:
        conn.close()

    missing = [d for d in parsed_dates if d not in out]
    if not missing:
        return out

    min_d = (date.fromisoformat(min(missing)) - timedelta(days=FX_LOOKBACK_DAYS)).isoformat()
    max_d = max(missing)
    url = f"https://api.frankfurter.app/{min_d}..{max_d}?from=USD&to=EUR"
    fetch_fn = fetcher or _default_fx_fetcher
    try:
        payload = fetch_fn(url)
    except Exception as e:  # noqa: BLE001 - network failure must degrade gracefully
        print(f"[markets.cgt] FX fetch failed: {type(e).__name__}: {e}")
        return out

    raw_rates = payload.get("rates") or {}
    # Single-date endpoint returns {"EUR": ...}; range endpoint returns {"YYYY-MM-DD": {"EUR": ...}}
    day_rates: Dict[str, float] = {}
    if isinstance(raw_rates, dict) and "EUR" in raw_rates and payload.get("date"):
        day_rates[str(payload["date"])] = float(raw_rates["EUR"])
    elif isinstance(raw_rates, dict):
        for k, v in raw_rates.items():
            if isinstance(v, dict) and v.get("EUR") is not None:
                day_rates[str(k)] = float(v["EUR"])

    if not day_rates:
        return out

    available_sorted = sorted(day_rates.keys())
    resolved_new: Dict[str, float] = {}
    for d in missing:
        if d in day_rates:
            resolved_new[d] = round(day_rates[d], 6)
            continue
        # Weekend or ECB holiday: carry forward latest prior business day within FX_LOOKBACK_DAYS
        d_obj = date.fromisoformat(d)
        prior = [
            k for k in available_sorted
            if k <= d and (d_obj - date.fromisoformat(k)).days <= FX_LOOKBACK_DAYS
        ]
        if prior:
            resolved_new[d] = round(day_rates[prior[-1]], 6)

    if resolved_new:
        now_ts = time.time()
        conn = connect_db(path, immediate=True, schema_tag="fx_rates", schema_fn=_ensure_fx_schema)
        try:
            for d, r in resolved_new.items():
                conn.execute(
                    "INSERT OR REPLACE INTO fx_rates(rate_date, usd_to_eur, source, fetched_at) VALUES (?, ?, ?, ?)",
                    (d, r, "frankfurter", now_ts),
                )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        out.update(resolved_new)

    return out


def _empty_period(name: str, due: str) -> Dict[str, Any]:
    return {
        "period": name,
        "due_date": due,
        "disposal_count": 0,
        "proceeds_usd": 0.0,
        "cost_usd": 0.0,
        "gross_gains_usd": 0.0,
        "allowable_losses_usd": 0.0,
        "restricted_losses_usd": 0.0,
        "net_gain_usd": 0.0,
        "proceeds_eur": 0.0,
        "cost_eur": 0.0,
        "gross_gains_eur": 0.0,
        "allowable_losses_eur": 0.0,
        "restricted_losses_eur": 0.0,
        "net_gain_eur": 0.0,
        "exemption_eur": 0.0,
        "taxable_gain_eur": 0.0,
        "estimated_tax_eur": 0.0,
    }


def _round_period(p: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in p.items():
        if isinstance(v, float):
            p[k] = round(v, 2)
    return p


def compute_irish_cgt(
    txs: List[Dict[str, Any]],
    year: Optional[int] = None,
    fx_rates: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute Irish CGT under strict FIFO, per-date EUR FX conversion, Initial/Later windows,
    €1,270 annual exemption, and 4-week Bed & Breakfast loss restriction (TCA 1997 s.581)."""
    ordered = sorted(txs, key=pf._tx_sort_key)
    fx_map = fx_rates or {}
    lots_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    buys_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    splits_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    for t in ordered:
        sym = t["symbol"]
        if t["side"] == "buy":
            buys_by_sym.setdefault(sym, []).append(t)
        elif t["side"] == "split":
            splits_by_sym.setdefault(sym, []).append(t)

    all_sales: List[Dict[str, Any]] = []
    available_years_set: set[int] = set()

    for t in ordered:
        sym = t["symbol"]
        side = t["side"]
        if side == "buy":
            qty = float(t["quantity"])
            fee = float(t.get("fee") or 0.0)
            unit_cost_usd = (qty * float(t["price"]) + fee) / qty
            lots_by_sym.setdefault(sym, []).append({
                "buy_id": t["id"],
                "trade_date": t["trade_date"],
                "qty": qty,
                "unit_cost_usd": unit_cost_usd,
                "fx_rate_eur": t.get("fx_rate_eur"),
            })
        elif side == "split":
            ratio = float(t["price"])
            if ratio > 0:
                for lot in lots_by_sym.get(sym, []):
                    lot["qty"] *= ratio
                    lot["unit_cost_usd"] /= ratio
        elif side == "sell":
            sell_year = int(t["trade_date"][:4])
            available_years_set.add(sell_year)
            sell_month = int(t["trade_date"][5:7])
            period = "initial" if sell_month <= 11 else "later"
            sell_qty = float(t["quantity"])
            sell_price = float(t["price"])
            sell_fee = float(t.get("fee") or 0.0)
            sell_fx = t.get("fx_rate_eur") if t.get("fx_rate_eur") is not None else fx_map.get(t["trade_date"])

            left = sell_qty
            q_lots = lots_by_sym.get(sym, [])
            slices: List[Dict[str, Any]] = []
            while left > pf.EPS and q_lots:
                lot = q_lots[0]
                take = lot["qty"] if abs(left - lot["qty"]) <= pf.SNAP_EPS else min(lot["qty"], left)
                fee_slice = sell_fee * (take / sell_qty) if sell_qty > pf.EPS else 0.0
                buy_cost_usd = take * lot["unit_cost_usd"]
                sell_proceeds_usd = take * sell_price - fee_slice
                gain_usd = sell_proceeds_usd - buy_cost_usd
                buy_fx = lot["fx_rate_eur"] if lot.get("fx_rate_eur") is not None else fx_map.get(lot["trade_date"])
                if buy_fx is not None and sell_fx is not None:
                    buy_cost_eur = buy_cost_usd * buy_fx
                    sell_proceeds_eur = sell_proceeds_usd * sell_fx
                    gain_eur = sell_proceeds_eur - buy_cost_eur
                else:
                    buy_cost_eur = None
                    sell_proceeds_eur = None
                    gain_eur = None

                slices.append({
                    "sell_id": t["id"],
                    "sell_date": t["trade_date"],
                    "period": period,
                    "symbol": sym,
                    "buy_id": lot["buy_id"],
                    "buy_date": lot["trade_date"],
                    "quantity": round(take, 8),
                    "buy_cost_usd": round(buy_cost_usd, 4),
                    "buy_fx": round(buy_fx, 6) if buy_fx is not None else None,
                    "buy_cost_eur": round(buy_cost_eur, 4) if buy_cost_eur is not None else None,
                    "sell_proceeds_usd": round(sell_proceeds_usd, 4),
                    "sell_fx": round(sell_fx, 6) if sell_fx is not None else None,
                    "sell_proceeds_eur": round(sell_proceeds_eur, 4) if sell_proceeds_eur is not None else None,
                    "gain_usd": round(gain_usd, 4),
                    "gain_eur": round(gain_eur, 4) if gain_eur is not None else None,
                    "note": t.get("note") or "",
                })
                lot["qty"] -= take
                left -= take
                if lot["qty"] <= pf.SNAP_EPS:
                    q_lots.pop(0)

            all_eur_ok = all(s["gain_eur"] is not None for s in slices) and len(slices) > 0
            sale_proceeds_usd = sum(s["sell_proceeds_usd"] for s in slices)
            sale_cost_usd = sum(s["buy_cost_usd"] for s in slices)
            sale_gain_usd = sum(s["gain_usd"] for s in slices)
            sale_proceeds_eur = sum(s["sell_proceeds_eur"] for s in slices) if all_eur_ok else None
            sale_cost_eur = sum(s["buy_cost_eur"] for s in slices) if all_eur_ok else None
            sale_gain_eur = sum(s["gain_eur"] for s in slices) if all_eur_ok else None

            # 4-Week Bed & Breakfast rule (TCA 1997 s.581):
            # If a disposal produces a loss and the same stock is repurchased within 28 days after,
            # the portion of the loss matched to repurchased shares cannot offset other gains.
            bed_and_breakfast = False
            repurchase_buy_ids: List[int] = []
            restricted_loss_usd = 0.0
            restricted_loss_eur = 0.0 if all_eur_ok else None
            loss_basis = sale_gain_eur if sale_gain_eur is not None else sale_gain_usd
            if loss_basis < -1e-6:
                sell_d = date.fromisoformat(t["trade_date"])
                sell_key = pf._tx_sort_key(t)
                repurchased_qty = 0.0
                for b in buys_by_sym.get(sym, []):
                    b_key = pf._tx_sort_key(b)
                    if b_key <= sell_key:
                        continue
                    b_d = date.fromisoformat(b["trade_date"])
                    days_after = (b_d - sell_d).days
                    if 0 <= days_after <= BED_AND_BREAKFAST_DAYS:
                        b_qty = float(b["quantity"])
                        # Adjust repurchase quantity for any split occurring between sell and repurchase
                        for sp in splits_by_sym.get(sym, []):
                            sp_key = pf._tx_sort_key(sp)
                            if sell_key < sp_key < b_key and float(sp["price"]) > 0:
                                b_qty /= float(sp["price"])
                        repurchased_qty += b_qty
                        repurchase_buy_ids.append(int(b["id"]))
                if repurchased_qty > pf.SNAP_EPS:
                    bed_and_breakfast = True
                    restricted_qty = min(sell_qty, repurchased_qty)
                    ratio = restricted_qty / sell_qty if sell_qty > pf.EPS else 1.0
                    if sale_gain_usd < 0:
                        restricted_loss_usd = round(abs(sale_gain_usd) * ratio, 4)
                    if sale_gain_eur is not None and sale_gain_eur < 0:
                        restricted_loss_eur = round(abs(sale_gain_eur) * ratio, 4)

            for idx, sl in enumerate(slices):
                sl["bed_and_breakfast"] = bed_and_breakfast
                sl["repurchase_buy_ids"] = repurchase_buy_ids
                # Store restricted loss on the first slice for CSV clarity without double-counting
                sl["restricted_loss_eur"] = round(restricted_loss_eur, 2) if (idx == 0 and restricted_loss_eur) else 0.0
                sl["restricted_loss_usd"] = round(restricted_loss_usd, 2) if (idx == 0 and restricted_loss_usd) else 0.0

            all_sales.append({
                "year": sell_year,
                "period": period,
                "sell_id": t["id"],
                "sell_date": t["trade_date"],
                "symbol": sym,
                "quantity": sell_qty,
                "sell_price": sell_price,
                "sell_fee": sell_fee,
                "proceeds_usd": sale_proceeds_usd,
                "cost_usd": sale_cost_usd,
                "gain_usd": sale_gain_usd,
                "proceeds_eur": sale_proceeds_eur,
                "cost_eur": sale_cost_eur,
                "gain_eur": sale_gain_eur,
                "bed_and_breakfast": bed_and_breakfast,
                "repurchase_buy_ids": repurchase_buy_ids,
                "restricted_loss_usd": restricted_loss_usd,
                "restricted_loss_eur": restricted_loss_eur,
                "slices": slices,
                "buy_dates": [s["buy_date"] for s in slices],
            })

    available_years = sorted(available_years_set, reverse=True)
    target_year = year if year is not None else (available_years[0] if available_years else datetime.now().year)
    year_sales = [s for s in all_sales if s["year"] == target_year]
    disposals = [sl for s in year_sales for sl in s["slices"]]

    missing_fx_dates: set[str] = set()
    for sl in disposals:
        if sl["buy_fx"] is None:
            missing_fx_dates.add(sl["buy_date"])
        if sl["sell_fx"] is None:
            missing_fx_dates.add(sl["sell_date"])

    initial = _empty_period("initial", f"{target_year}-12-15")
    later = _empty_period("later", f"{target_year + 1}-01-31")
    buckets = {"initial": initial, "later": later}

    for s in year_sales:
        b = buckets[s["period"]]
        b["disposal_count"] += 1
        b["proceeds_usd"] += s["proceeds_usd"]
        b["cost_usd"] += s["cost_usd"]
        g_usd = s["gain_usd"]
        if g_usd >= 0:
            b["gross_gains_usd"] += g_usd
        else:
            loss_usd = abs(g_usd)
            restr_usd = min(loss_usd, s["restricted_loss_usd"] or 0.0)
            b["restricted_losses_usd"] += restr_usd
            b["allowable_losses_usd"] += max(0.0, loss_usd - restr_usd)

        if s["gain_eur"] is not None:
            b["proceeds_eur"] += s["proceeds_eur"] or 0.0
            b["cost_eur"] += s["cost_eur"] or 0.0
            g_eur = s["gain_eur"]
            if g_eur >= 0:
                b["gross_gains_eur"] += g_eur
            else:
                loss_eur = abs(g_eur)
                restr_eur = min(loss_eur, s["restricted_loss_eur"] or 0.0)
                b["restricted_losses_eur"] += restr_eur
                b["allowable_losses_eur"] += max(0.0, loss_eur - restr_eur)

    for b in (initial, later):
        b["net_gain_usd"] = b["gross_gains_usd"] - b["allowable_losses_usd"]
        b["net_gain_eur"] = b["gross_gains_eur"] - b["allowable_losses_eur"]

    # Apply €1,270 annual exemption to Initial Period first; carry unused Initial loss & exemption to Later Period.
    initial["exemption_eur"] = min(IRISH_ANNUAL_EXEMPTION_EUR, max(0.0, initial["net_gain_eur"]))
    initial["taxable_gain_eur"] = max(0.0, initial["net_gain_eur"] - initial["exemption_eur"])
    initial["estimated_tax_eur"] = initial["taxable_gain_eur"] * IRISH_CGT_RATE

    rem_exemption = max(0.0, IRISH_ANNUAL_EXEMPTION_EUR - initial["exemption_eur"])
    carried_initial_loss = max(0.0, -initial["net_gain_eur"])
    effective_later_net = later["net_gain_eur"] - carried_initial_loss
    later["exemption_eur"] = min(rem_exemption, max(0.0, effective_later_net))
    later["taxable_gain_eur"] = max(0.0, effective_later_net - later["exemption_eur"])
    later["estimated_tax_eur"] = later["taxable_gain_eur"] * IRISH_CGT_RATE

    full_year = {
        "disposal_count": initial["disposal_count"] + later["disposal_count"],
        "proceeds_usd": initial["proceeds_usd"] + later["proceeds_usd"],
        "cost_usd": initial["cost_usd"] + later["cost_usd"],
        "gross_gains_usd": initial["gross_gains_usd"] + later["gross_gains_usd"],
        "allowable_losses_usd": initial["allowable_losses_usd"] + later["allowable_losses_usd"],
        "restricted_losses_usd": initial["restricted_losses_usd"] + later["restricted_losses_usd"],
        "net_gain_usd": initial["net_gain_usd"] + later["net_gain_usd"],
        "proceeds_eur": initial["proceeds_eur"] + later["proceeds_eur"],
        "cost_eur": initial["cost_eur"] + later["cost_eur"],
        "gross_gains_eur": initial["gross_gains_eur"] + later["gross_gains_eur"],
        "allowable_losses_eur": initial["allowable_losses_eur"] + later["allowable_losses_eur"],
        "restricted_losses_eur": initial["restricted_losses_eur"] + later["restricted_losses_eur"],
        "net_gain_eur": initial["net_gain_eur"] + later["net_gain_eur"],
        "exemption_eur": 0.0,
        "taxable_gain_eur": 0.0,
        "estimated_tax_eur": 0.0,
    }
    full_year["exemption_eur"] = min(IRISH_ANNUAL_EXEMPTION_EUR, max(0.0, full_year["net_gain_eur"]))
    full_year["taxable_gain_eur"] = max(0.0, full_year["net_gain_eur"] - full_year["exemption_eur"])
    full_year["estimated_tax_eur"] = full_year["taxable_gain_eur"] * IRISH_CGT_RATE

    warnings = [
        {
            "sell_id": s["sell_id"],
            "sell_date": s["sell_date"],
            "symbol": s["symbol"],
            "restricted_loss_usd": round(s["restricted_loss_usd"], 2),
            "restricted_loss_eur": round(s["restricted_loss_eur"], 2) if s["restricted_loss_eur"] is not None else None,
            "repurchase_buy_ids": s["repurchase_buy_ids"],
        }
        for s in year_sales
        if s["bed_and_breakfast"]
    ]

    return {
        "year": target_year,
        "available_years": available_years,
        "exemption_limit_eur": IRISH_ANNUAL_EXEMPTION_EUR,
        "cgt_rate": IRISH_CGT_RATE,
        "initial_period": _round_period(initial),
        "later_period": _round_period(later),
        "full_year": _round_period(full_year),
        "disposals": disposals,
        "bed_and_breakfast_warnings": warnings,
        "missing_fx_dates": sorted(missing_fx_dates),
        "fx_complete": len(missing_fx_dates) == 0,
    }


def cgt_report(
    year: Optional[int] = None,
    path: Optional[Path] = None,
    fetch_fx: bool = True,
    fetcher: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    conn = pf._conn(path)
    try:
        txs = pf._transactions(conn)
    finally:
        conn.close()

    fx_dates = sorted({
        t["trade_date"]
        for t in txs
        if t["side"] in ("buy", "sell") and t.get("fx_rate_eur") is None
    })
    fx_rates: Dict[str, float] = {}
    if fx_dates:
        if fetch_fx:
            fx_rates = fetch_usd_to_eur_rates(fx_dates, path=path, fetcher=fetcher)
        else:
            # Use already-cached rates without hitting network
            conn_fx = connect_db(path, schema_tag="fx_rates", schema_fn=_ensure_fx_schema)
            try:
                placeholders = ",".join("?" for _ in fx_dates)
                rows = conn_fx.execute(
                    f"SELECT rate_date, usd_to_eur FROM fx_rates WHERE rate_date IN ({placeholders})",
                    tuple(fx_dates),
                ).fetchall()
                fx_rates = {r["rate_date"]: float(r["usd_to_eur"]) for r in rows}
            finally:
                conn_fx.close()
    return compute_irish_cgt(txs, year=year, fx_rates=fx_rates)


def render_cgt_csv(report: Dict[str, Any]) -> str:
    buf = io.StringIO()
    buf.write("\ufeff")
    w = csv.writer(buf)
    w.writerow([
        "Tax Year", "Period", "Sell Date", "Symbol", "Sell ID", "Buy Date", "Buy ID",
        "Quantity", "Buy Cost (USD)", "Buy FX (USD->EUR)", "Buy Cost (EUR)",
        "Sell Proceeds (USD)", "Sell FX (USD->EUR)", "Sell Proceeds (EUR)",
        "Gain/Loss (USD)", "Gain/Loss (EUR)",
        "Bed & Breakfast Restricted", "Restricted Loss (EUR)", "Repurchase Buy IDs", "Note",
    ])
    yr = report["year"]
    for d in report["disposals"]:
        w.writerow([
            yr,
            "Initial (Jan-Nov)" if d["period"] == "initial" else "Later (Dec)",
            d["sell_date"],
            d["symbol"],
            d["sell_id"],
            d["buy_date"],
            d["buy_id"],
            f"{d['quantity']:.8g}",
            f"{d['buy_cost_usd']:.2f}",
            f"{d['buy_fx']:.6f}" if d["buy_fx"] is not None else "",
            f"{d['buy_cost_eur']:.2f}" if d["buy_cost_eur"] is not None else "",
            f"{d['sell_proceeds_usd']:.2f}",
            f"{d['sell_fx']:.6f}" if d["sell_fx"] is not None else "",
            f"{d['sell_proceeds_eur']:.2f}" if d["sell_proceeds_eur"] is not None else "",
            f"{d['gain_usd']:.2f}",
            f"{d['gain_eur']:.2f}" if d["gain_eur"] is not None else "",
            "YES" if d["bed_and_breakfast"] else "NO",
            f"{d['restricted_loss_eur']:.2f}" if d["restricted_loss_eur"] else "0.00",
            ";".join(str(x) for x in d["repurchase_buy_ids"]),
            d["note"],
        ])

    w.writerow([])
    w.writerow(["SUMMARY", "Disposals", "Proceeds (EUR)", "Cost (EUR)", "Gross Gains (EUR)",
                "Allowable Losses (EUR)", "Restricted Losses (EUR)", "Net Gain (EUR)",
                "Exemption (EUR)", "Taxable Gain (EUR)", "Estimated CGT 33% (EUR)"])
    for label, p in (
        (f"Initial Period (Jan-Nov {yr}, due {report['initial_period']['due_date']})", report["initial_period"]),
        (f"Later Period (Dec {yr}, due {report['later_period']['due_date']})", report["later_period"]),
        (f"Full Year ({yr})", report["full_year"]),
    ):
        w.writerow([
            label,
            p["disposal_count"],
            f"{p['proceeds_eur']:.2f}",
            f"{p['cost_eur']:.2f}",
            f"{p['gross_gains_eur']:.2f}",
            f"{p['allowable_losses_eur']:.2f}",
            f"{p['restricted_losses_eur']:.2f}",
            f"{p['net_gain_eur']:.2f}",
            f"{p['exemption_eur']:.2f}",
            f"{p['taxable_gain_eur']:.2f}",
            f"{p['estimated_tax_eur']:.2f}",
        ])
    return buf.getvalue()


def render_transactions_csv(txs: List[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    buf.write("\ufeff")
    w = csv.writer(buf)
    w.writerow([
        "ID", "Date", "Time", "Symbol", "Type", "Quantity", "Price / Ratio / Amount",
        "Fee", "Currency", "FX Rate (USD->EUR)", "Avg Cost", "Realised P/L (Avg)",
        "FIFO P/L", "Swing P/L", "Lot Allocations", "Note",
    ])
    for t in txs:
        allocs = t.get("lot_allocations")
        alloc_str = "; ".join(f"#{a['buy_id']}:{a['quantity']:g}" for a in allocs) if allocs else ""
        w.writerow([
            t["id"],
            t["trade_date"],
            t.get("trade_time") or "",
            t["symbol"],
            t["side"],
            f"{t['quantity']:.8g}" if t.get("quantity") else "0",
            f"{t['price']:.6g}",
            f"{t['fee']:.4g}" if t.get("fee") else "0",
            t.get("currency") or "USD",
            f"{t['fx_rate_eur']:.6f}" if t.get("fx_rate_eur") is not None else "",
            f"{t['sale_avg_cost']:.4f}" if t.get("sale_avg_cost") is not None else "",
            f"{t['sale_profit']:.2f}" if t.get("sale_profit") is not None else "",
            f"{t['sale_fifo_profit']:.2f}" if t.get("sale_fifo_profit") is not None else "",
            f"{t['sale_swing_profit']:.2f}" if t.get("sale_swing_profit") is not None else "",
            alloc_str,
            t.get("note") or "",
        ])
    return buf.getvalue()

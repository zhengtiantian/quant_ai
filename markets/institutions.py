"""Institutions on each held and watched stock, and what well-known investors are doing (2026-11-29).

Five sources, all free:

1. 13F (SEC EDGAR): the long positions (and listed puts / calls) of ~27 well-known funds, filed within
   45 days of each quarter's end, so they cluster around Feb 14, May 15, Aug 14 and Nov 14. Each
   fund's two newest quarters are kept, so a position reads as new / added / trimmed / sold out.
   CUSIPs are turned into tickers by OpenFIGI (free, no key, 25 requests a minute).
2. Schedules 13D / 13G (SEC): a holder crossing 5% of a company, an activist (13D) within 5 business
   days. Read from each followed stock's filing list and from each tracked fund's own list, so a
   fund's new stake in any company reaches the feed the day it is filed.
3. Form 4 (SEC): insiders' trades, filed within 2 business days. An open-market buy (code P) is the
   one people watch; sales are mostly scheduled (10b5-1) and are marked so.
4. Short interest (Yahoo through yfinance): shares sold short against the float, against the prior
   month, and days to cover. FINRA publishes it twice a month; US rules do not disclose who is short.
5. News (quant_data's store): titles naming a short seller (Muddy Waters, Citron, ...), an activist
   (Elliott, Starboard, ...) or a tracked fund with a buy / sell word; matched by rules, and a stock
   is attached only when the title names it.

Storage: institutions.db next to markets.db, its own file, so a long 13F write never holds the
portfolio's database (2026-11-18: markets.db locks broke the daily action twice).

Refresh (own thread, started by background.py): funds every 3 hours (hourly in the 13F windows),
followed stocks' filings hourly on weekdays 07:00-23:00 Dublin, short interest twice a day, news
every 30 minutes, CUSIP lookups whenever some are pending. The SEC asks for at most 10 requests a
second: one every 0.2 s here.
"""
from __future__ import annotations

import io
import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

from .config import DATA_DIR, connect_db

DB_PATH = DATA_DIR / "institutions.db"
DUBLIN = ZoneInfo("Europe/Dublin")

# The same identity quant_ai's catalysts already use with the SEC (no personal address).
SEC_HEADERS = {"User-Agent": "QuantTradePortfolio/1.0 (personal-research@quant.local)"}
SEC_GAP = 0.2                    # seconds between two SEC requests
OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"
OPENFIGI_GAP = 2.6               # 25 requests a minute without a key
OPENFIGI_BATCH = 10              # jobs per request without a key
OPENFIGI_BACKOFF = 600           # after a 429
FIGI_RETRY_DAYS = 30             # a CUSIP OpenFIGI did not know is asked again after this long
YAHOO_GAP = 2.0

KEEP_PERIODS = 2                 # quarters per fund on a first load
OWNERSHIP_DAYS = 730             # 13D / 13G filings on a followed stock read back this far (the XML form began Dec 2024)
FUND_OWNERSHIP_DAYS = 400        # a tracked fund's own 13D / 13G filings on any company
INSIDER_DAYS = 180               # Form 4 read back this far
NEWS_DAYS = 120                  # news scanned back this far on a first pass
MAX_FILINGS_PER_PASS = 150       # per stock or fund, so one pass stays bounded

FUND_EVERY = 3 * 3600
FUND_EVERY_WINDOW = 3600
ISSUER_EVERY_DAY = 3600
ISSUER_EVERY_OFF = 4 * 3600
SHORT_EVERY = 12 * 3600
NEWS_EVERY = 1800

# Well-known managers, verified against EDGAR on 2026-11-29 (name and a 13F for Q3 2026, Pershing's newest
# is Q1). Scion (Burry) stopped filing in 2025, Greenlight and Jana in 2023: left out, their news still counts.
# style "conviction": a few large positions, each one a view; "quant": thousands of positions and option
# hedges, shown on a stock but kept out of the feed.
FUNDS: List[Dict[str, Any]] = [
    {"key": "berkshire", "cik": 1067983, "name": "Berkshire Hathaway", "zh": "伯克希尔", "who": "Buffett / Abel", "style": "conviction"},
    {"key": "duquesne", "cik": 1536411, "name": "Duquesne", "zh": "杜肯", "who": "Druckenmiller", "style": "conviction"},
    {"key": "appaloosa", "cik": 1656456, "name": "Appaloosa", "zh": "Appaloosa", "who": "Tepper", "style": "conviction"},
    {"key": "pershing", "cik": 1336528, "name": "Pershing Square", "zh": "潘兴广场", "who": "Ackman", "style": "conviction"},
    {"key": "coatue", "cik": 1135730, "name": "Coatue", "zh": "Coatue", "who": "Laffont", "style": "conviction"},
    {"key": "tiger", "cik": 1167483, "name": "Tiger Global", "zh": "老虎环球", "who": "Coleman", "style": "conviction"},
    {"key": "third_point", "cik": 1040273, "name": "Third Point", "zh": "第三点", "who": "Loeb", "style": "conviction"},
    {"key": "baupost", "cik": 1061768, "name": "Baupost", "zh": "Baupost", "who": "Klarman", "style": "conviction"},
    {"key": "elliott", "cik": 1791786, "name": "Elliott", "zh": "艾略特", "who": "Singer", "style": "conviction"},
    {"key": "icahn", "cik": 921669, "name": "Icahn", "zh": "伊坎", "who": "Carl Icahn", "style": "conviction"},
    {"key": "soros", "cik": 1029160, "name": "Soros Fund", "zh": "索罗斯基金", "who": "Soros", "style": "conviction"},
    {"key": "lone_pine", "cik": 1061165, "name": "Lone Pine", "zh": "孤松", "who": "Mandel", "style": "conviction"},
    {"key": "viking", "cik": 1103804, "name": "Viking Global", "zh": "维京环球", "who": "Halvorsen", "style": "conviction"},
    {"key": "paulson", "cik": 1035674, "name": "Paulson & Co", "zh": "保尔森", "who": "John Paulson", "style": "conviction"},
    {"key": "ark", "cik": 1697748, "name": "ARK", "zh": "方舟", "who": "Cathie Wood", "style": "conviction"},
    {"key": "gates", "cik": 1166559, "name": "Gates Foundation", "zh": "盖茨基金会", "who": "Gates Foundation Trust", "style": "conviction"},
    {"key": "himalaya", "cik": 1709323, "name": "Himalaya", "zh": "喜马拉雅", "who": "Li Lu", "style": "conviction"},
    {"key": "starboard", "cik": 1517137, "name": "Starboard", "zh": "Starboard", "who": "Jeff Smith", "style": "conviction"},
    {"key": "trian", "cik": 1345471, "name": "Trian", "zh": "Trian", "who": "Peltz", "style": "conviction"},
    {"key": "valueact", "cik": 1418814, "name": "ValueAct", "zh": "ValueAct", "who": "ValueAct", "style": "conviction"},
    {"key": "bridgewater", "cik": 1350694, "name": "Bridgewater", "zh": "桥水", "who": "Dalio", "style": "quant"},
    {"key": "renaissance", "cik": 1037389, "name": "Renaissance", "zh": "文艺复兴", "who": "Renaissance Technologies", "style": "quant"},
    {"key": "citadel", "cik": 1423053, "name": "Citadel", "zh": "城堡", "who": "Griffin", "style": "quant"},
    {"key": "de_shaw", "cik": 1009207, "name": "D. E. Shaw", "zh": "德劭", "who": "D. E. Shaw", "style": "quant"},
    {"key": "two_sigma", "cik": 1179392, "name": "Two Sigma", "zh": "Two Sigma", "who": "Two Sigma", "style": "quant"},
    {"key": "point72", "cik": 1603466, "name": "Point72", "zh": "Point72", "who": "Cohen", "style": "quant"},
    {"key": "millennium", "cik": 1273087, "name": "Millennium", "zh": "千禧", "who": "Englander", "style": "quant"},
]
FUND_BY_CIK = {f["cik"]: f for f in FUNDS}

# A 13F change reaches the feed when it is large for that fund
FEED_MIN_PCT_NEW = 1.0           # a new or closed position at least this share of the fund's long book
FEED_MIN_PCT_CHANGE = 2.0        # an add or trim on a position at least this large...
FEED_MIN_CHANGE = 25.0           # ...by at least this much
QUANT_MIN_CHANGE = 50.0          # a quant fund's add or trim on a followed stock, at least this much
SHORT_MOVE = 15.0                # short interest this much above or below the prior month reaches the feed
# An insider trade reaches the feed and the column at this size: TSMC's officers (filing Form 4 since the 2026
# foreign-insider rule) buy 1,000 shares a month on a plan, which is not news; most sales are scheduled.
MIN_INSIDER_BUY = 100_000
MIN_INSIDER_SALE = 1_000_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT, at REAL);
CREATE TABLE IF NOT EXISTS f13_filings (
    accession TEXT PRIMARY KEY, cik INTEGER NOT NULL, form TEXT, period TEXT, filed TEXT,
    amendment_type TEXT, positions INTEGER, total_value REAL, loaded_at REAL);
CREATE TABLE IF NOT EXISTS f13_holdings (
    cik INTEGER NOT NULL, period TEXT NOT NULL, cusip TEXT NOT NULL, put_call TEXT NOT NULL DEFAULT '',
    issuer TEXT, title TEXT, shares REAL, value REAL, PRIMARY KEY (cik, period, cusip, put_call));
CREATE INDEX IF NOT EXISTS f13_holdings_cusip ON f13_holdings(cusip);
CREATE TABLE IF NOT EXISTS cusip_map (cusip TEXT PRIMARY KEY, ticker TEXT, name TEXT, sec_type TEXT, checked_at REAL);
CREATE INDEX IF NOT EXISTS cusip_map_ticker ON cusip_map(ticker);
CREATE TABLE IF NOT EXISTS ownership (
    accession TEXT PRIMARY KEY, form TEXT, filed TEXT, event_date TEXT, issuer_cik INTEGER, issuer_name TEXT,
    ticker TEXT, cusip TEXT, filer_cik INTEGER, filer_name TEXT, pct REAL, shares REAL, amendment_no INTEGER,
    url TEXT, first_seen REAL);
CREATE INDEX IF NOT EXISTS ownership_ticker ON ownership(ticker, filed);
CREATE INDEX IF NOT EXISTS ownership_filed ON ownership(filed);
CREATE TABLE IF NOT EXISTS insider_tx (
    accession TEXT NOT NULL, seq INTEGER NOT NULL, ticker TEXT, issuer_cik INTEGER, owner TEXT, owner_cik INTEGER,
    title TEXT, is_director INTEGER, is_officer INTEGER, is_ten_pct INTEGER, tx_date TEXT, code TEXT, shares REAL,
    price REAL, acq_disp TEXT, owned_after REAL, plan INTEGER, filed TEXT, url TEXT, first_seen REAL,
    PRIMARY KEY (accession, seq));
CREATE INDEX IF NOT EXISTS insider_tx_ticker ON insider_tx(ticker, tx_date);
CREATE TABLE IF NOT EXISTS seen (accession TEXT PRIMARY KEY, kind TEXT, note TEXT, at REAL);
CREATE TABLE IF NOT EXISTS short_interest (
    symbol TEXT NOT NULL, date TEXT NOT NULL, shares_short REAL, prior_shares REAL, prior_date TEXT,
    pct_float REAL, ratio REAL, float_shares REAL, inst_pct REAL, insider_pct REAL, fetched_at REAL,
    PRIMARY KEY (symbol, date));
CREATE TABLE IF NOT EXISTS short_fetch (symbol TEXT PRIMARY KEY, fetched_at REAL, error TEXT);
CREATE TABLE IF NOT EXISTS inst_news (
    url TEXT PRIMARY KEY, date TEXT, title TEXT, source TEXT, actor TEXT, actor_name TEXT, actor_kind TEXT,
    direction INTEGER, symbols TEXT, first_seen REAL);
CREATE INDEX IF NOT EXISTS inst_news_date ON inst_news(date);
"""

_run_lock = threading.Lock()
_started = threading.Event()
_sec_lock = threading.Lock()
_sec_last = [0.0]
_figi_paused_until = [0.0]


def _conn(path: Optional[Path] = None, *, immediate: bool = False) -> sqlite3.Connection:
    return connect_db(path or DB_PATH, immediate=immediate, schema_tag="institutions",
                      schema_fn=lambda c: c.executescript(SCHEMA))


def _write(path: Optional[Path], fn) -> Any:
    conn = _conn(path, immediate=True)
    try:
        out = fn(conn)
        conn.execute("COMMIT")
        return out
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _read(path: Optional[Path], sql: str, args: Iterable[Any] = ()) -> List[sqlite3.Row]:
    conn = _conn(path)
    try:
        return conn.execute(sql, list(args)).fetchall()
    finally:
        conn.close()


def _kv_get(key: str, path: Optional[Path] = None) -> Tuple[Optional[str], float]:
    rows = _read(path, "SELECT v, at FROM kv WHERE k = ?", (key,))
    return (rows[0]["v"], rows[0]["at"] or 0.0) if rows else (None, 0.0)


def _kv_set(key: str, value: Optional[str], path: Optional[Path] = None) -> None:
    _write(path, lambda c: c.execute("INSERT INTO kv(k, v, at) VALUES (?, ?, ?) ON CONFLICT(k) DO UPDATE SET "
                                     "v = excluded.v, at = excluded.at", (key, value, time.time())))


# ------------------------------------------------------------------ small helpers

def _num(v: Any) -> float:
    try:
        return float(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return 0.0


def _opt_num(v: Any) -> Optional[float]:
    if v is None or str(v).strip() == "":
        return None
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError:
        return None


def _int(v: Any) -> Optional[int]:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def _iso(d: Optional[str]) -> Optional[str]:
    """'03/31/2026', '2026-03-31' or '09-30-2026' as '2026-03-31'."""
    if not d:
        return None
    d = d.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y"):
        try:
            return datetime.strptime(d[:10], fmt).date().isoformat()
        except ValueError:
            continue
    return None


def quarter(period: Optional[str]) -> str:
    """'2026-09-30' as 'Q3 2026'."""
    if not period:
        return ""
    y, m = int(period[:4]), int(period[5:7])
    return f"Q{(m - 1) // 3 + 1} {y}"


def money(v: Optional[float]) -> str:
    if v is None:
        return ""
    a = abs(v)
    s = f"${a / 1e9:.1f}B" if a >= 1e9 else f"${a / 1e6:.1f}M" if a >= 1e6 else f"${a / 1e3:.0f}K" if a >= 1e3 else f"${a:,.0f}"
    return ("-" if v < 0 else "") + s


def _shares(v: Optional[float]) -> str:
    if v is None:
        return ""
    a = abs(v)
    return f"{a / 1e9:.2f}B" if a >= 1e9 else f"{a / 1e6:.2f}M" if a >= 1e6 else f"{a / 1e3:.1f}K" if a >= 1e3 else f"{a:,.0f}"


def _local(tag: Any) -> str:
    return tag.split("}", 1)[1] if isinstance(tag, str) and "}" in tag else str(tag)


def _xml(data: bytes) -> ET.Element:
    root = ET.fromstring(data)
    for el in root.iter():
        if isinstance(el.tag, str):
            el.tag = _local(el.tag)
    return root


def _find(el: ET.Element, name: str) -> Optional[ET.Element]:
    n = name.lower()
    for c in el.iter():
        if isinstance(c.tag, str) and c.tag.lower() == n:
            return c
    return None


def _findall(el: ET.Element, name: str) -> List[ET.Element]:
    n = name.lower()
    return [c for c in el.iter() if isinstance(c.tag, str) and c.tag.lower() == n]


def _text(el: Optional[ET.Element], name: str) -> Optional[str]:
    """The text of the first element called `name` under el (any case); a Form 4 <value> child counts."""
    if el is None:
        return None
    c = _find(el, name)
    if c is None:
        return None
    v = c.find("value")
    t = (v.text if v is not None else c.text) or ""
    t = t.strip()
    return t or None


def _archive(cik: int, accession: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/"


def _raw_doc(primary: str) -> str:
    """'xslF345X06/form4.xml' -> 'form4.xml': the XML under the SEC's rendered view."""
    return primary.split("/")[-1]


# ------------------------------------------------------------------ fetching

def _sec_get(url: str, *, as_json: bool = False, timeout: float = 60.0) -> Any:
    for attempt in range(3):
        with _sec_lock:
            wait = SEC_GAP - (time.time() - _sec_last[0])
            if wait > 0:
                time.sleep(wait)
            _sec_last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers=SEC_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            return json.loads(data) if as_json else data
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 2:
                time.sleep(15 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt < 2:
                time.sleep(5)
                continue
            raise
    raise RuntimeError("unreachable")


def _recent(sub: Dict[str, Any]) -> List[Dict[str, str]]:
    r = (sub.get("filings") or {}).get("recent") or {}
    forms = r.get("form") or []
    col = lambda k: r.get(k) or [""] * len(forms)  # noqa: E731
    accs, filed, report, prim = col("accessionNumber"), col("filingDate"), col("reportDate"), col("primaryDocument")
    return [{"form": forms[i], "accession": accs[i], "filed": filed[i], "report": report[i], "primary": prim[i]}
            for i in range(len(forms))]


def _is_schedule(form: str) -> bool:
    return form.startswith("SCHEDULE 13D") or form.startswith("SCHEDULE 13G")


def ticker_map(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """{ticker: {'cik': int, 'title': str}} from the SEC's company list, kept a week."""
    raw, at = _kv_get("sec:company_tickers", path)
    if raw and time.time() - at < 7 * 86400:
        return json.loads(raw)
    try:
        data = _sec_get("https://www.sec.gov/files/company_tickers.json", as_json=True)
    except Exception:  # noqa: BLE001 - an old copy is better than none
        return json.loads(raw) if raw else {}
    out: Dict[str, Dict[str, Any]] = {}
    for v in (data or {}).values():
        t = str(v.get("ticker") or "").upper().replace(".", "-")
        if t and v.get("cik_str") is not None and t not in out:
            out[t] = {"cik": int(v["cik_str"]), "title": v.get("title") or ""}
    _kv_set("sec:company_tickers", json.dumps(out), path)
    return out


def cik_tickers(tmap: Dict[str, Dict[str, Any]]) -> Dict[int, str]:
    """The first-listed ticker per CIK (the SEC lists the main class first)."""
    out: Dict[int, str] = {}
    for t, v in tmap.items():
        out.setdefault(int(v["cik"]), t)
    return out


# ------------------------------------------------------------------ parsing

def parse_infotable(data: bytes) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """A 13F information table summed per (CUSIP, put/call): one fund splits a position across its managers."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    want = {"nameofissuer", "titleofclass", "cusip", "value", "sshprnamt", "sshprnamttype", "putcall"}
    for _, el in ET.iterparse(io.BytesIO(data), events=("end",)):
        if _local(el.tag) != "infoTable":
            continue
        vals: Dict[str, str] = {}
        for c in el.iter():
            t = _local(c.tag).lower()
            if t in want and t not in vals:
                vals[t] = (c.text or "").strip()
        el.clear()
        if (vals.get("sshprnamttype") or "SH").upper() != "SH":           # bonds' principal amounts
            continue
        cusip = (vals.get("cusip") or "").upper()
        if not cusip:
            continue
        pc = (vals.get("putcall") or "").strip().capitalize()
        row = out.setdefault((cusip, pc), {"issuer": vals.get("nameofissuer"), "title": vals.get("titleofclass"),
                                           "shares": 0.0, "value": 0.0})
        row["shares"] += _num(vals.get("sshprnamt"))
        row["value"] += _num(vals.get("value"))
    return out


def scale_thousands(holdings: Dict[Tuple[str, str], Dict[str, Any]]) -> bool:
    """Values have been in dollars since 2023, but some funds (Baupost, Duquesne in 2026) still file thousands:
    a median price per share under $0.50 across the book means thousands. Fixed in place; True when scaled."""
    prices = sorted(h["value"] / h["shares"] for (c, pc), h in holdings.items() if not pc and h["shares"] > 0)
    if not prices or prices[len(prices) // 2] >= 0.5:
        return False
    for h in holdings.values():
        h["value"] *= 1000
    return True


def parse_ownership(data: bytes) -> Dict[str, Any]:
    """A Schedule 13D or 13G (the XML form, Dec 2024 on): the company, the filer, the largest stake reported."""
    root = _xml(data)
    filer = _find(root, "filerInfo")
    filer_cik = _int(_text(filer, "cik")) if filer is not None else None
    persons = []
    for p in _findall(root, "reportingPersonInfo") + _findall(root, "coverPageHeaderReportingPersonDetails"):
        persons.append({
            "name": _text(p, "reportingPersonName"),
            "cik": _int(_text(p, "reportingPersonCIK")),
            "pct": _opt_num(_text(p, "classPercent") or _text(p, "percentOfClass")),
            "shares": _opt_num(_text(p, "reportingPersonBeneficiallyOwnedAggregateNumberOfShares")
                               or _text(p, "aggregateAmountOwned")),
        })
    persons = [p for p in persons if p["name"]]
    top = max(persons, key=lambda p: p["pct"] or 0) if persons else {}
    main = next((p for p in persons if filer_cik and p["cik"] == filer_cik), None) or (persons[0] if persons else {})
    return {
        "form": _text(root, "submissionType"),
        "issuer_cik": _int(_text(root, "issuerCik")),
        "issuer_name": _text(root, "issuerName"),
        "cusip": _text(root, "issuerCusipNumber"),
        "event_date": _iso(_text(root, "eventDateRequiresFilingThisStatement") or _text(root, "dateOfEvent")),
        "filer_cik": filer_cik,
        "filer_name": main.get("name"),
        "pct": top.get("pct"),
        "shares": top.get("shares"),
        "amendment_no": _int(_text(root, "amendmentNo")),
    }


def parse_form4(data: bytes) -> Dict[str, Any]:
    """A Form 4: who (and their role), whether a 10b5-1 plan applies, and each non-derivative trade."""
    root = _xml(data)
    issuer = _find(root, "issuer")
    owners = []
    for o in _findall(root, "reportingOwner"):
        rel = _find(o, "reportingOwnerRelationship")
        flag = lambda n: (_text(rel, n) or "0").lower() in ("1", "true")  # noqa: E731
        owners.append({"name": _text(o, "rptOwnerName"), "cik": _int(_text(o, "rptOwnerCik")),
                       "director": flag("isDirector"), "officer": flag("isOfficer"),
                       "ten_pct": flag("isTenPercentOwner"), "title": _text(rel, "officerTitle")})
    txs = []
    for t in _findall(root, "nonDerivativeTransaction"):
        txs.append({
            "date": _iso(_text(t, "transactionDate")),
            "code": _text(t, "transactionCode"),
            "shares": _opt_num(_text(t, "transactionShares")),
            "price": _opt_num(_text(t, "transactionPricePerShare")),
            "ad": _text(t, "transactionAcquiredDisposedCode"),
            "after": _opt_num(_text(t, "sharesOwnedFollowingTransaction")),
        })
    return {
        "issuer_cik": _int(_text(issuer, "issuerCik")),
        "ticker": (_text(issuer, "issuerTradingSymbol") or "").upper().replace(".", "-") or None,
        "owners": owners,
        "plan": (_text(root, "aff10b5One") or "0").lower() in ("1", "true"),
        "txs": txs,
    }


def owner_title(o: Dict[str, Any]) -> str:
    if o.get("title"):
        return o["title"]
    if o.get("officer"):
        return "Officer"
    if o.get("director"):
        return "Director"
    if o.get("ten_pct"):
        return "10% owner"
    return "Insider"


def _person(name: Optional[str]) -> str:
    """'TAN LIP BU' -> 'Tan Lip Bu'; entity names keep their own case when mixed."""
    if not name:
        return ""
    return name.title() if name.isupper() else name


# ------------------------------------------------------------------ 13F

def _load_13f(cik: int, r: Dict[str, str], path: Optional[Path]) -> Dict[str, Any]:
    acc = r["accession"]
    base = _archive(cik, acc)
    idx = _sec_get(base + "index.json", as_json=True)
    items = (idx.get("directory") or {}).get("item") or []
    sizes = {it["name"]: _num(it.get("size")) for it in items}
    amend = None
    if r["form"].endswith("/A"):
        try:
            amend = (_text(_xml(_sec_get(base + "primary_doc.xml")), "amendmentType") or "").upper() or None
        except Exception:  # noqa: BLE001
            amend = None
    tables = [n for n in sizes if n.lower().endswith(".xml") and n.lower() != "primary_doc.xml"]
    holdings = parse_infotable(_sec_get(base + max(tables, key=lambda n: sizes[n]))) if tables else {}
    scale_thousands(holdings)
    period = r["report"]
    rows = [(cik, period, c, pc, h["issuer"], h["title"], h["shares"], h["value"]) for (c, pc), h in holdings.items()]
    long_value = sum(h["value"] for (c, pc), h in holdings.items() if not pc)

    def write(conn: sqlite3.Connection) -> None:
        if amend == "NEW HOLDINGS":
            conn.executemany(
                "INSERT INTO f13_holdings(cik, period, cusip, put_call, issuer, title, shares, value) VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT(cik, period, cusip, put_call) DO UPDATE SET shares = shares + excluded.shares, "
                "value = value + excluded.value", rows)
        elif rows or r["form"] == "13F-HR":
            conn.execute("DELETE FROM f13_holdings WHERE cik = ? AND period = ?", (cik, period))
            conn.executemany("INSERT INTO f13_holdings(cik, period, cusip, put_call, issuer, title, shares, value) "
                             "VALUES (?,?,?,?,?,?,?,?)", rows)
        conn.execute("INSERT OR REPLACE INTO f13_filings(accession, cik, form, period, filed, amendment_type, positions, "
                     "total_value, loaded_at) VALUES (?,?,?,?,?,?,?,?,?)",
                     (acc, cik, r["form"], period, r["filed"], amend, len(rows), long_value, time.time()))
    _write(path, write)
    return {"accession": acc, "period": period, "positions": len(rows), "amendment": amend}


def sync_fund(f: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    cik = f["cik"]
    rows = _recent(_sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", as_json=True))
    known = {x["accession"] for x in _read(path, "SELECT accession FROM f13_filings WHERE cik = ?", (cik,))}
    stored = sorted({x["period"] for x in _read(path, "SELECT DISTINCT period FROM f13_filings WHERE cik = ?", (cik,))})
    periods = sorted({x["report"] for x in rows if x["form"] == "13F-HR" and x["report"]}, reverse=True)
    keep = {p for p in periods if p >= stored[0]} | set(stored) if stored else set(periods[:KEEP_PERIODS])
    todo = sorted((x for x in rows if x["form"] in ("13F-HR", "13F-HR/A") and x["accession"] not in known
                   and x["report"] in keep), key=lambda x: (x["filed"], x["accession"]))
    loaded = []
    for x in todo:
        try:
            loaded.append(_load_13f(cik, x, path))
        except Exception as e:  # noqa: BLE001 - one filing failing must not stop the fund
            print(f"[institutions] 13F {f['key']} {x['accession']} failed: {type(e).__name__}: {e}")
    # a quant fund's hundreds of passive 13Gs on small companies are not read: a followed stock's come from its own list
    stakes = _load_schedules([x for x in rows if _is_schedule(x["form"])], cik, path, FUND_OWNERSHIP_DAYS) \
        if f["style"] == "conviction" else 0
    return {"fund": f["key"], "filings": len(loaded), "stakes": stakes}


def map_cusips(path: Optional[Path] = None, max_requests: int = 20, followed_names: Optional[List[str]] = None) -> int:
    """Look tickers up for CUSIPs not yet mapped: a followed company's first, then conviction funds', then by size."""
    if time.time() < _figi_paused_until[0]:
        return 0
    conviction = [f["cik"] for f in FUNDS if f["style"] == "conviction"]
    rows = _read(path, f"""
        SELECT h.cusip, MAX(h.issuer) AS issuer, MAX(h.cik IN ({','.join('?' * len(conviction))})) AS conv, MAX(h.value) AS v
        FROM f13_holdings h LEFT JOIN cusip_map m ON m.cusip = h.cusip
        WHERE m.cusip IS NULL OR (m.ticker IS NULL AND m.checked_at < ?) GROUP BY h.cusip""",
                 [*conviction, time.time() - FIGI_RETRY_DAYS * 86400])
    if not rows:
        return 0
    names = [n for n in (followed_names or []) if n]

    def prio(r: sqlite3.Row) -> Tuple[int, float]:
        issuer = (r["issuer"] or "").lower()
        if any(re.search(rf"\b{re.escape(n)}\b", issuer) for n in names):
            return (0, -(r["v"] or 0))
        return (1 if r["conv"] else 2, -(r["v"] or 0))
    todo = [r["cusip"] for r in sorted(rows, key=prio)][:max_requests * OPENFIGI_BATCH]
    done = 0
    for i in range(0, len(todo), OPENFIGI_BATCH):
        batch = todo[i:i + OPENFIGI_BATCH]
        # a CUSIP starting with a letter is a CINS (a company incorporated abroad: Seagate G7997R103, ASML N07059210)
        body = json.dumps([{"idType": "ID_CINS" if c[:1].isalpha() else "ID_CUSIP", "idValue": c, "exchCode": "US"}
                           for c in batch]).encode()
        req = urllib.request.Request(OPENFIGI_URL, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                _figi_paused_until[0] = time.time() + OPENFIGI_BACKOFF
                break
            raise
        now = time.time()
        out = []
        for c, res in zip(batch, result):
            data = (res or {}).get("data") or []
            best = next((d for d in data if d.get("marketSector") == "Equity"), data[0] if data else None)
            ticker = (best or {}).get("ticker")
            ticker = ticker.upper().replace("/", "-").replace(".", "-") if ticker else None
            out.append((c, ticker, (best or {}).get("name"), (best or {}).get("securityType2") or (best or {}).get("securityType"), now))
        _write(path, lambda conn: conn.executemany("INSERT OR REPLACE INTO cusip_map(cusip, ticker, name, sec_type, checked_at) "
                                                   "VALUES (?,?,?,?,?)", out))
        done += len(out)
        time.sleep(OPENFIGI_GAP)
    return done


_agg_cache: Dict[str, Any] = {}


def _aggregates(path: Optional[Path]) -> Dict[str, Any]:
    """Each fund's quarters (newest first), when each was filed, and its long book's value; recomputed after a new 13F."""
    ver = (str(path or DB_PATH), _read(path, "SELECT COUNT(*) AS n, MAX(loaded_at) AS t FROM f13_filings")[0]["t"])
    if _agg_cache.get("ver") == ver:
        return _agg_cache["data"]
    periods: Dict[int, List[str]] = {}
    for r in _read(path, "SELECT DISTINCT cik, period FROM f13_filings ORDER BY period DESC"):
        periods.setdefault(r["cik"], []).append(r["period"])
    filed = {(r["cik"], r["period"]): r["filed"] for r in
             _read(path, "SELECT cik, period, MIN(filed) AS filed FROM f13_filings WHERE form = '13F-HR' GROUP BY cik, period")}
    book = {(r["cik"], r["period"]): r["v"] or 0.0 for r in
            _read(path, "SELECT cik, period, SUM(value) AS v FROM f13_holdings WHERE put_call = '' GROUP BY cik, period")}
    data = {"periods": periods, "filed": filed, "book": book}
    _agg_cache.update(ver=ver, data=data)
    return data


def _fund_periods(path: Optional[Path]) -> Dict[int, List[str]]:
    return _aggregates(path)["periods"]


def _fund_filed(path: Optional[Path]) -> Dict[Tuple[int, str], str]:
    return _aggregates(path)["filed"]


def _long_book(path: Optional[Path]) -> Dict[Tuple[int, str], float]:
    return _aggregates(path)["book"]


def change_status(now: float, before: Optional[float], has_before: bool) -> Tuple[str, Optional[float]]:
    """'new' / 'added' / 'trimmed' / 'exited' / 'held' and the change in shares (%)."""
    if not has_before:
        return ("held" if now else "none", None)
    b = before or 0.0
    if now and not b:
        return ("new", None)
    if b and not now:
        return ("exited", -100.0)
    if not now and not b:
        return ("none", None)
    chg = (now / b - 1) * 100
    if chg >= 1:
        return ("added", chg)
    if chg <= -1:
        return ("trimmed", chg)
    return ("held", chg)


def fund_positions(symbol: str, path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Each tracked fund that holds (or held last quarter) this stock: shares, value, share of its book, the change."""
    symbol = symbol.upper()
    cusips = [r["cusip"] for r in _read(path, "SELECT cusip FROM cusip_map WHERE ticker = ?", (symbol,))]
    if not cusips:
        return []
    periods, filed, book = _fund_periods(path), _fund_filed(path), _long_book(path)
    latest_any = max((p[0] for p in periods.values() if p), default=None)
    qs = ",".join("?" * len(cusips))
    agg: Dict[Tuple[int, str, str], Dict[str, float]] = {}
    for r in _read(path, f"SELECT cik, period, put_call, SUM(shares) AS s, SUM(value) AS v FROM f13_holdings "
                         f"WHERE cusip IN ({qs}) GROUP BY cik, period, put_call", cusips):
        agg[(r["cik"], r["period"], r["put_call"])] = {"shares": r["s"] or 0.0, "value": r["v"] or 0.0}
    out = []
    for f in FUNDS:
        ps = periods.get(f["cik"]) or []
        if not ps:
            continue
        cur, prev = ps[0], (ps[1] if len(ps) > 1 else None)
        g = lambda p, pc, k: (agg.get((f["cik"], p, pc)) or {}).get(k, 0.0) if p else 0.0  # noqa: E731
        sh, psh = g(cur, "", "shares"), g(prev, "", "shares")
        puts, calls, pputs = g(cur, "Put", "shares"), g(cur, "Call", "shares"), g(prev, "Put", "shares")
        if not (sh or psh or puts or calls or pputs):
            continue
        status, chg = change_status(sh, psh, prev is not None)
        val = g(cur, "", "value")
        b = book.get((f["cik"], cur)) or 0.0
        out.append({
            "fund": f["key"], "name": f["name"], "zh": f["zh"], "who": f["who"], "style": f["style"],
            "period": cur, "quarter": quarter(cur), "prev_period": prev, "filed": filed.get((f["cik"], cur)),
            "stale": bool(latest_any and cur < latest_any),
            "shares": sh, "prev_shares": psh, "value": val, "pct_book": (val / b * 100) if b else None,
            "status": status, "change_pct": chg,
            "puts": puts, "puts_value": g(cur, "Put", "value"), "prev_puts": pputs,
            "calls": calls, "calls_value": g(cur, "Call", "value"),
        })
    out.sort(key=lambda x: (x["style"] != "conviction", x["stale"], -(x["value"] or 0)))
    return out


def fund_moves(cik: int, path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """A fund's large changes between its two newest quarters (the feed's 13F lines)."""
    ps = _fund_periods(path).get(cik) or []
    if len(ps) < 2:
        return []
    cur, prev = ps[0], ps[1]
    book = _long_book(path)
    bc, bp = book.get((cik, cur)) or 0.0, book.get((cik, prev)) or 0.0
    rows = _read(path, """
        SELECT h.cusip, h.put_call, h.period, MAX(h.issuer) AS issuer, SUM(h.shares) AS s, SUM(h.value) AS v, MAX(m.ticker) AS ticker
        FROM f13_holdings h LEFT JOIN cusip_map m ON m.cusip = h.cusip
        WHERE h.cik = ? AND h.period IN (?, ?) GROUP BY h.cusip, h.put_call, h.period""", (cik, cur, prev))
    pos: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        p = pos.setdefault((r["cusip"], r["put_call"]), {"issuer": r["issuer"], "ticker": r["ticker"], "cur": 0.0, "prev": 0.0,
                                                         "vcur": 0.0, "vprev": 0.0})
        if r["period"] == cur:
            p["cur"], p["vcur"] = r["s"] or 0.0, r["v"] or 0.0
        else:
            p["prev"], p["vprev"] = r["s"] or 0.0, r["v"] or 0.0
    out = []
    for (cusip, pc), p in pos.items():
        status, chg = change_status(p["cur"], p["prev"], True)
        if status in ("held", "none"):
            continue
        pct_now = p["vcur"] / bc * 100 if bc else 0.0
        pct_prev = p["vprev"] / bp * 100 if bp else 0.0
        size = max(pct_now, pct_prev)
        if status in ("new", "exited"):
            if size < FEED_MIN_PCT_NEW:
                continue
        elif size < FEED_MIN_PCT_CHANGE or abs(chg or 0) < FEED_MIN_CHANGE:
            continue
        if pc and status not in ("new", "added"):
            continue                      # puts / calls: only a new or larger bet is news
        out.append({"cusip": cusip, "put_call": pc, "issuer": p["issuer"], "ticker": p["ticker"], "status": status,
                    "change_pct": chg, "shares": p["cur"], "prev_shares": p["prev"], "value": p["vcur"] or p["vprev"],
                    "pct_book": pct_now if p["cur"] else pct_prev, "period": cur})
    return out


# ------------------------------------------------------------------ 13D / 13G and Form 4

def _known(path: Optional[Path]) -> set:
    rows = _read(path, "SELECT accession FROM ownership UNION SELECT accession FROM insider_tx UNION SELECT accession FROM seen")
    return {r["accession"] for r in rows}


def _mark_seen(acc: str, kind: str, note: str, path: Optional[Path]) -> None:
    _write(path, lambda c: c.execute("INSERT OR REPLACE INTO seen(accession, kind, note, at) VALUES (?,?,?,?)",
                                     (acc, kind, note[:300], time.time())))


def _load_schedules(rows: List[Dict[str, str]], folder_cik: int, path: Optional[Path], days: int = OWNERSHIP_DAYS) -> int:
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    known = _known(path)
    todo = [x for x in rows if x["filed"] >= cutoff and x["accession"] not in known][:MAX_FILINGS_PER_PASS]
    if not todo:
        return 0
    by_cik = cik_tickers(ticker_map(path))
    n = 0
    for x in todo:
        base = _archive(folder_cik, x["accession"])
        try:
            d = parse_ownership(_sec_get(base + _raw_doc(x["primary"] or "primary_doc.xml")))
        except Exception as e:  # noqa: BLE001
            _mark_seen(x["accession"], "ownership", f"{type(e).__name__}: {e}", path)
            continue
        ticker = by_cik.get(d["issuer_cik"] or -1)
        if not ticker and d["cusip"]:
            m = _read(path, "SELECT ticker FROM cusip_map WHERE cusip = ?", (d["cusip"][:9].upper(),))
            ticker = m[0]["ticker"] if m else None
        fund = FUND_BY_CIK.get(d["filer_cik"] or -1)
        filer = fund["name"] if fund else _person(d["filer_name"])
        _write(path, lambda c: c.execute(
            "INSERT OR REPLACE INTO ownership(accession, form, filed, event_date, issuer_cik, issuer_name, ticker, cusip, filer_cik, "
            "filer_name, pct, shares, amendment_no, url, first_seen) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (x["accession"], d["form"] or x["form"], x["filed"], d["event_date"], d["issuer_cik"], d["issuer_name"], ticker,
             d["cusip"], d["filer_cik"], filer, d["pct"], d["shares"], d["amendment_no"], base + (x["primary"] or ""), time.time())))
        n += 1
    return n


def _load_form4s(rows: List[Dict[str, str]], cik: int, symbol: str, path: Optional[Path]) -> int:
    cutoff = (date.today() - timedelta(days=INSIDER_DAYS)).isoformat()
    known = _known(path)
    # 4/A repeats the original's trades with a correction: counting both would double them
    todo = [x for x in rows if x["form"] == "4" and x["filed"] >= cutoff and x["accession"] not in known]
    n = 0
    for x in todo[:MAX_FILINGS_PER_PASS]:
        if not (x["primary"] or "").lower().endswith(".xml"):
            _mark_seen(x["accession"], "form4", "no XML", path)
            continue
        base = _archive(cik, x["accession"])
        try:
            d = parse_form4(_sec_get(base + _raw_doc(x["primary"])))
        except Exception as e:  # noqa: BLE001
            _mark_seen(x["accession"], "form4", f"{type(e).__name__}: {e}", path)
            continue
        ticker = symbol if d["issuer_cik"] == cik else d["ticker"]
        o = d["owners"][0] if d["owners"] else {}
        owner = " / ".join(_person(w["name"]) for w in d["owners"] if w["name"]) or "?"
        rows_out = [(x["accession"], i, ticker, d["issuer_cik"], owner, o.get("cik"), owner_title(o), int(bool(o.get("director"))),
                     int(bool(o.get("officer"))), int(bool(o.get("ten_pct"))), t["date"], t["code"], t["shares"], t["price"],
                     t["ad"], t["after"], int(d["plan"]), x["filed"], base + x["primary"], time.time())
                    for i, t in enumerate(d["txs"])]
        if not rows_out:
            _mark_seen(x["accession"], "form4", "no common-stock trade", path)
            continue
        _write(path, lambda c: c.executemany(
            "INSERT OR REPLACE INTO insider_tx(accession, seq, ticker, issuer_cik, owner, owner_cik, title, is_director, is_officer, "
            "is_ten_pct, tx_date, code, shares, price, acq_disp, owned_after, plan, filed, url, first_seen) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows_out))
        n += 1
    return n


def sync_issuer(symbol: str, path: Optional[Path] = None) -> Dict[str, Any]:
    tm = ticker_map(path)
    info = tm.get(symbol.upper())
    if not info:
        return {"symbol": symbol, "status": "no_cik"}
    cik = int(info["cik"])
    rows = _recent(_sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", as_json=True))
    stakes = _load_schedules([x for x in rows if _is_schedule(x["form"])], cik, path)
    insiders = _load_form4s(rows, cik, symbol.upper(), path)
    return {"symbol": symbol, "status": "ok", "stakes": stakes, "insider_filings": insiders}


# ------------------------------------------------------------------ short interest

def sync_short(symbol: str, path: Optional[Path] = None) -> Dict[str, Any]:
    import yfinance as yf
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            i = yf.Ticker(symbol).info or {}
    except Exception as e:  # noqa: BLE001
        _write(path, lambda c: c.execute("INSERT OR REPLACE INTO short_fetch(symbol, fetched_at, error) VALUES (?,?,?)",
                                         (symbol, time.time(), f"{type(e).__name__}: {e}"[:300])))
        return {"symbol": symbol, "status": "error"}
    ep = lambda k: datetime.fromtimestamp(i[k], timezone.utc).date().isoformat() if i.get(k) else None  # noqa: E731
    d = ep("dateShortInterest")
    if not d or i.get("sharesShort") is None:
        _write(path, lambda c: c.execute("INSERT OR REPLACE INTO short_fetch(symbol, fetched_at, error) VALUES (?,?,?)",
                                         (symbol, time.time(), "no short interest")))
        return {"symbol": symbol, "status": "none"}
    row = (symbol, d, i.get("sharesShort"), i.get("sharesShortPriorMonth"), ep("sharesShortPreviousMonthDate"),
           (i["shortPercentOfFloat"] * 100) if i.get("shortPercentOfFloat") is not None else None, i.get("shortRatio"),
           i.get("floatShares"), (i["heldPercentInstitutions"] * 100) if i.get("heldPercentInstitutions") is not None else None,
           (i["heldPercentInsiders"] * 100) if i.get("heldPercentInsiders") is not None else None, time.time())

    def write(c: sqlite3.Connection) -> None:
        c.execute("INSERT OR REPLACE INTO short_interest(symbol, date, shares_short, prior_shares, prior_date, pct_float, ratio, "
                  "float_shares, inst_pct, insider_pct, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)", row)
        c.execute("INSERT OR REPLACE INTO short_fetch(symbol, fetched_at, error) VALUES (?,?,NULL)", (symbol, time.time()))
    _write(path, write)
    return {"symbol": symbol, "status": "ok", "date": d}


def short_state(symbol: str, path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    rows = _read(path, "SELECT * FROM short_interest WHERE symbol = ? ORDER BY date DESC LIMIT 12", (symbol.upper(),))
    if not rows:
        return None
    r = dict(rows[0])
    chg = (r["shares_short"] / r["prior_shares"] - 1) * 100 if r.get("prior_shares") else None
    return {**{k: r[k] for k in ("date", "shares_short", "prior_shares", "prior_date", "pct_float", "ratio", "float_shares",
                                 "inst_pct", "insider_pct")},
            "change_pct": chg, "history": [{"date": x["date"], "shares_short": x["shares_short"], "pct_float": x["pct_float"]}
                                           for x in rows]}


# ------------------------------------------------------------------ news

_A = r"(?:takes?|took|taking|builds?|built|building|opens?|opened|discloses?|disclosed|reveals?|revealed|boosts?|boosted|raises?|" \
     r"raised|increases?|increased|adds?|added|adding|ups|upped|buys?|bought|buying|doubles?|doubled|triples?|tripled|scoops?|" \
     r"loads? up|piles? into|bets?|betting|stake|stakes|position|positions|holding|holdings|sells?|sold|selling|dumps?|dumped|" \
     r"dumping|exits?|exited|exiting|trims?|trimmed|trimming|cuts?|cutting|slashes|slashed|unloads?|unloaded|offloads?|" \
     r"reduces?|reduced|liquidat\w*|shorts?|shorting|shorted|puts?|13F|portfolio|board|proxy|nominat\w*|letter|urges?|pushes|" \
     r"pushing|calls? for|demands?|settles?|settlement|agreement|campaign|seats?|activist)"
_ACTION = re.compile(rf"\b{_A}\b", re.I)
_EXIT = re.compile(r"\b(sells?|sold|selling|dumps?|dumped|dumping|exits?|exited|exiting|trims?|trimmed|trimming|cuts? (?:its |his |her )?"
                   r"(?:stake|position)|slashes|slashed|unloads?|unloaded|offloads?|reduces?|reduced|liquidat\w*)\b", re.I)
_SHORT = re.compile(r"short[- ]sell\w*|\bshort (?:report|position|bet|thesis|attack|campaign|stake)s?\b|"
                    r"\bshorts? (?!squeeze|interest|term|sellers?)(?-i:\$?[A-Z][A-Za-z]+)|\b(?:an?|the|his|her|its|new) (?:\w+ )?short\b|"
                    r"\bshorting\b|\bshorted\b|\bbet(?:s|ting)? against\b|\bputs? (?:on|against)\b|\bbearish (?:bet|report)\b", re.I)
_BULL = re.compile(r"\b(goes long|long position|is long|turns? long|bullish|buy rating)\b", re.I)
# A fund's news needs an investing word (a bare 'cut' is as likely a football team's roster: Tepper owns the Panthers)
_FUND_ACTION = re.compile(r"\b(stakes?|positions?|holdings?|portfolio|13F|bought|buys|buying|sold|sells|selling|dumps?|dumped|"
                          r"exits?|exited|trims?|trimmed|adds?|added|boosts?|boosted|bets?|betting|puts|shorts?|shorting|shorted|"
                          r"invests? in|invested in|investment in|lands? in|scoops?|piles? into|loads? up|new position|liquidat\w*|unloads?|"
                          r"unloaded|offloads?|offloaded|slashe[sd] (?:its |his )?(?:stake|position))\b", re.I)
_LONG = re.compile(r"\b(buys?|bought|buying|adds?|added|adding|boosts?|boosted|ups|upped|increases?|increased|raises?|raised|"
                   r"grew|grows|growing|expands?|expanded|lifts?|lifted|hikes?|hiked|invests? in|invested in|lands? in|"
                   r"doubles?|doubled|triples?|tripled|new (?:stake|position)|takes? (?:a )?stake|builds? (?:a )?stake|stake in|"
                   r"piles? into|loads? up|scoops?|bullish|goes long|long position)\b", re.I)
_LISTICLE = re.compile(r"^\s*(?:\d+|top|three|four|five|two|ten)\b.*\b(?:stocks?|holdings?|picks?|reasons?)\b.*\b(?:to|you|that|should)\b|"
                       r"\bshould you\b|\bis it time to\b|\bbetter buy\b|\$[\d,.]+ invested in\b|\bif you(?: had)? invested\b|"
                       r"\byears ago\b|\bhow to invest like\b", re.I)

# (key, display name, kind, title pattern). kind "short": short sellers; "activist"; "fund": tracked or famous longs.
NEWS_ACTORS: List[Tuple[str, str, str, str]] = [
    ("muddy_waters", "Muddy Waters", "short", r"Muddy Waters|Carson Block"),
    ("citron", "Citron Research", "short", r"\bCitron\b|Andrew Left"),
    ("hindenburg", "Hindenburg Research", "short", r"Hindenburg Research"),
    ("kerrisdale", "Kerrisdale Capital", "short", r"Kerrisdale"),
    ("spruce_point", "Spruce Point", "short", r"Spruce Point"),
    ("grizzly", "Grizzly Research", "short", r"Grizzly Research"),
    ("fuzzy_panda", "Fuzzy Panda", "short", r"Fuzzy Panda"),
    ("culper", "Culper Research", "short", r"Culper Research"),
    ("wolfpack", "Wolfpack Research", "short", r"Wolfpack Research"),
    ("iceberg", "Iceberg Research", "short", r"Iceberg Research"),
    ("viceroy", "Viceroy Research", "short", r"Viceroy Research"),
    ("blue_orca", "Blue Orca", "short", r"Blue Orca"),
    ("gotham", "Gotham City Research", "short", r"Gotham City Research"),
    ("morpheus", "Morpheus Research", "short", r"Morpheus Research"),
    ("scorpion", "Scorpion Capital", "short", r"Scorpion Capital"),
    ("j_capital", "J Capital", "short", r"J Capital Research"),
    ("bleecker", "Bleecker Street", "short", r"Bleecker Street Research"),
    ("chanos", "Jim Chanos", "short", r"\bChanos\b|Kynikos"),
    ("bear_cave", "The Bear Cave", "short", r"\bBear Cave\b"),
    ("hunterbrook", "Hunterbrook", "short", r"Hunterbrook"),
    ("burry", "Michael Burry", "fund", r"\bBurry\b|Scion Asset"),
    ("elliott", "Elliott", "activist", r"Elliott (?:Management|Investment|Associates)|Paul Singer|\bElliott\b(?=,? (?:takes|builds|has|is|says|pushes|"
                                       r"urges|nominat|wins|seeks|discloses|plans|calls|offers|acquires|reaches|settles|launches|"
                                       r"targets|amasses|ups|raises|backs|sells|exits|cuts|stake|wants|bets|boosts|reveals))"),
    ("starboard", "Starboard Value", "activist", r"Starboard Value|\bStarboard\b(?= (?:takes|builds|has|is|says|pushes|urges|nominat|"
                                                 r"wins|seeks|discloses|plans|calls|settles|launches|targets|ups|raises|sells|exits|stake|wants))"),
    ("trian", "Trian / Peltz", "activist", r"\bTrian\b|Nelson Peltz|\bPeltz\b"),
    ("valueact", "ValueAct", "activist", r"ValueAct"),
    ("icahn", "Carl Icahn", "activist", r"\bIcahn\b"),
    ("third_point", "Third Point / Loeb", "activist", r"Third Point|Dan(?:iel)? Loeb"),
    ("pershing", "Pershing Square / Ackman", "activist", r"Pershing Square|\bAckman\b"),
    ("jana", "Jana Partners", "activist", r"Jana Partners"),
    ("engine", "Engine Capital", "activist", r"Engine Capital"),
    ("ancora", "Ancora", "activist", r"\bAncora\b"),
    ("mantle_ridge", "Mantle Ridge", "activist", r"Mantle Ridge"),
    ("sachem_head", "Sachem Head", "activist", r"Sachem Head"),
    ("cevian", "Cevian", "activist", r"\bCevian\b"),
    ("politan", "Politan", "activist", r"\bPolitan\b"),
    ("irenic", "Irenic", "activist", r"\bIrenic\b"),
    ("land_buildings", "Land & Buildings", "activist", r"Land (?:&|and) Buildings"),
    ("berkshire", "Berkshire Hathaway", "fund", r"\bBerkshire\b|\bBuffett\b|Greg Abel"),
    ("druckenmiller", "Druckenmiller", "fund", r"Druckenmiller|Duquesne Family"),
    ("tepper", "Tepper / Appaloosa", "fund", r"\bTepper\b|\bAppaloosa\b"),
    ("bridgewater", "Bridgewater", "fund", r"\bBridgewater\b|\bDalio\b"),
    ("renaissance", "Renaissance", "fund", r"Renaissance Technologies"),
    ("citadel", "Citadel", "fund", r"\bCitadel\b(?! Securities)|Ken Griffin"),
    ("coatue", "Coatue", "fund", r"\bCoatue\b"),
    ("tiger", "Tiger Global", "fund", r"Tiger Global"),
    ("baupost", "Baupost / Klarman", "fund", r"\bBaupost\b|\bKlarman\b"),
    ("soros", "Soros", "fund", r"\bSoros\b"),
    ("lone_pine", "Lone Pine", "fund", r"Lone Pine Capital"),
    ("viking", "Viking Global", "fund", r"Viking Global"),
    ("paulson", "John Paulson", "fund", r"John Paulson|Paulson & Co"),
    ("ark", "ARK / Cathie Wood", "fund", r"Cathie Wood|ARK Invest|\bARK(?:K|Q|W|G|F|X)\b"),
    ("gates", "Gates Foundation", "fund", r"Gates Foundation"),
    ("li_lu", "Li Lu / Himalaya", "fund", r"Himalaya Capital|\bLi Lu\b"),
    ("de_shaw", "D. E. Shaw", "fund", r"D\. ?E\. Shaw"),
    ("two_sigma", "Two Sigma", "fund", r"Two Sigma"),
    ("point72", "Point72", "fund", r"Point72"),
    ("millennium", "Millennium", "fund", r"Millennium Management|Izzy Englander"),
]
_ACTOR_RES = [(k, n, kind, re.compile(p)) for k, n, kind, p in NEWS_ACTORS]
_SHORT_GENERIC = re.compile(r"short[- ]sell(?:er|ers)\b|\bshort report\b|\bshort attack\b|\bshort thesis\b", re.I)
_ACTIVIST_GENERIC = re.compile(r"\bactivist (?:investor|fund|hedge fund|shareholder|stake|campaign)s?\b", re.I)
_HEDGE_GENERIC = re.compile(r"\bhedge funds?\b|\b13F\b|\bsuperinvestors?\b|\bsmart money\b", re.I)
# Mongo's coarse filter: any title that could match; the rules above decide.
NEWS_PREFILTER = "|".join(["short.sell", "short report", "activist", "hedge fund", "13F", "superinvestor", "smart money",
                           "Muddy Waters", "Carson Block", "Citron", "Hindenburg", "Kerrisdale", "Spruce Point", "Grizzly",
                           "Fuzzy Panda", "Culper", "Wolfpack", "Iceberg Research", "Viceroy", "Blue Orca", "Gotham City",
                           "Morpheus", "Scorpion Capital", "J Capital", "Bleecker", "Chanos", "Kynikos", "Bear Cave",
                           "Hunterbrook", "Burry", "Scion", "Elliott", "Paul Singer", "Starboard", "Trian", "Peltz",
                           "ValueAct", "Icahn", "Third Point", "Loeb", "Pershing", "Ackman", "Jana", "Engine Capital",
                           "Ancora", "Mantle Ridge", "Sachem", "Cevian", "Politan", "Irenic", "Land & Buildings",
                           "Berkshire", "Buffett", "Greg Abel", "Druckenmiller", "Duquesne", "Tepper", "Appaloosa",
                           "Bridgewater", "Dalio", "Renaissance Tech", "Citadel", "Griffin", "Coatue", "Tiger Global",
                           "Baupost", "Klarman", "Soros", "Lone Pine", "Viking Global", "Paulson", "Cathie Wood",
                           "ARK Invest", "ARKK", "Gates Foundation", "Himalaya", "Li Lu", "Shaw", "Two Sigma", "Point72",
                           "Millennium Management", "Englander"])
ACTOR_TICKERS = {"berkshire": {"BRK-B", "BRK-A"}, "icahn": {"IEP"}, "pershing": {"PSUS", "PSH"}, "ark": {"ARKK"}}


def classify_news(title: str) -> Optional[Dict[str, Any]]:
    """The actor, its kind and the direction (+1 long / buying, -1 short / selling, 0 unclear) a title reports, or None."""
    t = " ".join((title or "").split())
    if not t:
        return None
    short_words, exit_words, long_words = bool(_SHORT.search(t)), bool(_EXIT.search(t)), bool(_LONG.search(t))
    for key, name, kind, rx in _ACTOR_RES:
        if not rx.search(t):
            continue
        if kind == "short":
            return {"actor": key, "actor_name": name, "kind": "short",
                    "direction": 1 if _BULL.search(t) and not short_words else -1}
        if not (_FUND_ACTION if kind == "fund" else _ACTION).search(t) or _LISTICLE.search(t):
            continue
        return {"actor": key, "actor_name": name, "kind": kind, "direction": _direction_after(t, rx, kind)}
    if _SHORT_GENERIC.search(t):
        return {"actor": "short_seller", "actor_name": "Short seller", "kind": "short", "direction": -1}
    if _ACTIVIST_GENERIC.search(t) and not _LISTICLE.search(t):
        return {"actor": "activist", "actor_name": "Activist investor", "kind": "activist", "direction": -1 if exit_words else 1}
    if _HEDGE_GENERIC.search(t) and (long_words or exit_words or short_words) and not _LISTICLE.search(t):
        return {"actor": "hedge_funds", "actor_name": "Hedge funds", "kind": "fund",
                "direction": -1 if (short_words or exit_words) else 1}
    return None


def _direction_after(t: str, rx: re.Pattern, kind: str) -> int:
    """The verb nearest after the actor decides: 'Soros and 49 Other Funds Bought Intel, While 15 Sold' is a buy."""
    m = rx.search(t)
    tail = t[m.end():] if m else t
    hits = [(x.start(), -1) for x in _SHORT.finditer(tail)] + [(x.start(), -1) for x in _EXIT.finditer(tail)] + \
           [(x.start(), 1) for x in _LONG.finditer(tail)]
    if hits:
        return min(hits)[1]
    if _SHORT.search(t) or _EXIT.search(t):
        return -1
    if _LONG.search(t) or kind == "activist":
        return 1
    return 0


_SUFFIX = re.compile(r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|n ?v|s ?a|ag|se|lp|llc|"
                     r"the|class [a-c]|common stock|ordinary shares|adr|ads|technologies|technology|international|enterprises|"
                     r"systems|de|new)\b")
_GENERIC_FIRST = {"american", "first", "united", "general", "global", "international", "national", "advanced", "applied",
                  "taiwan", "bank", "new", "the", "us", "north", "south", "western", "eastern", "royal", "digital", "energy",
                  "health", "capital", "real", "great", "pacific", "atlantic", "central", "southern", "northern", "texas"}
_COMMON_TICKERS = {"ALL", "ON", "IT", "ARE", "NOW", "CAN", "FOR", "BIG", "BE", "SO", "AN", "AI", "OR", "ANY", "HAS", "WAS",
                   "SEE", "LOW", "KEY", "CEO", "IPO", "ETF", "SEC", "USA", "FED", "GDP", "CPI", "EPS", "NEW", "ONE", "TWO",
                   "OUT", "BUY", "AGO", "BIT", "FUN", "RUN", "WELL", "LOVE", "PLAY", "GOOD", "CASH", "REAL", "LIFE", "MAIN"}
MANUAL_ALIASES = {
    "TSM": ["TSMC", "Taiwan Semi"], "GOOGL": ["Google", "Alphabet"], "GOOG": ["Google", "Alphabet"],
    "META": ["Facebook", "Meta Platforms", "Meta"], "BRK-B": ["Berkshire"], "SKHY": ["SK Hynix", "Hynix"],
    "NVDA": ["Nvidia"], "AMD": ["AMD"], "STX": ["Seagate"], "WDC": ["Western Digital"], "MU": ["Micron"],
    "INTC": ["Intel"], "AVGO": ["Broadcom"], "ASML": ["ASML"], "MSFT": ["Microsoft"], "AMZN": ["Amazon"],
    "AAPL": ["Apple"], "TSLA": ["Tesla"], "UNH": ["UnitedHealth"], "BAC": ["Bank of America", "BofA"],
}


def aliases(symbol: str, title: str) -> List[str]:
    out = list(MANUAL_ALIASES.get(symbol, []))
    core = _SUFFIX.sub(" ", re.sub(r"[^\w&\s-]", " ", (title or "").lower()))
    words = [w for w in core.split() if w not in ("&", "-")]
    if words:
        if len(words[0]) >= 4 and words[0] not in _GENERIC_FIRST:
            out.append(words[0])
        if len(words) >= 2:
            out.append(" ".join(words[:2]))
    return out


def title_names(title: str, symbol: str, company: str) -> bool:
    """Whether a headline names this company (by name, or by its ticker written as a ticker)."""
    if any(re.search(rf"(?<![\w-]){re.escape(a)}(?![\w-])", title, re.I) for a in aliases(symbol, company)):
        return True
    s = re.escape(symbol)
    if re.search(rf"(?:\$|\(|NASDAQ:\s?|NYSE:\s?){s}\b", title):
        return True
    return len(symbol) >= 3 and symbol not in _COMMON_TICKERS and bool(re.search(rf"(?<![\w$-]){s}(?![\w-])", title))


def sync_news(path: Optional[Path] = None, followed: Optional[List[str]] = None) -> Dict[str, Any]:
    from bson import ObjectId
    from .news_store import get_db as _db
    db = _db()
    last, _ = _kv_get("news:last_id", path)
    q: Dict[str, Any] = {"_id": {"$gt": ObjectId(last)}} if last else \
        {"_id": {"$gte": ObjectId.from_datetime(datetime.now(timezone.utc) - timedelta(days=NEWS_DAYS))}}
    q["title"] = {"$regex": NEWS_PREFILTER, "$options": "i"}
    cutoff = (date.today() - timedelta(days=NEWS_DAYS)).strftime("%Y%m%d")
    tm = ticker_map(path)
    by_url: Dict[str, Dict[str, Any]] = {}
    max_id = None
    for d in db.news_articles.find(q, {"title": 1, "url": 1, "symbol": 1, "date": 1, "source": 1}).sort("_id", 1).limit(50000):
        max_id = d["_id"]
        if not d.get("url") or str(d.get("date") or "")[:8] < cutoff:
            continue
        x = by_url.setdefault(d["url"], {"title": d.get("title") or "", "date": str(d.get("date") or "")[:8],
                                         "source": d.get("source"), "symbols": set()})
        if d.get("symbol"):
            x["symbols"].add(str(d["symbol"]).upper().replace(".", "-"))
    rows = []
    for url, x in by_url.items():
        c = classify_news(x["title"])
        if not c:
            continue
        cands = x["symbols"] | set(followed or [])
        own = ACTOR_TICKERS.get(c["actor"], set())
        syms = sorted(s for s in cands if s not in own and title_names(x["title"], s, (tm.get(s) or {}).get("title") or ""))
        src = x["source"]
        if isinstance(src, dict):
            src = src.get("name") or src.get("platform")
        elif isinstance(src, str) and src.startswith("{"):
            m = re.search(r"'name':\s*'([^']*)'", src)
            src = m.group(1) if m else None
        d8 = x["date"]
        rows.append((url, f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}", x["title"], src, c["actor"], c["actor_name"], c["kind"],
                     c["direction"], json.dumps(syms), time.time()))
    if rows:
        _write(path, lambda conn: conn.executemany(
            "INSERT INTO inst_news(url, date, title, source, actor, actor_name, actor_kind, direction, symbols, first_seen) "
            "VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(url) DO UPDATE SET symbols = excluded.symbols", rows))
    if max_id is not None:
        _kv_set("news:last_id", str(max_id), path)
    return {"scanned_urls": len(by_url), "stored": len(rows)}


# ------------------------------------------------------------------ what the pages read

def _verb(status: str, chg: Optional[float], pc: str = "") -> Tuple[str, str]:
    if pc:
        what, zh = ("puts", "看跌期权") if pc == "Put" else ("calls", "看涨期权")
        return (f"bought {what} on", f"买入{zh}") if status == "new" else (f"added {what} on", f"加仓{zh}")
    if status == "new":
        return ("opened a position in", "新建仓")
    if status == "exited":
        return ("sold out of", "清仓")
    if status == "added":
        return (f"added {chg:.0f}% to", f"加仓 {chg:.0f}%")
    if status == "trimmed":
        return (f"trimmed {abs(chg or 0):.0f}% of", f"减仓 {abs(chg or 0):.0f}%")
    return ("holds", "持有")


def insider_rows(symbol: str, path: Optional[Path] = None, days: int = INSIDER_DAYS) -> List[Dict[str, Any]]:
    since = (date.today() - timedelta(days=days)).isoformat()
    rows = _read(path, "SELECT * FROM insider_tx WHERE ticker = ? AND tx_date >= ? ORDER BY tx_date DESC, accession, seq",
                 (symbol.upper(), since))
    out = []
    for r in rows:
        d = dict(r)
        d["value"] = (d["shares"] or 0) * (d["price"] or 0) if d.get("price") else None
        d["direction"] = 1 if d["code"] == "P" else -1 if d["code"] == "S" else 0
        out.append(d)
    return out


def _insider_trades(symbol: Optional[str], path: Optional[Path], days: int, symbols: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Open-market buys (P) and sales (S), one line per filing and side: shares summed, value at the average price."""
    since = (date.today() - timedelta(days=days)).isoformat()
    syms = [symbol.upper()] if symbol else sorted(symbols or [])
    if not syms:
        return []
    qs = ",".join("?" * len(syms))
    rows = _read(path, f"SELECT * FROM insider_tx WHERE ticker IN ({qs}) AND tx_date >= ? AND code IN ('P', 'S') "
                       f"ORDER BY tx_date DESC", [*syms, since])
    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        g = grouped.setdefault((r["accession"], r["code"]), {
            "accession": r["accession"], "code": r["code"], "ticker": r["ticker"], "owner": r["owner"], "title": r["title"],
            "date": r["tx_date"], "plan": bool(r["plan"]), "url": r["url"], "shares": 0.0, "value": 0.0})
        g["shares"] += r["shares"] or 0
        g["value"] += (r["shares"] or 0) * (r["price"] or 0)
        g["date"] = max(g["date"], r["tx_date"] or "")
    out = list(grouped.values())
    for g in out:
        g["avg"] = g["value"] / g["shares"] if g["shares"] else None
    out.sort(key=lambda g: g["date"], reverse=True)
    return out


def ownership_rows(symbol: str, path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Each filer's newest 13D / 13G on this stock, with the stake it reported before (when we have it)."""
    rows = _read(path, "SELECT * FROM ownership WHERE ticker = ? ORDER BY filed DESC, accession DESC", (symbol.upper(),))
    by_filer: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        k = str(r["filer_cik"] or r["filer_name"])
        by_filer.setdefault(k, []).append(dict(r))
    out = []
    for k, fs in by_filer.items():
        newest = fs[0]
        prev = next((x for x in fs[1:] if x["pct"] is not None), None)
        out.append({**newest, "prev_pct": prev["pct"] if prev else None, "kind": "13D" if "13D" in (newest["form"] or "") else "13G",
                    "fund": (FUND_BY_CIK.get(newest["filer_cik"] or -1) or {}).get("key")})
    out.sort(key=lambda x: x["filed"], reverse=True)
    return out


def news_rows(symbol: Optional[str] = None, days: int = 30, path: Optional[Path] = None) -> List[Dict[str, Any]]:
    since = (date.today() - timedelta(days=days)).isoformat()
    if symbol:
        rows = _read(path, "SELECT * FROM inst_news WHERE date >= ? AND symbols LIKE ? ORDER BY date DESC",
                     (since, f'%"{symbol.upper()}"%'))
    else:
        rows = _read(path, "SELECT * FROM inst_news WHERE date >= ? ORDER BY date DESC", (since,))
    out, seen = [], set()
    for r in rows:                                  # one line per headline: syndicated copies share it
        k = " ".join(re.sub(r"[^\w ]", " ", (r["title"] or "").lower()).split())
        if k in seen:
            continue
        seen.add(k)
        out.append({**dict(r), "symbols": json.loads(r["symbols"] or "[]")})
    return out


def detail(symbol: str, path: Optional[Path] = None) -> Dict[str, Any]:
    symbol = symbol.upper()
    return {
        "symbol": symbol,
        "funds": fund_positions(symbol, path),
        "ownership": ownership_rows(symbol, path)[:30],
        "insiders": insider_rows(symbol, path)[:120],
        "short": short_state(symbol, path),
        "news": news_rows(symbol, 120, path)[:40],
    }


LATEST_DAYS = 30                 # the column's second line looks back this far
# Which recent event the column's second line shows: the first kind present wins, the newest of that kind.
LATEST_ORDER = ["insider_buy", "stake_13D", "news_short", "news_activist", "stake_13G", "news_fund"]


def summaries(symbols: List[str], path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """The holdings and watchlist column. Funds are the conviction ones (a quant fund holds everything, and its
    puts are mostly hedges); the second line is the most telling recent event; the third, short interest."""
    out = {}
    since90 = (date.today() - timedelta(days=90)).isoformat()
    since_latest = (date.today() - timedelta(days=LATEST_DAYS)).isoformat()
    for s in symbols:
        s = s.upper()
        funds = [f for f in fund_positions(s, path) if not f["stale"]]
        conv = [f for f in funds if f["style"] == "conviction"]
        quant = [f for f in funds if f["style"] == "quant"]
        cnt = lambda st: sum(1 for f in conv if f["status"] == st)  # noqa: E731
        ins = _insider_trades(s, path, 90)
        buys = [r for r in ins if r["code"] == "P" and r["value"] >= MIN_INSIDER_BUY]
        sells = [r for r in ins if r["code"] == "S" and r["value"] >= MIN_INSIDER_SALE]
        stakes = [o for o in ownership_rows(s, path) if o["filed"] >= since90]
        news = news_rows(s, 30, path)
        events: List[Dict[str, Any]] = []
        for b in buys:
            events.append({"kind": "insider_buy", "date": b["date"], "who": b["owner"], "title": b["title"], "value": b["value"]})
        for o in stakes:
            events.append({"kind": f"stake_{o['kind']}", "date": o["filed"], "who": o["filer_name"], "pct": o["pct"],
                           "prev_pct": o["prev_pct"]})
        for n in news:
            events.append({"kind": f"news_{n['actor_kind']}", "date": n["date"], "who": n["actor_name"], "direction": n["direction"]})
        events = sorted((e for e in events if (e["date"] or "") >= since_latest), key=lambda e: e["date"] or "", reverse=True)
        events.sort(key=lambda e: LATEST_ORDER.index(e["kind"]) if e["kind"] in LATEST_ORDER else 99)   # stable: newest per kind
        latest = events[0] if events else None
        out[s] = {
            "funds": {"holders": sum(1 for f in conv if f["shares"]),
                      "quarter": (conv or funds)[0]["quarter"] if (conv or funds) else None,
                      "new": cnt("new"), "added": cnt("added"), "trimmed": cnt("trimmed"), "exited": cnt("exited"),
                      "puts": sum(1 for f in conv if f["puts"]),
                      "names": [f["name"] for f in conv if f["shares"]][:8],
                      "quant_holders": sum(1 for f in quant if f["shares"]),
                      "quant_puts": sum(1 for f in quant if f["puts"])},
            "insiders": {"buys": len(buys), "buy_value": sum(r["value"] for r in buys),
                         "sells": len(sells), "sell_value": sum(r["value"] for r in sells),
                         "planned_sells": sum(1 for r in sells if r["plan"])},
            "stakes_90d": len(stakes),
            "news_30d": len(news),
            "latest": latest,
            "short": short_state(s, path),
        }
    return out


def feed(days: int = 30, scope: str = "all", path: Optional[Path] = None, followed: Optional[List[str]] = None) -> Dict[str, Any]:
    """Every move worth a line, newest first: 13F changes, 5% stakes, insider buys and sales, short-interest jumps, news."""
    since = (date.today() - timedelta(days=days)).isoformat()
    fol = set(followed or [])
    mine = scope == "mine"
    items: List[Dict[str, Any]] = []
    filed, periods = _fund_filed(path), _fund_periods(path)
    fol_pos = {s: fund_positions(s, path) for s in fol}
    # 13F: conviction funds' large moves on any stock; every fund's move on a followed stock
    for f in FUNDS:
        ps = periods.get(f["cik"]) or []
        if not ps or (filed.get((f["cik"], ps[0])) or "") < since:
            continue
        when = filed.get((f["cik"], ps[0]))
        moves = fund_moves(f["cik"], path) if f["style"] == "conviction" and not mine else []
        seen_t = {m["ticker"] for m in moves}
        for s in fol:
            if s in seen_t:
                continue
            for p in fol_pos[s]:
                if p["fund"] != f["key"] or p["stale"] or p["status"] not in ("new", "added", "trimmed", "exited"):
                    continue
                # a quant fund re-sizes everything every quarter: only an opened, closed or halved / doubled position
                if f["style"] == "quant" and p["status"] in ("added", "trimmed") and abs(p["change_pct"] or 0) < QUANT_MIN_CHANGE:
                    continue
                moves.append({"ticker": s, "issuer": s, "put_call": "", "status": p["status"], "change_pct": p["change_pct"],
                              "shares": p["shares"], "prev_shares": p["prev_shares"], "value": p["value"] or 0,
                              "pct_book": p["pct_book"], "period": p["period"]})
        for m in moves:
            if mine and m["ticker"] not in fol:
                continue
            en, zh = _verb(m["status"], m["change_pct"], m["put_call"])
            name = m["ticker"] or (m["issuer"] or "").title()
            size = f"{m['pct_book']:.1f}% of its book" if m.get("pct_book") else ""
            items.append({
                "kind": "13f", "date": when, "symbols": [m["ticker"]] if m["ticker"] else [], "actor": f["name"], "actor_zh": f["zh"],
                "who": f["who"], "style": f["style"],
                "direction": -1 if m["status"] in ("trimmed", "exited") or m["put_call"] == "Put" else 1,
                "text": f"{f['name']} {en} {name}", "text_zh": f"{f['zh']} {zh} {name}",
                "detail": " · ".join(x for x in [f"{_shares(m['shares'] or m['prev_shares'])} sh", money(m["value"]), size,
                                                 f"{quarter(m['period'])} 13F"] if x),
                "detail_zh": " · ".join(x for x in [f"{_shares(m['shares'] or m['prev_shares'])} 股", money(m["value"]),
                                                    f"占其组合 {m['pct_book']:.1f}%" if m.get("pct_book") else "",
                                                    f"{quarter(m['period'])} 13F"] if x),
                "url": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={f['cik']}&type=13F-HR",
                "value": m["value"],
            })
    # 13D / 13G: filed by a tracked conviction fund on any stock, or by anyone on a followed stock
    for o in _read(path, "SELECT * FROM ownership WHERE filed >= ? ORDER BY filed DESC", (since,)):
        fund = FUND_BY_CIK.get(o["filer_cik"] or -1)
        on_followed = o["ticker"] in fol
        if mine and not on_followed:
            continue
        if not on_followed and not (fund and fund["style"] == "conviction"):
            continue
        kind = "13D" if "13D" in (o["form"] or "") else "13G"
        amend = "/A" in (o["form"] or "")
        prev = _read(path, "SELECT pct FROM ownership WHERE filer_cik = ? AND issuer_cik = ? AND filed < ? AND pct IS NOT NULL "
                           "ORDER BY filed DESC LIMIT 1", (o["filer_cik"], o["issuer_cik"], o["filed"]))
        ppct = prev[0]["pct"] if prev else None
        pct = o["pct"]
        direction = (-1 if pct is not None and pct < 5 else 1 if ppct is None or (pct or 0) >= ppct else -1) if amend else 1
        name = o["ticker"] or (o["issuer_name"] or "")
        stake = f"{pct:.1f}%" if pct is not None else "?"
        en = f"{o['filer_name']} reports {stake} of {name}" + (f" (was {ppct:.1f}%)" if ppct is not None else "")
        zh = f"{(fund or {}).get('zh') or o['filer_name']} 披露持有 {name} {stake}" + (f"（之前 {ppct:.1f}%）" if ppct is not None else "")
        items.append({
            "kind": "stake", "date": o["filed"], "symbols": [o["ticker"]] if o["ticker"] else [], "actor": o["filer_name"],
            "actor_zh": (fund or {}).get("zh") or o["filer_name"], "style": (fund or {}).get("style"),
            "direction": direction, "text": en, "text_zh": zh,
            "detail": f"{'Activist' if kind == '13D' else 'Passive'} {o['form']}" + (f" · {_shares(o['shares'])} sh" if o["shares"] else ""),
            "detail_zh": f"{'主动（13D）' if kind == '13D' else '被动（13G）'} {o['form']}" + (f" · {_shares(o['shares'])} 股" if o["shares"] else ""),
            "url": o["url"],
        })
    # Form 4 on followed stocks: large open-market buys, and large sales (marked when scheduled)
    for g in _insider_trades(None, path, days, fol):
        buy = g["code"] == "P"
        if g["value"] < (MIN_INSIDER_BUY if buy else MIN_INSIDER_SALE):
            continue
        plan = " (10b5-1 plan)" if g["plan"] and not buy else ""
        items.append({
            "kind": "insider", "date": g["date"], "symbols": [g["ticker"]], "actor": g["owner"], "actor_zh": g["owner"],
            "direction": 1 if buy else -1,
            "text": f"{g['owner']} ({g['title']}) {'bought' if buy else 'sold'} {_shares(g['shares'])} {g['ticker']}{plan}",
            "text_zh": f"{g['owner']}（{g['title']}）{'买入' if buy else '卖出'} {g['ticker']} {_shares(g['shares'])} 股"
                       + ("（10b5-1 计划内）" if plan else ""),
            "detail": " · ".join(x for x in [f"avg ${g['avg']:,.2f}" if g["avg"] else "", money(g["value"])] if x),
            "detail_zh": " · ".join(x for x in [f"均价 ${g['avg']:,.2f}" if g["avg"] else "", money(g["value"])] if x),
            "url": g["url"], "value": g["value"], "planned": g["plan"] and not buy,
        })
    # Short interest: a move of SHORT_MOVE% or more against the prior month, on a followed stock
    for s in fol:
        st = short_state(s, path)
        if st and st["date"] >= since and st["change_pct"] is not None and abs(st["change_pct"]) >= SHORT_MOVE:
            up = st["change_pct"] > 0
            pf = f"{st['pct_float']:.1f}% of float" if st["pct_float"] is not None else ""
            items.append({
                "kind": "short", "date": st["date"], "symbols": [s], "actor": "FINRA", "actor_zh": "FINRA",
                "direction": -1 if up else 1,
                "text": f"Short interest in {s} {'up' if up else 'down'} {abs(st['change_pct']):.0f}% vs prior month",
                "text_zh": f"{s} 空头仓位较上月{'增加' if up else '减少'} {abs(st['change_pct']):.0f}%",
                "detail": " · ".join(x for x in [f"{_shares(st['shares_short'])} sh short", pf,
                                                 f"{st['ratio']:.1f} days to cover" if st["ratio"] else ""] if x),
                "detail_zh": " · ".join(x for x in [f"空头 {_shares(st['shares_short'])} 股",
                                                    f"占流通股 {st['pct_float']:.1f}%" if st["pct_float"] is not None else "",
                                                    f"回补 {st['ratio']:.1f} 天" if st["ratio"] else ""] if x),
                "url": f"https://finance.yahoo.com/quote/{s}/key-statistics",
            })
    # News: short sellers, activists, famous funds
    for n in news_rows(None, days, path):
        if mine and not (set(n["symbols"]) & fol):
            continue
        items.append({
            "kind": "news", "date": n["date"], "symbols": n["symbols"], "actor": n["actor_name"], "actor_zh": n["actor_name"],
            "news_kind": n["actor_kind"], "direction": n["direction"], "text": n["title"], "text_zh": n["title"],
            "detail": n["source"] or "", "detail_zh": n["source"] or "", "url": n["url"],
        })
    for it in items:
        it["followed"] = bool(set(it.get("symbols") or []) & fol)
    # newest day first; within a day the filings before the headlines, the largest first
    rank = {"stake": 0, "13f": 1, "insider": 2, "short": 3, "news": 4}
    items.sort(key=lambda x: -(x.get("value") or 0))
    items.sort(key=lambda x: rank[x["kind"]] + (0.5 if x.get("news_kind") == "fund" else 0))
    items.sort(key=lambda x: x["date"] or "", reverse=True)
    return {"items": items, "days": days, "scope": scope, "meta": status(path)}


def status(path: Optional[Path] = None) -> Dict[str, Any]:
    last = {r["k"][4:]: r["at"] for r in _read(path, "SELECT k, at FROM kv WHERE k LIKE 'run:%'")}
    pending = _read(path, "SELECT COUNT(DISTINCT h.cusip) AS n FROM f13_holdings h LEFT JOIN cusip_map m ON m.cusip = h.cusip "
                          "WHERE m.cusip IS NULL")[0]["n"]
    periods = _fund_periods(path)
    funds = []
    for f in FUNDS:
        ps = periods.get(f["cik"]) or []
        funds.append({"key": f["key"], "name": f["name"], "zh": f["zh"], "who": f["who"], "style": f["style"],
                      "quarter": quarter(ps[0]) if ps else None})
    return {"last_run": last, "cusips_pending": pending, "funds": funds}


# ------------------------------------------------------------------ schedule

def _due(job: str, every: float, path: Optional[Path]) -> bool:
    _, at = _kv_get(f"run:{job}", path)
    return time.time() - at >= every


def _done(job: str, path: Optional[Path]) -> None:
    _kv_set(f"run:{job}", None, path)


def in_13f_window(d: Optional[date] = None) -> bool:
    d = d or date.today()
    return d.month in (2, 5, 8, 11) and d.day <= 20


def issuer_interval(now: Optional[datetime] = None) -> int:
    t = (now or datetime.now(DUBLIN)).astimezone(DUBLIN)
    return ISSUER_EVERY_DAY if t.weekday() < 5 and 7 <= t.hour < 23 else ISSUER_EVERY_OFF


def run_due(path: Optional[Path] = None) -> List[str]:
    """Run whichever jobs are due; returns what ran."""
    if not _run_lock.acquire(blocking=False):
        return []
    ran = []
    try:
        from .analysts import followed_symbols
        followed = followed_symbols()
        if _due("funds", FUND_EVERY_WINDOW if in_13f_window() else FUND_EVERY, path):
            for f in FUNDS:
                try:
                    r = sync_fund(f, path)
                    if r["filings"] or r["stakes"]:
                        print(f"[institutions] {f['key']}: {r['filings']} 13F filings, {r['stakes']} stakes")
                except Exception as e:  # noqa: BLE001
                    print(f"[institutions] fund {f['key']} failed: {type(e).__name__}: {e}")
            _done("funds", path)
            ran.append("funds")
        if _due("issuers", issuer_interval(), path):
            for s in followed:
                try:
                    sync_issuer(s, path)
                except Exception as e:  # noqa: BLE001
                    print(f"[institutions] filings for {s} failed: {type(e).__name__}: {e}")
            _done("issuers", path)
            ran.append("issuers")
        tm = ticker_map(path)
        names = [a.lower() for s in followed for a in aliases(s, (tm.get(s) or {}).get("title") or "")]
        try:
            if map_cusips(path, followed_names=names):
                ran.append("cusips")
        except Exception as e:  # noqa: BLE001
            print(f"[institutions] CUSIP lookup failed: {type(e).__name__}: {e}")
        if _due("short", SHORT_EVERY, path):
            for s in followed:
                sync_short(s, path)
                time.sleep(YAHOO_GAP)
            _done("short", path)
            ran.append("short")
        if _due("news", NEWS_EVERY, path):
            try:
                r = sync_news(path, followed)
                if r["stored"]:
                    print(f"[institutions] news: {r['stored']} lines from {r['scanned_urls']} articles")
            except Exception as e:  # noqa: BLE001
                print(f"[institutions] news scan failed: {type(e).__name__}: {e}")
            _done("news", path)
            ran.append("news")
        return ran
    finally:
        _run_lock.release()


def _loop() -> None:
    time.sleep(90)                       # let the server finish starting
    while True:
        try:
            run_due()
        except Exception as e:  # noqa: BLE001
            print(f"[institutions] pass failed: {type(e).__name__}: {e}")
        time.sleep(30)


def start() -> None:
    if _started.is_set():
        return
    _started.set()
    threading.Thread(target=_loop, name="markets-institutions", daemon=True).start()

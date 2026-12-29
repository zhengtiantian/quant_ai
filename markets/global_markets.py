"""Global markets: Asian and European exchanges and the macro board (oil, gold, US indices,
VIX, Treasury yields, the dollar), for the portfolio page and the briefs.
"""

import json
import threading
import time
import urllib.parse
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from . import portfolio as pf

# Asian and European markets, grouped region -> country -> exchange, each exchange with its
# benchmark indices and a few representative stocks. Quotes come from CNBC's quote service (one
# request for everything, no key); Korean stocks, which CNBC does not carry, from Naver Finance.
# Nasdaq covers only US listings and Yahoo answered 429 here.
# Each exchange has its own local trading hours: an open one refreshes every GLOBAL_TTL seconds,
# a closed one is fetched once after its close for the final price and then left alone.
GLOBAL_TTL = 60
CNBC_URL = ("https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol?symbols={syms}"
            "&requestMethod=itv&noform=1&partnerId=2&fund=1&exthrs=1&output=json")   # same as portfolio.CNBC_URL (circular import)
NAVER_URL = "https://polling.finance.naver.com/api/realtime/domestic/stock/{codes}"
NAVER_PREFIX = "KRX:"
# country code: (name, flag, region)
COUNTRIES = {
    "CN": ("China", "🇨🇳", "Asia"), "HK": ("Hong Kong", "🇭🇰", "Asia"), "JP": ("Japan", "🇯🇵", "Asia"),
    "KR": ("South Korea", "🇰🇷", "Asia"), "TW": ("Taiwan", "🇹🇼", "Asia"),
    "GB": ("United Kingdom", "🇬🇧", "Europe"), "DE": ("Germany", "🇩🇪", "Europe"), "FR": ("France", "🇫🇷", "Europe"),
    "NL": ("Netherlands", "🇳🇱", "Europe"), "CH": ("Switzerland", "🇨🇭", "Europe"), "EU": ("Eurozone", "🇪🇺", "Europe"),
}
# exchange code: (name, country, time zone, open HH:MM, close HH:MM) - weekdays, no holiday calendar
EXCHANGES = {
    "SSE": ("Shanghai Stock Exchange", "CN", "Asia/Shanghai", "09:30", "15:00"),
    "SZSE": ("Shenzhen Stock Exchange", "CN", "Asia/Shanghai", "09:30", "15:00"),
    "HKEX": ("Hong Kong Exchange", "HK", "Asia/Hong_Kong", "09:30", "16:10"),
    "TSE": ("Tokyo Stock Exchange", "JP", "Asia/Tokyo", "09:00", "15:30"),
    "KOSPI": ("Korea Exchange · KOSPI", "KR", "Asia/Seoul", "09:00", "15:30"),
    "KOSDAQ": ("Korea Exchange · KOSDAQ", "KR", "Asia/Seoul", "09:00", "15:30"),
    "TWSE": ("Taiwan Stock Exchange", "TW", "Asia/Taipei", "09:00", "13:30"),
    "LSE": ("London Stock Exchange", "GB", "Europe/London", "08:00", "16:35"),
    "XETRA": ("Xetra (Frankfurt)", "DE", "Europe/Berlin", "09:00", "17:35"),
    "ENXPA": ("Euronext Paris", "FR", "Europe/Paris", "09:00", "17:35"),
    "ENXAM": ("Euronext Amsterdam", "NL", "Europe/Amsterdam", "09:00", "17:35"),
    "SIX": ("SIX Swiss Exchange", "CH", "Europe/Zurich", "09:00", "17:30"),
    "STOXX": ("STOXX (pan-eurozone)", "EU", "Europe/Berlin", "09:00", "17:35"),
}
# (symbol, display name, exchange, kind), in display order within each exchange
# Tech-weighted since 2026-10-24: each market keeps its index and a few heavyweights, then the
# chip, hardware and software names that move with the user's holdings (memory, equipment,
# foundry, AI servers). Ireland, Italy and Spain were dropped: no sizeable listed tech company
# (STMicroelectronics is followed in Paris). Symbol formats are CNBC's and were each checked
# against the feed: STAR Market and some Shenzhen names answer only as .SS / .SZ, Swiss as .S,
# Korean names come from Naver (KRX: prefix).
GLOBAL_ITEMS = [
    (".SSEC", "Shanghai Composite", "SSE", "index"), (".STAR50", "STAR 50", "SSE", "index"),
    ("600519-CN", "Kweichow Moutai", "SSE", "stock"), ("601398-CN", "ICBC", "SSE", "stock"),
    ("600036-CN", "China Merchants Bank", "SSE", "stock"), ("601318-CN", "Ping An", "SSE", "stock"),
    ("688981.SS", "SMIC", "SSE", "stock"), ("688256.SS", "Cambricon", "SSE", "stock"),
    ("688041.SS", "Hygon", "SSE", "stock"), ("688008.SS", "Montage Technology", "SSE", "stock"),
    ("603986.SS", "GigaDevice", "SSE", "stock"), ("601138.SS", "Foxconn Industrial Internet", "SSE", "stock"),
    (".SZI", "Shenzhen Component", "SZSE", "index"),
    ("300750-CN", "CATL", "SZSE", "stock"), ("002594-CN", "BYD", "SZSE", "stock"),
    ("000858-CN", "Wuliangye", "SZSE", "stock"), ("000333-CN", "Midea", "SZSE", "stock"),
    ("002371-CN", "NAURA", "SZSE", "stock"), ("300308-CN", "Zhongji Innolight", "SZSE", "stock"),
    ("002475-CN", "Luxshare", "SZSE", "stock"), ("002415-CN", "Hikvision", "SZSE", "stock"),
    ("002230.SZ", "iFlytek", "SZSE", "stock"), ("000725-CN", "BOE", "SZSE", "stock"),
    (".HSI", "Hang Seng", "HKEX", "index"), (".HSTECH", "Hang Seng Tech", "HKEX", "index"),
    ("0700.HK", "Tencent", "HKEX", "stock"), ("9988.HK", "Alibaba", "HKEX", "stock"),
    ("3690.HK", "Meituan", "HKEX", "stock"), ("1299.HK", "AIA", "HKEX", "stock"), ("0005.HK", "HSBC", "HKEX", "stock"),
    ("1810.HK", "Xiaomi", "HKEX", "stock"), ("9618.HK", "JD.com", "HKEX", "stock"), ("9888.HK", "Baidu", "HKEX", "stock"),
    ("1024.HK", "Kuaishou", "HKEX", "stock"), ("0992.HK", "Lenovo", "HKEX", "stock"), ("1347.HK", "Hua Hong Semiconductor", "HKEX", "stock"),
    (".N225", "Nikkei 225", "TSE", "index"), (".TOPX", "TOPIX", "TSE", "index"),
    ("7203.T", "Toyota", "TSE", "stock"), ("6758.T", "Sony", "TSE", "stock"), ("9984.T", "SoftBank Group", "TSE", "stock"),
    ("8306.T", "MUFG", "TSE", "stock"), ("8035.T", "Tokyo Electron", "TSE", "stock"),
    ("6857.T", "Advantest", "TSE", "stock"), ("6146.T", "Disco", "TSE", "stock"), ("285A.T", "Kioxia", "TSE", "stock"),
    ("6723.T", "Renesas", "TSE", "stock"), ("6920.T", "Lasertec", "TSE", "stock"), ("6861.T", "Keyence", "TSE", "stock"),
    ("7974.T", "Nintendo", "TSE", "stock"),
    (".KS11", "KOSPI", "KOSPI", "index"),
    ("KRX:005930", "Samsung Electronics", "KOSPI", "stock"), ("KRX:000660", "SK hynix", "KOSPI", "stock"),
    ("KRX:005380", "Hyundai Motor", "KOSPI", "stock"), ("KRX:373220", "LG Energy Solution", "KOSPI", "stock"),
    ("KRX:042700", "Hanmi Semiconductor", "KOSPI", "stock"), ("KRX:009150", "Samsung Electro-Mechanics", "KOSPI", "stock"),
    ("KRX:066570", "LG Electronics", "KOSPI", "stock"), ("KRX:035420", "Naver", "KOSPI", "stock"),
    ("KRX:035720", "Kakao", "KOSPI", "stock"),
    (".KQ11", "KOSDAQ", "KOSDAQ", "index"),
    ("KRX:196170", "Alteogen", "KOSDAQ", "stock"), ("KRX:247540", "EcoPro BM", "KOSDAQ", "stock"),
    ("KRX:028300", "HLB", "KOSDAQ", "stock"),
    ("KRX:403870", "HPSP", "KOSDAQ", "stock"), ("KRX:058470", "Leeno Industrial", "KOSDAQ", "stock"),
    ("KRX:095340", "ISC", "KOSDAQ", "stock"), ("KRX:084370", "Eugene Technology", "KOSDAQ", "stock"),
    ("KRX:277810", "Rainbow Robotics", "KOSDAQ", "stock"),
    (".TWII", "TAIEX", "TWSE", "index"),
    ("2330-TW", "TSMC", "TWSE", "stock"), ("2317-TW", "Hon Hai (Foxconn)", "TWSE", "stock"),
    ("2454-TW", "MediaTek", "TWSE", "stock"), ("2308-TW", "Delta Electronics", "TWSE", "stock"),
    ("3711-TW", "ASE Technology", "TWSE", "stock"), ("2382-TW", "Quanta Computer", "TWSE", "stock"),
    ("2408-TW", "Nanya Technology", "TWSE", "stock"), ("2303-TW", "UMC", "TWSE", "stock"),
    ("3661-TW", "Alchip", "TWSE", "stock"), ("6669-TW", "Wiwynn", "TWSE", "stock"), ("3008-TW", "Largan", "TWSE", "stock"),
    (".FTSE", "FTSE 100", "LSE", "index"), (".FTMC", "FTSE 250", "LSE", "index"),
    ("SHEL-GB", "Shell", "LSE", "stock"), ("AZN-GB", "AstraZeneca", "LSE", "stock"),
    ("HSBA-GB", "HSBC", "LSE", "stock"), ("ULVR-GB", "Unilever", "LSE", "stock"),
    ("REL-GB", "RELX", "LSE", "stock"), ("EXPN-GB", "Experian", "LSE", "stock"), ("SGE-GB", "Sage", "LSE", "stock"),
    (".GDAXI", "DAX", "XETRA", "index"), (".MDAXI", "MDAX", "XETRA", "index"),
    ("SAP.DE", "SAP", "XETRA", "stock"), ("SIE-DE", "Siemens", "XETRA", "stock"),
    ("ALV-DE", "Allianz", "XETRA", "stock"), ("DTE-DE", "Deutsche Telekom", "XETRA", "stock"),
    ("IFX-DE", "Infineon", "XETRA", "stock"),
    (".FCHI", "CAC 40", "ENXPA", "index"),
    ("MC-FR", "LVMH", "ENXPA", "stock"), ("RMS-FR", "Hermès", "ENXPA", "stock"),
    ("TTE-FR", "TotalEnergies", "ENXPA", "stock"), ("AIR-FR", "Airbus", "ENXPA", "stock"),
    ("STMPA-FR", "STMicroelectronics", "ENXPA", "stock"), ("DSY-FR", "Dassault Systèmes", "ENXPA", "stock"),
    ("CAP-FR", "Capgemini", "ENXPA", "stock"),
    (".AEX", "AEX", "ENXAM", "index"),
    ("ASML.AS", "ASML", "ENXAM", "stock"), ("PRX-NL", "Prosus", "ENXAM", "stock"),
    ("INGA-NL", "ING", "ENXAM", "stock"), ("ADYEN-NL", "Adyen", "ENXAM", "stock"),
    ("ASM-NL", "ASM International", "ENXAM", "stock"), ("BESI-NL", "BE Semiconductor", "ENXAM", "stock"),
    (".SSMI", "SMI", "SIX", "index"),
    ("NESN-CH", "Nestlé", "SIX", "stock"), ("ROG.VX", "Roche", "SIX", "stock"),
    ("NOVN-CH", "Novartis", "SIX", "stock"), ("UBSG-CH", "UBS", "SIX", "stock"),
    ("LOGN.S", "Logitech", "SIX", "stock"), ("TEMN.S", "Temenos", "SIX", "stock"), ("AMS-CH", "ams-OSRAM", "SIX", "stock"),
    (".STOXX50E", "Euro Stoxx 50", "STOXX", "index"),
]
_global_lock = threading.Lock()
_global_state = {"running": False, "started_at": 0.0, "gen": 0}   # hung-round takeover as in portfolio.refresh_in_background


def market_status(exchange: str, now: Optional[datetime] = None) -> Dict[str, Any]:
    """open?, today's close as a UTC timestamp (None on weekends), and the local clock."""
    _, _, tz, o, c = EXCHANGES[exchange]
    t = (now or datetime.now(ZoneInfo("UTC"))).astimezone(ZoneInfo(tz))
    if t.weekday() >= 5:
        return {"open": False, "close_ts": None, "local_time": t.strftime("%H:%M"), "tz": tz}
    oh, om = map(int, o.split(":")); ch, cm = map(int, c.split(":"))
    opened = t.replace(hour=oh, minute=om, second=0, microsecond=0)
    closed = t.replace(hour=ch, minute=cm, second=0, microsecond=0)
    return {"open": opened <= t < closed, "close_ts": closed.timestamp(), "open_ts": opened.timestamp(),
            "local_time": t.strftime("%H:%M"), "tz": tz}


def _parse_cnbc(q: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    last = pf._money(q.get("last"))
    if last is None:
        return None
    out = {"price": last, "change": pf._money(q.get("change")), "change_pct": pf._money(q.get("change_pct")),
           "prev_close": pf._money(q.get("previous_day_closing")), "currency": q.get("currencyCode"),
           "trade_time": q.get("last_time"), "full_name": q.get("name")}
    ext = q.get("ExtendedMktQuote") or {}
    if pf._money(ext.get("last")) is not None:   # pre/after-market price (ETFs; indices have none)
        out.update(ext_price=pf._money(ext.get("last")), ext_type=ext.get("type"), ext_time=ext.get("last_time"))
    out["market_status"] = q.get("curmktstatus")      # CNBC keeps the last pre-market quote during the session
    return out


def _parse_naver(q: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    # closePrice is the regular-session price; the after-market one (overMarketPriceInfo) is left out.
    last = pf._money(q.get("closePrice"))
    if last is None:
        return None
    change = pf._money(q.get("compareToPreviousClosePrice"))
    return {"price": last, "change": change, "change_pct": pf._money(q.get("fluctuationsRatio")),
            "prev_close": last - change if change is not None else None, "currency": "KRW",
            "trade_time": q.get("localTradedAt"), "full_name": q.get("stockName")}


def _global_due(items: List[tuple], stored: Dict[str, Dict[str, Any]], now: float) -> List[str]:
    """Symbols worth a request now: never fetched, open and older than GLOBAL_TTL, or closed
    but not fetched since today's close (one last fetch for the closing price)."""
    due = []
    for sym, _, ex, _ in items:
        row = stored.get(sym)
        st = market_status(ex)
        if not row:
            due.append(sym)
        elif st["open"] and now - row["fetched_at"] >= GLOBAL_TTL:
            due.append(sym)
        elif not st["open"] and st["close_ts"] and now >= st["close_ts"] and row["fetched_at"] < st["close_ts"]:
            due.append(sym)
    return due


def _fetch_global(due: List[str]) -> Dict[str, Dict[str, Any]]:
    """symbol -> parsed quote; one request per source, and a failing source leaves the other's."""
    out: Dict[str, Dict[str, Any]] = {}
    naver = [s for s in due if s.startswith(NAVER_PREFIX)]
    cnbc = [s for s in due if not s.startswith(NAVER_PREFIX)]
    if cnbc:
        try:
            d = pf._get_json(CNBC_URL.format(syms=urllib.parse.quote("|".join(cnbc))))
            for q in ((d.get("FormattedQuoteResult") or {}).get("FormattedQuote")) or []:
                parsed = _parse_cnbc(q)
                if parsed and q.get("symbol") in cnbc:
                    out[q["symbol"]] = parsed
        except Exception:  # noqa: BLE001 - stored quotes stay as they are
            pass
    if naver:
        try:
            d = pf._get_json(NAVER_URL.format(codes=",".join(s[len(NAVER_PREFIX):] for s in naver)))
            for q in d.get("datas") or []:
                sym, parsed = NAVER_PREFIX + str(q.get("itemCode")), _parse_naver(q)
                if parsed and sym in naver:
                    out[sym] = parsed
        except Exception:  # noqa: BLE001
            pass
    return out


def refresh_global(path: Optional[Path] = None) -> int:
    pf.init_db(path)
    conn = pf._conn(path)
    try:
        stored = {r["symbol"]: dict(r) for r in conn.execute("SELECT * FROM global_quotes")}
    finally:
        conn.close()
    due = _global_due(GLOBAL_ITEMS, stored, time.time())
    if not due:
        return 0
    quotes = _fetch_global(due)
    now = time.time()
    conn = pf._write_conn(path)
    try:
        for sym, parsed in quotes.items():
            conn.execute("INSERT INTO global_quotes(symbol, data, fetched_at) VALUES (?, ?, ?) ON CONFLICT(symbol) "
                         "DO UPDATE SET data=excluded.data, fetched_at=excluded.fetched_at",
                         (sym, json.dumps(parsed), now))
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
    return len(quotes)


def refresh_global_in_background(path: Optional[Path] = None) -> bool:
    with _global_lock:
        if _global_state["running"] and time.time() - _global_state["started_at"] < pf.REFRESH_STUCK_SECONDS:
            return True
        _global_state.update(running=True, started_at=time.time(), gen=_global_state["gen"] + 1)
        gen = _global_state["gen"]

    def run():
        try:
            refresh_global(path)
        except Exception:  # noqa: BLE001 - stored quotes stay as they are
            pass
        finally:
            with _global_lock:
                if _global_state["gen"] == gen:
                    _global_state["running"] = False

    threading.Thread(target=run, name="global-quotes", daemon=True).start()
    return True


def global_state(path: Optional[Path] = None, background: bool = True) -> Dict[str, Any]:
    """regions -> countries -> exchanges -> {indices, stocks}, in display order."""
    pf.init_db(path)
    conn = pf._conn(path)
    try:
        stored = {r["symbol"]: dict(r) for r in conn.execute("SELECT * FROM global_quotes")}
    finally:
        conn.close()
    refreshing = False
    if background and _global_due(GLOBAL_ITEMS, stored, time.time()):
        refreshing = refresh_global_in_background(path)
    exchanges: Dict[str, Dict[str, Any]] = {}
    for code, (name, country, tz, o, c) in EXCHANGES.items():
        st = market_status(code)
        exchanges[code] = {"code": code, "name": name, "open": st["open"], "local_time": st["local_time"],
                           "hours": f"{o}–{c}", "tz": tz, "indices": [], "stocks": []}
    for sym, name, ex, kind in GLOBAL_ITEMS:
        row = stored.get(sym)
        exchanges[ex]["indices" if kind == "index" else "stocks"].append(
            {"symbol": sym, "name": name, "fetched_at": row["fetched_at"] if row else None,
             **(json.loads(row["data"]) if row else {})})
    regions: List[Dict[str, Any]] = []
    for ccode, (cname, flag, region) in COUNTRIES.items():
        exs = [exchanges[c] for c, v in EXCHANGES.items() if v[1] == ccode and (exchanges[c]["indices"] or exchanges[c]["stocks"])]
        if not exs:
            continue
        if not regions or regions[-1]["name"] != region:
            regions.append({"name": region, "countries": []})
        regions[-1]["countries"].append({"code": ccode, "name": cname, "flag": flag,
                                         "open": any(e["open"] for e in exs), "exchanges": exs})
    any_open = any(e["open"] for e in exchanges.values())
    return {"regions": regions, "any_open": any_open, "refreshing": refreshing,
            "refresh_seconds": GLOBAL_TTL if any_open else None}


# ---------------------------------------------------------------- state


# ---------------------------------------------------------------- macro board
# Fetched on demand (the briefs, the page) and kept for MACRO_TTL seconds; these trade nearly
# around the clock, so there is no market-hours schedule to follow.
MACRO_TTL = 60
# (CNBC symbol, display name, group)
MACRO_ITEMS = [
    (".SPX", "S&P 500", "US indices"), (".IXIC", "Nasdaq Composite", "US indices"), (".DJI", "Dow Jones", "US indices"),
    (".RUT", "Russell 2000", "US indices"), (".SOX", "Philadelphia Semiconductor", "US indices"),
    ("@SP.1", "S&P 500 futures", "US futures"), ("@ND.1", "Nasdaq 100 futures", "US futures"),
    (".VIX", "VIX", "Volatility"),
    ("US2Y", "US 2Y yield", "Rates"), ("US10Y", "US 10Y yield", "Rates"), ("US30Y", "US 30Y yield", "Rates"),
    ("DE10Y", "German 10Y yield", "Rates"), ("JP10Y", "Japan 10Y yield", "Rates"),
    (".DXY", "US dollar index", "FX"), ("EUR=", "EUR/USD", "FX"), ("JPY=", "USD/JPY", "FX"),
    ("CNY=", "USD/CNY", "FX"), ("GBP=", "GBP/USD", "FX"),
    ("@LCO.1", "Brent crude", "Commodities"), ("@CL.1", "WTI crude", "Commodities"), ("@GC.1", "Gold", "Commodities"),
    ("@SI.1", "Silver", "Commodities"), ("@HG.1", "Copper", "Commodities"), ("@NG.1", "Natural gas", "Commodities"),
    ("BTC.CB=", "Bitcoin", "Crypto"),
]


def fetch_cnbc(symbols: List[str]) -> Dict[str, Dict[str, Any]]:
    """One CNBC request for any list of symbols; symbol -> parsed quote (missing ones left out)."""
    if not symbols:
        return {}
    d = pf._get_json(CNBC_URL.format(syms=urllib.parse.quote("|".join(symbols))))
    out = {}
    for q in ((d.get("FormattedQuoteResult") or {}).get("FormattedQuote")) or []:
        parsed = _parse_cnbc(q)
        if parsed and q.get("symbol") in symbols:
            out[q["symbol"]] = parsed
    return out


def _cached_cnbc(syms: List[str], path: Optional[Path] = None, max_age: float = MACRO_TTL) -> Dict[str, Dict[str, Any]]:
    """global_quotes rows for `syms`, refreshed from CNBC (one request) when older than max_age."""
    pf.init_db(path)
    if not syms:
        return {}
    conn = pf._conn(path)
    try:
        stored = {r["symbol"]: dict(r) for r in conn.execute(
            f"SELECT * FROM global_quotes WHERE symbol IN ({','.join('?' * len(syms))})", syms)}
    finally:
        conn.close()
    now = time.time()
    due = [s for s in syms if s not in stored or now - stored[s]["fetched_at"] >= max_age]
    if due:
        try:
            fresh = fetch_cnbc(due)
        except Exception:  # noqa: BLE001 - stored values stay
            fresh = {}
        if fresh:
            conn = pf._write_conn(path)
            try:
                for sym, q in fresh.items():
                    conn.execute("INSERT INTO global_quotes(symbol, data, fetched_at) VALUES (?, ?, ?) ON CONFLICT(symbol) "
                                 "DO UPDATE SET data=excluded.data, fetched_at=excluded.fetched_at", (sym, json.dumps(q), now))
                    stored[sym] = {"symbol": sym, "data": json.dumps(q), "fetched_at": now}
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
    return stored


def macro_state(path: Optional[Path] = None, max_age: float = MACRO_TTL) -> Dict[str, Any]:
    stored = _cached_cnbc([m[0] for m in MACRO_ITEMS], path, max_age)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for sym, name, group in MACRO_ITEMS:
        row = stored.get(sym)
        groups.setdefault(group, []).append({"symbol": sym, "name": name, "fetched_at": row["fetched_at"] if row else None,
                                             **(json.loads(row["data"]) if row else {})})
    return {"groups": [{"name": g, "items": items} for g, items in groups.items()]}


# ---------------------------------------------------------------- indices (Holdings page, 2026-11-04)
# The user moved index ETFs (QQQ, SPY) out of the watchlist into their own module. The ones shown are
# picked from this catalog on the page and kept in index_watch; every symbol was checked against CNBC.
INDEX_CATALOG = [
    (".SPX", "S&P 500", "US indices"), (".IXIC", "Nasdaq Composite", "US indices"), (".NDX", "Nasdaq 100", "US indices"),
    (".DJI", "Dow Jones Industrial", "US indices"), (".RUT", "Russell 2000", "US indices"),
    (".SOX", "Philadelphia Semiconductor (SOX)", "US indices"), (".NDXT", "Nasdaq-100 Technology", "US indices"),
    (".SPXEW", "S&P 500 Equal Weight", "US indices"), (".NYA", "NYSE Composite", "US indices"),
    (".DJT", "Dow Jones Transportation", "US indices"), (".NBI", "Nasdaq Biotechnology", "US indices"),
    (".XAU", "PHLX Gold/Silver", "US indices"), (".VIX", "VIX (volatility)", "US indices"),
    ("SPY", "SPDR S&P 500 ETF", "Index ETFs"), ("VOO", "Vanguard S&P 500 ETF", "Index ETFs"),
    ("QQQ", "Invesco QQQ (Nasdaq 100)", "Index ETFs"), ("QQQM", "Invesco Nasdaq 100 ETF", "Index ETFs"),
    ("DIA", "SPDR Dow Jones ETF", "Index ETFs"), ("IWM", "iShares Russell 2000 ETF", "Index ETFs"),
    ("RSP", "Invesco S&P 500 Equal Weight ETF", "Index ETFs"), ("VTI", "Vanguard Total Stock Market ETF", "Index ETFs"),
    ("SOXX", "iShares Semiconductor ETF", "Chips & tech"), ("SMH", "VanEck Semiconductor ETF", "Chips & tech"),
    ("XLK", "Technology Select Sector SPDR", "Chips & tech"), ("IGV", "iShares Software ETF", "Chips & tech"),
    ("CIBR", "First Trust Cybersecurity ETF", "Chips & tech"), ("BOTZ", "Global X Robotics & AI ETF", "Chips & tech"),
    ("ARKK", "ARK Innovation ETF", "Chips & tech"),
    ("XLF", "Financials", "Sectors"), ("XLE", "Energy", "Sectors"), ("XLV", "Health care", "Sectors"),
    ("XLI", "Industrials", "Sectors"), ("XLY", "Consumer discretionary", "Sectors"), ("XLP", "Consumer staples", "Sectors"),
    ("XLU", "Utilities", "Sectors"), ("XLB", "Materials", "Sectors"), ("XLRE", "Real estate", "Sectors"),
    ("XLC", "Communication services", "Sectors"), ("XBI", "S&P Biotech ETF", "Sectors"), ("KRE", "Regional banks ETF", "Sectors"),
    ("ITB", "Home construction ETF", "Sectors"),
    ("EEM", "iShares MSCI Emerging Markets", "Global & other"), ("VEA", "Vanguard Developed Markets", "Global & other"),
    ("KWEB", "KraneShares China Internet", "Global & other"), ("TLT", "iShares 20+ Year Treasury", "Global & other"),
    ("GLD", "SPDR Gold Shares", "Global & other"), ("IBIT", "iShares Bitcoin Trust", "Global & other"),
    ("TQQQ", "ProShares UltraPro QQQ (3x)", "Leveraged"), ("SOXL", "Direxion Semiconductor Bull (3x)", "Leveraged"),
    # 2026-11-21, the user's request: gold, bitcoin and the international oil price on the Holdings page
    # (the macro board's CNBC symbols: front-month futures for gold and oil, Coinbase spot for bitcoin)
    ("@GC.1", "Gold ($/oz, futures)", "Commodities & crypto"), ("BTC.CB=", "Bitcoin ($)", "Commodities & crypto"),
    ("@LCO.1", "Brent crude ($/bbl, international)", "Commodities & crypto"),
    ("@CL.1", "WTI crude ($/bbl, US)", "Commodities & crypto"), ("@SI.1", "Silver ($/oz, futures)", "Commodities & crypto"),
    # 2026-12-29, the user's request: the euro against the yuan and the dollar (CNBC spot rates, round the clock)
    ("EURCNY=", "EUR/CNY", "Currencies"), ("EUR=", "EUR/USD", "Currencies"),
]
INDEX_DEFAULT = [".SPX", ".IXIC", ".SOX", "QQQ", "SPY"]
# Added to the shown list once, for a list saved before they were in the catalog; removing one later sticks.
INDEX_ADDED = {"commodities-2026-11-21": ["@GC.1", "BTC.CB=", "@LCO.1"], "fx-2026-12-29": ["EURCNY=", "EUR="]}
_INDEX_NAMES = {s: (n, g) for s, n, g in INDEX_CATALOG}


def _index_symbols(path: Optional[Path] = None) -> List[str]:
    pf.init_db(path)
    conn = pf._conn(path)
    try:
        existed = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='index_watch'").fetchone()
        conn.execute("CREATE TABLE IF NOT EXISTS index_watch (symbol TEXT PRIMARY KEY, position INTEGER, added_at TEXT)")
        if not existed:
            for i, sym in enumerate(INDEX_DEFAULT):
                conn.execute("INSERT INTO index_watch VALUES (?, ?, datetime('now'))", (sym, i))
        conn.execute("CREATE TABLE IF NOT EXISTS index_watch_added (name TEXT PRIMARY KEY, added_at TEXT)")
        done = {r["name"] for r in conn.execute("SELECT name FROM index_watch_added")}
        for name, syms in INDEX_ADDED.items():
            if name in done:
                continue
            have = {r["symbol"] for r in conn.execute("SELECT symbol FROM index_watch")}
            top = conn.execute("SELECT COALESCE(MAX(position), -1) FROM index_watch").fetchone()[0]
            for sym in (s for s in syms if s not in have):
                top += 1
                conn.execute("INSERT INTO index_watch VALUES (?, ?, datetime('now'))", (sym, top))
            conn.execute("INSERT INTO index_watch_added VALUES (?, datetime('now'))", (name,))
        conn.commit()
        return [r["symbol"] for r in conn.execute("SELECT symbol FROM index_watch ORDER BY position, added_at")]
    finally:
        conn.close()


def indices_state(path: Optional[Path] = None, max_age: float = MACRO_TTL) -> Dict[str, Any]:
    syms = _index_symbols(path)
    stored = _cached_cnbc(syms, path, max_age)
    items = []
    for sym in syms:
        name, group = _INDEX_NAMES.get(sym, (sym, "Other"))
        row = stored.get(sym)
        items.append({"symbol": sym, "name": name, "group": group, "fetched_at": row["fetched_at"] if row else None,
                      **(_vs_last_close(json.loads(row["data"])) if row else {})})
    catalog = [{"symbol": s, "name": n, "group": g, "shown": s in syms} for s, n, g in INDEX_CATALOG]
    return {"items": items, "catalog": catalog, "refresh_seconds": MACRO_TTL}


def set_index(symbol: str, shown: bool, path: Optional[Path] = None) -> Dict[str, Any]:
    sym = str(symbol or "").strip().upper()
    if sym not in _INDEX_NAMES:
        raise ValueError(f"{symbol} is not in the index catalog")
    syms = _index_symbols(path)
    conn = pf._conn(path)
    try:
        if shown and sym not in syms:
            conn.execute("INSERT INTO index_watch VALUES (?, ?, datetime('now'))", (sym, len(syms)))
        elif not shown:
            conn.execute("DELETE FROM index_watch WHERE symbol = ?", (sym,))
        conn.commit()
    finally:
        conn.close()
    return indices_state(path)


# ---------------------------------------------------------------- index charts (2026-12-29)
# A row of the indices module opens its chart (asked for the euro rates). Currencies trade round the clock, so
# these charts leave out the stock chart's US sessions, volume and trading calendar: CNBC's quote-page bars,
# cut back from the latest bar. range: (CNBC span, days kept or None for all, intraday). Measured 2026-12-29:
# 1D gives 1-minute bars of the last day or two, 5D 5-minute bars of about nine days, 1Y two years of daily
# bars, 5Y ten years of weekly bars and ALL monthly bars since 1980 (EUR/USD) or 2002 (EUR/CNY).
INDEX_CHART_RANGES = {"1d": ("1D", 1, True), "1w": ("5D", 7, True), "1m": ("1Y", 31, False), "3m": ("1Y", 92, False),
                      "6m": ("1Y", 183, False), "1y": ("1Y", 366, False), "5y": ("5Y", 1830, False),
                      "max": ("ALL", None, False)}
INDEX_CHART_TTL = {True: 60.0, False: 600.0}
_ET = ZoneInfo("America/New_York")        # CNBC's bar times are US-Eastern wall clock
_index_chart_cache: Dict[tuple, tuple] = {}
_index_chart_lock = threading.Lock()


def index_decimals(symbol: str) -> int:
    return 4 if _INDEX_NAMES.get(symbol, ("", ""))[1] == "Currencies" else 2


def _index_bars(sym: str, span: str, intraday: bool) -> List[Dict[str, Any]]:
    """CNBC chart bars from a short in-process cache; a failed fetch falls back to the last good one."""
    now = time.time()
    with _index_chart_lock:
        hit = _index_chart_cache.get((sym, span))
    if hit and now - hit[0] < INDEX_CHART_TTL[intraday]:
        return hit[1]
    try:
        bars = pf._cnbc_chart(sym, span)
    except Exception:  # noqa: BLE001
        if hit:
            return hit[1]
        raise
    if not bars:
        return hit[1] if hit else []
    bars = sorted(bars, key=lambda b: b["t"])
    with _index_chart_lock:
        _index_chart_cache[(sym, span)] = (now, bars)
    return bars


def index_chart(symbol: str, rng: str = "1m") -> Dict[str, Any]:
    """One catalog symbol's closes over a range: points [{t, c}], t epoch seconds (intraday) or YYYY-MM-DD."""
    sym = str(symbol or "").strip().upper()
    if sym not in _INDEX_NAMES:
        raise ValueError(f"{symbol} is not in the index catalog")
    rng = str(rng or "").strip().lower()
    if rng not in INDEX_CHART_RANGES:
        raise ValueError(f"unknown range {rng!r}; use one of {', '.join(INDEX_CHART_RANGES)}")
    span, days, intraday = INDEX_CHART_RANGES[rng]
    points: List[Dict[str, Any]] = []
    for b in _index_bars(sym, span, intraday):
        t = datetime.strptime(b["t"], "%Y%m%d%H%M%S")
        points.append({"t": int(t.replace(tzinfo=_ET).timestamp()) if intraday else t.date().isoformat(), "c": b["close"]})
    if not intraday and points:
        # Weekly / monthly bars end a week or a month back and daily bars yesterday: finish with the latest
        # daily close, then with today's latest price, so the chart ends where the module's quote is.
        for tail_span, tail_intraday in ((("1Y", False),) if span in ("5Y", "ALL") else ()) + (("1D", True),):
            try:
                tail = _index_bars(sym, tail_span, tail_intraday)
            except Exception:  # noqa: BLE001
                tail = []
            if tail:
                t_day = datetime.strptime(tail[-1]["t"], "%Y%m%d%H%M%S").date().isoformat()
                if t_day > points[-1]["t"]:
                    points.append({"t": t_day, "c": tail[-1]["close"]})
    if points and days:
        if intraday:
            cut_t = points[-1]["t"] - days * 86400
            points = [p for p in points if p["t"] > cut_t]
        else:
            cut_d = (date.fromisoformat(points[-1]["t"]) - timedelta(days=days)).isoformat()
            points = [p for p in points if p["t"] > cut_d]
    name, group = _INDEX_NAMES[sym]
    first, last = (points[0]["c"], points[-1]["c"]) if points else (None, None)
    change = round(last - first, 6) if points else None
    return {"symbol": sym, "name": name, "group": group, "range": rng, "intraday": intraday,
            "decimals": index_decimals(sym), "points": points, "first": first, "last": last, "change": change,
            "change_pct": round(change / first * 100, 2) if points and first else None}


def _vs_last_close(q: Dict[str, Any]) -> Dict[str, Any]:
    """An index quote measured against the last regular close, as the holdings are (2026-11-05: before the
    US open CNBC still gave yesterday's whole-day move, previous_day_closing already equal to the price).
      pre-market:  the pre-market price against the last close
      after hours: the after-hours price against the close before today's session
      no extended price and the session not started (previous close == price): unchanged, 0%
      otherwise CNBC's own change, which is against the previous close."""
    price, change, prev = q.get("price"), q.get("change"), q.get("prev_close")
    if price is None:
        return q
    ext, kind = q.get("ext_price"), (q.get("ext_type") or "").upper()
    status = (q.get("market_status") or "").upper()
    if status and not status.startswith(kind[:3] or "-"):
        ext = None                                     # a pre-market quote left over in the regular session (2026-11-05)
    if ext is not None and kind.startswith("PRE"):
        base, now, basis = prev if prev is not None else price, ext, "pre-market"
    elif ext is not None and kind.startswith("POST"):
        base, now, basis = (price - change) if change is not None else prev, ext, "after-hours"
    elif prev is not None and abs(prev - price) < 1e-9:
        base, now, basis = price, price, "last close"
    else:
        return {**q, "basis": "session"}
    if base is None or not base:
        return q
    ch = round(now - base, 4)
    return {**q, "price": now, "change": ch, "change_pct": round(ch / base * 100, 2), "ref_close": base,
            "session_price": price, "basis": basis}


_index_lock = threading.Lock()
_index_running = {"on": False}


def indices_live(path: Optional[Path] = None, max_age: float = MACRO_TTL, background: bool = True) -> List[Dict[str, Any]]:
    """The shown indices from stored quotes, for the portfolio state (the Holdings page): answers
    at once and, when a quote is older than max_age (the holdings' refresh interval), refreshes them in a thread."""
    syms = _index_symbols(path)
    if not syms:
        return []
    conn = pf._conn(path)
    try:
        stored = {r["symbol"]: dict(r) for r in conn.execute(
            f"SELECT * FROM global_quotes WHERE symbol IN ({','.join('?' * len(syms))})", syms)}
    finally:
        conn.close()
    now = time.time()
    if any(s not in stored or now - stored[s]["fetched_at"] >= max_age for s in syms):
        if background:
            with _index_lock:
                start = not _index_running["on"]
                _index_running["on"] = True
            if start:
                def run():
                    try:
                        _cached_cnbc(syms, path, max_age)
                    except Exception as e:  # noqa: BLE001 - stored quotes stay
                        print(f"[global_markets] index refresh failed: {type(e).__name__}: {e}")
                    finally:
                        with _index_lock:
                            _index_running["on"] = False
                threading.Thread(target=run, name="index-quotes", daemon=True).start()
        # background=False (a save, the tests): stored quotes only, as global_state does
    out = []
    for sym in syms:
        name, group = _INDEX_NAMES.get(sym, (sym, "Other"))
        row = stored.get(sym)
        out.append({"symbol": sym, "name": name, "group": group, "fetched_at": row["fetched_at"] if row else None,
                    **(_vs_last_close(json.loads(row["data"])) if row else {})})
    return out

"""Shared MongoDB news handle and recent-article reader for quant_ai/markets."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

NEWS_DAYS = 7
NEWS_PER_SYMBOL = 8

HIGH_IMPACT = re.compile(
    r"\b(earnings|results|revenue|guidance|outlook|forecast|downgrad|upgrad|price target|rating|acqui|merger|"
    r"takeover|buyout|buyback|repurchase|dividend|lawsuit|sued|probe|investigat|antitrust|tariff|export (?:ban|control|curb)|"
    r"sanction|ceo|cfo|resign|layoff|job cuts|recall|halt|bankrupt|delist|stake|offering|contract|order)",
    re.I,
)
MAJOR = re.compile(
    r"(acqui|merger|takeover|buyout|profit warning|cuts? (?:its |full-year |annual )?(?:guidance|forecast|outlook)|"
    r"investigat|probe|charges|antitrust|export (?:ban|control|curb)|bankrupt|delist|(?:ceo|cfo) (?:steps down|resigns|ousted|exits))",
    re.I,
)

_mongo: Dict[str, Any] = {"client": None}


def get_db():
    if _mongo["client"] is None:
        import pymongo
        from .pipeline_health import _mongo_uri

        uri = _mongo_uri()
        if not uri:
            raise RuntimeError("HOST_LOCAL_MONGO_URI not found in quant_data/.env")
        _mongo["client"] = pymongo.MongoClient(uri, serverSelectionTimeoutMS=4000)
    return _mongo["client"]["quant_data"]


_db = get_db


def impact(title: str) -> Optional[str]:
    if MAJOR.search(title or ""):
        return "major"
    if HIGH_IMPACT.search(title or ""):
        return "high"
    return None


def recent_news(symbols: List[str], days: int = NEWS_DAYS, per_symbol: int = NEWS_PER_SYMBOL) -> Dict[str, List[Dict[str, Any]]]:
    """Recent articles per symbol, newest first, one per headline."""
    if not symbols:
        return {}
    since = (datetime.utcnow() - timedelta(days=days)).strftime("%Y%m%d")
    q = {"symbol": {"$in": symbols}, "date": {"$gte": since}}
    proj = {"_id": 0, "symbol": 1, "date": 1, "title": 1, "source": 1, "url": 1}
    key = lambda d: (d.get("url"), d.get("symbol"))  # noqa: E731
    db = get_db()
    labelled = {
        key(d): d
        for d in db["news_articles_company_matched_v2"].find(
            q, {**proj, "llm_sentiment_final": 1, "llm_event_type_a": 1}
        ).sort("date", -1).limit(60 * len(symbols))
        if d.get("url")
    }
    raw = list(db["news_articles"].find(q, proj).sort("date", -1).limit(60 * len(symbols)))
    raw_keys = {key(r) for r in raw}
    rows = sorted(
        [labelled.get(key(r), r) for r in raw] + [d for k, d in labelled.items() if k not in raw_keys],
        key=lambda r: str(r.get("date") or ""),
        reverse=True,
    )
    out: Dict[str, List[Dict[str, Any]]] = {s: [] for s in symbols}
    seen = set()
    for r in rows:
        title = (r.get("title") or "").strip()
        k = (r["symbol"], title.lower())
        if not title or k in seen or len(out[r["symbol"]]) >= per_symbol:
            continue
        seen.add(k)
        src = r.get("source")
        if isinstance(src, dict):
            src = src.get("name") or src.get("platform")
        d = str(r.get("date") or "")
        out[r["symbol"]].append({
            "time_utc": f"{d[:4]}-{d[4:6]}-{d[6:8]}" + (f" {d[8:10]}:{d[10:12]}" if len(d) >= 12 else ""),
            "title": title,
            "source": src,
            "url": r.get("url"),
            "impact": impact(title),
            "sentiment": r.get("llm_sentiment_final"),
            "event": r.get("llm_event_type_a"),
        })
    return out

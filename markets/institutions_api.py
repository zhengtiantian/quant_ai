"""HTTP routes for institutions and well-known investors (/api/markets/institutions/...), institutions.py.

Same guard as the other markets routes (this Mac or a signed-in home device). Kept in its own router so
the module can be switched on or off without touching api.py.
"""
from fastapi import APIRouter, Depends

from .api import _error, local_only

router = APIRouter(prefix="/api/markets", dependencies=[Depends(local_only)])


def _followed():
    from .analysts import followed_symbols
    return followed_symbols()


@router.get("/institutions/summary")
def institutions_summary(symbols: str = ""):
    """The holdings and watchlist column, per followed stock (or the given comma-separated symbols)."""
    from . import institutions
    try:
        syms = [s.strip().upper() for s in symbols.split(",") if s.strip()] or _followed()
        return {"status": "success", "symbols": institutions.summaries(syms), "meta": institutions.status()}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/institutions/feed")
def institutions_feed(days: int = 30, scope: str = "all"):
    """Every move worth a line, newest first; scope 'mine' keeps the followed stocks only."""
    from . import institutions
    try:
        days = max(1, min(int(days), 120))
        return {"status": "success", **institutions.feed(days, "mine" if scope == "mine" else "all", followed=_followed())}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/institutions/{symbol}")
def institutions_detail(symbol: str):
    """The expanded row: tracked funds, 5% holders, insiders, short interest and news on one stock."""
    from . import institutions
    try:
        return {"status": "success", **institutions.detail(symbol)}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)

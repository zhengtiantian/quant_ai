"""HTTP route for the Stock Watch page (/api/stock-watch).

stock_watch is a separate personal project (Quant_trade/stock_watch): its scheduled job reads amazon.de and
writes latest.json. This route only hands that file to the dashboard, with the same guard as the markets
routes (this Mac or a signed-in home device); nothing here fetches Amazon or opens its database.
"""
import json
import os
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from markets.api import local_only

LATEST = Path(os.getenv("STOCK_WATCH_DATA") or Path.home() / "Library/Application Support/stock_watch") / "latest.json"

router = APIRouter(prefix="/api", dependencies=[Depends(local_only)])


@router.get("/stock-watch")
def stock_watch():
    try:
        return {"status": "success", **json.loads(LATEST.read_text())}
    except FileNotFoundError:
        return JSONResponse({"status": "error", "message": "stock_watch has not run yet"}, status_code=404)
    except ValueError as e:
        return JSONResponse({"status": "error", "message": f"latest.json is unreadable: {e}"}, status_code=500)

"""HTTP routes for the portfolio, the global markets and the briefs (/api/markets/...).

Personal financial data: every route answers only requests from this Mac (127.0.0.1) or a signed-in
device on the home network (lan_auth), whatever address the server listens on. quant_ui calls them
from the browser.
"""

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from . import backup, cgt, global_markets, lan_auth, portfolio, revolut_import

LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def local_only(request: Request) -> None:
    """This machine; or a device on the home network that is signed in (lan_auth)."""
    host = request.client.host if request.client else None
    if host in LOOPBACK:
        return
    if lan_auth.allowed(host, request.headers.get("authorization"), request.cookies.get("qt_token")):
        return
    raise HTTPException(status_code=403, detail="markets data is only served to this machine and signed-in home devices")


router = APIRouter(prefix="/api/markets", dependencies=[Depends(local_only)])


def _error(e: Exception, status: int) -> JSONResponse:
    msg = str(e) if isinstance(e, (ValueError, KeyError)) else f"{type(e).__name__}: {e}"
    return JSONResponse({"status": "error", "message": msg}, status_code=status)


@router.get("/portfolio/state")
def portfolio_state(force: str = ""):
    try:
        portfolio.init_db()
        # Never waits on Nasdaq: stored quotes now, a background thread refreshes them.
        state = portfolio.get_state(force_quotes=force == "1", background_refresh=True)
        from . import analysts
        syms = [h["symbol"] for h in state["holdings"]] + [w["symbol"] for w in state["watchlist"]]
        return {"status": "success", **state, "analysts": analysts.summaries(syms)}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/analysts/{symbol}")
def analyst_detail(symbol: str, force: str = ""):
    """Every firm's newest rating and price target on one stock, with the headline that reported it."""
    try:
        from . import analysts, daily_action
        refresh_res = None
        if force == "1":
            refresh_res = analysts.refresh(symbol, recheck_news=True, bypass_pause=True)
            if (refresh_res.get("new_changes") or 0) > 0:
                daily_action.invalidate_cache()
        else:
            analysts.ensure(symbol)
        out = {"status": "success", **analysts.detail(symbol)}
        if refresh_res is not None:
            out["refresh"] = refresh_res
        return out
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/symbols")
def portfolio_symbols():
    """Just the tickers held (dust left out) and watched, for quant_data's news collectors: a stock
    bought today gets its own company news from the next 30-minute run."""
    try:
        st = portfolio.get_state(cached_quotes=True)
        return {"status": "success", "held": [h["symbol"] for h in portfolio.followed(st)],
                "watchlist": [w["symbol"] for w in st.get("watchlist") or []]}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/daily-action")
def portfolio_daily_action(force: str = ""):
    """Today's action per holding through the risk gate (Q.12 / Q.13; covers all followed holdings by default)."""
    from . import daily_action
    try:
        portfolio.init_db()
        return {"status": "success", **daily_action.get(force=bool(force))}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/daily-action/scorecard")
def portfolio_daily_action_scorecard(recent: int = 30):
    from . import daily_action
    try:
        portfolio.init_db()
        return {"status": "success", **daily_action.scorecard(recent=max(1, min(int(recent), 100)))}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/risk-settings")
def portfolio_risk_settings():
    from . import risk_rules
    try:
        portfolio.init_db()
        return {"status": "success", "settings": risk_rules.get_settings()}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.post("/portfolio/risk-settings")
def portfolio_risk_settings_save(payload: Dict[str, Any]):
    from . import daily_action, risk_rules
    try:
        portfolio.init_db()
        saved = risk_rules.set_settings(payload or {})
        daily_action.invalidate_cache()
        backup.schedule_backup()
        return {"status": "success", "settings": saved}
    except (ValueError, KeyError) as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/news-linkage")
def portfolio_news_linkage(force: str = ""):
    """The newest news-storyline judgment per followed stock (N.6): a hint under the Action pill only."""
    from . import news_linkage
    try:
        return {"status": "success", **news_linkage.get(force=bool(force))}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/news-linkage/history")
def portfolio_news_linkage_history(
    symbol: str = "",
    limit: int = 30,
    include_neutral: str = "1",
    min_confidence: str = "",
):
    """Recent scored/stored news-linkage judgments, optionally filtered by symbol, direction, and confidence."""
    from . import news_linkage
    try:
        keep_neutral = include_neutral.strip().lower() not in ("0", "false", "no")
        return {
            "status": "success",
            **news_linkage.history(
                symbol=symbol or None,
                limit=limit,
                include_neutral=keep_neutral,
                min_confidence=min_confidence or None,
            ),
        }
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/devils-advocate")
def portfolio_devils_advocate():
    """The newest case against adding per stock (Q.17.1), from the last few days, with the page's words."""
    from . import devils_advocate
    try:
        return {"status": "success", **devils_advocate.latest()}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.post("/portfolio/devils-advocate")
def portfolio_devils_advocate_run(payload: Dict[str, Any]):
    """Write the case against adding for one stock now (Claude CLI, about a minute)."""
    from . import devils_advocate
    try:
        return {"status": "success", **devils_advocate.request(str(payload.get("symbol", "")), "manual")}
    except ValueError as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/hint-scores")
def portfolio_hint_scores(held_only: bool = False):
    """Blocked buys and cases against adding, scored against having bought at that session's close (Q.17.0)."""
    from . import hint_scores
    try:
        return {"status": "success", **hint_scores.summary(held_only=held_only)}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/volume")
def portfolio_volume():
    """Volume of the held and watched stocks: last session, month and year (volume.py), and today's so far
    across pre-market, the regular session and after hours (session_volume.py), both from files."""
    from . import session_volume, volume
    try:
        return {"status": "success", **volume.state(), "today": session_volume.snapshot()}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/lot-advice")
def portfolio_lot_advice(symbol: str = "", buy_price: str = ""):
    """Empirically calibrated dip-entry spacing check & per-lot ATR swing exit targets (Q.10)."""
    from . import lot_advisor
    try:
        portfolio.init_db()
        bp = float(buy_price) if buy_price and buy_price.strip() else None
        return {"status": "success", **lot_advisor.analyze_symbol(symbol, proposed_buy_price=bp)}
    except ValueError as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/chart")
def portfolio_chart(symbol: str = "", range: str = "1d", interval: str = "", prefetch: int = 0):  # noqa: A002 - the page's parameter name
    try:
        portfolio.init_db()
        # The page: an expired chart comes back at once (refreshing) and the page asks again shortly;
        # prefetch=1 marks a range fetched ahead, whose refresh never holds up the one being looked at.
        return {"status": "success", **portfolio.get_chart(symbol, range, interval=interval or None, stale_ok=True,
                                                           prefetch=bool(prefetch))}
    except ValueError as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/cgt")
def portfolio_cgt(year: Optional[int] = None, fetch_fx: str = "1"):
    try:
        portfolio.init_db()
        return {"status": "success", **cgt.cgt_report(year=year, fetch_fx=fetch_fx != "0")}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/cgt/export")
def portfolio_cgt_export(year: Optional[int] = None):
    try:
        portfolio.init_db()
        rep = cgt.cgt_report(year=year, fetch_fx=True)
        return Response(
            content=cgt.render_cgt_csv(rep),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="irish_cgt_{rep["year"]}.csv"'},
        )
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/portfolio/tx/export")
def portfolio_tx_export():
    try:
        portfolio.init_db()
        st = portfolio.get_state(cached_quotes=True)
        return Response(
            content=cgt.render_transactions_csv(st["transactions"]),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="portfolio_transactions.csv"'},
        )
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.post("/portfolio/{action:path}")
def portfolio_write(action: str, payload: Dict[str, Any]):
    try:
        portfolio.init_db()
        result: Dict[str, Any] = {}
        should_backup = True
        if action == "tx/save":
            result["id"] = portfolio.save_transaction(payload.get("data") or {})
        elif action == "tx/delete":
            portfolio.delete_transaction(int(payload["id"]))
        elif action == "watch/add":
            result["symbol"] = portfolio.add_watch(payload.get("symbol", ""), payload.get("note", ""))
        elif action == "watch/remove":
            portfolio.remove_watch(payload.get("symbol", ""))
        elif action == "cash/set":
            result["cash"] = portfolio.set_cash(payload.get("cash"))
        elif action == "backup/now":
            ok = backup.backup_now()
            result["ok"] = ok
            result["backup"] = backup.last_backup()
            should_backup = False
        elif action == "import/revolut/preview":
            prev = revolut_import.preview_revolut_import(
                payload.get("csv_text", ""),
                invert_fx=bool(payload.get("invert_fx", True)),
            )
            return {"status": "success", **prev}
        elif action == "import/revolut/commit":
            result = revolut_import.commit_revolut_import(
                payload.get("csv_text", ""),
                invert_fx=bool(payload.get("invert_fx", True)),
                sync_cash=bool(payload.get("sync_cash", False)),
            )
        else:
            return JSONResponse({"status": "error", "message": f"unknown portfolio endpoint {action}"}, status_code=404)
        if action in ("tx/save", "tx/delete", "cash/set", "import/revolut/commit"):
            from . import daily_action
            daily_action.invalidate_cache()
        if should_backup:
            backup.schedule_backup()
        # Cached prices only: a save answers in milliseconds, the page's poll refreshes quotes.
        return {"status": "success", **result, "state": portfolio.get_state(cached_quotes=True)}
    except (ValueError, KeyError) as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/global")
def global_markets_state():
    try:
        return {"status": "success", **global_markets.global_state(background=True)}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/macro")
def macro():
    try:
        return {"status": "success", **global_markets.macro_state()}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/indices")
def indices():
    try:
        return {"status": "success", **global_markets.indices_state()}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/indices/chart")
def indices_chart(symbol: str, range: str = "1m"):  # noqa: A002 - the query parameter is called range
    """A catalog index's or currency's closes over 1d, 1w, 1m, 3m, 6m, 1y, 5y or max (CNBC quote-page bars)."""
    try:
        return {"status": "success", **global_markets.index_chart(symbol, range)}
    except ValueError as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 502)


@router.post("/indices")
def indices_set(body: Dict[str, Any]):
    """{"symbol": ".SOX", "shown": true|false}: show or hide one catalog index on the Holdings page."""
    try:
        return {"status": "success", **global_markets.set_index(body.get("symbol"), bool(body.get("shown", True)))}
    except (ValueError, KeyError) as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/briefs")
def briefs_list(kind: str = "", limit: int = 60, q: str = "", include_legacy: str = "0"):
    from . import briefs
    try:
        return {
            "status": "success",
            "briefs": briefs.list_briefs(kind, limit, include_legacy=include_legacy == "1", q=q),
            **briefs.status(),
        }
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/briefs/{brief_id}")
def briefs_get(brief_id: int):
    from . import briefs
    b = briefs.get_brief(brief_id)
    if not b:
        return JSONResponse({"status": "error", "message": "no such brief"}, status_code=404)
    return {"status": "success", "brief": b}


@router.post("/briefs/run")
def briefs_run(payload: Dict[str, Any]):
    """Write (or rewrite) the current session's brief now. Uses the subscription quota."""
    from . import briefs
    try:
        started = briefs.generate_in_background(str(payload.get("kind", "")), symbol=str(payload.get("symbol", "")))
        return {"status": "success", "started": started, **briefs.status()}
    except ValueError as e:
        return _error(e, 400)


@router.post("/briefs/{brief_id}/retry")
def briefs_retry(brief_id: int):
    """Force-retry an existing failed/stale brief preserving its session date, topic, and context."""
    from . import briefs
    try:
        started = briefs.retry_brief(brief_id)
        return {"status": "success", "started": started, **briefs.status()}
    except ValueError as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/predictions/scorecard")
def predictions_scorecard(recent: int = 100, include_legacy: str = "0"):
    from . import predictions
    try:
        return {"status": "success", **predictions.scorecard(recent=recent, include_legacy=include_legacy == "1")}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/keywords/review")
def keywords_review():
    """The weekly keyword proposals with the user's decisions (markets/keyword_review.py)."""
    from . import keyword_review
    try:
        return {"status": "success", **keyword_review.review()}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/keywords/summary")
def keywords_summary():
    """Badge counts: suggestions waiting, coverage alerts (markets/keyword_review.py)."""
    from . import keyword_review
    try:
        return {"status": "success", **keyword_review.summary()}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/keywords/coverage")
def keywords_coverage():
    """quant_data's daily coverage check (tools/coverage_watch.py)."""
    from . import keyword_review
    try:
        return {"status": "success", "coverage": keyword_review.coverage()}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.post("/keywords/auto")
def keywords_auto(payload: Dict[str, Any]):
    """{"enabled": true | false}: whether quant_data adds the suggestions that pass every check."""
    from . import keyword_review
    try:
        if not isinstance(payload.get("enabled"), bool):
            raise ValueError("enabled must be true or false")
        return {"status": "success", **keyword_review.set_auto(payload["enabled"])}
    except ValueError as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.post("/keywords/decide")
def keywords_decide(payload: Dict[str, Any]):
    """{"ids": [...], "decision": "add" | "weak" | "reject" | "pending" | "keep", "history"?: "full" | "first_seen"}."""
    from . import keyword_review
    try:
        ids = [str(i) for i in payload.get("ids") or []]
        if not ids:
            raise ValueError("no ids")
        return {"status": "success", **keyword_review.decide(ids, payload.get("decision"), payload.get("history"))}
    except (ValueError, KeyError) as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/pipeline/health")
def pipeline_health_route(refresh: str = ""):
    """Freshness of each quant_data stage; ?refresh=1 checks now instead of the last result."""
    from . import pipeline_health
    try:
        return {"status": "success", **(pipeline_health.check() if refresh == "1" else pipeline_health.latest())}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/tasks/monitor")
def tasks_monitor_route():
    """All scheduled and background task status: Airflow pipelines, job_agent (:5050), and daemons."""
    from . import task_monitor
    try:
        return task_monitor.get_task_monitor_status()
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/tasks/schedule")
def tasks_schedule_route():
    """Today's and tomorrow's runs (Dublin days) of every scheduled task, in time order, with their state."""
    from . import task_schedule
    try:
        return {"status": "success", **task_schedule.schedule()}
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/tasks/log")
def tasks_log_route(
    source: str = "airflow",
    target_id: str = "",
    run_id: str = "",
    task_id: str = "",
    lines: int = 150,
):
    """Tail live log output for an Airflow DAG/task or Job Agent or daemon."""
    from . import task_monitor
    try:
        return task_monitor.get_task_log(
            source=source,
            target_id=target_id,
            run_id=run_id or None,
            task_id=task_id or None,
            lines=lines,
        )
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.get("/catalysts")
def catalysts_feed(scope: str = "all", days: int = 30, symbols: str = "", bellwethers: str = "1", force: str = ""):
    """3-layer upcoming catalysts + per-stock breakdown for My Holdings & Watchlist."""
    from . import catalysts
    try:
        sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None
        feed = catalysts.upcoming_feed(
            scope=scope,
            days=days,
            symbols=sym_list,
            include_bellwethers=bellwethers != "0",
            force=force == "1",
        )
        return {"status": "success", **feed}
    except ValueError as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.post("/catalysts/collect")
def catalysts_collect(payload: Dict[str, Any]):
    """Trigger background Layer 2 (RSS/SEC/Mongo LLM extraction) and/or Layer 3 (Claude web sweep)."""
    from . import catalysts
    try:
        layer = str(payload.get("layer") or "l2").lower()
        days = int(payload.get("days") or 45)
        return {"status": "success", **catalysts.trigger_collection(layer=layer, days=days)}
    except ValueError as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.post("/catalysts/dismiss")
def catalysts_dismiss(payload: Dict[str, Any]):
    """Hide a noisy or already-digested catalyst event from timeline and guardrails."""
    from . import catalysts
    try:
        return {
            "status": "success",
            **catalysts.dismiss_catalyst(
                event_id=str(payload.get("event_id") or ""),
                event_sig=str(payload.get("event_sig") or ""),
                title=str(payload.get("title") or ""),
            ),
        }
    except ValueError as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)


@router.post("/catalysts/undismiss")
def catalysts_undismiss(payload: Dict[str, Any]):
    """Restore one or all previously dismissed catalyst events."""
    from . import catalysts
    try:
        return {
            "status": "success",
            **catalysts.undismiss_catalyst(
                event_id=str(payload.get("event_id") or ""),
                clear_all=bool(payload.get("clear_all")),
            ),
        }
    except ValueError as e:
        return _error(e, 400)
    except Exception as e:  # noqa: BLE001
        return _error(e, 500)

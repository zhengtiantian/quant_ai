"""Tests for F25 full upgrade suite & F26 lot_advisor panic sync."""

import json
import os
import sqlite3
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markets import api, daily_action, events, lot_advisor, optimizer, portfolio as pf, risk_budget, risk_rules


def _candles(n=100, start_px=100.0, step=0.002, vol=0.015, seed=42):
    rng = np.random.default_rng(seed)
    rets = rng.normal(step, vol, n)
    px = start_px * np.exp(np.cumsum(rets))
    out = []
    for i in range(n):
        d = f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}"
        c = float(px[i])
        out.append({"time": d, "open": round(c * 0.995, 2), "high": round(c * 1.01, 2), "low": round(c * 0.99, 2), "close": round(c, 2), "partial": False})
    return out


class F25UpgradesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "markets.db"
        pf.init_db(self.db)

    def tearDown(self):
        daily_action.invalidate_cache()
        self.tmp.cleanup()

    def test_all_holdings_default_and_week_reports_activation(self):
        st = {
            "holdings": [
                {"symbol": "INTC", "quantity": 100, "avg_cost": 40, "market_value": 5000.0, "quote": {"price": 50.0}},
                {"symbol": "STX", "quantity": 10, "avg_cost": 400, "market_value": 5000.0, "quote": {"price": 500.0}},
            ],
            "cash": 2000.0,
        }
        def fake_analyze(sym, path=None, state=None):
            return {
                "stats": {"atr14": 2.0 if sym == "INTC" else 30.0, "stabilized": True},
                "catalysts_7d": [{"title": f"{sym} earnings", "date": "2026-12-12", "impact": "high", "bucket": "direct", "category": "earnings", "days_away": 3}],
                "dip_guardrail": {"anchor_cost": 35.0},
            }
        with mock.patch.object(daily_action, "SYMBOLS", []), \
             mock.patch.object(events, "implied_move", return_value={"implied_move_pct": 10.0, "expiry": "2026-12-18"}):
            out = daily_action.compute(
                path=self.db,
                state=st,
                analyze=fake_analyze,
                plan_fn=lambda s, ex, path=None: None,
                market_fn=lambda path=None: None,
                drops_fn=lambda: {},
            )
        self.assertEqual(out["symbols"], ["INTC", "STX"])
        wr = out["portfolio"]["week_reports"]
        self.assertIsNotNone(wr)
        self.assertEqual(set(wr["symbols"]), {"INTC", "STX"})
        self.assertTrue(wr["over"])
        self.assertTrue(len(wr["trim_priority"]) >= 1)

    def test_market_panic_propagates_to_daily_action_and_lot_advisor(self):
        st = {
            "holdings": [{
                "symbol": "NVDA", "quantity": 10, "avg_cost": 100.0, "market_value": 950.0,
                "quote": {"price": 95.0},
                "buy_orders": [{"id": 1, "trade_date": "2026-10-01", "unit_cost": 100.0, "open_qty": 10.0, "status": "open"}],
            }],
            "totals": {"market_value": 950.0},
            "cash": 5000.0,
        }
        ex = risk_rules.exposure(st)
        panic_mkt = {"tighten_buys": True, "state": "fearful", "label": "fearful", "label_zh": "市场恐慌", "title": {"en": "Market panic", "zh": "市场恐慌"}, "n": 66, "up5": 67, "mean5": 0.86, "p10_5": -4.6}
        adv = {"stats": {"atr14": 2.0, "stabilized": True}, "catalysts_7d": [], "dip_guardrail": {"anchor_cost": 100.0}}
        res = daily_action.decide("NVDA", st["holdings"][0], ex, adv, market=panic_mkt)
        self.assertEqual(res["action"], "hold")
        self.assertFalse(res["buy_allowed"])
        self.assertTrue(any("市场恐慌" in b for b in res["blocks_zh"]))

        # F26 sync in lot_advisor: min_spacing_atr escalates to 3.0 and verdict is red
        bars = _candles(80, start_px=100.0)
        la = lot_advisor.analyze_symbol(
            "NVDA", proposed_buy_price=96.0, path=self.db, state=st,
            chart_fn=lambda s, r, p=None: {"candles": bars},
            catalysts_fn=lambda s: [],
            market=panic_mkt,
        )
        self.assertEqual(la["dip_guardrail"]["verdict"], "red")
        self.assertEqual(la["dip_guardrail"]["min_spacing_atr"], 3.0)
        self.assertTrue(la["dip_guardrail"]["market_panic"])

    def test_proxy_covariance_handles_ipo_short_history(self):
        long_nvda = _candles(90, seed=1)
        short_ipo = _candles(12, seed=2)   # < 40 bars (not in cluster -> SPY proxy)
        soxx = _candles(90, seed=3)
        spy = _candles(90, seed=4)
        # Also test a chip-cluster short ticker ("MU") -> SOXX proxy
        charts = {"NVDA": long_nvda, "ARMIPO": short_ipo, "MU": short_ipo, "SOXX": soxx, "SPY": spy}
        c_fn = lambda s, r, p=None: {"candles": charts[s]}

        dcov, proxies1 = risk_budget.ewma_cov_detail(["NVDA", "ARMIPO", "MU"], chart_fn=c_fn)
        self.assertIsNotNone(dcov)
        self.assertEqual(dcov.shape, (3, 3))
        self.assertEqual(proxies1, ["ARMIPO", "MU"])

        cov, proxies2 = optimizer.covariance_detail(["NVDA", "ARMIPO"], chart_fn=c_fn)
        self.assertIsNotNone(cov)
        self.assertEqual(cov.shape, (2, 2))
        self.assertEqual(proxies2, ["ARMIPO"])

    def test_cluster_trim_under_symbol_cap_and_earnings_truncation_and_suggested_lots(self):
        # SKHY is 26.3% (< 30% cap), INTC 30%, TSM 28.9% -> chips 85.3% (> 70% cap), each <= 30%
        holding = {
            "symbol": "SKHY", "quantity": 100, "avg_cost": 100.0, "market_value": 10000.0,
            "quote": {"price": 100.0},
            "buy_orders": [
                {"id": 11, "trade_date": "2026-09-01", "unit_cost": 80.0, "open_qty": 40.0, "status": "open"},
                {"id": 12, "trade_date": "2026-09-10", "unit_cost": 110.0, "open_qty": 60.0, "status": "open"},
            ],
        }
        st = {
            "holdings": [
                holding,
                {"symbol": "INTC", "quantity": 100, "avg_cost": 100, "market_value": 11400.0, "quote": {"price": 114.0}},
                {"symbol": "TSM", "quantity": 100, "avg_cost": 100, "market_value": 11000.0, "quote": {"price": 110.0}},
                {"symbol": "GOOGL", "quantity": 20, "avg_cost": 200, "market_value": 5600.0, "quote": {"price": 280.0}},
            ],
            "cash": 0.0,
        }
        ex = risk_rules.exposure(st)
        # Highest marginal risk on SKHY so cluster excess picks SKHY
        cov = np.diag([0.80, 0.20, 0.20, 0.15])
        plan = optimizer.plan(ex, {"SKHY": 100.0, "INTC": 114.0, "TSM": 110.0, "GOOGL": 280.0}, cov=cov, holdings_by_sym={"SKHY": holding})
        self.assertIn("exec_total_usd", plan)
        self.assertIn("SKHY", plan["sell"])
        self.assertEqual(plan["sell"]["SKHY"]["suggested_lots"][0]["buy_id"], 11)

        adv = {
            "stats": {"atr14": 4.0, "stabilized": True},
            "catalysts_7d": [{"title": "SKHY Q3", "date": "2026-12-15", "impact": "high", "bucket": "direct", "category": "earnings", "days_away": 5}],
            "dip_guardrail": {"anchor_cost": 80.0},
        }
        with mock.patch.object(events, "implied_move", return_value={"implied_move_pct": 6.0}):
            res = daily_action.decide("SKHY", holding, ex, adv, plan=plan)
        self.assertEqual(res["action"], "trim")
        self.assertTrue(res["evidence"].startswith("risk plan"))
        self.assertFalse(any("超出 0 股" in n["zh"] for n in res["notes"]))
        self.assertEqual(res["orders"][0]["valid_sessions"], 4)
        self.assertTrue(res["orders"][0]["cancel_before_report"])
        self.assertEqual(res["suggested_lots"][0]["buy_id"], 11)

    def test_events_implied_move_uses_sqlite_cache(self):
        fake_json = {
            "data": {"table": {"rows": [
                {"expirygroup": "Dec 18, 2026"},
                {"strike": "100", "c_Bid": "4.0", "c_Ask": "4.4", "p_Bid": "3.6", "p_Ask": "4.0"},
            ]}}
        }
        with mock.patch.object(pf, "_get_json", return_value=fake_json) as gj:
            m1 = events.implied_move("NVDA", date(2026, 12, 18), 100.0, path=self.db)
            m2 = events.implied_move("NVDA", date(2026, 12, 18), 100.0, path=self.db)
        self.assertEqual(gj.call_count, 1)
        self.assertEqual(m1["implied_move_pct"], m2["implied_move_pct"])

    def test_scorecard_evaluates_past_trim_and_earnings(self):
        bars = []
        # Create 20 sessions starting 2026-10-01
        for i in range(1, 22):
            hi = 112.0 if i == 3 else 102.0
            close = 94.0 if i == 2 else 101.0
            bars.append({"time": f"2026-10-{i:02d}", "open": 100.0, "high": hi, "low": 93.0, "close": close, "partial": False})

        conn = pf._conn(self.db)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS daily_actions (day TEXT, symbol TEXT, action TEXT, payload TEXT, created_at TEXT, PRIMARY KEY (day, symbol))")
            conn.execute("INSERT INTO daily_actions VALUES (?, ?, ?, ?, ?)", (
                "2026-10-01", "INTC", "trim",
                json.dumps({"price": 100.0, "orders": [{"limit": 110.0, "valid_sessions": 15}]}),
                "2026-10-01T10:00:00",
            ))
            conn.execute("INSERT INTO daily_actions VALUES (?, ?, ?, ?, ?)", (
                "2026-10-01", "MU", "earnings",
                json.dumps({"price": 100.0, "orders": [{"limit": 100.0, "shares": 5}]}),
                "2026-10-01T10:00:00",
            ))
            conn.commit()
        finally:
            conn.close()

        sc = daily_action.scorecard(path=self.db, chart_fn=lambda s, r, p=None: {"candles": bars})
        self.assertEqual(sc["total_logged"], 2)
        self.assertEqual(sc["scored"], 2)
        self.assertEqual(sc["by_action"]["trim"]["fill_rate_pct"], 100.0)
        self.assertAlmostEqual(sc["by_action"]["trim"]["mean_gain_vs_open_pct"], 10.0, places=1)
        self.assertAlmostEqual(sc["by_action"]["earnings"]["mean_drawdown_avoided_pct"], 6.0, places=1)

    def test_risk_settings_persistence_validation_and_api_routes(self):
        with self.assertRaises(ValueError):
            risk_rules.set_settings({"max_symbol_pct": 2.0}, path=self.db)
        saved = risk_rules.set_settings(
            {"max_symbol_pct": 25.0, "budget_pct": 4.0, "cluster_symbols": ["nvda", "mu"]},
            path=self.db,
        )
        self.assertEqual(saved["max_symbol_pct"], 25.0)
        self.assertEqual(saved["budget_pct"], 4.0)
        self.assertEqual(saved["cluster_symbols"], ["MU", "NVDA"])

        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        app.include_router(api.router)
        c = TestClient(app, client=("127.0.0.1", 50000))

        with mock.patch.object(pf, "DB_PATH", self.db), \
             mock.patch("markets.config.DB_PATH", self.db), \
             mock.patch.object(pf, "init_db", side_effect=lambda: None), \
             mock.patch.object(risk_rules, "DB_PATH", self.db), \
             mock.patch.object(daily_action, "DB_PATH", self.db), \
             mock.patch("markets.backup.schedule_backup"):
            r_get = c.get("/api/markets/portfolio/risk-settings")
            self.assertEqual(r_get.status_code, 200)
            self.assertEqual(r_get.json()["settings"]["max_symbol_pct"], 25.0)

            daily_action._cache.update(at=9999999999.0, out={"dummy": True})
            r_post = c.post("/api/markets/portfolio/risk-settings", json={"max_symbol_pct": 28.0})
            self.assertEqual(r_post.status_code, 200)
            self.assertEqual(r_post.json()["settings"]["max_symbol_pct"], 28.0)
            self.assertEqual(daily_action._cache["at"], 0.0)

            r_sc = c.get("/api/markets/portfolio/daily-action/scorecard")
            self.assertEqual(r_sc.status_code, 200)
            self.assertEqual(r_sc.json()["status"], "success")


if __name__ == "__main__":
    unittest.main()

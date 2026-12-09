"""Tests for F23 full optimization suite (backup, trade_time/split/cash-sync/lot-safety, Irish CGT, Revolut CSV, API)."""

import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markets import api, backup, cgt, portfolio as pf, revolut_import


class BackupHardeningTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = self.root / "markets.db"
        self.bak_dir = self.root / "gdrive"
        self.bak_dir.mkdir()
        self.bak = self.bak_dir / "markets.db"
        pf.init_db(self.db)
        pf.save_transaction({"trade_date": "2026-10-01", "symbol": "NVDA", "side": "buy", "price": 100, "quantity": 5}, self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_concurrent_backup_now_and_daily_pruning(self):
        daily_dir = self.bak_dir / "daily"
        daily_dir.mkdir()
        for day in range(1, 10):
            (daily_dir / f"markets_2026-11-0{day}.db").write_bytes(b"old")

        errors = []

        def worker():
            try:
                self.assertTrue(backup.backup_now(self.db, self.bak))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertTrue(self.bak.exists())
        daily_files = sorted(p.name for p in daily_dir.glob("markets_*.db"))
        self.assertEqual(len(daily_files), backup.KEEP_DAILY)
        st = backup.last_backup(self.bak)
        self.assertTrue(st["ok"])
        self.assertTrue(st["target_exists"])
        self.assertIsNone(st["error"])

    def test_quick_check_rejects_corrupted_source_or_missing_dir(self):
        missing_target = self.root / "unmounted" / "markets.db"
        ok = backup.backup_now(self.db, missing_target)
        self.assertFalse(ok)
        st = backup.last_backup(missing_target)
        self.assertFalse(st["ok"])
        self.assertIn("missing", st["error"].lower())

        bad_src = self.root / "bad.db"
        bad_src.write_text("not a sqlite database")
        with self.assertRaises(Exception):
            backup.backup_now(bad_src, self.bak)
        st2 = backup.last_backup(self.bak)
        self.assertFalse(st2["ok"])

    def test_flush_backup_executes_pending_timer(self):
        with mock.patch.object(backup, "DB_PATH", self.db), mock.patch.object(backup, "BACKUP_PATH", self.bak):
            backup.DELAY = 60.0
            try:
                backup.schedule_backup()
                self.assertTrue(backup.last_backup(self.bak)["pending"])
                backup.flush_backup()
                self.assertFalse(backup.last_backup(self.bak)["pending"])
                self.assertTrue(self.bak.exists())
            finally:
                backup.DELAY = 5.0


class LedgerUpgradeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "markets.db"
        pf.init_db(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_same_day_trade_time_ordering_allows_backfill_buy(self):
        pf.save_transaction({
            "trade_date": "2026-10-29", "trade_time": "14:00",
            "symbol": "INTC", "side": "buy", "price": 20, "quantity": 10,
        }, self.db)
        pf.save_transaction({
            "trade_date": "2026-10-29", "trade_time": "15:00",
            "symbol": "INTC", "side": "sell", "price": 25, "quantity": 5,
        }, self.db)
        # Backfill an earlier buy BEFORE the 15:00 sell on the same date:
        pf.save_transaction({
            "trade_date": "2026-10-29", "trade_time": "09:35",
            "symbol": "INTC", "side": "buy", "price": 18, "quantity": 5,
        }, self.db)

        conn = pf._conn(self.db)
        try:
            pos, probs = pf.compute_holdings(pf._transactions(conn))
        finally:
            conn.close()
        self.assertEqual(probs, [])
        # Earliest buy (09:35 @ $18) is consumed first by FIFO!
        self.assertAlmostEqual(pos["INTC"]["fifo_realized"], 5 * (25 - 18), places=4)
        self.assertAlmostEqual(pos["INTC"]["fifo_avg_cost"], 20.0, places=4)
        self.assertAlmostEqual(pos["INTC"]["avg_cost"], 19.333333, places=4)

    def test_forward_and_reverse_split_conservation(self):
        b1 = pf.save_transaction({"trade_date": "2026-01-10", "symbol": "NVDA", "side": "buy", "price": 1000, "quantity": 2}, self.db)
        b2 = pf.save_transaction({"trade_date": "2026-02-10", "symbol": "NVDA", "side": "buy", "price": 1200, "quantity": 1}, self.db)
        # Partial sell of 0.5 shares before split
        pf.save_transaction({
            "trade_date": "2026-03-01", "symbol": "NVDA", "side": "sell", "price": 1300, "quantity": 0.5,
            "lot_allocations": [{"buy_id": b1, "quantity": 0.5}],
        }, self.db)
        # 10:1 forward split
        pf.save_transaction({"trade_date": "2026-06-01", "symbol": "NVDA", "side": "split", "price": 10}, self.db)

        conn = pf._conn(self.db)
        try:
            pos, probs = pf.compute_holdings(pf._transactions(conn))
        finally:
            conn.close()
        self.assertEqual(probs, [])
        p = pos["NVDA"]
        # Held: (2 + 1 - 0.5) * 10 = 25 shares; avg_cost scaled 1/10 from 1066.6667 -> 106.6667
        self.assertAlmostEqual(p["quantity"], 25.0, places=6)
        self.assertAlmostEqual(p["avg_cost"], (3200.0 / 3.0) / 10.0, places=4)
        # FIFO remaining: 1.5*10=15 @ $100 + 1*10=10 @ $120 -> cost 2700 -> fifo_avg 108
        self.assertAlmostEqual(p["fifo_cost"], 2700.0, places=4)
        self.assertAlmostEqual(p["fifo_avg_cost"], 108.0, places=4)
        self.assertEqual(p["buy_orders"][0]["split_factor"], 10.0)
        self.assertAlmostEqual(p["buy_orders"][0]["open_qty"], 15.0, places=6)
        self.assertAlmostEqual(p["buy_orders"][0]["closed_qty"], 5.0, places=6)

        # Post-split buy & explicit close of remaining b1 post-split shares
        pf.save_transaction({"trade_date": "2026-06-15", "symbol": "NVDA", "side": "buy", "price": 110, "quantity": 5}, self.db)
        pf.save_transaction({
            "trade_date": "2026-07-01", "symbol": "NVDA", "side": "sell", "price": 125, "quantity": 15,
            "lot_allocations": [{"buy_id": b1, "quantity": 15}],
        }, self.db)
        # Close remaining 15 shares (10 @ 120 + 5 @ 110) and confirm full conservation across all 3 bases
        pf.save_transaction({"trade_date": "2026-08-01", "symbol": "NVDA", "side": "sell", "price": 130, "quantity": 15}, self.db)
        conn = pf._conn(self.db)
        try:
            pos2, probs2 = pf.compute_holdings(pf._transactions(conn))
        finally:
            conn.close()
        self.assertEqual(probs2, [])
        p2 = pos2["NVDA"]
        self.assertAlmostEqual(p2["quantity"], 0.0, places=8)
        self.assertAlmostEqual(p2["realized"], p2["fifo_realized"], places=4)
        self.assertAlmostEqual(p2["realized"], p2["swing_realized"], places=4)
        # Reverse split 1:5 check on a separate ticker
        pf.save_transaction({"trade_date": "2026-01-05", "symbol": "REV", "side": "buy", "price": 2, "quantity": 100}, self.db)
        pf.save_transaction({"trade_date": "2026-02-01", "symbol": "REV", "side": "split", "price": 0.2}, self.db)
        conn = pf._conn(self.db)
        try:
            pos3, probs3 = pf.compute_holdings(pf._transactions(conn))
        finally:
            conn.close()
        self.assertEqual(probs3, [])
        self.assertAlmostEqual(pos3["REV"]["quantity"], 20.0, places=6)
        self.assertAlmostEqual(pos3["REV"]["avg_cost"], 10.0, places=4)

    def test_sync_cash_and_request_id_replay(self):
        pf.set_cash(1000.0, self.db)
        # Buy 5 @ 100 + 2 fee = -502 -> 498 remaining
        pf.save_transaction({
            "trade_date": "2026-10-01", "symbol": "AAPL", "side": "buy", "price": 100, "quantity": 5, "fee": 2,
            "request_id": "req-buy-1", "sync_cash": True,
        }, self.db)
        self.assertAlmostEqual(pf.get_cash(self.db), 498.0, places=2)
        # Replay MUST NOT double-charge cash
        pf.save_transaction({
            "trade_date": "2026-10-01", "symbol": "AAPL", "side": "buy", "price": 100, "quantity": 5, "fee": 2,
            "request_id": "req-buy-1", "sync_cash": True,
        }, self.db)
        self.assertAlmostEqual(pf.get_cash(self.db), 498.0, places=2)
        # Dividend +20, Fee -5, Sell 2 @ 120 - 1 fee = +239 -> 498 + 20 - 5 + 239 = 752
        pf.save_transaction({"trade_date": "2026-10-05", "symbol": "AAPL", "side": "dividend", "price": 20, "sync_cash": True}, self.db)
        pf.save_transaction({"trade_date": "2026-10-06", "symbol": "AAPL", "side": "fee", "price": 5, "sync_cash": True}, self.db)
        sid = pf.save_transaction({"trade_date": "2026-10-10", "symbol": "AAPL", "side": "sell", "price": 120, "quantity": 2, "fee": 1, "sync_cash": True}, self.db)
        self.assertAlmostEqual(pf.get_cash(self.db), 752.0, places=2)
        # Edit sell quantity 2 -> 3 (+120 delta proceeds) -> 872
        pf.save_transaction({"id": sid, "trade_date": "2026-10-10", "symbol": "AAPL", "side": "sell", "price": 120, "quantity": 3, "fee": 1, "sync_cash": True}, self.db)
        self.assertAlmostEqual(pf.get_cash(self.db), 872.0, places=2)

    def test_lot_allocations_not_silently_wiped_on_main_edit(self):
        b1 = pf.save_transaction({"trade_date": "2026-09-01", "symbol": "TSM", "side": "buy", "price": 100, "quantity": 10}, self.db)
        s1 = pf.save_transaction({
            "trade_date": "2026-09-10", "symbol": "TSM", "side": "sell", "price": 120, "quantity": 6,
            "lot_allocations": [{"buy_id": b1, "quantity": 6}],
        }, self.db)
        # Shrinking quantity without providing lot_allocations raises instead of silently clearing
        with self.assertRaises(ValueError):
            pf.save_transaction({
                "id": s1, "trade_date": "2026-09-10", "symbol": "TSM", "side": "sell", "price": 120, "quantity": 4,
            }, self.db)
        # Editing price/note while keeping quantity intact preserves lot_allocations
        pf.save_transaction({
            "id": s1, "trade_date": "2026-09-10", "symbol": "TSM", "side": "sell", "price": 125, "quantity": 6, "note": "updated",
        }, self.db)
        conn = pf._conn(self.db)
        try:
            row = conn.execute("SELECT lot_allocations, price FROM transactions WHERE id=?", (s1,)).fetchone()
        finally:
            conn.close()
        self.assertIsNotNone(row["lot_allocations"])
        self.assertEqual(row["price"], 125.0)

    def test_get_state_totals_and_backup_status(self):
        pf.save_transaction({"trade_date": "2026-10-01", "symbol": "MU", "side": "buy", "price": 100, "quantity": 10, "fee": 5}, self.db)
        st = pf.get_state(cached_quotes=True, path=self.db)
        self.assertEqual(st["totals"]["unpriced_count"], 1)
        self.assertAlmostEqual(st["totals"]["total_cost_all"], 1005.0, places=2)
        self.assertAlmostEqual(st["totals"]["fees"], 5.0, places=2)
        self.assertIn("backup", st)


class IrishCgtTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "markets.db"
        pf.init_db(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_periods_exemption_fx_and_tax(self):
        # Buy 10 @ $100 (FX 0.90 -> €900); Sell 5 in Oct (+$100 USD flat price, but EUR weakened 0.90 -> 0.95 => FX gain €25 -> wait: cost €450, proceeds €475 => €25 gain? Wait let's use real gain)
        pf.save_transaction({"trade_date": "2026-01-15", "symbol": "NVDA", "side": "buy", "price": 100, "quantity": 10, "fx_rate_eur": 0.90}, self.db)
        # Initial period sale (Oct 10): sell 5 @ $300 (FX 0.90) -> cost €450, proceeds €1350, gain €900 (< €1270 exemption)
        pf.save_transaction({"trade_date": "2026-10-10", "symbol": "NVDA", "side": "sell", "price": 300, "quantity": 5, "fx_rate_eur": 0.90}, self.db)
        # Later period sale (Dec 10): sell 5 @ $300 (FX 0.90) -> gain €900; remaining exemption = 1270 - 900 = 370 -> taxable 530 -> tax 174.90
        pf.save_transaction({"trade_date": "2026-12-10", "symbol": "NVDA", "side": "sell", "price": 300, "quantity": 5, "fx_rate_eur": 0.90}, self.db)

        rep = cgt.cgt_report(year=2026, path=self.db, fetch_fx=False)
        self.assertTrue(rep["fx_complete"])
        self.assertAlmostEqual(rep["initial_period"]["net_gain_eur"], 900.0, places=2)
        self.assertAlmostEqual(rep["initial_period"]["exemption_eur"], 900.0, places=2)
        self.assertAlmostEqual(rep["initial_period"]["estimated_tax_eur"], 0.0, places=2)
        self.assertAlmostEqual(rep["later_period"]["net_gain_eur"], 900.0, places=2)
        self.assertAlmostEqual(rep["later_period"]["exemption_eur"], 370.0, places=2)
        self.assertAlmostEqual(rep["later_period"]["taxable_gain_eur"], 530.0, places=2)
        self.assertAlmostEqual(rep["later_period"]["estimated_tax_eur"], round(530.0 * 0.33, 2), places=2)
        self.assertAlmostEqual(rep["full_year"]["estimated_tax_eur"], round(530.0 * 0.33, 2), places=2)

        csv_out = cgt.render_cgt_csv(rep)
        self.assertIn("NVDA", csv_out)
        self.assertIn("174.90", csv_out)

    def test_bed_and_breakfast_28_day_rule(self):
        # Buy 10 INTC @ 30; Sell 10 @ 20 (loss €100 if fx=1); Buy back 6 within 10 days -> 60% loss restricted!
        pf.save_transaction({"trade_date": "2026-03-01", "symbol": "INTC", "side": "buy", "price": 30, "quantity": 10, "fx_rate_eur": 1.0}, self.db)
        pf.save_transaction({"trade_date": "2026-04-01", "symbol": "INTC", "side": "sell", "price": 20, "quantity": 10, "fx_rate_eur": 1.0}, self.db)
        pf.save_transaction({"trade_date": "2026-04-11", "symbol": "INTC", "side": "buy", "price": 21, "quantity": 6, "fx_rate_eur": 1.0}, self.db)
        # Repurchase at day 30 (> 28 days) on another ticker should NOT restrict
        pf.save_transaction({"trade_date": "2026-03-01", "symbol": "AMD", "side": "buy", "price": 50, "quantity": 4, "fx_rate_eur": 1.0}, self.db)
        pf.save_transaction({"trade_date": "2026-04-01", "symbol": "AMD", "side": "sell", "price": 40, "quantity": 4, "fx_rate_eur": 1.0}, self.db)
        pf.save_transaction({"trade_date": "2026-05-01", "symbol": "AMD", "side": "buy", "price": 41, "quantity": 4, "fx_rate_eur": 1.0}, self.db)

        rep = cgt.cgt_report(year=2026, path=self.db, fetch_fx=False)
        self.assertEqual(len(rep["bed_and_breakfast_warnings"]), 1)
        w = rep["bed_and_breakfast_warnings"][0]
        self.assertEqual(w["symbol"], "INTC")
        self.assertAlmostEqual(w["restricted_loss_eur"], 60.0, places=2)
        # INTC allowable loss = 40, AMD allowable loss = 40 -> total allowable = 80, restricted = 60
        self.assertAlmostEqual(rep["full_year"]["restricted_losses_eur"], 60.0, places=2)
        self.assertAlmostEqual(rep["full_year"]["allowable_losses_eur"], 80.0, places=2)

    def test_fx_fetcher_caches_and_fills_weekends(self):
        fake_payload = {"rates": {"2026-10-09": {"EUR": 0.9123}}}
        calls = []

        def fake_fetch(url):
            calls.append(url)
            return fake_payload

        # 2026-10-10 is Saturday -> carries forward Friday 2026-10-09
        rates = cgt.fetch_usd_to_eur_rates(["2026-10-09", "2026-10-10"], path=self.db, fetcher=fake_fetch)
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(rates["2026-10-09"], 0.9123, places=4)
        self.assertAlmostEqual(rates["2026-10-10"], 0.9123, places=4)
        # Second call hits SQLite cache without fetching
        rates2 = cgt.fetch_usd_to_eur_rates(["2026-10-10"], path=self.db, fetcher=fake_fetch)
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(rates2["2026-10-10"], 0.9123, places=4)


class RevolutImportTest(unittest.TestCase):
    SAMPLE_CSV = """Date,Ticker,Type,Quantity,Price per share,Total Amount,Currency,FX Rate
2026-10-01T14:00:00Z,,CASH TOP-UP,,,$1000.00,USD,1.08
2026-10-02T14:30:00Z,NVDA,BUY - MARKET,5,$100.00,$501.00,USD,1.10
2026-10-02T15:10:00Z,NVDA,SELL - LIMIT,2,$120.00,$239.00,USD,1.10
2026-10-05T09:00:00Z,NVDA,DIVIDEND,,,$4.50,USD,1.10
"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "markets.db"
        pf.init_db(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_preview_commit_and_idempotent_dedup(self):
        pf.set_cash(2000.0, self.db)
        prev = revolut_import.preview_revolut_import(self.SAMPLE_CSV, path=self.db, invert_fx=True)
        self.assertEqual(prev["errors"], [])
        self.assertEqual(prev["validation_problems"], [])
        self.assertEqual(len(prev["to_import"]), 3)
        self.assertEqual(len(prev["ignored"]), 1)
        # Check implied fee and inverted FX rate (1 / 1.10 = 0.909091)
        buy_row = prev["to_import"][0]
        self.assertAlmostEqual(buy_row["fee"], 1.0, places=4)
        self.assertAlmostEqual(buy_row["fx_rate_eur"], round(1.0 / 1.10, 6), places=6)

        res = revolut_import.commit_revolut_import(self.SAMPLE_CSV, path=self.db, invert_fx=True, sync_cash=True)
        self.assertEqual(res["imported"], 3)
        # Cash delta: -501 + 239 + 4.50 = -257.50 -> 1742.50
        self.assertAlmostEqual(pf.get_cash(self.db), 1742.50, places=2)

        # Re-previewing / committing same CSV skips all 3 as duplicates!
        prev2 = revolut_import.preview_revolut_import(self.SAMPLE_CSV, path=self.db, invert_fx=True)
        self.assertEqual(len(prev2["to_import"]), 0)
        self.assertEqual(len(prev2["duplicates"]), 3)

    def test_oversell_rolls_back_atomically(self):
        bad_csv = """Date,Ticker,Type,Quantity,Price per share,Total Amount,Currency,FX Rate
2026-10-02T14:30:00Z,MU,BUY - MARKET,2,$100.00,$200.00,USD,1.10
2026-10-03T15:00:00Z,MU,SELL - MARKET,5,$110.00,$550.00,USD,1.10
"""
        with self.assertRaises(ValueError):
            revolut_import.commit_revolut_import(bad_csv, path=self.db)
        conn = pf._conn(self.db)
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0], 0)
        finally:
            conn.close()


class F23ApiRoutesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "markets.db"
        self.bak_dir = Path(self.tmp.name) / "bak"
        self.bak_dir.mkdir()
        self.bak = self.bak_dir / "markets.db"
        pf.init_db(self.db)
        pf.save_transaction({"trade_date": "2026-05-01", "symbol": "TSM", "side": "buy", "price": 150, "quantity": 4, "fx_rate_eur": 0.9}, self.db)
        pf.save_transaction({"trade_date": "2026-06-01", "symbol": "TSM", "side": "sell", "price": 180, "quantity": 2, "fx_rate_eur": 0.9}, self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def _client(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        app = FastAPI()
        app.include_router(api.router)
        return TestClient(app, client=("127.0.0.1", 50000))

    def test_cgt_csv_backup_and_revolut_routes(self):
        c = self._client()
        with mock.patch.object(pf, "DB_PATH", self.db), \
             mock.patch("markets.config.DB_PATH", self.db), \
             mock.patch.object(backup, "DB_PATH", self.db), \
             mock.patch.object(backup, "BACKUP_PATH", self.bak), \
             mock.patch.object(pf, "init_db", side_effect=lambda: None), \
             mock.patch.object(pf, "get_state", return_value={"transactions": pf._transactions(pf._conn(self.db)), "holdings": [], "closed": [], "watchlist": [], "totals": {}, "problems": [], "backup": {"ok": True}}):
            r_cgt = c.get("/api/markets/portfolio/cgt?year=2026&fetch_fx=0")
            self.assertEqual(r_cgt.status_code, 200)
            self.assertAlmostEqual(r_cgt.json()["full_year"]["net_gain_eur"], 54.0, places=2)

            with mock.patch.object(cgt, "cgt_report", return_value=cgt.cgt_report(year=2026, path=self.db, fetch_fx=False)):
                r_csv = c.get("/api/markets/portfolio/cgt/export?year=2026")
                self.assertEqual(r_csv.status_code, 200)
                self.assertIn("text/csv", r_csv.headers["content-type"])
                self.assertIn("TSM", r_csv.text)

            r_tx_csv = c.get("/api/markets/portfolio/tx/export")
            self.assertEqual(r_tx_csv.status_code, 200)
            self.assertIn("TSM", r_tx_csv.text)

            r_bak = c.post("/api/markets/portfolio/backup/now", json={})
            self.assertEqual(r_bak.status_code, 200)
            self.assertTrue(r_bak.json()["ok"])
            self.assertTrue(self.bak.exists())


if __name__ == "__main__":
    unittest.main()

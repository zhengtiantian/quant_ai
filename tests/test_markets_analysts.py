"""Analysts' ratings and price targets per stock (markets/analysts.py); no network, no news store."""

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markets import analysts as a  # noqa: E402


def _at(days_ago: float) -> str:
    return (datetime.utcnow() - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%S")


def _action(firm, days_ago, action="main", frm=None, to="Buy", pt=None, prior=None, pt_action=None):
    return {"firm": firm, "graded_at": _at(days_ago), "action": action, "from_grade": frm, "to_grade": to,
            "pt_action": pt_action, "pt_current": pt, "pt_prior": prior}


SUMMARY = {"target_mean": 320.0, "target_median": 315.0, "target_high": 500.0, "target_low": 180.0, "price": 175.0,
           "buy": 50, "hold": 5, "sell": 1, "analysts": 56}


class WordsTest(unittest.TestCase):
    def test_bucket(self):
        for g, b in [("Overweight", "Buy"), ("Outperform", "Buy"), ("Strong Buy", "Buy"), ("Equal-Weight", "Hold"),
                     ("Market Perform", "Hold"), ("Neutral", "Hold"), ("Underweight", "Sell"), ("Reduce", "Sell"),
                     ("", None), (None, None), ("Speculative", None)]:
            self.assertEqual(a.bucket(g), b, g)

    def test_describe_and_direction(self):
        r = _action("Baird", 0, "down", "Outperform", "Neutral", 200, 500, "Lowers")
        self.assertEqual(a.describe(r), "Downgraded to Neutral from Outperform; cut target to $200 from $500")
        self.assertEqual(a.direction(r), -1)
        r = _action("Mizuho", 0, "main", "Outperform", "Outperform", 315, 300, "Raises")
        self.assertEqual(a.describe(r), "Kept Outperform; raised target to $315 from $300")
        self.assertEqual(a.direction(r), 1)
        r = _action("Piper Sandler", 0, "init", None, "Overweight", 300, None, "Announces")
        self.assertEqual(a.describe(r), "Started coverage at Overweight; target $300")
        self.assertEqual(a.direction(r), 1)
        self.assertEqual(a.direction(_action("Seaport", 0, "init", None, "Sell", 100)), -1)
        self.assertEqual(a.direction(_action("X", 0, "init", None, "Neutral", 150)), 0)
        # an upgrade with a lower target counts as an upgrade
        self.assertEqual(a.direction(_action("X", 0, "up", "Hold", "Buy", 90, 100)), 1)
        self.assertEqual(a.pt_change_pct(_action("GS", 0, "down", "Buy", "Neutral", 700, 900)), -22.2)
        self.assertTrue(a.is_tier1("Goldman Sachs"))
        self.assertFalse(a.is_tier1("Small Boutique"))

    def test_small_targets_keep_cents(self):
        self.assertEqual(a.describe(_action("X", 0, "main", "Buy", "Buy", 12.5, 11.0)), "Kept Buy; raised target to $12.50 from $11.00")


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "m.db"

    def tearDown(self):
        self.tmp.cleanup()

    def test_refetch_never_duplicates_and_newest_per_firm_wins(self):
        data = {"actions": [_action("JP Morgan", 30, pt=300, prior=290), _action("Baird", 3, "main", pt=500, prior=480)],
                "summary": SUMMARY}
        self.assertEqual(a.store("NVDA", data, self.db), 2)
        self.assertEqual(a.store("NVDA", data, self.db), 0)
        # the same firm spelt another way, later: it replaces what is shown for that firm
        data["actions"].append(_action("JPMorgan", 1, "down", "Overweight", "Neutral", 250, 300))
        data["actions"].append(_action("Baird", 0.5, "down", "Outperform", "Neutral", 200, 500))
        self.assertEqual(a.store("NVDA", data, self.db), 2)
        firms = {f["firm"]: f for f in a.detail("NVDA", self.db)["firms"]}
        self.assertEqual(set(firms), {"JPMorgan", "Baird"})
        self.assertEqual(firms["Baird"]["target"], 200)
        self.assertEqual(firms["Baird"]["rating_bucket"], "Hold")
        self.assertEqual(firms["JPMorgan"]["direction"], -1)

    def test_stale_firms_go_last(self):
        a.store("AAPL", {"actions": [_action("Old Firm", 900, pt=100), _action("New Firm", 10, pt=200)], "summary": SUMMARY}, self.db)
        firms = a.detail("AAPL", self.db)["firms"]
        self.assertEqual([f["firm"] for f in firms], ["New Firm", "Old Firm"])
        self.assertTrue(firms[1]["stale"])

    def test_summary_flags_a_recent_change(self):
        a.store("NVDA", {"actions": [_action("Baird", 1, "down", "Outperform", "Neutral", 200, 500),
                                     _action("Mizuho", 20, "main", "Buy", "Buy", 315, 300)], "summary": SUMMARY}, self.db)
        a.store("AAPL", {"actions": [_action("Barclays", 20, "main", "Buy", "Buy", 300, 290)], "summary": SUMMARY}, self.db)
        s = a.summaries(["NVDA", "AAPL", "MSFT"], self.db)
        self.assertNotIn("MSFT", s)                                   # never fetched: no entry
        self.assertEqual(s["NVDA"]["latest"]["firm"], "Baird")
        self.assertEqual(s["NVDA"]["latest"]["direction"], -1)
        self.assertEqual((s["NVDA"]["up_30d"], s["NVDA"]["down_30d"]), (1, 1))
        self.assertIsNone(s["AAPL"]["latest"])                       # 20 days old: not flagged
        self.assertEqual(s["NVDA"]["target_mean"], 320.0)

    def test_top_alert_not_masked_by_newer_neutral_and_dedup_30d(self):
        # Simulate STX: Goldman Sachs downgraded 4 days ago, Morgan Stanley tweaked target down -6.5% 1 day ago
        a.store("STX", {"actions": [
            _action("Morgan Stanley", 1, "main", "Overweight", "Overweight", 1073, 1148),
            _action("Goldman Sachs", 4, "down", "Buy", "Neutral", 700, 900),
            # Same firm acts twice within 30d + tiny <2% tweak on Evercore
            _action("Goldman Sachs", 15, "main", "Buy", "Buy", 900, 880),
            _action("Evercore ISI Group", 10, "main", "Buy", "Buy", 100, 99),
        ], "summary": SUMMARY}, self.db)
        # Simulate NVDA: UBS slashed PT -22.7% 2 days ago, Canaccord initiated Buy today
        a.store("NVDA", {"actions": [
            _action("Canaccord Genuity", 0.2, "init", None, "Buy", 180, None),
            _action("UBS", 2, "main", "Buy", "Buy", 170, 220),
        ], "summary": SUMMARY}, self.db)

        s = a.summaries(["STX", "NVDA"], self.db)
        self.assertEqual(s["STX"]["latest"]["firm"], "Morgan Stanley")
        self.assertEqual(s["STX"]["top_alert"]["firm"], "Goldman Sachs")
        self.assertTrue(s["STX"]["top_alert"]["tier1"])
        self.assertEqual(s["STX"]["downgrades_30d"], 1)
        # Deduplicated by firm (3 distinct firms), Evercore +1.0% filtered out as <2% noise -> 0 up, 2 down
        self.assertEqual((s["STX"]["up_30d"], s["STX"]["down_30d"]), (0, 2))
        self.assertEqual(s["STX"]["tier1_down_7d"], 1)

        self.assertEqual(s["NVDA"]["latest"]["firm"], "Canaccord Genuity")
        self.assertEqual(s["NVDA"]["top_alert"]["firm"], "UBS")
        self.assertEqual(s["NVDA"]["top_alert"]["direction"], -1)
        self.assertEqual(s["NVDA"]["recent_7d"][0]["firm"], "UBS")

    def test_recent_alerts_and_caution_buy(self):
        a.store("STX", {"actions": [_action("Goldman Sachs", 2, "down", "Buy", "Neutral", 700, 900)], "summary": SUMMARY}, self.db)
        a.store("INTC", {"actions": [_action("UBS", 2, "main", "Neutral", "Neutral", 50, 60)], "summary": SUMMARY}, self.db)
        a.store("TSM", {"actions": [
            _action("UBS", 2, "main", "Buy", "Buy", 200, 250),
            _action("Citigroup", 2, "main", "Buy", "Buy", 210, 260),
        ], "summary": SUMMARY}, self.db)
        alerts = a.recent_alerts(["STX", "INTC", "TSM"], self.db)
        self.assertIn("STX", alerts)
        self.assertTrue(alerts["STX"]["caution_buy"])
        self.assertIn("Goldman Sachs", alerts["STX"]["summary_en"])
        self.assertIn("Goldman Sachs", alerts["STX"]["summary_zh"])
        # Only 1 Tier-1 PT cut (no downgrade): highlighted in notes, does not force caution_buy alone
        self.assertIn("INTC", alerts)
        self.assertFalse(alerts["INTC"]["caution_buy"])
        # >=2 Tier-1 deep PT cuts trigger caution_buy
        self.assertTrue(alerts["TSM"]["caution_buy"])

    def test_drift_30d_and_detail_history(self):
        a.store("NVDA", {"actions": [
            _action("Morgan Stanley", 2, "main", "Overweight", "Overweight", 260, 280),
            _action("Morgan Stanley", 45, "main", "Overweight", "Overweight", 280, 250),
            _action("Morgan Stanley", 90, "up", "Equal-Weight", "Overweight", 250, 200),
        ], "summary": SUMMARY}, self.db)
        conn = a._conn(self.db, immediate=True)
        try:
            old_day = (datetime.utcnow() - timedelta(days=20)).strftime("%Y-%m-%d")
            conn.execute(
                "INSERT INTO analyst_summary_history(symbol, day, target_mean, target_median, buy, hold, sell, analysts, fetched_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("NVDA", old_day, 250.0, 240.0, 40, 10, 6, 56, 1000.0),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()

        det = a.detail("NVDA", self.db)
        ms = det["firms"][0]
        self.assertTrue(ms["tier1"])
        self.assertEqual(ms["history_count"], 2)
        self.assertEqual(len(ms["history"]), 2)
        drift = det["summary"]["drift_30d"]
        self.assertIsNotNone(drift)
        self.assertEqual(drift["target_mean_chg_pct"], 28.0)   # 250 -> 320
        self.assertGreater(drift["buy_pct_chg"], 0)

    def test_rate_limit_pauses_the_pass(self):
        with mock.patch.object(a, "fetch", side_effect=a.RateLimited("429")), \
             mock.patch.object(a, "followed_symbols", return_value=["NVDA", "AAPL"]), mock.patch.object(a.time, "sleep"):
            a._paused_until["t"] = 0
            done = a.run_due(self.db)
        self.assertEqual([d["status"] for d in done], ["rate_limited"])
        self.assertGreater(a._paused_until["t"], 0)
        a._paused_until["t"] = 0


class NewsMatchTest(unittest.TestCase):
    def test_firm_patterns(self):
        cases = [("JP Morgan", "JPMorgan cuts Nvidia price target to $250", True),
                 ("JP Morgan", "J.P. Morgan downgrades Apple to Neutral", True),
                 ("Bank of America", "BofA raises Microsoft price target", True),
                 ("Argus Research", "Argus upgrades Apple to Buy", True),
                 ("RBC Capital", "RBC Capital Reiterates Outperform on NVIDIA", True),
                 ("Bernstein", "Bernstein’s Mark Li Raised His Taiwan Semiconductor Target to $600", True),
                 ("Susquehanna", "Susquehanna’s $600 Target Says TSMC’s Selloff Went Too Far", True),
                 ("Goldman Sachs", "Goldman's analyst cuts Seagate target", True),
                 ("UBS", "Microsoft subsidiary wins contract", False)]
        for firm, title, hit in cases:
            pat = a._firm_pattern(firm)
            found = bool(pat.search(a._normal_title(title)) and a._RATING_WORDS.search(title))
            self.assertEqual(found, hit, (firm, title))

    def test_match_news_window_and_target_priority(self):
        graded = (datetime.utcnow() - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%S")
        d0 = datetime.fromisoformat(graded)
        docs = [
            {"title": "Bernstein Remains Bullish On TSMC", "url": "https://a", "date": (d0 + timedelta(days=1)).strftime("%Y%m%d"), "source": "TipRanks"},
            {"title": "Bernstein’s Mark Li Raised His TSMC Target to $600", "url": "https://b", "date": (d0 + timedelta(days=8)).strftime("%Y%m%d"), "source": "Insider Monkey"},
        ]
        hit = a._match_news_from_docs("Bernstein", graded, docs, pt_current=600.0)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["url"], "https://b")


class ScheduleTest(unittest.TestCase):
    def test_interval(self):
        d = ZoneInfo("Europe/Dublin")
        self.assertEqual(a.interval(datetime(2026, 11, 11, 12, 0, tzinfo=d)), 1800)    # Wednesday, before the US open
        self.assertEqual(a.interval(datetime(2026, 11, 11, 18, 0, tzinfo=d)), 3600)
        self.assertEqual(a.interval(datetime(2026, 11, 11, 2, 0, tzinfo=d)), 6 * 3600)
        self.assertEqual(a.interval(datetime(2026, 11, 14, 12, 0, tzinfo=d)), 6 * 3600)  # Saturday


if __name__ == "__main__":
    unittest.main()

"""Today's volume across pre-market, the regular session and after hours (markets/session_volume.py), 2026-12-04."""
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markets import session_volume as sv  # noqa: E402

DAY = "2026-12-04"


def row(last_time="2026-12-03", volume="236,606,428", ext_type="PRE_MKT", ext_time=DAY + "T06:45:18.280-0500",
        ext_volume="6,910,051"):
    return {"symbol": "NVDA", "last_time": last_time, "volume": volume,
            "ExtendedMktQuote": {"type": ext_type, "last_time": ext_time, "volume": ext_volume}}


class ParseTests(unittest.TestCase):
    def test_pre_market_leaves_out_yesterdays_regular_volume(self):
        self.assertEqual(sv.parse(row(), DAY), {"pre": 6910051.0, "regular": None, "post": None})

    def test_regular_session(self):
        r = row(last_time=DAY + "T11:00:00.000-0500", volume="50,000,000")
        self.assertEqual(sv.parse(r, DAY), {"pre": 6910051.0, "regular": 50e6, "post": None})

    def test_after_hours(self):
        r = row(last_time=DAY + "T16:00:00.000-0500", volume="200,000,000", ext_type="POST_MKT",
                ext_time=DAY + "T17:30:00.000-0500", ext_volume="3,000,000")
        self.assertEqual(sv.parse(r, DAY), {"pre": None, "regular": 200e6, "post": 3e6})

    def test_before_the_first_pre_market_trade(self):
        r = row(ext_type="POST_MKT", ext_time="2026-12-03T19:59:00.000-0500", ext_volume="9,000,000")
        self.assertEqual(sv.parse(r, DAY), {"pre": None, "regular": None, "post": None})


class MergeTests(unittest.TestCase):
    def test_parts_add_up_and_pre_market_is_kept(self):
        st = sv.merge({}, DAY, {"NVDA": {"pre": 5e6, "regular": None, "post": None}}, 1.0)
        st = sv.merge(st, DAY, {"NVDA": {"pre": 7e6, "regular": None, "post": None}}, 2.0)
        # the regular session: CNBC no longer reports the pre-market part, the stored one stays
        st = sv.merge(st, DAY, {"NVDA": {"pre": None, "regular": 100e6, "post": None}}, 3.0)
        st = sv.merge(st, DAY, {"NVDA": {"pre": None, "regular": 200e6, "post": 4e6}}, 4.0)
        rec = st["symbols"]["NVDA"]
        self.assertEqual((rec["pre"], rec["regular"], rec["post"]), (7e6, 200e6, 4e6))
        self.assertEqual(rec["total"], 211e6)

    def test_a_part_never_goes_down(self):
        st = sv.merge({}, DAY, {"NVDA": {"pre": 7e6, "regular": None, "post": None}}, 1.0)
        st = sv.merge(st, DAY, {"NVDA": {"pre": 6e6, "regular": None, "post": None}}, 2.0)
        self.assertEqual(st["symbols"]["NVDA"]["pre"], 7e6)

    def test_a_new_day_starts_from_zero(self):
        st = sv.merge({}, "2026-12-03", {"NVDA": {"pre": 7e6, "regular": 200e6, "post": 4e6}}, 1.0)
        st["final"] = True
        st = sv.merge(st, DAY, {"NVDA": {"pre": None, "regular": None, "post": None}}, 2.0)
        self.assertEqual(st["day"], DAY)
        self.assertNotIn("final", st)
        self.assertEqual(st["symbols"]["NVDA"]["total"], 0.0)


class DueTests(unittest.TestCase):
    def test_live_during_sessions_then_one_final_pass(self):
        self.assertEqual(sv.due({}, "pre", DAY), "live")
        self.assertEqual(sv.due({"day": DAY}, "post", DAY), "live")
        self.assertEqual(sv.due({"day": DAY}, "closed", DAY), "final")
        self.assertIsNone(sv.due({"day": DAY, "final": True}, "closed", DAY))
        self.assertIsNone(sv.due({"day": "2026-12-03"}, "closed", DAY))   # a day it never ran


class PollTests(unittest.TestCase):
    def test_poll_saves_the_day(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sv.pf, "trading_day", return_value=date(2026, 12, 4)):
            path = Path(tmp) / "sv.json"
            sv.poll(["NVDA", "INTC"], fetch=lambda syms: {"NVDA": row()}, path=path)
            st = sv.load(path)
            self.assertEqual(st["day"], DAY)
            self.assertEqual(st["symbols"]["NVDA"]["total"], 6910051.0)
            self.assertNotIn("INTC", st["symbols"])                       # not in CNBC's answer
            sv.poll(["NVDA"], fetch=lambda syms: {"NVDA": row()}, path=path, final=True)
            self.assertTrue(sv.load(path)["final"])


if __name__ == "__main__":
    unittest.main()

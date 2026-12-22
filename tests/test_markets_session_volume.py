"""Today's volume across the overnight session (2026-12-06), pre-market, the regular session and after hours
(markets/session_volume.py), 2026-12-04."""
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
        self.assertEqual(sv.parse(row(), DAY), {"overnight": None, "pre": 6910051.0, "regular": None, "post": None})

    def test_regular_session(self):
        r = row(last_time=DAY + "T11:00:00.000-0500", volume="50,000,000")
        self.assertEqual(sv.parse(r, DAY), {"overnight": None, "pre": 6910051.0, "regular": 50e6, "post": None})

    def test_after_hours(self):
        r = row(last_time=DAY + "T16:00:00.000-0500", volume="200,000,000", ext_type="POST_MKT",
                ext_time=DAY + "T17:30:00.000-0500", ext_volume="3,000,000")
        self.assertEqual(sv.parse(r, DAY), {"overnight": None, "pre": None, "regular": 200e6, "post": 3e6})

    def test_before_the_first_pre_market_trade(self):
        r = row(ext_type="POST_MKT", ext_time="2026-12-03T19:59:00.000-0500", ext_volume="9,000,000")
        self.assertEqual(sv.parse(r, DAY), {"overnight": None, "pre": None, "regular": None, "post": None})


MON = "2026-12-07"


class OvernightParseTests(unittest.TestCase):
    """Monday 2026-12-07's overnight session opens Sunday 21:00 ET."""

    def test_a_trade_since_sunday_21_00_is_the_nights_volume(self):
        for kind in ("PRE_MKT", "OVERNIGHT", "POST_MKT"):        # whatever CNBC ends up calling it
            r = row(last_time="2026-12-04T16:00:00.000-0500", ext_type=kind,
                    ext_time="2026-12-06T21:40:00.000-0500", ext_volume="120,000")
            self.assertEqual(sv.parse(r, MON, "overnight"), {"overnight": 120e3, "pre": None, "regular": None, "post": None})

    def test_fridays_after_hours_is_not_the_night(self):
        r = row(last_time="2026-12-04T16:00:00.000-0500", ext_type="POST_MKT",
                ext_time="2026-12-04T19:59:00.000-0500", ext_volume="9,000,000")
        self.assertEqual(sv.parse(r, MON, "overnight")["overnight"], None)

    def test_a_bare_date_from_before_the_opening_evening_is_not_the_night(self):
        # the reply of 2026-12-06 afternoon: Friday's pre-market quote dated Saturday, no time of day
        r = row(last_time="2026-12-04", ext_type="PRE_MKT", ext_time="2026-12-05", ext_volume="939,198")
        self.assertEqual(sv.parse(r, MON, "overnight")["overnight"], None)

    def test_a_bare_date_on_a_weekday_evening(self):
        # Monday night (Tuesday's session): Monday's after-hours close is not the night, another type is
        post = row(last_time="2026-12-07", ext_type="POST_MKT", ext_time="2026-12-07", ext_volume="9,000,000")
        night = row(last_time="2026-12-07", ext_type="PRE_MKT", ext_time="2026-12-07", ext_volume="50,000")
        self.assertIsNone(sv.parse(post, "2026-12-08", "overnight")["overnight"])
        self.assertEqual(sv.parse(night, "2026-12-08", "overnight")["overnight"], 50e3)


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

    def test_the_night_counts_toward_the_day(self):
        st = sv.merge({}, MON, {"NVDA": {"overnight": 2e6, "pre": None, "regular": None, "post": None}}, 1.0)
        st = sv.merge(st, MON, {"NVDA": {"overnight": None, "pre": 5e6, "regular": None, "post": None}}, 2.0)
        rec = st["symbols"]["NVDA"]
        self.assertEqual((rec["overnight"], rec["pre"], rec["total"]), (2e6, 5e6, 7e6))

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
        self.assertEqual(sv.due({}, "overnight", DAY), "live")
        self.assertEqual(sv.due({"day": DAY}, "post", DAY), "live")
        self.assertEqual(sv.due({"day": DAY}, "closed", DAY), "final")
        self.assertIsNone(sv.due({"day": DAY, "final": True}, "closed", DAY))
        self.assertIsNone(sv.due({"day": "2026-12-03"}, "closed", DAY))   # a day it never ran


class PollTests(unittest.TestCase):
    def test_poll_saves_the_day(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sv.pf, "trading_day", return_value=date(2026, 12, 4)), \
                mock.patch.object(sv.pf, "session_now", return_value="pre"):
            path = Path(tmp) / "sv.json"
            sv.poll(["NVDA", "INTC"], fetch=lambda syms: {"NVDA": row()}, path=path)
            st = sv.load(path)
            self.assertEqual(st["day"], DAY)
            self.assertEqual(st["symbols"]["NVDA"]["total"], 6910051.0)
            self.assertNotIn("INTC", st["symbols"])                       # not in CNBC's answer
            sv.poll(["NVDA"], fetch=lambda syms: {"NVDA": row()}, path=path, final=True)
            self.assertTrue(sv.load(path)["final"])



def et(day, hm, sec=0):
    """ET wall-clock time encoded as UTC epoch seconds, like the chart bars."""
    from datetime import datetime, timezone
    h, m = divmod(hm, 100)
    return int(datetime(day.year, day.month, day.day, h, m, sec, tzinfo=timezone.utc).timestamp())


class SeriesTests(unittest.TestCase):
    """2026-12-21: every poll outside the regular session is kept per minute, so the chart can draw real
    extended-hours volume (CNBC's after-hours minute bars carry junk prints)."""
    D = date(2026, 12, 21)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write(self, lines):
        import json
        with (self.dir / f"{self.D.isoformat()}.jsonl").open("a") as f:
            for t, session, v in lines:
                f.write(json.dumps({"et": t, "session": session, "v": v}) + "\n")

    def test_record_keeps_the_sessions_figure_and_0_for_a_stock_with_none_yet(self):
        parsed = {"NVDA": {"overnight": None, "pre": None, "regular": 5e7, "post": 3e6},
                  "ABC": {"overnight": None, "pre": None, "regular": 4e7, "post": None}}
        sv.record(parsed, "2026-12-21", "post", 1_800_000_000, self.dir)
        sv.record(parsed, "2026-12-21", "regular", 1_800_000_060, self.dir)      # not kept
        sv.record(parsed, "2026-12-21", "closed", 1_800_000_120, self.dir)       # the after-20:00 pass
        rows = [__import__("json").loads(x) for x in (self.dir / "2026-12-21.jsonl").read_text().splitlines()]
        self.assertEqual([(r["session"], r["v"]) for r in rows],
                         [("post", {"NVDA": 3e6, "ABC": 0.0}), ("closed", {"NVDA": 3e6, "ABC": 0.0})])

    def test_minutes_come_from_the_difference_between_readings(self):
        d = self.D
        self.write([(et(d, 1600, 30), "post", {"NVDA": 100}), (et(d, 1601, 30), "post", {"NVDA": 400}),
                    (et(d, 1602, 30), "post", {"NVDA": 400}),
                    (et(d, 1605, 30), "post", {"NVDA": 1000}),     # three minutes missed: shared by overlap
                    (et(d, 1606), "post", {"NVDA": 900}),           # a stale answer, skipped
                    (et(d, 1606, 30), "post", {"NVDA": 1100})])
        post = sv.minute_volumes("nvda", d, self.dir)["post"]
        got = {(m - et(d, 1600)) // 60: round(n) for m, n in post["minutes"]}
        self.assertEqual(got, {0: 100, 1: 300, 2: 100, 3: 200, 4: 200, 5: 100, 6: 100})
        self.assertEqual((post["start"], post["end"], post["last"]), (et(d, 1600), et(d, 1606, 30), 1100))
        self.assertEqual(sv.window_volume(post, et(d, 1600), et(d, 1605)), 900)

    def test_a_first_reading_late_in_the_session_is_only_a_starting_point(self):
        d = self.D
        self.write([(et(d, 1836, 50), "post", {"NVDA": 3_900_000}), (et(d, 1837, 50), "post", {"NVDA": 3_906_000})])
        post = sv.minute_volumes("NVDA", d, self.dir)["post"]
        self.assertEqual(post["start"], et(d, 1837))
        self.assertEqual(post["minutes"], [[et(d, 1837), 6000.0]])

    def test_the_morning_counter_runs_from_the_night_into_pre_market(self):
        d, eve = self.D, date(2026, 12, 20)
        self.write([(et(eve, 2100, 20), "overnight", {"NVDA": 0}), (et(eve, 2101, 20), "overnight", {"NVDA": 500}),
                    (et(d, 359, 20), "overnight", {"NVDA": 2000}), (et(d, 400, 20), "pre", {"NVDA": 2600}),
                    (et(d, 929, 20), "pre", {"NVDA": 9000})])
        am = sv.minute_volumes("NVDA", d, self.dir)["am"]
        self.assertEqual(am["start"], et(eve, 2100))
        # the minute around 04:00 (03:59:20 to 04:00:20) goes to 03:59 by its middle; the totals split at 04:00
        self.assertAlmostEqual(sv.window_volume(am, et(d, 400), et(d, 930)), 6400)
        self.assertAlmostEqual(sv.window_volume(am, et(eve, 2100), et(d, 930)), 9000)
        with mock.patch.object(sv, "FILE", self.dir / "none.json"):
            self.assertEqual(sv.session_totals("NVDA", d, self.dir), {"overnight": 2000, "pre": 7000})

    def test_after_hours_falls_back_to_the_stored_day_and_regular_comes_from_it(self):
        path = self.dir / "sv.json"
        sv._save({"day": "2026-12-21", "symbols": {"NVDA": {"post": 3e6, "regular": 5e7}}}, path)
        self.assertEqual(sv.session_totals("NVDA", self.D, self.dir, path=path), {"post": 3e6, "regular": 5e7})
        self.assertEqual(sv.session_totals("NVDA", date(2026, 12, 18), self.dir, path=path), {})

    def test_poll_appends_to_the_series(self):
        with mock.patch.object(sv.pf, "trading_day", return_value=date(2026, 12, 4)), \
                mock.patch.object(sv.pf, "session_now", return_value="pre"):
            sv.poll(["NVDA"], fetch=lambda syms: {"NVDA": row()}, path=self.dir / "sv.json", series_dir=self.dir)
        self.assertIn('"NVDA": 6910051.0', (self.dir / f"{DAY}.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()

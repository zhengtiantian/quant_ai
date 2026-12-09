"""Briefs: when each one is due, one writer per brief, parsing Claude's reply, and the stored
outcome of a run. Claude and the market data are stubbed: no network, no quota."""

import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markets import briefs  # noqa: E402

DUB, NY = ZoneInfo("Europe/Dublin"), ZoneInfo("America/New_York")

REPLY = """=====HEADLINE_ZH=====
芯片股领跌，亚洲普跌
=====HEADLINE_EN=====
Chips lead a broad Asian sell-off
=====BODY_ZH=====
## 一句话结论
芯片股领跌。
=====BODY_EN=====
## Bottom line
Chips led.
=====SOURCES=====
- [Reuters: Asia stocks fall](https://www.reuters.com/x)
- [CNBC](https://www.cnbc.com/y)
=====PREDICTIONS=====
{"symbol": "8035.T", "date": "2026-10-23", "op": "<=", "threshold": -3, "confidence": 0.7, "zh": "东京电子跌超3%", "en": "TEL down 3%+"}
{"symbol": "NOPE", "date": "2026-10-23", "op": "<=", "threshold": -3, "confidence": 0.7}
"""


class DueTest(unittest.TestCase):
    def test_asia_europe_from_14_dublin_to_end_of_day_weekdays(self):
        self.assertIsNone(briefs.due_session("asia_europe", datetime(2026, 10, 22, 13, 59, tzinfo=DUB)))
        self.assertEqual(briefs.due_session("asia_europe", datetime(2026, 10, 22, 14, 0, tzinfo=DUB)), "2026-10-22")
        self.assertEqual(briefs.due_session("asia_europe", datetime(2026, 10, 22, 23, 50, tzinfo=DUB)), "2026-10-22")
        self.assertIsNone(briefs.due_session("asia_europe", datetime(2026, 10, 24, 15, 0, tzinfo=DUB)))   # Saturday

    def test_us_after_2005_until_next_premarket(self):
        self.assertIsNone(briefs.due_session("us", datetime(2026, 10, 22, 20, 4, tzinfo=NY)))
        self.assertEqual(briefs.due_session("us", datetime(2026, 10, 22, 20, 5, tzinfo=NY)), "2026-10-22")
        self.assertEqual(briefs.due_session("us", datetime(2026, 10, 23, 3, 59, tzinfo=NY)), "2026-10-22")
        self.assertIsNone(briefs.due_session("us", datetime(2026, 10, 23, 4, 0, tzinfo=NY)))
        # Friday's brief can still be caught up over the weekend, until Monday's pre-market
        self.assertEqual(briefs.due_session("us", datetime(2026, 10, 25, 12, 0, tzinfo=NY)), "2026-10-23")
        self.assertIsNone(briefs.due_session("us", datetime(2026, 10, 26, 4, 1, tzinfo=NY)))

    def test_outlook_from_1330_and_flash_never_scheduled(self):
        self.assertIsNone(briefs.due_session("outlook", datetime(2026, 10, 22, 13, 29, tzinfo=DUB)))
        self.assertEqual(briefs.due_session("outlook", datetime(2026, 10, 22, 13, 30, tzinfo=DUB)), "2026-10-22")
        self.assertIsNone(briefs.due_session("flash", datetime(2026, 10, 22, 18, 0, tzinfo=NY)))

    def test_us_brief_time_in_dublin_follows_both_dst_switches(self):
        # 20:05 New York is 01:05 Dublin most of the year, 00:05 in the weeks the US switches later
        late_oct = datetime(2026, 10, 27, 0, 30, tzinfo=DUB)            # Europe on GMT, US still on EDT
        self.assertEqual(briefs.due_session("us", late_oct), "2026-10-26")

    def test_us_holiday_and_early_close_schedule(self):
        # Thanksgiving 2026-11-26 is a full US holiday -> Wednesday's brief stays due until Friday's open
        self.assertEqual(briefs.due_session("us", datetime(2026, 11, 26, 21, 0, tzinfo=NY)), "2026-11-25")
        # Day after Thanksgiving 2026-11-27 closes early at 13:00 ET, post ends 17:00 ET -> brief due at 17:05 ET
        self.assertIsNone(briefs.due_session("us", datetime(2026, 11, 27, 17, 4, tzinfo=NY)))
        self.assertEqual(briefs.due_session("us", datetime(2026, 11, 27, 17, 5, tzinfo=NY)), "2026-11-27")


class ParseTest(unittest.TestCase):
    def test_blocks_and_sources_deduped(self):
        dup_reply = REPLY.replace(
            "- [CNBC](https://www.cnbc.com/y)",
            "- [CNBC](https://www.cnbc.com/y)\n- [Reuters dup](https://www.reuters.com/x)",
        )
        p = briefs.parse_reply("preamble\n" + dup_reply)
        self.assertEqual(p["headline_en"], "Chips lead a broad Asian sell-off")
        self.assertIn("## 一句话结论", p["body_zh"])
        self.assertEqual([s["url"] for s in p["sources"]], ["https://www.reuters.com/x", "https://www.cnbc.com/y"])

    def test_missing_block_is_an_error(self):
        with self.assertRaises(ValueError):
            briefs.parse_reply(REPLY.split("=====BODY_EN=====")[0])


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "m.db"
        for name, value in (("snapshot", {"macro": {}}), ("_notify", None)):
            p = mock.patch.object(briefs, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def claude(self, reply=REPLY, error=None):
        if error:
            return mock.patch.object(briefs, "run_claude", side_effect=RuntimeError(error))
        return mock.patch.object(briefs, "run_claude", return_value={"result": reply, "total_cost_usd": 0.4,
                                                                      "modelUsage": {"claude-opus-5-5": {}}})

    def test_success_is_stored_once(self):
        after = briefs.scheduled_at("asia_europe", "2026-10-22") + 60
        with self.claude() as c, mock.patch.object(briefs.time, "time", return_value=after):
            rid = briefs.generate("asia_europe", "2026-10-22", path=self.path)
            self.assertIsNone(briefs.generate("asia_europe", "2026-10-22", path=self.path))   # already done
        self.assertEqual(c.call_count, 1)
        b = briefs.get_brief(rid, self.path)
        self.assertEqual((b["status"], b["headline_zh"], len(b["sources"]), b["model"]),
                         ("done", "芯片股领跌，亚洲普跌", 2, "claude-opus-5-5"))
        self.assertEqual([(p["symbol"], p["exchange"], p["status"]) for p in b["predictions"]], [("8035.T", "TSE", "pending")])

    def test_failure_retries_after_a_pause_then_gives_up(self):
        with self.claude(error="usage limit reached"):
            rid = briefs.generate("us", "2026-10-22", path=self.path)
            self.assertEqual(briefs.get_brief(rid, self.path)["status"], "failed")
            self.assertIsNone(briefs.generate("us", "2026-10-22", path=self.path))           # too soon
            with mock.patch.object(briefs, "RETRY_AFTER", 0):
                briefs.generate("us", "2026-10-22", path=self.path)
                briefs.generate("us", "2026-10-22", path=self.path)
                self.assertIsNone(briefs.generate("us", "2026-10-22", path=self.path))       # 3 attempts used
        b = briefs.get_brief(rid, self.path)
        self.assertEqual((b["attempts"], b["status"]), (3, "failed"))
        self.assertIn("usage limit", b["error"])
        with self.claude():                                                                   # by hand: allowed again
            briefs.generate("us", "2026-10-22", trigger="manual", force=True, path=self.path)
        self.assertEqual(briefs.get_brief(rid, self.path)["status"], "done")

    def test_a_manual_brief_before_the_scheduled_time_is_rewritten_on_schedule(self):
        sched = briefs.scheduled_at("asia_europe", "2026-10-22")
        with self.claude(), mock.patch.object(briefs.time, "time", return_value=sched - 7200):
            briefs.generate("asia_europe", "2026-10-22", trigger="manual", force=True, path=self.path)
        with self.claude() as c, mock.patch.object(briefs.time, "time", return_value=sched + 60):
            rid = briefs.generate("asia_europe", "2026-10-22", path=self.path)
            self.assertIsNone(briefs.generate("asia_europe", "2026-10-22", path=self.path))   # now it counts
        self.assertEqual(c.call_count, 1)
        self.assertEqual(briefs.get_brief(rid, self.path)["trigger"], "schedule")

    def test_a_running_brief_is_not_started_twice(self):
        self.assertTrue(briefs._claim("us", "2026-10-22", "", "schedule", False, self.path))
        self.assertFalse(briefs._claim("us", "2026-10-22", "", "manual", True, self.path))
        with mock.patch.object(briefs.time, "time", return_value=briefs.time.time() + briefs.STALE_RUNNING + 1):
            self.assertTrue(briefs._claim("us", "2026-10-22", "", "schedule", False, self.path))   # crashed run

    def test_unparseable_reply_keeps_the_raw_text_for_debugging(self):
        with self.claude(reply="sorry, no"):
            rid = briefs.generate("asia_europe", "2026-10-22", path=self.path)
        conn = briefs._conn(self.path)
        row = conn.execute("SELECT status, raw FROM briefs WHERE id = ?", (rid,)).fetchone()
        conn.close()
        self.assertEqual(tuple(row), ("failed", "sorry, no"))

    def test_list_is_newest_first_excludes_legacy_and_searches(self):
        with self.claude():
            briefs.generate("asia_europe", "2026-10-21", path=self.path)
            briefs.generate("us", "2026-10-22", topic="NVDA", path=self.path)
        conn = briefs._conn(self.path)
        conn.execute("INSERT INTO briefs(kind, session_date, topic, status, headline_zh) VALUES ('advisor', '2026-10-23', '', 'done', 'old advisor')")
        conn.commit()
        conn.close()
        self.assertEqual([b["session_date"] for b in briefs.list_briefs(path=self.path)], ["2026-10-22", "2026-10-21"])
        self.assertEqual(len(briefs.list_briefs(include_legacy=True, path=self.path)), 3)
        self.assertEqual(len(briefs.list_briefs("us", path=self.path)), 1)
        self.assertEqual(len(briefs.list_briefs(q="nvda", path=self.path)), 1)
        self.assertEqual(len(briefs.list_briefs(q="nonexistent_kw", path=self.path)), 0)

    def test_reap_stale_running_and_rate_limit_backoff(self):
        conn = briefs._conn(self.path)
        now = 1_800_000_000.0
        conn.execute("INSERT INTO briefs(kind, session_date, topic, status, attempts, started_at) VALUES ('outlook', '2026-11-10', '', 'running', 3, ?)",
                     (now - briefs.STALE_RUNNING - 10,))
        conn.commit()
        conn.close()
        self.assertEqual(briefs.reap_stale_running(self.path, now=now), 1)
        row = briefs.list_briefs("outlook", path=self.path)[0]
        self.assertEqual(row["status"], "failed")

        # Rate limit with explicit reset waits until reset_ts instead of burning 3 rapid attempts
        ref = datetime(2026, 12, 7, 13, 0, tzinfo=DUB).timestamp()
        err = "RuntimeError: claude error: You've hit your 5-hour limit · resets 5:30pm (Europe/Dublin)"
        reset_ts = briefs._parse_rate_limit_reset(err, ref)
        self.assertIsNotNone(reset_ts)
        conn = briefs._conn(self.path)
        conn.execute(
            "INSERT INTO briefs(kind, session_date, topic, status, attempts, finished_at, error) VALUES ('us', '2026-12-07', '', 'failed', 1, ?, ?)",
            (ref, err),
        )
        conn.commit()
        conn.close()
        with mock.patch.object(briefs.time, "time", return_value=ref + 30 * 60):  # >20m RETRY_AFTER, still before 17:30
            self.assertFalse(briefs._claim("us", "2026-12-07", "", "schedule", False, self.path))
        with mock.patch.object(briefs.time, "time", return_value=reset_ts + 5):
            self.assertTrue(briefs._claim("us", "2026-12-07", "", "schedule", False, self.path))

    def test_build_prompt_includes_calibration_and_existing_calls(self):
        prompt = briefs.build_prompt(
            "outlook", "2026-12-08", {"macro": {}},
            calibration_note="T+2+: hit 35% vs conf 63% [OVERCONFIDENT]",
            existing_calls=[{"symbol": "NVDA", "target_date": "2026-12-08", "op": "<=", "threshold": -3.0}],
        )
        self.assertIn("CALIBRATION FEEDBACK", prompt)
        self.assertIn("T+2+: hit 35%", prompt)
        self.assertIn("ALREADY PREDICTED TODAY", prompt)
        self.assertIn("NVDA on 2026-12-08", prompt)


class FlashTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "m.db"
        for name, value in (("snapshot", {"macro": {}}), ("_notify", None)):
            p = mock.patch.object(briefs, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(briefs, "run_claude", return_value={"result": REPLY})
        p.start()
        self.addCleanup(p.stop)

    def moves(self, *items):
        out = []
        for idx, it in enumerate(items):
            if isinstance(it, tuple):
                s, grp, pct = it
            else:
                s, grp, pct = it, f"grp{idx}", -7.4
            out.append({"symbol": s, "name": s, "group": grp, "session": "post", "price": 1, "regular_close": 1.1, "move_pct": pct})
        return out

    def test_one_flash_per_company_and_day_within_the_cap(self):
        with mock.patch.object(briefs.portfolio, "session_now", return_value="post"), \
             mock.patch.object(briefs.events, "big_moves", return_value=self.moves("LRCX", "KLAC")):
            self.assertEqual(len(briefs.check_flash(self.path)), 2)
            self.assertEqual(briefs.check_flash(self.path), [])                 # already written today
        with mock.patch.object(briefs.portfolio, "session_now", return_value="post"), \
             mock.patch.object(briefs.events, "FLASH_DAILY_CAP", 3), \
             mock.patch.object(briefs.events, "big_moves", return_value=self.moves("A", "B", "C")):
            self.assertEqual(len(briefs.check_flash(self.path)), 1)             # cap of 3 reached
        topics = sorted(b["topic"] for b in briefs.list_briefs("flash", path=self.path))
        self.assertEqual(topics, ["A", "KLAC", "LRCX"])

    def test_sector_flash_consolidation_and_overnight_trigger(self):
        peers = self.moves(("NVDA", "AI chips", -5.5), ("AMD", "AI chips", -5.2), ("MU", "memory", -5.1), ("TSLA", "EV / AI capex", -9.0))
        with mock.patch.object(briefs.portfolio, "session_now", return_value="overnight"), \
             mock.patch.object(briefs.events, "big_moves", return_value=peers):
            rids = briefs.check_flash(self.path)
            self.assertEqual(len(rids), 2)                                       # 1 consolidated semi + 1 TSLA
            self.assertEqual(briefs.check_flash(self.path), [])                 # covered peers (AMD/MU) not re-triggered
        topics = sorted(b["topic"] for b in briefs.list_briefs("flash", path=self.path))
        self.assertEqual(topics, ["NVDA+AMD+MU", "TSLA"])

    def test_retry_brief_validates_and_enqueues(self):
        with self.assertRaises(ValueError):
            briefs.retry_brief(9999, path=self.path)
        with mock.patch.object(briefs, "_enqueue", return_value=True) as enq:
            conn = briefs._conn(self.path)
            conn.execute("INSERT INTO briefs(kind, session_date, topic, status, error) VALUES ('us', '2026-12-04', '', 'failed', 'timeout')")
            rid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.commit()
            conn.close()
            self.assertTrue(briefs.retry_brief(rid, path=self.path))
            enq.assert_called_once()

    def test_no_flash_check_during_regular_hours(self):
        with mock.patch.object(briefs.portfolio, "session_now", return_value="regular"), \
             mock.patch.object(briefs.events, "big_moves") as bm:
            self.assertEqual(briefs.check_flash(self.path), [])
        bm.assert_not_called()

    def test_old_table_gains_topic_column(self):
        conn = briefs.sqlite3.connect(str(self.path))
        conn.executescript("""CREATE TABLE briefs (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, session_date TEXT NOT NULL,
            status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, trigger TEXT, started_at REAL, finished_at REAL,
            duration_s REAL, headline_zh TEXT, headline_en TEXT, body_zh TEXT, body_en TEXT, sources TEXT, snapshot TEXT,
            error TEXT, raw TEXT, model TEXT, cost_usd REAL, UNIQUE (kind, session_date));
            INSERT INTO briefs(kind, session_date, status, headline_zh) VALUES ('us', '2026-10-21', 'done', 'old');""")
        conn.commit()
        conn.close()
        rows = briefs.list_briefs(path=self.path)
        self.assertEqual([(r["headline_zh"], r["topic"]) for r in rows], [("old", "")])
        self.assertTrue(briefs._claim("flash", "2026-10-21", "LRCX", "manual", True, self.path))
        self.assertTrue(briefs._claim("flash", "2026-10-21", "KLAC", "manual", True, self.path))


class FindClaudeTest(unittest.TestCase):
    def test_newest_vscode_extension_wins(self):
        fake = ["/x/anthropic.claude-code-2.1.99-darwin-arm64/resources/native-binary/claude",
                "/x/anthropic.claude-code-2.1.306-darwin-arm64/resources/native-binary/claude"]
        with mock.patch.dict(briefs.os.environ, {"CLAUDE_BIN": ""}), \
             mock.patch.object(briefs.shutil, "which", return_value=None), \
             mock.patch.object(briefs.glob, "glob", return_value=fake), \
             mock.patch.object(briefs.os, "access", side_effect=lambda p, m: p in fake):
            self.assertEqual(briefs.find_claude(), fake[1])


if __name__ == "__main__":
    unittest.main()

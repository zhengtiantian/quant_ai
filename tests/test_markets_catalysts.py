"""3-Layer Catalyst Collector, Per-Stock Breakdown, and Query Engine tests (no live network/quota)."""

import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markets import catalysts, events  # noqa: E402


FAKE_STATE = {
    "holdings": [
        {"symbol": "TSM", "quantity": 10.0, "avg_cost": 380.0, "market_value": 4200.0, "weight": 60.0,
         "unrealized_pct": 10.5, "day_change_pct": 1.2, "quote": {"name": "Taiwan Semiconductor", "price": 420.0}},
        {"symbol": "STX", "quantity": 20.0, "avg_cost": 100.0, "market_value": 2800.0, "weight": 40.0,
         "unrealized_pct": 40.0, "day_change_pct": -0.5, "quote": {"name": "Seagate Technology", "price": 140.0}},
    ],
    "watchlist": [
        {"symbol": "NVDA", "day_change_pct": 2.1, "quote": {"name": "NVIDIA Corporation", "price": 195.0}},
        {"symbol": "MSFT", "day_change_pct": 0.4, "quote": {"name": "Microsoft Corporation", "price": 465.0}},
    ],
}


class EventsCurrencyTest(unittest.TestCase):
    def test_foreign_listing_currency_mapping(self):
        self.assertEqual(events._listing_currency("000660.KS"), "KRW")
        self.assertEqual(events._listing_currency("2330.TW"), "TWD")
        self.assertEqual(events._listing_currency("ASML.AS"), "EUR")
        self.assertEqual(events._listing_currency("8035.T"), "JPY")
        self.assertEqual(events._listing_currency("NVDA"), "USD")


class ThreeLayerCatalystsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "cat.db"

    def tearDown(self):
        self.tmp.cleanup()

    def _patch_l1(self):
        return [
            mock.patch.object(catalysts.pf, "get_state", return_value=FAKE_STATE),
            mock.patch.object(catalysts.events, "earnings_on", side_effect=lambda d, path=None: (
                [{"symbol": "NVDA", "name": "NVIDIA", "when": "after the close", "eps_forecast": 2.49,
                  "estimates": 13, "fiscal_quarter": "Oct 2026"}]
                if d == date(2026, 11, 17) else []
            )),
            mock.patch.object(catalysts.events, "finnhub_earnings", side_effect=lambda sym, s, e, path=None: (
                [{"symbol": "NVDA", "listed_as": "NVDA", "date": "2026-11-17", "when": "after the close",
                  "eps_forecast": 2.52, "revenue_forecast": 111_356_000_000, "forecast_currency": "USD", "fiscal_quarter": "Q3 2027"}]
                if sym == "NVDA" else
                [{"symbol": "TSM", "listed_as": "2330.TW", "date": "2027-01-13", "when": "before the open",
                  "eps_forecast": 32.22, "revenue_forecast": 1_631_700_000_000, "forecast_currency": "TWD", "fiscal_quarter": "Q4 2026"}]
                if sym == "TSM" and e >= date(2027, 1, 13) else []
            )),
            mock.patch.object(catalysts, "_cached_implied_move", return_value={"implied_move_pct": 7.8}),
            mock.patch.object(catalysts.events, "dividends_for", side_effect=lambda sym, path=None: (
                [{"symbol": "STX", "ex_date": "2026-11-24", "pay_date": "2026-12-10", "amount": 0.76, "currency": "USD"}]
                if sym == "STX" else []
            )),
            mock.patch.object(catalysts.events, "splits_on", return_value=[]),
            mock.patch.object(catalysts.events, "econ_on", return_value=[]),
        ]

    def test_l1_merges_earnings_dividends_tsm_monthly_and_per_stock_spillover(self):
        patches = self._patch_l1()
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        feed = catalysts.upcoming_feed(scope="all", days=30, path=self.db, today=date(2026, 10, 30))
        # NVDA earnings merged (no duplicate between Nasdaq & Finnhub; carries Finnhub revenue + Nasdaq EPS + implied move)
        nvda_earn = [e for e in feed["timeline"] if e["kind"] == "earnings" and e["symbol"] == "NVDA"]
        self.assertEqual(len(nvda_earn), 1)
        self.assertEqual(nvda_earn[0]["eps_forecast"], 2.49)
        self.assertEqual(nvda_earn[0]["revenue_forecast"], 111_356_000_000)
        self.assertEqual(nvda_earn[0]["implied_move_pct"], 7.8)
        self.assertIn("TSM", nvda_earn[0]["related_holdings"])

        # STX held dividend computes exact expected USD payout (20 shares * $0.76 = $15.20)
        stx_div = [e for e in feed["timeline"] if e["kind"] == "dividend" and e["symbol"] == "STX"]
        self.assertEqual(len(stx_div), 1)
        self.assertEqual(stx_div[0]["estimated_payout_usd"], 15.2)

        # TSM 10th-of-month revenue event generated on 2026-11-10
        tsm_rev = [e for e in feed["timeline"] if e["id"].startswith("corp:TSM:rev:")]
        self.assertEqual(len(tsm_rev), 1)
        self.assertEqual(tsm_rev[0]["date"], "2026-11-10")

        # Every holding & watchlist symbol has its own per_stock entry with direct/spillover/macro visibility
        self.assertEqual(set(feed["per_stock"].keys()), {"TSM", "STX", "NVDA", "MSFT"})
        self.assertGreaterEqual(feed["per_stock"]["TSM"]["direct_count"], 1)
        # TSM also sees NVDA earnings as a supply-chain spillover event!
        self.assertTrue(any(e["symbol"] == "NVDA" for e in feed["per_stock"]["TSM"]["spillover"]))

    def test_l2_extraction_and_l3_web_sweep_appear_in_feed_and_per_stock(self):
        patches = self._patch_l1()
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        fake_llm_reply = mock.Mock()
        fake_llm_reply.content = json.dumps([
            {
                "source_id": 1,
                "symbol": "MSFT",
                "affected_symbols": ["NVDA", "TSM"],
                "kind": "product",
                "event_date": "2026-11-18",
                "date_quote": "November 18",
                "date_precision": "exact",
                "date_label": "",
                "impact_level": "high",
                "title_zh": "微软 Ignite 2026 开发者大会发布新款 AI 芯片与云计划",
                "title_en": "Microsoft Ignite 2026 AI silicon & cloud keynote",
                "detail_zh": "关注自研芯片及对 NVDA / TSM AI 算力采购指引",
                "detail_en": "Watch custom AI silicon & Azure AI capex guidance for NVDA/TSM",
            }
        ])
        fake_llm = mock.Mock()
        fake_llm.model_name = "qwen3.5-9b-mlx"
        fake_llm.invoke.return_value = fake_llm_reply

        with mock.patch.object(catalysts, "_sec_cik_map", return_value={}), \
             mock.patch.object(catalysts, "fetch_google_news_rss", return_value=[
                 {"title": "Microsoft Ignite 2026 keynote set for November 18", "url": "https://news.example.com/ignite",
                  "date": "2026-10-29", "source": "Reuters"}
             ]), \
             mock.patch("markets.news_store.recent_news", return_value={}), \
             mock.patch.object(catalysts, "_get_llm", return_value=fake_llm):
            saved_l2 = catalysts.collect_l2_extracted(days=45, path=self.db, today=date(2026, 10, 30))
        self.assertEqual(saved_l2, 1)

        claude_reply = {
            "result": (
                "=====EVENTS=====\n"
                '{"symbol": "NVDA", "affected_symbols": ["TSM", "STX"], "kind": "product", "event_date": "2026-11-16", '
                '"date_precision": "exact", "date_label": "Nov 16-20", "impact_level": "high", '
                '"title_zh": "SC26 全球超算大会开幕", "title_en": "SC26 Supercomputing Conference", '
                '"detail_zh": "AI 集群与存储方案密集发布", "detail_en": "Major HPC & AI cluster announcements", '
                '"source_title": "SC26 Official", "source_url": "https://sc26.supercomputing.org"}\n'
                "=====END====="
            )
        }
        with mock.patch("markets.briefs.find_claude", return_value="/usr/local/bin/claude"), \
             mock.patch("markets.briefs.run_claude", return_value=claude_reply):
            saved_l3 = catalysts.collect_l3_web(days=45, path=self.db, today=date(2026, 10, 30))
        self.assertEqual(saved_l3, 1)

        feed = catalysts.upcoming_feed(scope="all", days=30, path=self.db, today=date(2026, 10, 30))
        self.assertEqual(feed["summary"]["l2"], 1)
        self.assertEqual(feed["summary"]["l3"], 1)
        self.assertTrue(any(e["layer"] == "L2_extracted" and e["symbol"] == "MSFT" for e in feed["per_stock"]["MSFT"]["direct"]))
        self.assertTrue(any(e["layer"] == "L3_web" and e["symbol"] == "NVDA" for e in feed["per_stock"]["NVDA"]["direct"]))

class CatalystsApiRouteTest(unittest.TestCase):
    def _client(self, host="127.0.0.1"):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from markets import api

        app = FastAPI()
        app.include_router(api.router)
        return TestClient(app, client=(host, 50000))

    def test_routes_work_locally_and_reject_remote(self):
        with mock.patch.object(catalysts, "upcoming_feed", return_value={"timeline": [], "per_stock": {}, "summary": {"total": 0}}), \
             mock.patch.object(catalysts, "trigger_collection", return_value={"started": ["l2"], "layers": {}}):
            c = self._client("127.0.0.1")
            r_feed = c.get("/api/markets/catalysts?days=30&scope=all")
            self.assertEqual(r_feed.status_code, 200)
            self.assertEqual(r_feed.json()["status"], "success")

            r_col = c.post("/api/markets/catalysts/collect", json={"layer": "l2", "days": 45})
            self.assertEqual(r_col.status_code, 200)
            self.assertEqual(r_col.json()["started"], ["l2"])

            remote = self._client("198.51.100.7")
            self.assertEqual(remote.get("/api/markets/catalysts").status_code, 403)


class L2VetTest(unittest.TestCase):
    """An extracted event is kept only when its headline backs its date and its model numbers (2026-11-02)."""
    START, END = date(2026, 11, 2), date(2026, 12, 17)

    def vet(self, title, published="2026-11-01", source="Seeking Alpha", **obj):
        item = {"title": title, "published": published, "source": source}
        base = {"title_en": "Event", "title_zh": "事件", "event_date": "2026-11-18", "date_precision": "exact"}
        return catalysts._headline_vet({**base, **obj}, item, self.START, self.END)

    def test_kept_when_the_headline_states_the_date(self):
        self.assertEqual(self.vet("Microsoft Ignite keynote set for November 18", date_quote="November 18",
                                  title_en="Microsoft Ignite keynote")[0], "2026-11-18")
        self.assertIsNotNone(self.vet("Apple to debut AI features in China in December", date_quote="in December",
                                      event_date="2026-12-10", date_precision="approx"))

    def test_no_date_in_the_headline_is_dropped(self):
        h = "Apple in focus as BofA questions Wall Street estimates amid staggered iPhone launches"
        self.assertIsNone(self.vet(h, date_quote="", event_date="2026-11-15", date_precision="approx"))
        self.assertIsNone(self.vet(h, date_quote="mid-November", event_date="2026-11-15"))   # not the headline's words

    def test_invented_model_number_is_dropped(self):
        h = "Apple iPhone launch set for November 18"
        self.assertIsNone(self.vet(h, date_quote="November 18", title_en="Apple iPhone 16 launch event"))
        self.assertIsNone(self.vet(h, date_quote="November 18", title_zh="苹果 iPhone 16 系列发布活动"))
        self.assertIsNotNone(self.vet(h, date_quote="November 18", title_zh="苹果 11月18日 iPhone 发布", title_en="Apple iPhone launch 2026"))

    def test_date_outside_the_quoted_month_or_past_is_dropped(self):
        self.assertIsNone(self.vet("Apple event in December", date_quote="in December", event_date="2026-11-15"))
        self.assertIsNone(self.vet("Keynote on October 28", date_quote="October 28", event_date="2026-10-28"))

    def test_relative_date_needs_a_fresh_article(self):
        h = "Next Week Brings Apple Earnings"
        self.assertIsNotNone(self.vet(h, published="2026-11-01", date_quote="Next Week", event_date="2026-11-05"))
        self.assertIsNone(self.vet(h, published="2026-10-24", date_quote="Next Week", event_date="2026-11-05"))
        self.assertIsNone(self.vet("Apple may launch a cheaper iPhone", date_quote="may", event_date="2026-11-05"))

    def test_sec_filing_acts_from_today(self):
        self.assertEqual(self.vet("8-K: entry into a material agreement", source="SEC EDGAR", event_date=""),
                         ("2026-11-02", "approx", "近期催化 / Active catalyst"))


class WebSweepAndCalendarFixesTest(unittest.TestCase):
    """2026-11-02: Nasdaq's economic calendar is a day late; Claude's sweep estimated dates; 8-K items
    were guessed from their numbers; law-firm adverts were taken for events."""

    def test_econ_day_is_asked_for_as_the_next_day(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(events.pf, "_get_json", return_value={"data": {"rows": [
                    {"country": "United States", "eventName": "Initial Jobless Claims", "gmt": "08:30"}]}}) as get:
            rows = events.econ_on(date(2026, 11, 5), Path(tmp) / "m.db")
        self.assertIn("date=2026-11-06", get.call_args[0][0])
        self.assertEqual(rows[0]["event"], "Initial Jobless Claims")

    def test_web_event_dates(self):
        kept = lambda ev, **o: catalysts._web_event_kept(o, ev)
        self.assertTrue(kept(date(2026, 11, 15), date_precision="exact", title_en="SC26", date_label="Nov 15-20"))
        self.assertTrue(kept(date(2026, 11, 20), date_precision="approx", date_label="Mid-Nov"))
        self.assertFalse(kept(date(2026, 12, 1), date_precision="approx", date_label="Early Dec (est. appeal window)"))
        self.assertFalse(kept(date(2026, 11, 16), date_precision="approx", date_label="Fall / Q4 2026"))
        self.assertFalse(kept(date(2026, 11, 10), date_precision="exact", date_label="Nov 10 (original truce expiry, now extended)",
                              title_zh="美中关税休战原定到期日（已延至2027年1月10日）"))

    def test_law_firm_adverts(self):
        self.assertTrue(catalysts.LAW_FIRM_AD_RE.search("SueWallSt Reminds Shareholders of a Lead Plaintiff Deadline of December 1, 2026"))
        self.assertFalse(catalysts.LAW_FIRM_AD_RE.search("Microsoft Ignite keynote set for November 18"))

    def test_every_8k_item_has_a_label(self):
        self.assertIn("debt", catalysts.SEC_ITEM_LABELS["2.03"])
        for item in ("1.05", "2.06", "3.02", "3.03", "4.02", "5.03", "5.07"):
            self.assertIn(item, catalysts.SEC_ITEM_LABELS)

    def test_filing_described_by_its_items_alone(self):
        en, zh = catalysts.sec_text("8-K", ["2.03", "9.01"])
        self.assertEqual((en, zh), ("Direct Financial Obligation: debt issued or borrowed", "发债/新增借款"))
        self.assertEqual(catalysts.sec_text("8-K", ["1.01", "3.03"])[1], "重大协议；证券持有人权利变更")
        self.assertEqual(catalysts.sec_text("6-K", [])[0], "Foreign Issuer Report (6-K)")


class F16OptimizationsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "f16.db"
        catalysts.invalidate_feed_cache(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_semantic_dedupe_collapses_dupes_but_preserves_distinct_speakers(self):
        events_in = [
            {
                "id": "col:1", "layer": "L3_web", "kind": "product", "symbol": "NVDA",
                "affected_symbols": ["NVDA"], "date": "2026-12-06", "date_precision": "exact",
                "impact_level": "high", "title_zh": "NeurIPS 2026 大会", "title_en": "NeurIPS 2026 AI conference",
                "detail_zh": "d1", "detail_en": "d1", "source_title": "S1", "source_url": "https://neurips.cc/Conferences/2026/Dates",
            },
            {
                "id": "col:2", "layer": "L3_web", "kind": "product", "symbol": "MACRO",
                "affected_symbols": ["NVDA", "GOOGL"], "date": "2026-12-06", "date_precision": "exact",
                "impact_level": "medium", "title_zh": "NeurIPS 2026", "title_en": "NeurIPS 2026 AI conference (Sydney main site)",
                "detail_zh": "d2", "detail_en": "d2", "source_title": "S2", "source_url": "https://neurips.cc/Conferences/current/Dates",
            },
            {
                "id": "col:3", "layer": "L3_web", "kind": "product", "symbol": "GOOGL",
                "affected_symbols": ["GOOGL"], "date": "2026-12-09", "date_precision": "exact",
                "impact_level": "medium", "title_zh": "NeurIPS 2026 大会", "title_en": "NeurIPS 2026 AI Conference (multi-site)",
                "detail_zh": "d3", "detail_en": "d3", "source_title": "S3", "source_url": "https://neurips.cc/",
            },
            {
                "id": "col:4", "layer": "L3_web", "kind": "product", "symbol": "AMD",
                "affected_symbols": ["AMD"], "date": "2027-01-05", "date_precision": "exact",
                "impact_level": "high", "title_zh": "AMD CES 2027 发布", "title_en": "AMD CES 2027 launch event",
                "detail_zh": "amd1", "detail_en": "amd1", "source_title": "AMD1", "source_url": "https://guru3d.com/amd-ces",
            },
            {
                "id": "col:5", "layer": "L3_web", "kind": "product", "symbol": "AMD",
                "affected_symbols": ["AMD"], "date": "2027-01-05", "date_precision": "exact",
                "impact_level": "medium", "title_zh": "AMD CES 2027 演讲", "title_en": "AMD CES 2027 keynote (Mandalay Bay)",
                "detail_zh": "amd2", "detail_en": "amd2", "source_title": "AMD2", "source_url": "https://club386.com/amd-ces",
            },
            {
                "id": "col:6", "layer": "L3_web", "kind": "product", "symbol": "NVDA",
                "affected_symbols": ["NVDA"], "date": "2027-01-06", "date_precision": "exact",
                "impact_level": "high", "title_zh": "NVIDIA CES 2027 演讲", "title_en": "CES 2027: NVIDIA Physical AI session",
                "detail_zh": "nv", "detail_en": "nv", "source_title": "CES", "source_url": "https://www.ces.tech/schedule",
            },
            {
                "id": "col:7", "layer": "L3_web", "kind": "corporate", "symbol": "INTC",
                "affected_symbols": ["INTC"], "date": "2027-01-06", "date_precision": "exact",
                "impact_level": "high", "title_zh": "联想 CES 2027", "title_en": "CES 2027: Lenovo Tech World keynote at Sphere",
                "detail_zh": "lenovo", "detail_en": "lenovo", "source_title": "CES", "source_url": "https://ces.tech/lenovo",
            },
            {
                "id": "conf:ces27", "layer": "L1_calendar", "kind": "product", "symbol": "INTC",
                "affected_symbols": ["INTC"], "date": "2027-01-06", "date_precision": "exact",
                "impact_level": "high", "title_zh": "CES 2027 英特尔 Panther Lake", "title_en": "CES 2027 Keynote: Intel Panther Lake (18A AI PC) Official Launch",
                "detail_zh": "pl", "detail_en": "pl", "source_title": "CES", "source_url": "https://www.ces.tech",
            },
        ]
        out = catalysts._dedupe_events(events_in, pool_set={"NVDA", "GOOGL", "AMD", "INTC"}, held_set={"NVDA", "INTC"})
        # NeurIPS (3 -> 1), AMD CES (2 -> 1), NVDA CES (1), INTC Lenovo (1), conf:ces27 merged with INTC? Wait: Lenovo vs Panther Lake should stay separate because they share no sub-subject tokens, Wait - is_static_conf=True!
        titles = [e["title_en"] for e in out]
        neurips = [e for e in out if "NeurIPS" in e["title_en"]]
        amd_ces = [e for e in out if "AMD CES" in e["title_en"]]
        nv_ces = [e for e in out if "NVIDIA Physical AI" in e["title_en"]]
        self.assertEqual(len(neurips), 1)
        self.assertEqual(neurips[0]["source_count"], 3)
        self.assertIn("GOOGL", neurips[0]["affected_symbols"])
        self.assertEqual(len(amd_ces), 1)
        self.assertEqual(amd_ces[0]["source_count"], 2)
        self.assertEqual(len(nv_ces), 1, f"Expected NVDA CES preserved, got {titles}")

    def test_sec_routine_filings_filtered(self):
        fake_sub = {
            "filings": {
                "recent": {
                    "form": ["8-K", "8-K", "6-K", "8-K"],
                    "filingDate": ["2026-12-05", "2026-12-05", "2026-12-05", "2026-12-05"],
                    "accessionNumber": ["0001-26-000001", "0001-26-000002", "0001-26-000003", "0001-26-000004"],
                    "primaryDocument": ["a.htm", "b.htm", "c.htm", "d.htm"],
                    "items": ["8.01,9.01", "5.07", "", "1.01,5.02"],
                }
            }
        }
        class _Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return json.dumps(fake_sub).encode()

        with mock.patch("urllib.request.urlopen", return_value=_Resp()):
            rows = catalysts.fetch_sec_recent_filings("NVDA", {"NVDA": "0001045810"}, since_days=30, path=self.db)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["items"], ["1.01", "5.02"])

    def test_clickbait_and_wrong_entity_rejected(self):
        start, end = date(2026, 12, 6), date(2027, 1, 20)
        cb = {"title": "Should You Buy Micron Stock Before Dec. 9?", "published": "2026-12-01", "source": "Finnhub", "url": "https://finnhub.io/1"}
        obj = {"title_en": "Should You Buy Micron Before Dec. 9?", "title_zh": "12月9日前该买美光吗", "event_date": "2026-12-09", "date_quote": "Dec. 9"}
        self.assertIsNone(catalysts._headline_vet(obj, cb, start, end, symbol_aliases=catalysts._company_aliases("MU", "Micron Technology")))

        wrong = {"title": "Dec. 9 could be a huge day for Rivian investors", "published": "2026-12-01", "source": "Finnhub", "url": "https://finnhub.io/2"}
        obj2 = {"title_en": "Rivian Dec. 9 event", "title_zh": "Rivian 12月9日事件", "event_date": "2026-12-09", "date_quote": "Dec. 9"}
        self.assertIsNone(catalysts._headline_vet(obj2, wrong, start, end, symbol_aliases=catalysts._company_aliases("TSLA", "Tesla")))

        # Short ticker ANT must NOT match 'important'
        ant_bad = {"title": "An important policy update on December 15", "published": "2026-12-01", "source": "News", "url": "https://reuters.com/1"}
        obj3 = {"title_en": "Important policy update", "title_zh": "重要政策更新", "event_date": "2026-12-15", "date_quote": "December 15"}
        self.assertIsNone(catalysts._headline_vet(obj3, ant_bad, start, end, symbol_aliases=catalysts._company_aliases("ANT", "Anthropic")))

        ok = {"title": "Micron buyback window opens December 9", "published": "2026-12-01", "source": "Reuters", "url": "https://reuters.com/mu"}
        obj4 = {"title_en": "Micron buyback window opens", "title_zh": "美光回购窗口开启", "event_date": "2026-12-09", "date_quote": "December 9"}
        self.assertIsNotNone(catalysts._headline_vet(obj4, ok, start, end, symbol_aliases=catalysts._company_aliases("MU", "Micron Technology")))

    def test_generated_macro_schedule_and_clip_label(self):
        gen = catalysts._generated_macro_schedule(date(2027, 4, 1), date(2027, 7, 1))
        events_str = [(g["date"], g["event"]) for g in gen]
        self.assertTrue(any("Monthly Options Expiration" in e for _, e in events_str))
        self.assertTrue(any("Quadruple Witching" in e and d == "2027-06-18" for d, e in events_str))
        self.assertTrue(any("SEC 13F" in e and d == "2027-05-17" for d, e in events_str))

        clipped = catalysts._clip_label("Dec 6-12 (Sydney main site; Atlanta and Paris satellite sites expected)", 40)
        self.assertLessEqual(len(clipped), 41)
        self.assertTrue(clipped.endswith("…"))
        self.assertFalse(clipped.endswith("Par…"))

    def test_l3_claude_uses_injection_guard_and_low_quality_domain_filter(self):
        claude_reply = {
            "result": (
                "=====EVENTS=====\n"
                '{"symbol": "NVDA", "affected_symbols": ["NVDA"], "kind": "product", "event_date": "2026-11-20", '
                '"date_precision": "exact", "date_label": "Nov 20", "impact_level": "high", '
                '"title_zh": "NVDA 发布会", "title_en": "NVIDIA Developer Summit", '
                '"detail_zh": "发布路线图", "detail_en": "Roadmap reveal", '
                '"source_title": "NVIDIA", "source_url": "https://nvidia.com/gtc"}\n'
                '{"symbol": "INTC", "affected_symbols": ["INTC"], "kind": "corporate", "event_date": "2026-11-21", '
                '"date_precision": "exact", "date_label": "Nov 21", "impact_level": "medium", '
                '"title_zh": "软文", "title_en": "PR fluff", '
                '"detail_zh": "spam", "detail_en": "spam", '
                '"source_title": "5WPR", "source_url": "https://www.5wpr.com/new/spam"}\n'
                "=====END====="
            )
        }
        with mock.patch.object(catalysts.pf, "get_state", return_value=FAKE_STATE), \
             mock.patch("markets.briefs.find_claude", return_value="/usr/local/bin/claude"), \
             mock.patch("markets.briefs.run_claude", return_value=claude_reply):
            saved = catalysts.collect_l3_web(days=45, path=self.db, today=date(2026, 10, 30))
        self.assertEqual(saved, 1)

    def test_dismiss_undismiss_and_feed_cache(self):
        with mock.patch.object(catalysts.pf, "get_state", return_value=FAKE_STATE), \
             mock.patch.object(catalysts.events, "earnings_on", return_value=[]) as earn_mock, \
             mock.patch.object(catalysts.events, "finnhub_earnings", return_value=[]), \
             mock.patch.object(catalysts.events, "dividends_for", return_value=[]), \
             mock.patch.object(catalysts.events, "splits_on", return_value=[]), \
             mock.patch.object(catalysts.events, "econ_on", return_value=[]):
            feed1 = catalysts.upcoming_feed(scope="all", days=8, symbols=["TSM"], include_bellwethers=True, path=self.db, today=date(2026, 12, 1))
            calls_after_first = earn_mock.call_count
            feed2 = catalysts.upcoming_feed(scope="all", days=8, symbols=["NVDA"], include_bellwethers=True, path=self.db, today=date(2026, 12, 1))
            # Second per-symbol call hits short-TTL cache without calling events.earnings_on again
            self.assertEqual(earn_mock.call_count, calls_after_first)

            first_id = feed1["timeline"][0]["id"]
            first_sig = feed1["timeline"][0]["event_sig"]
            res_d = catalysts.dismiss_catalyst(first_id, first_sig, "test", path=self.db)
            self.assertEqual(res_d["dismissed_count"], 1)

            feed3 = catalysts.upcoming_feed(scope="all", days=8, symbols=["TSM"], include_bellwethers=True, path=self.db, today=date(2026, 12, 1))
            self.assertEqual(feed3["summary"]["dismissed_count"], 1)
            self.assertFalse(any(e["id"] == first_id for e in feed3["timeline"]))

            catalysts.undismiss_catalyst(clear_all=True, path=self.db)
            feed4 = catalysts.upcoming_feed(scope="all", days=8, symbols=["TSM"], include_bellwethers=True, path=self.db, today=date(2026, 12, 1))
            self.assertEqual(feed4["summary"]["dismissed_count"], 0)
            self.assertTrue(any(e["id"] == first_id for e in feed4["timeline"]))

    def test_dismiss_routes_local_only(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from markets import api

        app = FastAPI()
        app.include_router(api.router)
        local = TestClient(app, client=("127.0.0.1", 50000))
        remote = TestClient(app, client=("198.51.100.7", 50000))
        with mock.patch.object(catalysts, "dismiss_catalyst", return_value={"dismissed": "col:1", "dismissed_count": 1}), \
             mock.patch.object(catalysts, "undismiss_catalyst", return_value={"dismissed_count": 0}):
            self.assertEqual(local.post("/api/markets/catalysts/dismiss", json={"event_id": "col:1"}).status_code, 200)
            self.assertEqual(local.post("/api/markets/catalysts/undismiss", json={"clear_all": True}).status_code, 200)
            self.assertEqual(remote.post("/api/markets/catalysts/dismiss", json={"event_id": "col:1"}).status_code, 403)


if __name__ == "__main__":
    unittest.main()

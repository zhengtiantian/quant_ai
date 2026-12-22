"""Portfolio: average cost, sale checks, dividends / fees, watchlist dedupe. No network (quotes are stubbed)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markets import budget_link  # noqa: E402
from markets import portfolio as pf  # noqa: E402

from markets import session_volume as sv  # noqa: E402

REAL_FETCH_QUOTE = pf.fetch_quote
REAL_FETCH_CNBC = pf.fetch_quotes_cnbc
_SV_TMP = tempfile.TemporaryDirectory()
_SV_PATCHES = [mock.patch.object(sv, "SERIES_DIR", Path(_SV_TMP.name) / "series"),
               mock.patch.object(sv, "FILE", Path(_SV_TMP.name) / "session_volume.json")]


def setUpModule():
    """Charts read the extended-hours volume readings (session_volume): never the live ones in tests."""
    for p in _SV_PATCHES:
        p.start()


def tearDownModule():
    for p in _SV_PATCHES:
        p.stop()
    _SV_TMP.cleanup()


def fake_quote(symbol, asset_class=None, known_prev_close=None):
    prices = {"NVDA": (213.0, 217.0), "VOO": (700.0, 704.0), "AAPL": (250.0, 248.0)}
    if symbol not in prices:
        raise ValueError("not found")
    price, prev = prices[symbol]
    return {"symbol": symbol, "asset_class": "stocks", "name": symbol, "price": price, "session": "post",
            "prev_close": prev, "regular_price": prev, "session_change": 0.0, "session_change_pct": 0.0}


class PortfolioTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "p.db"
        pf.init_db(self.db)
        self._q = mock.patch.object(pf, "fetch_quote", side_effect=fake_quote)
        self._q.start()
        # No network in tests: the regular-session batch path answers nothing unless a test opts in.
        self.real_batch = pf.fetch_quotes_batch
        self._b = mock.patch.object(pf, "fetch_quotes_batch", return_value={})
        self._b.start()
        pf._BATCH_MISSES.clear()
        self._fx = mock.patch.object(budget_link, "usd_cny", return_value=None)   # no call to job_agent
        self._fx.start()
        self.addCleanup(self._fx.stop)
        # Nor the fallbacks (CNBC first in pre-market / after hours by the real clock), nor leftover
        # per-symbol throttling or a Nasdaq pause from another test.
        p = mock.patch.object(pf, "fetch_quotes_cnbc", return_value={})
        p.start()
        self.addCleanup(p.stop)
        pf._single_last.clear()
        pf._nasdaq_block["until"] = 0.0
        # Nor the after-hours reference bars: none by default, so the previous close stands in.
        p = mock.patch.object(pf, "_cnbc_bars", return_value=[])
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        self._q.stop(); self._b.stop(); self.tmp.cleanup()

    def tx(self, **kw):
        return pf.save_transaction({"trade_date": "2026-09-01", "symbol": "NVDA", "side": "buy", **kw}, self.db)

    def test_average_cost_includes_fees(self):
        self.tx(quantity=10, price=180, fee=2)
        self.tx(quantity=5, price=210, trade_date="2026-09-15")
        h = pf.get_state(path=self.db)["holdings"][0]
        self.assertAlmostEqual(h["avg_cost"], (1800 + 2 + 1050) / 15)
        self.assertAlmostEqual(h["market_value"], 15 * 213)
        self.assertAlmostEqual(h["day_pnl"], 15 * (213 - 217))

    def test_sale_realises_against_average_cost_and_keeps_it(self):
        self.tx(quantity=10, price=100)
        self.tx(quantity=10, price=200, trade_date="2026-09-02")
        self.tx(side="sell", quantity=5, price=180, fee=1, trade_date="2026-09-03")
        st = pf.get_state(path=self.db)
        h = st["holdings"][0]
        self.assertAlmostEqual(h["avg_cost"], 150)
        self.assertAlmostEqual(h["quantity"], 15)
        self.assertAlmostEqual(st["totals"]["realized"], 5 * (180 - 150) - 1)

    def test_overselling_is_rejected_and_not_saved(self):
        self.tx(quantity=1, price=100)
        with self.assertRaises(ValueError):
            self.tx(side="sell", quantity=2, price=100, trade_date="2026-09-02")
        self.assertEqual(len(pf.get_state(path=self.db)["transactions"]), 1)

    def test_deleting_a_buy_that_a_sale_depends_on_is_refused(self):
        buy = self.tx(quantity=1, price=100)
        self.tx(side="sell", quantity=1, price=120, trade_date="2026-09-02")
        with self.assertRaises(ValueError):
            pf.delete_transaction(buy, self.db)

    def test_fractional_full_exit_closes_the_position(self):
        self.tx(symbol="VOO", quantity=0.3, price=600)
        self.tx(symbol="VOO", quantity=0.2, price=650, trade_date="2026-09-02")
        self.tx(symbol="VOO", side="sell", quantity=0.5, price=700, trade_date="2026-09-03")
        st = pf.get_state(path=self.db)
        self.assertEqual(st["holdings"], [])
        self.assertAlmostEqual(st["closed"][0]["realized"], 0.5 * 700 - (180 + 130))

    def test_dividend_and_fee(self):
        self.tx(quantity=1, price=100)
        self.tx(side="dividend", price=0.25, trade_date="2026-10-01")
        self.tx(side="fee", price=0.10, trade_date="2026-10-02")
        t = pf.get_state(path=self.db)["totals"]
        self.assertAlmostEqual(t["dividends"], 0.25)
        self.assertAlmostEqual(t["realized"], -0.10)

    def test_day_measured_from_previous_after_hours_end(self):
        self.tx(quantity=10, price=180)
        day = pf.trading_day().strftime("%Y%m%d")
        prev = pf.date.fromordinal(pf.trading_day().toordinal() - 1).strftime("%Y%m%d")
        bars = [{"t": prev + "155900", "close": 217.0}, {"t": prev + "195900", "close": 210.0},
                {"t": prev + "200500", "close": 999.0}, {"t": day + "070000", "close": 888.0}]
        with mock.patch.object(pf, "_cnbc_bars", return_value=bars):
            st = pf.get_state(path=self.db)
        h, t = st["holdings"][0], st["totals"]
        self.assertEqual(h["quote"]["ref_basis"], "post_close")
        self.assertAlmostEqual(h["quote"]["ref_price"], 210.0)        # the 19:59 bar, not later or today's
        self.assertAlmostEqual(h["ref_pnl"], 10 * (213.0 - 210.0))
        self.assertAlmostEqual(h["day_pnl"], h["ref_pnl"])             # the day itself is measured from it
        self.assertAlmostEqual(h["close_pnl"], 10 * (213.0 - 217.0))   # the old move vs the previous regular close
        self.assertEqual(t["ref_basis"], "post_close")
        self.assertAlmostEqual(t["ref_pnl_pct"], 30.0 / 2100.0 * 100)
        # cached for the trading day: no second fetch
        with mock.patch.object(pf, "_cnbc_bars", side_effect=AssertionError("fetched again")):
            self.assertAlmostEqual(pf.get_state(path=self.db)["holdings"][0]["ref_pnl"], 30.0)

    def test_week_measured_from_after_hours_end_before_the_week(self):
        self.assertEqual(pf.week_start(pf.date(2026, 12, 3)), pf.date(2026, 11, 30))
        self.assertEqual(pf.week_start(pf.date(2026, 12, 6)), pf.date(2026, 11, 30))   # Sunday: the week just ended
        self.tx(quantity=10, price=180)
        monday = pf.week_start(pf.trading_day())
        fri = pf.date.fromordinal(monday.toordinal() - 3)
        bars = [{"t": fri.strftime("%Y%m%d") + "195900", "close": 200.0}, {"t": fri.strftime("%Y%m%d") + "200500", "close": 999.0},
                {"t": monday.strftime("%Y%m%d") + "100000", "close": 777.0}]
        with mock.patch.object(pf, "_cnbc_bars", return_value=bars):
            h = pf.get_state(path=self.db)["holdings"][0]
        self.assertEqual(h["week_ref_date"], fri.isoformat())          # last Friday's 19:59 bar, not later ones
        self.assertAlmostEqual(h["week_ref_price"], 200.0)
        self.assertAlmostEqual(h["week_change_pct"], 6.5)
        self.assertAlmostEqual(h["week_pnl"], 10 * (213.0 - 200.0))
        # stored for the week: no second fetch
        with mock.patch.object(pf, "_cnbc_bars", side_effect=AssertionError("fetched again")):
            self.assertAlmostEqual(pf.get_state(path=self.db)["holdings"][0]["week_pnl"], 130.0)

    def test_week_left_out_without_bars(self):
        self.tx(quantity=10, price=180)
        h = pf.get_state(path=self.db)["holdings"][0]
        self.assertIsNone(h["week_change_pct"])
        self.assertIsNone(h["week_pnl"])

    def test_selling_out_puts_the_stock_on_the_watchlist(self):
        self.tx(quantity=10, price=180)
        self.tx(side="sell", quantity=4, price=200, trade_date="2026-09-02")
        self.assertEqual(pf.get_state(path=self.db)["watchlist"], [])          # still held: not watched
        self.tx(side="sell", quantity=6, price=210, trade_date="2026-09-03")
        st = pf.get_state(path=self.db)
        self.assertEqual(st["holdings"], [])
        self.assertEqual([w["symbol"] for w in st["watchlist"]], ["NVDA"])

    def test_selling_out_keeps_an_existing_watch_note(self):
        pf.add_watch("NVDA", "AI leader", self.db)
        self.tx(quantity=10, price=180)
        self.tx(side="sell", quantity=10, price=200, trade_date="2026-09-02")
        w = pf.get_state(path=self.db)["watchlist"]
        self.assertEqual([(x["symbol"], x["note"]) for x in w], [("NVDA", "AI leader")])

    def test_a_failed_sale_adds_nothing(self):
        self.tx(quantity=10, price=180)
        with self.assertRaises(ValueError):
            self.tx(side="sell", quantity=11, price=200, trade_date="2026-09-02")
        self.assertEqual(pf.get_state(path=self.db)["watchlist"], [])

    def test_previous_close_stands_in_without_after_hours_bars(self):
        self.tx(quantity=10, price=180)
        h = pf.get_state(path=self.db)["holdings"][0]
        self.assertEqual(h["quote"]["ref_basis"], "prev_close")
        self.assertAlmostEqual(h["ref_pnl"], h["day_pnl"])

    def test_validation(self):
        for bad in ({"symbol": "12AB"}, {"trade_date": "yesterday"}, {"quantity": 0, "price": 10}, {"side": "short"}):
            with self.assertRaises(ValueError, msg=bad):
                self.tx(**{"quantity": 1, "price": 10, **bad})

    def test_watchlist_excludes_held_symbols_and_rejects_unknown(self):
        pf.add_watch("aapl", path=self.db)
        pf.add_watch("NVDA", path=self.db)
        self.tx(quantity=1, price=100)
        st = pf.get_state(path=self.db)
        self.assertEqual([w["symbol"] for w in st["watchlist"]], ["AAPL"])
        self.assertAlmostEqual(st["watchlist"][0]["day_change"], 2.0)
        pf.add_watch("ZZZZQ", path=self.db)          # accepted at once; the lookup says it does not exist
        bad = [w for w in pf.get_state(path=self.db)["watchlist"] if w["symbol"] == "ZZZZQ"][0]
        self.assertIsNone(bad["quote"]["price"])
        pf.remove_watch("ZZZZQ", path=self.db)
        pf.remove_watch("AAPL", path=self.db)
        self.assertEqual(pf.get_state(path=self.db)["watchlist"], [])

    def test_users_example_average_cost_vs_fifo(self):
        # 100 at $10 (10 sh) + 100 at $8 (12.5 sh) = 22.5 sh for $200; then sell 5 at $9.
        self.tx(quantity=10, price=10)
        self.tx(quantity=12.5, price=8, trade_date="2026-09-02")
        h = pf.get_state(path=self.db)["holdings"][0]
        self.assertAlmostEqual(h["avg_cost"], 200 / 22.5)          # 8.889, not 9
        self.assertAlmostEqual(h["fifo_avg_cost"], 200 / 22.5)     # same until something is sold
        self.tx(side="sell", quantity=5, price=9, trade_date="2026-09-03")
        st = pf.get_state(path=self.db)
        h = st["holdings"][0]
        self.assertAlmostEqual(h["quantity"], 17.5)
        self.assertAlmostEqual(h["avg_cost"], 200 / 22.5)          # the user's rule: unchanged by a sale
        self.assertAlmostEqual(h["fifo_avg_cost"], 150 / 17.5)     # FIFO: the five $10 shares went first -> 8.571
        self.assertAlmostEqual(st["totals"]["realized"], 5 * (9 - 200 / 22.5))
        self.assertAlmostEqual(st["totals"]["fifo_realized"], 5 * (9 - 10))
        # a new buy re-averages both
        self.tx(quantity=2.5, price=12, trade_date="2026-09-04")
        h = pf.get_state(path=self.db)["holdings"][0]
        self.assertAlmostEqual(h["avg_cost"], (17.5 * 200 / 22.5 + 30) / 20)
        self.assertAlmostEqual(h["fifo_avg_cost"], (150 + 30) / 20)

    def test_fifo_sale_spanning_lots(self):
        self.tx(quantity=2, price=10)
        self.tx(quantity=3, price=20, trade_date="2026-09-02")
        self.tx(side="sell", quantity=4, price=25, trade_date="2026-09-03")
        st = pf.get_state(path=self.db)
        self.assertAlmostEqual(st["totals"]["fifo_realized"], 4 * 25 - (2 * 10 + 2 * 20))
        self.assertAlmostEqual(st["holdings"][0]["fifo_avg_cost"], 20)
        self.assertEqual(len(st["holdings"][0]["lots"]), 1)

    def test_entry_by_amount(self):
        self.tx(entry_mode="amount", amount=100, price=10, quantity="")
        self.tx(entry_mode="amount", amount=100, price=8, quantity="", trade_date="2026-09-02")
        h = pf.get_state(path=self.db)["holdings"][0]
        self.assertAlmostEqual(h["quantity"], 22.5)
        self.assertAlmostEqual(h["avg_cost"], 200 / 22.5)
        with self.assertRaises(ValueError):
            self.tx(entry_mode="amount", amount=0, price=8)

    def test_same_request_id_is_saved_once(self):
        ids = [self.tx(quantity=1, price=100, request_id="form-1") for _ in range(3)]
        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(len(pf.get_state(path=self.db, cached_quotes=True)["transactions"]), 1)

    def test_concurrent_sales_cannot_both_pass_the_holding_check(self):
        from concurrent.futures import ThreadPoolExecutor
        self.tx(quantity=1, price=100)

        def sell(i):
            try:
                return self.tx(side="sell", quantity=1, price=110, trade_date="2026-09-02", request_id=f"s{i}")
            except ValueError:
                return None
        with ThreadPoolExecutor(8) as ex:
            ok = [r for r in ex.map(sell, range(8)) if r]
        self.assertEqual(len(ok), 1)

    def test_editing_a_deleted_transaction_says_so(self):
        tid = self.tx(quantity=1, price=100)
        pf.delete_transaction(tid, self.db)
        pf.delete_transaction(tid, self.db)          # a repeated delete is harmless
        with self.assertRaises(ValueError):
            self.tx(id=tid, quantity=2, price=100)

    def cnbc_down(self):
        """CNBC failing (it is asked first since 2026-12-21), so a chart test reaches the Nasdaq fallback;
        today's session is taken as begun so today's daily candle is built."""
        from contextlib import ExitStack
        stack = ExitStack()
        stack.enter_context(mock.patch.object(pf, "_cnbc_chart", side_effect=OSError("cnbc down")))
        stack.enter_context(mock.patch.object(pf, "_cnbc_bars", side_effect=OSError("cnbc down")))
        stack.enter_context(mock.patch.object(pf, "_regular_started", return_value=True))
        stack.enter_context(mock.patch.object(pf, "nasdaq_blocked", return_value=False))
        return stack

    def test_chart_daily_appends_todays_partial_candle_and_caches(self):
        from datetime import datetime, timezone
        today = datetime.now(pf.US_EAST).date()
        # Nasdaq encodes ET wall-clock as UTC: 08:00 is pre-market, 10:00 and 10:05 regular.
        base = int(datetime(today.year, today.month, today.day, tzinfo=timezone.utc).timestamp())
        minutes = {"chart": [{"x": (base + h * 3600 + m * 60) * 1000, "y": y, "w": 100}
                             for h, m, y in ((8, 0, 99.0), (10, 0, 100.0), (10, 1, 103.0), (10, 6, 101.0))],
                   "chartPrevClose": "98.50"}
        hist = {"tradesTable": {"rows": [{"date": "01/02/2026", "open": "$90", "high": "$95", "low": "$89",
                                          "close": "$94", "volume": "1,000"}]}}

        def fake_nasdaq(symbol, endpoint, cls):
            return minutes if endpoint == "chart" else hist if endpoint == "historical" else None
        with mock.patch.object(pf, "_nasdaq", side_effect=fake_nasdaq) as m, self.cnbc_down():
            day = pf.get_chart("NVDA", "1d", self.db)
            self.assertEqual([c["session"] for c in day["candles"]], ["pre", "regular", "regular"])
            self.assertEqual(day["prev_close"], 98.5)
            first = day["candles"][1]
            self.assertEqual((first["open"], first["high"], first["close"]), (100.0, 103.0, 103.0))
            daily = pf.get_chart("NVDA", "1y", self.db)
            self.assertEqual(daily["candles"][0]["time"], "2026-01-02")
            today_bar = daily["candles"][-1]
            self.assertTrue(today_bar["partial"])
            self.assertEqual((today_bar["open"], today_bar["high"], today_bar["close"]), (100.0, 103.0, 101.0))
            calls = m.call_count
            pf.get_chart("NVDA", "1y", self.db)
            self.assertEqual(m.call_count, calls)          # served from the cache
        with self.assertRaises(ValueError):
            pf.get_chart("NVDA", "10y", self.db)

    def test_chart_daily_adds_no_bar_from_the_last_sessions_minutes(self):
        # Before the open, on a weekend or a holiday the intraday bars are the last session's, which the
        # daily bars already end with: no second bar under today's date.
        from datetime import datetime, timedelta, timezone
        last = datetime.now(pf.US_EAST).date() - timedelta(days=1)
        base = int(datetime(last.year, last.month, last.day, tzinfo=timezone.utc).timestamp())
        minutes = {"chart": [{"x": (base + 10 * 3600 + m * 60) * 1000, "y": 100.0 + m, "w": 100} for m in (0, 6)],
                   "chartPrevClose": "98.50"}
        hist = {"tradesTable": {"rows": [{"date": last.strftime("%m/%d/%Y"), "open": "$100", "high": "$106",
                                          "low": "$99", "close": "$106", "volume": "1,000"}]}}

        def fake_nasdaq(symbol, endpoint, cls):
            return minutes if endpoint == "chart" else hist if endpoint == "historical" else None
        with mock.patch.object(pf, "_nasdaq", side_effect=fake_nasdaq), self.cnbc_down():
            daily = pf.get_chart("NVDA", "1y", self.db)
        self.assertEqual([c["time"] for c in daily["candles"]], [last.isoformat()])
        self.assertFalse(daily["candles"][-1].get("partial"))

    def test_regular_session_uses_one_batch_request_and_falls_back_per_symbol(self):
        reply = {"status": {"rCode": 200}, "data": [
            {"symbol": "NVDA", "companyName": "NVIDIA", "lastSalePrice": "$213.50", "netChange": "-3.59",
             "percentageChange": "-1.65%", "assetClass": "STOCKS", "previousClosePrice": 217.09, "marketStatus": "Market Open"},
            {"symbol": "QQQ", "companyName": "Invesco QQQ", "lastSalePrice": "$720.00", "netChange": "1.64",
             "percentageChange": "0.23%", "assetClass": "ETF", "previousClosePrice": 718.36, "marketStatus": "Market Open"}]}
        with mock.patch.object(pf, "session_now", return_value="regular"), \
             mock.patch.object(pf, "fetch_quotes_batch", side_effect=self.real_batch), \
             mock.patch.object(pf, "_get_json", return_value=reply) as batch_call:
            q = pf.get_quotes(["NVDA", "QQQ", "AAPL"], force=True, path=self.db)
        self.assertEqual(batch_call.call_count, 1)
        self.assertEqual((q["NVDA"]["price"], q["NVDA"]["prev_close"], q["NVDA"]["source"]), (213.5, 217.09, "nasdaq-batch"))
        self.assertEqual(q["QQQ"]["asset_class"], "etf")
        self.assertEqual(q["AAPL"]["price"], 250.0)            # not in the batch reply -> per-symbol fetch (fake)

    def test_extended_hours_stay_per_symbol(self):
        with mock.patch.object(pf, "session_now", return_value="post"), \
             mock.patch.object(pf, "fetch_quotes_batch") as batch:
            pf.get_quotes(["NVDA"], force=True, path=self.db)
        batch.assert_not_called()

    def test_holdings_refresh_faster_than_watchlist(self):
        import time as _t
        self.tx(quantity=1, price=100)                  # NVDA held
        pf.add_watch("AAPL", path=self.db)
        pf.get_quotes(["NVDA", "AAPL"], force=True, path=self.db)
        conn = pf._conn(self.db)
        conn.execute("UPDATE quotes SET fetched_at = ?", (_t.time() - 10,))   # both 10 s old
        conn.commit(); conn.close()
        pf._single_last.clear()                         # the TTL is under test here, not the per-symbol throttle
        fetched = []
        with mock.patch.object(pf, "session_now", return_value="regular"), \
             mock.patch.object(pf, "fetch_quote", side_effect=lambda s, *a: fetched.append(s) or fake_quote(s)):
            pf.get_quotes(["NVDA", "AAPL"], path=self.db, ttl_by_symbol={"NVDA": 3, "AAPL": 60})
        self.assertEqual(fetched, ["NVDA"])             # per-symbol TTLs: 10 s is past 3 s, not past 60 s

    def test_a_sale_shows_its_average_cost_and_profit(self):
        self.tx(quantity=10, price=10)
        self.tx(quantity=12.5, price=8, trade_date="2026-09-02")          # average 200 / 22.5
        sale = self.tx(side="sell", quantity=5, price=11, fee=1, trade_date="2026-09-03")
        with mock.patch.object(pf, "fetch_quote", side_effect=lambda s, *a: None):
            txs = {t["id"]: t for t in pf.get_state(path=self.db, cached_quotes=True)["transactions"]}
        self.assertAlmostEqual(txs[sale]["sale_avg_cost"], 200 / 22.5)
        self.assertAlmostEqual(txs[sale]["sale_profit"], 5 * (11 - 200 / 22.5) - 1)
        self.assertNotIn("sale_profit", next(t for i, t in txs.items() if i != sale))

    def test_saving_a_sale_does_not_push_to_the_budget(self):
        with mock.patch("urllib.request.urlopen") as url:
            self.tx(quantity=10, price=10)
            self.tx(side="sell", quantity=5, price=11, trade_date="2026-09-03", budget_sync="1")
        url.assert_not_called()

    def test_extended_hours_print_outside_the_quote_uses_the_midpoint(self):
        self.assertEqual(pf._sane_extended_price(399.55, "post", 430.00, 430.50), (430.25, "mid"))
        self.assertEqual(pf._sane_extended_price(430.40, "post", 430.00, 430.50), (430.40, "last"))
        self.assertEqual(pf._sane_extended_price(399.55, "regular", 430.00, 430.50), (399.55, "last"))
        self.assertEqual(pf._sane_extended_price(399.55, "post", 380.0, 440.0), (399.55, "last"))   # too wide to judge

    def test_unconfirmed_jump_waits_for_a_second_sighting(self):
        old = {"price": 430.4, "session": "post"}
        first = pf._hold_back_jump({"price": 399.5, "session": "post", "price_basis": "last"}, old)
        self.assertEqual((first["price"], first["pending_jump"]), (430.4, 399.5))
        second = pf._hold_back_jump({"price": 399.9, "session": "post", "price_basis": "last"}, first)
        self.assertEqual(second["price"], 399.9)                    # it repeated: a real move
        back = pf._hold_back_jump({"price": 430.2, "session": "post", "price_basis": "last"}, first)
        self.assertEqual(back["price"], 430.2)                      # the spike never came back

    def test_minute_spikes_are_dropped_but_real_moves_kept(self):
        pts = [(i, p, 1) for i, p in enumerate([429.15, 429.17, 411.51, 429.68, 430.46, 429.9])]
        self.assertNotIn(411.51, [p[1] for p in pf._drop_spikes(pts)])
        step = [(i, p, 1) for i, p in enumerate([100, 100.1, 100, 106, 106.2, 106.1, 106.3])]
        self.assertEqual(len(pf._drop_spikes(step)), len(step))

    def test_frozen_nasdaq_replica_is_detected(self):
        live = {"marketStatus": "Open", "primaryData": {"lastSalePrice": "$91.32", "bidPrice": "$91.32", "askPrice": "$91.33"}}
        frozen = {"marketStatus": "Open", "primaryData": {"lastSalePrice": "$91.215", "bidPrice": "N/A", "askPrice": "N/A"}}
        after = {"marketStatus": "After-Hours", "primaryData": {"lastSalePrice": "$91.2", "bidPrice": "N/A", "askPrice": "N/A"}}
        self.assertFalse(pf._frozen_reply(live))
        self.assertTrue(pf._frozen_reply(frozen))
        self.assertFalse(pf._frozen_reply(after))             # thin extended hours may lack a quote

    def test_future_dated_replica_is_detected_in_every_session(self):
        # TSM in pre-market on 2026-11-03: yesterday's close, a wrong change, dated "Apr 2, 2027"
        bad = {"marketStatus": "Closed", "primaryData": {"lastSalePrice": "$398.63", "netChange": "-7.50", "lastTradeTimestamp": "Apr 2, 2027",
                                                         "bidPrice": "N/A", "askPrice": "N/A"}, "secondaryData": None}
        pre = {"marketStatus": "Pre-Market", "primaryData": {"lastSalePrice": "$401.95", "netChange": "+3.32",
                                                             "lastTradeTimestamp": "Nov 3, 2026 5:39 AM ET", "bidPrice": "$401.86", "askPrice": "$402.34"}}
        closed = {"marketStatus": "Closed", "primaryData": {"lastSalePrice": "$398.63", "lastTradeTimestamp": "Nov 2, 2026",
                                                            "bidPrice": "N/A", "askPrice": "N/A"}}
        with mock.patch.object(pf, "datetime", wraps=pf.datetime) as dt:
            dt.now.return_value = pf.datetime(2026, 11, 3, 5, 40, tzinfo=pf.US_EAST)
            self.assertTrue(pf._frozen_reply(bad))
            self.assertFalse(pf._frozen_reply(pre))
            self.assertFalse(pf._frozen_reply(closed))           # last night's close is a real price
            calls = iter([bad, bad, pre])
            with mock.patch.object(pf, "_nasdaq", lambda sym, ep, cls: next(calls) if ep == "info" else None), \
                 mock.patch.object(pf, "session_now", return_value="pre"):
                self.assertEqual(REAL_FETCH_QUOTE("TSM", "stocks", known_prev_close=398.63)["price"], 401.95)
            rows = {"status": {"rCode": 200}, "data": [
                {"symbol": "TSM", "lastSalePrice": "$398.63", "lastTradeTimestamp": "Apr 2, 2027", "marketStatus": "Closed"},
                {"symbol": "MU", "lastSalePrice": "$857.50", "lastTradeTimestamp": "Nov 3, 2026 5:41 AM ET", "marketStatus": "Pre Market"}]}
            with mock.patch.object(pf, "_get_json", return_value=rows):
                self.assertEqual(sorted(self.real_batch([("TSM", "stocks"), ("MU", "stocks")])), ["MU"])

    def _nasdaq_replies(self, status, secondary=None, primary_change="+0.61"):
        info = {"marketStatus": status, "companyName": "Intel",
                "primaryData": {"lastSalePrice": "$86.10", "netChange": primary_change,
                                "bidPrice": "$86.05", "askPrice": "$86.15"},
                "secondaryData": secondary}
        summary = {"summaryData": {"PreviousClose": {"value": "$92.96"}}}      # the 10-21 close, stale
        return lambda symbol, endpoint, cls: info if endpoint == "info" else summary

    def test_baseline_comes_from_the_info_reply_not_the_stale_summary(self):
        # 2026-10-23: some summary replies still said 92.96 (10-21) while 10-22 closed at 85.49.
        cases = [("Pre-Market", {"lastSalePrice": "$85.49", "netChange": "-7.47"}, "+0.61", 85.49),
                 ("Open", None, "+0.61", 85.49),
                 ("After-Hours", {"lastSalePrice": "$86.96", "netChange": "+1.47"}, "-0.86", 85.49)]
        for status, secondary, change, want in cases:
            with self.subTest(status), \
                 mock.patch.object(pf, "_nasdaq", side_effect=self._nasdaq_replies(status, secondary, change)):
                self.assertEqual(REAL_FETCH_QUOTE("INTC", "stocks")["prev_close"], want)
                self.assertEqual(REAL_FETCH_QUOTE("INTC", "stocks", known_prev_close=92.96)["prev_close"], want)

    def test_premarket_baseline_ignores_a_stale_secondary_close(self):
        # GOOGL 2026-10-26 pre-market: the same primary pair, secondaryData alternating between replicas
        for secondary in ({"lastSalePrice": "$320.21", "netChange": "-4.01"}, {"lastSalePrice": "$322.35", "netChange": "+2.14"}):
            with self.subTest(secondary["lastSalePrice"]):
                self.assertEqual(pf._prev_close_from_info("pre", {"lastSalePrice": "$321.9999", "netChange": "+1.7899"}, secondary), 320.21)
        self.assertEqual(pf._prev_close_from_info("pre", {"lastSalePrice": "$321.99", "netChange": "N/A"},
                                                  {"lastSalePrice": "$320.21"}), 320.21)   # no change in the reply: the fallback

    def test_previous_close_read_while_closed_is_not_reused(self):
        with mock.patch.object(pf, "_nasdaq", side_effect=self._nasdaq_replies("Closed")):
            q = REAL_FETCH_QUOTE("INTC", "stocks")
        self.assertEqual(q["prev_close"], 92.96)                   # only the summary to go by
        self.assertIsNone(q["prev_close_date"])

    def _closed_replies(self, ext_date="Oct 28, 2026", trades=("$292.5", "$292.5", "$292.4985")):
        # GOOGL 2026-10-28 21:12 ET: info back on the regular close, the after-hours last on the extended page
        info = {"marketStatus": "Closed", "companyName": "Alphabet",
                "primaryData": {"lastSalePrice": "$324.89", "netChange": "+4.31", "percentageChange": "+1.34%",
                                "lastTradeTimestamp": "Oct 28, 2026"}, "secondaryData": None}
        ext = {"lastUpdateInfo": [f"Data last updated {ext_date} 08:00 PM ET.", "This page will resume updating on Oct 29, 2026 04:00 PM ET."],
               "infoTable": {"rows": [{"consolidated": "$292.5 -28.08 (-8.76%)"}]},
               "tradeDetailTable": {"rows": [{"time": "19:59:59", "price": p, "shareVolume": "10"} for p in trades]}}
        summary = {"summaryData": {"PreviousClose": {"value": "$320.58"}}}
        return lambda symbol, endpoint, cls: {"info": info, "extended-trading": ext}.get(endpoint, summary)

    def test_closed_market_shows_the_last_after_hours_price(self):
        with mock.patch.object(pf, "session_now", return_value="closed"), \
             mock.patch.object(pf, "_nasdaq", side_effect=self._closed_replies()):
            q = REAL_FETCH_QUOTE("GOOGL", "stocks")
        self.assertEqual(q["session"], "closed")                   # no polling overnight
        self.assertEqual((q["price"], q["price_basis"], q["regular_price"]), (292.5, "post_close", 324.89))
        self.assertEqual(q["prev_close"], 320.58)                  # the day still runs from the close before
        self.assertAlmostEqual(q["session_change"], -32.39)

    def test_after_hours_odd_lot_print_does_not_set_the_closed_price(self):
        with mock.patch.object(pf, "session_now", return_value="closed"), \
             mock.patch.object(pf, "_nasdaq", side_effect=self._closed_replies(trades=("$270.00", "$292.5", "$292.4"))):
            self.assertEqual(REAL_FETCH_QUOTE("GOOGL", "stocks")["price"], 292.4)

    def test_after_hours_page_from_another_day_is_ignored(self):
        with mock.patch.object(pf, "session_now", return_value="closed"), \
             mock.patch.object(pf, "_nasdaq", side_effect=self._closed_replies(ext_date="Oct 27, 2026")):
            q = REAL_FETCH_QUOTE("GOOGL", "stocks")
        self.assertEqual((q["price"], q["price_basis"]), (324.89, "last"))

    def test_closed_nasdaq_info_behind_extended_trading_is_rejected_as_stale(self):
        # 2026-11-20 21:03 ET: Nasdaq info returned Nov 19 while extended-trading had Nov 20's post-close
        with mock.patch.object(pf, "session_now", return_value="closed"), \
             mock.patch.object(pf, "_nasdaq", side_effect=self._closed_replies(ext_date="Oct 29, 2026")):
            with self.assertRaises(pf.StaleQuote):
                REAL_FETCH_QUOTE("GOOGL", "stocks")

    def test_closed_cnbc_keeps_final_after_hours_price_overnight_and_weekends(self):
        from datetime import datetime
        payload = {"FormattedQuoteResult": {"FormattedQuote": [{
            "symbol": "INTC", "code": "0", "name": "Intel Corp",
            "last": "51.28", "change": "-4.44", "change_pct": "-7.97",
            "last_time": "2026-11-20T16:15:00.000-0500", "curmktstatus": "POST_MKT", "volume": "187683467",
            "ExtendedMktQuote": {"type": "POST_MKT", "last": "53.03", "change": "+1.75", "change_pct": "+3.42",
                                 "last_time": "2026-11-20T19:59:56.599-0500"},
        }]}}
        sat = datetime(2026, 11, 21, 10, 0, tzinfo=pf.US_EAST)
        with mock.patch.object(pf, "session_now", return_value="closed"), \
             mock.patch.object(pf, "_get_json", return_value=payload), \
             mock.patch.object(pf, "datetime") as mock_dt:
            mock_dt.now.return_value = sat
            mock_dt.strptime = datetime.strptime
            q = REAL_FETCH_CNBC([("INTC", "stocks")])["INTC"]
        self.assertEqual((q["price"], q["regular_price"], q["prev_close"], q["price_basis"]), (53.03, 51.28, 55.72, "post_close"))
        self.assertEqual((q["session"], q["session_change"], q["session_change_pct"]), ("closed", 1.75, 3.42))

    def test_closed_session_refreshes_pre_2000_quote_via_cnbc_first(self):
        from datetime import datetime
        pre_close_ts = datetime(2026, 11, 20, 19, 59, 30, tzinfo=pf.US_EAST).timestamp()
        after_close_ts = datetime(2026, 11, 20, 20, 0, 10, tzinfo=pf.US_EAST).timestamp()
        conn = pf._conn(self.db)
        conn.execute("INSERT INTO quotes(symbol, asset_class, data, fetched_at) VALUES (?, ?, ?, ?)",
                     ("INTC", "stocks", json.dumps({"symbol": "INTC", "asset_class": "stocks", "price": 52.8, "session": "post"}), pre_close_ts))
        conn.commit(); conn.close()
        cnbc_final = {"INTC": {"symbol": "INTC", "asset_class": "stocks", "name": "Intel", "price": 53.03,
                               "regular_price": 51.28, "prev_close": 55.72, "session": "closed",
                               "price_basis": "post_close", "source": "cnbc"}}
        with mock.patch.object(pf, "session_now", return_value="closed"), \
             mock.patch.object(pf, "_post_close_cutoff", return_value=datetime(2026, 11, 20, 20, 0, tzinfo=pf.US_EAST).timestamp()), \
             mock.patch.object(pf.time, "time", return_value=after_close_ts), \
             mock.patch.object(pf, "fetch_quotes_cnbc", return_value=cnbc_final) as c:
            out = pf.get_quotes(["INTC"], force=False, path=self.db)
        self.assertEqual(c.call_count, 1)
        self.assertEqual((out["INTC"]["price"], out["INTC"]["price_basis"]), (53.03, "post_close"))

    def test_batch_row_with_volume_going_backwards_is_refetched(self):
        pf.get_quotes(["NVDA"], force=True, path=self.db)
        conn = pf._conn(self.db)
        q = json.loads(conn.execute("SELECT data FROM quotes WHERE symbol='NVDA'").fetchone()[0])
        conn.execute("UPDATE quotes SET data = ?", (json.dumps({**q, "volume": 13_700_000}),))
        conn.commit(); conn.close()
        stale_row = {"NVDA": {"symbol": "NVDA", "price": 91.215, "volume": 10_644_128, "session": "regular", "asset_class": "stocks"}}
        with mock.patch.object(pf, "session_now", return_value="regular"), \
             mock.patch.object(pf, "fetch_quotes_batch", return_value=stale_row):
            out = pf.get_quotes(["NVDA"], force=True, path=self.db)
        self.assertEqual(out["NVDA"]["price"], 213.0)          # the per-symbol fetch (fake) won, not 91.215


    def test_chart_comes_from_cnbc_while_nasdaq_is_blocked(self):
        day = "20261218"
        bars = [{"t": day + "040000", "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.5, "volume": 100.0},
                {"t": day + "093000", "open": 10.5, "high": 12.0, "low": 10.4, "close": 11.8, "volume": 900.0}]
        with mock.patch.object(pf, "nasdaq_blocked", return_value=True), \
             mock.patch.object(pf, "_intraday", side_effect=AssertionError("Nasdaq must not be asked")), \
             mock.patch.object(pf, "_cnbc_chart", return_value=bars), \
             mock.patch.object(pf, "_cnbc_bars", return_value=bars):
            out = pf.get_chart("NVDA", "1d", path=self.db)
        self.assertEqual(out["source"], "cnbc")
        self.assertEqual(out["axis"]["day"], "2026-12-18")
        self.assertEqual([c["session"] for c in out["candles"]], ["pre", "regular"])
        self.assertEqual(out["candles"][1]["high"], 12.0)

    def test_pre_market_asks_cnbc_first_and_nasdaq_only_for_what_it_lacks(self):
        fetched = []
        cnbc = {"NVDA": {**fake_quote("NVDA"), "price": 200.0, "source": "cnbc"}}
        with mock.patch.object(pf, "session_now", return_value="pre"), \
             mock.patch.object(pf, "fetch_quotes_cnbc", return_value=cnbc) as c, \
             mock.patch.object(pf, "fetch_quote", side_effect=lambda s, *a: fetched.append(s) or fake_quote(s)):
            out = pf.get_quotes(["NVDA", "AAPL"], force=True, path=self.db)
        self.assertEqual(c.call_count, 1)                # one request for both symbols
        self.assertEqual(out["NVDA"]["price"], 200.0)
        self.assertEqual(fetched, ["AAPL"])

    def test_per_symbol_nasdaq_requests_are_capped_and_the_rest_go_to_cnbc(self):
        syms = [f"S{i}" for i in range(10)]
        fetched = []
        quote = lambda s: {"symbol": s, "asset_class": "stocks", "name": s, "price": 10.0, "session": "regular"}  # noqa: E731
        with mock.patch.object(pf, "session_now", return_value="regular"), \
             mock.patch.object(pf, "fetch_quote", side_effect=lambda s, *a: fetched.append(s) or quote(s)), \
             mock.patch.object(pf, "fetch_quotes_cnbc", side_effect=lambda items: {s: {**quote(s), "source": "cnbc"} for s, _ in items}) as c:
            out = pf.get_quotes(syms, force=True, path=self.db)
            self.assertEqual(len(fetched), pf.SINGLE_MAX_PER_ROUND)
            self.assertEqual(sorted(s for s, _ in c.call_args[0][0]), sorted(set(syms) - set(fetched)))
            self.assertTrue(all(out[s]["price"] for s in syms))
            fetched.clear()
            pf.get_quotes(syms[:1], force=True, path=self.db)   # asked again within SINGLE_MIN_SECONDS
            self.assertEqual(fetched, [])

    def test_explicit_lot_allocation_swing_profit_statuses_and_invariants(self):
        # User's exact scenario: 10 sh @ $106 + 20 sh @ $73.14, then sell 20 @ $85 closing the $73.14 lot.
        b_high = self.tx(symbol="NVDA", quantity=10, price=106.0, trade_date="2026-10-20")
        b_low = self.tx(symbol="NVDA", quantity=20, price=73.14, trade_date="2026-10-29")
        sale = self.tx(
            symbol="NVDA", side="sell", entry_mode="lots", price=85.0, trade_date="2026-10-30",
            lot_allocations=[{"buy_id": b_low, "quantity": 20}],
        )
        st = pf.get_state(path=self.db)
        h = st["holdings"][0]
        by_id = {bo["id"]: bo for bo in h["buy_orders"]}

        # Selected low lot is closed with +$237.20 swing profit; high lot stays open
        self.assertEqual(by_id[b_low]["status"], "closed")
        self.assertAlmostEqual(by_id[b_low]["open_qty"], 0.0)
        self.assertAlmostEqual(by_id[b_low]["closed_qty"], 20.0)
        self.assertAlmostEqual(by_id[b_low]["realized_pnl"], 20 * (85.0 - 73.14))
        self.assertEqual(by_id[b_high]["status"], "open")
        self.assertAlmostEqual(by_id[b_high]["open_qty"], 10.0)

        # Strict FIFO view on the same buy orders shows the opposite (oldest 10 closed + 10 of second lot)
        self.assertEqual(by_id[b_high]["fifo_status"], "closed")
        self.assertEqual(by_id[b_low]["fifo_status"], "partial")
        self.assertAlmostEqual(by_id[b_low]["fifo_open_qty"], 10.0)

        # Headline Mine avg_cost and Irish CGT FIFO avg_cost are completely unaffected by custom lot choice
        expected_avg = (10 * 106.0 + 20 * 73.14) / 30.0
        self.assertAlmostEqual(h["avg_cost"], expected_avg)
        self.assertAlmostEqual(h["fifo_avg_cost"], 73.14)
        self.assertAlmostEqual(h["open_lots_avg"], 106.0)
        self.assertAlmostEqual(h["swing_realized"], 237.20)
        # Net cash breakeven drops from $106.00 to $82.28 thanks to the +$237.20 swing gain
        self.assertAlmostEqual(h["breakeven_price"], (1060.0 + 1462.80 - 1700.0) / 10.0)

        # Fundamental conservation law: unrealized + realized is identical across all 3 accounting views
        self.assertAlmostEqual(h["open_lots_unrealized"] + h["swing_realized"], h["unrealized"] + h["realized"])
        self.assertAlmostEqual(h["fifo_unrealized"] + h["fifo_realized"], h["unrealized"] + h["realized"])

        # Editing the sale's note without passing lot_allocations preserves custom lot selection
        pf.save_transaction({
            "id": sale, "symbol": "NVDA", "side": "sell", "trade_date": "2026-10-30",
            "quantity": 20, "price": 85.0, "fee": 0, "note": "swing profit",
        }, self.db)
        h2 = pf.get_state(path=self.db)["holdings"][0]
        self.assertAlmostEqual(h2["swing_realized"], 237.20)

        # Explicitly clearing lot_allocations=[] reverts that sale back to FIFO
        pf.save_transaction({
            "id": sale, "symbol": "NVDA", "side": "sell", "trade_date": "2026-10-30",
            "quantity": 20, "price": 85.0, "fee": 0, "note": "revert fifo", "lot_allocations": [],
        }, self.db)
        h3 = pf.get_state(path=self.db)["holdings"][0]
        self.assertAlmostEqual(h3["swing_realized"], h3["fifo_realized"])

    def test_partial_multi_lot_close_fractional_dust_and_validation(self):
        b1 = self.tx(symbol="NVDA", entry_mode="amount", amount=1000, price=137.54376278, quantity="", trade_date="2026-10-20")
        b2 = self.tx(symbol="NVDA", quantity=20, price=73.14, trade_date="2026-10-29")
        st0 = pf.get_state(path=self.db)
        q1 = next(bo["open_qty"] for bo in st0["holdings"][0]["buy_orders"] if bo["id"] == b1)

        # Over-allocating beyond b2's open shares is rejected and rolled back
        with self.assertRaises(ValueError):
            self.tx(
                symbol="NVDA", side="sell", entry_mode="lots", price=85.0, trade_date="2026-10-30",
                lot_allocations=[{"buy_id": b2, "quantity": 20.5}],
            )

        # Closing 100% of 8-decimal fractional lot b1 + 8 shares of b2 in a single sale
        self.tx(
            symbol="NVDA", side="sell", entry_mode="lots", price=150.0, fee=2.0, trade_date="2026-10-30",
            lot_allocations=[{"buy_id": b1, "quantity": q1}, {"buy_id": b2, "quantity": 8}],
        )
        h = pf.get_state(path=self.db)["holdings"][0]
        by_id = {bo["id"]: bo for bo in h["buy_orders"]}
        self.assertEqual(by_id[b1]["status"], "closed")
        self.assertEqual(by_id[b1]["open_qty"], 0.0)
        self.assertEqual(by_id[b2]["status"], "partial")
        self.assertAlmostEqual(by_id[b2]["open_qty"], 12.0)
        self.assertAlmostEqual(by_id[b2]["closed_qty"], 8.0)

        # Deleting a buy order explicitly referenced by a sale is refused and rolled back
        with self.assertRaises(ValueError):
            pf.delete_transaction(b2, self.db)


if __name__ == "__main__":
    unittest.main()


class OvernightCnbcTest(unittest.TestCase):
    """CNBC quotes in the overnight session (23-hour trading from Sunday 2026-12-06 21:00 ET)."""

    def _quote(self, now, session, ext, last_time="2026-12-04T16:00:00.000-0500"):
        from datetime import datetime
        payload = {"FormattedQuoteResult": {"FormattedQuote": [{
            "symbol": "NVDA", "code": "0", "name": "NVIDIA", "last": "138.81", "change": "-11.76",
            "change_pct": "-7.81", "last_time": last_time, "curmktstatus": "POST_MKT", "volume": "286231184",
            "ExtendedMktQuote": ext}]}}
        with mock.patch.object(pf, "session_now", return_value=session), \
             mock.patch.object(pf, "_get_json", return_value=payload), \
             mock.patch.object(pf, "datetime") as mock_dt:
            mock_dt.side_effect = lambda *a, **k: datetime(*a, **k)
            mock_dt.now.return_value = now
            mock_dt.strptime = datetime.strptime
            return REAL_FETCH_CNBC([("NVDA", "stocks")])["NVDA"]

    def _et(self, *args):
        from datetime import datetime
        return datetime(*args, tzinfo=pf.US_EAST)

    def test_a_night_trade_is_the_price(self):
        ext = {"type": "OVERNIGHT", "last": "135.10", "change": "-3.71", "change_pct": "-2.67",
               "last_time": "2026-12-06T21:40:12.000-0500"}
        q = self._quote(self._et(2026, 12, 6, 22, 0), "overnight", ext)
        self.assertEqual((q["price"], q["session"], q["price_basis"]), (135.10, "overnight", "last"))
        self.assertEqual((q["regular_price"], q["prev_close"]), (138.81, 138.81))   # Monday's baseline: Friday's close
        self.assertEqual(q["session_change_pct"], -2.67)

    def test_before_the_first_night_trade_the_after_hours_close_stands(self):
        ext = {"type": "POST_MKT", "last": "133.62", "change": "-5.19", "change_pct": "-3.74",
               "last_time": "2026-12-04T19:59:56.000-0500"}
        q = self._quote(self._et(2026, 12, 6, 21, 5), "overnight", ext)
        self.assertEqual((q["price"], q["price_basis"]), (133.62, "post_close"))

    def test_a_stale_extended_quote_from_before_the_evening_is_ignored(self):
        # 2026-12-06 afternoon: Friday's pre-market quote, dated Saturday, bare dates only
        ext = {"type": "PRE_MKT", "last": "341.60", "change": "-5.25", "change_pct": "-1.51%", "last_time": "2026-12-05"}
        q = self._quote(self._et(2026, 12, 6, 21, 30), "overnight", ext, last_time="2026-12-04")
        self.assertEqual((q["price"], q["price_basis"]), (138.81, "last"))

    def test_pre_market_keeps_the_nights_last_trade_until_its_own_first(self):
        ext = {"type": "OVERNIGHT", "last": "136.00", "change": "-2.81", "change_pct": "-2.02",
               "last_time": "2026-12-07T03:58:00.000-0500"}
        q = self._quote(self._et(2026, 12, 7, 4, 1), "pre", ext)
        self.assertEqual((q["price"], q["session"]), (136.00, "pre"))


class FastWindowTest(unittest.TestCase):
    """10:00-22:00 Dublin: every 5 s in any trading session (asked 2026-10-22)."""

    def at(self, hh, mm=0):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        return datetime(2026, 10, 22, hh, mm, tzinfo=ZoneInfo("Europe/Dublin"))

    def test_regular_inside_the_window_is_5s_pre_and_post_keep_30s(self):
        self.assertEqual(pf.refresh_interval("regular", pf.REFRESH_SECONDS, self.at(10)), 5)
        self.assertEqual(pf.refresh_interval("regular", pf.WATCH_TTL, self.at(21, 59)), 5)
        for session in ("pre", "post"):            # 2026-11-10: 5 s pre-market got the client blocked by Nasdaq
            self.assertEqual(pf.refresh_interval(session, pf.REFRESH_SECONDS, self.at(10)), 30)
            self.assertEqual(pf.refresh_interval(session, pf.WATCH_TTL, self.at(21, 59)), 30)

    def test_outside_the_window_the_session_table_applies(self):
        self.assertEqual(pf.refresh_interval("pre", pf.REFRESH_SECONDS, self.at(9, 30)), 30)
        self.assertEqual(pf.refresh_interval("post", pf.REFRESH_SECONDS, self.at(22, 0)), 30)
        self.assertIsNone(pf.refresh_interval("closed", pf.REFRESH_SECONDS, self.at(12)))   # weekend / holiday


class ChartCacheLockResilienceTest(unittest.TestCase):
    def test_get_chart_returns_data_when_cache_write_locked(self):
        import sqlite3
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        candles = [{"time": 1796011200, "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.5, "volume": 100.0, "session": "regular"}]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "m.db"
            pf.init_db(db_path)
            with patch.object(pf, "nasdaq_blocked", return_value=False), \
                 patch.object(pf, "_intraday_cnbc", return_value={"candles": candles, "prev_close": 10.0, "day": None}), \
                 patch.object(pf, "ref_prices", return_value={}), \
                 patch.object(pf, "_write_conn", side_effect=sqlite3.OperationalError("database is locked")):
                res = pf.get_chart("NVDA", "1d", path=db_path)
            self.assertFalse(res["cached"])
            self.assertEqual(res["candles"], candles)


class NasdaqStallTest(unittest.TestCase):
    """2026-12-17: Nasdaq let requests hang instead of refusing them; a timeout or dropped connection
    pauses it like a 403 does, so a refresh round goes straight to CNBC."""
    URL = "https://api.nasdaq.com/api/quote/NVDA/info?assetclass=stocks"

    def setUp(self):
        pf._nasdaq_block.update(until=0.0, stalls=0)
        self.addCleanup(pf._nasdaq_block.update, until=0.0, stalls=0)

    def test_a_timeout_pauses_nasdaq_and_the_next_request_is_not_sent(self):
        import urllib.error
        for err in (TimeoutError("The read operation timed out"), urllib.error.URLError("reset"),
                    ConnectionResetError("reset")):
            pf._nasdaq_block["until"] = 0.0
            with mock.patch("urllib.request.urlopen", side_effect=err) as op:
                with self.assertRaises(type(err)):
                    pf._get_json(self.URL)
                self.assertTrue(pf.nasdaq_blocked())
                self.assertGreater(pf._nasdaq_block["until"] - __import__("time").time(), pf.NASDAQ_BLOCK_SECONDS)
                with self.assertRaises(pf.NasdaqBlocked):
                    pf._get_json(self.URL)
                self.assertEqual(op.call_count, 1)

    def test_a_not_found_is_an_answer_not_a_stall(self):
        import urllib.error
        err = urllib.error.HTTPError(self.URL, 404, "Not Found", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=err):
            with self.assertRaises(urllib.error.HTTPError):
                pf._get_json(self.URL)
        self.assertFalse(pf.nasdaq_blocked())

    def test_a_cnbc_timeout_does_not_pause_nasdaq(self):
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("slow")):
            with self.assertRaises(TimeoutError):
                pf._get_json("https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol?symbols=NVDA")
        self.assertFalse(pf.nasdaq_blocked())

    def test_stalling_again_after_a_pause_doubles_it_and_an_answer_resets_it(self):
        """2026-12-21: four days of stalls; a retry every 30 minutes cost a quote round or a chart 10-20 s."""
        import time
        import urllib.error

        def stall():
            pf._nasdaq_block["until"] = 0.0          # the last pause has run out
            with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("slow")):
                with self.assertRaises(TimeoutError):
                    pf._get_json(self.URL)
            return round((pf._nasdaq_block["until"] - time.time()) / 60)
        self.assertEqual([stall(), stall(), stall()], [30, 60, 120])
        until = pf._nasdaq_block["until"]
        pf._nasdaq_stalled()                          # a request already waiting when the pause began
        self.assertEqual(pf._nasdaq_block["until"], until)
        pf._nasdaq_block["until"] = 0.0
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError(self.URL, 404, "Not Found", {}, None)):
            with self.assertRaises(urllib.error.HTTPError):
                pf._get_json(self.URL)
        self.assertEqual(stall(), 30)
        pf._nasdaq_block["stalls"] = 10
        self.assertEqual(stall(), pf.NASDAQ_STALL_MAX_SECONDS // 60)


class ChartIntervalsAndRefreshTest(unittest.TestCase):
    """2026-12-21: finer bars for the page from CNBC's quote-page charts, the 1D chart's whole-day axis
    with its four sessions, and an expired chart served at once while it refreshes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / "c.db"
        pf.init_db(self.db)
        for name, value in (("nasdaq_blocked", True), ("ref_prices", {})):
            p = mock.patch.object(pf, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        pf._chart_refreshing.clear()
        pf._chart_refresh_failed.clear()
        self.addCleanup(pf._chart_refresh_failed.clear)

    @staticmethod
    def bar(t, close, volume=10.0):
        return {"t": t, "open": close, "high": close + 1, "low": close - 1, "close": close, "volume": volume}

    @staticmethod
    def hm(ts):
        from datetime import datetime, timezone
        return datetime.fromtimestamp(ts, timezone.utc).strftime("%m-%d %H:%M")

    def expire(self):
        import sqlite3
        conn = sqlite3.connect(self.db)
        conn.execute("UPDATE charts SET fetched_at = fetched_at - 86400")
        conn.commit()
        conn.close()

    def wait_for_refreshes(self):
        import time
        for _ in range(250):
            if not pf._chart_refreshing:
                return
            time.sleep(0.02)
        self.fail("background chart refresh did not finish")

    def test_the_day_axis_runs_from_the_overnight_open_to_the_end_of_after_hours(self):
        ax = pf._day_axis(pf.date(2026, 12, 21))           # a Monday: its overnight opens Sunday 21:00
        self.assertEqual([(s["session"], self.hm(s["start"]), self.hm(s["end"])) for s in ax["sessions"]],
                         [("overnight", "12-20 21:00", "12-21 04:00"), ("pre", "12-21 04:00", "12-21 09:30"),
                          ("regular", "12-21 09:30", "12-21 16:00"), ("post", "12-21 16:00", "12-21 20:00")])
        early = pf._day_axis(pf.date(2026, 12, 24))         # 13:00 close, after-hours to 17:00
        self.assertEqual((self.hm(early["sessions"][2]["end"]), self.hm(early["end"])), ("12-24 13:00", "12-24 17:00"))

    def test_bars_get_their_session_and_a_stray_print_on_a_closed_day_is_dropped(self):
        bars = [self.bar("20261220200000", 1),            # Sunday 20:00, before the overnight opens
                self.bar("20261220210000", 2), self.bar("20261221040000", 3), self.bar("20261221093000", 4),
                self.bar("20261221160000", 5), self.bar("20261224140000", 6)]   # after the 13:00 early close
        c = pf._as_candles(bars)
        self.assertEqual([x["session"] for x in c], ["overnight", "pre", "regular", "post", "post"])
        self.assertEqual(pf._ts_day(c[0]["time"]), pf.date(2026, 12, 21))
        folded = pf._fold(pf._as_candles([self.bar(f"20261221{t}00", i) for i, t in enumerate(("0925", "0926", "0929", "0930", "0931"))]), 5)
        self.assertEqual([(x["session"], x["open"], x["close"], x["volume"]) for x in folded],
                         [("pre", 0, 2, 30.0), ("regular", 3, 4, 20.0)])

    def test_1d_comes_from_cnbcs_day_chart_in_1_or_5_minute_bars_with_its_axis(self):
        bars = [self.bar("20261217210000", 1), self.bar("20261218093000", 2), self.bar("20261218093100", 3),
                self.bar("20261218093500", 4)]
        with mock.patch.object(pf, "_cnbc_chart", return_value=bars) as chart, \
             mock.patch.object(pf, "_cnbc_bars", side_effect=AssertionError("dated bars not needed")):
            fine = pf.get_chart("NVDA", "1d", self.db, interval="1min")
            default = pf.get_chart("NVDA", "1d", self.db)
        self.assertEqual(chart.call_args[0], ("NVDA", "1D"))
        self.assertEqual((fine["interval"], len(fine["candles"])), ("1min", 4))
        self.assertEqual((default["interval"], [c["close"] for c in default["candles"]]), ("5min", [1, 3, 4]))
        self.assertEqual(fine["axis"]["day"], "2026-12-18")
        self.assertEqual(fine["axis"]["start"], fine["candles"][0]["time"])     # 21:00 the evening before

    def test_the_week_is_the_last_five_trading_days(self):
        bars = [self.bar("20261211163000", 1),            # the Friday before: a sixth day, left out
                self.bar("20261213200000", 2),            # a stray Sunday print
                self.bar("20261213210000", 3)]            # Monday's overnight session
        bars += [self.bar(f"202612{d}100000", 10 + d) for d in (15, 16, 17, 18)]
        with mock.patch.object(pf, "_cnbc_chart", return_value=bars):
            w = pf.get_chart("NVDA", "1w", self.db)
        self.assertEqual(sorted({pf._ts_day(c["time"]).isoformat() for c in w["candles"]}),
                         ["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"])
        self.assertEqual((w["interval"], self.hm(w["candles"][0]["time"])), ("5min", "12-13 21:00"))

    def test_internal_callers_keep_daily_bars_and_the_page_gets_finer_ones_under_their_own_key(self):
        import sqlite3
        today = pf.datetime.now(pf.US_EAST).date()
        daily = [self.bar(pf.date.fromordinal(today.toordinal() - k).strftime("%Y%m%d") + "000000", 100 + k) for k in (3, 2)]
        half_hours = [self.bar("20261218093000", 1), self.bar("20261218100000", 2)]
        with mock.patch.object(pf, "_regular_started", return_value=False), \
             mock.patch.object(pf, "_cnbc_chart", side_effect=lambda s, span: {"1Y": daily}.get(span, [])), \
             mock.patch.object(pf, "_cnbc_bars", side_effect=lambda s, iv, a, b: half_hours if iv == "30M" else []):
            internal = pf.get_chart("NVDA", "1m", self.db)
            page = pf.get_chart("NVDA", "1m", self.db, interval="30min")
        self.assertEqual(internal["interval"], "1d")
        self.assertEqual([c["close"] for c in internal["candles"]], [103, 102])
        self.assertEqual((page["interval"], len(page["candles"])), ("30min", 2))
        conn = sqlite3.connect(self.db)
        self.assertEqual({r[0] for r in conn.execute("SELECT range FROM charts")}, {"1m", "1m@30min"})
        conn.close()
        with self.assertRaises(ValueError):
            pf.get_chart("NVDA", "6m", self.db, interval="1h")      # CNBC keeps hourly bars ~3 months

    def daily_with(self, spans, started):
        """CNBC answering its quote-page charts from `spans` (asked spans are logged), no dated bars."""
        self.asked = []

        def chart(symbol, span):
            self.asked.append(span)
            return spans[span]
        from contextlib import ExitStack
        stack = ExitStack()
        for patch in (mock.patch.object(pf.us_calendar, "is_trading_day", return_value=True),
                      mock.patch.object(pf.us_calendar, "early_closes", return_value=frozenset()),   # any day: 16:00
                      mock.patch.object(pf, "_regular_started", return_value=started),
                      mock.patch.object(pf, "_cnbc_chart", side_effect=chart),
                      mock.patch.object(pf, "_cnbc_bars", side_effect=AssertionError("dated bars not needed"))):
            stack.enter_context(patch)
        return stack

    def test_todays_daily_candle_comes_from_the_minute_bars_while_it_trades(self):
        today = pf.datetime.now(pf.US_EAST).date()
        d1, d2 = (pf.date.fromordinal(today.toordinal() - k) for k in (2, 1))
        ymd = lambda d: d.strftime("%Y%m%d")  # noqa: E731
        daily = [self.bar(ymd(d1) + "000000", 100), self.bar(ymd(d2) + "000000", 101)]
        minutes = [self.bar(ymd(today) + "080000", 60),               # pre-market: not in the daily candle
                   self.bar(ymd(today) + "093000", 102), self.bar(ymd(today) + "155900", 104, volume=5),
                   self.bar(ymd(today) + "160000", 103, volume=9e8)]  # the closing cross, after hours
        p = self.daily_with({"1Y": daily, "1D": minutes}, started=True)
        with p:
            out = pf.get_chart("NVDA", "6m", self.db)
        last = out["candles"][-1]
        self.assertEqual(len(out["candles"]), 3)
        self.assertEqual((last["time"], last["open"], last["high"], last["low"], last["close"], last["volume"], last.get("partial")),
                         (today.isoformat(), 102, 105, 101, 104, 15.0, True))
        self.assertEqual(sorted(self.asked), ["1D", "1Y"])          # yesterday's row is there: no 5D

    def test_a_finished_day_the_daily_rows_lack_comes_from_the_5_minute_bars_without_the_closing_cross(self):
        today = pf.datetime.now(pf.US_EAST).date()
        d1, d2 = (pf.date.fromordinal(today.toordinal() - k) for k in (2, 1))
        ymd = lambda d: d.strftime("%Y%m%d")  # noqa: E731
        daily = [self.bar(ymd(d1) + "000000", 100)]
        five = [self.bar(ymd(d2) + "093200", 101), self.bar(ymd(d2) + "155700", 103, volume=2.5e8)]
        p = self.daily_with({"1Y": daily, "1D": [], "5D": five}, started=False)
        with p:
            out = pf.get_chart("NVDA", "3m", self.db)
        self.assertEqual([c["time"] for c in out["candles"]], [d1.isoformat(), d2.isoformat()])
        self.assertEqual((out["candles"][-1]["close"], out["candles"][-1]["volume"]), (103, 10.0))
        self.assertNotIn("partial", out["candles"][-1])

    def test_an_expired_chart_comes_back_at_once_and_refreshes_behind_it(self):
        import threading
        with mock.patch.object(pf, "_cnbc_chart", return_value=[self.bar("20261218093000", 1)]):
            pf.get_chart("NVDA", "1d", self.db, interval="1min")
        self.expire()
        gate = threading.Event()
        newer = {"symbol": "NVDA", "range": "1d", "interval": "1min", "source": "cnbc",
                 "candles": [{"time": 1, "open": 9, "high": 9, "low": 9, "close": 9, "volume": 1}]}
        with mock.patch.object(pf, "_build_chart", side_effect=lambda *a, **k: gate.wait(5) and newer) as build:
            out = pf.get_chart("NVDA", "1d", self.db, interval="1min", stale_ok=True)
            again = pf.get_chart("NVDA", "1d", self.db, interval="1min", stale_ok=True)
            gate.set()
            self.wait_for_refreshes()
            fresh = pf.get_chart("NVDA", "1d", self.db, interval="1min", stale_ok=True)
        self.assertEqual((out["stale"], out["refreshing"], out["candles"][0]["close"]), (True, True, 1))
        self.assertTrue(again["refreshing"])
        self.assertEqual(build.call_count, 1)                     # one refresh per chart at a time
        self.assertEqual((fresh.get("stale"), fresh["candles"][0]["close"]), (None, 9))

    def test_internal_callers_wait_for_a_fresh_chart_and_a_failed_refresh_is_not_retried_at_once(self):
        with mock.patch.object(pf, "_cnbc_chart", return_value=[self.bar("20261218093000", 1)]):
            pf.get_chart("NVDA", "1d", self.db)
        self.expire()
        with mock.patch.object(pf, "_cnbc_chart", return_value=[self.bar("20261218093000", 7)]):
            self.assertEqual(pf.get_chart("NVDA", "1d", self.db)["candles"][0]["close"], 7)
        self.expire()
        with mock.patch.object(pf, "_build_chart", side_effect=ValueError("No chart data")) as build:
            first = pf.get_chart("NVDA", "1d", self.db, stale_ok=True)
            self.wait_for_refreshes()
            second = pf.get_chart("NVDA", "1d", self.db, stale_ok=True)
        self.assertEqual((first["refreshing"], second["refreshing"], build.call_count), (True, False, 1))
        self.assertEqual(second["candles"][0]["close"], 7)

    def test_extended_hours_volume_comes_from_the_quotes_readings(self):
        """2026-12-21: CNBC's after-hours minute bars carry junk prints, its overnight and pre-market bars
        undercount; where the quote's per-minute readings cover a bar its volume comes from them, and an
        after-hours bar they do not cover has no volume."""
        from datetime import date, datetime, timezone

        def et(hm, sec=0, d=date(2026, 12, 18)):
            h, m = divmod(hm, 100)
            return int(datetime(d.year, d.month, d.day, h, m, sec, tzinfo=timezone.utc).timestamp())
        sv.SERIES_DIR.mkdir(parents=True, exist_ok=True)
        with (sv.SERIES_DIR / "2026-12-18.jsonl").open("w") as f:
            for t, session, n in ((et(900, 20), "pre", 1000), (et(901, 20), "pre", 1300),
                                  (et(1600, 20), "post", 50), (et(1601, 20), "post", 80), (et(1602, 20), "post", 95)):
                f.write(json.dumps({"et": t, "session": session, "v": {"NVDA": n}}) + "\n")
        bars = [self.bar("20261218090000", 1, 7), self.bar("20261218093000", 2, 500),
                self.bar("20261218160000", 3, 236_079_239), self.bar("20261218160100", 4, 16_723_044),
                self.bar("20261218160500", 5, 9_954)]
        with mock.patch.object(pf, "_cnbc_chart", return_value=bars), \
             mock.patch.object(pf, "_cnbc_bars", side_effect=AssertionError("dated bars not needed")):
            out = pf.get_chart("NVDA", "1d", self.db, interval="1min")
        # a difference goes to the minute around its middle: 09:00:20-09:01:20 to 09:00, 16:00:20-16:01:20
        # (and the 20 s from the 16:00 opening) to 16:00; 16:05 is past the last reading
        self.assertEqual([c["volume"] for c in out["candles"]], [300, 500, 80, 15, None])
        self.assertTrue(out["post_volume_unknown"])
        self.assertEqual(out["session_volume"], {"post": 95})
        # a pre-market hour running into the regular session keeps CNBC's figure
        hour = [{"time": et(900), "session": "pre", "volume": 7}, {"time": et(1600), "session": "post", "volume": 9}]
        self.assertTrue(pf._extended_volume("NVDA", hour, 60))
        self.assertEqual([c["volume"] for c in hour], [7, None])        # the readings stop at 16:02

    def test_an_error_reply_kept_by_cnbcs_cache_is_asked_again_past_the_cache(self):
        """2026-12-22: at the open CNBC's cache kept "503 Backend fetch failed" for a minute."""
        err = {"status": "ERROR", "statusMessage": "Error in getting bars ... 503 Backend fetch failed"}
        good = {"barData": {"priceBars": [{"tradeTime": "20261218093000", "open": 1, "high": 2, "low": 1,
                                           "close": 2, "volume": 5}]}}
        with mock.patch.object(pf, "_get_json", side_effect=[err, good]) as get:
            bars = pf._cnbc_chart("NVDA", "1D")
        self.assertEqual([b["t"] for b in bars], ["20261218093000"])
        first, second = (c.args[0] for c in get.call_args_list)
        self.assertNotIn("&_=", first)
        self.assertTrue(second.startswith(first + "&_="))
        with mock.patch.object(pf, "_get_json", return_value=good) as get:
            pf._cnbc_chart("NVDA", "1D")
        self.assertEqual(get.call_count, 1)                       # a good reply is not asked again

    def test_a_prefetch_refresh_is_skipped_while_its_slot_is_taken_and_never_holds_up_the_page(self):
        import threading
        import time
        with mock.patch.object(pf, "_cnbc_chart", return_value=[self.bar("20261218093000", 1)]):
            pf.get_chart("NVDA", "1d", self.db)
            pf.get_chart("NVDA", "1w", self.db)
        self.expire()
        gate, built = threading.Event(), []
        self.addCleanup(gate.set)

        def build(symbol, rng, interval, path=None):
            built.append(rng)
            if rng == "1w":
                gate.wait(5)
            return {"symbol": symbol, "range": rng, "interval": interval, "candles": [{"time": 1, "close": 9}]}
        with mock.patch.object(pf, "_build_chart", side_effect=build):
            ahead = pf.get_chart("NVDA", "1w", self.db, stale_ok=True, prefetch=True)    # holds the prefetch slot
            skipped = pf.get_chart("NVDA", "1d", self.db, stale_ok=True, prefetch=True)  # slot taken: not queued
            page = pf.get_chart("NVDA", "1d", self.db, stale_ok=True)                   # the chart looked at
            for _ in range(250):
                if not any(k[1] == "1d" for k in pf._chart_refreshing):
                    break
                time.sleep(0.02)
            fresh = pf.get_chart("NVDA", "1d", self.db, stale_ok=True)
            gate.set()
            self.wait_for_refreshes()
        self.assertEqual((ahead["refreshing"], skipped["refreshing"], page["refreshing"]), (True, False, True))
        self.assertEqual((fresh.get("stale"), fresh["candles"][0]["close"]), (None, 9))  # while 1w still waited
        self.assertEqual(built, ["1w", "1d"])


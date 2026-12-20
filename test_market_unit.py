"""
Unit tests for the market tool (jarvis/tools/market.py), Phase 6.

  - the watchlist file: names, comments, doubles, missing or empty
  - find(): what sir says -> the right symbols ("space x", "Nvidia and Tesla", a name that is not on the list)
  - the text: counts, strongest and weakest, open or closed exchange, short enough, good for speech
  - news: whole words, fresh, one per name; nothing found = say so
  - Yahoo's and the feeds' answers (samples), and everything that can go wrong on the internet

No internet, no real watchlist. "Now" is Thursday 17 December 2026, 12:22 in New York (exchange open).
Run:  python -m unittest test_market_unit
"""

import json
import tempfile
import unittest
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import jarvis.tools  # noqa: F401  (registers every tool, including market)
import jarvis.tools.market as m
from jarvis.tools.registry import MAX_RESULT_CHARS, registry

NEW_YORK = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 17, 12, 22, tzinfo=NEW_YORK)

WATCHLIST = """# comment ; not a symbol
NVDA ; Nvidia
TSLA;Tesla
aapl ; Apple      # sir's phone
SPCX ; SpaceX ; Space Exploration
HIMS ; Hims and Hers ; Hims & Hers
RKLB ; Rocket Lab
NVDA ; Nvidia again

ISDW.L ; the MSCI World Islamic fund
AMD
BTC-USD ; Bitcoin
GC=F ; gold
^VIX ; the VIX
"""
CHANGES = {"NVDA": 10.16, "TSLA": 3.44, "AAPL": -0.78, "SPCX": 0.01, "HIMS": -3.5, "RKLB": 5.0, "ISDW.L": 4.0, "AMD": 1.0,
           "BTC-USD": 5.04, "GC=F": -1.9, "^VIX": -12.41}


def price(value=100.0, change=1.0, currency="USD", at=NOW):
    return m.Price(value, change, currency, at)


def headline(title, hours=1, source="CNBC"):
    return m.Headline(title, source, NOW - timedelta(hours=hours))


class FakeSource:
    def __init__(self, prices=None, headlines=(), error=None):
        self._prices = {s: price(change=c) for s, c in CHANGES.items()} if prices is None else prices
        self._headlines, self.error, self.asked = list(headlines), error, []

    def prices(self, symbols):
        self.asked.append(symbols)
        if self.error:
            raise self.error
        return {s: self._prices[s] for s in symbols if s in self._prices}

    def headlines(self, symbol=None):
        self.asked.append(symbol)
        if self.error:
            raise self.error
        return self._headlines


class MarketTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "watchlist.txt"
        self.path.write_text(WATCHLIST, encoding="utf-8")
        self.use(FakeSource())
        self.patch("watchlist_path", self.path)
        self.patch("clock", lambda: NOW)

    def patch(self, name, value):
        patcher = mock.patch.object(m, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def use(self, source):
        self.source = source
        self.patch("source", source)

    def run_tool(self, **arguments):
        return registry.execute("market", arguments)


class TestWatchlist(MarketTest):
    def test_file(self):
        items = m.read_watchlist()
        self.assertEqual([i.symbol for i in items], list(CHANGES))
        self.assertEqual(items[0].name, "Nvidia")                      # the first of two lines wins
        self.assertEqual(items[2].name, "Apple")                       # comment after the name
        self.assertEqual(items[3].words, ["SpaceX", "Space Exploration"])
        self.assertEqual(items[7].name, "AMD")                         # no name: the symbol

    def test_missing_or_empty(self):
        self.path.write_text("# nothing\n")
        self.assertIn("empty", self.run_tool().message)
        self.path.unlink()
        result = self.run_tool()
        self.assertFalse(result.success)
        self.assertIn("missing", result.message)


class TestFind(MarketTest):
    def symbols(self, text):
        found = m.find(text, m.read_watchlist())
        return None if found is None else [i.symbol for i in found]

    def test_whole_list(self):
        for text in ("all", "my stocks", "the market", "Portfolio", "market today", "stock market", "watch list", "everything."):
            self.assertIsNone(self.symbols(text), text)

    def test_one(self):
        for text, symbol in (("Nvidia", "NVDA"), ("nvda", "NVDA"), ("Nvidia stock", "NVDA"), ("Tesla's share price", "TSLA"),
                             ("space x", "SPCX"), ("Hims & Hers", "HIMS"), ("hims and hers", "HIMS"), ("rocket", "RKLB"),
                             ("BTC", "BTC-USD"), ("gold price", "GC=F"), ("VIX", "^VIX"), ("isdw", "ISDW.L"),
                             ("Invidia", "NVDA"), ("amd", "AMD")):
            self.assertEqual(self.symbols(text), [symbol], text)

    def test_several_and_groups(self):
        self.assertEqual(self.symbols("Nvidia and Tesla"), ["NVDA", "TSLA"])
        self.assertEqual(self.symbols("Apple, Nvidia, Apple"), ["AAPL", "NVDA"])
        self.assertEqual(self.symbols("crypto"), ["BTC-USD"])
        self.assertEqual(self.symbols("my funds"), ["ISDW.L"])

    def test_not_on_the_list(self):
        for text in ("Intel", "S&P 500", "Nvidia and Intel", "or", "a"):
            with self.assertRaises(m.MarketError, msg=text):
                self.symbols(text)


class TestPrices(MarketTest):
    def test_whole_list(self):
        text = self.run_tool().message
        self.assertIn("Of 8 stocks and funds, 5 are up and 2 are down today.", text)      # SpaceX +0.01 % = neither
        self.assertIn("Strongest: Nvidia up 10.2 percent, Rocket Lab up 5 percent, the MSCI World Islamic fund up 4 percent.", text)
        self.assertIn("Weakest: Hims and Hers down 3.5 percent, Apple down 0.8 percent, SpaceX unchanged.", text)
        self.assertIn("Also: Bitcoin up 5 percent, gold down 1.9 percent, the VIX down 12.4 percent.", text)

    def test_short_list_names_nobody_twice(self):
        self.path.write_text("NVDA ; Nvidia\nTSLA ; Tesla\nAAPL ; Apple\nAMD\n")
        text = self.run_tool().message
        self.assertEqual(text.count("Tesla"), 1)
        self.assertIn("Weakest: Apple down 0.8 percent.", text)

    def test_never_too_long(self):
        self.path.write_text("\n".join(f"S{i} ; A company with a rather long name {i}" for i in range(40)))
        self.use(FakeSource({f"S{i}": price(change=i / 3) for i in range(40)}))
        result = self.run_tool()
        self.assertLessEqual(len(result.message), MAX_RESULT_CHARS)
        self.assertIn("Of 40 stocks", result.message)

    def test_amounts_are_good_for_speech(self):
        for value, currency, expected in ((46198.26, "USD", "46,198 dollars"), (135.80, "USD", "135.8 dollars"),
                                          (9.10, "USD", "9.1 dollars"), (0.5506, "USD", "0.55 dollars"),
                                          (52.89, "EUR", "52.89 euros"), (100.0, "USD", "100 dollars"),
                                          (1500.17, "USD", "1,500 dollars"), (820.5, "GBp", "820.5 pence"), (5, "CHF", "5 CHF")):
            self.assertEqual(m._amount(price(value, currency=currency)), expected)

    def test_index_has_no_currency(self):
        self.use(FakeSource({"^VIX": price(20.82, -12.41)}))
        self.assertEqual(self.run_tool(about="the VIX").message, "The VIX is at 20.8, down 12.4 percent today.")

    def test_closed_exchange(self):
        close = datetime(2026, 12, 17, 16, 0, tzinfo=NEW_YORK)
        cases = [(close + timedelta(minutes=20), "today."), (close + timedelta(hours=3), "at today's close."),
                 (close + timedelta(hours=10), "at the last close, on Thursday."),
                 (close + timedelta(days=3), "at the last close, on Thursday.")]
        for now, expected in cases:
            text = m.describe_one(m.Item("NVDA", "Nvidia"), price(at=close), now.astimezone(timezone.utc))
            self.assertTrue(text.endswith(expected), f"{now}: {text}")

    def test_after_midnight_in_kenya_it_is_still_today_in_new_york(self):
        close = datetime(2026, 12, 17, 16, 0, tzinfo=NEW_YORK)
        now = datetime(2026, 12, 18, 1, 0, tzinfo=ZoneInfo("Africa/Nairobi"))
        self.assertIn("at today's close", m.describe_one(m.Item("NVDA", "Nvidia"), price(at=close), now))

    def test_missing_prices(self):
        self.use(FakeSource({"NVDA": price()}))
        self.assertIn("No price for 10.", self.run_tool().message)
        self.assertFalse(self.run_tool(about="Tesla").success)
        self.assertIn("No price for Tesla.", self.run_tool(about="Nvidia and Tesla").message)

    def test_unknown_change(self):
        self.use(FakeSource({"NVDA": price(change=None)}))
        self.assertIn("change unknown", self.run_tool(about="Nvidia").message)

    def test_only_asks_what_it_needs(self):
        self.run_tool(about="Tesla", what="prices")
        self.assertEqual(self.source.asked, [["TSLA"]])

    def test_problems_are_plain_words(self):
        self.use(FakeSource(error=m.MarketError("Yahoo Finance could not be reached.")))
        result = self.run_tool()
        self.assertEqual((result.success, result.message), (False, "Yahoo Finance could not be reached."))
        self.assertFalse(self.run_tool(about="Intel").success)


class TestNews(MarketTest):
    def test_whole_list_newest_first_one_per_name(self):
        self.use(FakeSource(headlines=[headline("Old Nvidia story", 5), headline("Nvidia rises", 2), headline("Pineapple prices jump", 1),
                                       headline("Apple falls", 3), headline("Tesla last week", 100), headline("Oil falls", 0)]))
        self.assertEqual(self.run_tool(what="news").message,
                         "Headlines: Nvidia rises (CNBC, 2 hours ago); Apple falls (CNBC, 3 hours ago).")
        self.assertEqual(self.source.asked, [None])

    def test_one_name_looks_further_back_and_uses_its_own_feed(self):
        self.use(FakeSource(headlines=[headline("Tesla recalls cars", 50, "Yahoo Finance"), headline("Tesla recalls cars", 50),
                                       headline("Tesla in 2025", 90), headline("Nvidia rises", 2)]))
        self.assertEqual(self.run_tool(about="Tesla", what="news").message,
                         "Headlines: Tesla recalls cars (Yahoo Finance, 2 days ago).")
        self.assertEqual(self.source.asked, ["TSLA"])

    def test_extra_words(self):
        self.use(FakeSource(headlines=[headline("Hims & Hers drops", 0)]))
        self.assertIn("just now", self.run_tool(about="hims and hers", what="news").message)

    def test_nothing_found(self):
        self.use(FakeSource(headlines=[headline("Oil falls", 2)]))
        self.assertEqual(self.run_tool(about="Rocket Lab", what="news").message, "No headlines about Rocket Lab in the last three days.")
        self.assertIn("No headlines about sir's watchlist today. Other market news: Oil falls", self.run_tool(what="news").message)
        self.use(FakeSource(headlines=[]))
        self.assertEqual(self.run_tool(what="news").message, "No market headlines in the last 24 hours.")

    def test_long_titles_fit(self):
        self.use(FakeSource(headlines=[headline(f"{name} " + "very long title " * 20) for name in ("Nvidia", "Tesla", "Apple")]))
        message = self.run_tool(what="news").message
        self.assertLessEqual(len(message), MAX_RESULT_CHARS)
        self.assertEqual(message.count("CNBC"), 3)
        self.assertNotIn("truncated", message)


class TestInternet(unittest.TestCase):
    """The real source, with a fake download()."""

    META = {"regularMarketPrice": 135.8, "chartPreviousClose": 123.28, "currency": "USD",
            "regularMarketTime": int(NOW.timestamp()), "exchangeTimezoneName": "America/New_York"}

    def answer(self, *symbols, **changes):
        return json.dumps({"spark": {"result": [{"symbol": s, "response": [{"meta": {**self.META, **changes}}]} for s in symbols]}}).encode()

    def test_prices(self):
        found = m.parse_prices(self.answer("NVDA"))["NVDA"]
        self.assertAlmostEqual(found.change, 10.156, 2)
        self.assertEqual((found.value, found.currency, found.at), (135.8, "USD", NOW))
        self.assertEqual(found.at.hour, 12)                              # New York time

    def test_strange_answers(self):
        self.assertEqual(m.parse_prices(b'{"spark": {"result": null}}'), {})
        self.assertEqual(m.parse_prices(b'{"spark": {"result": [{"symbol": "X", "response": []}]}}'), {})
        self.assertIsNone(m.parse_prices(self.answer("X", chartPreviousClose=None))["X"].change)
        self.assertIn("X", m.parse_prices(self.answer("X", exchangeTimezoneName="Mars/Base")))

    def test_batches_and_one_minute_memory(self):
        urls = []

        def download(url):
            urls.append(url)
            return self.answer(*urllib.parse.unquote(url.split("symbols=")[1].split("&")[0]).split(","))

        symbols = [f"S{i}" for i in range(24)] + ["^VIX", "GC=F"]
        internet = m.Internet()
        with mock.patch.object(m, "download", download):
            self.assertEqual(set(internet.prices(symbols)), set(symbols))
            internet.prices(symbols)
            self.assertEqual(len(urls), 2)
            with mock.patch.object(m, "KEEP_PRICES_S", 0):
                internet.prices(symbols)
            self.assertEqual(len(urls), 4)

    def test_price_problems(self):
        for error, words in ((urllib.error.HTTPError("u", 429, "x", {}, None), "429"), (urllib.error.URLError("no net"), "internet"),
                             (TimeoutError(), "internet")):
            with mock.patch.object(m, "download", side_effect=error), self.assertRaisesRegex(m.MarketError, words):
                m.Internet().prices(["NVDA"])
        for data in (b"<html>", b"{}", b"[]"):
            with mock.patch.object(m, "download", return_value=data), self.assertRaisesRegex(m.MarketError, "understand"):
                m.Internet().prices(["NVDA"])

    FEED = (b"<rss><channel><item><title> Nvidia &amp; Tesla\n rise </title><pubDate>Thu, 17 Dec 2026 12:00:00 GMT</pubDate></item>"
            b"<item><title>No date</title></item><item><title></title><pubDate>Thu, 17 Dec 2026 12:00:00 GMT</pubDate></item></channel></rss>")

    def test_feed(self):
        self.assertEqual(m.parse_feed(self.FEED, "CNBC"),
                         [m.Headline("Nvidia & Tesla rise", "CNBC", datetime(2026, 12, 17, 12, tzinfo=timezone.utc))])
        with self.assertRaises(ValueError):
            m.parse_feed(b'<!DOCTYPE x [<!ENTITY a "b">]><rss/>', "CNBC")

    def test_a_broken_feed_is_skipped(self):
        def download(url):
            if "bloomberg" in url:
                raise TimeoutError
            return b"<broken" if "19854910" in url else self.FEED

        with mock.patch.object(m, "download", download):
            self.assertEqual({h.source for h in m.Internet().headlines("^VIX")}, {"CNBC", "Yahoo Finance"})
        with mock.patch.object(m, "download", side_effect=OSError), self.assertRaises(m.MarketError):
            m.Internet().headlines()


if __name__ == "__main__":
    unittest.main()

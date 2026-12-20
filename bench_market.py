"""
Phase 6, market agent, part 1: can Jarvis get sir's prices and market news for free, and fast enough?

  prices   Yahoo Finance's chart address, one request per symbol, several at the same time.
           No login and no key, but not an official API: it may refuse or change one day.
  news     the public RSS feeds (title + one sentence + link) of CNBC, Bloomberg and Yahoo.

Reads data/market/watchlist.txt (which symbols) and data/market/reference.txt (the prices in TradingView
when the list was made, to catch a WRONG symbol, e.g. the same fund on another exchange).
Only symbols leave this Mac. Nothing is stored, nothing is bought or sold. Standard library only.

Decision rule (set 17 Dec 2026, before the run):
  1. complete: a price for at least 24 of the 26 symbols
  2. right:    every price within 10 % of the reference (else: probably the wrong symbol), and sir compares
               5 of them with TradingView: at most 0.5 % apart (gold 1.5 %: Yahoo has the future, not the spot price)
  3. fast:     the whole list in <= 2.0 s (median of the rounds)
  4. news:     at least 2 feeds work, together >= 20 headlines of the last 24 hours
Prediction: prices pass, the two London funds or Milan may fail; Bloomberg may refuse; news finds the big
names (Nvidia, Tesla, Apple) but rarely the small ones (Richtech, Marex).

Result (17 Dec 2026, Kenya, wifi): 26 of 26 prices, all within 0.5 % of TradingView, news 85 headlines: PASS.
Too slow: median 4.32 s. Every request is a new connection to a server far away (~0.9 s each).

Tuning attempt 1, `--speed`: the same prices in three ways.
  separate     as above: 26 requests, 26 new connections
  keep-alive   26 requests, but every worker keeps its connection open
  batch        Yahoo's "spark" address: many symbols in one request (2 requests in total)
Rule (set before the run): all 26 prices, within 0.5 % of "separate" (crypto moves: 1 %), median <= 2.0 s.
More than one passes -> the one with the fewest requests (batch). None -> keep the fastest and look at the list
in the background. Prediction: batch ~1 s, keep-alive ~2 s; batch is the one Yahoo may have closed.
Result (17 Dec 2026, Kenya, wifi): all three 26 of 26. Median separate 3.25 s, keep-alive 1.64 s, batch 0.97 s
(max 1.22 s) -> batch, built into jarvis/tools/market.py.

~20 s.  Usage:  python -u bench_market.py 2>&1 | tee logs/bench_market.txt
~25 s.          python -u bench_market.py --speed 2>&1 | tee logs/bench_market_speed.txt
"""

import http.client
import json
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

# ============================================================ 0. Parameters
FOLDER = Path(__file__).resolve().parent / "data" / "market"
ROUNDS = 3              # how often the whole list is fetched
PAUSE_S = 3             # between two rounds: be polite, Yahoo blocks who asks too much
WORKERS = 6             # requests at the same time
TIMEOUT_S = 8
MIN_PRICES = 24         # rule 1
MAX_DRIFT = 0.10        # rule 2
MAX_LIST_S = 2.0        # rule 3
MIN_FEEDS, MIN_FRESH = 2, 20    # rule 4
MAX_BYTES = 3_000_000   # never read more than this from a site
USER_AGENT = "Mozilla/5.0 (compatible; Jarvis personal assistant)"
PRICE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=1d&interval=15m"
BATCH_URL = "https://query1.finance.yahoo.com/v7/finance/spark?symbols={symbols}&range=1d&interval=15m"
BATCH_SIZE = 13         # symbols per batch request
MAX_APART, MAX_APART_CRYPTO = 0.005, 0.01     # --speed: how far a price may be from "separate"
FEEDS = {
    "CNBC top news": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "CNBC earnings": "https://www.cnbc.com/id/15839135/device/rss/rss.html",
    "CNBC technology": "https://www.cnbc.com/id/19854910/device/rss/rss.html",
    "Bloomberg markets": "https://www.bloomberg.com/feeds/markets/news.rss",
    "Yahoo, NVDA only": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=NVDA&region=US&lang=en-US",
    "Yahoo, RR only": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=RR&region=US&lang=en-US",
}


# ============================================================ 1. Reading files and web pages
def lines(name: str) -> list[str]:
    text = (FOLDER / name).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]


def read_watchlist() -> list[dict]:
    """[{symbol, name, words}]; words = what to look for in a headline."""
    items = []
    for line in lines("watchlist.txt"):
        parts = [part.strip() for part in line.split(";")]
        name = parts[1] if len(parts) > 1 and parts[1] else parts[0]
        items.append({"symbol": parts[0], "name": name, "words": [name] + [word for word in parts[2:] if word]})
    return items


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        return response.read(MAX_BYTES)


def reason(error: Exception) -> str:
    """A short readable reason: 'HTTP 429', 'time-out', ..."""
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    if isinstance(error, TimeoutError) or "timed out" in str(error):
        return "time-out"
    return f"{type(error).__name__}: {error}"[:70]


# ============================================================ 2. Prices
def from_meta(symbol: str, meta: dict) -> dict:
    """Yahoo's answer for one symbol -> {symbol, price, change (in %), currency, at}."""
    price = meta["regularMarketPrice"]
    before = meta.get("previousClose") or meta.get("chartPreviousClose")
    return {"symbol": symbol, "price": price, "change": (price / before - 1) * 100 if before else None,
            "currency": meta.get("currency"), "at": datetime.fromtimestamp(meta["regularMarketTime"])}


def get_price(symbol: str, fetch=None) -> dict:
    """The price of one symbol, or {symbol, error}. fetch = how to download a URL."""
    try:
        data = json.loads((fetch or download)(PRICE_URL.format(symbol=urllib.parse.quote(symbol, safe=""))))
        return from_meta(symbol, data["chart"]["result"][0]["meta"])
    except Exception as error:      # one bad symbol must not stop the list
        return {"symbol": symbol, "error": reason(error)}


def get_prices(symbols: list[str]) -> tuple[list[dict], float]:
    start = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        prices = list(pool.map(get_price, symbols))
    return prices, time.perf_counter() - start


def get_prices_keep_alive(symbols: list[str]) -> tuple[list[dict], float]:
    """One connection per worker, used again for its next symbols."""
    start, local, opened = time.perf_counter(), threading.local(), []

    def fetch(url: str) -> bytes:
        parts = urllib.parse.urlsplit(url)
        if not hasattr(local, "connection"):
            local.connection = http.client.HTTPSConnection(parts.netloc, timeout=TIMEOUT_S)
            opened.append(local.connection)
        local.connection.request("GET", f"{parts.path}?{parts.query}", headers={"User-Agent": USER_AGENT})
        response = local.connection.getresponse()
        body = response.read()                           # read everything, or the connection cannot be used again
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        return body

    with ThreadPoolExecutor(WORKERS) as pool:
        prices = list(pool.map(lambda symbol: get_price(symbol, fetch), symbols))
    for connection in opened:
        connection.close()
    return prices, time.perf_counter() - start


def get_batch(symbols: list[str]) -> list[dict]:
    """Many symbols in one request."""
    try:
        url = BATCH_URL.format(symbols=urllib.parse.quote(",".join(symbols), safe=","))
        answers = {a["symbol"]: a for a in json.loads(download(url))["spark"]["result"]}
    except Exception as error:
        return [{"symbol": symbol, "error": reason(error)} for symbol in symbols]
    prices = []
    for symbol in symbols:
        try:
            prices.append(from_meta(symbol, answers[symbol]["response"][0]["meta"]))
        except (KeyError, IndexError, TypeError) as error:
            prices.append({"symbol": symbol, "error": f"not in the answer ({type(error).__name__})"})
    return prices


def get_prices_batch(symbols: list[str]) -> tuple[list[dict], float]:
    start = time.perf_counter()
    batches = [symbols[i:i + BATCH_SIZE] for i in range(0, len(symbols), BATCH_SIZE)]
    with ThreadPoolExecutor(WORKERS) as pool:
        prices = [price for batch in pool.map(get_batch, batches) for price in batch]
    return prices, time.perf_counter() - start


# ============================================================ 3. News
def get_feed(url: str) -> list[dict]:
    """[{title, at}] of an RSS feed."""
    data = download(url)
    if b"<!ENTITY" in data:
        raise ValueError("unsafe XML")
    items = []
    for item in ET.fromstring(data).iter("item"):
        try:
            at = parsedate_to_datetime(item.findtext("pubDate", ""))
            at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            at = None
        items.append({"title": " ".join((item.findtext("title") or "").split()), "at": at})
    return items


def mentions(title: str, words: list[str]) -> bool:
    """Whole words only: 'Apple' is not found in 'pineapple'."""
    return any(re.search(rf"(?<!\w){re.escape(word)}(?!\w)", title, re.IGNORECASE) for word in words)


# ============================================================ 4. The test
def verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def speed() -> None:
    """Tuning attempt 1: the same list in three ways."""
    symbols = [item["symbol"] for item in read_watchlist()]
    ways = {"separate": get_prices, "keep-alive": get_prices_keep_alive, "batch": get_prices_batch}
    times, last = {way: [] for way in ways}, {}
    print(f"{datetime.now():%Y-%m-%d %H:%M}, {len(symbols)} symbols, {ROUNDS} rounds\n")
    for number in range(ROUNDS):
        for way, function in ways.items():               # in turn, so a slow moment hits every way
            time.sleep(PAUSE_S if times["separate"] else 0)
            prices, seconds = function(symbols)
            times[way].append(seconds)
            last[way] = {p["symbol"]: p for p in prices}
            failed = [f"{p['symbol']} {p['error']}" for p in prices if "error" in p]
            print(f"round {number + 1}  {way:<11} {seconds:5.2f} s  {len(prices) - len(failed)} of {len(prices)}"
                  + (f"   e.g. {failed[0]}" if failed else ""))
    print("\n=== Rule: all prices, same as separate, median <= 2.0 s ===")
    for way in ways:
        apart = []
        for symbol, p in last[way].items():
            other = last["separate"][symbol]
            limit = MAX_APART_CRYPTO if symbol.endswith("-USD") else MAX_APART
            if "error" not in p and "error" not in other and abs(p["price"] / other["price"] - 1) > limit:
                apart.append(symbol)
        complete = all("error" not in p for p in last[way].values())
        changes = sum(p.get("change") is not None for p in last[way].values())
        median = statistics.median(times[way])
        print(f"{verdict(complete and not apart and median <= MAX_LIST_S)}  {way:<11} median {median:.2f} s, "
              f"max {max(times[way]):.2f} s, day change known for {changes}"
              + (f", different: {', '.join(apart)}" if apart else ""))


def main() -> None:
    watchlist = read_watchlist()
    reference = {line.split()[0]: float(line.split()[1]) for line in lines("reference.txt")}
    print(f"{datetime.now():%Y-%m-%d %H:%M}, {len(watchlist)} symbols\n\n=== Prices (Yahoo) ===")

    times, errors = [], 0
    for number in range(ROUNDS):
        if number:
            time.sleep(PAUSE_S)
        prices, seconds = get_prices([item["symbol"] for item in watchlist])
        failed = [p for p in prices if "error" in p]
        errors += len(failed)
        times.append(seconds)
        print(f"round {number + 1}: {seconds:.2f} s, {len(prices) - len(failed)} of {len(prices)} prices")

    print(f"\n{'symbol':<9}{'price':>11} {'cur':<4}{'today':>8}{'vs list':>9}  {'last trade':<12} name")
    good, wrong = [], []
    for item, p in zip(watchlist, prices):
        if "error" in p:
            print(f"{p['symbol']:<9}{'-':>11} {'':<4}{'':>8}{'':>9}  {p['error']:<12} {item['name']}")
            continue
        good.append({**p, "name": item["name"]})
        drift = p["price"] / reference[p["symbol"]] - 1 if p["symbol"] in reference else None
        if drift is not None and abs(drift) > MAX_DRIFT:
            wrong.append(p["symbol"])
        print(f"{p['symbol']:<9}{p['price']:>11,.2f} {p['currency'] or '?':<4}"
              f"{'?' if p['change'] is None else format(p['change'], '+.2f') + '%':>8}"
              f"{'' if drift is None else format(drift * 100, '+.1f') + '%':>9}  {p['at']:%d/%m %H:%M}  {item['name']}"
              + ("   <-- wrong symbol?" if p["symbol"] in wrong else ""))

    print("\n=== News (RSS) ===")
    now, fresh, working = datetime.now(timezone.utc), {}, 0
    for name, url in FEEDS.items():
        start = time.perf_counter()
        try:
            items = get_feed(url)
        except Exception as error:
            print(f"{name:<18} {reason(error)}")
            continue
        recent = [i for i in items if i["at"] and now - i["at"] < timedelta(hours=24)]
        working += bool(items)
        fresh.update({i["title"]: name for i in recent})
        print(f"{name:<18} {time.perf_counter() - start:.2f} s, {len(items)} headlines, {len(recent)} from the last 24 h")

    print("\nHeadlines of the last 24 h that mention the watchlist:")
    found = 0
    for item in watchlist:
        hits = [(title, feed) for title, feed in fresh.items() if mentions(title, item["words"])]
        found += bool(hits)
        for title, feed in hits[:2]:
            print(f"  {item['name']:<20} {title[:95]}  [{feed}]")
    print(f"  -> {found} of {len(watchlist)} names in the news")

    median = statistics.median(times)
    print(f"\n=== Decision rule ===\n"
          f"1 complete  {verdict(len(good) >= MIN_PRICES)}  {len(good)} of {len(watchlist)} (at least {MIN_PRICES}); "
          f"{errors} errors in {ROUNDS} rounds\n"
          f"2 right     {verdict(not wrong)}  {'all within 10 % of the list' if not wrong else 'check: ' + ', '.join(wrong)}"
          f"  (+ sir compares 5 prices with TradingView)\n"
          f"3 fast      {verdict(median <= MAX_LIST_S)}  median {median:.2f} s, max {max(times):.2f} s (at most {MAX_LIST_S} s)\n"
          f"4 news      {verdict(working >= MIN_FEEDS and len(fresh) >= MIN_FRESH)}  {working} feeds work, "
          f"{len(fresh)} different headlines in 24 h (at least {MIN_FRESH})")


if __name__ == "__main__":
    speed() if "--speed" in sys.argv else main()

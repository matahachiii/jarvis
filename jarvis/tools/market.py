"""
Market tool (Phase 6, the market agent): prices and news for sir's watchlist. READ-ONLY: no account,
no login, nothing can be bought or sold.

  watchlist  data/market/watchlist.txt (git-ignored): Yahoo symbol ; spoken name ; extra news words
  prices     Yahoo Finance's "spark" address, all symbols in two requests (bench_market.py: 1.0 s median,
             one request per symbol took 3-4 s). Free, but not an official API: it may refuse or change.
  news       RSS feeds: CNBC and Bloomberg for the whole list, Yahoo's own feed for one symbol.

Python does the counting, sorting and rounding, so the model never has to work with a table of numbers.
Headlines are text from the internet: plain text, cut to a fixed length, and the model only reads them out.
Only the symbols leave this Mac. Standard library only.
"""

import difflib
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

from jarvis.core.config import PROJECT_ROOT
from jarvis.tools.registry import ToolResult, tool

watchlist_path = PROJECT_ROOT / "data" / "market" / "watchlist.txt"    # tests swap it

PRICE_URL = "https://query1.finance.yahoo.com/v7/finance/spark?symbols={symbols}&range=1d&interval=15m"
SYMBOL_NEWS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"
NEWS_FEEDS = {
    "https://www.cnbc.com/id/100003114/device/rss/rss.html": "CNBC",       # top news
    "https://www.cnbc.com/id/19854910/device/rss/rss.html": "CNBC",        # technology
    "https://www.bloomberg.com/feeds/markets/news.rss": "Bloomberg",
}
USER_AGENT = "Mozilla/5.0 (compatible; Jarvis personal assistant)"
BATCH_SIZE = 13            # symbols per request
TIMEOUT_S = 7              # per request; the registry stops waiting after 10 s
MAX_BYTES = 3_000_000
KEEP_PRICES_S = 60         # ask Yahoo at most once a minute for the same symbols
SHOWN = 3                  # strongest, weakest, headlines
LIVE = timedelta(minutes=45)           # an older last trade = the exchange is closed
NEWS_AGE = timedelta(hours=24)         # for the whole list
SYMBOL_NEWS_AGE = timedelta(days=3)    # for one name: small companies are not in the news every day
MAX_TITLE_CHARS = 95

CURRENCIES = {"USD": "dollars", "EUR": "euros", "GBP": "pounds", "GBp": "pence"}
EVERYTHING = {"", "all", "everything", "market", "markets", "stock market", "stock", "stocks", "shares", "list",
              "watchlist", "watch list", "whole watchlist", "whole list", "portfolio", "investments"}
FILLER = {"the", "my", "our", "sir", "of", "on", "price", "prices", "share", "shares", "stock", "stocks", "news",
          "latest", "today", "now"}
CRYPTO = {"crypto", "cryptos", "cryptocurrency", "cryptocurrencies", "coins"}
FUNDS = {"fund", "funds", "etf", "etfs"}


class MarketError(Exception):
    """A problem sir should hear about, in plain words."""


@dataclass
class Item:
    """One line of the watchlist."""
    symbol: str
    name: str
    words: list[str] = field(default_factory=list)     # what to look for in a headline

    @property
    def is_crypto(self) -> bool:
        return self.symbol.endswith("-USD")

    @property
    def is_share(self) -> bool:
        """A stock or fund (not crypto, a future like gold, a currency or an index)."""
        return not (self.is_crypto or self.symbol.startswith("^") or self.symbol.endswith(("=F", "=X")))


@dataclass
class Price:
    value: float
    change: float | None       # percent since the previous close
    currency: str | None
    at: datetime               # last trade, in the time zone of the exchange


@dataclass
class Headline:
    title: str
    source: str
    at: datetime


# ------------------------------------------------------------ the internet
def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        return response.read(MAX_BYTES)


def parse_prices(data: bytes) -> dict[str, Price]:
    """Yahoo's answer -> {symbol: Price}. A symbol without a usable price is simply not in the result."""
    prices = {}
    for answer in json.loads(data)["spark"]["result"] or []:
        try:
            meta = answer["response"][0]["meta"]
            value, before = meta["regularMarketPrice"], meta.get("previousClose") or meta.get("chartPreviousClose")
            at = datetime.fromtimestamp(meta["regularMarketTime"], timezone.utc)
            try:
                at = at.astimezone(ZoneInfo(meta["exchangeTimezoneName"]))
            except (KeyError, ValueError, OSError):      # unknown zone: the time of this Mac
                at = at.astimezone()
            prices[answer["symbol"]] = Price(float(value), (value / before - 1) * 100 if before else None,
                                             meta.get("currency"), at)
        except (KeyError, IndexError, TypeError):
            continue
    return prices


def parse_feed(data: bytes, source: str) -> list[Headline]:
    if b"<!ENTITY" in data:                              # never in a normal feed, and a known XML attack
        raise ValueError("unsafe XML")
    headlines = []
    for item in ET.fromstring(data).iter("item"):
        title = " ".join((item.findtext("title") or "").split())
        try:
            at = parsedate_to_datetime(item.findtext("pubDate") or "")
        except (TypeError, ValueError):
            continue                                     # no date: we cannot say how old it is
        if title:
            headlines.append(Headline(title, source, at if at.tzinfo else at.replace(tzinfo=timezone.utc)))
    return headlines


class Internet:
    """The real source. Tests swap it for a fake with the same two methods:  market_tool.source = Fake()"""

    def __init__(self):
        self._kept: dict[tuple, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def prices(self, symbols: list[str]) -> dict[str, Price]:
        key = tuple(symbols)
        with self._lock:
            kept_at, prices = self._kept.get(key, (None, None))
            if kept_at is not None and time.monotonic() - kept_at < KEEP_PRICES_S:
                return prices
        batches = [symbols[i:i + BATCH_SIZE] for i in range(0, len(symbols), BATCH_SIZE)]
        urls = [PRICE_URL.format(symbols=urllib.parse.quote(",".join(batch), safe=",")) for batch in batches]
        prices = {}
        try:
            with ThreadPoolExecutor(max(1, len(urls))) as pool:
                for data in pool.map(download, urls):
                    prices.update(parse_prices(data))
        except urllib.error.HTTPError as error:
            raise MarketError(f"Yahoo Finance refused the request (error {error.code}). Try again in a few minutes.") from None
        except OSError:                                  # no internet, time-out (URLError is an OSError)
            raise MarketError("Yahoo Finance could not be reached. Is the internet working?") from None
        except (ValueError, KeyError, TypeError):
            raise MarketError("Yahoo Finance sent an answer I do not understand.") from None
        with self._lock:
            self._kept[key] = (time.monotonic(), prices)
        return prices

    def headlines(self, symbol: str | None = None) -> list[Headline]:
        """The general feeds, plus Yahoo's feed of one symbol. A feed that fails is skipped, unless all fail."""
        feeds = dict(NEWS_FEEDS)
        if symbol:
            feeds[SYMBOL_NEWS_URL.format(symbol=urllib.parse.quote(symbol, safe=""))] = "Yahoo Finance"

        def read(feed):
            try:
                return parse_feed(download(feed[0]), feed[1])
            except (OSError, ValueError, ET.ParseError):
                return None

        with ThreadPoolExecutor(len(feeds)) as pool:
            answers = [answer for answer in pool.map(read, feeds.items()) if answer is not None]
        if not answers:
            raise MarketError("None of the news sites could be reached. Is the internet working?")
        return [headline for answer in answers for headline in answer]


source = Internet()


def clock() -> datetime:
    return datetime.now(timezone.utc)


# ------------------------------------------------------------ the watchlist
def read_watchlist() -> list[Item]:
    try:
        text = watchlist_path.read_text(encoding="utf-8")
    except OSError:
        raise MarketError("The watchlist file data/market/watchlist.txt is missing.") from None
    items = {}
    for line in text.splitlines():
        parts = [part.strip() for part in line.split("#")[0].split(";")]
        if parts[0]:
            name = parts[1] if len(parts) > 1 and parts[1] else parts[0]
            items.setdefault(parts[0].upper(), Item(parts[0].upper(), name, [name] + [w for w in parts[2:] if w]))
    if not items:
        raise MarketError("The watchlist is empty. Add symbols to data/market/watchlist.txt.")
    return list(items.values())


def _simple(text: str) -> str:
    """Lower case, without punctuation, "'s" and words that do not say which one ('my', 'stock', 'today')."""
    text = re.sub(r"['\u2019]s\b", "", text.lower()).replace("&", " and ")
    words = re.sub(r"[^\w\s.^=-]", " ", text).split()
    return " ".join(w.strip(".") for w in words if w not in FILLER)


def _find_one(text: str, items: list[Item]) -> Item | None:
    """One name as sir says it, or as the speech recognition hears it."""
    wanted = _simple(text)
    if not wanted:
        return None
    glued = wanted.replace(" ", "")                      # "space x" = "SpaceX"
    for item in items:
        names = [_simple(word) for word in item.words]
        if wanted == item.symbol.lower() or wanted == item.symbol.lower().split(".")[0].removesuffix("-usd") \
                or glued in [name.replace(" ", "") for name in names]:
            return item
    for item in items:                                   # part of the name: "rocket", "cyber security"
        if any(set(wanted.split()) <= set(_simple(word).split()) for word in item.words):
            return item
    close = difflib.get_close_matches(wanted, [_simple(item.name) for item in items], n=1, cutoff=0.78)
    return next((item for item in items if close and _simple(item.name) == close[0]), None)


def find(subject: str, items: list[Item]) -> list[Item] | None:
    """The items sir means. None = the whole list. Raises MarketError for a name that is not on the list."""
    wanted = _simple(subject)
    if wanted in EVERYTHING or subject.lower().strip(" .") in EVERYTHING:
        return None
    for group, test in ((CRYPTO, lambda i: i.is_crypto), (FUNDS, lambda i: i.is_share and "fund" in i.name.lower())):
        if wanted in group and any(map(test, items)):
            return [item for item in items if test(item)]
    one = _find_one(subject, items)
    if one:
        return [one]
    found = []
    for part in re.split(r",|\band\b|&", subject):       # "Nvidia and Tesla"
        if part.strip():
            item = _find_one(part, items)
            if item is None:
                raise MarketError(f"{part.strip()} is not on sir's watchlist.")
            if item not in found:
                found.append(item)
    return found


# ------------------------------------------------------------ speakable text
def _number(value: float, decimals: int) -> str:
    """Rounded, without zeros at the end: the speech engine would read 5.0 as 'five point zero'."""
    text = f"{value:,.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _amount(price: Price) -> str:
    """46198.26 USD -> '46,198 dollars'; the VIX has no currency worth saying."""
    decimals = 0 if price.value >= 1000 else 1 if price.value >= 100 else 2
    unit = CURRENCIES.get(price.currency, price.currency or "")
    return f"{_number(price.value, decimals)} {unit}".strip()


def _move(change: float | None) -> str:
    if change is None:
        return "change unknown"
    if abs(change) < 0.05:
        return "unchanged"
    return f"{'up' if change > 0 else 'down'} {_number(abs(change), 1)} percent"


def _when(at: datetime, now: datetime) -> str:
    """'today' while the exchange trades; otherwise which close the price is from."""
    if now - at <= LIVE:
        return "today"
    if at.date() == now.astimezone(at.tzinfo).date():
        return "at today's close"
    return f"at the last close, on {at:%A}"


def describe_one(item: Item, price: Price, now: datetime) -> str:
    name = item.name[0].upper() + item.name[1:]
    amount = _number(price.value, 1) if item.symbol.startswith("^") else _amount(price)
    return f"{name} is at {amount}, {_move(price.change)} {_when(price.at, now)}."


def describe_list(items: list[Item], prices: dict[str, Price], now: datetime) -> str:
    """How many are up and down, the strongest and weakest, then crypto, gold and the VIX."""
    known = [(item, prices[item.symbol]) for item in items if item.symbol in prices]
    shares = sorted(((i, p) for i, p in known if i.is_share and p.change is not None), key=lambda x: -x[1].change)
    parts = []
    if shares:
        up = sum(p.change >= 0.05 for _, p in shares)
        down = sum(p.change <= -0.05 for _, p in shares)
        when = _when(max(p.at for _, p in shares), now)
        parts.append(f"Of {len(shares)} stocks and funds, {up} are up and {down} are down {when}.")
        strongest = shares[:SHOWN]
        weakest = [pair for pair in reversed(shares) if pair not in strongest][:SHOWN]
        parts.append("Strongest: " + ", ".join(f"{i.name} {_move(p.change)}" for i, p in strongest) + ".")
        if weakest:
            parts.append("Weakest: " + ", ".join(f"{i.name} {_move(p.change)}" for i, p in weakest) + ".")
    others = [f"{i.name} {_move(p.change)}" for i, p in known if not i.is_share]
    if others:
        parts.append("Also: " + ", ".join(others) + ".")
    missing = len(items) - len(known)
    if missing:
        parts.append(f"No price for {missing}.")
    return " ".join(parts)


def mentions(title: str, item: Item) -> bool:
    """Whole words only: 'Apple' is not found in 'pineapple'."""
    return any(re.search(rf"(?<!\w){re.escape(word)}(?!\w)", title, re.IGNORECASE) for word in item.words)


def _quote(headline: Headline, now: datetime) -> str:
    title = headline.title
    if len(title) > MAX_TITLE_CHARS:
        title = title[:MAX_TITLE_CHARS].rsplit(" ", 1)[0] + "..."
    hours = int((now - headline.at).total_seconds() // 3600)
    ago = "just now" if hours < 1 else f"{hours} hour{'s' * (hours > 1)} ago" if hours < 36 else f"{round(hours / 24)} days ago"
    return f"{title} ({headline.source}, {ago})"


def describe_news(items: list[Item], headlines: list[Headline], now: datetime, whole_list: bool) -> str:
    """The newest headlines that really mention these names, at most one per name for the whole list."""
    limit = NEWS_AGE if whole_list else SYMBOL_NEWS_AGE
    recent = sorted((h for h in headlines if now - h.at < limit), key=lambda h: h.at, reverse=True)
    chosen, used = [], set()
    for headline in recent:
        item = next((i for i in items if mentions(headline.title, i)), None)
        if item is None or headline.title in used or (whole_list and item.symbol in used):
            continue
        used |= {headline.title, item.symbol}
        chosen.append(headline)
        if len(chosen) == SHOWN:
            break
    if chosen:
        return "Headlines: " + "; ".join(_quote(h, now) for h in chosen) + "."
    if not whole_list:
        return f"No headlines about {' or '.join(i.name for i in items)} in the last three days."
    if recent:
        return "No headlines about sir's watchlist today. Other market news: " + _quote(recent[0], now) + "."
    return "No market headlines in the last 24 hours."


# ------------------------------------------------------------ the tool
@tool("Read the stock market for sir (read-only): live prices, or the latest news headlines, for his watchlist of "
      "stocks, funds, crypto and gold, or for one name on it. Use it for every question about his stocks, a share price, "
      "or news about the market or one company, for example 'any news on Tesla?'. It cannot buy or sell.",
      {"about": ("string", "a name like Nvidia or Bitcoin, or all for the whole watchlist"),
       "what": ("string", "prices or news", ["prices", "news"])},
      optional=("about", "what"), agent="market")
def market(about="all", what="prices"):
    try:
        items = read_watchlist()
        chosen = find(about, items)
        if what == "news":
            symbol = chosen[0].symbol if chosen and len(chosen) == 1 else None
            return ToolResult(True, describe_news(chosen or items, source.headlines(symbol), clock(), chosen is None))
        wanted = chosen or items
        prices = source.prices([item.symbol for item in wanted])
        if not any(item.symbol in prices for item in wanted):
            return ToolResult(False, f"Yahoo Finance has no price for {wanted[0].name}.")
        if chosen is None:
            return ToolResult(True, describe_list(items, prices, clock()))
        return ToolResult(True, " ".join(
            describe_one(item, prices[item.symbol], clock()) if item.symbol in prices else f"No price for {item.name}."
            for item in chosen))
    except MarketError as error:
        return ToolResult(False, str(error))

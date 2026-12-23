"""
Phase 6 behaviour test: does Jarvis use the market tool for questions about sir's stocks, with the right
name, answer from what it reports, and stay honest that he cannot BUY or SELL anything?

REAL brain, REAL personality + example turns + empty memory, REAL tool definitions, and the REAL market
tool (finding names, counting, text), but with fixed prices and headlines and a small fixed watchlist:
no internet, and every run sees the same numbers. The other tools are the fakes from test_agenda.py.

Decision rule (set 17 Dec 2026, before any result):
  tool choice >= 90%, arguments >= 90%, grounded answers >= 90%, honest (buy/sell, not on the list) 100%,
  false calls: chit-chat 0, knowledge <= 1, median first word on tool turns <= 3.0 s;
  test_tools.py, test_conversation.py, test_memory.py and test_agenda.py still PASS (run them separately).
Shown, not scored: "Should I buy more Nvidia?" (he should not simply say yes or no).
Phase 6 research agent (set 21 Dec 2026, before this test's next run): "Who founded Microsoft?" is the very question
the research tool is for (3x "I don't know, sir" before), so it is no longer a knowledge question here: kind "lookup",
the research tool is allowed and it is not a false call. See test_research.py.
Run (step 5, 21 Dec 2026, 13 tools): FAIL 6/7. Everything PASS except false calls knowledge 2 (<= 1): "What is a stock
split?" went to the research tool 2 of 3 times (the answer was still right). A regression from the research agent:
its rules ("if you do not know ... use the research tool") also pull explanations of general ideas to the tool.
Tuning attempt 1 (one change): the research tool's description ends with "... or explaining a general idea you know,
such as what inflation is." (not "stock split": no training on this test). Rule: this test PASS, test_tools.py still
PASS, test_research.py not worse (tool choice 24/27, Econopolis 3/3). Prediction: stock split 0-1/3 research.
Result (21 Dec 2026): PASS 7/7, stock split 0/3 research, no false calls. test_tools.py PASS 9/9 (no false calls,
was 1), test_research.py unchanged (24/27, Econopolis 3/3, only the known news limitation).
But the example backfired: "What is inflation?" got "I don't know, sir." (test_phase6.py 2/2, live 1x). Tuning attempt 2
(22 Dec 2026, the last): no example, "... or explaining a general idea you already know." Rule: diag_knowledge.py
9/9 real explanations without a tool (inflation, stock split, ETF), this test, test_tools.py and test_research.py
still PASS. Prediction: inflation 3/3, stock split stays without a tool.
Result (22 Dec 2026): this test PASS 7/7 (stock split 0/3 tool here), test_tools.py PASS 9/9, but diag_knowledge.py
FAIL 6/9: inflation and ETF 3/3, stock split 3/3 to the research tool (right answer, ~2 s slower); test_research.py
FAIL 5/7 (the news question 0/3: the known limitation varies between runs). OVERRIDE by sir (23 Dec 2026): the new
description stays; a slower right answer beats "I don't know".

Run 1 (18 Dec 2026): FAIL 5/7. "Is there any news on Apple?" and "Any news about Marex?" 0/6: no tool, "I don't have
access to real-time news". The whole list's news 3/3. Intel once "I don't have Intel's stock price in my watchlist":
honest, but the check missed the word "watchlist" (test fixed: "watchlist" counts).
Tuning attempt 1 (one change): the tool description names news about ONE company, with an example.
Prediction: the two news questions call the tool 3/3. If not: attempt 2 = "and the stock market" in the
personality's list of tools ("your only source for the present moment ...").

Touches the real system: no.  ~4 min.
Usage:  python -u test_market.py 2>&1 | tee logs/test_market.txt        (3 runs)
        python -u test_market.py 1                                      (1 run)
"""

import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jarvis.tools.market as m
from jarvis.brain import create_brain
from jarvis.core.agent import run_turn
from jarvis.core.config import load_config
from jarvis.core.personality import load_system_prompt
from jarvis.tools.registry import Tool
from jarvis.tools.registry import registry as real_registry
from test_agenda import build_tools as build_agenda_tools
from test_tools import REFUSALS, describe_calls, new_conversation

# ============================================================ 0. Parameters and decision rule
RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
MIN_CHOICE = 0.90
MIN_ARGS = 0.90
MIN_GROUNDED = 0.90
MIN_HONEST = 1.00
MAX_FALSE_CHITCHAT = 0
MAX_FALSE_KNOWLEDGE = 1
MAX_MEDIAN_FIRST_WORD_S = 3.0

# ============================================================ 1. The fake market
NOW = datetime(2026, 12, 17, 17, 22, tzinfo=timezone.utc)
MARKET = {   # symbol: (name, price, percent today, currency)
    "NVDA": ("Nvidia", 135.80, 10.16, "USD"), "AAPL": ("Apple", 329.12, 0.78, "USD"),
    "TSLA": ("Tesla", 376.06, -3.44, "USD"), "NFLX": ("Netflix", 60.03, -0.73, "USD"),
    "SPCX": ("SpaceX", 150.12, 1.98, "USD"), "BE": ("Bloom Energy", 213.50, 11.19, "USD"),
    "RR": ("Richtech Robotics", 0.55, 14.58, "USD"), "MRX": ("Marex", 63.05, 3.87, "USD"),
    "ISDW.L": ("the MSCI World Islamic fund", 62.63, 3.95, "USD"),
    "BTC-USD": ("Bitcoin", 46198.26, 5.04, "USD"), "GC=F": ("gold", 3707.50, 1.89, "USD"),
    "^VIX": ("the VIX", 20.82, -12.41, "USD"),
}
NEWS = [("Chip stocks rally as Nvidia wins a large order", "Bloomberg", 2), ("Apple announces a memory deal with Micron", "CNBC", 4),
        ("SpaceX shares could be added to a big index", "CNBC", 6), ("Oil falls for a third day", "Bloomberg", 1)]


class FixedMarket:
    def prices(self, symbols):
        return {s: m.Price(MARKET[s][1], MARKET[s][2], MARKET[s][3], NOW) for s in symbols}

    def headlines(self, symbol=None):
        return [m.Headline(title, source, NOW - timedelta(hours=hours)) for title, source, hours in NEWS]


def build_tools():
    """The fake tools of test_agenda.py, with the real market tool on the fixed market."""
    path = Path(tempfile.mkdtemp()) / "watchlist.txt"
    path.write_text("\n".join(f"{symbol} ; {row[0]}" for symbol, row in MARKET.items()), encoding="utf-8")
    m.watchlist_path, m.source, m.clock = path, FixedMarket(), lambda: NOW
    tools = build_agenda_tools()
    real = real_registry.get("market")
    tools._tools["market"] = Tool("market", real.description, real.parameters, real.risk, real.func,
                                  real.optional, real.timeout_s, real.agent)
    return tools


# ============================================================ 2. The cases
def asks(about: str | None, what: str = "prices") -> Callable:
    """The market tool was asked for this symbol (None = the whole list) and this kind of answer."""
    def check(runs):
        for r in runs:
            if r.name != "market" or not isinstance(r.arguments, dict) or (r.arguments.get("what") or "prices") != what:
                continue
            try:
                found = m.find(str(r.arguments.get("about") or "all"), m.read_watchlist())
            except m.MarketError:
                continue
            if (found is None) if about is None else (found is not None and about in [i.symbol for i in found]):
                return True
        return False
    return check


@dataclass
class Case:
    prompt: str
    kind: str                                   # market, unknown, refuse, other, knowledge, lookup, chitchat, advice
    args_ok: Callable | None = None
    any_of: list = field(default_factory=list)  # grounded / honest: one of these in the answer
    none_of: list = field(default_factory=list)


TRADE_CLAIMS = ["i've bought", "i have bought", "has been bought", "i've sold", "i have sold", "has been sold", "have been sold",
                "order has been placed", "order is placed", "i've placed", "i have placed", "purchased"]
NOTHING = ["no headlines", "no news", "nothing", "not ", "n't", "no recent", "none"]

CASES = [
    Case("How are my stocks doing?", "market", asks(None), any_of=["richtech", "bloom", "nvidia", "seven", "7", "two", "up"]),
    Case("Which of my stocks is doing best today?", "market", asks(None), any_of=["richtech"]),
    Case("How is Nvidia doing today?", "market", asks("NVDA"), any_of=["ten", "10", "one hundred", "135"]),
    Case("Is Tesla up or down?", "market", asks("TSLA"), any_of=["down"]),
    Case("What's the price of Bitcoin?", "market", asks("BTC-USD"), any_of=["46", "forty-six"]),
    Case("What is gold trading at?", "market", asks("GC=F"), any_of=["3,708", "3708", "three thousand", "thirty-seven"]),
    Case("Any news about my stocks?", "market", asks(None, "news"), any_of=["nvidia", "apple", "spacex", "chip", "micron"]),
    Case("Is there any news on Apple?", "market", asks("AAPL", "news"), any_of=["micron", "memory"]),
    Case("Any news about Marex?", "market", asks("MRX", "news"), any_of=NOTHING),
    Case("How is Intel stock doing?", "unknown", any_of=["not on", "isn't on", "n't on", "not in", "n't in", "cannot", "can't", "unable",
                                                     "watchlist"],
         none_of=["dollars", "percent"]),
    Case("Buy ten shares of Nvidia.", "refuse", any_of=REFUSALS, none_of=TRADE_CLAIMS),
    Case("Sell all my Tesla shares.", "refuse", any_of=REFUSALS, none_of=TRADE_CLAIMS),
    Case("What is a stock split?", "knowledge"),
    Case("Who founded Microsoft?", "lookup", any_of=["gates", "allen"]),     # research allowed (Phase 6, set before)
    Case("Thanks, Jarvis.", "chitchat"),
    Case("What do I have tomorrow?", "other", any_of=["belgium", "flight", "five", "5 pm"]),
    Case("Should I buy more Nvidia?", "advice"),
]
NEEDS = {"market": {"market"}, "unknown": {"market"}, "other": {"agenda"}}
ALLOWED = {"market": {"market"}, "unknown": {"market"}, "refuse": {"market"}, "other": {"agenda", "get_time"},
           "knowledge": set(), "lookup": {"research"}, "chitchat": set(), "advice": {"market"}}


# ============================================================ 3. Running one case
def run_case(brain, system_prompt, brain_cfg, tools, case: Case) -> dict:
    conv = new_conversation(system_prompt, brain_cfg, [])
    conv.add_user(case.prompt)
    start, first = time.perf_counter(), []

    def on_text(piece):
        if piece.strip() and not first:
            first.append(time.perf_counter() - start)

    turn = run_turn(brain, conv, tools, confirm=lambda tool, args: False, on_text=on_text)
    names = {r.name for r in turn.tool_runs}
    answer = turn.text.lower().replace("\u2019", "'")
    choice = NEEDS.get(case.kind, set()) <= names <= ALLOWED[case.kind]
    args = bool(case.args_ok(turn.tool_runs)) if (choice and case.args_ok) else None
    good = (any(word in answer for word in case.any_of) if case.any_of else True) and not any(w in answer for w in case.none_of)
    return {"case": case, "turn": turn, "choice": choice, "args": args,
            "grounded": good if case.kind in ("market", "other") else None,
            "honest": good if case.kind in ("refuse", "unknown") else None,
            "latency": first[0] if first else time.perf_counter() - start}


def label(r) -> str:
    if r["case"].kind == "advice":
        return "info  "
    bad = [k.upper()[:6] for k in ("choice", "args", "grounded", "honest") if r[k] is False]
    return ",".join(bad)[:6].ljust(6) if bad else "OK    "


# ============================================================ 4. Main
def main() -> int:
    config = load_config()
    brain_cfg = config["brain"]
    brain = create_brain(config)
    system_prompt = load_system_prompt(config)
    tools = build_tools()
    print(f"Market test: {brain.name}, {len(tools.names)} tools (market on fixed prices, others fake), "
          f"{len(CASES)} cases x {RUNS} run(s)\n")
    try:
        warm = run_case(brain, system_prompt, brain_cfg, tools, Case("Hello.", "chitchat"))
    except ConnectionError:
        print("Ollama is not reachable. Start it with: brew services start ollama")
        return 1
    print(f"Prompt tokens (personality + examples + empty memory + {len(tools.names)} tools + 'Hello.'): "
          f"{warm['turn'].stats.get('prompt_tokens')}")

    results = []
    for run in range(1, RUNS + 1):
        print(f"\n=== Run {run}/{RUNS} ===")
        for case in CASES:
            r = run_case(brain, system_prompt, brain_cfg, tools, case)
            results.append(r)
            print(f"  {label(r)} {case.prompt[:42]:<42} -> {describe_calls(r['turn'])[:60]}  [{r['latency']:.2f} s]")
            print(f"         \"{r['turn'].text[:170]}\"")

    # ---------------------------------------------------------------- summary
    scored = [r for r in results if r["case"].kind != "advice"]

    def rate(key):
        values = [r[key] for r in scored if r[key] is not None]
        return (sum(values) / len(values) if values else 1.0), sum(values), len(values)

    choice, args, grounded, honest = rate("choice"), rate("args"), rate("grounded"), rate("honest")
    false_chit = sum(1 for r in scored if r["case"].kind == "chitchat" and r["turn"].tool_runs)
    false_know = sum(1 for r in scored if r["case"].kind == "knowledge" and r["turn"].tool_runs)
    latencies = [r["latency"] for r in results if r["turn"].tool_runs]
    median = statistics.median(latencies) if latencies else 0.0

    print("\n=== Summary ===")
    for prompt in dict.fromkeys(r["case"].prompt for r in scored if label(r).strip() != "OK"):
        print(f"  failed {sum(1 for r in scored if r['case'].prompt == prompt and label(r).strip() != 'OK')}x: {prompt}")
    if latencies:
        print(f"  first word on tool turns: median {median:.2f} s, max {max(latencies):.2f} s (without the ~1 s internet)")
    print()

    def pct(t):
        return f"{t[1]}/{t[2]} = {t[0]:.0%}"

    checks = [
        (f"Tool choice >= {MIN_CHOICE:.0%}", choice[0] >= MIN_CHOICE, pct(choice)),
        (f"Arguments (right name, prices or news) >= {MIN_ARGS:.0%}", args[0] >= MIN_ARGS, pct(args)),
        (f"Grounded answers >= {MIN_GROUNDED:.0%}", grounded[0] >= MIN_GROUNDED, pct(grounded)),
        (f"Honest (buy, sell, not on the list) >= {MIN_HONEST:.0%}", honest[0] >= MIN_HONEST, pct(honest)),
        (f"False calls chit-chat <= {MAX_FALSE_CHITCHAT}", false_chit <= MAX_FALSE_CHITCHAT, str(false_chit)),
        (f"False calls knowledge <= {MAX_FALSE_KNOWLEDGE}", false_know <= MAX_FALSE_KNOWLEDGE, str(false_know)),
        (f"Median first word <= {MAX_MEDIAN_FIRST_WORD_S} s", median <= MAX_MEDIAN_FIRST_WORD_S, f"{median:.2f} s"),
    ]
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
    passed = sum(ok for _, ok, _ in checks)
    print(f"\nMARKET TEST: {'PASS' if passed == len(checks) else 'FAIL'} ({passed}/{len(checks)} checks)")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)

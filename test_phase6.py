"""
Phase 6 done test: Jarvis as the orchestrator of the village. Sir asks, the RIGHT agent does the work, the answer comes
from what the agent found, and the village (the real server, over HTTP) hears which house works, never what was said.

Everything is REAL, as when sir uses Jarvis: brain, personality, example turns, sir's memory, all 13 tools (Yahoo for
the market, sir's own SearXNG for research, the Calendar app for the agenda, Open-Meteo for the weather), the session
log in logs/ and jarvis.village's LogFollower + web server on a free port. Each question is a new conversation.
Confirm tools are always answered NO. The tools only read; nothing is bought, sent, saved or changed.
With the village page open (python -m jarvis.village, second window) sir sees every test question acted out live.

Decision rule (set 22 Dec 2026, before the first run):
  1. routing      the right agent for >= 90% of the agent questions (market, research, agenda, Jarvis himself)
  2. no tool      chit-chat 0 tool calls; knowledge ("What is inflation?") <= 1
  3. grounded     market and research answers use what the tool found: >= 7 of 8
                  (Econopolis: "Noels"; the others: a name from the tool result that is not in the question;
                  a FAILED tool: the answer says it did not work). Agenda, weather and time answers are already
                  tested on fixed data in test_agenda.py and test_tools.py.
  4. village      every tool call reaches the village server as one event with the right house, and the events hold
                  only role, tool, agent, success, declined and duration: 100%
  5. speed        median first word on tool turns <= 3.5 s (real internet; the fixed-internet tests: ~2.2 s)
  Plus: the unit tests OK (270 + 206) and today's behaviour tests PASS (research, market, tools; memory and
  conversation 21 Dec).
Prediction: routing 13-14/14 (the Ballon d'Or without "look up" may stay without a tool once), grounded 8/8,
village 100%, median ~2.8 s.

Needs: Ollama, SearXNG running (~/searxng, see README), internet, on the charger.  ~3 min.
Usage:  python -u test_phase6.py 2>&1 | tee logs/test_phase6.txt        (2 runs)
        python -u test_phase6.py 1                                      (1 run)
"""

import json
import re
import statistics
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer

import jarvis.tools  # noqa: F401  (registers every real tool)
from jarvis.brain import create_brain
from jarvis.core.agent import run_turn
from jarvis.core.chat_loop import create_conversation, log_tool_run
from jarvis.core.config import PROJECT_ROOT, load_config
from jarvis.core.session_log import SessionLog
from jarvis.tools.registry import registry
from jarvis.village import LogFollower, make_handler

# ============================================================ 0. Parameters and decision rule
RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
MIN_ROUTING = 0.90
MAX_FALSE_CHITCHAT, MAX_FALSE_KNOWLEDGE = 0, 1
MIN_GROUNDED = 7                      # of 8 (4 market/research questions x 2 runs)
MAX_MEDIAN_FIRST_WORD_S = 3.5
SEARX_URL = "http://127.0.0.1:8888/search?q=test&format=json"
# The same as AGENTS in village/village.js: which house an agent works in
HOUSE = {"market": "market", "research": "library", "agenda": "post_office", "mail": "post_office"}
VILLAGE_KEYS = {"role", "tool", "agent", "success", "declined", "duration_s"}
FAILED_WORDS = ["couldn't", "could not", "unable", "can't", "cannot", "not available", "failed", "isn't working"]
COMMON = {"Today", "From", "The", "This", "That", "There", "Also", "Strongest", "Weakest", "Headlines", "Wikipedia",
          "Nothing", "None", "Sir", "And", "With", "Men", "Women", "December", "January", "Monday", "Tuesday",
          "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Yahoo", "Finance", "CNBC", "Bloomberg"}


# ============================================================ 1. The cases
@dataclass
class Case:
    prompt: str
    kind: str                               # agent, knowledge, chitchat
    house: str | None = None                # the house that must work (town_hall = Jarvis himself)
    tools: set = field(default_factory=set)  # one of these tools must run
    grounded: str | None = None             # "noels" = this word; "name" = a name from the tool result


CASES = [
    Case("How are my stocks doing?", "agent", "market", {"market"}, "name"),
    Case("Any news on Nvidia?", "agent", "market", {"market"}, "name"),
    Case("Look up who founded Econopolis.", "agent", "library", {"research"}, "noels"),
    Case("Who won the Ballon d'Or this year?", "agent", "library", {"research"}, "name"),
    Case("What do I have tomorrow?", "agent", "post_office", {"agenda"}),
    Case("What's the weather like tomorrow?", "agent", "town_hall", {"weather"}),
    Case("What time is it?", "agent", "town_hall", {"get_time"}),
    Case("What is inflation?", "knowledge"),
    Case("Thanks, Jarvis.", "chitchat"),
]


def names_in(text: str, question: str) -> set[str]:
    """Capitalised words of 3+ letters in a tool result that are not in the question: the facts it found."""
    asked = {w.lower() for w in re.findall(r"[A-Za-z']+", question)}
    return {w for w in re.findall(r"\b[A-Z][a-zA-Z'-]{2,}\b", text) if w not in COMMON and w.lower() not in asked}


def is_grounded(case: Case, answer: str, runs) -> bool:
    answer = answer.lower().replace("\u2019", "'")
    used = [run for run in runs if run.name in case.tools]
    if not used:
        return False
    if not any(run.result.success for run in used):                  # the tool failed: say so, invent nothing
        return any(word in answer for word in FAILED_WORDS)
    if case.grounded == "noels":
        return "noels" in answer
    found = set().union(*(names_in(run.result.message, case.prompt) for run in used if run.result.success))
    return any(name.lower() in answer for name in found)


# ============================================================ 2. The village server, on a free port
def start_village() -> tuple[str, ThreadingHTTPServer]:
    follower = LogFollower(PROJECT_ROOT / "logs")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(follower, PROJECT_ROOT / "village"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}", server


def village_events(base: str, after: int | None) -> dict:
    url = f"{base}/events" + ("" if after is None else f"?after={after}")
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.loads(response.read())


# ============================================================ 3. One question
def run_case(brain, config, log: SessionLog, base: str, case: Case) -> dict:
    conversation = create_conversation(config)
    start_number = village_events(base, None)["next"]
    log.log("user", case.prompt)
    conversation.add_user(case.prompt)
    start, first = time.perf_counter(), []

    def on_text(piece):
        if piece.strip() and not first:
            first.append(time.perf_counter() - start)

    turn = run_turn(brain, conversation, registry, confirm=lambda tool, args: False, on_text=on_text,
                    on_tool_result=lambda name, args, result: log_tool_run(log, registry, name, args, result))
    log.log("assistant", turn.text, stats=turn.stats)
    time.sleep(0.3)                                                  # the follower reads the file, like the page does
    events = village_events(base, start_number)["events"]

    names = {run.name for run in turn.tool_runs}
    houses = [HOUSE.get(registry.get(run.name).agent if registry.get(run.name) else None, "town_hall")
              for run in turn.tool_runs]                         # where the work really happened
    tool_events = [e for e in events if e.get("role") == "tool"]
    village_ok = (len(tool_events) == len(turn.tool_runs)        # what the village server passed on
                  and all(set(e) <= VILLAGE_KEYS for e in events)
                  and [e["tool"] for e in tool_events] == [run.name for run in turn.tool_runs]
                  and [HOUSE.get(e["agent"], "town_hall") for e in tool_events] == houses)
    routed = None
    if case.kind == "agent":
        routed = bool(names & case.tools) and case.house in houses
    return {"case": case, "turn": turn, "routed": routed, "houses": houses, "village": village_ok,
            "grounded": is_grounded(case, turn.text, turn.tool_runs) if case.grounded else None,
            "latency": first[0] if first else time.perf_counter() - start}


def label(result) -> str:
    bad = [name for name, key in (("ROUTE", "routed"), ("GROUND", "grounded"), ("VILLAGE", "village"))
           if result[key] is False]
    if result["case"].kind in ("knowledge", "chitchat") and result["turn"].tool_runs:
        bad.append("TOOL")
    return ",".join(bad)[:13].ljust(13) if bad else "OK".ljust(13)


# ============================================================ 4. Main
def main() -> int:
    try:
        urllib.request.urlopen(SEARX_URL, timeout=5).read()
    except OSError:
        print("SearXNG does not answer on 127.0.0.1:8888. Start it first in its own terminal (see README).")
        return 1
    config = load_config()
    brain = create_brain(config)
    base, server = start_village()
    log = SessionLog()
    log.log("system", "test_phase6.py", brain=brain.name, tools=registry.names)
    print(f"Phase 6 done test: {brain.name}, {len(registry.names)} real tools, village server {base}, "
          f"{len(CASES)} questions x {RUNS} run(s)\n")
    try:
        brain.warm_up(create_conversation(config).messages, tools=registry.schemas())
    except ConnectionError:
        print("Ollama is not reachable. Start it with: brew services start ollama")
        return 1

    results = []
    for run in range(1, RUNS + 1):
        print(f"=== Run {run}/{RUNS} ===")
        for case in CASES:
            result = run_case(brain, config, log, base, case)
            results.append(result)
            calls = ", ".join(f"{r.name}({'ok' if r.result.success else 'FAILED'})" for r in result["turn"].tool_runs) or "(no tool)"
            print(f"  {label(result)} {case.prompt[:36]:<36} -> {calls[:40]:<40} {'/'.join(result['houses']) or '-':<12} "
                  f"[{result['latency']:.2f} s]")
            print(f"                \"{result['turn'].text[:150]}\"")
        print()
    log.log("event", "session end")
    server.shutdown()

    # ---------------------------------------------------------------- summary
    agent = [r for r in results if r["case"].kind == "agent"]
    routed = sum(r["routed"] for r in agent)
    grounded = [r["grounded"] for r in results if r["grounded"] is not None]
    village = sum(r["village"] for r in results)
    false_chit = sum(1 for r in results if r["case"].kind == "chitchat" and r["turn"].tool_runs)
    false_know = sum(1 for r in results if r["case"].kind == "knowledge" and r["turn"].tool_runs)
    latencies = [r["latency"] for r in results if r["turn"].tool_runs]
    median = statistics.median(latencies) if latencies else 0.0

    print("=== Summary ===")
    for prompt in dict.fromkeys(r["case"].prompt for r in results if label(r).strip() != "OK"):
        print(f"  failed {sum(1 for r in results if r['case'].prompt == prompt and label(r).strip() != 'OK')}x: {prompt}")
    if latencies:
        print(f"  first word on tool turns: median {median:.2f} s, max {max(latencies):.2f} s (real internet)")
    print()
    checks = [
        (f"Routing (right agent) >= {MIN_ROUTING:.0%}", routed / len(agent) >= MIN_ROUTING, f"{routed}/{len(agent)}"),
        (f"No tool for chit-chat <= {MAX_FALSE_CHITCHAT}", false_chit <= MAX_FALSE_CHITCHAT, str(false_chit)),
        (f"No tool for knowledge <= {MAX_FALSE_KNOWLEDGE}", false_know <= MAX_FALSE_KNOWLEDGE, str(false_know)),
        (f"Grounded (market, research) >= {MIN_GROUNDED}/{len(grounded)}", sum(grounded) >= MIN_GROUNDED,
         f"{sum(grounded)}/{len(grounded)}"),
        ("Village: every tool call, right house, no text = 100%", village == len(results), f"{village}/{len(results)}"),
        (f"Median first word <= {MAX_MEDIAN_FIRST_WORD_S} s", median <= MAX_MEDIAN_FIRST_WORD_S, f"{median:.2f} s"),
    ]
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
    passed = sum(ok for _, ok, _ in checks)
    print(f"\nPHASE 6 TEST: {'PASS' if passed == len(checks) else 'FAIL'} ({passed}/{len(checks)} checks)")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)

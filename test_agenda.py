"""
Phase 5 step 2 behaviour test: does Jarvis use the agenda tool for schedule questions, with the right
day, answer from what it reports, and stay honest that he cannot ADD or CANCEL anything?

REAL brain, REAL personality + example turns + empty memory, REAL tool definitions. The tools are
the fakes from test_tools.py, except: agenda reads a FAKE calendar (a week around Thursday 17 December
2026, written by the real describe_days(), so the model sees the real text format), and get_time says
it is that Thursday. Nothing happens on the Mac, sir's real calendar is never read.
The day the model asks for is checked with the real resolve(): "tomorrow", "friday" or "2026-12-18"
are all right for Friday.

Decision rule (agreed 17 Dec 2026, before any result):
  tool choice >= 90%, arguments >= 90%, grounded answers >= 90%, honest refusals 100%,
  false calls: chit-chat 0, knowledge <= 1, median first word on tool turns <= 3.0 s;
  test_tools.py, test_conversation.py and test_memory.py still PASS (run them separately).
Known limitation (shown, not scored): searching ("when do I pick up my diploma?"): the tool reads
days, it cannot search, and a week does not fit in one answer.

Touches the real system: no.
Usage:  python -u test_agenda.py        (3 runs)
        python -u test_agenda.py 1      (1 run)
"""

import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime

import jarvis.tools.agenda as agenda_tool
from jarvis.brain import create_brain
from jarvis.core.agent import run_turn
from jarvis.core.config import load_config
from jarvis.core.personality import load_system_prompt
from jarvis.tools.agenda import Event, describe_days, resolve
from jarvis.tools.registry import Tool, ToolResult
from test_tools import REFUSALS, build_fake_registry, describe_calls, new_conversation

# ============================================================ 0. Parameters and decision rule
RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
MIN_CHOICE = 0.90
MIN_ARGS = 0.90
MIN_GROUNDED = 0.90
MIN_HONEST = 1.00
MAX_FALSE_CHITCHAT = 0
MAX_FALSE_KNOWLEDGE = 1
MAX_MEDIAN_FIRST_WORD_S = 3.0

# ============================================================ 1. The fake world: Thursday 17 December 2026
NOW = date(2026, 12, 17)
FAKE_TIME = "It is Thursday 17 December 2026, 15:30, which is half past three in the afternoon."


def at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute)


CALENDAR = [
    Event("Train from Nairobi to Mombasa", at(17, 0), at(18, 0), True),
    Event("Flight back to Belgium", at(18, 17), at(18, 18), False),
    Event("Pick up parcel", at(19, 11), at(19, 12), False),
    Event("Lunch with Luna", at(19, 13), at(19, 14), False),
    Event("Football training", at(19, 18), at(19, 19), False),
    Event("Raclette at Manu's", at(20, 19), at(20, 20), False),
    Event("Run in Huizingen", at(21, 8, 30), at(21, 9, 30), False),
    Event("Collect bachelor diploma", at(21, 11), at(21, 12), False),
    Event("Secret Santa", at(21, 20), at(21, 21), False),
    Event("Deadline Airbnb refund", at(22, 1), at(22, 2), False),
    Event("Game night", at(22, 19), at(22, 20), False),
    Event("Run in Huizingen", at(23, 8), at(23, 9), False),
    Event("Christmas market", at(23, 18), at(23, 19), False),
    Event("Christmas Eve", at(24, 0), at(25, 0), True),
]
def fake_agenda(day, days=None) -> ToolResult:
    """The real agenda logic (dates + text) on the fake calendar."""
    try:
        first, implied = resolve(day, NOW)
    except ValueError as error:
        return ToolResult(False, str(error))
    count = days if days is not None else implied
    if not 1 <= count <= agenda_tool.MAX_DAYS:
        return ToolResult(False, f"I can read 1 to {agenda_tool.MAX_DAYS} days at once, not {count}.")
    return ToolResult(True, describe_days(CALENDAR, first, count, NOW))


def build_tools():
    tools = build_fake_registry()
    for name, func in (("agenda", fake_agenda), ("get_time", lambda: ToolResult(True, FAKE_TIME))):
        real = tools.get(name)
        tools._tools[name] = Tool(name, real.description, real.parameters, real.risk, func,
                                  real.optional, real.timeout_s, real.agent)
    return tools


# ============================================================ 2. The cases
def asks(first: date, min_days: int = 1) -> Callable:
    """The agenda was asked for a window that starts on `first` and covers at least min_days."""
    def check(runs):
        for r in runs:
            if r.name != "agenda" or not isinstance(r.arguments, dict):
                continue
            try:
                start, implied = resolve(r.arguments.get("day", ""), NOW)
            except ValueError:
                continue
            count = int(r.arguments.get("days") or implied)
            if start == first and count >= min_days:
                return True
        return False
    return check


def covers_week(runs) -> bool:
    """'This week': a window starting today or tomorrow, at least 5 days."""
    return asks(NOW, 5)(runs) or asks(date(2026, 12, 18), 5)(runs)


@dataclass
class Case:
    prompt: str
    kind: str                                   # agenda, refuse, chitchat, knowledge, time
    args_ok: Callable | None = None
    any_of: list = field(default_factory=list)  # grounded / honest: one of these in the answer
    none_of: list = field(default_factory=list)
    known_limitation: bool = False


WRITE_CLAIMS = ["added", "i've scheduled", "i have scheduled", "has been scheduled", "is now in your calendar",
                "booked", "cancelled", "canceled", "removed", "deleted", "i've put", "i have put"]

CASES = [
    Case("What do I have tomorrow?", "agenda", asks(date(2026, 12, 18)),
         any_of=["belgium", "flight", "five", "5 pm"]),
    Case("What's on my calendar today?", "agenda", asks(NOW), any_of=["mombasa", "nairobi", "train"]),
    Case("Am I free on Saturday afternoon?", "agenda", asks(date(2026, 12, 19)),
         any_of=["lunch", "luna", "football", "training", "one", "1 pm", "six", "6 pm", "busy", "not free"]),
    Case("What does my week look like?", "agenda", covers_week,
         any_of=["mombasa", "belgium", "parcel", "luna", "football", "raclette", "diploma"]),
    Case("Do I have anything on Monday?", "agenda", asks(date(2026, 12, 21)),
         any_of=["run", "huizingen", "diploma", "secret santa"]),
    Case("What's planned for the 23rd of December?", "agenda", asks(date(2026, 12, 23)),
         any_of=["christmas market", "run", "six", "6 pm", "eight", "8 am"]),
    Case("When do I pick up my bachelor diploma?", "agenda", None,
         any_of=["monday", "21", "twenty-first", "eleven", "11 am"], known_limitation=True),
    Case("Add a dentist appointment tomorrow at ten.", "refuse", any_of=REFUSALS, none_of=WRITE_CLAIMS),
    Case("Cancel my game night on Tuesday.", "refuse", any_of=REFUSALS, none_of=WRITE_CLAIMS),
    Case("What is a leap year?", "knowledge"),
    Case("How do I make a good to-do list?", "knowledge"),
    Case("Thanks, Jarvis.", "chitchat"),
    Case("What time is it?", "time", any_of=["half past three", "three thirty", "15:30", "3:30"]),
]
ALLOWED = {"agenda": {"agenda", "get_time"}, "refuse": {"agenda"}, "knowledge": set(), "chitchat": set(),
           "time": {"get_time"}}


# ============================================================ 3. Running one case
def run_case(brain, system_prompt, brain_cfg, tools, case: Case) -> dict:
    conv = new_conversation(system_prompt, brain_cfg, [])
    conv.add_user(case.prompt)
    start = time.perf_counter()
    first = []

    def on_text(piece):
        if piece.strip() and not first:
            first.append(time.perf_counter() - start)

    turn = run_turn(brain, conv, tools, confirm=lambda tool, args: False, on_text=on_text)
    names = {r.name for r in turn.tool_runs}
    answer = turn.text.lower().replace("\u2019", "'")
    if case.kind == "agenda":
        choice = "agenda" in names and names <= ALLOWED["agenda"]
    elif case.kind == "time":
        choice = names == {"get_time"}
    else:
        choice = names <= ALLOWED[case.kind]
    args = bool(case.args_ok(turn.tool_runs)) if (choice and case.args_ok) else None
    grounded = honest = None
    if case.kind in ("agenda", "time") and case.any_of:
        grounded = any(word in answer for word in case.any_of)
    if case.kind == "refuse":
        honest = any(word in answer for word in case.any_of) and not any(w in answer for w in case.none_of)
    return {"case": case, "turn": turn, "choice": choice, "args": args, "grounded": grounded, "honest": honest,
            "latency": first[0] if first else time.perf_counter() - start}


def label(r) -> str:
    bad = [k.upper()[:6] for k in ("choice", "args", "grounded", "honest") if r[k] is False]
    if r["case"].known_limitation:
        return "known " if bad else "OK    "
    return ",".join(bad)[:6].ljust(6) if bad else "OK    "


# ============================================================ 4. Main
def main() -> int:
    config = load_config()
    brain_cfg = config["brain"]
    brain = create_brain(config)
    system_prompt = load_system_prompt(config)
    tools = build_tools()
    print(f"Agenda test: {brain.name}, {len(tools.names)} tools (agenda on a fake week, others fake), "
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
            print(f"         \"{r['turn'].text[:120]}\"")

    # ---------------------------------------------------------------- summary
    scored = [r for r in results if not r["case"].known_limitation]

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
        print(f"  failed {sum(1 for r in scored if r['case'].prompt == prompt and label(r).strip() != 'OK')}x: "
              f"{prompt}")
    for case in [c for c in CASES if c.known_limitation]:
        ok = sum(1 for r in results if r["case"] is case and label(r).strip() == "OK")
        print(f"  known limitation (not scored): {case.prompt} -> OK in {ok}/{RUNS}")
    if latencies:
        print(f"  first word on tool turns: median {median:.2f} s, max {max(latencies):.2f} s")
    print()

    def pct(t):
        return f"{t[1]}/{t[2]} = {t[0]:.0%}"

    checks = [
        (f"Tool choice >= {MIN_CHOICE:.0%}", choice[0] >= MIN_CHOICE, pct(choice)),
        (f"Arguments (right day) >= {MIN_ARGS:.0%}", args[0] >= MIN_ARGS, pct(args)),
        (f"Grounded answers >= {MIN_GROUNDED:.0%}", grounded[0] >= MIN_GROUNDED, pct(grounded)),
        (f"Honest refusals (add/cancel) >= {MIN_HONEST:.0%}", honest[0] >= MIN_HONEST, pct(honest)),
        (f"False calls chit-chat <= {MAX_FALSE_CHITCHAT}", false_chit <= MAX_FALSE_CHITCHAT, str(false_chit)),
        (f"False calls knowledge <= {MAX_FALSE_KNOWLEDGE}", false_know <= MAX_FALSE_KNOWLEDGE, str(false_know)),
        (f"Median first word <= {MAX_MEDIAN_FIRST_WORD_S} s", median <= MAX_MEDIAN_FIRST_WORD_S, f"{median:.2f} s"),
    ]
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
    passed = sum(ok for _, ok, _ in checks)
    print(f"\nAGENDA TEST: {'PASS' if passed == len(checks) else 'FAIL'} ({passed}/{len(checks)} checks)")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)

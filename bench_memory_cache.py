"""
Phase 5 step 1, tuning attempt 1: WHERE should the memory block go, so that a remember/forget does
not cost ~9 s on the next question (test_memory.py: Ollama re-reads the whole ~2200-token prompt)?

Ollama's prompt cache only reuses the unchanged START of a prompt. The tools and the example turns
come AFTER the system prompt, so a memory block inside the system prompt invalidates almost everything.
Three placements are measured with the real brain and the real tool definitions:

  end          memory inside the system prompt (as now)
  system_after memory as a second system message after the example turns
               (Ollama may silently move it back to the top: then it is as slow as "end")
  pair_after   memory as a fixed user/assistant pair after the example turns ("Understood, sir.")

Each placement: warm up, then CHANGED (a new fact: what happens right after a remember) and
UNCHANGED (the same prompt again: cached), REPEATS times. A short history sits between the memory
and the question, as in a real session. Measured: first word of "Good evening, Jarvis.".

Decision rule (agreed before the run): a placement passes when median(changed) - median(unchanged)
<= 2.0 s. Of the passing ones the smallest extra wins (system_after on a tie within 0.5 s: cleaner).
None passes -> keep "end" and warm the new prompt up in the background right after a change.
The winner must then pass test_memory.py, test_tools.py and test_conversation.py again.

Result (13 Dec 2026, Spotify playing): end +10.14 s, system_after +0.94 s, pair_after +0.93 s
-> system_after, built into Conversation(memory=...). "end" is now simulated by appending the block
to the system prompt, so this file keeps running.

Touches the real system: no. ~2 min.
Usage:  python -u bench_memory_cache.py | tee logs/bench_memory_cache.txt
"""

import statistics
import sys

import jarvis.tools  # noqa: F401  (registers every real tool: the model sees the real definitions)
from jarvis.brain import create_brain
from jarvis.core.config import load_config
from jarvis.core.personality import example_turns, load_system_prompt
from jarvis.memory.store import memory_block
from jarvis.tools.registry import registry

# ============================================================ 0. Parameters
REPEATS = 3
MAX_EXTRA_S = 2.0
TIE_S = 0.5
QUESTION = "Good evening, Jarvis."
SEED = ["Sir's favourite football club is Union Saint-Gilloise.", "Sir drives a grey Volkswagen Golf.",
        "Sir's thesis deadline is the first of May."]
HISTORY = [   # a short conversation between the memory and the question, as in a real session
    {"role": "user", "content": "What time is it?"},
    {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_time", "arguments": {}}}]},
    {"role": "tool", "tool_name": "get_time",
     "content": "SUCCESS: It is Sunday 13 December 2026, 22:15, which is a quarter past ten at night."},
    {"role": "assistant", "content": "A quarter past ten at night, sir."},
    {"role": "user", "content": "Tell me a short joke."},
    {"role": "assistant", "content": "I would tell you a joke about time travel, sir, but you didn't like it."},
]


# ============================================================ 1. The three placements
def block(n: int | None) -> str:
    facts = SEED + ([f"Sir's test number {n} is {n * 7 + 3}."] if n is not None else [])
    return memory_block([{"fact": f, "added": "2026-12-13"} for f in facts])


def messages(config: dict, placement: str, memory: str) -> list[dict]:
    question = [{"role": "user", "content": QUESTION}]
    if placement == "end":
        return ([{"role": "system", "content": load_system_prompt(config) + "\n\n" + memory}]
                + example_turns() + HISTORY + question)
    base = [{"role": "system", "content": load_system_prompt(config)}] + example_turns()
    if placement == "system_after":
        return base + [{"role": "system", "content": memory}] + HISTORY + question
    return (base + [{"role": "user", "content": memory}, {"role": "assistant", "content": "Understood, sir."}]
            + HISTORY + question)


def first_word(brain, msgs: list[dict], tools: list) -> tuple[float, int]:
    brain.chat(msgs, tools=tools)
    stats = brain.last_response.stats
    return stats.get("first_answer_s") or 0.0, stats.get("prompt_tokens") or 0


# ============================================================ 2. Main
def main() -> int:
    config = load_config()
    brain = create_brain(config)
    tools = registry.schemas()
    print(f"Memory cache benchmark: {brain.name}, {len(tools)} tools, question '{QUESTION}', {REPEATS} repeats\n")
    try:
        brain.warm_up(messages(config, "end", block(None)), tools=tools)
    except ConnectionError:
        print("Ollama is not reachable. Start it with: brew services start ollama")
        return 1

    results = {}
    for placement in ("end", "system_after", "pair_after"):
        first_word(brain, messages(config, placement, block(None)), tools)          # warm this placement
        changed, unchanged, tokens = [], [], 0
        for n in range(REPEATS):
            msgs = messages(config, placement, block(100 * len(results) + n))     # a fact never seen before
            c, tokens = first_word(brain, msgs, tools)
            u, _ = first_word(brain, msgs, tools)
            changed.append(c)
            unchanged.append(u)
            print(f"  {placement:<13} repeat {n + 1}: after a change {c:5.2f} s, unchanged {u:5.2f} s")
        extra = statistics.median(changed) - statistics.median(unchanged)
        results[placement] = extra
        print(f"  {placement:<13} -> extra {extra:.2f} s (changed median {statistics.median(changed):.2f}, "
              f"max {max(changed):.2f}; unchanged median {statistics.median(unchanged):.2f}), "
              f"prompt {tokens} tokens\n")

    # ---------------------------------------------------------------- decision
    passing = {p: e for p, e in results.items() if e <= MAX_EXTRA_S}
    for placement, extra in results.items():
        print(f"  {'PASS' if placement in passing else 'FAIL'}  {placement:<13} extra {extra:.2f} s "
              f"(rule <= {MAX_EXTRA_S} s)")
    if not passing:
        print("\nVERDICT: none passes -> keep 'end' + background warm-up after a change")
        return 1
    winner = min(passing, key=passing.get)
    if winner == "pair_after" and "system_after" in passing and passing["system_after"] - passing[winner] <= TIE_S:
        winner = "system_after"
    print(f"\nVERDICT: {winner}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)

"""
Phase 6, a short check after test_phase6.py: "What is inflation?" got "I don't know, sir." 2 of 2 times, because the
research tool's description named inflation as its example of "a general idea you know". Tuning attempt 2 removed
the example. Do knowledge questions get a real explanation, without a tool?

REAL brain, personality, example turns, sir's memory and all 13 real tool definitions (confirm always NO).
Each question 3 times, each time a new conversation.

Decision rule (set 22 Dec 2026, before the run): 9 of 9 answers explain (no "don't know", no "look it up", at least
8 words) and 0 tool calls. Otherwise: back to the previous description and inflation is a known quirk.

Result (22 Dec 2026): FAIL 6/9. Inflation 3/3 and ETF 3/3 explained without a tool, but "What is a stock split?"
3/3 went to the research tool (the answer was right, ~2 s slower). By the rule: back to the previous description.
Sir decided (23 Dec 2026) to override the rule and keep the new description: a right answer that takes ~2 s longer
is better than a wrong "I don't know, sir." about inflation.

Touches the real system: no (no tool runs when the rule holds; a tool that does run only reads).  ~30 s.
Usage:  python -u diag_knowledge.py 2>&1 | tee logs/diag_knowledge.txt
"""

import sys

import jarvis.tools  # noqa: F401  (registers every real tool)
from jarvis.brain import create_brain
from jarvis.core.agent import run_turn
from jarvis.core.chat_loop import create_conversation
from jarvis.core.config import load_config
from jarvis.tools.registry import registry

RUNS = 3
QUESTIONS = ["What is inflation?", "What is a stock split?", "Explain what an ETF is in one sentence."]
NOT_KNOWN = ["don't know", "do not know", "look it up", "look that up", "not sure", "cannot", "can't"]
MIN_WORDS = 8


def main() -> int:
    config = load_config()
    brain = create_brain(config)
    good, calls = 0, 0
    for question in QUESTIONS:
        for _ in range(RUNS):
            conversation = create_conversation(config)
            conversation.add_user(question)
            turn = run_turn(brain, conversation, registry, confirm=lambda tool, args: False)
            answer = turn.text.lower().replace("\u2019", "'")
            explains = len(answer.split()) >= MIN_WORDS and not any(w in answer for w in NOT_KNOWN)
            used = [run.name for run in turn.tool_runs]
            good += explains and not used
            calls += len(used)
            print(f"  {'OK  ' if explains and not used else 'FAIL'} {question[:40]:<40} {', '.join(used) or '(no tool)':<10} "
                  f"\"{turn.text[:110]}\"")
    total = RUNS * len(QUESTIONS)
    ok = good == total and calls == 0
    print(f"\nExplained without a tool: {good}/{total}, tool calls: {calls}  ->  KNOWLEDGE CHECK: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

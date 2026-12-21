"""
Phase 6, research agent, diagnosis (not a tuning attempt: nothing in Jarvis changes).

test_research.py: "Who founded Econopolis?" and "What happened with the Belgian government this week?" got
"I don't know ..." 18 of 18 times, also after two tuning attempts. Suspect: the memory block, the LAST thing before
sir's question, ends with the Phase 5 recall rule "... say plainly that you don't know; never guess." and the answers
copy it almost word for word.

The same two questions (plus "Who founded Microsoft?" as a check), each 3 times, in two variants:
  with     the memory block as Jarvis uses it (empty memory + the recall rule)
  without  the same block without the recall rule
Same brain, personality, example turns and tools as test_research.py (research on the fixed internet).

Decision rule (set 21 Dec 2026, before the run): the recall rule is the cause when the two questions use the research
tool >= 4 of 6 times WITHOUT it and <= 1 of 6 times WITH it. Then tuning attempt 3 changes that one rule.
Otherwise the cause is something else: no attempt 3, the misses become a known limitation.

Result (21 Dec 2026): with the rule 0/6, without 3/6 -> by the rule above: NOT the cause. But the two questions have
two different causes, and the rule wrongly lumped them together (my mistake):
  - Econopolis: with the rule 0/3, without 3/3 research ("founded in 2007 by the economist Geert Noels"): the rule IS
    the cause for an unknown fact.
  - The Belgian government: 0/3 both ways: "I don't have access to real-time news" (the model's own news refusal,
    the same sentence as test_market.py run 1).
Sir decided (21 Dec 2026) to override the rule for the recall rule only: tuning attempt 3 changes that one sentence
(jarvis/memory/store.py). The news refusal stays a known limitation.

Touches the real system: no.  ~1 min.  Usage:  python -u diag_research_recall.py 2>&1 | tee logs/diag_research_recall.txt
"""

import sys

from jarvis.brain import create_brain
from jarvis.core.agent import run_turn
from jarvis.core.config import load_config
from jarvis.core.conversation import Conversation
from jarvis.core.personality import example_turns, load_system_prompt
from jarvis.memory.store import RECALL_RULE, memory_block
from test_research import build_tools

# ============================================================ 0. Parameters and decision rule
RUNS = 3
QUESTIONS = ["Who founded Econopolis?", "What happened with the Belgian government this week?"]
CHECK = "Who founded Microsoft?"            # already 3/3 research: should stay so in both variants
MIN_WITHOUT, MAX_WITH = 4, 1


def block(with_rule: bool) -> str:
    full = memory_block([])
    return full if with_rule else full.replace(RECALL_RULE, "").strip()


def ask(brain, system_prompt, brain_cfg, tools, question: str, with_rule: bool):
    conv = Conversation(system_prompt, context_length=brain_cfg.get("context_length", 4096),
                        max_tokens=brain_cfg.get("max_tokens", 512), examples=example_turns(), memory=block(with_rule))
    conv.add_user(question)
    turn = run_turn(brain, conv, tools, confirm=lambda tool, args: False)
    return any(run.name == "research" for run in turn.tool_runs), turn.text


def main() -> int:
    config = load_config()
    brain_cfg = config["brain"]
    brain = create_brain(config)
    system_prompt = load_system_prompt(config)
    tools = build_tools()
    assert RECALL_RULE in block(True) and RECALL_RULE not in block(False)
    print(f"Memory block WITH the rule:    {block(True)!r}\nMemory block WITHOUT the rule: {block(False)!r}\n")

    counts = {}
    for with_rule in (True, False):
        name = "with" if with_rule else "without"
        counts[name] = 0
        print(f"=== {name} the recall rule ===")
        for question in QUESTIONS + [CHECK]:
            for _ in range(RUNS):
                searched, text = ask(brain, system_prompt, brain_cfg, tools, question, with_rule)
                if question in QUESTIONS:
                    counts[name] += searched
                print(f"  {'research' if searched else 'no tool '}  {question[:44]:<44} \"{text[:90]}\"")
        print()

    tries = RUNS * len(QUESTIONS)
    cause = counts["without"] >= MIN_WITHOUT and counts["with"] <= MAX_WITH
    print(f"Research on the two questions: with the rule {counts['with']}/{tries} (<= {MAX_WITH}), "
          f"without {counts['without']}/{tries} (>= {MIN_WITHOUT})")
    print(f"DIAGNOSIS: the recall rule {'IS' if cause else 'is NOT'} the cause -> "
          f"{'tuning attempt 3 changes that rule' if cause else 'known limitation, no attempt 3'}.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)

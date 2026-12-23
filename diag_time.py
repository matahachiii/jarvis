"""
Phase 4 voice test, smoke run (23 Dec 2026): the tool said "12:14, ... fourteen minutes past twelve", Jarvis said
"twelve minutes past twelve". How often does the model change the time that get_time gave it?

REAL brain, personality, example turns, memory and all 13 real tool definitions; only the clock is fake.
24 times, each in a new conversation: 12 between 12:01 and 12:29 (is "... past twelve" the problem?) and 12 others.

Decision rule (set 23 Dec 2026, before the run): at least 23 of 24 right -> a rare slip: note it, go on with the voice
test. 22 or less -> fix it first (max 2 tuning attempts, this script is the judge).
Right = every time in the answer is the tool's time, and there is at least one. "NO TIME" = none found: not right.

Result 1 (23 Dec 2026): FAIL 19/24. All 5 errors past twelve (7/12), and all 5 said "twelve minutes past twelve";
other hours 12/12. Tuning attempt 1: the tool says "fourteen minutes past noon" (as it already did for midnight).
Result 2 (23 Dec 2026), after attempt 1: PASS 24/24 (past twelve 12/12, other 12/12).

Touches the real system: no (get_time only reads the fake clock; confirm is always NO).  ~1-2 min.
Usage:  python -u diag_time.py 2>&1 | tee logs/diag_time.txt
"""

import re
import sys
from datetime import datetime

QUESTION = "What time is it?"
NOON = ["12:01", "12:03", "12:07", "12:11", "12:13", "12:14", "12:16", "12:18", "12:19", "12:22", "12:26", "12:29"]
OTHER = ["07:08", "08:14", "09:41", "10:15", "11:23", "13:12", "14:37", "15:30", "16:52", "18:19", "20:46", "22:33"]
MIN_RIGHT = 23

# ------------------------------------------------------------ find every time in an answer
ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
NUMBERS = {word: value for value, word in enumerate(ONES)}
for _tens, _word in ((20, "twenty"), (30, "thirty"), (40, "forty"), (50, "fifty")):
    NUMBERS[_word] = _tens
    for _one in range(1, 10):
        NUMBERS[f"{_word}-{ONES[_one]}"] = _tens + _one
AMOUNTS = {**NUMBERS, "a quarter": 15, "quarter": 15, "half": 30}
HOURS = {**{word: value for word, value in NUMBERS.items() if value < 24}, "noon": 12, "midnight": 0}


def _any(words) -> str:
    return "(" + "|".join(sorted(words, key=len, reverse=True)) + ")"


DIGITS = re.compile(r"\b(\d{1,2})[:.](\d{2})\b")
PAST_TO = re.compile(rf"\b{_any(AMOUNTS)}(?: minutes?)? (past|to) {_any(HOURS)}\b")
SPOKEN_24H = re.compile(rf"\b{_any(w for w, v in NUMBERS.items() if v < 24)} "
                        rf"{_any(w for w, v in NUMBERS.items() if v >= 10)}\b(?! minutes?\b| past\b| to\b)")


def times_in(text: str) -> list[int]:
    """Every time in the text, as minutes on a 12-hour clock."""
    text = text.lower().replace("\u2011", "-")
    text = text.replace("twenty twenty-six", " ")                    # the year 2026 is not 20:26
    found = [int(h) * 60 + int(m) for h, m in DIGITS.findall(text) if int(h) < 24 and int(m) < 60]
    for amount, link, hour in PAST_TO.findall(text):
        found.append(HOURS[hour] * 60 + (AMOUNTS[amount] if link == "past" else -AMOUNTS[amount]))
    found += [NUMBERS[h] * 60 + NUMBERS[m] for h, m in SPOKEN_24H.findall(text)]
    return [minutes % 720 for minutes in found]


def verdict(text: str, clock: str) -> str:
    hour, minute = map(int, clock.split(":"))
    found = times_in(text)
    if not found:
        return "NO TIME"
    return "OK" if set(found) == {(hour * 60 + minute) % 720} else "WRONG"


# ------------------------------------------------------------ the run
def main() -> int:
    import jarvis.tools  # noqa: F401  (registers every real tool)
    from jarvis.brain import create_brain
    from jarvis.core.agent import run_turn
    from jarvis.core.chat_loop import create_conversation
    from jarvis.core.config import load_config
    from jarvis.tools import basic
    from jarvis.tools.registry import registry

    class FakeClock:
        moment = None

        @classmethod
        def now(cls):
            return cls.moment

    basic.datetime = FakeClock
    config = load_config()
    brain = create_brain(config)
    right = {}
    for group, clocks in (("past twelve", NOON), ("other", OTHER)):
        right[group] = 0
        for clock in clocks:
            FakeClock.moment = datetime(2026, 12, 23, *map(int, clock.split(":")))
            conversation = create_conversation(config)
            conversation.add_user(QUESTION)
            turn = run_turn(brain, conversation, registry, confirm=lambda tool, args: False)
            result = verdict(turn.text, clock)
            if [run.name for run in turn.tool_runs] != ["get_time"]:
                result = "TOOLS?"
            right[group] += result == "OK"
            print(f"  {result:<8} {clock}  \"{turn.text[:130]}\"")
    total = sum(right.values())
    ok = total >= MIN_RIGHT
    print(f"\nPast twelve: {right['past twelve']}/{len(NOON)}, other: {right['other']}/{len(OTHER)}, "
          f"total {total}/{len(NOON) + len(OTHER)}  ->  TIME CHECK: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

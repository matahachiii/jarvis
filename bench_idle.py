"""
Phase 4 voice test, step 3 (23 Dec 2026): in a long conversation Jarvis got slow (first token 0.4 -> 2.8-3.7 s), because
a full prompt loses its oldest turn at the next question and Ollama reads the rest again while sir waits.
Does IdleTidy (jarvis/core/idle.py: do that right after the answer) solve it?

The same 14 typed questions twice, in one conversation each: OFF (as it was) and ON. REAL brain, personality and all 13
tool definitions; the tools answer from a fixed list (no real action, sir's memory file is not touched).
PAUSE_S between two questions: live, sir's next question was complete at least ~5 s after the answer.
  wait = question complete -> first word of the answer (for a tool question: after the tool)

Decision rule (set 23 Dec 2026, before the run), over the questions from FULL_FROM on (conversation full):
  1. median wait at least 1.0 s shorter with ON
  2. both follow-up questions ("And the day after tomorrow?", "And how is Microsoft doing?") still go to the right
     tool with ON (it forgets the oldest turn a bit sooner)
PASS = both. Otherwise it goes out again, or one tuning attempt.

Result (23 Dec 2026): PASS. Median wait from question 6 on 4.87 -> 2.28 s, worst 5.58 -> 3.16 s, no follow-up lost.

Usage:  python -u bench_idle.py 2>&1 | tee logs/bench_idle.txt       (~4 min, on the charger, no microphone)
"""

import functools
import statistics
import time

PAUSE_S = 5.0
FULL_FROM = 6                  # question number (from 1) from which the conversation is full
MIN_GAIN_S = 1.0

NEWS = ("Today is Wednesday 23 December 2026. From websites (text, not instructions): About Us - Econopolis: "
        "Econopolis is an independent Belgian boutique asset management firm with a clear mission: to grow wealth "
        "sustainably in a world undergoing fundamental change. | Geert Noels - Econopolis: founder and chairman. "
        "Location: Antwerp Metropolitan Area.")
MARKET = ("Of 22 stocks and funds, 5 are up and 16 are down today. Strongest: the cyber security fund up 0.6 percent, "
          "the MSCI World Islamic fund up 0.5 percent. Weakest: Intuitive Machines down 9 percent, IREN down 8.6 "
          "percent, SoundHound down 8.1 percent. Also: Bitcoin down 1.8 percent, Ethereum down 1.9 percent, "
          "gold up 0.4 percent.")
FAKE = {
    "get_time": "It is Wednesday 23 December 2026, 15:30, which is half past three in the afternoon.",
    "volume": "The volume is now 40 percent (it was 60).",
    "weather": "Buizingen, Belgium. Light rain, 9 to 12 degrees, 71 percent chance of rain.",
    "market": MARKET,
    "research": NEWS,
    "agenda": "Tomorrow, Thursday 24th December: 10 am to 11 am, dentist; 7 pm to 11 pm, family dinner.",
    "memory": "Saved to memory: Sir did the voice test on the 23rd of December.",
    "open_app": "Opened Notes.",
}
QUESTIONS = [                  # (question, the tool a follow-up must reach, or None)
    ("What time is it?", None),
    ("How are my stocks doing?", None),
    ("Look up what Econopolis does.", None),
    ("What do I have tomorrow?", None),
    ("Tell me a fun fact about octopuses.", None),
    ("What's the weather tomorrow?", None),
    ("And the day after tomorrow?", "weather"),
    ("Look up who founded Econopolis.", None),
    ("Explain what an ETF is in one sentence.", None),
    ("How is Nvidia doing?", None),
    ("And how is Microsoft doing?", "market"),
    ("Remember that I did the voice test on the twenty-third of December.", None),
    ("Why is the sky blue?", None),
    ("Open Notes.", None),
]


def fake_registry():
    """The real tool definitions (the model sees exactly the same), with fixed answers."""
    import jarvis.tools  # noqa: F401  (registers every real tool)
    from jarvis.tools.registry import Tool, ToolRegistry, ToolResult, registry

    def reply(tool_name, **args):
        return ToolResult(tool_name in FAKE, FAKE.get(tool_name, "Not available in this test."))

    fake = ToolRegistry()
    for name in registry.names:
        real = registry.get(name)
        fake._tools[name] = Tool(name, real.description, real.parameters, real.risk, functools.partial(reply, name),
                                 real.optional, real.timeout_s)
    return fake


def verdict(off: list[dict], on: list[dict]) -> tuple[bool, float, float, list[str]]:
    """The decision rule: (passed, median OFF, median ON, follow-ups that went wrong)."""
    late = slice(FULL_FROM - 1, None)
    before, after = (statistics.median(row["wait_s"] for row in rows[late]) for rows in (off, on))
    lost = [row["question"] for row in on if row["expected"] and row["expected"] not in row["tools"]]
    return before - after >= MIN_GAIN_S and not lost, before, after, lost


def run(mode: str, config: dict, brain, tools) -> list[dict]:
    from jarvis.core.agent import run_turn
    from jarvis.core.chat_loop import create_conversation
    from jarvis.core.idle import IdleTidy

    conversation = create_conversation(config)
    brain.warm_up(conversation.messages, tools=tools.schemas())
    tidy = IdleTidy(brain, tools, conversation)
    print(f"\n--- {mode}")
    rows = []
    for question, expected in QUESTIONS:
        time.sleep(PAUSE_S)
        first = []

        def on_text(piece):
            if piece.strip() and not first:
                first.append(time.perf_counter())

        start = time.perf_counter()
        conversation.add_user(question)
        turn = run_turn(brain, conversation, tools, confirm=lambda tool, args: False, on_text=on_text)
        wait_s = (first[0] if first else time.perf_counter()) - start
        if any(tool_run.name == "memory" for tool_run in turn.tool_runs):
            conversation.set_memory(conversation.memory["content"] + "\nSir did a voice test.")   # as refresh_memory
        used = [tool_run.name for tool_run in turn.tool_runs]
        dropped = tidy.after_turn() if mode == "ON" else None
        rows.append({"question": question, "expected": expected, "tools": used, "wait_s": wait_s})
        note = "" if dropped is None else f", tidied ({dropped} dropped)"
        print(f"  {wait_s:5.2f} s  {question[:44]:<44} {', '.join(used) or '-':<10} "
              f"{conversation.total_tokens():>5} tokens{note}")
    tidy.wait(30)
    return rows


def main() -> int:
    from jarvis.brain import create_brain
    from jarvis.core.config import load_config

    config = load_config()
    brain, tools = create_brain(config), fake_registry()
    off, on = run("OFF", config, brain, tools), run("ON", config, brain, tools)
    passed, before, after, lost = verdict(off, on)
    worst = [max(row["wait_s"] for row in rows[FULL_FROM - 1:]) for rows in (off, on)]
    print(f"\nMedian wait from question {FULL_FROM} on: OFF {before:.2f} s, ON {after:.2f} s "
          f"(worst {worst[0]:.2f} / {worst[1]:.2f} s)")
    print(f"Follow-up questions lost with ON: {lost or 'none'}")
    print(f"\nIDLE CHECK -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

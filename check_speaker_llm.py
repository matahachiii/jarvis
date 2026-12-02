"""
Phase 3 step 3.5: the Speaker with the REAL brain (qwen3): answers spoken WHILE the model streams.

Same pipeline as the chat loop (personality + example turns + tool definitions + run_turn), with the
FAKE tools from test_tools.py (nothing happens on the Mac; confirmations are always NO).
No microphone: the questions are typed in this script. Every question is asked twice per run:
once text-only (the model's normal speed = baseline) and once spoken; the order alternates.
One automatic interrupt per run: stop() 1 s after the first audio of a long answer, while the
model is still writing it.

Decision rule, agreed BEFORE the first run. PASS if ALL hold:
  1. first text chunk -> first audio (spoken turns): median <= 0.75 s and max <= 1.2 s
  2. model speed while speaking: median tok/s >= 80% of the text-only median
  3. silence gaps inside a spoken answer: median <= 0.3 s per answer
  4. stop() until the audio stream is closed: <= 0.2 s in every run
  5. by ear (asked at the end): no clicks, stutter or cut-off words
If it fails (max 2 attempts, one change at a time): rule 2 -> ONNX Runtime limited to 2 threads;
rule 1 -> first_comma_words 4 -> 3.
Turns where the model called a (fake) tool are shown but not used in the medians.

Run (Terminal.app; VS Code and Safari closed; sound on; ~4 minutes). caffeinate keeps the screen
awake: in attempt 1 the screen went black and one answer took 6.4 s instead of 0.8 s (App Nap):
    caffeinate -di python -u check_speaker_llm.py | tee logs/check_speaker_llm.txt

History: run 1 FAIL (median 1.03 s, max 2.57 s: whole first sentences). Attempt 1 (smaller pieces in
the first 12 words): median 0.80 s, max 0.88 s without the App Nap row. Attempt 2: Kokoro 4 threads.
"""

import json
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jarvis.brain import create_brain
from jarvis.core.agent import run_turn
from jarvis.core.config import load_config
from jarvis.core.personality import load_system_prompt
from jarvis.voice.speaker import Speaker
from jarvis.voice.tts import create_tts
from test_conversation import never, new_conversation   # same conversation set-up as the Phase 1 test
from test_tools import build_fake_registry               # same fake tools: nothing happens on the Mac

# =============================================================
# 0. Parameters
# =============================================================
QUESTIONS = [
    "What is an ETF, in two sentences?",
    "Tell me a fun fact about octopuses.",
    "Why is the sky blue? Keep it short.",
    "Give me one tip to stay focused while writing my thesis.",
]
LONG_QUESTION = "Tell me about the history of the Eiffel Tower, in five sentences."
RUNS = 3
STOP_AFTER_S = 1.0            # interrupt this long after the first audio of the long answer
WAIT_FOR_AUDIO_S = 15.0       # give up the interrupt test if no audio came by then

RULE_FIRST_AUDIO_MEDIAN_S = 0.75
RULE_FIRST_AUDIO_MAX_S = 1.2
RULE_SPEED_RATIO_MIN = 0.80
RULE_GAP_MEDIAN_MAX_S = 0.3
RULE_STOP_MAX_S = 0.2

LOG_FILE = Path("logs/check_speaker_llm.json")


# =============================================================
# 1. Helpers
# =============================================================
@dataclass
class Setup:
    brain: object
    tts: object
    tools: object
    system_prompt: str
    context_length: int
    max_tokens: int

    def conversation(self, question: str):
        """A fresh conversation (like the chat loop builds it) with the question added."""
        conversation = new_conversation(self.system_prompt, self.context_length, self.max_tokens)
        conversation.add_user(question)
        return conversation


def ask_text(setup: Setup, question: str) -> dict:
    """Text-only turn: the model's normal speed, nothing spoken."""
    pieces = []
    turn = run_turn(setup.brain, setup.conversation(question), setup.tools, confirm=never, on_text=pieces.append)
    return {"mode": "text", "answer": "".join(pieces).strip(), "rounds": turn.rounds,
            "first_word_s": turn.stats.get("first_answer_s"), "tokens_per_s": turn.stats.get("tokens_per_s")}


def interrupt_later(speaker: Speaker, marks: dict, result: dict) -> None:
    """Watcher thread: wait for the first audio, wait STOP_AFTER_S more, then stop() and time it."""
    deadline = time.perf_counter() + WAIT_FOR_AUDIO_S
    while speaker.stats["first_audio_s"] is None:
        if time.perf_counter() > deadline:
            return                                    # no audio at all: result stays empty = FAIL
        time.sleep(0.005)
    first_audio_at = marks["first_text"] + speaker.stats["first_audio_s"]
    time.sleep(max(0.0, first_audio_at + STOP_AFTER_S - time.perf_counter()))
    start = time.perf_counter()
    speaker.stop()
    result["stop_s"] = time.perf_counter() - start


def ask_spoken(setup: Setup, question: str, interrupt: bool = False) -> dict:
    """Spoken turn: run_turn streams into the Speaker. With interrupt=True a watcher stops it after 1 s of audio."""
    speaker = Speaker(setup.tts)
    marks, stop_result = {}, {}

    def on_text(chunk: str) -> None:
        if chunk.strip() and "first_text" not in marks:
            marks["first_text"] = time.perf_counter()
        speaker.feed(chunk)

    watcher = threading.Thread(target=interrupt_later, args=(speaker, marks, stop_result), daemon=True)
    start = time.perf_counter()
    try:
        if interrupt:
            watcher.start()
        turn = run_turn(setup.brain, setup.conversation(question), setup.tools, confirm=never, on_text=on_text)
        if interrupt:
            watcher.join(WAIT_FOR_AUDIO_S + STOP_AFTER_S + 1)
        stats = speaker.finish()
    except BaseException:
        speaker.stop()                                # Control+C or an error: silence first
        raise
    question_to_audio = None
    if "first_text" in marks and stats["first_audio_s"] is not None:
        question_to_audio = marks["first_text"] - start + stats["first_audio_s"]
    return {"mode": "spoken", "answer": " ".join(s["spoken"] for s in speaker.sentences), "rounds": turn.rounds,
            "first_word_s": turn.stats.get("first_answer_s"), "tokens_per_s": turn.stats.get("tokens_per_s"),
            "first_audio_s": stats["first_audio_s"], "question_to_audio_s": question_to_audio,
            "first_tts_s": stats["first_tts_s"], "first_piece_s": stats["first_sentence_s"],
            "stream_open_s": stats["stream_open_s"], "gap_s": stats["gap_s"], "sentences": stats["sentences"],
            "stop_s": stop_result.get("stop_s")}


def fmt(value, spec: str = ".2f") -> str:
    return "n/a" if value is None else format(value, spec)


def print_row(row: dict) -> None:
    line = (f"  run {row['run']} q{row['question']} {row['mode']:<6} first word {fmt(row['first_word_s'])} s, "
            f"{fmt(row['tokens_per_s'], '.1f')} tok/s")
    if row["mode"] == "spoken":
        line += (f" | first audio {fmt(row['first_audio_s'])} s (piece ready {fmt(row['first_piece_s'])} s, "
                 f"its TTS {fmt(row['first_tts_s'])} s, stream open {fmt(row['stream_open_s'])} s), "
                 f"question->audio {fmt(row['question_to_audio_s'])} s, gaps {fmt(row['gap_s'])} s, "
                 f"{row['sentences']} sentences")
    if row["rounds"] > 1:
        line += "  [used a tool: not counted]"
    print(line)
    print(f'      "{row["answer"][:90]}"')


def median(values: list):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


# =============================================================
# 2. Run
# =============================================================
def main() -> None:
    config = load_config()
    brain_cfg = config["brain"]
    setup = Setup(create_brain(config), create_tts(config), build_fake_registry(), load_system_prompt(config),
                  brain_cfg.get("context_length", 4096), brain_cfg.get("max_tokens", 512))
    print(f"Speaker check: {setup.brain.name} + {setup.tts.name}, {len(QUESTIONS)} questions x {RUNS} runs")
    print(f"Started {datetime.now():%Y-%m-%d %H:%M:%S}. Warming up (brain with tools, TTS, one spoken 'Hello.')...")
    try:
        warm = setup.conversation("Hello.")
        setup.brain.warm_up(warm.messages, tools=setup.tools.schemas() or None)
        setup.tts.warm_up()
        ask_spoken(setup, "Hello.")                   # not counted: the first audio stream of the session
    except ConnectionError:
        sys.exit("Can't reach the brain. Is Ollama running? Start it with:  brew services start ollama")

    rows = []
    for run in range(1, RUNS + 1):
        print(f"\nRun {run}")
        for number, question in enumerate(QUESTIONS, start=1):
            modes = ["text", "spoken"] if (run + number) % 2 == 0 else ["spoken", "text"]
            for mode in modes:
                row = ask_text(setup, question) if mode == "text" else ask_spoken(setup, question)
                row.update(run=run, question=number)
                rows.append(row)
                print_row(row)
        row = ask_spoken(setup, LONG_QUESTION, interrupt=True)
        row.update(run=run, question="stop")
        rows.append(row)
        print(f"  run {run} interrupt: stop() {STOP_AFTER_S:.0f} s after the first audio took {fmt(row['stop_s'], '.3f')} s")

    # =========================================================
    # 3. Decision rule
    # =========================================================
    counted = [r for r in rows if r["rounds"] == 1 and r["question"] != "stop"]
    spoken = [r for r in counted if r["mode"] == "spoken"]
    text = [r for r in counted if r["mode"] == "text"]
    first_audio = [r["first_audio_s"] for r in spoken]
    first_audio_median = median(first_audio)
    first_audio_max = max((v for v in first_audio if v is not None), default=None)
    speed_text, speed_spoken = median([r["tokens_per_s"] for r in text]), median([r["tokens_per_s"] for r in spoken])
    speed_ratio = speed_spoken / speed_text if speed_text and speed_spoken else None
    gap_median = median([r["gap_s"] for r in spoken])
    stops = [r["stop_s"] for r in rows if r["question"] == "stop"]

    print("\nBy ear, over all spoken answers:")
    ear_ok = input("  Clicks, stutter or cut-off words heard? [y/N] ").strip().lower() not in ("y", "yes")

    checks = {
        f"first text -> first audio: median <= {RULE_FIRST_AUDIO_MEDIAN_S} s, max <= {RULE_FIRST_AUDIO_MAX_S} s":
            first_audio_median is not None and None not in first_audio
            and first_audio_median <= RULE_FIRST_AUDIO_MEDIAN_S and first_audio_max <= RULE_FIRST_AUDIO_MAX_S,
        f"model speed while speaking >= {RULE_SPEED_RATIO_MIN:.0%} of text-only":
            speed_ratio is not None and speed_ratio >= RULE_SPEED_RATIO_MIN,
        f"gaps inside an answer: median <= {RULE_GAP_MEDIAN_MAX_S} s": gap_median is not None
            and gap_median <= RULE_GAP_MEDIAN_MAX_S,
        f"stop() <= {RULE_STOP_MAX_S} s in every run": None not in stops and max(stops) <= RULE_STOP_MAX_S,
        "by ear: no clicks, stutter or cut-off words": ear_ok,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"

    print("\n" + "=" * 72)
    print(f"RESULT speaker check ({setup.brain.name} + {setup.tts.name})")
    print(f"  first text -> first audio: median {fmt(first_audio_median)} s, max {fmt(first_audio_max)} s "
          f"over {len(spoken)} spoken answers")
    print(f"  question -> first audio (info, no STT): median {fmt(median([r['question_to_audio_s'] for r in spoken]))} s")
    print(f"  model first word: text-only {fmt(median([r['first_word_s'] for r in text]))} s, "
          f"spoken {fmt(median([r['first_word_s'] for r in spoken]))} s")
    print(f"  model speed: text-only {fmt(speed_text, '.1f')} tok/s, spoken {fmt(speed_spoken, '.1f')} tok/s "
          f"(ratio {fmt(speed_ratio)})")
    print(f"  gaps: median {fmt(gap_median)} s, max {fmt(max((r['gap_s'] for r in spoken), default=None))} s")
    print(f"  opening the audio stream: median {fmt(median([r['stream_open_s'] for r in spoken]))} s, "
          f"max {fmt(max((r['stream_open_s'] or 0 for r in spoken), default=None))} s")
    print(f"  stop(): {', '.join(fmt(s, '.3f') for s in stops)} s")
    not_counted = len([r for r in rows if r["rounds"] > 1])
    if not_counted:
        print(f"  {not_counted} turns used a tool and were not counted")
    for check, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {check}")
    print(f"  ==> {verdict}")
    print("=" * 72)

    LOG_FILE.parent.mkdir(exist_ok=True)
    LOG_FILE.write_text(json.dumps({
        "date": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "brain": setup.brain.name, "tts": setup.tts.name,
        "rows": rows, "first_audio_median_s": first_audio_median, "first_audio_max_s": first_audio_max,
        "speed_text": speed_text, "speed_spoken": speed_spoken, "speed_ratio": speed_ratio,
        "gap_median_s": gap_median, "stops_s": stops, "ear_ok": ear_ok, "checks": checks, "verdict": verdict,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {LOG_FILE}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")

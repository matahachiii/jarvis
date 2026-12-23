"""
Phase 7 done test, part 1: what does the HUD cost? On 23 Dec 2026 tool questions seemed ~0.7 s slower with the HUD open
(one try each), and the first measurement (measure_hud.py) was not to be trusted: the model was still in memory.

Six questions in three blocks: HUD closed, HUD open, HUD closed again (so a Mac that gets warm or busy is not blamed on
the HUD). Real brain, real tools, the real voice engine through the real Speaker, only without sound: a silent output
that takes just as long. With the HUD open the camera and the words move as with sir. At the start of each block 30 s of
rest: processor and memory of the whole Mac, with Jarvis' model loaded in every block.

Run:  python -u test_phase7.py 2>&1 | tee logs/test_phase7.txt        (~6 min, on the charger; quit Jarvis.app first)
Twice it asks sir to open or close the HUD and press Enter. Leave the Mac alone in between.

Rule, agreed before the first run (23 Dec 2026):
  wait        median extra wait with the HUD open <= 0.5 s (per question: open minus the mean of the two closed blocks)
  processor   at rest at most 10 points more (100 = all cores busy)
  memory      at rest at most 500 MB more in use, and swap grows at most 500 MB
Prediction: +0.3 s, +5 points, +300 MB. FAIL: attempt 1 = the village at 20 instead of 30 pictures per second.

Part 2 is by hand (rule >= 6 of 7), after a restart of the Mac, with nothing started by sir except Jarvis.app:
  a. `python -m jarvis.autostart status` three times OK       b. market   c. "look up ..." with an answer from the web
  d. calendar   e. weather   f. open Notes and close it ("yes")   g. small talk: the ring stays in the middle
"""

import statistics
import subprocess
import sys
import threading
import time

import numpy as np
import psutil

import jarvis.tools  # noqa: F401  (registers every real tool)
from jarvis.brain import create_brain
from jarvis.core import live
from jarvis.core.chat_loop import answer, create_conversation, start_brain
from jarvis.core.config import load_config
from jarvis.core.session_log import SessionLog
from jarvis.tools.registry import registry
from jarvis.voice.speaker import Speaker
from jarvis.voice.tts import create_tts

HUD = "http://127.0.0.1:8765/hud"
QUESTIONS = ("What time is it?", "What is the Nvidia price?", "What do I have tomorrow?", "How are you today?",
             "What is the weather tomorrow?", "Explain what an ETF is in one sentence.")
REST_S = 30
MAX_WAIT_S, MAX_CPU, MAX_MB, MAX_SWAP_MB = 0.5, 10.0, 500, 500


class SilentStream:
    """Stands in for the sound card: asks for audio just as fast, plays nothing."""

    latency = 0.0

    def __init__(self, samplerate, channels, blocksize, callback, **_):
        self.block_s, self.shape, self.callback = blocksize / samplerate, (blocksize, channels), callback
        self._running = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        moment = time.perf_counter()
        while self._running:
            self.callback(np.zeros(self.shape, dtype=np.float32), self.shape[0], None, None)
            moment += self.block_s
            time.sleep(max(0.0, moment - time.perf_counter()))

    def start(self):
        self._running = True
        self._thread.start()

    def stop(self):
        self._running = False
        self._thread.join()

    abort = stop

    def close(self):
        pass


def at_rest() -> dict:
    """Medians of the whole Mac during REST_S."""
    cpu, memory = [], []
    psutil.cpu_percent()
    for _ in range(REST_S // 2):
        time.sleep(2)
        cpu.append(psutil.cpu_percent())
        ram = psutil.virtual_memory()
        memory.append((ram.total - ram.available) / 1024 ** 2)
    return {"cpu": statistics.median(cpu), "mb": statistics.median(memory),
            "swap": psutil.swap_memory().used / 1024 ** 2}


def ask(question: str, config, brain, tts, log) -> float | None:
    """Seconds from the question to the first sound; None when nothing was said."""
    conversation = create_conversation(config)
    start_brain(brain, conversation, registry)              # as in real use: the fixed prompt is already read
    live.tell("hearing")
    time.sleep(1.0)
    conversation.add_user(question)
    log.log("user", question, source="test_phase7")
    live.tell("question", text=question)
    start = time.perf_counter()
    speech = answer(brain, conversation, registry, "Jarvis", log, speaker=Speaker(tts, stream_factory=SilentStream),
                    heard_at=start, confirm=lambda tool, args: False)
    time.sleep(2.0)
    return (speech or {}).get("release_to_audio_s")


def judge(rest: list[dict], waits: list[list[float | None]]) -> list[tuple[bool, str]]:
    """rest and waits: the blocks closed, open, closed."""
    extra = [opened - (first + second) / 2 for first, opened, second in zip(*waits)
             if None not in (first, opened, second)]
    wait = statistics.median(extra) if len(extra) >= len(QUESTIONS) - 1 else float("inf")
    more = {key: rest[1][key] - (rest[0][key] + rest[2][key]) / 2 for key in ("cpu", "mb")}
    swap = rest[1]["swap"] - rest[0]["swap"]
    return [(wait <= MAX_WAIT_S, f"wait {wait:+.2f} s, median of {len(extra)} questions (rule <= {MAX_WAIT_S})"),
            (more["cpu"] <= MAX_CPU, f"processor at rest {more['cpu']:+.1f} points (rule <= {MAX_CPU:.0f})"),
            (more["mb"] <= MAX_MB, f"memory at rest {more['mb']:+.0f} MB (rule <= {MAX_MB})"),
            (swap <= MAX_SWAP_MB, f"swap {swap:+.0f} MB (rule <= {MAX_SWAP_MB})")]


def main() -> int:
    if subprocess.run(["pgrep", "-f", "jarvis --listen"], capture_output=True).returncode == 0:
        print("Jarvis is running. Quit him first (Command+Q).")
        return 1
    print("PHASE 7 DONE TEST, part 1: what does the HUD cost?\n")
    input("Close every page with the HUD or the village, then press Enter... ")
    live.start("voice")
    config = load_config()
    brain = create_brain(config)
    if not start_brain(brain, create_conversation(config), registry):
        return 1
    tts = create_tts(config)
    tts.warm_up()
    live.tell("ready")
    log, rest, waits = SessionLog(), [], []
    for block in ("HUD closed", "HUD open", "HUD closed again"):
        if block == "HUD open":
            subprocess.run(["open", HUD], check=True)
            input("\nThe HUD is open: make it full screen (Control+Command+F), come back here with Command+Tab,\n"
                  "press Enter, and go to the HUD again within 10 s... ")
            time.sleep(10)
        elif block == "HUD closed again":
            input("\nClose the page with the HUD, then press Enter... ")
            time.sleep(10)
        print(f"\n== {block}", flush=True)
        rest.append(at_rest())
        print(f"   at rest: processor {rest[-1]['cpu']:.1f} %, memory {rest[-1]['mb']:.0f} MB, "
              f"swap {rest[-1]['swap']:.0f} MB", flush=True)
        waits.append([ask(question, config, brain, tts, log) for question in QUESTIONS])
    log.log("event", "session end")

    print("\n  closed   open  closed   question")
    for question, *row in zip(QUESTIONS, *waits):
        print("  " + "  ".join("  -   " if value is None else f"{value:5.2f}s" for value in row) + f"   {question}")
    checks = judge(rest, waits)
    print()
    for good, text in checks:
        print(f"  {'PASS' if good else 'FAIL'}  {text}")
    passed = all(good for good, _ in checks)
    print(f"\nPHASE 7, PART 1 -> {'PASS' if passed else 'FAIL'} ({sum(good for good, _ in checks)}/{len(checks)})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

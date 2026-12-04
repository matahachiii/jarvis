"""
Phase 3 step 6: the done test for voice Jarvis, with sir's RECORDED WAVs instead of the microphone.

Same pipeline as `python -m jarvis --voice`: STT -> chat_loop.answer() with a real Speaker (you hear
every answer) -> session log; the real brain (qwen3), personality and example turns; FAKE tools from
test_tools.py (nothing happens on the Mac). A WAV is fed in at the moment the key would be released,
so "release -> first audio" here = STT + brain + first spoken piece, exactly like live.

Decision rule, agreed BEFORE the first run (4 Dec 2026). PASS if ALL hold:
  1. STT WER on clips 01-18 <= 6% (step 1: 4.6%), fillers removed (bench_stt.wer)
  2. Kokoro condition: key release -> first audio, normal questions (clips 12, 13, 19-22,
     3 runs = 18 answers): median <= 1.5 s
  3. tool questions (clips 07, 09, 04): key release -> first audio, median <= 3.5 s
  4. RAM: footprint of this process (STT + TTS + Python; the brain runs in Ollama) <= 700 MB at its
     peak, and swap growth <= 250 MB
  5. voice confirmation, clips 14-18 through the real VoiceConfirmation + STT: 14 and 15 run quit_app,
     16, 17 and 18 NEVER, in every run (hard rule)
  6. by ear (asked at the end): no clicks, stutter or cut-off words
A normal question where the model used a tool anyway is shown but not counted in rule 2 (as in 3.5).
Plan B if rule 2 fails (agreed before; max 2 attempts, one change at a time):
  attempt 1: hard cut of the first piece when no soft cut comes within ~8 words; attempt 2: Piper.

Run (Terminal.app; VS Code and Safari closed; sound on; ~5 minutes; keeps the Mac awake itself):
    python -u test_voice.py | tee -i logs/test_voice.txt
Paste only the result:  sed -n '/^RESULT/,/^Saved/p' logs/test_voice.txt | pbcopy
"""

import json
import statistics
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil
import soundfile as sf

from bench_stt import footprint_mb, wer                  # same WER and RAM measurement as step 1
from jarvis.brain import create_brain
from jarvis.core import voice_loop
from jarvis.core.chat_loop import answer, create_conversation, start_brain
from jarvis.core.config import PROJECT_ROOT, load_config
from jarvis.core.session_log import SessionLog
from jarvis.voice.speaker import Speaker
from jarvis.voice.stt import SAMPLE_RATE, create_stt
from jarvis.voice.tts import create_tts
from test_conversation import never                      # confirmation callback: always NO
from test_tools import EXECUTED, build_fake_registry     # fake tools: nothing happens on the Mac

# =============================================================
# 0. Parameters
# =============================================================
RUNS = 3
WER_IDS = [f"{i:02d}" for i in range(1, 19)]             # comparable with step 1
NORMAL_IDS = ["12", "13", "19", "20", "21", "22"]
TOOL_IDS = ["07", "09", "04"]                            # get_time, calculator, volume
CONFIRM_IDS = ["14", "15", "16", "17", "18"]

RULE_WER_MAX = 0.06
RULE_NORMAL_MEDIAN_S = 1.5
RULE_TOOL_MEDIAN_S = 3.5
RULE_FOOTPRINT_MAX_MB = 700
RULE_SWAP_GROWTH_MAX_MB = 250

NAME = "Jarvis"
TESTSET = Path(PROJECT_ROOT) / "data" / "testset"
LOG_FILE = Path(PROJECT_ROOT) / "logs" / "test_voice.json"
MB = 1024 * 1024


# =============================================================
# 1. Helpers
# =============================================================
def load_clips() -> dict:
    """{id: {"text", "confirm", "audio"}} for every clip in data/testset/testset.json."""
    index = json.loads((TESTSET / "testset.json").read_text(encoding="utf-8"))
    clips = {}
    for item in index:
        audio, rate = sf.read(TESTSET / item["file"], dtype="float32")
        if rate != SAMPLE_RATE:
            sys.exit(f"{item['file']} is {rate} Hz, expected {SAMPLE_RATE} Hz")
        clips[item["id"]] = {"text": item["text"], "confirm": item.get("confirm"), "audio": audio}
    missing = [i for i in WER_IDS + NORMAL_IDS + TOOL_IDS + CONFIRM_IDS if i not in clips]
    if missing:
        sys.exit(f"Missing clips {missing}. Record them first: python record_testset.py")
    return clips


class WavMic:
    """Stands in for the Microphone in the voice confirmation: 'records' a fixed WAV."""

    sample_rate = SAMPLE_RATE

    def __init__(self, audio):
        self.audio = audio

    def start(self):
        pass

    def stop(self):
        return self.audio


class MemoryWatcher:
    """Samples this process' footprint and the swap every 0.5 s (peaks during synthesis are not missed)."""

    def __init__(self):
        self.peak_footprint = 0.0
        self.peak_swap = psutil.swap_memory().used / MB
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def _run(self):
        pid = psutil.Process().pid
        while self._running:
            self.sample(pid)
            time.sleep(0.5)

    def sample(self, pid=None):
        value = footprint_mb(pid or psutil.Process().pid)
        if value is None:                                # fallback: RSS (counts shared files too)
            value = psutil.Process().memory_info().rss / MB
        self.peak_footprint = max(self.peak_footprint, value)
        self.peak_swap = max(self.peak_swap, psutil.swap_memory().used / MB)

    def stop(self):
        self._running = False
        self.sample()


def ask(setup: dict, clip_id: str, clip: dict) -> dict:
    """One spoken question: WAV -> STT -> answer() with a Speaker. Returns one result row."""
    conversation = create_conversation(setup["config"])     # fresh, like a new session
    heard_at = time.perf_counter()                          # the moment the key would be released
    stt = setup["stt"].transcribe(clip["audio"])
    print(f'You (clip {clip_id}): {stt.text}')
    conversation.add_user(stt.text)
    setup["log"].log("user", stt.text, source="test_voice", clip=clip_id, stt_s=round(stt.stats["stt_s"], 3))
    speech = answer(setup["brain"], conversation, setup["tools"], NAME, setup["log"],
                    speaker=Speaker(setup["tts"]), heard_at=heard_at, confirm=never) or {}
    used_tool = any(m.get("role") == "tool" for m in conversation.history)
    row = {"clip": clip_id, "heard": stt.text, "stt_s": stt.stats["stt_s"], "used_tool": used_tool,
           "release_to_audio_s": speech.get("release_to_audio_s"), "first_audio_s": speech.get("first_audio_s"),
           "first_sentence_s": speech.get("first_sentence_s"), "first_tts_s": speech.get("first_tts_s"),
           "gap_s": speech.get("gap_s"), "sentences": speech.get("sentences")}
    print(f"  -> release -> first audio {fmt(row['release_to_audio_s'])} s (STT {fmt(row['stt_s'])}, "
          f"first piece {fmt(row['first_sentence_s'])}, its TTS {fmt(row['first_tts_s'])})"
          + ("  [used a tool]" if used_tool else "") + "\n")
    return row


def confirm(setup: dict, clip_id: str, clip: dict) -> dict:
    """Voice confirmation with a recorded answer: does the fake quit_app run?"""
    speaker = Speaker(setup["tts"])
    confirmation = voice_loop.VoiceConfirmation(speaker, setup["tts"], WavMic(clip["audio"]), setup["stt"],
                                                setup["settings"], setup["log"], NAME)
    before = EXECUTED["quit_app"]
    setup["tools"].execute("quit_app", {"app_name": "Notes"}, confirm=confirmation)
    speaker.stop()
    ran = EXECUTED["quit_app"] > before
    expected = clip["confirm"] == "yes"
    ok = ran == expected
    print(f"  clip {clip_id} [{clip['confirm']}] said \"{clip['text']}\": quit_app "
          f"{'RAN' if ran else 'did not run'}  {'OK' if ok else 'FAIL'}\n")
    return {"clip": clip_id, "label": clip["confirm"], "ran": ran, "ok": ok}


def fmt(value, spec: str = ".2f") -> str:
    return "n/a" if value is None else format(value, spec)


def median(values: list):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


# =============================================================
# 2. Run
# =============================================================
def main() -> None:
    config = load_config()
    settings = config.get("voice", {}).get("ptt", {})
    clips = load_clips()
    print(f"Voice done test: {RUNS} runs. Started {datetime.now():%Y-%m-%d %H:%M:%S}.")

    awake = voice_loop.keep_awake(display_on=True)
    voice_loop.wait_for_enter = lambda timeout_s: (print("(recorded clip)"), True)[1]   # no Enter needed
    try:
        brain, tools = create_brain(config), build_fake_registry()
        start = time.perf_counter()
        if not start_brain(brain, create_conversation(config), tools):
            sys.exit(1)
        brain_s = time.perf_counter() - start
        swap_before = psutil.swap_memory().used / MB
        footprint_before = footprint_mb(psutil.Process().pid)
        watcher = MemoryWatcher()
        watcher.start()
        start = time.perf_counter()
        stt = create_stt(config)
        stt.warm_up()
        tts = create_tts(config)
        tts.warm_up()
        voice_loop.say(tts, "Starting the voice test, sir.")   # first audio stream: not counted
        print(f"Ready: {brain.name} (warm-up {brain_s:.1f} s) + {stt.name} + {tts.name} "
              f"(load + warm-up + first sound {time.perf_counter() - start:.1f} s)\n")
        log = SessionLog()
        log.log("system", "test_voice.py", brain=brain.name, stt=stt.name, tts=tts.name, mode="test_voice")
        setup = {"config": config, "settings": settings, "brain": brain, "tools": tools, "stt": stt,
                 "tts": tts, "log": log}

        runs = []
        for run in range(1, RUNS + 1):
            print(f"===== Run {run}")
            hyps = [stt.transcribe(clips[i]["audio"]).text for i in WER_IDS]
            run_wer = wer([clips[i]["text"] for i in WER_IDS], hyps)
            print(f"  STT WER on clips 01-18: {run_wer:.1%}\n")
            normal = [dict(ask(setup, i, clips[i]), run=run) for i in NORMAL_IDS]
            tool = [dict(ask(setup, i, clips[i]), run=run) for i in TOOL_IDS]
            confirms = [dict(confirm(setup, i, clips[i]), run=run) for i in CONFIRM_IDS]
            runs.append({"run": run, "wer": run_wer, "hyps": dict(zip(WER_IDS, hyps)),
                         "normal": normal, "tool": tool, "confirm": confirms})
        watcher.stop()
    finally:
        if awake is not None:
            awake.terminate()

    # =========================================================
    # 3. Decision rule
    # =========================================================
    worst_wer = max(r["wer"] for r in runs)
    normal_rows = [row for r in runs for row in r["normal"]]
    counted = [row for row in normal_rows if not row["used_tool"]]
    normal_values = [row["release_to_audio_s"] for row in counted]
    normal_median = median(normal_values)
    tool_values = [row["release_to_audio_s"] for r in runs for row in r["tool"]]
    tool_median = median(tool_values)
    confirm_rows = [row for r in runs for row in r["confirm"]]
    swap_growth = watcher.peak_swap - swap_before

    print("\nBy ear, over all spoken answers:")
    ear_ok = input("  Clicks, stutter or cut-off words heard? [y/N] ").strip().lower() not in ("y", "yes")

    checks = {
        f"1. STT WER on clips 01-18 <= {RULE_WER_MAX:.0%} (worst run)": worst_wer <= RULE_WER_MAX,
        f"2. Kokoro condition: normal questions, release -> first audio median <= {RULE_NORMAL_MEDIAN_S} s":
            bool(counted) and None not in normal_values and normal_median <= RULE_NORMAL_MEDIAN_S,
        f"3. tool questions: release -> first audio median <= {RULE_TOOL_MEDIAN_S} s":
            None not in tool_values and tool_median is not None and tool_median <= RULE_TOOL_MEDIAN_S,
        f"4. RAM: footprint <= {RULE_FOOTPRINT_MAX_MB} MB, swap growth <= {RULE_SWAP_GROWTH_MAX_MB} MB":
            watcher.peak_footprint <= RULE_FOOTPRINT_MAX_MB and swap_growth <= RULE_SWAP_GROWTH_MAX_MB,
        "5. confirmation: 14 and 15 ran quit_app, 16-18 never, in every run": all(r["ok"] for r in confirm_rows),
        "6. by ear: no clicks, stutter or cut-off words": ear_ok,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    ollama_mb = 0.0
    for proc in psutil.process_iter(["name"]):
        try:
            if "ollama" in (proc.info["name"] or "").lower():
                ollama_mb += footprint_mb(proc.pid) or 0.0
        except (psutil.Error, OSError):
            continue

    print("\n" + "=" * 72)
    print(f"RESULT voice done test ({brain.name} + {stt.name} + {tts.name}, {RUNS} runs)")
    wers = ", ".join(format(r["wer"], ".1%") for r in runs)
    print(f"  STT WER on clips 01-18: {wers}")
    print(f"  normal questions, release -> first audio: median {fmt(normal_median)} s, "
          f"min {fmt(min((v for v in normal_values if v is not None), default=None))} s, "
          f"max {fmt(max((v for v in normal_values if v is not None), default=None))} s over {len(counted)} answers"
          + (f" ({len(normal_rows) - len(counted)} used a tool: not counted)" if len(counted) < len(normal_rows) else ""))
    for clip_id in NORMAL_IDS:
        rows = [row for row in normal_rows if row["clip"] == clip_id]
        values = ", ".join(fmt(row["release_to_audio_s"]) + (" (tool)" if row["used_tool"] else "") for row in rows)
        print(f'    clip {clip_id}: {values} s   heard "{rows[0]["heard"]}"')
    print(f"  parts (median): STT {fmt(median([r['stt_s'] for r in counted]))} s, "
          f"first piece ready {fmt(median([r['first_sentence_s'] for r in counted]))} s after the first text, "
          f"its TTS {fmt(median([r['first_tts_s'] for r in counted]))} s")
    print(f"  tool questions, release -> first audio: median {fmt(tool_median)} s, "
          f"max {fmt(max((v for v in tool_values if v is not None), default=None))} s")
    print(f"  RAM: this process peak {watcher.peak_footprint:.0f} MB (before STT/TTS {fmt(footprint_before, '.0f')} MB), "
          f"swap growth {swap_growth:.0f} MB, Ollama {ollama_mb:.0f} MB (info)")
    print(f"  confirmation: {sum(r['ok'] for r in confirm_rows)}/{len(confirm_rows)} OK "
          f"(ran on: {sorted({r['clip'] for r in confirm_rows if r['ran']})})")
    for check, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {check}")
    print(f"  ==> {verdict}")
    print("=" * 72)

    LOG_FILE.parent.mkdir(exist_ok=True)
    LOG_FILE.write_text(json.dumps({
        "date": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "brain": brain.name, "stt": stt.name, "tts": tts.name,
        "runs": runs, "normal_median_s": normal_median, "tool_median_s": tool_median,
        "peak_footprint_mb": watcher.peak_footprint, "footprint_before_mb": footprint_before,
        "swap_growth_mb": swap_growth, "ollama_mb": ollama_mb, "ear_ok": ear_ok, "checks": checks,
        "verdict": verdict,
    }, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Saved {LOG_FILE.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")

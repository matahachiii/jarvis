"""
Record the wake word test set (Phase 4 step 1) ONCE, in sir's own voice, at his usual distance.

Output in data/wakeword/ (data/ is not in git: the recordings never leave this Mac):
    clips/<group>_NN.wav           short clips of 4 s: "Hey Jarvis" (positives) and near misses
    clips/clips.json               id, group, phrase of every clip (bench_wake.py reads this)
    long/<group>/<group>_NNN.wav   continuous audio in files of 1 minute: the negatives
All files: 16 kHz, mono, 16-bit.

Usage (Terminal.app):
    python record_wake.py clips                   record every clip that has no WAV yet (40 + 10 check clips)
    python record_wake.py clips --redo soft_03    record that clip again
    python record_wake.py clips --group speech_noise   only that group (step 2: questions of 10 s)
    python record_wake.py long room --minutes 45  normal room audio while you work (talking allowed)
    python record_wake.py long video --minutes 15 a video or music playing on the Mac's speakers
    python record_wake.py long jarvis --minutes 15  Jarvis reads his own past answers (logs/) out loud
    python record_wake.py --list                  what is recorded so far

Clips: Enter = start; the clip is 4 s long and stops by itself; say the phrase when ">>> NOW" appears.
Then Enter = keep, p = play back, r = record again. The wake word is NOT scored while recording,
on purpose: sir should speak as he normally would, not adapt his voice to the detector.
Long recordings: run as often as you like, numbering continues (2 x 15 min = 30 min).
Control+C stops; complete files are kept, the last unfinished minute too if it is >= 10 s.
All files are saved BEFORE the microphone is closed: closing it can hang (a PortAudio/CoreAudio
deadlock, see stop_audio); if it does, the script says so and quits after 5 s.
"""

import argparse
import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from jarvis.voice.microphone import loudness_db

SAMPLE_RATE = 16_000
OUT_DIR = Path("data/wakeword")
CLIP_DIR = OUT_DIR / "clips"
LONG_DIR = OUT_DIR / "long"
INDEX_FILE = CLIP_DIR / "clips.json"

CLIP_S = 4.0                    # every clip is exactly this long
LEAD_S = 0.6                    # ">>> NOW" appears after this: room sound before the phrase, as live
FILE_S = 60                     # long recordings: one file per minute
MIN_LAST_S = 10                 # an unfinished last file shorter than this is dropped
STOP_TIMEOUT_S = 5              # closing the microphone may hang (macOS deadlock): give up after this
LONG_GROUPS = {
    "room": "normal room audio while you work; talking (you or others) is fine, just never say 'Jarvis'",
    "video": "a video, podcast or music playing on the Mac's speakers at your normal volume",
    "jarvis": "Jarvis reads his own past answers (from logs/session_*.jsonl) out loud; just let it run",
}

NEAR_MISSES = ["Jarvis.", "Hey Travis.", "Hey Charles.", "Hey drivers.", "Hey Siri.",
               "Hey Marvin.", "Hey Mavis.", "Service, please.", "Hey, are you there?", "I'll buy a jar of jam."]

# Phase 4 step 2 (end of speech): "Hey Jarvis + a question", with a SHORT natural pause at "..."
QUESTIONS = [
    "Hey Jarvis, what's the weather like... in Brussels tomorrow?",
    "Hey Jarvis, open Spotify and... play some music.",
    "Hey Jarvis, set the volume to... thirty percent.",
    "Hey Jarvis, what is twelve percent of... eighty-five?",
    "Hey Jarvis, explain what an ETF is... in two sentences.",
]
QUESTION_S = 10.0               # long enough for the question + a few seconds of silence after it

# (group, instruction, phrases[, seconds]): clips of CLIP_S seconds unless the group says otherwise
CLIP_GROUPS = [
    ("normal", "your normal voice", ["Hey Jarvis."] * 10),
    ("soft", "SOFTLY, as when someone is working next to you", ["Hey Jarvis."] * 10),
    ("noise", "normal voice, WITH background sound: someone talking, or a video/podcast playing", ["Hey Jarvis."] * 10),
    ("near", "your normal voice (these must NOT wake Jarvis)", NEAR_MISSES),
    # added after plan A (two stages) was fixed: fresh clips to check it was not tuned on the first 40
    ("check_normal", "your normal voice (fresh check clips)", ["Hey Jarvis."] * 5),
    ("check_soft", "WHISPERED, like the soft group (fresh check clips)", ["Hey Jarvis."] * 5),
    # step 2: say the question, pause SHORTLY at "...", then stay silent until the clip stops by itself
    ("speech_noise", "normal voice WITH background sound (people talking, reels, TV); pause shortly at '...', "
     "then stay silent until it stops", QUESTIONS * 2, QUESTION_S),
    ("speech_quiet", "normal voice in a QUIET room; pause shortly at '...', then stay silent until it stops",
     QUESTIONS * 2, QUESTION_S),
]

SILENT_HINT = ("  The recording is pure silence: macOS probably blocked the microphone (System Settings > "
               "Privacy & Security > Microphone > Terminal), or AirPods/iPhone are the input.")


def all_clips() -> list[dict]:
    clips = []
    for group, instruction, phrases, *seconds in CLIP_GROUPS:
        for number, phrase in enumerate(phrases, start=1):
            clip_id = f"{group}_{number:02d}"
            clips.append({"id": clip_id, "file": f"{clip_id}.wav", "group": group, "phrase": phrase,
                          "instruction": instruction, "seconds": seconds[0] if seconds else CLIP_S})
    return clips


def write_index() -> None:
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    items = [{key: clip[key] for key in ("id", "file", "group", "phrase", "seconds")} for clip in all_clips()]
    INDEX_FILE.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- clips

def record_clip(seconds: float = CLIP_S) -> np.ndarray:
    """Record exactly `seconds`; ">>> NOW" after LEAD_S. Returns mono float32 audio."""
    input(f"  Press Enter to start ({seconds:g} s, it stops by itself)...")
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    time.sleep(LEAD_S)
    print("  >>> NOW", flush=True)
    sd.wait()
    if seconds > CLIP_S:
        print("  (stopped)")
    return audio[:, 0].copy()


def record_clips(todo: list[dict]) -> None:
    print(f"{len(todo)} clip(s) to record. Sit as you normally do, at your usual distance from the laptop.")
    group = None
    for clip in todo:
        if clip["group"] != group:
            group = clip["group"]
            print(f"\n=== Group '{group}': {clip['instruction']} ===")
        while True:
            print(f'\n[{clip["id"]}] Say: "{clip["phrase"]}"')
            audio = record_clip(clip["seconds"])
            level = loudness_db(audio, SAMPLE_RATE)
            print(f"  loudest 50 ms {level:.0f} dB")
            if float(np.abs(audio).max()) == 0.0:
                print(SILENT_HINT)
            choice = ask_keep(audio)
            if choice == "keep":
                sf.write(CLIP_DIR / clip["file"], audio, SAMPLE_RATE, subtype="PCM_16")
                print(f"  Saved {CLIP_DIR / clip['file']}")
                break


def ask_keep(audio: np.ndarray) -> str:
    while True:
        choice = input("  Enter = keep, p = play back, r = record again: ").strip().lower()
        if choice == "p":
            sd.play(audio, SAMPLE_RATE)
            sd.wait()
        elif choice == "r":
            return "redo"
        elif choice == "":
            return "keep"
        else:
            print("  Type nothing (Enter), p or r.")


# ---------------------------------------------------------------- long recordings

class MinuteWriter:
    """Writes incoming audio blocks to <dir>/<group>_NNN.wav, a new file every FILE_S seconds."""

    def __init__(self, folder: Path, group: str, file_s: int = FILE_S, report=print):
        self.folder, self.group = folder, group
        self.file_samples = file_s * SAMPLE_RATE
        self.report = report
        folder.mkdir(parents=True, exist_ok=True)
        self.number = len(list(folder.glob(f"{group}_*.wav")))   # continue after earlier sessions
        self.saved: list[Path] = []
        self._file = None
        self._path = None
        self._written = 0
        self._loudest = -120.0

    def add(self, block: np.ndarray) -> None:
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        while len(block):
            if self._file is None:
                self._open()
            room = self.file_samples - self._written
            part, block = block[:room], block[room:]
            self._file.write(part)
            self._written += len(part)
            self._loudest = max(self._loudest, loudness_db(part, SAMPLE_RATE))
            if self._written >= self.file_samples:
                self._finish()

    def close(self) -> None:
        """Close the last file; drop it when it is shorter than MIN_LAST_S."""
        if self._file is None:
            return
        if self._written >= MIN_LAST_S * SAMPLE_RATE:
            self._finish()
        else:
            self._file.close()
            self._path.unlink()
            self.report(f"  dropped the last {self._written / SAMPLE_RATE:.1f} s (shorter than {MIN_LAST_S} s)")
            self._file = None

    def _open(self) -> None:
        self.number += 1
        self._path = self.folder / f"{self.group}_{self.number:03d}.wav"
        self._file = sf.SoundFile(self._path, "w", SAMPLE_RATE, 1, "PCM_16")
        self._written, self._loudest = 0, -120.0

    def _finish(self) -> None:
        self._file.close()
        self.saved.append(self._path)
        self.report(f"  saved {self._path.name} ({self._written / SAMPLE_RATE:.0f} s, loudest 50 ms "
                    f"{self._loudest:.0f} dB)")
        self._file = None


def jarvis_answers() -> list[str]:
    """Every different answer Jarvis gave in earlier sessions, in a fixed shuffled order."""
    texts = []
    for path in sorted(Path("logs").glob("session_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("role") == "assistant" and entry.get("text"):
                texts.append(entry["text"].strip())
    texts = list(dict.fromkeys(texts))          # no duplicates, first order kept
    random.Random(4).shuffle(texts)
    return texts


def speak_answers(stop: threading.Event, current: dict) -> None:
    """Jarvis reads his past answers out loud until `stop` is set (own thread; current["speaker"] = now speaking)."""
    from jarvis.core.config import load_config
    from jarvis.voice.speaker import Speaker
    from jarvis.voice.tts import create_tts

    tts = create_tts(load_config())
    tts.warm_up()
    answers = jarvis_answers()
    print(f"  Jarvis will read {len(answers)} different past answers.", flush=True)
    while not stop.is_set():
        for text in answers:
            if stop.is_set():
                return
            speaker = Speaker(tts)
            current["speaker"] = speaker
            try:
                speaker.feed(text + " ")
                speaker.finish()
            except Exception as error:
                print(f"  speech error: {error}")
                speaker.stop()
            stop.wait(1.0)                      # a pause between answers, as between turns


def record_long(group: str, minutes: float) -> None:
    folder = LONG_DIR / group
    print(f"Recording '{group}' for {minutes:g} min: {LONG_GROUPS[group]}.")
    print(f"Files of {FILE_S} s go to {folder}/. Control+C stops early (complete files are kept).")
    awake = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())]) if sys.platform == "darwin" else None
    blocks: queue.Queue = queue.Queue()
    writer = MinuteWriter(folder, group)
    stop = threading.Event()
    current: dict = {}                          # the Speaker that is talking now (jarvis group)
    speaker_thread = None

    def callback(indata, frames, time_info, status) -> None:
        blocks.put(indata[:, 0].copy())         # audio thread: only hand the block over

    end = time.monotonic() + minutes * 60
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback)
    stream.start()
    try:
        if group == "jarvis":
            speaker_thread = threading.Thread(target=speak_answers, args=(stop, current), daemon=True)
            speaker_thread.start()
        while time.monotonic() < end:
            try:
                writer.add(blocks.get(timeout=0.5))
            except queue.Empty:
                continue
    except KeyboardInterrupt:
        print("\n  stopped by Control+C")
    finally:
        stop.set()
        for _ in range(blocks.qsize()):         # 1. save every file FIRST, before touching the audio
            writer.add(blocks.get())            #    (only what is queued now: the mic is still running)
        writer.close()
        if awake is not None:
            awake.terminate()
    print(f"Saved {len(writer.saved)} file(s) this session. Total '{group}': {long_minutes(group):.1f} min.")

    # 2. only then stop the audio, with a time limit (see stop_audio)
    if not stop_audio(stream, current.get("speaker")):
        print(f"  The microphone did not stop within {STOP_TIMEOUT_S:g} s: the known PortAudio/CoreAudio deadlock "
              "(Phase 3 open item 1). All files are saved; quitting anyway.")
        print()
        print_list()
        sys.stdout.flush()
        os._exit(0)                             # the stuck audio thread can't be stopped any other way


def stop_audio(stream, speaker=None, timeout_s: float | None = None) -> bool:
    """
    Stop Jarvis' voice (if any) and close the microphone in a helper thread; False if that hangs.
    Seen on 2026-12-07 after a 45-minute recording (macOS `sample` of the frozen process): the main thread
    sat in Pa_StopStream -> AudioOutputUnitStop waiting for a CoreAudio lock, while CoreAudio's own audio
    thread sat in PortAudio's startStopCallback waiting for the AudioUnit lock the main thread held:
    a deadlock, so Control+C can't work. It happens rarely, but when it does, nothing can stop it.
    """
    done = threading.Event()

    def worker() -> None:
        try:
            if speaker is not None:
                speaker.stop()
            stream.stop()
            stream.close()
        except Exception as error:
            print(f"  audio stop error: {error}")
        finally:
            done.set()

    threading.Thread(target=worker, daemon=True).start()
    return done.wait(STOP_TIMEOUT_S if timeout_s is None else timeout_s)


def long_minutes(group: str) -> float:
    return sum(sf.info(path).duration for path in (LONG_DIR / group).glob(f"{group}_*.wav")) / 60


# ---------------------------------------------------------------- overview

def print_list() -> None:
    clips = all_clips()
    for group, _, phrases, *_ in CLIP_GROUPS:
        done = sum((CLIP_DIR / c["file"]).exists() for c in clips if c["group"] == group)
        print(f"  clips {group:<12} {done:2d} / {len(phrases)}")
    for group in LONG_GROUPS:
        print(f"  long  {group:<7} {long_minutes(group):5.1f} min")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the wake word test set.")
    parser.add_argument("mode", nargs="?", choices=["clips", "long"])
    parser.add_argument("group", nargs="?", choices=list(LONG_GROUPS), help="for long: room, video or jarvis")
    parser.add_argument("--minutes", type=float, default=15.0, help="for long: how many minutes (default 15)")
    parser.add_argument("--redo", nargs="+", metavar="ID", help="for clips: record these again, e.g. soft_03")
    parser.add_argument("--group", dest="clip_group", help="for clips: only this group, e.g. speech_noise")
    parser.add_argument("--list", action="store_true", help="show what is recorded so far")
    args = parser.parse_args()

    write_index()
    if args.redo:
        args.mode = "clips"                     # --redo only makes sense for clips
    if args.list or args.mode is None:
        print_list()
        return
    try:
        if args.mode == "clips":
            clips = all_clips()
            if args.redo:
                known = {c["id"]: c for c in clips}
                unknown = [clip_id for clip_id in args.redo if clip_id not in known]
                if unknown:
                    print(f"Unknown clip id(s): {', '.join(unknown)}. Use --list; ids look like soft_03.")
                    return
                todo = [known[clip_id] for clip_id in args.redo]
            else:
                todo = [c for c in clips if not (CLIP_DIR / c["file"]).exists()
                        and (args.clip_group is None or c["group"] == args.clip_group)]
            if not todo:
                print("All clips are recorded. --redo ID records one again.")
                return
            record_clips(todo)
        else:
            if args.group is None:
                print("Which long recording? room, video or jarvis, e.g.: python record_wake.py long room --minutes 45")
                return
            record_long(args.group, args.minutes)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Saved files are kept; run the script again to continue.")
        return
    except sd.PortAudioError as error:
        print(f"\nMicrophone error: {error}\n{SILENT_HINT}")
        return
    print()
    print_list()


if __name__ == "__main__":
    main()

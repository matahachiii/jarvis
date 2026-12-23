"""
Phase 4 voice test, step 3 (23 Dec 2026): in 3 of 16 live recordings "Hey Jarvis" came out as "A driver's ...",
"A job is ..." or "a Jarvis", while the wake word check, which looks 2.0 s back, had heard it right. The recording
starts preroll_s = 1.0 s before the wake word model reacts. Is that too late?

30 real recordings of "Hey Jarvis + question" (20 of data/wakeword/clips/speech_*, 10 of data/testset_words), each cut
the way the live loop does it, with 1.0, 1.5 and 2.0 s. Then the real speech recognition with sir's word list.
  usable = "Hey Jarvis" is recognised at the start, so it is cut off and only the question reaches the brain
  WER    = word errors in what is left, against what sir was asked to say

Decision rule (set 23 Dec 2026, before the run): go from 1.0 to 1.5 if that gives at least 1 usable recording more and
the WER is at most 1 point higher. Go on to 2.0 only if it beats 1.5 in the same way. Otherwise 1.0 stays: a longer
start also picks up more of what was said before "Hey Jarvis".

Result (23 Dec 2026, 28 clips): 1.0 s 25 usable, WER 11.7%; 1.5 s 24, 12.2%; 2.0 s 27, 8.3%. By the rule 1.0 stays (1.5
did not win, so 2.0 was never reached): a badly made rule. Sir decided to override it: 2.0, the same as the wake check.

Usage:  python -u bench_preroll.py 2>&1 | tee logs/bench_preroll.txt        (no microphone, no LLM, ~1 min)
"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from jarvis.core.listen_loop import WAKE_PHRASE, strip_wake_phrase
from jarvis.voice.wakeword import VerifiedWakeWord, WakeWordDetector

PREROLLS = [1.0, 1.5, 2.0]
MAX_WER_WORSE = 0.01
LEAD_S = 2.0                     # quiet audio put before each clip: live, the microphone was already on
RATE = 16_000
CLIPS = Path("data/wakeword/clips")


def load_clips() -> list[tuple[str, str, np.ndarray]]:
    """(name, what sir was asked to say, audio with a quiet start)."""
    from bench_words import OUT_DIR, PHRASES

    items = [(clip["file"], clip["phrase"], CLIPS / clip["file"])
             for clip in json.loads((CLIPS / "clips.json").read_text(encoding="utf-8"))
             if clip["file"].startswith("speech_")]
    items += [(f"words_{i}.wav", text, OUT_DIR / f"{i}.wav") for i, text, _ in PHRASES]
    lead = np.random.default_rng(0).normal(0, 2e-4, int(LEAD_S * RATE)).astype(np.float32)
    return [(name, phrase, np.concatenate([lead, sf.read(path, dtype="float32")[0]])) for name, phrase, path in items]


def choose(results: dict) -> float:
    """The decision rule. results: {preroll: (usable, wer)}."""
    best = PREROLLS[0]
    for candidate in PREROLLS[1:]:
        if (results[candidate][0] >= results[best][0] + 1
                and results[candidate][1] <= results[best][1] + MAX_WER_WORSE + 1e-9):
            best = candidate
        else:
            break
    return best


def wake_time(audio: np.ndarray, stt, threshold: float) -> float | None:
    """When the model reacted to the first accepted "Hey Jarvis", exactly as live."""
    wake = VerifiedWakeWord(WakeWordDetector(threshold=threshold), stt)
    for start in range(0, len(audio), 1280):
        for verdict in wake.feed(audio[start:start + 1280]):
            if verdict.accepted:
                return verdict.at_s
    return next((verdict.at_s for verdict in wake.finish() if verdict.accepted), None)


def main() -> int:
    from bench_stt import wer
    from jarvis.core.config import load_config
    from jarvis.voice.stt import create_stt

    config = load_config()
    stt = create_stt(config)
    threshold = config["voice"]["listen"]["wake_threshold"]
    usable = {p: 0 for p in PREROLLS}
    said, heard = [], {p: [] for p in PREROLLS}
    for name, phrase, audio in load_clips():
        at_s = wake_time(audio, stt, threshold)
        if at_s is None:
            print(f"{name}: wake word not accepted, skipped")
            continue
        said.append(strip_wake_phrase(phrase))
        print(f"{name}  \"{phrase}\"")
        for preroll in PREROLLS:
            text = stt.transcribe(audio[int(max(0.0, at_s - preroll) * RATE):], question=True).text
            ok = bool(WAKE_PHRASE.match(text))
            usable[preroll] += ok
            heard[preroll].append(strip_wake_phrase(text))
            print(f"   {preroll:.1f} s {'OK  ' if ok else 'FAIL'} \"{text}\"")

    results = {p: (usable[p], wer(said, heard[p])) for p in PREROLLS}
    print()
    for preroll, (count, errors) in results.items():
        print(f"  preroll {preroll:.1f} s: usable {count}/{len(said)}, WER of the question {errors:.1%}")
    print(f"\nPREROLL CHECK -> {choose(results):.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

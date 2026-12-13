"""
End-of-speech benchmark (Phase 4 step 2): does Jarvis notice when sir has stopped talking, without
cutting off his question and without making him wait?

Clips: data/wakeword/clips/speech_*.wav (record_wake.py clips --group speech_noise / speech_quiet),
10 s each: "Hey Jarvis, <question with a short pause>", then silence or background sound.
Each clip is fed from the start, in 100 ms blocks, to EndOfSpeech (jarvis/voice/endpoint.py) exactly as
live; the stop is the moment it decides "done" (or the end of the clip: the 10 s limit).

Reference (where sir's last word ends): faster-whisper base.en (the Jarvis STT) with word timestamps
on the WHOLE clip; the last word = the first word after "Jarvis" that matches the question's last word
("tomorrow", "music", "percent"/"30%", "eighty-five"/"85", "sentences"). Not cut off = the STT of the
recording UP TO THE STOP still contains that last word.

Usage (Terminal.app):
    python -u bench_vad.py | tee logs/bench_vad.txt
    --silence S: only for the (max 2) agreed tuning attempts (default 0.6 s), with --tag attempt1

Decision rule, agreed BEFORE the first run (2026-12-13):
  1. never cut off: in every clip the question arrives complete (20/20; 10/10 per group)
  2. quiet room (speech_quiet): last word -> stop median <= 0.7 s, max <= 1.2 s
  3. background (speech_noise: a pool in Kenya, people talking further away, reels next to sir):
     >= 8/10 stop within 2.0 s after the last word; the others stop at the 10 s limit at the latest
Information: the longest pause inside each question (between two words), VAD CPU per second of audio.
Settings chosen before the first run: threshold 0.5, neg_threshold 0.35, start_frames 3, silence 0.6 s,
max 10 s (see endpoint.py).

First run (pool clips, silence 0.6 s, no patience): never cut off 6/10 (FAIL): the stop came in sir's
thinking pause ("set the volume to...", "what's the weather like", "12% of", "what the ETF is");
background 9/10 within 2 s (PASS, median +0.90 s); longest pauses inside a question 0.38-0.64 s.
Attempt 1 (sir chose B over simply waiting 1.0 s): patience. At 0.6 s of silence the STT transcribes
the recording so far; if the text ends on "..." or on a word a question cannot end on (endpoint.py
UNFINISHED_WORDS: to, of, like, is, and, the, ...) Jarvis waits until 1.6 s of silence, or until sir
talks again. Designed AFTER seeing these 4 cut-offs: the quiet clips (recorded later) are the real check.
Stop times do not include the STT's own time (~0.3 s): live it runs while the recording goes on.
--no-patience runs the first setup again.

Attempt 1 result: pool 9/10 complete, quiet 9/10 complete, but both "cut offs" were measurement errors
(the STT wrote "85%" -> now matched; "in two sentences" heard as "in certain sizes" also in the whole
clip, so the reference was missing): in reality 20/20 complete. Background 9/10 within 2 s (PASS).
Quiet: median +0.96 s, max +2.05 s (FAIL, rule <= 0.7 / <= 1.2 s): the VAD still hears the voice
~0.3-0.5 s after the last word, then the 0.6 s silence starts; the 2.05 s = patience waiting twice
after a 0.92 s pause. Decision of sir (2026-12-13): accept ~1 s and judge it by feel in step 3
(the transcript is ready at the stop, which saves the STT step after it). Attempt 2 not used.
"""

import argparse
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from jarvis.voice.endpoint import EndOfSpeech, SileroVAD, unfinished_text

CLIP_DIR = Path("data/wakeword/clips")
LOG_DIR = Path("logs")
SAMPLE_RATE = 16_000
GROUPS = ["speech_quiet", "speech_noise"]
BLOCK = 1600                                   # 100 ms, as the microphone delivers it

RULE_QUIET_MEDIAN_S = 0.7
RULE_QUIET_MAX_S = 1.2
RULE_NOISE_WITHIN_S = 2.0
RULE_NOISE_MIN = 8                             # of 10

# the question's last word -> the forms the STT may write it in
LAST_WORD_FORMS = {
    "tomorrow": {"tomorrow"},
    "music": {"music"},
    "percent": {"percent", "per", "cent"},     # plus any token with "%"
    "eighty-five": {"eighty-five", "eightyfive", "85", "five"},
    "sentences": {"sentences", "sentence"},
}


def tokens(text: str) -> list[str]:
    """Lower case words; keeps digits, '%' and '-' ("30%", "eighty-five")."""
    return [t for t in re.split(r"[^a-z0-9%\-]+", text.lower()) if t]


def expected_last_word(phrase: str) -> str:
    return tokens(phrase)[-1]


def matches(token: str, last_word: str) -> bool:
    token = token.strip("-")
    if last_word == "percent" and "%" in token:
        return True
    forms = LAST_WORD_FORMS.get(last_word, {last_word})
    return token in forms or token.rstrip("%") in forms          # the STT once wrote "85%" for "eighty-five"


def transcribe_words(model, audio: np.ndarray):
    segments, _ = model.transcribe(audio, language="en", beam_size=1, condition_on_previous_text=False,
                                   word_timestamps=True)
    return [(w.word.strip(), float(w.start), float(w.end)) for s in segments for w in (s.words or [])]


def transcribe_text(model, audio: np.ndarray) -> str:
    if len(audio) == 0:
        return ""
    segments, _ = model.transcribe(audio, language="en", beam_size=1, condition_on_previous_text=False,
                                   without_timestamps=True)
    return " ".join(s.text.strip() for s in segments)


def reference(words, last_word: str):
    """(end of the last word, longest pause inside the question) or (None, None) if not found."""
    start = next((i for i, (w, _, _) in enumerate(words) if "jarvis" in w.lower()), 0)
    for i in range(start, len(words)):
        if any(matches(t, last_word) for t in tokens(words[i][0])):
            question = words[start:i + 1]
            gaps = [b[1] - a[2] for a, b in zip(question, question[1:])]
            return round(words[i][2], 3), round(max(gaps), 3) if gaps else 0.0
    return None, None


def run_eos(eos: EndOfSpeech, audio: np.ndarray):
    eos.reset()
    decision = eos.decision
    for start in range(0, len(audio), BLOCK):
        decision = eos.feed(audio[start:start + BLOCK])
        if decision.state == "done":
            break
    clip_s = len(audio) / SAMPLE_RATE
    if decision.state == "done":
        return decision.done_at_s, decision.reason, decision
    return round(clip_s, 3), "end of clip (10 s limit)", decision


def main() -> None:
    parser = argparse.ArgumentParser(description="End-of-speech benchmark.")
    parser.add_argument("--silence", type=float, default=0.6, help="silence_s (default 0.6)")
    parser.add_argument("--no-patience", action="store_true", help="the first setup: no unfinished-sentence check")
    parser.add_argument("--tag", default="", help="suffix for the result files")
    args = parser.parse_args()

    from jarvis.core.config import load_config
    from jarvis.voice.stt import create_stt

    stt = create_stt(load_config())
    stt.warm_up()
    model = stt.model
    check_times = []

    def is_unfinished(audio):
        start = time.perf_counter()
        text = transcribe_text(model, audio)
        check_times.append(time.perf_counter() - start)
        return unfinished_text(text)

    eos = EndOfSpeech(SileroVAD(), silence_s=args.silence,
                      is_unfinished=None if args.no_patience else is_unfinished)
    print(f"End of speech: Silero VAD v6, threshold {eos.threshold}, neg_threshold {eos.neg_threshold}, "
          f"start_frames {eos.start_frames}, silence {eos.silence_s} s, max {eos.max_s} s")
    print("Patience: " + ("off" if args.no_patience else
                          f"on (unfinished sentence -> wait until {eos.patient_silence_s} s of silence)"))
    print(f"Reference: {stt.name} with word timestamps\n")

    index = json.loads((CLIP_DIR / "clips.json").read_text(encoding="utf-8"))
    results, vad_cpu, vad_audio = [], 0.0, 0.0
    for clip in index:
        if clip["group"] not in GROUPS:
            continue
        path = CLIP_DIR / clip["file"]
        if not path.exists():
            results.append({**clip, "missing": True})
            continue
        audio, rate = sf.read(path, dtype="float32")
        last_word = expected_last_word(clip["phrase"])
        cpu, checks_before = time.process_time(), len(check_times)
        stop_s, reason, decision = run_eos(eos, audio)
        if len(check_times) == checks_before:            # the STT checks are not VAD time
            vad_cpu += time.process_time() - cpu
            vad_audio += stop_s
        words = transcribe_words(model, audio)
        last_end, longest_pause = reference(words, last_word)
        heard = transcribe_text(model, audio[:int(stop_s * SAMPLE_RATE)])
        complete = any(matches(t, last_word) for t in tokens(heard))
        delay = round(stop_s - last_end, 3) if last_end is not None else None
        results.append({**clip, "stop_s": stop_s, "reason": reason, "last_word_end_s": last_end,
                        "delay_s": delay, "complete": complete, "heard_until_stop": heard,
                        "heard_whole_clip": " ".join(w for w, _, _ in words), "longest_pause_s": longest_pause,
                        "speech_start_s": decision.speech_start_s, "last_speech_s": decision.last_speech_s,
                        "checks": decision.checks, "waited": decision.waited})

    for group in GROUPS:
        print(f"== {group}")
        for r in (x for x in results if x["group"] == group):
            if r.get("missing"):
                print(f"  {r['id']:<16} MISSING")
                continue
            ref = (f"last word {r['last_word_end_s']:.2f} s, delay {r['delay_s']:+.2f} s"
                   if r["last_word_end_s"] is not None else "last word NOT FOUND in the whole clip")
            waited = f", waited {r['waited']}x" if r["waited"] else ""
            print(f"  {r['id']:<16} stop {r['stop_s']:5.2f} s ({r['reason']}{waited}), {ref}, "
                  f"{'complete' if r['complete'] else 'CUT OFF'}, longest pause {r['longest_pause_s']} s")
            print(f"  {'':<16} heard until stop: {r['heard_until_stop']!r}")
        print()

    def done(group):
        return [r for r in results if r["group"] == group and not r.get("missing")]

    checks = []
    for group in GROUPS:
        rows = done(group)
        whole = sum(r["complete"] for r in rows)
        checks.append((f"1. never cut off ({group})", f"{whole}/{len(rows)}",
                       (whole == len(rows)) if len(rows) == 10 else None))
    quiet = [r["delay_s"] for r in done("speech_quiet") if r["delay_s"] is not None]
    if quiet:
        median, worst = statistics.median(quiet), max(quiet)
        checks.append(("2. quiet: median <= 0.7 s, max <= 1.2 s", f"median {median:+.2f} s, max {worst:+.2f} s",
                       (median <= RULE_QUIET_MEDIAN_S and worst <= RULE_QUIET_MAX_S)
                       if len(quiet) == 10 else None))
    else:
        checks.append(("2. quiet: median <= 0.7 s, max <= 1.2 s", "not recorded yet", None))
    noise = done("speech_noise")
    if noise:
        fast = sum(1 for r in noise if r["delay_s"] is not None and r["delay_s"] <= RULE_NOISE_WITHIN_S)
        delays = [r["delay_s"] for r in noise if r["delay_s"] is not None]
        detail = f"{fast}/{len(noise)} within 2 s" + (f" (median {statistics.median(delays):+.2f} s)" if delays else "")
        checks.append(("3. background: >= 8/10 stop within 2 s", detail,
                       (fast >= RULE_NOISE_MIN) if len(noise) == 10 else None))

    print("Rule:")
    for name, value, ok in checks:
        verdict = "PASS" if ok else ("not complete yet" if ok is None else "FAIL")
        print(f"  {name:<44} {value:<36} {verdict}")
    pauses = [r["longest_pause_s"] for r in results if r.get("longest_pause_s") is not None]
    if pauses:
        print(f"  (info) longest pause inside a question: median {statistics.median(pauses):.2f} s, "
              f"max {max(pauses):.2f} s (silence setting {eos.silence_s} s)")
    if vad_audio:
        print(f"  (info) VAD CPU: {100 * vad_cpu / vad_audio:.2f} % of one core while recording a question")
    if check_times:
        waited = sum(r.get("waited", 0) for r in results)
        print(f"  (info) unfinished-sentence checks: {len(check_times)} (said 'wait' {waited}x), STT median "
              f"{statistics.median(check_times):.2f} s, max {max(check_times):.2f} s per check")

    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"bench_vad{('_' + args.tag) if args.tag else ''}.json"
    path.write_text(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "silence_s": eos.silence_s,
                                "patience": not args.no_patience,
                                "results": results,
                                "checks": [{"name": n, "value": v, "pass": ok} for n, v, ok in checks]},
                               indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()

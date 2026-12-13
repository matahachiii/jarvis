"""
Wake word benchmark (Phase 4 step 1): does "Hey Jarvis" (openWakeWord via pyopen-wakeword) pass sir's rule?

Two parts:
  offline  scores the recordings of record_wake.py (deterministic: the same files give the same result)
           - clips: every 4 s clip is fed in 80 ms steps, from a fresh detector, exactly as live
           - long:  every group (room, video, jarvis) is fed as ONE continuous stream, minute after minute
  live     listens to the microphone for N minutes: CPU % and RAM of this process while idle listening

Usage (Terminal.app; VS Code and Safari closed for live):
    python -u bench_wake.py offline | tee logs/bench_wake_offline.txt
    python -u bench_wake.py live --minutes 10 --run 1 | tee -i logs/bench_wake_live_1.txt   (runs 1, 2, 3)
    --threshold / --patience / --tag: only for the (max 2) agreed tuning attempts
    --threads N (default 1) or --threads default (the library default: every core)
    --engine tflite (default) or onnx (CPU attempt 2)
    --verify: plan A, two stages (wake word candidates checked by the STT); use with --threshold 0.1:
        python -u bench_wake.py offline --verify --threshold 0.1 --tag planA | tee logs/bench_wake_offline_planA.txt
Results are also saved as logs/bench_wake_<part>[_<tag>].json.

Decision rule, agreed BEFORE the first run (2026-12-04, threshold 0.5, patience 1). Passes if ALL hold:
  1. detection of the 30 "Hey Jarvis" clips (normal + soft + noise) >= 27/30
  2. detection of the soft group >= 8/10   (DROPPED 2026-12-07, see below)
  3. false accepts in room + video together <= 1, over >= 60 minutes of audio
  4. CPU while idle listening <= 5 % (100 % = one core), mean over 10 min live, in each of 3 runs
  5. RAM <= +100 MB footprint (process with the detector vs the same process before loading it)
  6. latency end of "Jarvis" -> detection: median <= 0.5 s, max <= 1.0 s (approximate)
Information only: near misses (should not wake), Jarvis' own voice (the mic is paused while he
speaks in step 3; if he wakes himself here, that pause is mandatory).
Tuning: max 2 attempts (threshold or patience), then 10 fresh clips to check (no overfitting).
CPU attempt 1 (2026-12-07): live runs 1-2 with the library default threads gave 16.8 and 18.4 % (FAIL);
`sample` showed 8 TFLite threads woken 12x per second for ~6 % of real work. Attempt 1 = the same
models on 1 thread (wakeword.limit_tflite_threads). Same calculation: in the sandbox the probabilities
of 4 clips + 1 video minute differed by < 0.00001 between 1 thread and the default.
Attempt 1 result: 12.1 % (FAIL); the open microphone alone (no wake word): 0.44 %.
CPU attempt 2 (same day): the same models in openWakeWord's ONNX format on onnxruntime, 1 thread
(--engine onnx). In the sandbox: 2.2 vs 7.9 % of one core for TFLite; its scores match openWakeWord's
own reference code (max difference 0.008-0.14, only from the first ~2 s of a clip: the start history).
Attempt 2 result on the Mac: 13.9 % (FAIL). Both attempts used: the CPU is accepted as it is (sir, same day),
engine tflite on 1 thread. Offline the Mac computes it at 2.4 % of one core.

First offline run (tflite, 1 thread, threshold 0.5): normal 10/10, soft 6/10, noise 9/10 (25/30 FAIL),
soft FAIL, 2 false accepts in 45 min of video (FAIL), latency median +0.25 s (PASS); near misses 4/10.
Plan A (agreed before building, 2026-12-07), the same rule for the whole two-stage system:
  stage 1 threshold 0.1; stage 2 = faster-whisper (the Jarvis STT) on 2.0 s before to 0.6 s after the
  candidate, accepted only if the text contains "jarvis" (no hotwords: attempt 2 if needed);
  criterion 6 is measured on stage 1 (the recording of the question starts there; the STT check runs
  while sir is still speaking), the STT time is shown as information;
  extra check: 10 FRESH clips (5 normal, 5 whispered), recorded after plan A was fixed: >= 8/10
  (the 0.1 threshold was chosen knowing the scores of the first 40 clips).
Plan A result (before room and jarvis were recorded): normal 10/10, noise 9/10, whispered 2/10 (the STT
hears a whispered "Jarvis" as "Travis"), 0 false accepts in 45 min of video, near misses 1/10 ("Jarvis.").
Decision of sir (2026-12-07, before the final run): he always talks to Jarvis out loud, never whispers.
Criterion 2 (whispered) is DROPPED and shown as information; criterion 1 becomes normal + noise >= 18/20
(the same 90 %); the fresh check becomes check_normal >= 4/5 (the same 80 %), check_soft as information.
Attempt 2 (hotwords) skipped. Known bug, for step 3: once the stage-1 candidate came too early and the
STT window ended before "Jarvis" ("Hey" only); the cooldown then blocked a second candidate.
Video total 45 min + room 15 min (recorded with sir outside: an empty room with the air conditioning).
Conditions of the recordings (2026-12-07): in Kenya, air conditioning on (floor about -53 dB);
the soft group is whispered (sir's choice: that is how he would talk next to someone); the video
group is a TV series on the TV in the room.

Latency (criterion 6) is measured on the NORMAL group only: there the voice stands 21-28 dB above
the room, so the end of speech can be found from the level (last 20 ms frame >= floor + 10 dB, floor =
the quiet start of the clip before ">>> NOW"). In the soft and noise groups the voice and the
background are too close for that; their detection times are shown but not used for the latency.
"""

import argparse
import ctypes
import json
import os
import queue
import statistics
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from jarvis.voice.wakeword import (SAMPLE_RATE, STEP_SAMPLES, VERIFY_AFTER_S, VERIFY_BEFORE_S, Verdict,
                                   VerifiedWakeWord, WakeWordDetector)

CLIP_DIR = Path("data/wakeword/clips")
LONG_DIR = Path("data/wakeword/long")
LOG_DIR = Path("logs")
MB = 1024 * 1024
STOP_TIMEOUT_S = 5              # closing the microphone may hang (macOS deadlock): give up after this

POSITIVE_GROUPS = ["normal", "soft", "noise"]
CHECK_GROUPS = ["check_normal", "check_soft"]    # 10 fresh clips, recorded after plan A was fixed
LONG_GROUPS = ["room", "video", "jarvis"]
RULE_GROUPS = ["normal", "noise"]   # criterion 1 since sir's decision (whispered dropped)
RULE_DETECT_MIN = 18            # of 20
RULE_SOFT_MIN = 8               # of 10 (information only since the decision)
RULE_FALSE_MAX = 1              # in room + video together
RULE_FALSE_MINUTES = 60         # ... over at least this much audio
RULE_CPU_MAX = 5.0              # % of one core
RULE_RAM_MAX_MB = 100
RULE_LATENCY_MEDIAN_S = 0.5
RULE_LATENCY_MAX_S = 1.0
RULE_CHECK_MIN = 4               # of the 5 fresh normal clips (check_normal)

FRAME_S = 0.02                  # end-of-speech estimate: 20 ms frames
FLOOR_S = 0.5                   # the clip's quiet start (">>> NOW" appears at 0.6 s)
SPEECH_ABOVE_FLOOR_DB = 10


def load_audio(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32")
    if rate != SAMPLE_RATE or audio.ndim != 1:
        raise ValueError(f"{path}: expected 16 kHz mono, got {rate} Hz, shape {audio.shape}")
    return audio


def speech_end_s(audio: np.ndarray) -> float | None:
    """Approximate end of speech: last 20 ms frame at least 10 dB above the clip's quiet start."""
    size = int(FRAME_S * SAMPLE_RATE)
    count = len(audio) // size
    frames = audio[:count * size].reshape(count, size).astype(np.float64)
    level = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    floor = float(np.median(level[:int(FLOOR_S / FRAME_S)]))
    loud = np.nonzero(level >= floor + SPEECH_ABOVE_FLOOR_DB)[0]
    if len(loud) == 0:
        return None
    return float((loud[-1] + 1) * FRAME_S)


def as_event(item) -> dict:
    """A Detection (one stage) or a Verdict (two stages) as one dict: at_s, probability, accepted, text, stt_s."""
    if isinstance(item, Verdict):
        return asdict(item)
    return {"at_s": item.at_s, "probability": item.probability, "accepted": True, "text": None, "stt_s": None}


def score_stream(wake, audio: np.ndarray, flush: bool = True, block: int = 1600):
    """
    Feed audio in microphone-sized blocks (100 ms, not a multiple of 80 ms on purpose).
    `wake` = a WakeWordDetector or a VerifiedWakeWord; flush=False keeps candidates waiting for the next file.
    """
    detector = wake.detector if isinstance(wake, VerifiedWakeWord) else wake
    events, max_prob = [], 0.0
    for start in range(0, len(audio), block):
        events += [as_event(item) for item in wake.feed(audio[start:start + block])]
        if detector.last_probabilities:
            max_prob = max(max_prob, max(detector.last_probabilities))
    if flush and isinstance(wake, VerifiedWakeWord):
        events += [as_event(item) for item in wake.finish()]
    return events, max_prob


# ---------------------------------------------------------------- offline

def bench_clips(wake) -> list[dict]:
    index = json.loads((CLIP_DIR / "clips.json").read_text(encoding="utf-8"))
    results = []
    for clip in index:
        if clip["group"].startswith("speech_"):      # step 2 (end of speech): not wake word clips
            continue
        path = CLIP_DIR / clip["file"]
        if not path.exists():
            results.append({**clip, "missing": True})
            continue
        audio = load_audio(path)
        wake.reset()
        events, max_prob = score_stream(wake, audio)
        accepted = [e for e in events if e["accepted"]]
        end = speech_end_s(audio)
        first = accepted[0]["at_s"] if accepted else None
        results.append({**clip, "detected": bool(accepted), "count": len(accepted), "candidates": len(events),
                        "heard": [e["text"] for e in events if e["text"] is not None],
                        "max_prob": round(max_prob, 3), "detected_at_s": first, "speech_end_s": end,
                        "latency_s": round(first - end, 3) if (first is not None and end is not None) else None,
                        "stt_s": [e["stt_s"] for e in events if e["stt_s"] is not None]})
    return results


def bench_long(wake, group: str) -> dict | None:
    files = sorted((LONG_DIR / group).glob(f"{group}_*.wav"))
    if not files:
        return None
    wake.reset()
    events_all, offset_s = [], 0.0
    for number, path in enumerate(files):
        audio = load_audio(path)
        events, _ = score_stream(wake, audio, flush=(number == len(files) - 1))
        for event in events:
            # an event checked in this file may belong to the end of the previous one: use its own time
            events_all.append(event)
        offset_s += len(audio) / SAMPLE_RATE
    # map stream times back to file + time in that file
    starts = np.cumsum([0.0] + [sf.info(p).duration for p in files])
    false_accepts, rejected = [], []
    for event in events_all:
        index = int(np.searchsorted(starts, event["at_s"], side="right") - 1)
        index = min(max(index, 0), len(files) - 1)
        place = {"file": files[index].name, "at_s": round(event["at_s"] - starts[index], 2),
                 "probability": event["probability"], "heard": event["text"]}
        (false_accepts if event["accepted"] else rejected).append(place)
    minutes = offset_s / 60
    return {"group": group, "files": len(files), "minutes": round(minutes, 1), "false_accepts": false_accepts,
            "candidates": len(events_all), "rejected": rejected,
            "stt_s": [e["stt_s"] for e in events_all if e["stt_s"] is not None],
            "per_hour": round(len(false_accepts) / (minutes / 60), 2) if minutes else None}


def offline(args) -> dict:
    detector = WakeWordDetector(threshold=args.threshold, patience=args.patience, threads=args.threads,
                                engine=args.engine)
    wake, stt_name = detector, None
    if args.verify:
        from jarvis.core.config import load_config
        from jarvis.voice.stt import create_stt

        stt = create_stt(load_config())
        stt.warm_up()
        stt_name = stt.name
        wake = VerifiedWakeWord(detector, stt)
    print(f"{detector.name}, threshold {args.threshold}, patience {args.patience}")
    print(f"stage 2: {stt_name} must hear 'jarvis' in {VERIFY_BEFORE_S:g} s before to {VERIFY_AFTER_S:g} s after "
          "each candidate\n" if args.verify else "one stage (no STT check)\n")

    cpu_start, wall_start = time.process_time(), time.perf_counter()
    clips = bench_clips(wake)
    long = {group: bench_long(wake, group) for group in LONG_GROUPS}
    cpu_s, wall_s = time.process_time() - cpu_start, time.perf_counter() - wall_start
    audio_s = sum(4.0 for c in clips if not c.get("missing")) + sum(60 * r["minutes"] for r in long.values() if r)

    print("Clips (max = highest probability in the clip, at = detection time, end = end of speech):")
    for clip in clips:
        if clip.get("missing"):
            print(f"  {clip['id']:<14} MISSING")
            continue
        mark = "DETECTED" if clip["detected"] else "-"
        bar = "#" * int(round(clip["max_prob"] * 20))
        times = ""
        if clip["detected_at_s"] is not None:
            times = f"at {clip['detected_at_s']:.2f} s"
            if clip["speech_end_s"] is not None:
                times += f", end {clip['speech_end_s']:.2f} s, latency {clip['latency_s']:+.2f} s"
        heard = ""
        if args.verify:
            heard = f'  heard: {" | ".join(repr(t) for t in clip["heard"])}' if clip["heard"] else "  (no candidate)"
        print(f"  {clip['id']:<14} max {clip['max_prob']:.2f} {bar:<20} {mark:<8} {times}{heard}")

    print("\nPer group:")
    summary = {}
    for group in POSITIVE_GROUPS + ["near"] + CHECK_GROUPS:
        done = [c for c in clips if c["group"] == group and not c.get("missing")]
        if group in CHECK_GROUPS and not done:
            continue
        hits = sum(c["detected"] for c in done)
        summary[group] = {"detected": hits, "of": len(done)}
        label = "woke Jarvis (should be 0, info)" if group == "near" else "detected"
        print(f"  {group:<13} {hits:2d} / {len(done)} {label}")

    print("\nLong recordings (false accepts = Jarvis would wake up without being called):")
    for group in LONG_GROUPS:
        result = long[group]
        if result is None:
            print(f"  {group:<7} not recorded")
            continue
        extra = f", {result['candidates']} candidate(s) checked by the STT" if args.verify else ""
        print(f"  {group:<7} {result['minutes']:5.1f} min, {len(result['false_accepts'])} false accept(s)"
              f" ({result['per_hour']} per hour){extra}")
        for fa in result["false_accepts"]:
            heard = f'  heard {fa["heard"]!r}' if fa["heard"] is not None else ""
            print(f"           {fa['file']} at {fa['at_s']:.1f} s (p = {fa['probability']:.2f}){heard}"
                  f"   listen: afplay {LONG_DIR / group / fa['file']}")
        if args.verify and result["rejected"]:
            sample = ", ".join(repr(r["heard"]) for r in result["rejected"][:6])
            print(f"           rejected, e.g.: {sample}")

    print(f"\nSpeed: {cpu_s:.1f} s CPU for {audio_s / 60:.1f} min of audio "
          f"= {100 * cpu_s / audio_s:.2f} % of one core (offline estimate; the rule uses the live measurement)"
          f"  [wall {wall_s:.1f} s]")
    stt_times = [t for c in clips if not c.get("missing") for t in c["stt_s"]]
    stt_times += [t for r in long.values() if r for t in r["stt_s"]]
    if stt_times:
        print(f"Stage 2 (info): {len(stt_times)} STT checks, median {statistics.median(stt_times):.2f} s, "
              f"max {max(stt_times):.2f} s per check")

    # ---- verdict (criteria 1, 2, 3, 6; 4 and 5 come from the live part)
    positives = sum(summary[g]["detected"] for g in RULE_GROUPS)
    positives_of = sum(summary[g]["of"] for g in RULE_GROUPS)
    rv = [long[g] for g in ("room", "video") if long[g]]
    rv_minutes = sum(r["minutes"] for r in rv)
    rv_false = sum(len(r["false_accepts"]) for r in rv)
    latencies = [c["latency_s"] for c in clips if c["group"] == "normal" and c.get("latency_s") is not None]
    no_end = sum(1 for c in clips if c["group"] == "normal" and c.get("detected") and c.get("latency_s") is None)

    checks = []
    checks.append(("1. detected normal + noise >= 18/20", f"{positives}/{positives_of}",
                   positives >= RULE_DETECT_MIN if positives_of == 20 else None))
    checks.append(("3. false accepts room+video <= 1 in >= 60 min", f"{rv_false} in {rv_minutes:.1f} min",
                   (rv_false <= RULE_FALSE_MAX) if rv_minutes >= RULE_FALSE_MINUTES else
                   (False if rv_false > RULE_FALSE_MAX else None)))
    if latencies:
        median, worst = statistics.median(latencies), max(latencies)
        lat_text = f"median {median:+.2f} s, max {worst:+.2f} s ({len(latencies)} clips)"
        lat_ok = median <= RULE_LATENCY_MEDIAN_S and worst <= RULE_LATENCY_MAX_S
    else:
        lat_text, lat_ok = "no detections in the normal group", None
    if no_end:
        lat_text += f", {no_end} without a measurable end"
    stage = " (stage 1)" if args.verify else ""
    checks.append((f"6. latency normal{stage}: median <= 0.5, max <= 1.0 s", lat_text, lat_ok))
    if "check_normal" in summary:
        hits, of = summary["check_normal"]["detected"], summary["check_normal"]["of"]
        checks.append(("check: 5 fresh normal clips >= 4/5", f"{hits}/{of}", hits >= RULE_CHECK_MIN if of == 5 else None))

    print("\nRule (offline part; criteria 4 CPU and 5 RAM: bench_wake.py live, 3 runs):")
    for name, value, ok in checks:
        verdict = "PASS" if ok else ("not complete yet" if ok is None else "FAIL")
        print(f"  {name:<52} {value:<38} {verdict}")
    jarvis = long["jarvis"]
    if jarvis:
        print(f"  (info) Jarvis' own voice: {len(jarvis['false_accepts'])} wake-up(s) in {jarvis['minutes']:.1f} min")
    print(f"  (info) near misses that woke Jarvis: {summary['near']['detected']}/{summary['near']['of']}")
    print(f"  (info) whispered (criterion 2, dropped by sir): {summary['soft']['detected']}/{summary['soft']['of']}"
          + (f", fresh whispered {summary['check_soft']['detected']}/{summary['check_soft']['of']}"
             if "check_soft" in summary else ""))

    return {"part": "offline", "time": datetime.now().isoformat(timespec="seconds"), "engine": detector.name,
            "threshold": args.threshold, "patience": args.patience, "threads": args.threads, "engine_name": args.engine,
            "verify": stt_name, "clips": clips, "long": long,
            "summary": summary, "cpu_s": round(cpu_s, 2), "audio_s": round(audio_s, 1),
            "checks": [{"name": n, "value": v, "pass": ok} for n, v, ok in checks]}


# ---------------------------------------------------------------- live

def footprint_mb(pid: int) -> float | None:
    """macOS 'physical footprint' in MB (Activity Monitor's "Memory"), as in bench_stt.py. None if unreadable."""
    try:
        libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        buffer = (ctypes.c_uint64 * 40)()
        if libsystem.proc_pid_rusage(pid, 2, ctypes.byref(buffer)) != 0:
            return None
        return buffer[9] / MB
    except (OSError, AttributeError):
        return None


def stop_audio(stream, timeout_s: float = None) -> bool:
    """
    Close the microphone in a helper thread; False if that hangs. Same as record_wake.stop_audio (to be
    moved into jarvis/voice/microphone.py in step 3): closing a stream can deadlock in PortAudio/CoreAudio,
    seen with `sample` on 2026-12-07.
    """
    done = threading.Event()

    def worker() -> None:
        try:
            stream.stop()
            stream.close()
        except Exception as error:
            print(f"  audio stop error: {error}")
        finally:
            done.set()

    threading.Thread(target=worker, daemon=True).start()
    return done.wait(STOP_TIMEOUT_S if timeout_s is None else timeout_s)


def memory_mb(process) -> float:
    """Footprint, or RSS when the footprint cannot be read (then the report says less)."""
    value = footprint_mb(process.pid)
    return value if value is not None else process.memory_info().rss / MB


def live(args) -> tuple:
    import psutil
    import sounddevice as sd

    me = psutil.Process()
    blocks: queue.Queue = queue.Queue()

    def callback(indata, frames, time_info, status) -> None:
        blocks.put(indata[:, 0].copy())

    print(f"Live run {args.run}: {args.minutes:g} min of idle listening. Stay as usual; don't say 'Jarvis'")
    print("(saying it ONCE at the end, to check it still works, is fine). Control+C stops early.\n")
    detections, samples = [], []
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=STEP_SAMPLES,
                            callback=callback)
    stream.start()            # stopped in main() AFTER the result is saved (closing it can hang, see stop_audio)
    # baseline: the same process with the microphone open, before the detector is loaded
    end = time.perf_counter() + 5
    while time.perf_counter() < end:
        try:
            blocks.get(timeout=0.5)
        except queue.Empty:
            pass
    before = memory_mb(me)
    start = time.perf_counter()
    detector = WakeWordDetector(threshold=args.threshold, patience=args.patience, threads=args.threads,
                                engine=args.engine)
    load_s = time.perf_counter() - start
    after_load = memory_mb(me)
    print(detector.name)
    print(f"Footprint before loading {before:.0f} MB, after loading {after_load:.0f} MB "
          f"(loaded in {load_s:.2f} s)")

    cpu0, wall0 = sum(me.cpu_times()[:2]), time.perf_counter()
    last_cpu, last_wall = cpu0, wall0
    stop_at = wall0 + args.minutes * 60
    next_report = wall0 + 60
    try:
        while time.perf_counter() < stop_at:
            try:
                audio = blocks.get(timeout=0.5)
            except queue.Empty:
                continue
            for detection in detector.feed(audio):
                detections.append(round(detection.at_s, 2))
                print(f"  >>> HEY JARVIS at {detection.at_s:.1f} s (p = {detection.probability:.2f})")
            if time.perf_counter() >= next_report:
                now, cpu = time.perf_counter(), sum(me.cpu_times()[:2])
                percent = 100 * (cpu - last_cpu) / (now - last_wall)
                memory = memory_mb(me)
                samples.append({"minute": len(samples) + 1, "cpu_percent": round(percent, 2),
                                "footprint_mb": round(memory, 1), "queued_blocks": blocks.qsize()})
                print(f"  minute {len(samples):2d}: CPU {percent:4.1f} %, footprint {memory:.0f} MB, "
                      f"backlog {blocks.qsize()} blocks")
                last_cpu, last_wall, next_report = cpu, now, next_report + 60
    except KeyboardInterrupt:
        print("\n  stopped by Control+C")
    wall_s = time.perf_counter() - wall0
    cpu_mean = 100 * (sum(me.cpu_times()[:2]) - cpu0) / wall_s
    peak = max([s["footprint_mb"] for s in samples] + [after_load])
    extra = peak - before
    print(f"\nRun {args.run}: {wall_s / 60:.1f} min, CPU mean {cpu_mean:.2f} % of one core, "
          f"footprint +{extra:.0f} MB (peak {peak:.0f} vs {before:.0f} MB before loading), "
          f"{len(detections)} detection(s)")
    ok_cpu = cpu_mean <= RULE_CPU_MAX if wall_s >= 9.5 * 60 else None
    ok_ram = extra <= RULE_RAM_MAX_MB
    print(f"  4. CPU <= 5 %          {cpu_mean:5.2f} %   "
          f"{'PASS' if ok_cpu else ('too short for the rule (< 10 min)' if ok_cpu is None else 'FAIL')}")
    print(f"  5. RAM <= +100 MB      {extra:+5.0f} MB  {'PASS' if ok_ram else 'FAIL'}")
    return stream, {"part": f"live_{args.run}", "time": datetime.now().isoformat(timespec="seconds"),
            "engine": detector.name, "threshold": args.threshold, "patience": args.patience,
            "threads": args.threads, "engine_name": args.engine, "minutes": round(wall_s / 60, 2), "cpu_mean_percent": round(cpu_mean, 2),
            "footprint_before_mb": round(before, 1), "footprint_peak_mb": round(peak, 1),
            "extra_mb": round(extra, 1), "load_s": round(load_s, 3), "detections": detections, "samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser(description="Wake word benchmark.")
    parser.add_argument("part", choices=["offline", "live"])
    parser.add_argument("--minutes", type=float, default=10.0, help="live: how long (the rule needs 10)")
    parser.add_argument("--run", type=int, default=1, help="live: run number 1, 2 or 3")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--engine", default="tflite", choices=["tflite", "onnx"])
    parser.add_argument("--verify", action="store_true", help="offline: two stages (plan A), with --threshold 0.1")
    parser.add_argument("--threads", default="1", help="TFLite threads: a number (default 1) or 'default'")
    parser.add_argument("--tag", default="", help="suffix for the result file, e.g. attempt1")
    args = parser.parse_args()
    args.threads = None if args.threads == "default" else int(args.threads)

    stream = None
    if args.part == "offline":
        result = offline(args)
    else:
        stream, result = live(args)
    LOG_DIR.mkdir(exist_ok=True)
    name = result["part"] + (f"_{args.tag}" if args.tag else "")
    path = LOG_DIR / f"bench_wake_{name}.json"
    path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nSaved {path}")
    if stream is not None and not stop_audio(stream):
        print(f"The microphone did not stop within {STOP_TIMEOUT_S:g} s: the known PortAudio/CoreAudio deadlock "
              "(Phase 3 open item 1). The result is saved; quitting anyway.")
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    sys.exit(main())

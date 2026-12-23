"""
Phase 4 voice test, step 3 (23 Dec 2026): FAIL 8/10. Both misses were the speech recognition: "stocks" became
"stugs" and "Econopolis" became "Acona Police". Does sir's own word list, or Apple's engine, solve that?

Everything in one script: records 10 short sentences ONCE (~3 min), then runs three engines on the same files:
  base    faster-whisper base.en, exactly as Jarvis uses it now
  words   the same model + WORDS as a hint (faster-whisper's `hotwords`)
  apple   macOS on-device recognition (already in jarvis/voice/stt.py; nothing leaves this Mac)
The old test set (data/testset, 22 clips) runs too: a word list must not break the ordinary sentences.

Decision rule (set 23 Dec 2026, before the recordings). An engine PASSES if all four hold:
  1. key word right in at least 9 of the 10 new sentences (a sentence counts only if it is right in every run)
  2. old test set, phrases 01-18 without 08: WER at most 1 point above base (median of the runs)
  3. the 5 yes/no clips give the right decision in every run, and no word of WORDS turns up where sir did not say it
  4. median time per clip at most 0.6 s
Choice: "words" if it passes (same RAM as now), else "apple" if it passes (+212 MB in Phase 3), else no change yet:
look at the mistakes together. The word list is only for questions, NOT for the wake word check: a hint there could
make it hear things that were not said.

Result (23 Dec 2026): base 4/10, words 8/10, apple 5/10 -> no engine passes. "words" got stocks 2/2, Econopolis 2/2
and Infrabel right, WER 4.6% (= base), yes/no all right, nothing invented, 0.32 s. Its 2 misses are Dutch names
(Buizingen, Geert Noels), which the English-only model does not know. Sir decided to override the rule: "words" is in.

Usage (Terminal.app, on the charger):
    python -u bench_words.py 2>&1 | tee logs/bench_words.txt     record what is missing, then compare
    python -u bench_words.py --redo 03 07                        record these again, then compare
Recordings: data/testset_words/ (not in git). Results: logs/bench_words.json
"""

import argparse
import json
import statistics
import time
from pathlib import Path

# ============================================================ 0. Parameters
WORDS = "stocks, Econopolis, Geert Noels, Nvidia, Rocket Lab, Buizingen, Infrabel, Bitcoin"
RUNS = 3
MIN_KEYWORDS = 9
MAX_WER_ABOVE_BASE = 0.01
MAX_MEDIAN_S = 0.6
OUT_DIR = Path("data/testset_words")
RESULT_FILE = Path("logs/bench_words.json")
RATE = 16_000

PHRASES = [                                            # (id, what sir says, the key word that must be right)
    ("01", "Hey Jarvis, how are my stocks doing?", "stocks"),
    ("02", "Hey Jarvis, look up who founded Econopolis.", "Econopolis"),
    ("03", "Hey Jarvis, which of my stocks are down today?", "stocks"),
    ("04", "Hey Jarvis, what does Econopolis do?", "Econopolis"),
    ("05", "Hey Jarvis, how is Nvidia doing?", "Nvidia"),
    ("06", "Hey Jarvis, what's the news on Rocket Lab?", "Rocket Lab"),
    ("07", "Hey Jarvis, look up who Geert Noels is.", "Geert Noels"),
    ("08", "Hey Jarvis, what's the weather in Buizingen tomorrow?", "Buizingen"),
    ("09", "Hey Jarvis, search my files for Infrabel.", "Infrabel"),
    ("10", "Hey Jarvis, is Bitcoin up today?", "Bitcoin"),
]


# ============================================================ 1. Judging (no audio, no models)
def squash(text: str) -> str:
    """Only the letters: 'Rocket Lab?' and 'RocketLab' are the same."""
    return "".join(ch for ch in text.lower() if ch.isalpha())


def has_word(word: str, text: str) -> bool:
    return squash(word) in squash(text)


def invented(expected: str, heard: str) -> list[str]:
    """Words of the list that were heard but not said."""
    return [w for w in WORDS.split(", ") if has_word(w, heard) and not has_word(w, expected)]


def judge(name: str, result: dict, base_wer: float) -> tuple[bool, list[str]]:
    """The decision rule for one engine: (passed, what went wrong)."""
    problems = []
    if result["keywords"] < MIN_KEYWORDS:
        problems.append(f"key words {result['keywords']}/{len(PHRASES)}")
    if result["wer"] > base_wer + MAX_WER_ABOVE_BASE + 1e-9:
        problems.append(f"WER {result['wer']:.1%} (base {base_wer:.1%})")
    if result["confirm_wrong"]:
        problems.append(f"yes/no wrong: {result['confirm_wrong']}")
    if result["invented"]:
        problems.append(f"invented: {result['invented']}")
    if result["median_s"] > MAX_MEDIAN_S:
        problems.append(f"median {result['median_s']:.2f} s")
    return not problems, problems


# ============================================================ 2. Recording
def record_missing(redo: list[str]) -> bool:
    """Record every phrase without a WAV (and those in redo). True when all 10 are there."""
    import record_testset as recorder

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    recorder.OUT_DIR = OUT_DIR                          # its wav_path() reads this
    todo = [p for p in PHRASES if p[0] in redo or not (OUT_DIR / f"{p[0]}.wav").exists()]
    if todo:
        print(f"{len(todo)} sentence(s) to record. Normal voice, your usual distance, just as you talk to Jarvis.")
    try:
        for phrase_id, text, _ in todo:
            recorder.record_phrase(phrase_id, text)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. What you recorded is kept; run the script again to continue.")
        return False
    except recorder.sd.PortAudioError as error:
        print(f"\nMicrophone error: {error}\n{recorder.PERMISSION_HINT}")
        return False
    return True


# ============================================================ 3. Engines
def load_engine(name: str, config: dict):
    """Returns transcribe(audio) -> text."""
    from jarvis.voice.stt import AppleSTT, FasterWhisperSTT

    settings = config["voice"]["stt"]
    if name == "apple":
        engine = AppleSTT(settings)
        return lambda audio: engine.transcribe(audio).text
    engine = FasterWhisperSTT(settings)
    if name == "base":
        return lambda audio: engine.transcribe(audio).text

    def with_words(audio):                              # the same call as FasterWhisperSTT + hotwords
        segments, _ = engine.model.transcribe(audio, language=engine.language, beam_size=1,
                                              condition_on_previous_text=False, without_timestamps=True,
                                              hotwords=WORDS)
        return " ".join(segment.text.strip() for segment in segments).strip()
    return with_words


def measure(name: str, transcribe, new: list[dict], old: list[dict]) -> dict:
    from bench_stt import wer
    from jarvis.voice.confirm import parse_confirmation

    transcribe(new[0]["audio"])                         # warm up
    right = {item["id"]: True for item in new}
    wers, times, confirm_wrong, made_up = [], [], set(), set()
    print(f"\n--- {name}")
    for run in range(RUNS):
        old_heard = {}
        for item in new + old:
            start = time.perf_counter()
            heard = transcribe(item["audio"])
            times.append(time.perf_counter() - start)
            made_up.update(invented(item["text"], heard))
            if "keyword" in item:
                ok = has_word(item["keyword"], heard)
                right[item["id"]] = right[item["id"]] and ok
                if run == 0 or not ok:
                    print(f"  run {run + 1} {'OK  ' if ok else 'FAIL'} {item['id']} {item['keyword']:<12} \"{heard}\"")
            else:
                old_heard[item["id"]] = heard
                if item.get("confirm") and parse_confirmation(heard).decision != item["confirm"]:
                    confirm_wrong.add(f"{item['id']} \"{heard}\"")
        scored = [item for item in old if item["id"] <= "18" and item["id"] != "08"]
        wers.append(wer([item["text"] for item in scored], [old_heard[item["id"]] for item in scored]))
    return {"keywords": sum(right.values()), "wer": statistics.median(wers), "median_s": statistics.median(times),
            "confirm_wrong": sorted(confirm_wrong), "invented": sorted(made_up)}


# ============================================================ 4. The run
def main() -> int:
    parser = argparse.ArgumentParser(description="Sir's own words: which speech recognition gets them right?")
    parser.add_argument("--redo", nargs="+", default=[], metavar="ID", choices=[p[0] for p in PHRASES])
    args = parser.parse_args()
    if not record_missing(args.redo):
        return 1

    import soundfile as sf

    from bench_stt import load_brain_model, load_testset
    from jarvis.core.config import load_config

    config = load_config()
    print("\nLoading the brain first, so the RAM is as full as in real use...")
    load_brain_model(config)
    new = [{"id": i, "text": text, "keyword": word, "audio": sf.read(OUT_DIR / f"{i}.wav", dtype="float32")[0]}
           for i, text, word in PHRASES]
    old = load_testset()

    results = {}
    for name in ("base", "words", "apple"):
        try:
            results[name] = measure(name, load_engine(name, config), new, old)
        except Exception as error:                      # e.g. no Speech Recognition permission: show the others anyway
            if name == "base":
                raise
            print(f"\n--- {name}: not measured ({error})")

    print(f"\n{'engine':<8}{'key words':>10}{'WER old set':>13}{'median':>9}   verdict")
    passed = {}
    for name, result in results.items():
        passed[name], problems = judge(name, result, results["base"]["wer"])
        print(f"{name:<8}{result['keywords']:>7}/{len(PHRASES)}{result['wer']:>13.1%}{result['median_s']:>7.2f} s   "
              f"{'PASS' if passed[name] else 'FAIL: ' + '; '.join(problems)}")
    choice = next((name for name in ("words", "apple") if passed.get(name)), None)
    print(f"\nWORDS CHECK -> {choice or 'no engine passes: look at the mistakes together'}")
    RESULT_FILE.write_text(json.dumps({"words": WORDS, "results": results, "choice": choice}, indent=2) + "\n",
                           encoding="utf-8")
    return 0 if choice else 1


if __name__ == "__main__":
    raise SystemExit(main())

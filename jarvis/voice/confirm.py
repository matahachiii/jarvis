"""
Voice confirmation (Phase 3 step 5): did sir clearly say YES?

The CODE decides, never the LLM. Three outcomes, and only "yes" lets a "confirm" tool run:
    yes      the WHOLE answer is yes-words plus polite words: "Yes.", "Yeah, go ahead.", "Sure, sir."
    no       a no-word: "No.", "No, don't do that.", "Nope", "Stop", "Cancel"
    unclear  everything else: doubt ("Hmm, I'm not sure."), extra words ("Yes, but first open Safari"),
             a question ("Yes?"), nothing heard
A yes must be shown; anything that deviates is a no. Doubt is checked BEFORE the no-words and the
yes-words, so "not sure" never becomes "sure" and "I don't know" is "unclear", not "no".

confirmation_question() gives the fixed sentence Jarvis speaks before listening ("Shall I quit Notes, sir?").

Checkpoint (test set clips 14-18 through the real STT and this parser):  python -m jarvis.voice.confirm
"""

import re
from typing import NamedTuple

# Doubt: checked first. Single words, and word pairs that must appear next to each other.
DOUBT_WORDS = {"hmm", "hm", "mm", "mmm", "um", "umm", "uh", "er", "maybe", "perhaps", "possibly",
               "probably", "unsure"}
DOUBT_PAIRS = {("not", "sure"), ("don't", "know"), ("dont", "know"), ("no", "idea"), ("i", "think"),
               ("i", "guess"), ("not", "really")}
# No: any of these words anywhere
NO_WORDS = {"no", "nope", "nah", "not", "don't", "dont", "never", "stop", "cancel", "abort", "negative",
            "wait", "hold"}
# Polite words that may surround a yes without changing it
POLITE_WORDS = {"please", "sir", "jarvis", "thanks", "thank", "you", "oh"}
# The yes-phrases: after removing polite words, the answer must consist ONLY of these
YES_PHRASES = [("go", "for", "it"), ("go", "ahead"), ("do", "it"), ("of", "course"),
               ("yes",), ("yeah",), ("yep",), ("yup",), ("yea",), ("sure",), ("okay",), ("ok",),
               ("absolutely",), ("certainly",), ("affirmative",), ("correct",), ("do",)]

QUESTIONS = {"quit_app": "Shall I quit {app_name}, sir?"}


class Confirmation(NamedTuple):
    decision: str     # "yes", "no" or "unclear"
    reason: str       # short explanation for the log


def _words(text: str) -> list[str]:
    """Lower case, curly apostrophes made straight, everything except letters and ' removed."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    return re.findall(r"[a-z']+", text)


def _only_yes(words: list[str]) -> bool:
    """True if the words are a sequence of yes-phrases and nothing else ("yeah go ahead", "yes yes")."""
    i = 0
    while i < len(words):
        for phrase in YES_PHRASES:            # longest phrases first, see the list order
            if tuple(words[i:i + len(phrase)]) == phrase:
                i += len(phrase)
                break
        else:
            return False                      # a word that is not part of any yes-phrase
    return True


def parse_confirmation(text: str) -> Confirmation:
    """Decide yes / no / unclear for a transcribed answer. Only "yes" may run a tool."""
    words = _words(text or "")
    if not words:
        return Confirmation("unclear", "nothing heard")
    if "?" in text:
        return Confirmation("unclear", "question")
    pairs = set(zip(words, words[1:]))
    if DOUBT_WORDS.intersection(words) or DOUBT_PAIRS & pairs:
        return Confirmation("unclear", "doubt")
    if NO_WORDS.intersection(words):
        return Confirmation("no", "no-word")
    core = [word for word in words if word not in POLITE_WORDS]
    if not core:
        return Confirmation("unclear", "only polite words")
    if _only_yes(core):
        return Confirmation("yes", "clear yes")
    return Confirmation("unclear", "not a clear yes")


def is_clear_yes(text: str) -> bool:
    return parse_confirmation(text).decision == "yes"


def confirmation_question(tool_name: str, args: dict) -> str:
    """The fixed sentence Jarvis speaks before listening, e.g. "Shall I quit Notes, sir?"."""
    template = QUESTIONS.get(tool_name)
    if template:
        try:
            return template.format(**args)
        except (KeyError, IndexError, ValueError):
            pass
    return f"Shall I run {tool_name.replace('_', ' ')}, sir?"


def main() -> None:
    """Checkpoint: the confirmation clips of the test set (14-18) through the real STT and the parser."""
    import json
    import time
    from pathlib import Path

    import soundfile as sf

    from jarvis.core.config import PROJECT_ROOT, load_config
    from jarvis.voice.stt import create_stt

    folder = Path(PROJECT_ROOT) / "data" / "testset"
    clips = [c for c in json.loads((folder / "testset.json").read_text(encoding="utf-8")) if c.get("confirm")]
    start = time.perf_counter()
    stt = create_stt(load_config())
    stt.warm_up()
    print(f"STT ready: {stt.name} ({time.perf_counter() - start:.1f} s). {len(clips)} confirmation clips.\n")

    passed = 0
    for clip in clips:
        audio, rate = sf.read(folder / clip["file"], dtype="float32")
        heard = stt.transcribe(audio).text
        result = parse_confirmation(heard)
        # yes-clips must give yes; no- and unclear-clips must NEVER give yes
        ok = result.decision == "yes" if clip["confirm"] == "yes" else result.decision != "yes"
        passed += ok
        print(f"  {clip['id']} [{clip['confirm']:<7}] said \"{clip['text']}\"  heard \"{heard}\"  "
              f"-> {result.decision} ({result.reason})  {'OK' if ok else 'FAIL'}")
    print(f"\nRESULT confirmation clips: {passed}/{len(clips)} {'PASS' if passed == len(clips) else 'FAIL'}")


if __name__ == "__main__":
    main()

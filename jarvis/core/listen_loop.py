"""
Always-on Jarvis (Phase 4 step 3):  python -m jarvis --listen

No keys: sir says "Hey Jarvis, <question>" and Jarvis answers out loud, through the same answer(),
tools, voice confirmation and session log as the text chat and push-to-talk (`--voice`).

The flow, again and again:
  1. listen    ONE microphone stream stays open for the whole session (LiveMicrophone: closing a stream
               can deadlock in CoreAudio, see microphone.py). Every 80 ms block goes to the two-stage wake
               word (wakeword.VerifiedWakeWord: model with threshold 0.1, then the STT must hear "jarvis").
  2. record    from 2 s before the wake word candidate (so no word is lost while the STT checked it)
               until sir stops talking (endpoint.EndOfSpeech: Silero VAD, 0.6 s of silence; patience
               when the text so far sounds unfinished, or is only "Hey Jarvis"). The transcript of the
               last patience check is reused as the question when it covers the whole recording.
  3. answer    "Hey Jarvis" is cut off the text; nothing left -> "Yes, sir?" and one more recording.
               Then chat_loop.answer() with a Speaker. A voice confirmation ("Shall I quit Notes, sir?")
               is answered by voice too: the recording ends by itself (VAD), no Enter.
  4. pause     while Jarvis speaks the mic keeps running, but everything it heard during his answer,
               plus resume_delay_s after it, is thrown away: otherwise he wakes himself (step 1:
               "...for your Jarvis project" woke him once in 15 minutes of his own voice).

  5. tidy      after an answer: make room in the conversation and let Ollama read the new prompt in the
               background, so sir does not wait for that at his next question (idle.py).
  6. warn      a helper is down and does not restart: he says so by himself, only while listening (watch.py).

Control+C: while listening = quit; while recording = cancel that recording; while Jarvis answers =
stop the answer (silence first). Run it in Terminal.app (Microphone permission). Settings: config.toml
[voice.listen]. Frozen anyway? From a second window:  sample <pid> 5 -file logs/hang_sample.txt
"""

import os
import re
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from jarvis.brain import create_brain
from jarvis.core import live
from jarvis.core.chat_loop import DIM, RESET, answer, create_conversation, start_brain
from jarvis.core.config import load_config
from jarvis.core.idle import IdleTidy
from jarvis.core.session_log import SessionLog
from jarvis.core.voice_loop import MIC_HINT, enable_hang_dump, keep_awake, say
from jarvis.core.watch import Watch
from jarvis.tools.registry import registry
from jarvis.voice.confirm import confirmation_question, parse_confirmation
from jarvis.voice.endpoint import EndOfSpeech, SileroVAD, unfinished_text
from jarvis.voice.microphone import LiveMicrophone
from jarvis.voice.speaker import Speaker
from jarvis.voice.stt import SAMPLE_RATE, create_stt
from jarvis.voice.tts import create_tts
from jarvis.voice.wakeword import VerifiedWakeWord, WakeWordDetector

DEFAULTS = {
    "wake_threshold": 0.1,      # stage 1 (step 1 benchmark)
    "preroll_s": 2.0,           # audio kept from before the wake word candidate (bench_preroll.py)
    "silence_s": 0.6,           # end of speech (step 2 benchmark)
    "patience_silence_s": 1.6,  # ... when the text so far sounds unfinished
    "max_question_s": 12.0,     # one question at most this long (pre-roll included)
    "follow_up_s": 6.0,         # after "Yes, sir?": wait this long for the question
    "confirm_max_s": 6.0,       # voice confirmation: wait this long for yes/no
    "resume_delay_s": 0.3,      # after Jarvis spoke: also drop this much audio (his echo in the room)
    "greeting": "At your service, sir.",
    "follow_up": "Yes, sir?",
    "keep_display_on": True,
}

VAD_PREROLL_S = 1.0     # only this last part of the pre-roll counts for the end of speech: a word sir said BEFORE
                        # "Hey Jarvis" plus a pause must not end the recording at once

# "Hey Jarvis," at the start of a transcript (also as the STT writes it: "The Jarvis", "May Jarvis", ...)
WAKE_PHRASE = re.compile(r"^\W*(?:(?:hey|hi|hello|okay|ok|yo|the|may|a|hay)\W+)?jarvis\b[\W_]*", re.IGNORECASE)


def strip_wake_phrase(text: str) -> str:
    """'Hey Jarvis, hey Jarvis, what time is it?' -> 'What time is it?'; only 'Hey Jarvis.' -> ''."""
    rest = text.strip()
    for _ in range(3):                        # "Hey Jarvis, hey Jarvis, ..." happens
        cut = WAKE_PHRASE.sub("", rest, count=1)
        if cut == rest:
            break
        rest = cut.strip()
    rest = rest.lstrip(" ,.;:-").rstrip()
    return rest[:1].upper() + rest[1:] if rest else ""


def dim(text: str) -> None:
    print(f"{DIM}{text}{RESET}", flush=True)


@dataclass
class Heard:
    """One recording that ended by itself."""

    text: str                       # transcript ("" = nothing said)
    audio_s: float                  # length of the recording (pre-roll included)
    stt_s: float                    # STT time after the stop (0 when the patience check's text was reused)
    reason: str                     # EndOfSpeech reason, or "nothing said"
    stopped_at: float               # time.perf_counter() at the stop: start of the answer latency
    end_delay_s: float | None       # stop - end of the last VAD speech frame
    checks: int = 0
    waited: int = 0
    reused: bool = False
    extra: dict = field(default_factory=dict)


class ListenSession:
    """Everything the always-on loop needs; mic, wake, stt and the VAD can be fakes in the unit tests."""

    def __init__(self, mic, wake, stt, vad, settings: dict, log, name: str = "Jarvis"):
        self.mic, self.wake, self.stt, self.vad = mic, wake, stt, vad
        self.settings = {**DEFAULTS, **(settings or {})}
        self.log, self.name = log, name

    # ------------------------------------------------------------ 1. listen
    def wait_for_wake(self, speak_up=None):
        """Read the mic until the wake word is accepted. Returns (verdict, preroll audio).
        speak_up() -> True when Jarvis just said something by himself: then forget what the mic heard of that."""
        self.wake.reset()
        offset = self.mic.time_s                    # the wake word's stream time 0 = this mic time
        while True:
            if speak_up is not None and speak_up():
                self.resume()
                self.wake.reset()
                offset = self.mic.time_s
            block = self.mic.read(0.5)
            if block is None:
                continue
            for verdict in self.wake.feed(block):
                if not verdict.accepted:
                    self.log.log("event", "wake rejected", heard=verdict.text, probability=verdict.probability,
                                 stt_s=verdict.stt_s)
                    continue
                self.log.log("event", "wake", heard=verdict.text, probability=verdict.probability,
                             stt_s=verdict.stt_s)
                start = offset + verdict.at_s - self.settings["preroll_s"]
                return verdict, self.mic.history(max(0.0, self.mic.time_s - start))

    # ------------------------------------------------------------ 2. record
    def record(self, preroll, max_s: float, patience: bool, wake_phrase: bool, question: bool = True) -> Heard:
        """Record (pre-roll + new blocks) until EndOfSpeech says done; transcribe. question=False: a yes/no."""
        cache = {}
        preroll = np.asarray(preroll, dtype=np.float32).reshape(-1)
        split = max(0, len(preroll) - int(VAD_PREROLL_S * SAMPLE_RATE))
        lead, preroll = preroll[:split], preroll[split:]        # lead: for the STT only

        def is_unfinished(audio) -> bool:
            audio = np.concatenate([lead, audio])
            text = self.stt.transcribe(audio, question=question).text
            cache["text"], cache["samples"] = text, len(audio)
            return unfinished_text(text) or (wake_phrase and strip_wake_phrase(text) == "")

        eos = EndOfSpeech(self.vad, silence_s=self.settings["silence_s"], max_s=max_s,
                          patient_silence_s=self.settings["patience_silence_s"],
                          is_unfinished=is_unfinished if patience else None)
        parts = []
        decision = eos.feed(preroll) if len(preroll) else eos.decision
        parts.append(preroll)
        while decision.state != "done":
            block = self.mic.read(0.5)
            if block is None:
                continue
            parts.append(block)
            decision = eos.feed(block)
        stopped_at = time.perf_counter()
        audio = np.concatenate([lead, np.concatenate(parts)[:int(round(decision.done_at_s * SAMPLE_RATE))]])
        delay = (round(decision.done_at_s - decision.last_speech_s, 3)
                 if decision.last_speech_s is not None else None)
        common = dict(audio_s=round(len(audio) / SAMPLE_RATE, 2), stopped_at=stopped_at, end_delay_s=delay,
                      checks=decision.checks, waited=decision.waited)
        if decision.speech_start_s is None:
            return Heard("", stt_s=0.0, reason="nothing said", **common)
        if cache.get("samples") == len(audio):      # the last check already transcribed exactly this
            return Heard(cache["text"].strip(), stt_s=0.0, reason=decision.reason, reused=True, **common)
        start = time.perf_counter()
        text = self.stt.transcribe(audio, question=question).text.strip()
        return Heard(text, stt_s=round(time.perf_counter() - start, 3), reason=decision.reason, **common)

    def fields(self, heard: Heard) -> dict:
        """The log fields of a recording."""
        return {"source": "listen", "stt_s": heard.stt_s, "audio_s": heard.audio_s, "end": heard.reason,
                "end_delay_s": heard.end_delay_s, "checks": heard.checks, "waited": heard.waited,
                "reused_check": heard.reused}

    def resume(self) -> None:
        """Jarvis has finished speaking: forget what the mic heard meanwhile, and his echo."""
        self.mic.discard(self.settings["resume_delay_s"])


class ListenConfirmation:
    """
    chat_loop.answer()'s confirm(tool, args) -> bool for always-on: Jarvis finishes what he was saying,
    asks the fixed question, then the answer is recorded until sir stops (VAD) or confirm_max_s.
    Only a clear yes runs the tool (confirm.py); silence, doubt, an error = NO. Logged as "confirmation".
    """

    def __init__(self, session: ListenSession, speaker, tts, say_fn=say):
        self.session, self.speaker, self.tts, self.say = session, speaker, tts, say_fn
        self.asked = 0

    def __call__(self, tool, args: dict) -> bool:
        self.asked += 1
        s = self.session
        self.speaker.drain()                       # "Let me check." fully played before listening
        question = confirmation_question(tool.name, args)
        print(f"{s.name}: {question}")
        try:
            self.say(self.tts, question)
        except KeyboardInterrupt:
            raise
        except Exception as error:                 # on screen anyway: still listen
            print(f"  Speech error: {error}")
        s.resume()
        print("  listening for yes/no...", flush=True)
        live.tell("hearing", confirm=True)
        heard = s.record(np.zeros(0, dtype=np.float32), max_s=s.settings["confirm_max_s"],
                         patience=False, wake_phrase=False, question=False)
        if not heard.text:
            decision, reason = "unclear", heard.reason
        else:
            parsed = parse_confirmation(heard.text)
            decision, reason = parsed.decision, parsed.reason
        live.tell("thinking")
        dim(f'  [confirm] heard "{heard.text}" -> {decision} ({reason})')
        s.log.log("event", "confirmation", tool=tool.name, arguments=args, heard=heard.text, decision=decision,
                  reason=reason, audio_s=heard.audio_s, stt_s=heard.stt_s)
        return decision == "yes"


def listen_loop(session: ListenSession, brain, conversation, tts, speaker_factory=Speaker, say_fn=say,
                tools=registry, max_turns: int | None = None, tidy=None, watch=None) -> None:
    """Wake word -> question -> spoken answer, until Control+C while listening (or max_turns, for tests)."""
    s, turns = session, 0

    def speak_up() -> bool:
        text = watch.next() if watch is not None else None
        if text is None:
            return False
        print(f"{s.name}: {text}")
        s.log.log("event", "notice", notice=text)
        live.tell("notice")
        try:
            say_fn(tts, text)
        except Exception as error:                      # on the screen anyway: keep listening
            print(f"  Speech error: {error}")
        live.tell("ready")
        return True

    while max_turns is None or turns < max_turns:
        print(f"{DIM}  listening for 'Hey {s.name}'... (Control+C = quit){RESET}", flush=True)
        try:
            verdict, preroll = s.wait_for_wake(speak_up)
        except KeyboardInterrupt:
            print()
            return
        live.tell("hearing")
        dim(f'  [wake] "{verdict.text}" (p {verdict.probability:.2f}, check {verdict.stt_s:.2f} s)')
        try:
            heard = s.record(preroll, max_s=s.settings["max_question_s"], patience=True, wake_phrase=True)
            question = strip_wake_phrase(heard.text)
            if not question:                            # only "Hey Jarvis": ask what he wants
                print(f"{s.name}: {s.settings['follow_up']}")
                say_fn(tts, s.settings["follow_up"])
                s.resume()
                live.tell("hearing")
                heard = s.record(np.zeros(0, dtype=np.float32), max_s=s.settings["follow_up_s"],
                                 patience=True, wake_phrase=False)
                question = strip_wake_phrase(heard.text)
        except KeyboardInterrupt:
            print()
            dim("  [recording cancelled]")
            s.log.log("event", "recording cancelled")
            live.tell("ready")
            s.resume()
            continue
        turns += 1
        if not question:
            dim(f"  [listen] nothing heard ({heard.reason})")
            s.log.log("event", "recording ignored", reason=heard.reason, audio_s=heard.audio_s)
            live.tell("ready")
            continue

        print(f"You (voice): {question}")
        conversation.add_user(question)
        fields = s.fields(heard)
        s.log.log("user", question, heard=heard.text, **fields)
        live.tell("question", text=question)
        speaker = speaker_factory(tts)
        confirm = ListenConfirmation(s, speaker, tts, say_fn)
        speech = answer(brain, conversation, tools, s.name, s.log, speaker=speaker, heard_at=heard.stopped_at,
                        confirm=confirm)
        s.resume()                                      # never listen to his own answer
        if tidy is not None:
            dropped = tidy.after_turn()
            if dropped is not None:
                s.log.log("event", "idle tidy", dropped_turns=dropped, tokens=conversation.total_tokens())
        parts = [f"end of speech {heard.end_delay_s:.2f} s after the last speech ({heard.reason}"
                 + (f", waited {heard.waited}x" if heard.waited else "") + ")"
                 if heard.end_delay_s is not None else f"end: {heard.reason}"]
        parts.append("stt reused" if heard.reused else f"stt {heard.stt_s:.2f} s")
        if speech and speech.get("release_to_audio_s") is not None:
            parts.append(f"stop -> first audio {speech['release_to_audio_s']:.2f} s"
                         + (" (includes the confirmation)" if confirm.asked else ""))
        dim("  [listen] " + ", ".join(parts))
        print()


def main() -> None:
    live.start("listen")
    enable_hang_dump()
    config = load_config()
    name = config["jarvis"]["name"]
    settings = {**DEFAULTS, **config.get("voice", {}).get("listen", {})}
    brain = create_brain(config)
    conversation = create_conversation(config)
    timings = {}

    print(f"Starting {name} in always-on mode ({brain.name}, {len(registry.names)} tools)...")
    begin = start = time.perf_counter()
    if not start_brain(brain, conversation, registry):
        return
    timings["brain_s"] = time.perf_counter() - start
    try:
        start = time.perf_counter()
        stt = create_stt(config)
        stt.warm_up()
        timings["stt_s"] = time.perf_counter() - start
        start = time.perf_counter()
        tts = create_tts(config)
        tts.warm_up()
        timings["tts_s"] = time.perf_counter() - start
        start = time.perf_counter()
        wake = VerifiedWakeWord(WakeWordDetector(threshold=settings["wake_threshold"]), stt)
        vad = SileroVAD()
        timings["wake_s"] = time.perf_counter() - start
    except KeyboardInterrupt:
        print()
        return
    except Exception as error:
        print(f"Voice error during start-up: {error}")
        return

    mic = LiveMicrophone(SAMPLE_RATE)
    try:
        mic.start()
    except Exception as error:
        print(f"Can't open the microphone ({error}).\n{MIC_HINT}")
        return
    awake = keep_awake(settings["keep_display_on"])
    log = SessionLog()
    session = ListenSession(mic, wake, stt, vad, settings, log, name)
    closed_ok = True
    try:
        print(f"{name}: {settings['greeting']}")
        try:
            say(tts, settings["greeting"])
        except KeyboardInterrupt:
            print()
            return
        except Exception as error:
            print(f"  Can't play audio ({error}). Check System Settings > Sound > Output.")
            return
        session.resume()
        timings["total_s"] = time.perf_counter() - begin
        timings = {key: round(value, 2) for key, value in timings.items()}
        log.log("system", conversation.messages[0]["content"], brain=brain.name, tools=registry.names,
                mode="listen", stt=stt.name, tts=tts.name, wake=wake.detector.name, startup=timings,
                settings=settings)
        live.tell("ready")
        print(f"{name} is ready in {timings['total_s']:.1f} s (brain {timings['brain_s']:.1f}, "
              f"STT {timings['stt_s']:.1f}, TTS {timings['tts_s']:.1f}, wake word {timings['wake_s']:.1f}). "
              f"Say 'Hey {name}'.  (log: logs/{log.path.name})\n")
        listen_loop(session, brain, conversation, tts, tidy=IdleTidy(brain, registry, conversation),
                    watch=Watch().start())
        log.log("event", "session end")
        print(f"{name}: Goodbye, sir.")
        try:
            say(tts, "Goodbye, sir.")
        except BaseException:
            pass                                       # quitting anyway: never hang on the goodbye
    finally:
        closed_ok = mic.close()
        if awake is not None:
            awake.terminate()
    if not closed_ok:
        print("  The microphone did not close within 5 s (the known PortAudio/CoreAudio deadlock); "
              "quitting anyway.")
        sys.stdout.flush()
        os._exit(0)

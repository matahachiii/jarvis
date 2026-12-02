"""
Voice Jarvis (Phase 3 step 4): push-to-talk in the terminal.

    python -m jarvis --voice

Enter = start speaking, Enter = stop. Jarvis prints AND speaks his answer, through the same
agent loop, tools, confirmation and session log as the text chat (chat_loop.answer() with a Speaker).
A terminal cannot see a key being RELEASED, so real hold-to-talk needs the Input Monitoring
permission: later. Typing at the prompt also works: /commands as in the text chat, any other
text = a typed question with a spoken answer.

Recordings that are too short or silent never reach the brain (check_recording(), limits in
config.toml [voice.ptt]); an empty transcript is ignored too.
Control+C: while recording = cancel that recording; while Jarvis answers = stop the answer
(silence first); at the prompt = quit. Confirmations are still typed y/N (voice: step 5).
The Mac is kept awake with caffeinate while voice Jarvis runs: in step 3.5 an answer took 6.4 s
instead of 0.8 s when the screen went black.

Run it in Terminal.app (the Microphone permission is granted to Terminal).
"""

import os
import shutil
import subprocess
import sys
import time

from jarvis.brain import create_brain
from jarvis.core.chat_loop import DIM, RESET, answer, create_conversation, handle_command, start_brain
from jarvis.core.config import load_config
from jarvis.core.session_log import SessionLog
from jarvis.tools.registry import registry
from jarvis.voice.microphone import Microphone, loudness_db
from jarvis.voice.speaker import Speaker
from jarvis.voice.stt import SAMPLE_RATE, create_stt
from jarvis.voice.tts import create_tts

MIC_HINT = ("Check System Settings > Sound > Input (AirPods or an iPhone selected?) and the "
            "Microphone permission for Terminal.")
PROMPT = "[Enter] speak, or type: "


def dim(text: str) -> None:
    print(f"{DIM}{text}{RESET}", flush=True)


def check_recording(audio, sample_rate: int, min_audio_s: float, min_level_db: float):
    """
    The push-to-talk gate. Returns (reason, audio_s, level_db); reason is None if the recording
    may go to the STT, else why it is ignored ("too short" or "nothing heard").
    Limits measured in step 4.1: empty recordings -54 to -36 dB, live speech -38 to -30 dB, so the
    level gate only catches real silence (muted mic, Enter pressed twice); the STT decides the rest.
    """
    audio_s = len(audio) / sample_rate
    level_db = loudness_db(audio, sample_rate)
    if audio_s < min_audio_s:
        return "too short", audio_s, level_db
    if level_db < min_level_db:
        return "nothing heard", audio_s, level_db
    return None, audio_s, level_db


def flush_typed_input() -> None:
    """Forget keys pressed while Jarvis was busy: an Enter typed during an answer would start a recording."""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass   # not a real terminal (tests, pipes): nothing to forget


def keep_awake(display_on: bool):
    """
    Start caffeinate for as long as THIS Python process lives (-w <pid>): -i = no idle sleep,
    -d = the display stays on too (the combination that worked in step 3.5). None if not on macOS.
    """
    if shutil.which("caffeinate") is None:
        return None
    flags = "-di" if display_on else "-i"
    return subprocess.Popen(["caffeinate", flags, "-w", str(os.getpid())])


def say(tts, text: str) -> dict:
    """Speak a fixed sentence (greeting, goodbye) without the brain; waits until it has been played."""
    speaker = Speaker(tts)
    try:
        speaker.feed(text + " ")
        return speaker.finish()
    except BaseException:
        speaker.stop()
        raise


def listen(mic: Microphone, stt, settings: dict, log: SessionLog):
    """
    Record one question (Enter = stop) and transcribe it.
    Returns (text, released_at, log fields), or None when there is nothing to answer.
    """
    try:
        mic.start()
    except Exception as error:
        print(f"  Can't open the microphone ({error}).\n  {MIC_HINT}")
        log.log("event", f"microphone error: {error}")
        return None
    try:
        input("  listening... [Enter] stop ")
    except (KeyboardInterrupt, EOFError):
        mic.stop()
        print()
        dim("  [recording cancelled]")
        return None
    audio = mic.stop()
    released_at = time.perf_counter()        # the "key release": start of the latency we care about

    reason, audio_s, level_db = check_recording(audio, mic.sample_rate, settings.get("min_audio_s", 0.4),
                                                settings.get("min_level_db", -45.0))
    if reason:
        dim(f"  [voice] ignored: {reason} ({audio_s:.2f} s, {level_db:.0f} dB)")
        log.log("event", "recording ignored", reason=reason, audio_s=round(audio_s, 2), level_db=round(level_db, 1))
        return None
    try:
        result = stt.transcribe(audio)
    except KeyboardInterrupt:
        print()
        dim("  [recording cancelled]")
        return None
    except Exception as error:
        print(f"  Speech recognition error: {error}")
        log.log("event", f"stt error: {error}")
        return None
    stt_s = result.stats["stt_s"]
    if not result.text:
        dim(f"  [voice] ignored: nothing heard by the STT ({audio_s:.2f} s, {level_db:.0f} dB, STT {stt_s:.2f} s)")
        log.log("event", "recording ignored", reason="empty transcript", audio_s=round(audio_s, 2),
                level_db=round(level_db, 1), stt_s=round(stt_s, 3))
        return None
    fields = {"source": "voice", "stt_s": round(stt_s, 3), "audio_s": round(audio_s, 2),
              "level_db": round(level_db, 1)}
    return result.text, released_at, fields


def voice_summary(fields: dict, speech: dict | None) -> str | None:
    """The dimmed info line after a spoken answer, e.g. '[voice] stt 0.34 s, release -> first audio 1.47 s'."""
    if not speech:
        return None
    parts = []
    if "stt_s" in fields:
        parts.append(f"stt {fields['stt_s']:.2f} s")
    release = speech.get("release_to_audio_s")
    if release is not None:
        label = "release" if fields.get("source") == "voice" else "enter"
        parts.append(f"{label} -> first audio {release:.2f} s")
    return "  [voice] " + ", ".join(parts) if parts else None


def main() -> None:
    config = load_config()
    name = config["jarvis"]["name"]
    settings = config.get("voice", {}).get("ptt", {})
    greeting = settings.get("greeting", "At your service, sir.")
    brain = create_brain(config)
    conversation = create_conversation(config)
    timings = {}

    print(f"Starting {name} in voice mode ({brain.name}, {len(registry.names)} tools)...")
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
        tts.warm_up()                               # on the TTS engine thread (see tts.py)
        timings["tts_s"] = time.perf_counter() - start
    except KeyboardInterrupt:
        print()
        return
    except Exception as error:
        print(f"Voice error during start-up: {error}")
        return

    awake = keep_awake(settings.get("keep_display_on", True))
    log = SessionLog()
    try:
        print(f"{name}: {greeting}")
        start = time.perf_counter()
        try:
            say(tts, greeting)                      # also the first audio stream of the session
        except KeyboardInterrupt:
            print()
            return
        except Exception as error:
            print(f"  Can't play audio ({error}). Check System Settings > Sound > Output.")
            return
        timings["audio_s"] = time.perf_counter() - start
        timings["total_s"] = time.perf_counter() - begin
        timings = {key: round(value, 2) for key, value in timings.items()}
        log.log("system", conversation.messages[0]["content"], brain=brain.name, tools=registry.names,
                mode="voice", stt=stt.name, tts=tts.name, startup=timings)
        print(f"{name} is ready in {timings['total_s']:.1f} s (brain {timings['brain_s']:.1f}, "
              f"STT {timings['stt_s']:.1f}, TTS {timings['tts_s']:.1f}, audio {timings['audio_s']:.1f}). "
              f"Enter = speak, /help = commands.  (log: logs/{log.path.name})\n")
        conversation_loop(brain, conversation, stt, tts, name, settings, log)
        log.log("event", "session end")
        print(f"{name}: Goodbye, sir.")
        try:
            say(tts, "Goodbye, sir.")
        except BaseException:
            pass                                    # quitting anyway: never hang on the goodbye
    finally:
        if awake is not None:
            awake.terminate()


def conversation_loop(brain, conversation, stt, tts, name: str, settings: dict, log: SessionLog) -> None:
    """Prompt -> (record + transcribe | typed text | /command) -> spoken answer, until sir quits."""
    mic = Microphone(SAMPLE_RATE)
    while True:
        flush_typed_input()
        try:
            typed = input(PROMPT).strip()
        except (KeyboardInterrupt, EOFError):
            print()                                 # Control+C / Control+D at the prompt: quit
            return

        if typed.startswith("/"):
            if not handle_command(typed, brain, conversation, registry, log):
                return
            continue
        if typed:
            user_text, heard_at, fields = typed, time.perf_counter(), {"source": "typed"}
        else:
            heard = listen(mic, stt, settings, log)
            if heard is None:
                print()
                continue
            user_text, heard_at, fields = heard
            print(f"You (voice): {user_text}")

        conversation.add_user(user_text)
        log.log("user", user_text, **fields)
        speech = answer(brain, conversation, registry, name, log, speaker=Speaker(tts), heard_at=heard_at)
        summary = voice_summary(fields, speech)
        if summary:
            dim(summary)
        print()                                     # blank line between turns

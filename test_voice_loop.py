"""
Unit tests for Phase 3 steps 4 and 5: the push-to-talk loop (jarvis/core/voice_loop.py), the shared
answer() in jarvis/core/chat_loop.py with and without a Speaker, `python -m jarvis --voice`, and the
voice confirmation (VoiceConfirmation: a "no" or unclear answer must never run the tool).

No LLM, no microphone, no sound: FakeBrain from test_agent, a FakeSpeaker, a FakeLog.

Run:  python -m unittest test_voice_loop
"""

import contextlib
import io
import unittest
from unittest import mock

import numpy as np

from jarvis import __main__ as entry
from jarvis.core import chat_loop, voice_loop
from jarvis.core.agent import DECLINED_MESSAGE
from jarvis.core.conversation import Conversation
from test_agent import INTERRUPT, FakeBrain, call, make_registry

RATE = 16_000


class FakeLog:
    """Records log lines instead of writing a file."""

    def __init__(self):
        self.lines = []

    def log(self, role, text, **extra):
        self.lines.append({"role": role, "text": text, **extra})

    def roles(self):
        return [(line["role"], line["text"]) for line in self.lines]


class FakeSpeaker:
    """Records what it was fed. finish_error / feed_error simulate Control+C, a TTS error, a broken stream."""

    def __init__(self, first_audio_s=0.5, finish_error=None, feed_error=None, events=None):
        self.fed = []
        self.finished = False
        self.stopped = False
        self.first_audio_s = first_audio_s
        self.finish_error = finish_error
        self.feed_error = feed_error
        self.events = events if events is not None else []

    def feed(self, chunk):
        if self.feed_error:
            raise self.feed_error
        self.fed.append(chunk)

    def finish(self):
        self.finished = True
        if self.finish_error:
            raise self.finish_error
        return self.stats

    def stop(self):
        self.stopped = True
        self.events.append("speaker.stop")

    def drain(self):
        self.events.append("speaker.drain")

    @property
    def stats(self):
        return {"first_audio_s": self.first_audio_s, "stopped": self.stopped, "sentences": 1}


def new_conversation(text="What time is it?"):
    conversation = Conversation("You are Jarvis.")
    conversation.add_user(text)
    return conversation


def run_answer(script, speaker=None, heard_at=None, conversation=None, confirm_yes=False):
    """answer() with a FakeBrain; returns (result, log, conversation, printed text)."""
    brain = FakeBrain(script)
    registry, _executed = make_registry()
    log = FakeLog()
    conversation = conversation or new_conversation()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed), \
            mock.patch.object(chat_loop, "ask_confirmation", return_value=confirm_yes):
        result = chat_loop.answer(brain, conversation, registry, "Jarvis", log, speaker=speaker, heard_at=heard_at)
    return result, log, conversation, printed.getvalue()


def sine(seconds, amplitude):
    t = np.arange(int(RATE * seconds)) / RATE
    return (amplitude * np.sin(2 * np.pi * 300 * t)).astype(np.float32)


class TestGate(unittest.TestCase):
    def test_too_short(self):
        reason, audio_s, _ = voice_loop.check_recording(sine(0.3, 0.1), RATE, 0.4, -45)
        self.assertEqual(reason, "too short")
        self.assertAlmostEqual(audio_s, 0.3, places=2)

    def test_silence(self):
        reason, _, level = voice_loop.check_recording(sine(1.0, 0.001), RATE, 0.4, -45)   # about -63 dB
        self.assertEqual(reason, "nothing heard")
        self.assertLess(level, -45)

    def test_quiet_speech_passes(self):
        # the quietest live "Yes." of step 4.1 was -37.7 dB: it must reach the STT
        reason, _, level = voice_loop.check_recording(sine(1.0, 0.0184), RATE, 0.4, -45)   # about -37.7 dB
        self.assertIsNone(reason)
        self.assertAlmostEqual(level, -37.7, delta=0.3)

    def test_empty_audio(self):
        reason, audio_s, _ = voice_loop.check_recording(np.zeros(0, dtype=np.float32), RATE, 0.4, -45)
        self.assertEqual(reason, "too short")
        self.assertEqual(audio_s, 0)


class TestAnswerTextMode(unittest.TestCase):
    def test_text_mode_unchanged(self):
        result, log, conversation, printed = run_answer([("It is late, sir.", [])])
        self.assertIsNone(result)                                     # no speech stats in text mode
        self.assertIn("Jarvis: It is late, sir.", printed)
        self.assertEqual(log.roles(), [("assistant", "It is late, sir.")])
        self.assertNotIn("speech", log.lines[0])
        self.assertEqual(conversation.history[-1]["content"], "It is late, sir.")

    def test_text_mode_interrupt_undoes_the_turn(self):
        _, log, conversation, printed = run_answer([INTERRUPT])
        self.assertIn("[interrupted]", printed)
        self.assertEqual(log.roles(), [("event", "answer interrupted")])
        self.assertEqual(conversation.history, [])


class TestAnswerVoiceMode(unittest.TestCase):
    def test_spoken_and_printed(self):
        speaker = FakeSpeaker()
        result, log, _, printed = run_answer([("Certainly, sir. It is late.", [])], speaker=speaker, heard_at=0.0)
        self.assertEqual("".join(speaker.fed).strip(), "Certainly, sir. It is late.")
        self.assertIn("Jarvis: Certainly, sir. It is late.", printed)
        self.assertTrue(speaker.finished)
        self.assertFalse(speaker.stopped)
        self.assertEqual(log.lines[-1]["role"], "assistant")
        self.assertIn("speech", log.lines[-1])
        self.assertIs(result, log.lines[-1]["speech"])

    def test_release_to_audio(self):
        speaker = FakeSpeaker(first_audio_s=0.5)
        with mock.patch.object(chat_loop.time, "perf_counter", return_value=101.0):
            result, _, _, _ = run_answer([("Certainly, sir.", [])], speaker=speaker, heard_at=100.0)
        # released at 100.0, first text at 101.0, first audio 0.5 s after the first text
        self.assertAlmostEqual(result["release_to_audio_s"], 1.5)

    def test_no_release_time_without_heard_at(self):
        result, _, _, _ = run_answer([("Certainly, sir.", [])], speaker=FakeSpeaker())
        self.assertIsNone(result["release_to_audio_s"])

    def test_tool_turn_speaks_only_text(self):
        speaker = FakeSpeaker()
        _, log, _, _ = run_answer([("", [call("get_time")]), ("It is 22:40, sir.", [])], speaker=speaker)
        self.assertEqual("".join(speaker.fed).strip(), "It is 22:40, sir.")
        self.assertEqual([role for role, _ in log.roles()], ["tool", "assistant"])

    def test_declined_message_is_spoken(self):
        speaker = FakeSpeaker()
        run_answer([("", [call("quit_app", app_name="Notes")])], speaker=speaker)
        self.assertIn(DECLINED_MESSAGE, "".join(speaker.fed))

    def test_interrupt_while_writing_stops_speech_first(self):
        events = []
        speaker = FakeSpeaker(events=events)
        conversation = new_conversation()
        original_undo = conversation.undo_last_user
        conversation.undo_last_user = lambda: (events.append("undo"), original_undo())
        result, log, conversation, _ = run_answer([INTERRUPT], speaker=speaker, conversation=conversation)
        self.assertIsNone(result)
        self.assertEqual(events, ["speaker.stop", "undo"])           # silence FIRST, then the undo
        self.assertEqual(conversation.history, [])
        self.assertEqual(log.roles(), [("event", "answer interrupted")])

    def test_brain_error_stops_speech(self):
        speaker = FakeSpeaker()
        brain = FakeBrain([])                                          # empty script -> IndexError = "brain error"
        registry, _ = make_registry()
        log = FakeLog()
        with contextlib.redirect_stdout(io.StringIO()):
            result = chat_loop.answer(brain, new_conversation(), registry, "Jarvis", log, speaker=speaker)
        self.assertIsNone(result)
        self.assertTrue(speaker.stopped)
        self.assertTrue(log.lines[-1]["text"].startswith("brain error"))

    def test_interrupt_while_speaking_keeps_the_turn(self):
        # Decision A (step 4): the model was done and the text is on screen -> stop talking, keep the turn
        speaker = FakeSpeaker(finish_error=KeyboardInterrupt())
        result, log, conversation, printed = run_answer([("Certainly, sir.", [])], speaker=speaker)
        self.assertTrue(speaker.stopped)
        self.assertIn("[speech stopped]", printed)
        self.assertEqual(conversation.history[-1]["content"], "Certainly, sir.")
        self.assertEqual(log.roles(), [("assistant", "Certainly, sir."), ("event", "speech interrupted")])
        self.assertIsNotNone(result)

    def test_tts_error_keeps_the_turn(self):
        speaker = FakeSpeaker(finish_error=RuntimeError("TTS failed: boom"))
        _, log, conversation, printed = run_answer([("Certainly, sir.", [])], speaker=speaker)
        self.assertIn("Speech error", printed)
        self.assertEqual(conversation.history[-1]["content"], "Certainly, sir.")
        self.assertEqual(log.lines[-1]["text"], "speech error: TTS failed: boom")

    def test_broken_audio_output_keeps_the_text_going(self):
        speaker = FakeSpeaker(feed_error=OSError("Error opening OutputStream"))
        _, log, conversation, printed = run_answer([("Certainly, sir. It is late.", [])], speaker=speaker)
        self.assertIn("Jarvis: Certainly, sir. It is late.", printed)  # every word still printed
        self.assertTrue(speaker.stopped)
        self.assertFalse(speaker.finished)
        self.assertEqual(conversation.history[-1]["content"], "Certainly, sir. It is late.")
        self.assertEqual(log.roles()[-1], ("event", "speech error: Error opening OutputStream"))


class TestCommands(unittest.TestCase):
    def run_command(self, text):
        log, conversation = FakeLog(), new_conversation()
        registry, _ = make_registry()
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            keep_going = chat_loop.handle_command(text, FakeBrain([]), conversation, registry, log)
        return keep_going, log, conversation, printed.getvalue()

    def test_exit_and_quit(self):
        self.assertFalse(self.run_command("/exit")[0])
        self.assertFalse(self.run_command("/QUIT")[0])

    def test_reset(self):
        keep_going, log, conversation, printed = self.run_command("/reset")
        self.assertTrue(keep_going)
        self.assertEqual(conversation.history, [])
        self.assertEqual(log.roles(), [("event", "reset")])
        self.assertIn("Conversation cleared.", printed)

    def test_unknown(self):
        keep_going, _, _, printed = self.run_command("/dance")
        self.assertTrue(keep_going)
        self.assertIn("Unknown command: /dance", printed)


class FakeSTT:
    def __init__(self, text="What time is it?"):
        self.text = text
        self.calls = 0

    def transcribe(self, audio, question=False):
        self.calls += 1
        self.question = question
        return mock.Mock(text=self.text, stats={"stt_s": 0.3, "audio_s": len(audio) / RATE})


class FakeMic:
    sample_rate = RATE

    def __init__(self, audio=None, start_error=None, events=None):
        self.audio = audio if audio is not None else sine(1.5, 0.1)
        self.start_error = start_error
        self.events = events if events is not None else []

    def start(self):
        if self.start_error:
            raise self.start_error
        self.events.append("mic.start")

    def stop(self):
        self.events.append("mic.stop")
        return self.audio


class TestListen(unittest.TestCase):
    SETTINGS = {"min_audio_s": 0.4, "min_level_db": -45.0}

    def listen(self, mic, stt, key=""):
        log = FakeLog()
        side_effect = key if isinstance(key, BaseException) else None
        with contextlib.redirect_stdout(io.StringIO()) as printed, \
                mock.patch("builtins.input", return_value=key, side_effect=side_effect):
            heard = voice_loop.listen(mic, stt, self.SETTINGS, log)
        return heard, log, printed.getvalue()

    def test_speech_is_transcribed(self):
        stt = FakeSTT()
        heard, log, _ = self.listen(FakeMic(), stt)
        text, released_at, fields = heard
        self.assertEqual(text, "What time is it?")
        self.assertTrue(stt.question)                            # with sir's word list
        self.assertEqual(fields["source"], "voice")
        self.assertEqual(set(fields), {"source", "stt_s", "audio_s", "level_db"})
        self.assertEqual(log.lines, [])

    def test_silence_never_reaches_the_stt(self):
        stt = FakeSTT()
        heard, log, printed = self.listen(FakeMic(sine(1.5, 0.001)), stt)
        self.assertIsNone(heard)
        self.assertEqual(stt.calls, 0)
        self.assertEqual(log.lines[0]["reason"], "nothing heard")
        self.assertIn("ignored: nothing heard", printed)

    def test_too_short_never_reaches_the_stt(self):
        stt = FakeSTT()
        heard, log, _ = self.listen(FakeMic(sine(0.2, 0.1)), stt)
        self.assertIsNone(heard)
        self.assertEqual(stt.calls, 0)
        self.assertEqual(log.lines[0]["reason"], "too short")

    def test_empty_transcript_is_ignored(self):
        heard, log, _ = self.listen(FakeMic(), FakeSTT(text=""))
        self.assertIsNone(heard)
        self.assertEqual(log.lines[0]["reason"], "empty transcript")

    def test_control_c_cancels_the_recording(self):
        stt = FakeSTT()
        heard, log, printed = self.listen(FakeMic(), stt, key=KeyboardInterrupt())
        self.assertIsNone(heard)
        self.assertEqual(stt.calls, 0)
        self.assertIn("recording cancelled", printed)

    def test_microphone_error_gives_a_hint(self):
        heard, log, printed = self.listen(FakeMic(start_error=OSError("Internal PortAudio error")), FakeSTT())
        self.assertIsNone(heard)
        self.assertIn("Sound > Input", printed)
        self.assertTrue(log.lines[0]["text"].startswith("microphone error"))


class TestVoiceConfirmation(unittest.TestCase):
    SETTINGS = {"min_audio_s": 0.4, "min_level_db": -45.0, "confirm_max_s": 6.0}

    def confirm(self, heard="Yes.", audio=None, enter=True, say_error=None, wait_error=None, stt=None,
                mic=None):
        """Run one VoiceConfirmation for quit_app(Notes). Returns (answer, log, events, printed, spoken)."""
        events, spoken = [], []
        speaker = FakeSpeaker(events=events)
        mic = mic or FakeMic(audio, events=events)
        stt = stt or FakeSTT(text=heard)
        log = FakeLog()
        confirm = voice_loop.VoiceConfirmation(speaker, None, mic, stt, self.SETTINGS, log, "Jarvis")

        def fake_say(tts, text):
            events.append("say")
            spoken.append(text)
            if say_error:
                raise say_error

        def fake_wait(timeout_s):
            events.append(f"wait {timeout_s:g}")
            if wait_error:
                raise wait_error
            return enter

        tool = mock.Mock()
        tool.name = "quit_app"
        with contextlib.redirect_stdout(io.StringIO()) as printed, \
                mock.patch.object(voice_loop, "say", fake_say), \
                mock.patch.object(voice_loop, "wait_for_enter", fake_wait):
            answer = confirm(tool, {"app_name": "Notes"})
        self.assertEqual(confirm.asked, 1)
        return answer, log, events, printed.getvalue(), spoken

    def test_clear_yes(self):
        answer, log, _, printed, spoken = self.confirm("Yeah, go ahead.")
        self.assertTrue(answer)
        self.assertEqual(spoken, ["Shall I quit Notes, sir?"])
        self.assertIn("Jarvis: Shall I quit Notes, sir?", printed)
        self.assertIn('[confirm] heard "Yeah, go ahead." -> yes', printed)
        event = log.lines[0]
        self.assertEqual((event["text"], event["decision"], event["tool"]), ("confirmation", "yes", "quit_app"))
        self.assertEqual(event["heard"], "Yeah, go ahead.")
        self.assertEqual(set(event), {"role", "text", "tool", "arguments", "heard", "decision", "reason",
                                      "audio_s", "level_db", "stt_s"})

    def test_no_and_doubt_are_no(self):
        for heard in ("No.", "No, don't do that.", "Hmm, I'm not sure.", "Yes, but first open Safari."):
            with self.subTest(heard=heard):
                answer, log, _, _, _ = self.confirm(heard)
                self.assertFalse(answer)
                self.assertNotEqual(log.lines[0]["decision"], "yes")

    def test_jarvis_finishes_talking_before_the_mic_opens(self):
        _, _, events, _, _ = self.confirm()
        self.assertEqual(events, ["speaker.drain", "say", "mic.start", "wait 6", "mic.stop"])

    def test_timeout_is_a_normal_end_of_recording(self):
        answer, _, _, printed, _ = self.confirm("Yes.", enter=False)
        self.assertTrue(answer)                       # he said yes and simply did not press Enter
        self.assertIn("(6 s)", printed)

    def test_silence_is_no_and_never_reaches_the_stt(self):
        stt = FakeSTT(text="Yes.")                    # would say yes if it were asked
        answer, log, _, _, _ = self.confirm(audio=sine(6.0, 0.001), enter=False, stt=stt)
        self.assertFalse(answer)
        self.assertEqual(stt.calls, 0)
        self.assertEqual((log.lines[0]["decision"], log.lines[0]["reason"]), ("unclear", "nothing heard"))

    def test_too_short_is_no(self):
        answer, log, _, _, _ = self.confirm("Yes.", audio=sine(0.2, 0.1))
        self.assertFalse(answer)
        self.assertEqual(log.lines[0]["reason"], "too short")

    def test_empty_transcript_is_no(self):
        answer, log, _, _, _ = self.confirm("")
        self.assertFalse(answer)
        self.assertEqual(log.lines[0]["reason"], "nothing heard")

    def test_stt_error_is_no(self):
        stt = mock.Mock()
        stt.transcribe.side_effect = RuntimeError("broken")
        answer, log, _, _, _ = self.confirm(stt=stt)
        self.assertFalse(answer)
        self.assertEqual(log.lines[0]["reason"], "stt error: broken")

    def test_microphone_error_is_no(self):
        answer, log, _, printed, _ = self.confirm(mic=FakeMic(start_error=OSError("PortAudio")))
        self.assertFalse(answer)
        self.assertIn("Sound > Input", printed)
        self.assertEqual(log.lines[0]["reason"], "microphone error")

    def test_speech_error_still_listens(self):
        answer, _, events, printed, _ = self.confirm("Yes.", say_error=OSError("no audio output"))
        self.assertTrue(answer)                       # the question is on screen, sir answered it
        self.assertIn("Speech error", printed)
        self.assertIn("mic.start", events)

    def test_control_c_closes_the_mic_and_stops_the_turn(self):
        events = []
        mic = FakeMic(events=events)
        confirm = voice_loop.VoiceConfirmation(FakeSpeaker(), None, mic, FakeSTT(), self.SETTINGS, FakeLog(), "J")
        tool = mock.Mock()
        tool.name = "quit_app"
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(voice_loop, "say"), \
                mock.patch.object(voice_loop, "wait_for_enter", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                confirm(tool, {"app_name": "Notes"})
        self.assertEqual(events, ["mic.start", "mic.stop"])


class TestConfirmationThroughTheAgent(unittest.TestCase):
    """The whole chain: FakeBrain asks quit_app -> registry -> VoiceConfirmation -> tool runs or not."""

    def run_turn_with(self, heard):
        brain = FakeBrain([("", [call("quit_app", app_name="Notes")]), ("Notes is closed, sir.", [])])
        registry, executed = make_registry()
        speaker, log = FakeSpeaker(), FakeLog()
        confirm = voice_loop.VoiceConfirmation(speaker, None, FakeMic(), FakeSTT(text=heard),
                                               TestVoiceConfirmation.SETTINGS, log, "Jarvis")
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(voice_loop, "say"), \
                mock.patch.object(voice_loop, "wait_for_enter", return_value=True):
            chat_loop.answer(brain, new_conversation("Quit Notes"), registry, "Jarvis", log,
                             speaker=speaker, heard_at=0.0, confirm=confirm)
        return executed, log, speaker

    def test_yes_runs_the_tool(self):
        executed, log, speaker = self.run_turn_with("Yes.")
        self.assertEqual(executed, [("quit_app", "Notes")])
        tool_line = [line for line in log.lines if line["role"] == "tool"][0]
        self.assertIs(tool_line["confirmed"], True)
        self.assertIn("Notes is closed, sir.", "".join(speaker.fed))

    def test_no_or_unclear_never_runs_the_tool(self):
        for heard in ("No.", "No, don't do that.", "Hmm, I'm not sure.", "", "Yes?"):
            with self.subTest(heard=heard):
                executed, log, speaker = self.run_turn_with(heard)
                self.assertEqual(executed, [])
                tool_line = [line for line in log.lines if line["role"] == "tool"][0]
                self.assertIs(tool_line["confirmed"], False)
                self.assertIn(DECLINED_MESSAGE, "".join(speaker.fed))   # the fixed sentence is spoken


class TestHelpers(unittest.TestCase):
    def test_summary_voice(self):
        line = voice_loop.voice_summary({"source": "voice", "stt_s": 0.34}, {"release_to_audio_s": 1.47})
        self.assertEqual(line, "  [voice] stt 0.34 s, release -> first audio 1.47 s")

    def test_summary_typed(self):
        line = voice_loop.voice_summary({"source": "typed"}, {"release_to_audio_s": 1.1})
        self.assertEqual(line, "  [voice] enter -> first audio 1.10 s")

    def test_summary_failed_turn(self):
        self.assertIsNone(voice_loop.voice_summary({"source": "voice", "stt_s": 0.3}, None))

    def test_wait_for_enter(self):
        with mock.patch.object(voice_loop.select, "select", return_value=([voice_loop.sys.stdin], [], [])), \
                mock.patch.object(voice_loop.sys.stdin, "readline", return_value="\n") as readline:
            self.assertTrue(voice_loop.wait_for_enter(6))
            readline.assert_called_once()                # the Enter is consumed
        with mock.patch.object(voice_loop.select, "select", return_value=([], [], [])):
            self.assertFalse(voice_loop.wait_for_enter(6))

    def test_hang_dump_on_sigquit(self):
        with mock.patch.object(voice_loop.faulthandler, "register") as register:
            self.assertTrue(voice_loop.enable_hang_dump())
        args, kwargs = register.call_args
        self.assertEqual(args[0], voice_loop.signal.SIGQUIT)
        self.assertTrue(kwargs["all_threads"])
        self.assertFalse(kwargs["chain"])                # Jarvis keeps running after the dump
        with mock.patch.object(voice_loop.faulthandler, "register", side_effect=ValueError):
            self.assertFalse(voice_loop.enable_hang_dump())

    def test_flush_without_a_terminal_does_not_crash(self):
        voice_loop.flush_typed_input()

    def test_keep_awake(self):
        with mock.patch.object(voice_loop.shutil, "which", return_value="/usr/bin/caffeinate"), \
                mock.patch.object(voice_loop.subprocess, "Popen") as popen:
            voice_loop.keep_awake(display_on=True)
            command = popen.call_args[0][0]
            self.assertEqual(command[:2], ["caffeinate", "-di"])
            self.assertEqual(command[2:], ["-w", str(voice_loop.os.getpid())])
            voice_loop.keep_awake(display_on=False)
            self.assertEqual(popen.call_args[0][0][1], "-i")

    def test_keep_awake_without_caffeinate(self):
        with mock.patch.object(voice_loop.shutil, "which", return_value=None):
            self.assertIsNone(voice_loop.keep_awake(display_on=True))


class TestEntryPoint(unittest.TestCase):
    def test_flags(self):
        self.assertFalse(entry.parse_args([]).voice)
        self.assertTrue(entry.parse_args(["--voice"]).voice)

    def test_voice_flag_starts_the_voice_loop(self):
        with mock.patch.object(voice_loop, "main") as voice_main, mock.patch.object(chat_loop, "main") as text_main:
            entry.main(["--voice"])
            voice_main.assert_called_once()
            text_main.assert_not_called()
            entry.main([])
            text_main.assert_called_once()


if __name__ == "__main__":
    unittest.main()

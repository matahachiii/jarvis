"""
Unit tests for Phase 4 step 3: the always-on loop (jarvis/core/listen_loop.py) and the LiveMicrophone
(jarvis/voice/microphone.py).

No LLM, no microphone, no sound, no models:
  FakeLiveMic  plays back scripted 80 ms blocks; a block's VALUE is its "speech probability" for FakeVAD
  FakeVAD      speech probability of a 32 ms frame = the mean value of its samples (0.9 speech, 0.0 silence)
  FakeWake     the two-stage wake word, scripted per feed() call
  FakeSTT      returns scripted texts in order
  FakeBrain (test_agent), FakeSpeaker / FakeLog (test_voice_loop)

Run:  python -m unittest test_voice_listen
"""

import contextlib
import io
import threading
import time
import unittest
from unittest import mock

import numpy as np

from jarvis import __main__ as entry
from jarvis.core import listen_loop
from jarvis.core.conversation import Conversation
from jarvis.voice.microphone import LiveMicrophone, close_stream_safely
from jarvis.voice.wakeword import Verdict
from test_agent import FakeBrain, call, make_registry
from test_voice_loop import FakeLog, FakeSpeaker

BLOCK = 1280                         # 80 ms
SPEECH, SILENCE = 0.9, 0.0


def blocks(value: float, seconds: float) -> list:
    return [np.full(BLOCK, value, dtype=np.float32) for _ in range(int(round(seconds / 0.08)))]


class FakeLiveMic:
    """Scripted blocks; Control+C (KeyboardInterrupt) when the script is over or at an "INTERRUPT" entry."""

    def __init__(self, script, history_s: float = 0.5):
        self.script = list(script)
        self.samples_read = 0
        self.history_value = SPEECH
        self.history_s = history_s
        self.discards = []

    @property
    def time_s(self):
        return self.samples_read / 16_000

    def read(self, timeout_s=0.5):
        if not self.script:
            raise KeyboardInterrupt
        block = self.script.pop(0)
        if isinstance(block, str):
            raise KeyboardInterrupt
        self.samples_read += len(block)
        return block

    def history(self, seconds):
        return np.full(int(min(seconds, self.history_s) * 16_000), self.history_value, dtype=np.float32)

    def discard(self, extra_s=0.0):
        self.discards.append(extra_s)
        return 0


class FakeVAD:
    def __init__(self):
        self.pending = np.zeros(0, dtype=np.float32)
        self.resets = 0

    def reset(self):
        self.pending = np.zeros(0, dtype=np.float32)
        self.resets += 1

    def process(self, audio):
        audio = np.concatenate([self.pending, np.asarray(audio, dtype=np.float32).reshape(-1)])
        count = len(audio) // 512
        self.pending = audio[count * 512:]
        return [float(audio[i * 512:(i + 1) * 512].mean()) for i in range(count)]


class FakeWake:
    """feed() returns the next scripted list of verdicts ([] when the script is over)."""

    def __init__(self, script):
        self.script = list(script)
        self.resets = 0

    def reset(self):
        self.resets += 1

    def feed(self, block):
        return self.script.pop(0) if self.script else []


class FakeSTT:
    class Result:
        def __init__(self, text):
            self.text = text

    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = []
        self.questions = []

    def transcribe(self, audio, question=False):
        self.calls.append(len(audio))
        self.questions.append(question)
        return self.Result(self.texts.pop(0) if self.texts else "")


def accepted(text="Hey Jarvis.", at_s=0.5):
    return Verdict(at_s=at_s, probability=0.9, accepted=True, text=text, stt_s=0.3, window_s=2.6)


def rejected(text="Hey Travis."):
    return Verdict(at_s=0.5, probability=0.4, accepted=False, text=text, stt_s=0.3, window_s=2.6)


def run_loop(mic_script, wake_script, stt_texts, brain_script, max_turns=None):
    mic, wake, stt, log = FakeLiveMic(mic_script), FakeWake(wake_script), FakeSTT(stt_texts), FakeLog()
    session = listen_loop.ListenSession(mic, wake, stt, FakeVAD(), {}, log)
    brain = FakeBrain(brain_script)
    registry, executed = make_registry()
    conversation = Conversation("You are Jarvis.")
    spoken, speakers = [], []

    def say_fn(tts, text):
        spoken.append(text)

    def speaker_factory(tts):
        speakers.append(FakeSpeaker())
        return speakers[-1]

    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        listen_loop.listen_loop(session, brain, conversation, tts=None, speaker_factory=speaker_factory,
                                say_fn=say_fn, tools=registry, max_turns=max_turns)
    return {"mic": mic, "wake": wake, "stt": stt, "log": log, "conversation": conversation, "spoken": spoken,
            "speakers": speakers, "executed": executed, "printed": printed.getvalue()}


QUESTION = blocks(SPEECH, 0.8) + blocks(SILENCE, 1.2)            # sir speaks, then stays silent


class TestStripWakePhrase(unittest.TestCase):
    def test_strip(self):
        cases = {
            "Hey Jarvis, what time is it?": "What time is it?",
            "Hey Jarvis, hey Jarvis, what's the weather like in Brussels tomorrow?":
                "What's the weather like in Brussels tomorrow?",
            "The Jarvis, what is 12% of 85?": "What is 12% of 85?",
            "May Jarvis explain what an ETF is in two sentences.": "Explain what an ETF is in two sentences.",
            "Jarvis, open Spotify.": "Open Spotify.",
            "Hey Jarvis.": "",
            "Hey, Jarvis": "",
            "What time is it?": "What time is it?",
            "Tell Jarvis's story": "Tell Jarvis's story",
        }
        for text, expected in cases.items():
            self.assertEqual(listen_loop.strip_wake_phrase(text), expected, text)


class TestListenLoop(unittest.TestCase):
    def test_hey_jarvis_question_answer(self):
        r = run_loop([np.zeros(BLOCK, dtype=np.float32)] + QUESTION, [[accepted()]],
                     ["Hey Jarvis, what time is it?"], [("It is late, sir.", [])])
        self.assertEqual(r["conversation"].history[0]["content"], "What time is it?")
        self.assertEqual(r["conversation"].history[-1]["content"], "It is late, sir.")
        user = [line for line in r["log"].lines if line["role"] == "user"][0]
        self.assertEqual((user["source"], user["end"], user["reused_check"]), ("listen", "silence", True))
        self.assertEqual(len(r["stt"].calls), 1)                  # the patience check's text was reused
        self.assertTrue(r["speakers"][0].finished)
        self.assertEqual(r["mic"].discards, [0.3])                # his own answer is never heard
        self.assertEqual(r["wake"].resets, 2)                     # fresh wake word before every listen
        self.assertIn("You (voice): What time is it?", r["printed"])
        self.assertIn("stt reused", r["printed"])

    def test_unfinished_question_waits(self):
        # "set the volume to..." pause (0.9 s) "...thirty percent"
        script = ([np.zeros(BLOCK, dtype=np.float32)] + blocks(SPEECH, 0.8) + blocks(SILENCE, 0.9)
                  + blocks(SPEECH, 0.5) + blocks(SILENCE, 1.2))
        r = run_loop(script, [[accepted()]], ["Hey Jarvis, set the volume to...",
                                              "Hey Jarvis, set the volume to 30%."],
                     [("Done, sir.", [])])
        self.assertEqual(r["conversation"].history[0]["content"], "Set the volume to 30%.")
        user = [line for line in r["log"].lines if line["role"] == "user"][0]
        self.assertEqual(user["waited"], 1)

    def test_only_hey_jarvis_then_yes_sir(self):
        script = ([np.zeros(BLOCK, dtype=np.float32)] + blocks(SILENCE, 2.0)    # just "Hey Jarvis" (pre-roll)
                  + QUESTION)                                                     # the question after "Yes, sir?"
        r = run_loop(script, [[accepted()]], ["Hey Jarvis.", "Hey Jarvis.", "What time is it?"],
                     [("It is late, sir.", [])])
        self.assertEqual(r["spoken"], ["Yes, sir?"])
        self.assertEqual(r["conversation"].history[0]["content"], "What time is it?")
        self.assertEqual(r["mic"].discards[0], 0.3)               # "Yes, sir?" is not heard either

    def test_nothing_after_yes_sir(self):
        script = [np.zeros(BLOCK, dtype=np.float32)] + blocks(SILENCE, 2.0) + blocks(SILENCE, 7.0)
        r = run_loop(script, [[accepted()]], ["Hey Jarvis.", "Hey Jarvis."], [])
        self.assertEqual(r["conversation"].history, [])
        self.assertIn(("event", "recording ignored"), r["log"].roles())

    def test_rejected_wake_word_is_logged_and_ignored(self):
        r = run_loop([np.zeros(BLOCK, dtype=np.float32)] * 3, [[rejected()]], [], [])
        self.assertEqual(r["conversation"].history, [])
        event = [line for line in r["log"].lines if line["text"] == "wake rejected"][0]
        self.assertEqual(event["heard"], "Hey Travis.")

    def test_control_c_while_recording_cancels_only_that(self):
        script = [np.zeros(BLOCK, dtype=np.float32)] + blocks(SPEECH, 0.4) + ["INTERRUPT"]
        r = run_loop(script, [[accepted()]], [], [])
        self.assertIn(("event", "recording cancelled"), r["log"].roles())
        self.assertEqual(r["wake"].resets, 2)                     # back to listening, then Control+C = quit
        self.assertEqual(r["conversation"].history, [])

    def test_voice_confirmation_yes_runs_the_tool(self):
        script = ([np.zeros(BLOCK, dtype=np.float32)] + QUESTION        # "quit Notes"
                  + blocks(SPEECH, 0.5) + blocks(SILENCE, 1.0))          # "yes"
        r = run_loop(script, [[accepted()]], ["Hey Jarvis, quit Notes.", "Yes."],
                     [("", [call("quit_app", app_name="Notes")]), ("Notes is closed, sir.", [])])
        self.assertEqual(r["executed"], [("quit_app", "Notes")])
        self.assertEqual(r["spoken"], ["Shall I quit Notes, sir?"])
        self.assertEqual(r["stt"].questions, [True, False])      # sir's word list: for the question, not for yes/no
        event = [line for line in r["log"].lines if line["text"] == "confirmation"][0]
        self.assertEqual((event["heard"], event["decision"]), ("Yes.", "yes"))
        self.assertEqual(r["mic"].discards, [0.3, 0.3])          # after the question AND after the answer

    def test_voice_confirmation_silence_is_no(self):
        script = [np.zeros(BLOCK, dtype=np.float32)] + QUESTION + blocks(SILENCE, 7.0)
        r = run_loop(script, [[accepted()]], ["Hey Jarvis, quit Notes."],
                     [("", [call("quit_app", app_name="Notes")]), ("Very well, sir.", [])])
        self.assertEqual(r["executed"], [])
        event = [line for line in r["log"].lines if line["text"] == "confirmation"][0]
        self.assertEqual(event["decision"], "unclear")


class TestEntryPoint(unittest.TestCase):
    def test_listen_flag(self):
        self.assertTrue(entry.parse_args(["--listen"]).listen)
        self.assertFalse(entry.parse_args(["--voice"]).listen)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            entry.parse_args(["--voice", "--listen"])                  # one mode at a time
        with mock.patch.object(listen_loop, "main") as listen_main:
            entry.main(["--listen"])
        listen_main.assert_called_once()


class FakeStream:
    def __init__(self, hang=False, **kwargs):
        self.kwargs, self.hang = kwargs, hang
        self.started = self.stopped = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        if self.hang:
            threading.Event().wait()             # the CoreAudio deadlock
        self.stopped = True

    def close(self):
        self.closed = True


class TestLiveMicrophone(unittest.TestCase):
    def mic(self, hang=False):
        streams = []

        def factory(**kwargs):
            streams.append(FakeStream(hang=hang, **kwargs))
            return streams[-1]

        mic = LiveMicrophone(stream_factory=factory, history_s=1.0)
        mic.start()
        return mic, streams

    def push(self, mic, value, count=1):
        for _ in range(count):
            mic._callback(np.full((BLOCK, 1), value, dtype=np.float32), BLOCK, None, None)

    def test_read_history_and_time(self):
        mic, streams = self.mic()
        self.assertEqual(streams[0].kwargs["blocksize"], BLOCK)
        self.push(mic, 0.1, 3)
        for _ in range(3):
            self.assertEqual(len(mic.read(0.1)), BLOCK)
        self.assertIsNone(mic.read(0.01))
        self.assertAlmostEqual(mic.time_s, 0.24)
        self.assertEqual(len(mic.history(0.1)), 1600)
        self.assertEqual(len(mic.history(10)), 3 * BLOCK)        # not more than there is

    def test_discard_drops_the_queue_and_the_echo(self):
        mic, _ = self.mic()
        self.push(mic, 0.9, 1)
        mic.read(0.1)                                             # the question, already in the history
        self.push(mic, 0.5, 5)                                    # heard while Jarvis spoke
        self.assertEqual(mic.discard(extra_s=0.12), 5)            # 0.12 s = 1920 samples of echo
        self.push(mic, 0.2, 3)
        first = mic.read(0.1)
        self.assertEqual(len(first), 2 * BLOCK - 1920)            # block 1 dropped, block 2 cut
        self.assertTrue(np.all(first == np.float32(0.2)))
        self.assertAlmostEqual(mic.samples_read, BLOCK + 2 * BLOCK - 1920)
        self.assertEqual(len(mic.history(10)), len(first))       # the history starts after the discard

    def test_close_once_and_hanging_close(self):
        mic, streams = self.mic()
        self.assertTrue(mic.close())
        self.assertTrue(streams[0].stopped and streams[0].closed)
        self.assertTrue(mic.close())                              # twice: nothing to do
        hung, _ = self.mic(hang=True)
        start = time.perf_counter()
        self.assertFalse(hung.close(timeout_s=0.2))               # gives up instead of freezing
        self.assertLess(time.perf_counter() - start, 1.0)

    def test_close_stream_safely(self):
        self.assertTrue(close_stream_safely(FakeStream(), 0.5))
        self.assertFalse(close_stream_safely(FakeStream(hang=True), 0.1))


if __name__ == "__main__":
    unittest.main()

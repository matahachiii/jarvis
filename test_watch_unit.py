"""
Unit tests for Phase 7 step 6: jarvis/core/watch.py, and how the listen loop uses it.

  - Watch: silent while a helper runs or restarts; one sentence per breakdown; nothing when it came back in time
  - the listen loop: says it while waiting for "Hey Jarvis", never listens to himself, then works as before

Fakes only: no service is stopped, no sound, no microphone.
Run:  python -m unittest test_watch_unit
"""

import contextlib
import io
import time
import unittest
from unittest import mock

import numpy as np

from jarvis.autostart import OLLAMA, SEARXNG, VILLAGE
from jarvis.core import listen_loop, live
from jarvis.core.conversation import Conversation
from jarvis.core.watch import SENTENCES, Watch
from test_agent import FakeBrain, make_registry
from test_voice_listen import BLOCK, QUESTION, FakeLiveMic, FakeSTT, FakeVAD, FakeWake, accepted
from test_voice_loop import FakeLog, FakeSpeaker


class FakeHealth:
    def __init__(self):
        self.status = {OLLAMA.name: "ok", SEARXNG.name: "ok", VILLAGE.name: "ok"}

    def service(self, service):
        return {"status": self.status[service.name]}


class TestWatch(unittest.TestCase):
    def setUp(self):
        self.health = FakeHealth()
        self.watch = Watch(self.health)

    def after(self, name, status):
        self.health.status[name] = status
        self.watch.check()
        return self.watch.next()

    def test_a_sentence_for_every_service(self):
        self.assertEqual(set(SENTENCES), {service.name for service in self.watch.services})

    def test_silent_while_it_runs_or_restarts(self):
        self.assertIsNone(self.after("SearXNG", "ok"))
        self.assertIsNone(self.after("SearXNG", "busy"))

    def test_once_per_breakdown(self):
        self.assertIn("web search is down", self.after("SearXNG", "down"))
        self.assertIsNone(self.after("SearXNG", "down"))
        self.assertIsNone(self.after("SearXNG", "busy"))          # half back is not back
        self.assertIsNone(self.after("SearXNG", "down"))
        self.assertIsNone(self.after("SearXNG", "ok"))
        self.assertIn("web search is down", self.after("SearXNG", "down"))

    def test_back_before_he_could_say_it(self):
        self.health.status["Ollama"] = "down"
        self.watch.check()
        self.assertIsNone(self.after("Ollama", "ok"))

    def test_two_at_once(self):
        self.health.status.update(Ollama="down", Village="down")
        self.watch.check()
        self.assertIn("my brain", self.watch.next())
        self.assertIn("village", self.watch.next())
        self.assertIsNone(self.watch.next())

    def test_runs_by_itself_and_survives_an_error(self):
        first = [True]

        def service(asked):
            if first:
                first.clear()
                raise OSError("once")
            return {"status": "down"}

        self.health.service = service
        watch = Watch(self.health, every_s=0.01).start()
        deadline = time.monotonic() + 2
        text = None
        while text is None and time.monotonic() < deadline:
            text = watch.next()
            time.sleep(0.005)
        self.assertIsNotNone(text)


class FakeWatch:
    """A notice at these moments (how many times next() was called before)."""

    def __init__(self, notices):
        self.notices, self.calls = dict(notices), 0

    def next(self):
        self.calls += 1
        return self.notices.pop(self.calls, None)


class TestListenLoop(unittest.TestCase):
    def run_loop(self, watch, say_error=None):
        self.moments, self.spoken = [], []
        mic = FakeLiveMic([np.zeros(BLOCK, dtype=np.float32)] * 3 + QUESTION)
        wake, log = FakeWake([[], [], [accepted()]]), FakeLog()
        session = listen_loop.ListenSession(mic, wake, FakeSTT(["Hey Jarvis, what time is it?"]), FakeVAD(), {}, log)

        def say(tts, text):
            self.spoken.append(text)
            if say_error:
                raise say_error

        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(live, "tell", lambda kind, **fields: self.moments.append(kind)):
            listen_loop.listen_loop(session, FakeBrain([("Late, sir.", [])]), Conversation("x"), None,
                                    speaker_factory=lambda tts: FakeSpeaker(), say_fn=say,
                                    tools=make_registry()[0], watch=watch)
        return mic, wake, log

    def test_says_it_and_goes_on(self):
        mic, wake, log = self.run_loop(FakeWatch({2: "The search is down."}))
        self.assertEqual(self.spoken, ["The search is down."])
        self.assertEqual(self.moments, ["notice", "ready", "hearing", "question", "answer", "ready"])
        self.assertEqual(len(mic.discards), 2)                 # after the notice, and after the answer
        self.assertEqual(wake.resets, 3)                       # start, after the notice, after the answer
        self.assertIn(("event", "notice"), log.roles())

    def test_nothing_to_say(self):
        mic, wake, _ = self.run_loop(FakeWatch({}))
        self.assertEqual((self.spoken, len(mic.discards), wake.resets), ([], 1, 2))

    def test_never_during_a_question(self):
        test, told = self, []

        class DownDuringTheQuestion:
            def next(self):
                if told or "hearing" not in test.moments:
                    return None
                told.append(True)
                return "The search is down."

        self.run_loop(DownDuringTheQuestion())
        self.assertEqual(self.moments, ["hearing", "question", "answer", "ready", "notice", "ready"])

    def test_no_sound_is_no_disaster(self):
        self.run_loop(FakeWatch({1: "The search is down."}), say_error=RuntimeError("no output"))
        self.assertEqual(self.moments[-2:], ["answer", "ready"])


if __name__ == "__main__":
    unittest.main()

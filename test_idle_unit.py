"""
Unit tests for Phase 4 step 3: tidying up while sir is quiet (jarvis/core/idle.py), Conversation.make_room, and the
longer pre-roll in the always-on loop. No LLM, no microphone.

Run:  python -m unittest test_idle_unit
"""

import threading
import unittest

import numpy as np

from jarvis.core.conversation import Conversation
from jarvis.core.idle import IdleTidy
from jarvis.core.listen_loop import ListenSession, listen_loop
from jarvis.tools.registry import ToolRegistry
from test_agent import FakeBrain, make_registry
from test_voice_listen import SILENCE, SPEECH, FakeLiveMic, FakeSTT, FakeVAD, FakeWake, accepted, blocks
from test_voice_loop import FakeLog, FakeSpeaker


class WarmBrain:
    def __init__(self, error=None):
        self.error, self.warmed, self.threads = error, [], []

    def warm_up(self, messages, tools=None):
        self.warmed.append(messages)
        self.threads.append(threading.current_thread())
        if self.error:
            raise self.error


def conversation(turns: int, size: int = 400) -> Conversation:
    """Budget 500, system ~104 tokens; each turn ~108 tokens (size 400)."""
    conv = Conversation("x" * 400, context_length=600, max_tokens=100, safety_margin=0, memory="none")
    for number in range(turns):
        conv.add_user(f"q{number}")
        conv.add_assistant("a" * size)
    return conv


class TestMakeRoom(unittest.TestCase):
    def test_drops_oldest_turns_until_it_fits(self):
        conv = conversation(3)
        self.assertEqual(conv.dropped_turns, 0)
        self.assertEqual(conv.make_room(100), 1)
        self.assertEqual(conv.history[0]["content"], "q1")
        self.assertLessEqual(conv.total_tokens() + 100, conv.budget)
        self.assertEqual(conv.make_room(100), 0)                 # nothing left to do

    def test_keeps_the_last_turn(self):
        conv = conversation(3)
        self.assertEqual(conv.make_room(10_000), 2)
        self.assertEqual(conv.history[0]["content"], "q2")

    def test_empty_history(self):
        self.assertEqual(conversation(0).make_room(10_000), 0)


class TestIdleTidy(unittest.TestCase):
    def tidy(self, conv, brain, room=100):
        return IdleTidy(brain, ToolRegistry(), conv, room=room)

    def test_room_enough_means_no_work(self):
        brain, conv = WarmBrain(), conversation(1)
        self.assertIsNone(self.tidy(conv, brain).after_turn())
        self.assertEqual(brain.warmed, [])

    def test_reads_the_new_prompt_in_the_background(self):
        brain, conv = WarmBrain(), conversation(3)
        tidy = self.tidy(conv, brain)
        self.assertEqual(tidy.after_turn(), 1)
        tidy.wait(5)
        self.assertEqual(brain.warmed, [conv.messages])          # exactly the start of the next request
        self.assertIsNot(brain.threads[0], threading.main_thread())
        self.assertIsNotNone(tidy.last_s)

    def test_a_changed_memory_is_read_too_but_once(self):
        brain, conv = WarmBrain(), conversation(1)
        tidy = self.tidy(conv, brain)
        conv.set_memory("Sir has a dog.")
        self.assertEqual(tidy.after_turn(), 0)
        tidy.wait(5)
        self.assertEqual(len(brain.warmed), 1)
        self.assertIsNone(tidy.after_turn())

    def test_a_dead_brain_never_raises(self):
        tidy = self.tidy(conversation(3), WarmBrain(ConnectionError("gone")))
        self.assertEqual(tidy.after_turn(), 1)
        tidy.wait(5)
        self.assertIsNone(tidy.last_s)


class OneHistoryMic(FakeLiveMic):
    """history() returns fixed audio: what was heard before the wake word was accepted."""

    def __init__(self, script, before):
        super().__init__(script)
        self.before, self.asked = before, []

    def history(self, seconds):
        self.asked.append(seconds)
        return self.before


class TestLoop(unittest.TestCase):
    def run_once(self, before, tidy=None):
        mic = OneHistoryMic([np.zeros(1280, dtype=np.float32)] + blocks(SPEECH, 0.8) + blocks(SILENCE, 1.2), before)
        stt, log = FakeSTT(["Hey Jarvis, what time is it?"]), FakeLog()
        session = ListenSession(mic, FakeWake([[accepted()]]), stt, FakeVAD(), {}, log)
        conv = Conversation("You are Jarvis.")
        listen_loop(session, FakeBrain([("Late, sir.", [])]), conv, None, speaker_factory=lambda tts: FakeSpeaker(),
                    say_fn=lambda tts, text: None, tools=make_registry()[0], max_turns=1, tidy=tidy)
        return conv, stt, log

    def test_talk_before_the_wake_word_does_not_end_the_recording(self):
        # "okay." - 0.8 s pause - "Hey Jarvis" (1.0 s, the part the end of speech looks at)
        before = np.concatenate(blocks(SPEECH, 0.4) + blocks(SILENCE, 0.8) + [np.full(16_000, SPEECH, np.float32)])
        conv, stt, log = self.run_once(before)
        self.assertEqual(conv.history[0]["content"], "What time is it?")
        user = [line for line in log.lines if line["role"] == "user"][0]
        self.assertGreater(user["audio_s"], 1.2 + 1.0 + 0.8)     # everything, up to the pause after the question
        self.assertGreaterEqual(stt.calls[0], len(before) + 12_000)   # and the STT got the whole pre-roll
        self.assertTrue(user["reused_check"])                    # no second STT run

    def test_tidy_runs_after_the_answer(self):
        class Tidy:
            calls = 0

            def after_turn(self):
                self.calls += 1
                return 2

        tidy = Tidy()
        _, _, log = self.run_once(np.full(16_000, SPEECH, np.float32), tidy)
        self.assertEqual(tidy.calls, 1)
        self.assertEqual([line["dropped_turns"] for line in log.lines if line["text"] == "idle tidy"], [2])


if __name__ == "__main__":
    unittest.main()

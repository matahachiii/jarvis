"""
Unit tests for jarvis/voice/endpoint.py: the streaming Silero VAD (frames, context, model state) and
the end-of-speech decision (start, short pause, silence, max length) and its patience: waiting
longer when the transcript so far sounds unfinished ("set the volume to...").
No model: FakeSession plays onnxruntime and returns scripted probabilities.

Run:  python -m unittest test_voice_endpoint
"""

import unittest

import numpy as np

from jarvis.voice.endpoint import CONTEXT, FRAME, FRAME_S, SAMPLE_RATE, EndOfSpeech, SileroVAD, unfinished_text


class FakeSession:
    """Like the Silero onnxruntime session: one probability per row; h counts the frames seen so far."""

    def __init__(self, probabilities=()):
        self.probabilities = list(probabilities)
        self.batches = []
        self.states = []
        self.seen = 0

    def run(self, _names, feed):
        batch = feed["input"]
        self.batches.append(batch.copy())
        self.states.append(float(feed["h"][0, 0, 0]))
        rows = len(batch)
        probs = [self.probabilities[self.seen + i] if self.seen + i < len(self.probabilities) else 0.0
                 for i in range(rows)]
        self.seen += rows
        h = np.full((1, 1, 128), self.seen, dtype=np.float32)
        return [np.array(probs, dtype=np.float32).reshape(-1, 1), h, np.zeros((1, 1, 128), dtype=np.float32)]


def ramp(frames: int) -> np.ndarray:
    return np.arange(frames * FRAME, dtype=np.float32)


def end_of_speech(probabilities, **settings):
    return EndOfSpeech(SileroVAD(session=FakeSession(probabilities)), **settings)


def feed_frames(eos: EndOfSpeech, frames: int, block: int = 1600):
    audio = np.zeros(frames * FRAME, dtype=np.float32)
    decision = None
    for start in range(0, len(audio), block):
        decision = eos.feed(audio[start:start + block])
    return decision


class TestSileroVAD(unittest.TestCase):
    def test_frames_of_512_with_64_samples_context(self):
        vad = SileroVAD(session=FakeSession())
        audio = ramp(3)
        self.assertEqual(vad.process(audio[:700]), [0.0])                # 1 frame, 188 samples wait
        self.assertEqual(len(vad.process(audio[700:])), 2)
        first, second = vad.session.batches
        self.assertEqual(first.shape, (1, FRAME + CONTEXT))
        self.assertTrue(np.all(first[0, :CONTEXT] == 0))                  # nothing before the first frame
        self.assertTrue(np.array_equal(second[0, :CONTEXT], audio[FRAME - CONTEXT:FRAME]))
        self.assertTrue(np.array_equal(second[1, :CONTEXT], audio[2 * FRAME - CONTEXT:2 * FRAME]))
        self.assertTrue(np.array_equal(second[1, CONTEXT:], audio[2 * FRAME:3 * FRAME]))

    def test_model_state_is_carried_and_reset(self):
        vad = SileroVAD(session=FakeSession())
        vad.process(ramp(2))
        vad.process(ramp(1))
        self.assertEqual(vad.session.states, [0.0, 2.0])                 # h from the previous call
        vad.reset()
        vad.process(ramp(1))
        self.assertEqual(vad.session.states[-1], 0.0)


SPEECH, QUIET, MAYBE = 0.9, 0.1, 0.4      # >= threshold, < neg_threshold, in between


class TestEndOfSpeech(unittest.TestCase):
    def test_waits_until_speech_starts(self):
        eos = end_of_speech([QUIET] * 40 + [SPEECH, SPEECH])              # only 2 speech frames: no start
        self.assertEqual(feed_frames(eos, 42).state, "waiting")

    def test_silence_after_speech_ends_it(self):
        # 10 frames silence, 20 speech, then silence: done 0.6 s after the first silent frame
        eos = end_of_speech([QUIET] * 10 + [SPEECH] * 20 + [QUIET] * 40)
        d = feed_frames(eos, 70)
        self.assertEqual((d.state, d.reason), ("done", "silence"))
        self.assertAlmostEqual(d.speech_start_s, 10 * FRAME_S, places=3)
        self.assertAlmostEqual(d.last_speech_s, 30 * FRAME_S, places=3)
        self.assertAlmostEqual(d.done_at_s, 30 * FRAME_S + 0.6, delta=FRAME_S)

    def test_short_pause_does_not_end_it(self):
        pause = int(0.4 / FRAME_S)                                        # 0.4 s < silence_s 0.6
        eos = end_of_speech([SPEECH] * 20 + [QUIET] * pause + [SPEECH] * 20 + [QUIET] * 40)
        d = feed_frames(eos, 40 + pause + 40)
        self.assertAlmostEqual(d.last_speech_s, (40 + pause) * FRAME_S, places=3)
        self.assertEqual(d.reason, "silence")

    def test_in_between_frames_do_not_reset_the_silence(self):
        # QUIET then MAYBE frames: the silence keeps counting from the first QUIET frame
        eos = end_of_speech([SPEECH] * 20 + [QUIET] * 5 + [MAYBE] * 40)
        d = feed_frames(eos, 65)
        self.assertEqual(d.state, "done")
        self.assertAlmostEqual(d.done_at_s, 20 * FRAME_S + 0.6, delta=FRAME_S)

    def test_maybe_frames_alone_never_end_it(self):
        eos = end_of_speech([SPEECH] * 20 + [MAYBE] * 40)                # never clearly silent
        self.assertEqual(feed_frames(eos, 60).state, "speaking")

    def test_max_length(self):
        eos = end_of_speech([SPEECH] * 400, max_s=3.0)                    # someone keeps talking
        d = feed_frames(eos, 400)
        self.assertEqual((d.state, d.reason), ("done", "max length"))
        self.assertAlmostEqual(d.done_at_s, 3.0, delta=FRAME_S)

    def test_done_stays_done_and_reset(self):
        eos = end_of_speech([SPEECH] * 20 + [QUIET] * 30 + [SPEECH] * 50)
        d = feed_frames(eos, 100)
        self.assertEqual(d.state, "done")
        self.assertLess(eos.frames, 100)                                  # stopped reading after done
        eos.reset()
        self.assertEqual((eos.decision.state, eos.frames), ("waiting", 0))
        feed_frames(eos, 1)
        self.assertEqual(eos.vad.session.states[-1], 0.0)                # the model state was reset too


class TestUnfinishedText(unittest.TestCase):
    def test_unfinished(self):
        for text in ["Hey Jarvis, set the volume to...", "Hey Jarvis, what's the weather like",
                     "what is 12% of", "explain what the ETF is", "Hey Jarvis, open Spotify and",
                     "what's the", "Hey Jarvis, um", "Hey Jarvis, play some music…"]:
            self.assertTrue(unfinished_text(text), text)

    def test_finished(self):
        for text in ["Hey Jarvis, what's the weather like in Brussels tomorrow?", "Set the volume to 30%.",
                     "What is 12% of 85?", "Open Spotify and play some music.", "", "Hey Jarvis."]:
            self.assertFalse(unfinished_text(text), text)


class Checker:
    """is_unfinished stand-in: answers from a list, remembers the audio length it got."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.lengths = []

    def __call__(self, audio):
        self.lengths.append(len(audio))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class TestPatience(unittest.TestCase):
    def test_unfinished_pause_then_more_speech(self):
        pause = int(0.9 / FRAME_S)                       # longer than 0.6 s, shorter than 1.6 s
        probs = [SPEECH] * 20 + [QUIET] * pause + [SPEECH] * 20 + [QUIET] * 40
        checker = Checker([True, False])                 # "set the volume to..." / complete
        eos = end_of_speech(probs, is_unfinished=checker)
        d = feed_frames(eos, len(probs))
        self.assertEqual((d.state, d.reason, d.checks, d.waited), ("done", "silence", 2, 1))
        self.assertAlmostEqual(d.last_speech_s, (40 + pause) * FRAME_S, places=3)   # the second part counted
        self.assertAlmostEqual(d.done_at_s, (40 + pause) * FRAME_S + 0.6, delta=FRAME_S)

    def test_without_patience_the_same_pause_cuts_it_off(self):
        pause = int(0.9 / FRAME_S)
        probs = [SPEECH] * 20 + [QUIET] * pause + [SPEECH] * 20 + [QUIET] * 40
        d = feed_frames(end_of_speech(probs), len(probs))
        self.assertAlmostEqual(d.done_at_s, 20 * FRAME_S + 0.6, delta=FRAME_S)

    def test_unfinished_but_nothing_follows(self):
        probs = [SPEECH] * 20 + [QUIET] * 80
        eos = end_of_speech(probs, is_unfinished=Checker([True]))
        d = feed_frames(eos, len(probs))
        self.assertEqual((d.state, d.reason), ("done", "silence after waiting"))
        self.assertAlmostEqual(d.done_at_s, 20 * FRAME_S + 1.6, delta=FRAME_S)

    def test_checker_gets_the_audio_until_now(self):
        probs = [SPEECH] * 20 + [QUIET] * 40
        checker = Checker([False])
        eos = end_of_speech(probs, is_unfinished=checker)
        d = feed_frames(eos, len(probs))
        self.assertAlmostEqual(checker.lengths[0] / SAMPLE_RATE, d.done_at_s, delta=0.001)

    def test_checker_error_counts_as_finished(self):
        probs = [SPEECH] * 20 + [QUIET] * 40
        d = feed_frames(end_of_speech(probs, is_unfinished=Checker([RuntimeError("stt")])), len(probs))
        self.assertEqual((d.state, d.reason, d.checks), ("done", "silence", 1))


if __name__ == "__main__":
    unittest.main()

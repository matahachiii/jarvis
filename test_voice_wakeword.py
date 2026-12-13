"""
Unit tests for jarvis/voice/wakeword.py: cutting audio into 80 ms steps, threshold, patience,
cooldown, warm-up and the stream time of a detection; the 1-thread patch of the TFLite interpreters;
the ONNX engine's buffers (which audio and frames each model sees); the two-stage VerifiedWakeWord
(which audio the STT gets, when, and what counts as "jarvis").
No microphone and no model: FakeFeatures / FakeModel replace pyopen-wakeword, FakeLib the TFLite library,
FakeSession onnxruntime.

Run:  python -m unittest test_voice_wakeword
"""

import unittest

import numpy as np

from jarvis.voice.wakeword import (SAMPLE_RATE, STEP_SAMPLES, STEP_S, WARMUP_STEPS, OnnxFeatures, OnnxWakeModel,
                                   VerifiedWakeWord, WakeWordDetector, limit_tflite_threads, says_jarvis,
                                   to_int16_bytes)

PAD = "pad"


class FakeFeatures:
    """
    Like OpenWakeWordFeatures: one feature per 80 ms chunk. Some calls also yield padding features first
    (pads = {call number: count}); the real engine does that on its first call (silent start-up padding).
    """

    def __init__(self, pads=None):
        self.pads = {0: 3} if pads is None else pads
        self.chunks = []        # byte length of every chunk received
        self.resets = 0

    def reset(self):
        self.resets += 1

    def process_streaming(self, chunk: bytes):
        self.chunks.append(len(chunk))
        yield from [PAD] * self.pads.get(len(self.chunks) - 1, 0)
        yield len(self.chunks) - 1                      # the step number (0-based)


class FakeModel:
    """Like OpenWakeWord: one probability per feature, taken from a script (padding scores 0.99)."""

    def __init__(self, scores):
        self.scores = scores
        self.resets = 0

    def reset(self):
        self.resets += 1

    def process_streaming(self, feature):
        if feature == PAD:
            yield 0.99
        else:
            yield self.scores[feature] if feature < len(self.scores) else 0.0


def detector(scores, pads=None, **settings):
    return WakeWordDetector(model=FakeModel(scores), features=FakeFeatures(pads), **settings)


def steps(count: int) -> np.ndarray:
    return np.zeros(count * STEP_SAMPLES, dtype=np.float32)


QUIET = [0.0] * WARMUP_STEPS        # the warm-up steps


class TestConversion(unittest.TestCase):
    def test_float_to_int16(self):
        raw = to_int16_bytes(np.array([0.0, 1.0, -1.0, 2.0, 0.5], dtype=np.float32))
        values = np.frombuffer(raw, dtype=np.int16).tolist()
        self.assertEqual(values, [0, 32767, -32767, 32767, 16383])   # clipped at +-1

    def test_microphone_shape(self):
        column = np.full((4, 1), 0.5, dtype=np.float32)              # (n, 1) as the sound driver gives it
        self.assertEqual(len(to_int16_bytes(column)), 8)


class TestSteps(unittest.TestCase):
    def test_any_block_size_gives_one_probability_per_80_ms(self):
        wake = detector([])
        wake.feed(np.zeros(1000, dtype=np.float32))                  # less than one step
        self.assertEqual(wake.last_probabilities, [])
        wake.feed(np.zeros(2000, dtype=np.float32))                  # 3000 -> 2 steps, 440 left
        self.assertEqual(len(wake.last_probabilities), 2)
        wake.feed(np.zeros(1000, dtype=np.float32))                  # 1440 -> 1 step, 160 left
        self.assertEqual(wake.steps, 3)
        self.assertEqual(wake.features.chunks, [STEP_SAMPLES * 2] * 3)   # 2 bytes per sample
        self.assertAlmostEqual(wake.time_s, 3 * STEP_S)

    def test_only_the_last_value_of_a_step_counts(self):
        # padding values (0.99) come before the real one: on the first call and, here, also at step 8
        wake = detector([0.0] * 10, pads={0: 3, 7: 2})
        self.assertEqual(wake.feed(steps(10)), [])
        self.assertEqual(wake.last_probabilities, [0.0] * 10)

    def test_warm_up_steps_are_ignored(self):
        wake = detector([0.9] * WARMUP_STEPS + [0.0])
        self.assertEqual(wake.feed(steps(6)), [])
        self.assertEqual(wake.last_probabilities, [0.0] * 6)


class TestDetections(unittest.TestCase):
    def test_threshold_is_inclusive(self):
        self.assertEqual(len(detector(QUIET + [0.5]).feed(steps(6))), 1)
        self.assertEqual(len(detector(QUIET + [0.49]).feed(steps(6))), 0)

    def test_time_and_probability_of_a_detection(self):
        wake = detector(QUIET + [0.2, 0.7])
        wake.feed(steps(3))                                          # split over two calls
        found = wake.feed(steps(4))
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].at_s, 7 * STEP_S)            # end of step 7
        self.assertAlmostEqual(found[0].probability, 0.7)

    def test_one_long_hey_jarvis_is_one_detection(self):
        wake = detector(QUIET + [0.9] * 10)                          # 0.8 s above the threshold
        self.assertEqual(len(wake.feed(steps(20))), 1)

    def test_cooldown_ends(self):
        # cooldown 2 s = 25 steps after the detection at step 6; a new hit at step 40 counts
        scores = QUIET + [0.9] + [0.0] * 33 + [0.8]
        found = detector(scores, cooldown_s=2.0).feed(steps(45))
        self.assertEqual([round(d.at_s / STEP_S) for d in found], [6, 40])

    def test_hit_inside_cooldown_is_ignored(self):
        scores = QUIET + [0.9] + [0.0] * 10 + [0.9]                  # second hit 0.88 s later
        self.assertEqual(len(detector(scores, cooldown_s=2.0).feed(steps(20))), 1)

    def test_patience_needs_hits_in_a_row(self):
        single = QUIET + [0.9, 0.1, 0.9, 0.1]
        self.assertEqual(detector(single, patience=2).feed(steps(10)), [])
        double = QUIET + [0.9, 0.1, 0.8, 0.6]
        found = detector(double, patience=2).feed(steps(10))
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0].at_s, 9 * STEP_S)
        self.assertAlmostEqual(found[0].probability, 0.8)            # best of the two hits, not the last

    def test_reset(self):
        wake = detector(QUIET + [0.9])
        wake.feed(np.zeros(STEP_SAMPLES + 100, dtype=np.float32))
        wake.reset()
        self.assertEqual(wake.steps, 0)
        self.assertEqual(len(wake._pending), 0)
        self.assertEqual(wake.model.resets, 2)                       # once at start, once now
        self.assertEqual(wake.features.resets, 2)


class FakeLib:
    """The few TFLite C functions the thread patch uses; records what it is called with."""

    def __init__(self):
        self.calls = []

        def options_create():
            self.calls.append("options")
            return "OPTIONS"

        def set_threads(options, count):
            self.calls.append(("threads", options, count))

        def interpreter_create(model, options):
            self.calls.append(("create", model, options))
            return "INTERPRETER"

        # plain functions, so the patch can set .argtypes / .restype on them like on ctypes functions
        self.TfLiteInterpreterOptionsCreate = options_create
        self.TfLiteInterpreterOptionsSetNumThreads = set_threads
        self.TfLiteInterpreterCreate = interpreter_create


def make_classes():
    """Like pyopen-wakeword: the base class loads the library, the subclass then creates an interpreter."""

    class Base:
        def __init__(self, path):
            self.lib = FakeLib()

    class Engine(Base):
        def __init__(self, path):
            Base.__init__(self, path)
            self.interpreter = self.lib.TfLiteInterpreterCreate("MODEL", None)    # no options, as in 1.1.0

    return Base, Engine


class TestThreadPatch(unittest.TestCase):
    def test_interpreter_gets_one_thread(self):
        base, engine = make_classes()
        limit_tflite_threads(base, 1)
        calls = engine("x.tflite").lib.calls
        self.assertEqual(calls, ["options", ("threads", "OPTIONS", 1), ("create", "MODEL", "OPTIONS")])

    def test_patching_twice_does_not_stack(self):
        base, engine = make_classes()
        limit_tflite_threads(base, 2)
        limit_tflite_threads(base, 1)
        calls = engine("x.tflite").lib.calls
        self.assertEqual(calls.count("options"), 1)
        self.assertIn(("threads", "OPTIONS", 1), calls)

    def test_none_restores_the_library_default(self):
        base, engine = make_classes()
        limit_tflite_threads(base, 1)
        limit_tflite_threads(base, None)
        self.assertEqual(engine("x.tflite").lib.calls, [("create", "MODEL", None)])

    def test_every_object_gets_its_own_options(self):
        base, engine = make_classes()
        limit_tflite_threads(base, 1)
        first, second = engine("a.tflite"), engine("b.tflite")
        self.assertEqual(first.lib.calls[-1], ("create", "MODEL", "OPTIONS"))
        self.assertEqual(second.lib.calls[-1], ("create", "MODEL", "OPTIONS"))


class FakeSession:
    """Like an onnxruntime InferenceSession: records every input, returns `output(input)`."""

    class Input:
        name = "input"

    def __init__(self, output):
        self.output = output
        self.inputs = []

    def get_inputs(self):
        return [self.Input()]

    def run(self, _names, feed):
        value = feed["input"]
        self.inputs.append(value.copy())
        return [self.output(value)]


def onnx_fakes():
    # mel: 8 frames whose value = mean of the audio it got; embedding: 96 x the mean of the last frame
    mel = FakeSession(lambda x: np.full((1, 1, 8, 32), x.mean(), dtype=np.float32))
    embedding = FakeSession(lambda x: np.full((1, 1, 1, 96), x[0, -1, 0, 0], dtype=np.float32))
    wake = FakeSession(lambda x: np.array([[x[0, -1, 0]]], dtype=np.float32))
    return mel, embedding, wake


def chunk(value: int) -> bytes:
    return np.full(STEP_SAMPLES, value, dtype=np.int16).tobytes()


class TestOnnxEngine(unittest.TestCase):
    def test_mel_sees_the_new_step_plus_480_earlier_samples(self):
        mel, embedding, _ = onnx_fakes()
        features = OnnxFeatures(mel=mel, embedding=embedding)
        list(features.process_streaming(chunk(100)))
        list(features.process_streaming(chunk(200)))
        last = mel.inputs[-1]
        self.assertEqual(last.shape, (1, 1760))
        self.assertTrue(np.all(last[0, :480] == 100) and np.all(last[0, 480:] == 200))

    def test_embedding_sees_the_last_76_frames(self):
        mel, embedding, _ = onnx_fakes()
        features = OnnxFeatures(mel=mel, embedding=embedding)
        (emb,) = list(features.process_streaming(chunk(100)))
        self.assertEqual(embedding.inputs[-1].shape, (1, 76, 32, 1))
        self.assertEqual(emb.shape, (1, 96))
        # newest 8 frames: mean of [480 x 0, 1280 x 100] / 10 + 2
        expected = (1280 * 100 / 1760) / 10 + 2
        self.assertAlmostEqual(float(embedding.inputs[-1][0, -1, 0, 0]), expected, places=3)
        self.assertAlmostEqual(float(embedding.inputs[-1][0, -9, 0, 0]), 2.0, places=3)   # silence before it

    def test_reset_brings_back_silence(self):
        mel, embedding, _ = onnx_fakes()
        features = OnnxFeatures(mel=mel, embedding=embedding)
        list(features.process_streaming(chunk(300)))
        features.reset()
        list(features.process_streaming(chunk(100)))
        self.assertTrue(np.all(mel.inputs[-1][0, :480] == 0))

    def test_wake_model_sees_the_last_16_embeddings(self):
        *_, wake = onnx_fakes()
        model = OnnxWakeModel(np.zeros((1, 96)), session=wake)
        for value in range(1, 21):
            (prob,) = list(model.process_streaming(np.full((1, 96), value / 100, dtype=np.float32)))
        self.assertEqual(wake.inputs[-1].shape, (1, 16, 96))
        self.assertAlmostEqual(prob, 0.20, places=5)                                    # the newest one
        self.assertAlmostEqual(float(wake.inputs[-1][0, 0, 0]), 0.05, places=5)         # 16 back
        model.reset()
        list(model.process_streaming(np.full((1, 96), 0.5, dtype=np.float32)))
        self.assertEqual(float(wake.inputs[-1][0, -2, 0]), 0.0)                          # silence again

    def test_unknown_engine(self):
        with self.assertRaises(ValueError):
            WakeWordDetector(engine="porcupine")


class FakeSTT:
    """Returns a fixed text and remembers the audio it got; text=None raises an error."""

    class Result:
        def __init__(self, text):
            self.text = text

    def __init__(self, text):
        self.text = text
        self.windows = []

    def transcribe(self, audio):
        self.windows.append(np.array(audio))
        if self.text is None:
            raise RuntimeError("stt broke")
        return self.Result(self.text)


def ramp(seconds: float) -> np.ndarray:
    """Audio whose sample i has the value i / 1e6: shows exactly which samples a window holds."""
    return (np.arange(int(seconds * SAMPLE_RATE)) / 1e6).astype(np.float32)


def two_stage(scores, text, **settings):
    return VerifiedWakeWord(detector(scores, cooldown_s=2.0), FakeSTT(text), **settings)


class TestSaysJarvis(unittest.TestCase):
    def test_words(self):
        for text in ["Hey Jarvis.", "hey, jarvis what time is it", "JARVIS!", "Jarvis's turn"]:
            self.assertTrue(says_jarvis(text), text)
        for text in ["Hey drivers.", "Hey Travis.", "", "service please", "hey jar of jam"]:
            self.assertFalse(says_jarvis(text), text)


class TestTwoStages(unittest.TestCase):
    def test_window_is_2_s_before_to_0_6_s_after_the_candidate(self):
        scores = QUIET + [0.0] * 30 + [0.9]                   # candidate at the end of step 36 = 2.88 s
        wake = two_stage(scores, "Hey Jarvis.")
        audio = ramp(5.0)
        verdicts = []
        for start in range(0, len(audio), 1600):
            verdicts += wake.feed(audio[start:start + 1600])
        self.assertEqual(len(verdicts), 1)
        verdict = verdicts[0]
        self.assertTrue(verdict.accepted)
        self.assertAlmostEqual(verdict.at_s, 36 * STEP_S)
        window = wake.stt.windows[0]
        self.assertEqual(len(window), int(2.6 * SAMPLE_RATE))
        self.assertAlmostEqual(float(window[0]), int(0.88 * SAMPLE_RATE) / 1e6, places=6)   # 2.88 - 2.0 s
        self.assertAlmostEqual(verdict.window_s, 2.6)

    def test_waits_for_the_audio_after_the_candidate(self):
        wake = two_stage(QUIET + [0.0] * 30 + [0.9], "Hey Jarvis.")
        audio = ramp(3.3)                                      # 2.88 + 0.6 = 3.48 s not reached yet
        self.assertEqual(wake.feed(audio), [])
        self.assertEqual(wake.stt.windows, [])
        later = wake.feed(np.zeros(int(0.3 * SAMPLE_RATE), dtype=np.float32))
        self.assertEqual(len(later), 1)

    def test_rejected_when_jarvis_is_not_heard(self):
        wake = two_stage(QUIET + [0.9], "Hey Travis.")
        verdicts = wake.feed(ramp(2.0))
        self.assertEqual([v.accepted for v in verdicts], [False])
        self.assertEqual(verdicts[0].text, "Hey Travis.")

    def test_stt_error_is_a_rejection(self):
        wake = two_stage(QUIET + [0.9], None)
        self.assertEqual([v.accepted for v in wake.feed(ramp(2.0))], [False])

    def test_finish_checks_what_is_still_waiting(self):
        wake = two_stage(QUIET + [0.0] * 30 + [0.9], "Jarvis")
        self.assertEqual(wake.feed(ramp(3.0)), [])
        verdicts = wake.finish()
        self.assertEqual(len(verdicts), 1)
        self.assertEqual(len(wake.stt.windows[0]), int(3.0 * SAMPLE_RATE) - int(0.88 * SAMPLE_RATE))
        self.assertEqual(wake.finish(), [])                     # nothing checked twice

    def test_window_waits_for_the_end_of_the_bump(self):
        # threshold 0.1: candidate at step 36 (2.88 s), probabilities stay >= 0.1 until step 39, then drop
        scores = QUIET + [0.0] * 30 + [0.3, 0.5, 0.9, 0.6, 0.0]
        wake = VerifiedWakeWord(detector(scores, threshold=0.1, cooldown_s=2.0), FakeSTT("Hey Jarvis."))
        audio = ramp(5.0)
        verdicts = []
        for start in range(0, len(audio), 1600):
            verdicts += wake.feed(audio[start:start + 1600])
        self.assertEqual(len(verdicts), 1)
        self.assertAlmostEqual(verdicts[0].at_s, 36 * STEP_S)
        # from 2.88 - 2.0 = 0.88 s to the end of the bump (step 39 = 3.12 s) + 0.6 s = 3.72 s
        self.assertAlmostEqual(len(wake.stt.windows[0]) / SAMPLE_RATE, 3.72 - 0.88, places=2)

    def test_a_long_bump_counts_1_s_at_most(self):
        scores = QUIET + [0.0] * 30 + [0.9] * 40                 # stays high for 3.2 s
        wake = VerifiedWakeWord(detector(scores, threshold=0.1, cooldown_s=5.0), FakeSTT("Hey Jarvis."))
        audio = ramp(6.0)
        verdicts = []
        for start in range(0, len(audio), 1600):
            verdicts += wake.feed(audio[start:start + 1600])
        self.assertEqual(len(verdicts), 1)
        self.assertAlmostEqual(len(wake.stt.windows[0]) / SAMPLE_RATE, 2.0 + 1.0 + 0.6, places=1)

    def test_reset_forgets_audio_and_candidates(self):
        wake = two_stage(QUIET + [0.0] * 30 + [0.9], "Jarvis")
        wake.feed(ramp(3.0))
        wake.reset()
        self.assertEqual(wake.finish(), [])
        self.assertEqual(wake.detector.steps, 0)


if __name__ == "__main__":
    unittest.main()

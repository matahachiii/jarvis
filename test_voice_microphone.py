"""
Unit tests for jarvis/voice/microphone.py: the loudness measurement used by the push-to-talk gate.
No microphone needed (sounddevice is imported, but no stream is opened).

Run:  python -m unittest test_voice_microphone
"""

import unittest

import numpy as np

from jarvis.voice.microphone import SILENCE_DB, Microphone, loudness_db, peak_db

RATE = 16_000


def sine(amplitude: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(RATE * seconds)) / RATE
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class TestLoudness(unittest.TestCase):
    def test_empty_and_silence(self):
        self.assertEqual(loudness_db(np.zeros(0)), SILENCE_DB)
        self.assertEqual(loudness_db(np.zeros(RATE)), SILENCE_DB)
        self.assertEqual(peak_db(np.zeros(0)), SILENCE_DB)

    def test_sine_level(self):
        # RMS of a sine = amplitude / sqrt(2): 0.5 -> 0.354 -> -9.0 dB
        self.assertAlmostEqual(loudness_db(sine(0.5)), -9.03, delta=0.1)
        self.assertAlmostEqual(peak_db(sine(0.5)), -6.02, delta=0.1)

    def test_ten_times_quieter_is_20_db_less(self):
        self.assertAlmostEqual(loudness_db(sine(0.5)) - loudness_db(sine(0.05)), 20.0, delta=0.1)

    def test_click_is_loud_as_peak_but_quiet_as_window(self):
        # Why the gate uses the loudest window: one loud sample (an Enter click) in 1 s of silence
        audio = np.zeros(RATE, dtype=np.float32)
        audio[RATE // 2] = 0.5
        self.assertAlmostEqual(peak_db(audio), -6.0, delta=0.1)
        self.assertLess(loudness_db(audio), -30)       # 0.5 / sqrt(800) -> -35 dB

    def test_loudest_window_wins(self):
        # 0.9 s of near-silence + 0.1 s of "speech": the speech decides
        audio = np.concatenate([sine(0.001, 0.9), sine(0.3, 0.1)])
        self.assertAlmostEqual(loudness_db(audio), loudness_db(sine(0.3)), delta=0.5)

    def test_shorter_than_one_window(self):
        self.assertAlmostEqual(loudness_db(sine(0.5, 0.01)), -9.03, delta=0.5)

    def test_microphone_shape_accepted(self):
        column = sine(0.5).reshape(-1, 1)               # (n, 1), like the sound driver delivers
        self.assertAlmostEqual(loudness_db(column), loudness_db(sine(0.5)), delta=0.01)


class TestMicrophone(unittest.TestCase):
    def test_stop_without_start_gives_empty_audio(self):
        mic = Microphone()
        self.assertFalse(mic.recording)
        audio = mic.stop()
        self.assertEqual(len(audio), 0)
        self.assertEqual(audio.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()

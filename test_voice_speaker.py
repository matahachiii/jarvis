"""
Unit tests for jarvis/voice/speaker.py (sentence splitting + sentence-by-sentence speaking).
Fake TTS and fake audio output only: no Kokoro, no sound card, no sound.

    python -m unittest test_voice_speaker
"""

import threading
import time
import unittest

import numpy as np

from jarvis.voice.speaker import SentenceSplitter, Speaker
from jarvis.voice.tts import TTS


def split_stream(chunks, **kwargs):
    """Feed chunks one by one (like the model streams) and return every sentence, flush included."""
    splitter = SentenceSplitter(**kwargs)
    sentences = []
    for chunk in chunks:
        sentences += splitter.feed(chunk)
    return sentences + splitter.flush()


class TestSentenceSplitter(unittest.TestCase):
    def test_sentences_across_chunks(self):
        splitter = SentenceSplitter()
        self.assertEqual(splitter.feed("Certainly, "), [])
        self.assertEqual(splitter.feed("sir. Spotify "), ["Certainly, sir."])
        self.assertEqual(splitter.feed("is paused. "), ["Spotify is paused."])
        self.assertEqual(splitter.flush(), [])

    def test_last_sentence_comes_with_flush(self):
        self.assertEqual(split_stream(["Hello, sir. ", "Anything ", "else"]),
                         ["Hello, sir.", "Anything else"])

    def test_question_exclamation_and_new_line(self):
        self.assertEqual(split_stream(["Shall I? ", "Yes! ", "Done\n", "Next line"]),
                         ["Shall I?", "Yes!", "Done", "Next line"])

    def test_no_cut_inside_numbers_or_after_abbreviations(self):
        self.assertEqual(split_stream(["Pi is 3.14 ", "and Mr. Smith ", "agrees. ", "Fine."], soft_words=0),
                         ["Pi is 3.14 and Mr. Smith agrees.", "Fine."])
        self.assertEqual(split_stream(["Fruit, e.g. apples. ", "Good."]),
                         ["Fruit, e.g. apples.", "Good."])

    def test_closing_quote_stays_with_its_sentence(self):
        self.assertEqual(split_stream(['He said "Hello." ', "Then he left."]),
                         ['He said "Hello."', "Then he left."])

    def test_short_first_comma_is_not_cut(self):
        self.assertEqual(split_stream(["Certainly, sir. ", "Done."]), ["Certainly, sir.", "Done."])

    def test_start_of_answer_is_cut_into_small_pieces(self):
        # real qwen3 answer from step 3.5 run 1 (first audio 1.08-1.20 s with whole sentences)
        answer = "An ETF, or exchange-traded fund, is a type of investment fund that is traded on stock exchanges, much like shares."
        self.assertEqual(split_stream([w + " " for w in answer.split(" ")]),
                         ["An ETF,", "or exchange-traded fund,", "is a type of investment fund",
                          "that is traded on stock exchanges, much like shares."])

    def test_cut_before_a_conjunction(self):
        # real qwen3 answer from step 3.5 run 1: 18 words without a usable comma -> 2.4 s to first audio
        answer = "Sir, the sky appears blue because molecules in the atmosphere scatter blue light more than other colours."
        self.assertEqual(split_stream([w + " " for w in answer.split(" ")]),
                         ["Sir, the sky appears blue",
                          "because molecules in the atmosphere scatter blue light more than other colours."])

    def test_dashes_and_colons_are_soft_breaks(self):
        self.assertEqual(split_stream(["Octopuses have three hearts, sir — two pump blood to the gills, and one pumps it on."]),
                         ["Octopuses have three hearts,", "sir — two pump blood to the gills,", "and one pumps it on."])
        self.assertEqual(split_stream(["Try the Pomodoro technique, sir: work for twenty-five minutes, then rest."]),
                         ["Try the Pomodoro technique,", "sir: work for twenty-five minutes,", "then rest."])

    def test_no_soft_cuts_after_the_first_words(self):
        sentence = "One two three four five six seven eight nine ten eleven twelve thirteen, fourteen and fifteen."
        self.assertEqual(split_stream([sentence], first_max_words=0), [sentence])
        # with the hard cut (default): only the first 6 words are split off, the rest stays whole
        self.assertEqual(split_stream([w + " " for w in sentence.split(" ")]),
                         ["One two three four five six",
                          "seven eight nine ten eleven twelve thirteen, fourteen and fifteen."])

    def test_hard_cut_long_first_piece(self):
        # real qwen3 answers from the step 6 done test (3.24 s and 2.33 s to first audio)
        answer = "Break your work into 25-minute focused sessions with a 5-minute break between, sir. This method helps."
        self.assertEqual(split_stream([w + " " for w in answer.split(" ")]),
                         ["Break your work into 25-minute focused", "sessions with a 5-minute break between,",
                          "sir.", "This method helps."])
        answer = "I'm afraid there's no such thing as octopices, sir. Octopuses are fascinating."
        self.assertEqual(split_stream([w + " " for w in answer.split(" ")])[:2],
                         ["I'm afraid there's no such thing", "as octopices,"])

    def test_hard_cut_never_leaves_one_word(self):
        # a 7-word first sentence: cutting after 6 would leave "song." alone -> keep it whole
        self.assertEqual(split_stream([w + " " for w in "Spotify is now playing your favourite song. Enjoy.".split(" ")]),
                         ["Spotify is now playing your favourite song.", "Enjoy."])

    def test_hard_cut_waits_for_enough_words(self):
        splitter = SentenceSplitter()
        pieces = []
        for word in "Break your work into short focused".split(" "):
            pieces += splitter.feed(word + " ")
        self.assertEqual(pieces, [])                    # 6 words: the sentence might still end at word 7
        pieces += splitter.feed("sessions ")
        self.assertEqual(pieces, [])                    # 7 words: still not sure 2 more words follow
        pieces += splitter.feed("with ")
        self.assertEqual(pieces, ["Break your work into short focused"])

    def test_hard_cut_only_for_the_first_piece(self):
        answer = ("Certainly, sir. Octopuses have three hearts and blue blood and they can change colour "
                  "in a fraction of a second.")
        pieces = split_stream([w + " " for w in answer.split(" ")])
        self.assertEqual(pieces[0], "Certainly, sir.")              # 1 word before the comma: no soft cut
        self.assertEqual(pieces[-1], "and they can change colour in a fraction of a second.")   # 11 words, whole

    def test_hard_cut_off_with_soft_cuts(self):
        sentence = "One two three four five six seven eight nine."
        self.assertEqual(split_stream([sentence + " "], soft_words=0), [sentence])

    def test_soft_cuts_can_be_switched_off(self):
        self.assertEqual(split_stream(["Spotify is now paused, and done."], soft_words=0),
                         ["Spotify is now paused, and done."])

    def test_commas_inside_numbers_are_not_breaks(self):
        self.assertEqual(split_stream(["It costs 1,234 euros, sir."]), ["It costs 1,234 euros,", "sir."])
        self.assertEqual(split_stream(["About 1,234 people."]), ["About 1,234 people."])

    def test_run_on_text_is_cut(self):
        sentences = split_stream(["word " * 100], max_chars=50)
        self.assertGreater(len(sentences), 1)
        self.assertTrue(all(len(s) <= 50 for s in sentences))
        self.assertEqual(" ".join(sentences).split(), ["word"] * 100)

    def test_blank_pieces_are_skipped(self):
        self.assertEqual(split_stream(["\n\n", "Hello.\n\n", "  "]), ["Hello."])


class FakeTTS(TTS):
    """Every sentence becomes 50 samples of its own value (0.1, 0.2, ...), so the play order is visible."""

    def __init__(self, delay_s: float = 0.0, fail_on: str | None = None):
        super().__init__({})
        self.delay_s = delay_s
        self.fail_on = fail_on
        self.calls = []

    @property
    def sample_rate(self) -> int:
        return 1000

    def _synthesize(self, text: str) -> np.ndarray:
        if self.fail_on and self.fail_on in text:
            raise ValueError("engine broke")
        time.sleep(self.delay_s)
        self.calls.append(text)
        return np.full(50, len(self.calls) / 10, dtype=np.float32)


class FakeStream:
    """Stands in for sd.OutputStream: a thread that calls the callback block after block and keeps the output."""

    def __init__(self, samplerate, channels, dtype, blocksize, callback, **kwargs):
        self.samplerate, self.channels, self.dtype, self.blocksize = samplerate, channels, dtype, blocksize
        self.callback = callback
        self.played = []
        self.latency = 0.0
        self.started = self.closed = self.aborted = False
        self._running = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.started = self._running = True
        self._thread.start()

    def _run(self):
        while self._running:
            out = np.ones((self.blocksize, 1), dtype=np.float32)   # garbage: the callback must overwrite it
            self.callback(out, self.blocksize, None, None)
            self.played.append(out[:, 0].copy())
            time.sleep(0.001)

    def stop(self):
        self._running = False
        self._thread.join()

    def abort(self):
        self.aborted = True
        self.stop()

    def close(self):
        self.closed = True

    def output(self) -> np.ndarray:
        return np.concatenate(self.played) if self.played else np.zeros(0)


def make_speaker(tts, **kwargs):
    streams = []

    def factory(**stream_kwargs):
        streams.append(FakeStream(**stream_kwargs))
        return streams[-1]

    return Speaker(tts, stream_factory=factory, **kwargs), streams


def feed_words(speaker, text):
    for word in text.split(" "):
        speaker.feed(word + " ")


class TestSpeaker(unittest.TestCase):
    def test_speaks_every_sentence_in_order(self):
        tts = FakeTTS(delay_s=0.005)
        speaker, streams = make_speaker(tts)
        feed_words(speaker, "Certainly, sir. Spotify is paused. Anything else")
        stats = speaker.finish()
        self.assertEqual(tts.calls, ["Certainly, sir.", "Spotify is paused.", "Anything else"])
        played = streams[0].output()
        expected = np.concatenate([np.full(50, v, dtype=np.float32) for v in (0.1, 0.2, 0.3)])
        np.testing.assert_allclose(played[played != 0], expected)   # silence only between and after
        self.assertEqual(stats["sentences"], 3)
        self.assertIsNotNone(stats["first_audio_s"])
        self.assertIsNotNone(stats["stream_open_s"])
        self.assertFalse(stats["stopped"])
        self.assertTrue(streams[0].closed)
        self.assertFalse(streams[0].aborted)

    def test_sentences_are_normalized_before_synthesis(self):
        tts = FakeTTS()
        speaker, _ = make_speaker(tts)
        feed_words(speaker, "The volume is at 40%.")
        speaker.finish()
        self.assertEqual(tts.calls, ["The volume is at forty percent."])
        self.assertEqual(speaker.sentences[0]["text"], "The volume is at 40%.")

    def test_stream_uses_the_engine_sample_rate(self):
        speaker, streams = make_speaker(FakeTTS())
        speaker.feed("Hello. ")
        speaker.finish()
        self.assertEqual((streams[0].samplerate, streams[0].channels, streams[0].dtype), (1000, 1, "float32"))

    def test_no_text_means_no_stream(self):
        speaker, streams = make_speaker(FakeTTS())
        speaker.feed("")
        speaker.feed("   ")
        stats = speaker.finish()
        self.assertEqual(streams, [])
        self.assertIsNone(stats["first_audio_s"])
        self.assertEqual(stats["sentences"], 0)

    def test_stop_silences_at_once_and_drops_the_rest(self):
        tts = FakeTTS(delay_s=0.02)
        speaker, streams = make_speaker(tts)
        feed_words(speaker, " ".join(f"Sentence number {i}." for i in range(10)))
        deadline = time.perf_counter() + 2
        while speaker.stats["first_audio_s"] is None and time.perf_counter() < deadline:
            time.sleep(0.001)
        speaker.stop()
        blocks_at_stop = len(streams[0].played)
        time.sleep(0.1)
        self.assertEqual(len(streams[0].played), blocks_at_stop)   # the stream really stopped
        self.assertTrue(streams[0].aborted and streams[0].closed)
        self.assertLess(len(tts.calls), 10)                        # the rest was never synthesized
        self.assertTrue(speaker.stats["stopped"])
        speaker._worker.join(timeout=1)
        self.assertFalse(speaker._worker.is_alive())               # the synthesis thread ended

    def test_feed_after_stop_is_ignored(self):
        tts = FakeTTS()
        speaker, _ = make_speaker(tts)
        speaker.stop()
        speaker.feed("Hello there. ")
        self.assertEqual(speaker.finish()["sentences"], 0)
        self.assertEqual(tts.calls, [])

    def test_tts_error_is_reported_by_finish(self):
        speaker, streams = make_speaker(FakeTTS(fail_on="boom"))
        feed_words(speaker, "Fine. Then boom.")
        with self.assertRaises(RuntimeError):
            speaker.finish()
        self.assertTrue(streams[0].closed)

    def test_finish_twice_and_stop_after_finish_are_harmless(self):
        speaker, _ = make_speaker(FakeTTS())
        speaker.feed("Hello. ")
        first = speaker.finish()
        self.assertEqual(speaker.finish()["sentences"], first["sentences"])
        speaker.stop()

    def test_overlap_next_sentence_is_ready_before_the_first_ends(self):
        # Sentence audio lasts 50 ms at 1000 Hz; synthesis takes 5 ms -> no gap once speaking has started
        speaker, _ = make_speaker(FakeTTS(delay_s=0.005), block_s=0.01)
        feed_words(speaker, "One. Two. Three. Four.")
        stats = speaker.finish()
        self.assertEqual(stats["sentences"], 4)
        self.assertLess(stats["gap_s"], 0.05)


class TestDrain(unittest.TestCase):
    """Step 5: drain() before a voice confirmation: everything said so far is PLAYED, the answer stays open."""

    def test_plays_everything_fed_so_far_and_keeps_the_answer_open(self):
        tts = FakeTTS(delay_s=0.005)
        speaker, streams = make_speaker(tts)
        feed_words(speaker, "Let me check")        # no full stop: only drain() makes it a piece
        speaker.drain()
        self.assertEqual(tts.calls, ["Let me check"])
        self.assertEqual(int(np.count_nonzero(streams[0].output())), 50)   # all of it already played
        self.assertFalse(streams[0].closed)
        feed_words(speaker, "Notes is closed.")      # the answer after the tool
        stats = speaker.finish()
        self.assertEqual(tts.calls, ["Let me check", "Notes is closed."])
        self.assertEqual(stats["sentences"], 2)
        self.assertEqual(len(streams), 1)          # one stream for the whole answer

    def test_the_pause_after_drain_is_not_a_gap(self):
        speaker, _ = make_speaker(FakeTTS())
        speaker.feed("Let me check. ")
        speaker.drain()
        time.sleep(0.3)                            # sir answers the confirmation, the tool runs
        speaker.feed("Done. ")
        stats = speaker.finish()
        # FakeStream counts 20 ms of audio per 1 ms of real time: the 0.3 s pause would be ~6 s of "gap"
        self.assertLess(stats["gap_s"], 1.0)

    def test_after_stop_returns_at_once(self):
        speaker, _ = make_speaker(FakeTTS(delay_s=0.5))
        speaker.feed("A long sentence. ")
        speaker.stop()
        start = time.perf_counter()
        speaker.drain()
        self.assertLess(time.perf_counter() - start, 0.1)

    def test_error_is_kept_for_finish(self):
        speaker, _ = make_speaker(FakeTTS(fail_on="boom"))
        speaker.feed("boom. ")
        speaker.drain()                            # does not raise and does not hang
        with self.assertRaises(RuntimeError):
            speaker.finish()


if __name__ == "__main__":
    unittest.main()

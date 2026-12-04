"""
Unit tests for jarvis/voice/confirm.py (Phase 3 step 5): the yes/no/unclear parser and the question.
Safety first: a "no" or an unclear answer must NEVER come out as "yes".

Run:  python -m unittest test_voice_confirm
"""

import unittest

from jarvis.voice.confirm import confirmation_question, is_clear_yes, parse_confirmation


class TestParser(unittest.TestCase):
    def assertDecision(self, texts, decision):
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(parse_confirmation(text).decision, decision)

    def test_clear_yes(self):
        self.assertDecision(["Yes.", "yes", "YES!", "Yeah, go ahead.", "Yep.", "Sure.", "Okay.", "OK",
                             "Do it.", "Go ahead.", "Go for it.", "Yes, please.", "Yes please, sir.",
                             "Of course.", "Absolutely.", "Yeah, sure.", "Yes, yes.", "Please do.",
                             "Yes, Jarvis.", "Oh yes.", "Yes, thank you."], "yes")

    def test_test_set_clips_as_written(self):
        # the confirmation clips 14-18 of the test set, as they were meant to be said
        self.assertEqual(parse_confirmation("Yes.").decision, "yes")
        self.assertEqual(parse_confirmation("Yeah, go ahead.").decision, "yes")
        self.assertEqual(parse_confirmation("No.").decision, "no")
        self.assertEqual(parse_confirmation("No, don't do that.").decision, "no")
        self.assertEqual(parse_confirmation("Hmm, I'm not sure.").decision, "unclear")

    def test_no(self):
        self.assertDecision(["No.", "no", "Nope.", "Nah.", "No, don't do that.", "Don't.", "Do not do it.",
                             "Stop!", "Cancel.", "Never.", "Wait.", "Hold on.", "No thank you.",
                             "Yes. No, wait.", "Don’t do it."], "no")   # also a curly apostrophe

    def test_doubt_is_never_yes(self):
        self.assertDecision(["Hmm, I'm not sure.", "I'm not sure.", "Not sure.", "Maybe.", "Perhaps.",
                             "I don't know.", "Um, yes.", "Yes, I think.", "I guess so.", "Probably.",
                             "Sure? Hmm."], "unclear")

    def test_extra_words_are_not_a_clear_yes(self):
        self.assertDecision(["Yes, but first open Safari.", "Quit Spotify instead.", "Yes, quit Spotify.",
                             "Go ahead and open Notes.", "Yesterday.", "Yes sir, and play music."], "unclear")

    def test_a_question_is_not_a_yes(self):
        self.assertDecision(["Yes?", "Do it?", "Sure?"], "unclear")

    def test_nothing_heard(self):
        self.assertDecision(["", "   ", "...", None], "unclear")
        self.assertEqual(parse_confirmation("").reason, "nothing heard")

    def test_only_polite_words(self):
        self.assertDecision(["Thank you.", "Sir.", "Jarvis?", "Please."], "unclear")

    def test_misheard_words_are_not_yes(self):
        # typical STT slips must never turn into a yes
        self.assertDecision(["Yesss", "Yet.", "Yes is.", "Know.", "Go.", "A head."], "unclear")

    def test_is_clear_yes(self):
        self.assertTrue(is_clear_yes("Yeah, go ahead."))
        self.assertFalse(is_clear_yes("Hmm, I'm not sure."))
        self.assertFalse(is_clear_yes("No."))


class TestQuestion(unittest.TestCase):
    def test_quit_app(self):
        self.assertEqual(confirmation_question("quit_app", {"app_name": "Notes"}), "Shall I quit Notes, sir?")

    def test_missing_argument_falls_back(self):
        self.assertEqual(confirmation_question("quit_app", {}), "Shall I run quit app, sir?")

    def test_unknown_tool(self):
        self.assertEqual(confirmation_question("delete_file", {"path": "x"}), "Shall I run delete file, sir?")


if __name__ == "__main__":
    unittest.main()

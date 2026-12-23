"""
Unit tests for the fact check (jarvis/core/facts.py) and its place in agent.run_turn. No LLM, no internet.

Run:  python -m unittest test_facts_unit
"""

import json
import random
import unittest
from unittest import mock

import jarvis.tools.research as r
from jarvis.core import facts
from jarvis.core.agent import run_turn
from jarvis.core.conversation import Conversation
from jarvis.core.facts import NOT_SEARCHED, UNSURE, ClaimGate, GroundedGate, HoldGate, needs_search, search_query
from jarvis.tools.registry import ToolResult
from test_agent import FakeBrain, call, make_registry

SAMMER = ("From websites: 1996 Ballon d'Or - Wikipedia: The 1996 Ballon d'Or was awarded to ... | Matthias Sammer - "
          "Wikipedia: Sammer himself was named Footballer of the Year (Germany) in both 1995 and 1996.")


class TestNeedsSearch(unittest.TestCase):
    def test_facts_and_requests(self):
        for question in ("Who won the Ballon d'Or in the year 1992?", "Ejavus, who won the Ballon d'Or in 1992?",
                         "And who won it in 1996?", "Can you tell me who founded Econopolis?", "Who's the CEO of Nvidia?",
                         "When did the Berlin Wall fall?", "How tall is Mount Everest?", "In 1998, who won the World Cup?",
                         "What is the capital of Australia?", "Which country won Euro 2004?", "What year was VUB founded?",
                         "Look up the football player, Najmedin El Halabi", "Lookup Transfer Market for Nashmedin",
                         "Search the web for how tall Mount Everest is.", "Do you know where Mozart was born?",
                         "Tell me who wrote Pride and Prejudice.", "What happened with the Belgian government this week?",
                         "What's happening in Kenya?", "What is the latest on the Brussels elections?"):
            self.assertTrue(needs_search(question), question)

    def test_everything_else(self):
        for question in ("What time is it?", "What day is it today?", "Who are you?", "Who is my thesis promotor?",
                         "When is my dentist appointment?", "What do I have tomorrow?", "How are my stocks doing?",
                         "Which of my stocks is doing best today?", "What's the weather tomorrow?", "Open Notes.",
                         "What happened to my stocks?", "What happened in my last meeting?", "What is happiness?",
                         "How many percent is 12 of 85?", "Explain what an ETF is in one sentence.", "Why is the sky blue?",
                         "Tell me a joke.", "Thanks, Jarvis.", "Search my files for thesis.", "Where is the file budget?",
                         "What is two plus two?", "How are you?", "Tell me a fun fact about octopuses.", "Which song is this?",
                         "Look up my agenda.", "How many days until Christmas?", "What's the volume?", "Turn it up a bit."):
            self.assertFalse(needs_search(question), question)

    def test_not_when_sir_told_it_himself(self):
        memory = "Memory (what sir asked you to remember):\n- Kris Boudt is the promotor of the thesis\nRule: founded facts."
        self.assertFalse(needs_search("Who is Kris Boudt?", memory))
        self.assertTrue(needs_search("Who founded Econopolis?", memory))        # the rule line does not count

    def test_query(self):
        self.assertEqual(search_query("Can you look up who won the 2022 World Cup?", []), "who won the 2022 World Cup?")
        self.assertEqual(search_query("Ejavus, who won the Ballon d'Or in 1992?", ["Hello"]), "who won the Ballon d'Or in 1992?")
        self.assertEqual(search_query("And in 1998?", ["Who won the Ballon d'Or in 1997?"]),
                         "Who won the Ballon d'Or in 1997? in 1998?")
        self.assertEqual(search_query("Look it up.", ["What can you tell me about Najmedin?"]),
                         "What can you tell me about Najmedin?")
        self.assertIsNone(search_query("Look it up.", []))


class TestInText(unittest.TestCase):
    def check(self, sentence, missing, source=SAMMER):
        self.assertEqual(facts.not_in_text(sentence, source), missing, sentence)

    def test_the_live_mistake(self):
        self.check("The 1996 Ballon d'Or was won by Marco van Basten, sir.", ["Marco", "Basten"])
        self.check("The 1996 Ballon d'Or was won by Matthias Sammer, sir.", [])
        self.check("The 1992 Ballon d'Or was won by Sammer.", ["1992"])

    def test_first_word(self):
        self.check("Unfortunately the text stops there, sir.", [])
        self.check("Marco van Basten won.", ["Basten"])
        self.check("Canberra, sir.", ["Canberra"])
        self.check("Michel Platini won it.", ["Michel", "Platini"])

    def test_other_spellings_are_the_same(self):
        self.check("A German, on 7 December, sir.", [], "Germany, Dec 7, 2020")
        self.check("The French and the Dutch, near Belgium.", [], "France, the Netherlands, Belgian")
        self.check("By Gabriel Garcia Marquez.", [], "Gabriel García Márquez")
        self.check("He is the CEO of Nvidia's team.", [], "NVIDIA chief executive")

    def test_numbers_in_words(self):
        for words, value in {"eight thousand eight hundred and forty-eight point eight six": 8848.86,
                             "twenty-nine thousand three hundred and eleven": 29311, "nineteen eighty-nine": 1989,
                             "twenty twenty-six": 2026, "two thousand and four": 2004, "sixty-seven million": 67e6,
                             "one hundred": 100, "forty-eight": 48, "fifteen": 15, "nineteen hundred": 1900}.items():
            self.assertEqual(facts.spoken_value(words), value, words)
        everest = "official height: 8,848.86 metres (29,031.7 feet)"
        feet = "twenty-nine thousand three hundred and eleven"
        self.check(f"It is {feet} feet, sir.", [feet], everest)
        self.check("It is twenty-nine thousand and thirty-one point seven feet.", [], everest)
        self.check("It is about twenty-nine thousand feet.", [], everest)
        self.check("It fell in nineteen eighty-nine.", [], "in 1989")
        self.check("It fell in nineteen ninety.", ["nineteen ninety"], "in 1989")
        self.check("On the twenty-third, hundreds of people, one of them famous.", [], "nothing")
        self.check("He wrote One Hundred Years of Solitude.", [], "Who wrote One Hundred Years of Solitude?")

    def test_only_the_second_number_is_wrong(self):
        everest = "8,848.86 metres (29,031.7 feet)"
        sentence = "Eight thousand eight hundred and forty-eight point eight six metres, or 29,311 feet, sir."
        self.assertEqual(stream(GroundedGate(everest), sentence, 1),
                         "Eight thousand eight hundred and forty-eight point eight six metres, sir.")
        self.assertEqual(stream(GroundedGate(everest), "It is 9,100 metres, or 29,031.7 feet, sir.", 1), UNSURE)
        self.assertEqual(stream(GroundedGate("x"), "It is Platini, or Zidane, sir.", 1), UNSURE)

    def test_numbers(self):
        self.check("It is 8,849 metres high.", [], "8,848.86 metres")
        self.check("It is 9,500 metres high.", ["9,500"], "8,848.86 metres")
        self.check("In 1997, sir.", ["1997"], "in 1996")          # within 1 percent, but a year must be exact
        self.check("There are 3 of them.", [], "three")


def stream(gate, text, seed):
    """Feed the text in random pieces."""
    rng, out, i = random.Random(seed), "", 0
    while i < len(text) and not gate.stop:
        step = rng.randint(1, 9)
        out += gate.feed(text[i:i + step])
        i += step
    return out + ("" if gate.stop == "not searched" else gate.finish(False))


class TestGates(unittest.TestCase):
    def test_normal_text_passes_unchanged(self):
        for text in ("Four, sir.", "Dr. Smith met J. K. Rowling at 3.5 km. After that he left! Was it late? Yes.",
                     "It is late, sir.\nGood night.", "No", "I looked at the sky. The search for life goes on."):
            for seed in range(20):
                gate = ClaimGate()
                self.assertEqual(stream(gate, text, seed), text)
                self.assertIsNone(gate.stop)
                gate = GroundedGate(text)
                self.assertEqual(stream(gate, text, seed), text)

    def test_claims_are_stopped_before_they_are_said(self):
        first = "I do not have information about that player. "
        for claim in ("After searching, no results indicate such a person.", "I searched the web and found nothing.",
                      "I've looked it up, sir.", "The search results show nothing.", "No results were found.",
                      "According to my search, it is Platini."):
            for seed in range(20):
                gate = ClaimGate()
                self.assertEqual(stream(gate, first + claim, seed), first, claim)
                self.assertEqual(gate.stop, "not searched")

    def test_hold(self):
        gate = HoldGate()
        self.assertEqual(gate.feed("Let me check."), "")
        self.assertEqual(gate.finish(True), "Let me check.")
        self.assertIsNone(gate.stop)
        gate = HoldGate()
        gate.feed("Platini.")
        self.assertEqual((gate.finish(False), gate.stop), ("", "not searched"))
        gate = HoldGate()
        gate.feed("The Ballon d'Or in 1992 was won by Michel Platini")
        self.assertEqual(gate.stop, "not searched")

    def test_grounded(self):
        for seed in range(20):
            self.assertEqual(stream(GroundedGate(SAMMER), "It was Marco van Basten, sir. He was great.", seed), UNSURE)
            self.assertEqual(stream(GroundedGate(SAMMER), "It was Matthias Sammer, sir. He beat Platini.", seed),
                             "It was Matthias Sammer, sir. ")


class TestInTheAgent(unittest.TestCase):
    def ask(self, question, script, result=SAMMER, earlier=(), **kwargs):
        registry, _ = make_registry()
        self.asked = []

        @registry.tool("Search.", {"question": ("string", "q")})
        def research(question):
            self.asked.append(question)
            return ToolResult(True, result)

        self.brain, self.conversation, shown = FakeBrain(script), Conversation("You are Jarvis."), []
        for user, answer in earlier:
            self.conversation.add_user(user)
            self.conversation.add_assistant(answer)
        self.conversation.add_user(question)
        turn = run_turn(self.brain, self.conversation, registry, on_text=shown.append, **kwargs)
        self.assertEqual("".join("".join(shown).split()), "".join(self.spoken(turn).split()), "heard is not what is stored")
        return turn

    def spoken(self, turn):
        texts = [m["content"] for m in self.conversation.history[self.start():] if m["role"] == "assistant" and m["content"]]
        self.assertEqual(texts[-1], turn.text)
        return " ".join(texts)

    def start(self):
        return max(i for i, m in enumerate(self.conversation.history) if m["role"] == "user")

    def test_a_fact_from_memory_becomes_a_search(self):
        turn = self.ask("Who won the Ballon d'Or in 1996?",
                        [("The Ballon d'Or in 1996 was won by Michel Platini, sir.", []), ("Matthias Sammer, sir.", [])])
        self.assertEqual(self.asked, ["Who won the Ballon d'Or in 1996?"])
        self.assertEqual((turn.text, turn.guard), ("Matthias Sammer, sir.", ["searched after all"]))
        self.assertEqual([m["role"] for m in self.conversation.history], ["user", "assistant", "tool", "assistant"])
        self.assertNotIn("Platini", json.dumps(self.conversation.messages))

    def test_the_model_searches_itself(self):
        turn = self.ask("Who won the Ballon d'Or in 1996?",
                        [("", [call("research", question="ballon 1996")]), ("Marco van Basten, sir.", [])])
        self.assertEqual((self.asked, turn.text), (["ballon 1996"], UNSURE))
        self.assertIn("Basten", turn.guard[0])

    def test_a_claimed_search_is_done_after_all(self):
        turn = self.ask("Tell me about the player Najmedin.",
                        [("I do not know him, sir. After searching, no results were found. Really.", []),
                         ("The results say nothing about him, sir.", [])], result="Nothing found.")
        self.assertEqual(len(self.asked), 1)
        self.assertEqual(turn.text, "The results say nothing about him, sir.")

    def test_claim_without_anything_to_search(self):
        turn = self.ask("Why?", [("After searching, I found nothing.", [])])
        self.assertEqual((self.asked, turn.text), ([], NOT_SEARCHED))

    def test_another_tool_is_left_alone(self):
        turn = self.ask("Which app is best?", [("One moment.", [call("get_time")]), ("It is 22:40, sir.", [])])
        self.assertEqual((self.asked, turn.text, turn.guard), ([], "It is 22:40, sir.", []))
        turn = self.ask("Who sings?", [("Let me check.", [call("get_time")]), ("It is late, sir.", [])])
        self.assertEqual((self.asked, turn.guard), ([], []))

    def test_small_talk_and_the_switch(self):
        self.assertEqual(self.ask("Tell me a joke.", [("A joke about Platini, sir.", [])]).text, "A joke about Platini, sir.")
        turn = self.ask("Who won in 1996?", [("Platini, sir.", [])], check_facts=False)
        self.assertEqual((self.asked, turn.text), ([], "Platini, sir."))


class TestWholePage(unittest.TestCase):
    URL = "https://en.wikipedia.org/wiki/1996_Ballon_d%27Or"
    PAGE = "The award is old. The 1996 Ballon d'Or was awarded to Matthias Sammer on 24 December 1996. Zebras run."

    def found(self, results, page=None):
        self.asked = []

        def download(url, timeout):
            self.asked.append(url)
            if "summary" in url:
                if isinstance(page, Exception):
                    raise page
                return json.dumps({"extract": page or self.PAGE}).encode()
            return json.dumps({"results": results}).encode()

        with mock.patch.object(r, "download", download):
            return r.searxng("Who won the Ballon d'Or in 1996?")

    def test_a_cut_off_wikipedia_snippet_is_completed(self):
        found = self.found([{"title": "T", "content": "Other."},
                            {"title": "W", "content": "It was awarded to ...", "url": self.URL}])
        self.assertEqual(found[0], ("T", "Other."))
        self.assertTrue(found[1][1].startswith("The 1996 Ballon d'Or was awarded to Matthias Sammer"), found)
        self.assertTrue(self.asked[1].endswith("/summary/1996_Ballon_d%27Or"), self.asked)

    def test_left_alone(self):
        for result in ({"content": "Complete.", "url": self.URL}, {"content": "Cut ...", "url": "https://x.org/wiki/A"},
                       {"content": "Cut ...", "url": "https://evil.org/en.wikipedia.org/wiki/A"}, {"content": "Cut ..."}):
            self.assertEqual(self.found([{"title": "T", **result}]), [("T", result["content"])])
            self.assertEqual(len(self.asked), 1)

    def test_wikipedia_does_not_answer(self):
        found = self.found([{"title": "W", "content": "Cut ...", "url": self.URL}], page=TimeoutError())
        self.assertEqual(found, [("W", "Cut ...")])

    def test_one_page_at_most_and_not_too_long(self):
        page = "The Ballon d'Or 1996 won. " * 40
        self.assertLessEqual(len(r.best_sentences("Ballon 1996", page, r.PAGE_CHARS)), r.PAGE_CHARS)
        self.found([{"title": "W", "content": "Cut ...", "url": self.URL}] * 3)
        self.assertEqual(len(self.asked), 2)


if __name__ == "__main__":
    unittest.main()

"""
Unit tests for Phase 5 step 1: long-term memory.

  - jarvis/memory/store.py: remember / forget / duplicates / limits / damaged file / prompt block
  - jarvis/tools/memory.py: the `memory` tool through the registry (as the model calls it)
  - the memory is a system message AFTER the example turns (Conversation(memory=...), set_memory())
  - chat_loop.answer(): swaps the memory AFTER a turn that changed it, logs it,
    tool lines carry agent + started (for the village); /memory

No LLM, no Mac actions: FakeBrain from test_agent; every store lives in a temporary folder,
so sir's real data/memory/memory.json is never touched.

Run:  python -m unittest test_memory_unit
"""

import contextlib
import io
import json
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest import mock

import jarvis.tools  # noqa: F401  (registers every tool, including memory)
import jarvis.tools.memory as memory_tool
from jarvis.core import chat_loop
from jarvis.core.config import load_config
from jarvis.core.conversation import Conversation, estimate_tokens
from jarvis.core.personality import load_system_prompt
from jarvis.memory.store import (RECALL_RULE, MemoryFileError, MemoryStore, key_words, memory_block)
from jarvis.tools.registry import registry
from test_agent import INTERRUPT, FakeBrain, call

TODAY = date(2026, 12, 13)
DEADLINE = "Sir's thesis deadline is the first of May."


class FakeLog:
    """Records log lines instead of writing a file."""

    def __init__(self):
        self.lines = []

    def log(self, role, text, **extra):
        self.lines.append({"role": role, "text": text, **extra})

    def events(self):
        return [line["text"] for line in self.lines if line["role"] == "event"]


class TempStore(unittest.TestCase):
    """Every test gets its own store in a temporary folder."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "memory" / "memory.json"
        self.store = MemoryStore(self.path, max_facts=5, max_chars=80, today=lambda: TODAY)

    def tearDown(self):
        self.folder.cleanup()

    def saved(self):
        return json.loads(self.path.read_text(encoding="utf-8"))["facts"]


# ============================================================ the store
class TestKeyWords(unittest.TestCase):

    def test_stop_words_and_plurals(self):
        self.assertEqual(key_words("Forget my thesis deadlines, please"), {"thesis", "deadline"})
        self.assertEqual(key_words("Sir’s dog is called Rex"), {"dog", "called", "rex"})
        self.assertEqual(key_words("the boss's bus status"), {"boss", "bus", "status"})   # not plurals
        self.assertEqual(key_words("it is that"), set())


class TestRemember(TempStore):

    def test_first_fact_creates_the_file(self):
        self.assertFalse(self.path.exists())
        message = self.store.remember("Sir's thesis deadline is the first of May")
        self.assertEqual(message, f"Saved to memory: {DEADLINE}")   # a full stop is added
        self.assertEqual(self.saved(), [{"fact": DEADLINE, "added": "2026-12-13"}])
        self.assertEqual(self.store.changes, 1)

    def test_extra_spaces_are_cleaned(self):
        self.store.remember("  Sir   likes  tea.  ")
        self.assertEqual(self.saved()[0]["fact"], "Sir likes tea.")

    def test_the_same_fact_twice_is_kept_once(self):
        self.store.remember(DEADLINE)
        message = self.store.remember("My thesis deadline is the first of May")
        self.assertEqual(message, f"Already in memory: {DEADLINE}")
        self.assertEqual(len(self.saved()), 1)
        self.assertEqual(self.store.changes, 1)   # nothing written the second time

    def test_too_long(self):
        with self.assertRaisesRegex(ValueError, "too long"):
            self.store.remember("word " * 30)
        self.assertFalse(self.path.exists())

    def test_nothing_to_remember(self):
        with self.assertRaisesRegex(ValueError, "nothing"):
            self.store.remember("that")

    def test_full(self):
        for number in range(5):
            self.store.remember(f"Fact number {number} about apples{number}")
        with self.assertRaisesRegex(ValueError, "full"):
            self.store.remember("One fact too many")
        self.assertEqual(len(self.saved()), 5)

    def test_no_temporary_files_left_behind(self):
        self.store.remember(DEADLINE)
        self.store.remember("Sir likes tea")
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["memory.json"])


class TestForget(TempStore):

    def setUp(self):
        super().setUp()
        for fact in [DEADLINE, "Sir's thesis promotor is Kris Boudt.", "Sir's favourite club is Union."]:
            self.store.remember(fact)

    def test_best_match_is_deleted(self):
        message = self.store.forget("my thesis deadline")
        self.assertEqual(message, f"Deleted from memory: {DEADLINE}")
        self.assertEqual([f["fact"] for f in self.saved()],
                         ["Sir's thesis promotor is Kris Boudt.", "Sir's favourite club is Union."])

    def test_plural_still_matches(self):
        self.store.forget("deadlines")
        self.assertNotIn(DEADLINE, [f["fact"] for f in self.saved()])

    def test_a_tie_deletes_nothing(self):
        with self.assertRaisesRegex(ValueError, "Several facts match") as caught:
            self.store.forget("thesis")
        self.assertIn("Kris Boudt", str(caught.exception))
        self.assertEqual(len(self.saved()), 3)

    def test_no_match_deletes_nothing(self):
        changes = self.store.changes
        with self.assertRaisesRegex(ValueError, "Nothing in memory matches 'dog'"):
            self.store.forget("dog")
        self.assertEqual(len(self.saved()), 3)
        self.assertEqual(self.store.changes, changes)

    def test_empty_memory(self):
        empty = MemoryStore(Path(self.folder.name) / "other.json")
        with self.assertRaisesRegex(ValueError, "empty"):
            empty.forget("anything")


class TestDamagedFile(TempStore):

    def setUp(self):
        super().setUp()
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{ this is not json", encoding="utf-8")

    def test_reading_fails_clearly(self):
        with self.assertRaises(MemoryFileError):
            self.store.facts()

    def test_remember_never_overwrites_a_damaged_file(self):
        with self.assertRaises(MemoryFileError):
            self.store.remember("Sir likes tea")
        self.assertEqual(self.path.read_text(encoding="utf-8"), "{ this is not json")

    def test_wrong_format(self):
        self.path.write_text(json.dumps({"facts": ["just text"]}), encoding="utf-8")
        with self.assertRaises(MemoryFileError):
            self.store.facts()

    def test_prompt_block_warns_instead_of_crashing(self):
        block = self.store.prompt_block()
        self.assertIn("could not be read", block)
        self.assertIn(RECALL_RULE, block)


class TestMemoryBlock(unittest.TestCase):

    def test_empty(self):
        block = memory_block([])
        self.assertTrue(block.startswith("Memory: sir has not asked you to remember anything yet."))
        self.assertTrue(block.endswith(RECALL_RULE))

    def test_facts_without_dates(self):
        block = memory_block([{"fact": DEADLINE, "added": "2026-12-13"}])
        self.assertIn(f"- {DEADLINE}\n", block)
        self.assertNotIn("2026", block)   # dates only where they matter: tokens are precious

    def test_relative_day_gets_the_date(self):
        block = memory_block([{"fact": "Sir sees the dentist next Friday.", "added": "2026-12-13"}])
        self.assertIn("- Sir sees the dentist next Friday. (said on 13 Dec 2026)", block)

    def test_twenty_short_facts_estimate(self):
        """Estimate only (chars/4): the real token count comes from Ollama in test_memory.py."""
        facts = [{"fact": f"Sir's friend number {n} is called Alexander.", "added": "2026-12-13"}
                 for n in range(20)]
        cost = estimate_tokens(memory_block(facts)) - estimate_tokens(memory_block([]))
        self.assertLess(cost, 260)


# ============================================================ the tool
class TestMemoryTool(TempStore):

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(memory_tool, "store", self.store)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_registered_for_the_memory_agent(self):
        tool = registry.get("memory")
        self.assertEqual(tool.agent, "memory")
        self.assertEqual(tool.risk, "safe")   # agreed: forget needs no y/N, the result names what was deleted
        schema = tool.schema()["function"]["parameters"]
        self.assertEqual(schema["properties"]["action"]["enum"], ["remember", "forget"])
        self.assertEqual(schema["required"], ["action", "fact"])

    def test_remember_then_forget(self):
        result = registry.execute("memory", {"action": "remember", "fact": DEADLINE})
        self.assertTrue(result.success)
        self.assertEqual(len(self.saved()), 1)
        result = registry.execute("memory", {"action": "forget", "fact": "thesis deadline"})
        self.assertTrue(result.success)
        self.assertIn("Deleted from memory", result.message)
        self.assertEqual(self.saved(), [])

    def test_refusal_is_a_failed_result(self):
        result = registry.execute("memory", {"action": "forget", "fact": "dog"})
        self.assertFalse(result.success)
        self.assertIn("empty", result.message)

    def test_unknown_action_is_rejected_by_the_registry(self):
        result = registry.execute("memory", {"action": "recall", "fact": "x"})
        self.assertFalse(result.success)
        self.assertFalse(self.path.exists())

    def test_damaged_file(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("[", encoding="utf-8")
        result = registry.execute("memory", {"action": "remember", "fact": "Sir likes tea"})
        self.assertFalse(result.success)
        self.assertIn("Nothing was changed", result.message)


# ============================================================ prompt and conversation
class TestMemoryPlacement(TempStore):
    """The memory is a system message AFTER the example turns (tuning attempt 1: keeps Ollama's cache)."""

    def test_system_prompt_has_no_memory(self):
        prompt = load_system_prompt(load_config())
        self.assertNotIn("{memory}", prompt)
        self.assertNotIn("Memory", prompt)
        self.assertIn("Save something to memory only when sir explicitly asks", prompt)

    def test_create_conversation_reads_the_store(self):
        self.store.remember(DEADLINE)
        with mock.patch.object(memory_tool, "store", self.store):
            conv = chat_loop.create_conversation(load_config())
        roles = [m["role"] for m in conv.messages]
        n_examples = len(conv.examples)
        self.assertEqual(roles[0], "system")
        self.assertEqual(roles[n_examples + 1], "system")                  # right after the examples
        self.assertIn(f"- {DEADLINE}", conv.messages[n_examples + 1]["content"])
        self.assertEqual(len(conv.messages), n_examples + 2)

    def test_no_memory_no_message(self):
        conv = Conversation("sys", examples=[{"role": "user", "content": "hi"}])
        self.assertEqual([m["role"] for m in conv.messages], ["system", "user"])


class TestSetMemory(unittest.TestCase):

    def test_order_and_history_kept(self):
        conv = Conversation("sys", examples=[{"role": "user", "content": "example"}], memory="Memory: none.")
        conv.add_user("Hello")
        conv.add_assistant("Good evening, sir.")
        conv.set_memory("Memory: tea.")
        self.assertEqual([m["content"] for m in conv.messages],
                         ["sys", "example", "Memory: tea.", "Hello", "Good evening, sir."])
        self.assertEqual(conv.memory["tokens"], estimate_tokens("Memory: tea."))

    def test_memory_counts_in_the_budget_and_is_never_trimmed(self):
        conv = Conversation("x" * 400, context_length=600, max_tokens=100, safety_margin=0, memory="m")
        for n in range(3):
            conv.add_user("q" * 100)
            conv.add_assistant("a" * 100)
        conv.set_memory("m" * 1200)
        self.assertLessEqual(conv.total_tokens(), conv.budget)
        self.assertGreater(conv.dropped_turns, 0)
        self.assertEqual(conv.messages[1]["content"], "m" * 1200)

    def test_calibration_counts_the_memory(self):
        """Ollama's real prompt count minus our estimate is parked on the system prompt, memory included."""
        conv = Conversation("x" * 400, memory="m" * 400)
        conv.add_user("Hello")
        sent = conv.total_tokens()
        conv.add_assistant("Hi.", {"prompt_tokens": sent + 30, "output_tokens": 2})
        self.assertEqual(conv.system["tokens"], estimate_tokens("x" * 400) + 30)


# ============================================================ the chat loop
class TestAnswerRefreshesMemory(TempStore):

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(memory_tool, "store", self.store)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.conv = Conversation("You are Jarvis.", memory=self.store.prompt_block())
        self.log = FakeLog()

    def memory_text(self):
        return self.conv.memory["content"]

    def answer(self, script, user):
        self.brain = FakeBrain(script)
        self.conv.add_user(user)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            chat_loop.answer(self.brain, self.conv, registry, "Jarvis", self.log)
        return out.getvalue()

    def test_remember_updates_the_memory_after_the_turn(self):
        before = self.memory_text()
        shown = self.answer([("", [call("memory", action="remember", fact=DEADLINE)]),
                             ("Noted, sir.", [])], user="Remember that my thesis deadline is the first of May.")
        # during the turn the memory was NOT changed yet (the answer still used Ollama's cache)
        self.assertEqual(self.brain.sent[1]["messages"][1]["content"], before)
        # after the turn it is, and the system prompt itself is untouched
        self.assertIn(f"- {DEADLINE}", self.memory_text())
        self.assertEqual(self.conv.messages[0]["content"], "You are Jarvis.")
        self.assertIn("memory refreshed", self.log.events())
        self.assertIn("[memory] updated: 1 fact(s)", shown)
        self.assertEqual([m["role"] for m in self.conv.history], ["user", "assistant", "tool", "assistant"])

    def test_turn_without_memory_changes_nothing(self):
        before = self.memory_text()
        self.answer([("Good evening, sir.", [])], user="Good evening.")
        self.assertEqual(self.memory_text(), before)
        self.assertNotIn("memory refreshed", self.log.events())

    def test_failed_memory_call_changes_nothing(self):
        before = self.memory_text()
        self.answer([("", [call("memory", action="forget", fact="dog")]), ("Nothing to forget, sir.", [])],
                    user="Forget my dog.")
        self.assertEqual(self.memory_text(), before)
        self.assertNotIn("memory refreshed", self.log.events())

    def test_interrupted_turn_still_refreshes(self):
        """Control+C after the tool ran: the turn is undone, but the fact WAS saved, so the memory must show it."""
        self.answer([("", [call("memory", action="remember", fact=DEADLINE)]), INTERRUPT],
                    user="Remember that my thesis deadline is the first of May.")
        self.assertEqual(self.conv.history, [])
        self.assertIn(DEADLINE, self.memory_text())

    def test_forget_removes_it(self):
        self.store.remember(DEADLINE)
        self.conv.set_memory(self.store.prompt_block())
        self.answer([("", [call("memory", action="forget", fact="thesis deadline")]), ("Forgotten, sir.", [])],
                    user="Forget my thesis deadline.")
        self.assertNotIn(DEADLINE, self.memory_text())
        self.assertTrue(self.memory_text().startswith("Memory: sir has not asked you to remember anything yet."))

    def test_tool_line_has_agent_and_start_time(self):
        self.answer([("", [call("memory", action="remember", fact=DEADLINE)]), ("Noted, sir.", [])],
                    user="Remember that my thesis deadline is the first of May.")
        line = next(entry for entry in self.log.lines if entry["role"] == "tool")
        self.assertEqual(line["agent"], "memory")
        self.assertEqual(line["tool"], "memory")
        self.assertTrue(line["success"])
        started = datetime.fromisoformat(line["started"])
        self.assertLess(abs((datetime.now() - started).total_seconds()), 5)

    def test_refresh_error_never_crashes_jarvis(self):
        with mock.patch.object(chat_loop, "refresh_memory", side_effect=RuntimeError("boom")):
            self.answer([("", [call("memory", action="remember", fact=DEADLINE)]), ("Noted, sir.", [])],
                        user="Remember that my thesis deadline is the first of May.")
        self.assertIn("memory refresh failed: boom", self.log.events())


class TestMemoryCommand(TempStore):

    def test_lists_the_facts(self):
        self.store.remember(DEADLINE)
        with mock.patch.object(memory_tool, "store", self.store), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            keep_going = chat_loop.handle_command("/memory", None, Conversation("x"), registry, FakeLog())
        self.assertTrue(keep_going)
        self.assertIn("1 of 5 facts", out.getvalue())
        self.assertIn(f"1. {DEADLINE}  (saved 2026-12-13)", out.getvalue())

    def test_damaged_file(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("[", encoding="utf-8")
        with mock.patch.object(memory_tool, "store", self.store), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            chat_loop.handle_command("/memory", None, Conversation("x"), registry, FakeLog())
        self.assertIn("could not be read", out.getvalue())

    def test_help_mentions_it(self):
        self.assertIn("/memory", chat_loop.HELP)


if __name__ == "__main__":
    unittest.main()

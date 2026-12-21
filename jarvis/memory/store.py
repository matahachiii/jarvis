"""
Long-term memory (Phase 5 step 1): facts sir EXPLICITLY asked Jarvis to remember.

Stored in data/memory/memory.json (git-ignored, never leaves the Mac), for example:

    {"facts": [{"fact": "Sir's thesis deadline is the first of May.", "added": "2026-12-13"}]}

Only the `memory` tool (jarvis/tools/memory.py) writes here, and the model is told to use it
only when sir says "remember ..." or "forget ...": Jarvis never stores things on his own.
Recalling needs NO tool: every fact is in the system prompt (memory_block), so the model simply
knows it. That is faster and more reliable for a 4B model than an extra tool call.

The file is read on every use (it is tiny), so two Jarvis windows never see a stale copy, and it
is written atomically (temporary file + rename), so a crash can never leave half a file behind.
"""

import contextlib
import json
import os
import re
import tempfile
from datetime import date
from pathlib import Path

from jarvis.core.config import PROJECT_ROOT

DEFAULT_PATH = Path(PROJECT_ROOT) / "data" / "memory" / "memory.json"
MAX_FACTS = 30          # 20 short facts ~200 tokens; every token here is lost for the conversation history
MAX_FACT_CHARS = 150    # one short sentence

# Words that say nothing about WHICH fact is meant: "forget my thesis deadline" -> {thesis, deadline}
STOP_WORDS = {
    "a", "an", "the", "my", "me", "i", "i'm", "im", "is", "are", "was", "were", "be", "been", "am",
    "that", "this", "these", "those", "it", "its", "to", "of", "and", "or", "in", "on", "at", "for",
    "with", "by", "from", "as", "about", "sir", "s", "his", "he", "him", "your", "you", "please",
    "remember", "forget", "fact", "facts", "what", "which", "who", "do", "does", "did", "has", "have",
    "had", "will", "would", "can", "could", "now", "also", "just", "all", "any", "some", "there",
}

# A fact with one of these words only makes sense together with the day it was said ("next Friday")
RELATIVE_TIME = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|next|last|this (week|weekend|month|year|morning|afternoon|evening)"
    r"|in \w+ (days?|weeks?|months?|years?))\b", re.IGNORECASE)

# Known limitation (Phase 5 step 1): with this rule a mere statement ("My sister's name is Sarah.") often gets
# "I don't know" or a false "I'll remember that" (nothing IS saved). Tuning attempt 2 (an extra sentence) and
# attempt 3 (an example turn) both scored 0/3, so this attempt-1 wording stays. See README "Known limitations".
# Phase 6 (research agent): this rule is the last thing before sir's question, and the 4B model also applied it to
# facts that are NOT about sir: "Who founded Econopolis?" -> "I don't know" 0/3, the same question without the rule
# 3/3 research (diag_research_recall.py). So one sentence sends other unknown facts to the research tool.
RECALL_RULE = ("If sir asks about himself and the answer is neither in this memory nor earlier in the "
               "conversation, say plainly that you don't know; never guess. "
               "For other facts you do not know, use the research tool.")


class MemoryFileError(Exception):
    """memory.json exists but cannot be read (damaged or edited by hand)."""


# ------------------------------------------------------------ helpers
def key_words(text: str) -> set[str]:
    """The words that identify a fact: lowercase, without stop words, plural 's' removed."""
    words = re.findall(r"[a-z0-9']+", text.lower().replace("’", "'"))
    keys = set()
    for word in words:
        word = word.strip("'").removesuffix("'s")
        if not word or word in STOP_WORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "is", "us")):
            word = word[:-1]                      # deadlines -> deadline (but thesis, bus, boss stay)
        keys.add(word)
    return keys


def format_day(iso_day: str) -> str:
    """'2026-12-13' -> '13 Dec 2026' (short: every token counts). Unreadable dates stay as they are."""
    try:
        day = date.fromisoformat(iso_day)
    except (TypeError, ValueError):
        return str(iso_day)
    return f"{day.day} {day:%b %Y}"


def memory_block(facts: list[dict]) -> str:
    """The memory section of the system prompt. The saved date is only shown where it matters."""
    if facts:
        lines = ["Memory (what sir asked you to remember):"]
        for item in facts:
            when = f" (said on {format_day(item.get('added'))})" if RELATIVE_TIME.search(item["fact"]) else ""
            lines.append(f"- {item['fact']}{when}")
    else:
        lines = ["Memory: sir has not asked you to remember anything yet."]
    lines.append(RECALL_RULE)
    return "\n".join(lines)


# ------------------------------------------------------------ the store
class MemoryStore:
    """Reads and writes memory.json. remember()/forget() return a message, or raise ValueError with the reason."""

    def __init__(self, path: str | Path = DEFAULT_PATH, max_facts: int = MAX_FACTS,
                 max_chars: int = MAX_FACT_CHARS, today=date.today):
        self.path = Path(path)
        self.max_facts = max_facts
        self.max_chars = max_chars
        self._today = today      # a function, so tests can pin the date
        self.changes = 0         # +1 after every write: the chat loop uses it to know the prompt must be rebuilt

    def facts(self) -> list[dict]:
        """All saved facts, oldest first. An empty list if the file does not exist yet."""
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:          # ValueError includes a broken JSON file
            raise MemoryFileError(f"The memory file could not be read ({error}).") from None
        facts = data.get("facts") if isinstance(data, dict) else None
        if not isinstance(facts, list) or not all(isinstance(f, dict) and isinstance(f.get("fact"), str)
                                                   for f in facts):
            raise MemoryFileError("The memory file has an unexpected format.")
        return facts

    def prompt_block(self) -> str:
        """memory_block() of the saved facts; a damaged file gives a short warning instead of crashing Jarvis."""
        try:
            return memory_block(self.facts())
        except MemoryFileError:
            return "Memory: the memory file could not be read.\n" + RECALL_RULE

    def _save(self, facts: list[dict]) -> None:
        """Write to a temporary file next to memory.json, then swap it in (atomic: all or nothing)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".memory-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as f:
                json.dump({"facts": facts}, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(temporary, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise
        self.changes += 1

    def remember(self, fact: str) -> str:
        """Add one fact. Saying the same thing twice keeps one copy."""
        fact = " ".join(str(fact).split())
        if len(fact) > self.max_chars:
            raise ValueError(f"That is too long to remember: keep it under {self.max_chars} characters.")
        if not key_words(fact):
            raise ValueError("There is nothing in that to remember.")
        if not fact.endswith((".", "!", "?")):
            fact += "."
        facts = self.facts()
        for item in facts:
            if key_words(item["fact"]) == key_words(fact):
                return f"Already in memory: {item['fact']}"
        if len(facts) >= self.max_facts:
            raise ValueError(f"The memory is full ({self.max_facts} facts): sir must ask you to forget "
                             f"something first. Nothing was saved.")
        facts.append({"fact": fact, "added": self._today().isoformat()})
        self._save(facts)
        return f"Saved to memory: {fact}"

    def forget(self, description: str) -> str:
        """Delete the ONE fact that shares the most key words with the description; a tie deletes nothing."""
        facts = self.facts()
        if not facts:
            raise ValueError("The memory is empty, so there was nothing to forget.")
        wanted = key_words(description)
        scores = [len(wanted & key_words(item["fact"])) for item in facts]
        best = max(scores)
        if best == 0:
            raise ValueError(f"Nothing in memory matches '{description}'. Nothing was deleted.")
        matches = [item for item, score in zip(facts, scores) if score == best]
        if len(matches) > 1:
            listed = " / ".join(item["fact"] for item in matches)
            raise ValueError(f"Several facts match '{description}': {listed} Nothing was deleted; "
                             f"ask sir which one he means.")
        facts.remove(matches[0])
        self._save(facts)
        return f"Deleted from memory: {matches[0]['fact']}"

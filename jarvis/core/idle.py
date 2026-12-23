"""
Tidying up while sir is quiet (Phase 4 step 3, always-on mode).

The prompt has room for only 2-3 turns of history. Once it is full, a new question pushes out the oldest turn; Ollama
can then no longer reuse what it had read and reads the rest again WHILE SIR WAITS (first token 0.4 -> 2.8-3.7 s,
23 Dec 2026). IdleTidy does that work right after an answer instead: it makes room for the next question, and lets
Ollama read the new prompt in the background (one token, thrown away). The same after a remember/forget, which
changes the prompt too.

A question that comes sooner simply waits for the rest of that reading: never more work than before.
"""

import threading
import time

ROOM_TOKENS = 250      # a question + a tool call + a normal tool result (market and research: ~150)


class IdleTidy:
    """Call after_turn() when Jarvis has finished an answer. Never raises: this may only ever save time."""

    def __init__(self, brain, tools, conversation, room: int = ROOM_TOKENS):
        self.brain, self.tools, self.conversation, self.room = brain, tools, conversation, room
        self._memory = conversation.memory          # the memory Ollama has already read
        self._thread = None
        self.last_s = None                          # how long the last background reading took

    def after_turn(self) -> int | None:
        """Make room and re-read in the background if the prompt changed. Turns dropped, or None = nothing to do."""
        dropped = self.conversation.make_room(self.room)
        memory_changed = self.conversation.memory is not self._memory
        self._memory = self.conversation.memory
        if not dropped and not memory_changed:
            return None
        messages = self.conversation.messages       # a copy: the next question may already be added meanwhile
        self._thread = threading.Thread(target=self._read, args=(messages,), daemon=True)
        self._thread.start()
        return dropped

    def _read(self, messages: list[dict]) -> None:
        start = time.perf_counter()
        try:
            self.brain.warm_up(messages, tools=self.tools.schemas() or None)
            self.last_s = time.perf_counter() - start
        except Exception:                           # e.g. Ollama is gone: the next question will say so
            self.last_s = None

    def wait(self, timeout_s: float | None = None) -> None:
        """For tests: until the background reading is done."""
        if self._thread is not None:
            self._thread.join(timeout_s)

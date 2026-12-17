"""
Memory tool (Phase 5 step 1): sir can ask Jarvis to remember or forget a fact.

One tool with two actions (like `volume`), so it costs only one tool definition in the prompt.
The facts live in data/memory/memory.json (jarvis/memory/store.py). Recalling needs no tool:
the saved facts are part of the system prompt, and the chat loop rebuilds that prompt after
every change (chat_loop.answer -> refresh_memory).

Touches the real system: only data/memory/memory.json. Nothing leaves the Mac.
"""

from jarvis.memory.store import MemoryFileError, MemoryStore
from jarvis.tools.registry import ToolResult, tool

# The store Jarvis uses. Tests swap it for a store in a temporary folder:
#     import jarvis.tools.memory as memory_tool;  memory_tool.store = MemoryStore(tmp_path)
store = MemoryStore()


@tool("Save or delete a fact about sir, ONLY when he explicitly asks you to remember or forget something. "
      "Never use it for things he merely mentions. Saved facts are already in your Memory section, "
      "so you never need this tool to recall them.",
      {"action": ("string", "remember or forget", ["remember", "forget"]),
       "fact": ("string", "remember: one short sentence, e.g. Sir's thesis deadline is the first of May. "
                          "forget: a few words naming the fact, e.g. thesis deadline")},
      agent="memory")
def memory(action, fact):
    try:
        if action == "remember":
            return ToolResult(True, store.remember(fact))
        return ToolResult(True, store.forget(fact))
    except ValueError as refusal:
        return ToolResult(False, str(refusal))
    except MemoryFileError as error:
        return ToolResult(False, f"{error} Nothing was changed.")

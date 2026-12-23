"""
The agent loop: answer one user turn, calling tools when the model asks for them.

    brain (with tools) -> tool calls? -> execute them, add the results -> brain again ...
    -> final answer, streamed through StreamCleaner

Used by the chat loop and by the tests, so both run exactly the same code.
How text, tool calls and confirmations are shown is up to the caller (callbacks),
so this file knows nothing about the terminal (or, in Phase 3, the voice).

Facts (23 Dec 2026): a question about a fact is searched, not answered from the model's memory, and after a search only
names and numbers that are in the search text are said. The gates in jarvis/core/facts.py sit between the model and sir.

Safety-critical outcomes are not left to the model's wording: when sir declines every
action of a round, the answer is a fixed sentence (the model once invented a reason).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field

from jarvis.core.conversation import Conversation
from jarvis.core.facts import (NOT_SEARCHED, ClaimGate, GroundedGate, HoldGate, PassGate, needs_search,
                               search_query)
from jarvis.core.text_cleaner import StreamCleaner, clean_for_speech
from jarvis.tools.registry import Tool, ToolRegistry, ToolResult

MAX_TOOL_ROUNDS = 5   # tool rounds per user turn; after that the model must answer
CAP_MESSAGE = "I'm afraid I couldn't finish that, sir."
DECLINED_MESSAGE = "Very well, sir. Nothing was done."


def _noop(*args, **kwargs) -> None:
    """Default callback: do nothing."""


@dataclass
class ToolRun:
    """One executed (or refused) tool call."""

    name: str
    arguments: dict
    result: ToolResult


@dataclass
class TurnResult:
    """Everything that happened in one user turn."""

    text: str                                   # final answer, cleaned for speech
    raw: str                                    # final answer as the model wrote it
    stats: dict                                 # stats of the last brain call
    tool_runs: list[ToolRun] = field(default_factory=list)
    rounds: int = 0                             # brain calls in this turn
    capped: bool = False                        # True if the round cap stopped the model
    declined: bool = False                      # True if sir declined every action of a round
    guard: list[str] = field(default_factory=list)   # what the fact check did, for the session log


def format_tool_result(result: ToolResult) -> str:
    """What the model reads back: an explicit status, so it can never mistake a failure for success."""
    return f"{'SUCCESS' if result.success else 'FAILED'}: {result.message}"


def _get(obj, key):
    """Read a field from a dict or from an object (Ollama returns objects, tests use dicts)."""
    return obj[key] if isinstance(obj, dict) else getattr(obj, key)


def _parse_calls(tool_calls) -> list[dict]:
    """Turn the brain's tool calls into plain {"name", "arguments"} dicts."""
    calls = []
    for tool_call in tool_calls:
        function = _get(tool_call, "function")
        arguments = _get(function, "arguments") or {}
        if isinstance(arguments, str):          # some APIs send the arguments as a JSON string
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                pass                            # registry.execute() will reject it with a clear message
        calls.append({"name": _get(function, "name"),
                      "arguments": dict(arguments) if isinstance(arguments, dict) else arguments})
    return calls


def _users(conversation: Conversation) -> list[str]:
    """What sir said in this conversation, oldest first; the last one is the current question."""
    return [m["content"] for m in conversation.history if m["role"] == "user"]


def _source(conversation: Conversation) -> str:
    """Everything a fact may come from: the tool results still in the conversation, sir's words, his memory."""
    memory = conversation.memory["content"] if conversation.memory else ""
    return " \n ".join([m["content"] for m in conversation.history if m["role"] in ("tool", "user")] + [memory])


def run_turn(brain, conversation: Conversation, registry: ToolRegistry | None,
             confirm: Callable[[Tool, dict], bool] | None = None,
             on_text: Callable[[str], None] = _noop,
             on_tool_call: Callable[[str, dict], None] = _noop,
             on_tool_result: Callable[[str, dict, ToolResult], None] = _noop,
             max_tool_rounds: int = MAX_TOOL_ROUNDS, check_facts: bool = True) -> TurnResult:
    """
    Answer the user message that was just added to `conversation`.

    Errors from the brain (and Ctrl+C) are NOT caught here: the caller catches them
    and calls conversation.undo_last_user(), which also removes a half-finished tool turn.
    """
    schemas = registry.schemas() if registry is not None else []
    tools = schemas or None   # no tools registered: plain chat, exactly as in Phase 1
    runs: list[ToolRun] = []
    rounds = 0
    guard: list[str] = []

    said = _users(conversation)
    question, earlier = (said[-1], said[:-1]) if said else ("", [])
    check_facts = check_facts and registry is not None and registry.get("research") is not None
    memory = conversation.memory["content"] if conversation.memory else ""
    search_first = check_facts and needs_search(question, memory) and search_query(question, earlier) is not None

    def run_tool(name: str, arguments: dict) -> ToolRun:
        on_tool_call(name, arguments)
        result = registry.execute(name, arguments, confirm=confirm)
        on_tool_result(name, arguments, result)
        run = ToolRun(name, arguments, result)
        runs.append(run)
        conversation.add_tool_result(name, format_tool_result(result))
        return run

    while True:
        rounds += 1
        searched = any(run.name == "research" for run in runs)
        if not check_facts:
            gate = PassGate()
        elif searched:
            gate = GroundedGate(_source(conversation))
        elif search_first and not runs:
            gate = HoldGate()
        else:
            gate = ClaimGate()

        cleaner = StreamCleaner()
        stream = brain.chat_stream(conversation.messages, tools=tools)
        cut = False
        try:
            for piece in stream:
                on_text(gate.feed(cleaner.feed(piece)))
                if gate.stop == "not searched":
                    cut = True                    # no need to wait for the rest of a made-up answer
                    break
        finally:
            stream.close()
        reply = None if cut else brain.last_response
        if not cut:
            on_text(gate.feed(cleaner.flush()))
            on_text(gate.finish(bool(reply.tool_calls)))

        # Answered from memory, or claimed a search that never happened: search after all
        if gate.stop == "not searched" and not (reply and reply.tool_calls):
            query = search_query(question, earlier)
            spoken = gate.said.strip()
            stats = reply.stats if reply else None
            if query is None:
                on_text((" " if spoken else "") + NOT_SEARCHED)
                text = f"{spoken} {NOT_SEARCHED}".strip()
                conversation.add_assistant(text, stats)
                return TurnResult(text, reply.text if reply else text, stats or {}, runs, rounds, guard=guard)
            guard.append("searched after all")
            if spoken and not gate.said[-1:].isspace():
                on_text(" ")
            arguments = {"question": query}
            conversation.add_tool_call(spoken, [{"name": "research", "arguments": arguments}], stats)
            run_tool("research", arguments)
            continue

        text = gate.said.strip() if gate.changed else clean_for_speech(reply.text).strip()
        if gate.stop == "not in the text":
            guard.append("not in the search text: " + ", ".join(gate.missing))

        # No tool calls: this is the final answer
        if not reply.tool_calls:
            conversation.add_assistant(text, reply.stats)
            return TurnResult(text, reply.text, reply.stats, runs, rounds, guard=guard)

        # Round cap: a confused model asking for tools again and again gets stopped here
        if rounds > max_tool_rounds:
            on_text((" " if text else "") + CAP_MESSAGE)
            conversation.add_assistant(CAP_MESSAGE)   # no stats: they describe the refused tool call
            return TurnResult(CAP_MESSAGE, reply.text, reply.stats, runs, rounds, capped=True, guard=guard)

        # Execute every tool call of this round, in order, and feed the results back
        calls = _parse_calls(reply.tool_calls)
        conversation.add_tool_call(text, calls, reply.stats)
        round_runs = []
        for call in calls:
            round_runs.append(run_tool(call["name"], call["arguments"]))

        # Sir said no to everything this round: a fixed, honest answer instead of the model's wording
        if all(r.result.confirmed is False for r in round_runs):
            on_text((" " if text else "") + DECLINED_MESSAGE)
            conversation.add_assistant(DECLINED_MESSAGE)
            return TurnResult(DECLINED_MESSAGE, DECLINED_MESSAGE, reply.stats, runs, rounds, declined=True,
                              guard=guard)

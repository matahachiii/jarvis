"""
Text Jarvis: a terminal chat loop.

Type a message and Jarvis streams his answer back, word by word. When a request
needs a tool, the call is shown dimmed; "confirm" tools ask y/n first (default no).
Commands start with "/" (type /help). Ctrl+C stops an answer; at the prompt it quits.
Every session is saved as a JSONL transcript in logs/, with one "tool" line per tool call.
Phase 5: after sir asked Jarvis to remember or forget something, answer() swaps the memory
message of the conversation (refresh_memory); /memory shows what Jarvis remembers.

The voice loop (jarvis/core/voice_loop.py, `python -m jarvis --voice`) reuses answer(),
handle_command(), create_conversation() and start_brain() from this file, so text and
voice run exactly the same turn: answer() only gets an extra Speaker and a voice
confirmation (instead of the typed y/N below) in voice mode.
"""

import readline  # noqa: F401  (importing it is enough: input() gets arrow-key history and line editing)
import time
from datetime import datetime, timedelta

from jarvis.brain import create_brain
from jarvis.core import live
from jarvis.core.agent import run_turn
from jarvis.core.config import load_config
from jarvis.core.conversation import Conversation, estimate_tokens
from jarvis.core.personality import example_turns, load_system_prompt
from jarvis.core.session_log import SessionLog
from jarvis.tools.registry import ToolRegistry, registry

HELP = """  Commands:
    /help    show this help
    /tools   list the tools Jarvis can use
    /reset   forget the conversation (the personality and the memory stay)
    /memory  show what Jarvis remembers (data/memory/memory.json)
    /stats   timing and tokens of the last answer, current history size
    /exit    quit (also /quit, Ctrl+D, or Ctrl+C at the prompt)
  Ctrl+C while Jarvis is answering stops the answer."""

OLLAMA_HINT = "Is Ollama running? Start it with:  brew services start ollama"
DIM, RESET = "\033[2m", "\033[0m"   # terminal codes: dimmed text, back to normal


def _fmt(value, spec: str = ".2f") -> str:
    """Format a number, or 'n/a' if it is missing."""
    return "n/a" if value is None else format(value, spec)


def describe_call(name: str, args) -> str:
    """A tool call as readable text, e.g. quit_app(app_name='Spotify')."""
    if isinstance(args, dict):
        args = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"{name}({args})"


def log_tool_run(log: SessionLog, tools: ToolRegistry, name: str, args, result) -> None:
    """
    One "tool" line in the session log per tool call, also for refused and failed ones.
    agent + started + duration_s = who worked, from when, how long: what the visual village (Phase 6) animates.
    """
    tool = tools.get(name)
    started = datetime.now() - timedelta(seconds=result.duration_s)   # logged right after the tool ended
    log.log("tool", describe_call(name, args),
            tool=name,
            agent=tool.agent if tool else None,  # e.g. "memory"; None = the model asked for a tool that does not exist
            arguments=args,
            risk=tool.risk if tool else None,
            confirmed=result.confirmed,         # None = no confirmation needed (safe tool)
            success=result.success,
            message=result.message,
            started=started.isoformat(timespec="milliseconds"),
            duration_s=result.duration_s)       # the tool itself only, not sir's y/N time


def ask_confirmation(tool, args: dict) -> bool:
    """
    Ask sir before a "confirm" tool runs. Default is NO: only 'y' or 'yes' counts.
    One small function on purpose, so Phase 3 can swap it for a voice confirmation.
    """
    print(f"  About to run: {describe_call(tool.name, args)}")
    try:
        reply = input("  Allow? [y/N] ").strip().lower()
    except EOFError:  # Ctrl+D counts as no
        print()
        return False
    except KeyboardInterrupt:  # Ctrl+C: end the "Allow?" line, then let the whole turn stop
        print()
        raise
    return reply in ("y", "yes")


class TerminalOutput:
    """Prints streamed text and dimmed tool lines, keeping the 'Jarvis: ' prefix and line breaks tidy."""

    def __init__(self, name: str):
        self.name = name
        self.mid_line = False  # are we in the middle of a "Jarvis: ..." line?

    def text(self, piece: str) -> None:
        if not piece:
            return
        if not self.mid_line:
            print(f"{self.name}: ", end="")
            self.mid_line = True
            piece = piece.lstrip()  # a fresh line never starts with a space
        print(piece, end="", flush=True)

    def end_line(self) -> None:
        if self.mid_line:
            print()
            self.mid_line = False

    def tool_call(self, name: str, args) -> None:
        self.end_line()
        print(f"{DIM}  [tool] {describe_call(name, args)}{RESET}", flush=True)

    def tool_result(self, name: str, args, result) -> None:
        status = "ok" if result.success else "FAILED"
        print(f"{DIM}  [tool] -> {status}: {result.message} ({result.duration_s:.2f} s){RESET}", flush=True)


def print_stats(brain, conversation: Conversation, tools: ToolRegistry) -> None:
    """Show timing and tokens of the last answer, plus the current history size."""
    reply = brain.last_response
    if reply is None:
        print("  No completed answer yet.")
    else:
        s = reply.stats
        print(f"  last answer: first word {_fmt(s.get('first_answer_s'))} s, total {_fmt(s.get('total_s'))} s, "
              f"{s.get('output_tokens', 'n/a')} tokens at {_fmt(s.get('tokens_per_s'), '.1f')} tok/s, "
              f"prompt {s.get('prompt_tokens', 'n/a')} tokens, done: {s.get('done_reason', 'n/a')}")
    print(f"  history: {len(conversation.history)} messages, ~{conversation.total_tokens()} of "
          f"{conversation.budget} tokens, trimmed turns: {conversation.dropped_turns}")
    print(f"  tools: {len(tools.names)} registered")


def print_tools(tools: ToolRegistry) -> None:
    if not tools.names:
        print("  No tools registered yet.")
        return
    for tool_name in tools.names:
        t = tools.get(tool_name)
        print(f"  {tool_name:<14} [{t.risk}]  {t.description}")


def print_memory() -> None:
    """/memory: the saved facts and what they cost in the prompt (no LLM needed)."""
    from jarvis.memory.store import MemoryFileError, memory_block
    from jarvis.tools import memory as memory_tool   # imported here: importing jarvis.tools registers every tool
    store = memory_tool.store
    try:
        facts = store.facts()
    except MemoryFileError as error:
        print(f"  {error}  ({store.path})")
        return
    print(f"  Memory: {len(facts)} of {store.max_facts} facts, ~{estimate_tokens(memory_block(facts))} tokens "
          f"in the prompt (estimate)  ({store.path})")
    for number, item in enumerate(facts, start=1):
        print(f"  {number:>3}. {item['fact']}  (saved {item.get('added', '?')})")


def memory_changes() -> int:
    """How often the memory file was changed in this session (the store counts its own writes)."""
    from jarvis.tools import memory as memory_tool
    return memory_tool.store.changes


def current_memory() -> str:
    """Sir's saved facts as the memory message of a conversation (jarvis/memory/store.py)."""
    from jarvis.tools import memory as memory_tool
    return memory_tool.store.prompt_block()


def refresh_memory(conversation: Conversation, log: SessionLog) -> None:
    """
    After a remember/forget: swap the memory message (after the example turns), keep the history.
    Called when the turn is over, so the answer of that turn still used Ollama's prompt cache;
    the next question re-reads only memory + history (~1 s, bench_memory_cache.py).
    """
    from jarvis.tools import memory as memory_tool
    conversation.set_memory(current_memory())
    try:
        facts = len(memory_tool.store.facts())
    except Exception:
        facts = None
    log.log("event", "memory refreshed", agent="memory", facts=facts, memory_tokens=conversation.memory["tokens"])
    print(f"{DIM}  [memory] updated: {facts} fact(s){RESET}", flush=True)


def handle_command(user_text: str, brain, conversation: Conversation, tools: ToolRegistry,
                   log: SessionLog) -> bool:
    """Run a /command typed at the prompt. Returns False when sir wants to quit."""
    command = user_text.lower()
    if command in ("/exit", "/quit"):
        return False
    if command == "/help":
        print(HELP)
    elif command == "/tools":
        print_tools(tools)
    elif command == "/reset":
        conversation.reset()
        log.log("event", "reset")
        print("  Conversation cleared.")
    elif command == "/stats":
        print_stats(brain, conversation, tools)
    elif command == "/memory":
        print_memory()
    else:
        print(f"  Unknown command: {user_text}. Type /help.")
    return True


def _silence(speaker) -> None:
    """Voice mode: stop speaking at once (always the FIRST thing to do when a turn goes wrong)."""
    if speaker is not None:
        speaker.stop()


def answer(brain, conversation: Conversation, tools: ToolRegistry, name: str, log: SessionLog,
           speaker=None, heard_at: float | None = None, confirm=None) -> dict | None:
    """
    Run one turn (tool rounds + streamed final answer), store it and log it.
    If the memory changed during the turn (even a failed or interrupted one), the memory message
    is swapped afterwards. Same arguments and return value as _answer_turn below.
    """
    changes_before = memory_changes()
    try:
        return _answer_turn(brain, conversation, tools, name, log, speaker, heard_at, confirm)
    finally:
        live.tell("ready")                   # also after an error or Control+C: he waits for sir again
        if memory_changes() != changes_before:
            try:
                refresh_memory(conversation, log)
            except Exception as error:   # never crash Jarvis over this: the old prompt simply stays
                print(f"  Memory refresh failed: {error}")
                log.log("event", f"memory refresh failed: {error}")


def _answer_turn(brain, conversation: Conversation, tools: ToolRegistry, name: str, log: SessionLog,
                 speaker=None, heard_at: float | None = None, confirm=None) -> dict | None:
    """
    Run one turn (tool rounds + streamed final answer), store it and log it.

    Voice mode: pass a NEW Speaker (one per answer). The answer is then printed AND spoken,
    sentence by sentence while the model is still writing. heard_at = time.perf_counter() at the
    moment sir finished asking (the key release), so the log gets release_to_audio_s.
    confirm: function(tool, args) -> bool for "confirm" tools; default = the typed y/N (text mode).
    Returns the speech stats in voice mode, None in text mode or when the turn failed.
    """
    out = TerminalOutput(name)
    marks = {}   # first_text: when the first text came; speech_error: the audio failed mid-answer
    if speaker is not None:
        speaker.on_sentence = live.say       # the HUD shows the words while he says them

    def on_text(piece: str) -> None:
        out.text(piece)
        if speaker is None or "speech_error" in marks:
            return
        if piece.strip() and "first_text" not in marks:
            marks["first_text"] = time.perf_counter()
        try:
            speaker.feed(piece)
        except Exception as error:     # e.g. the audio output can't be opened: keep the text going
            marks["speech_error"] = error
            speaker.stop()

    def on_tool_call(tool_name, args):
        out.tool_call(tool_name, args)
        tool = tools.get(tool_name)
        live.tell("tool", tool=tool_name, agent=(tool.agent if tool else None) or "jarvis")

    def on_tool_result(tool_name, args, result):
        out.tool_result(tool_name, args, result)
        # Logged at once: the action really happened, even if the turn fails or is interrupted later
        log_tool_run(log, tools, tool_name, args, result)

    if confirm is None:
        confirm = ask_confirmation     # text mode: the typed y/N

    try:
        turn = run_turn(brain, conversation, tools, confirm=confirm,
                        on_text=on_text, on_tool_call=on_tool_call, on_tool_result=on_tool_result)
        out.end_line()
    except KeyboardInterrupt:
        _silence(speaker)
        out.text(" [interrupted]")
        out.end_line()
        conversation.undo_last_user()  # forget the unfinished turn, including half-done tool calls
        log.log("event", "answer interrupted")
        return None
    except ConnectionError:
        _silence(speaker)
        out.end_line()
        print(f"  Lost the connection to the brain. {OLLAMA_HINT}")
        conversation.undo_last_user()
        log.log("event", "brain connection lost")
        return None
    except Exception as error:
        _silence(speaker)
        out.end_line()
        print(f"  Brain error: {error}")
        conversation.undo_last_user()
        log.log("event", f"brain error: {error}")
        return None

    if turn.stats.get("done_reason") == "length":
        print("  [cut off: the answer reached max_tokens]")
    if turn.capped:
        log.log("event", "tool round cap reached", rounds=turn.rounds)
    for action in turn.guard:                    # jarvis/core/facts.py stepped in
        print(f"{DIM}  [facts] {action}{RESET}")
        log.log("event", "fact check", action=action)
    if turn.declined:
        log.log("event", "all actions declined",
                tools=[run.name for run in turn.tool_runs if run.result.confirmed is False])
    extra = {"stats": turn.stats}
    if turn.text != turn.raw:
        extra["raw"] = turn.raw  # keep the original when the safety net had to step in

    speech, speech_event = None, None
    if speaker is not None:
        if "speech_error" in marks:
            speech_event = f"speech error: {marks['speech_error']}"
            print(f"  Speech error: {marks['speech_error']}")
        else:
            try:
                speaker.finish()                   # speak the rest, wait until it has been played
            except KeyboardInterrupt:              # Control+C while he is still talking: the answer is
                speaker.stop()                     # complete and on screen, so the turn stays in history
                print(f"{DIM}  [speech stopped]{RESET}")
                speech_event = "speech interrupted"
            except RuntimeError as error:          # TTS failed: the text is still on screen
                speech_event = f"speech error: {error}"
                print(f"  Speech error: {error}")
        speech = dict(speaker.stats)
        speech["release_to_audio_s"] = None        # key release -> first sound (the step 6 number)
        if heard_at is not None and "first_text" in marks and speech.get("first_audio_s") is not None:
            speech["release_to_audio_s"] = marks["first_text"] - heard_at + speech["first_audio_s"]
        speech = {key: round(value, 3) if isinstance(value, float) else value for key, value in speech.items()}
        extra["speech"] = speech
    live.tell("answer", text=turn.text)
    log.log("assistant", turn.text, **extra)
    if speech_event:
        log.log("event", speech_event)
    return speech


def create_conversation(config: dict) -> Conversation:
    """A fresh conversation with the personality, the example turns and sir's memory (same for text and voice)."""
    brain_cfg = config["brain"]
    return Conversation(
        load_system_prompt(config),
        context_length=brain_cfg.get("context_length", 4096),
        max_tokens=brain_cfg.get("max_tokens", 512),
        examples=example_turns(),
        memory=current_memory(),
    )


def start_brain(brain, conversation: Conversation, tools: ToolRegistry) -> bool:
    """Warm up the brain with the same tools as run_turn sends. False (with a message) if it failed."""
    try:
        brain.warm_up(conversation.messages, tools=tools.schemas() or None)
    except ConnectionError:
        print(f"Can't reach the brain. {OLLAMA_HINT}")
        return False
    except KeyboardInterrupt:
        print()
        return False
    except Exception as error:
        print(f"Brain error during start-up: {error}")
        return False
    return True


def main() -> None:
    live.start("text")
    config = load_config()
    name = config["jarvis"]["name"]
    brain = create_brain(config)
    conversation = create_conversation(config)

    print(f"Starting {name} ({brain.name}, {len(registry.names)} tools)...")
    if not start_brain(brain, conversation, registry):
        return

    log = SessionLog()
    log.log("system", conversation.messages[0]["content"], brain=brain.name, tools=registry.names)
    live.tell("ready")
    print(f"{name} is ready. Type /help for commands.  (log: logs/{log.path.name})\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()  # Ctrl+C / Ctrl+D at the prompt: move to a fresh line, then quit
            break

        if not user_text:
            continue
        if user_text.startswith("/"):
            if not handle_command(user_text, brain, conversation, registry, log):
                break
            continue

        conversation.add_user(user_text)
        log.log("user", user_text)
        live.tell("question", text=user_text)
        answer(brain, conversation, registry, name, log)
        print()  # blank line between turns

    log.log("event", "session end")
    print(f"{name}: Goodbye, sir.")

"""
Live channel (Phase 7 step 4): Jarvis tells the HUD what he is doing NOW.

The session log is for later: it writes an answer only after he has spoken it. The HUD needs the moment itself, so the
loops call tell("hearing"), tell("tool", ...), and the Speaker calls say(text, seconds) when a sentence starts to
sound. Every moment is one JSON line in logs/live.jsonl, only of the current session (a new one replaces the file).

  start      Jarvis is starting (+ mode "text" | "voice" | "listen", pid)
  ready      waiting for sir
  hearing    recording sir (confirm=true: his yes or no)
  thinking   sir answered yes or no: Jarvis goes on
  question   what sir said or typed (+ text)
  tool       an agent starts to work (+ agent, tool)
  say        a piece of the answer starts to sound (+ text, seconds)
  notice     he is going to say something by himself (jarvis/core/watch.py): the old question leaves the screen
  answer     the whole answer (+ text), when it is finished; without speech the only moment with the answer
  off        Jarvis quits (after a crash there is no such line: the HUD looks whether the pid still lives)

Nobody listening? Then nothing changes: Jarvis works the same without the HUD. Until start() is called (unit tests,
benches) every call does nothing. Writing happens in its own thread: say() is called from the audio callback, which may
never wait. An error here is dropped: this may never disturb Jarvis.
"""

import atexit
import json
import os
import queue
import threading
import time
from pathlib import Path

from jarvis.core.config import PROJECT_ROOT

LIVE_FILE = "live.jsonl"

_moments = queue.SimpleQueue()     # safe from the audio callback: put() never waits
_thread = None


def start(mode: str, log_dir: str = "logs") -> None:
    """Begin a new session. Called once by the main() of each mode."""
    global _thread
    if _thread is not None:
        return
    try:
        folder = Path(PROJECT_ROOT) / log_dir
        folder.mkdir(exist_ok=True)
        path = folder / LIVE_FILE
        path.unlink(missing_ok=True)                    # a new file, so the HUD notices the new session
        file = path.open("w", encoding="utf-8")
    except OSError:
        return
    _thread = threading.Thread(target=_write, args=(file,), daemon=True)
    _thread.start()
    tell("start", mode=mode, pid=os.getpid(), session=time.time_ns())
    atexit.register(stop)


def tell(kind: str, **fields) -> None:
    if _thread is not None:
        _moments.put({"kind": kind, **fields})


def say(text: str, seconds: float) -> None:
    """A piece of speech starts to sound now, and lasts this long (Speaker.on_sentence)."""
    tell("say", text=text, seconds=round(seconds, 2))


def stop() -> None:
    """Jarvis quits: write the last lines, at most 1 s."""
    global _thread
    if _thread is None:
        return
    tell("off")
    _moments.put(None)
    _thread.join(1.0)
    _thread = None


def _write(file) -> None:
    with file:
        while (moment := _moments.get()) is not None:
            try:
                file.write(json.dumps(moment, ensure_ascii=False, default=str) + "\n")
                file.flush()
            except (OSError, ValueError):
                pass

"""
What the Jarvis interface (village/hud.html) needs to know, for the web server in jarvis/village.py (Phase 7 step 4).

  LiveFollower   the moments from logs/live.jsonl (jarvis/core/live.py). A page asks "anything after number N?" and the
                 answer waits until there is something (at most WAIT_S): the ring moves at once, without asking 20
                 times per second.
  Health         are Ollama and SearXNG alive, and how full and busy is this Mac

Privacy: unlike the village (/events), the HUD does show sir's question and Jarvis' answer (sir's choice, 23 Dec 2026).
So the server gives these only to a page of its own, on this Mac.
"""

import json
import os
import time
from pathlib import Path

import psutil

from jarvis.autostart import OLLAMA, SEARXNG, answers, port_in_use
from jarvis.core.live import LIVE_FILE

WAIT_S = 15.0            # a question from the page waits at most this long for news
LOOK_S = 0.04            # how often the file is looked at while a page waits (only its size: almost free)
ALIVE_S = 1.0            # how often: does Jarvis' process still live?
DEEP_CHECK_S = 60.0      # a real question to a service; in between only "does its port answer?" (no lines in its log)
GIVE_UP_S = 30.0         # launchd restarts a crashed service within ~1 s: down for this long = it does not restart


class LiveFollower:
    """No state per page: every page says itself which session and number it has seen."""

    def __init__(self, folder: Path):
        self.path = Path(folder) / LIVE_FILE

    def read(self) -> list[dict]:
        """All moments of the current session (a small file). [] when there is none."""
        try:
            data = self.path.read_bytes()
        except OSError:
            return []
        moments = []
        for line in data[:data.rfind(b"\n") + 1].splitlines():       # a half-written last line waits
            try:
                moment = json.loads(line)
            except ValueError:
                continue
            if isinstance(moment, dict):
                moments.append(moment)
        return moments if moments and moments[0].get("kind") == "start" else []

    @staticmethod
    def alive(moments: list[dict]) -> bool:
        if not moments or moments[-1].get("kind") == "off":
            return False
        try:
            return psutil.pid_exists(int(moments[0]["pid"]))
        except (KeyError, TypeError, ValueError):
            return False

    def _stamp(self):
        try:
            stat = self.path.stat()
            return stat.st_ino, stat.st_mtime_ns, stat.st_size
        except OSError:
            return None

    def news(self, session: str, after: int, alive: bool | None, wait_s: float = WAIT_S) -> dict:
        """The moments after number `after` of this session. Another session, or a page that just opened (session
        ""): only the last moment, to know how things are now. Waits until something changed."""
        deadline, stamp, looked = time.monotonic() + wait_s, object(), 0.0
        moments, living = [], False
        while True:
            now, fresh = time.monotonic(), self._stamp()
            if fresh != stamp:
                stamp, moments, looked = fresh, self.read(), 0.0
            if now - looked >= ALIVE_S or looked == 0.0:
                living, looked = self.alive(moments), now
            current = str(moments[0].get("session", "")) if moments else ""
            events = moments[after:] if current == session else moments[-1:]
            if events or current != session or living != alive or now >= deadline:
                mode = moments[0].get("mode") if moments else None
                return {"session": current, "next": len(moments), "alive": living, "mode": mode, "events": events}
            time.sleep(LOOK_S)


class Health:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.down_since = {}          # service name -> since when
        self.checked = {}             # service name -> last real question that was answered

    def service(self, service) -> dict:
        now, name = self.clock(), service.name
        good = port_in_use(service.port)
        if good and now - self.checked.get(name, float("-inf")) >= DEEP_CHECK_S:
            good = answers(service)
            if good:
                self.checked[name] = now
        if good:
            self.down_since.pop(name, None)
            return {"name": name, "status": "ok", "detail": "Running"}
        self.checked.pop(name, None)                      # back later: first a real question again
        since = self.down_since.setdefault(name, now)
        if now - since < GIVE_UP_S:
            return {"name": name, "status": "busy", "detail": "Restarting"}
        return {"name": name, "status": "down", "detail": "Does not restart"}

    def report(self) -> dict:
        memory, gb = psutil.virtual_memory(), 1024 ** 3
        return {"systems": [self.service(OLLAMA), self.service(SEARXNG)],
                "ram": {"used": round((memory.total - memory.available) / gb, 1), "total": round(memory.total / gb)},
                "cpu": psutil.cpu_percent(interval=None)}            # since the previous question of the page

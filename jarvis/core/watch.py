"""
The guard (Phase 7 step 6): Jarvis himself says it when one of his helpers is down and does not come back.

launchd restarts a crashed helper within a second, silently (jarvis/autostart.py); the HUD shows it. Only when that does
not help (down for 30 s, jarvis/hud.py: Health) sir hears about it: once per breakdown, and only while Jarvis waits
for "Hey Jarvis", so never in the middle of a question or an answer. Back again? Then nothing is said, and a new
breakdown is a new message.

The sentences are fixed: when Ollama is down there is no model to make one. His voice does not need it.
"""

import threading
import time

from jarvis.autostart import OLLAMA, SEARXNG, VILLAGE

EVERY_S = 10.0
SENTENCES = {
    OLLAMA.name: "Sir, my brain is down and will not restart. I can hear you, but I cannot answer.",
    SEARXNG.name: "Sir, the web search is down and will not restart. I will use Wikipedia for now.",
    VILLAGE.name: "Sir, the village is down and will not restart.",
}


class Watch:
    def __init__(self, health=None, services=(OLLAMA, SEARXNG, VILLAGE), every_s: float = EVERY_S):
        if health is None:
            from jarvis.hud import Health
            health = Health()
        self.health, self.services, self.every_s = health, services, every_s
        self._told = set()             # breakdowns sir has heard about, or is about to
        self._waiting = []             # names, in order
        self._lock = threading.Lock()

    def start(self) -> "Watch":
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self) -> None:
        while True:
            try:
                self.check()
            except Exception:          # the guard may never disturb Jarvis
                pass
            time.sleep(self.every_s)

    def check(self) -> None:
        for service in self.services:
            status = self.health.service(service)["status"]
            with self._lock:
                if status == "down" and service.name not in self._told:
                    self._told.add(service.name)
                    self._waiting.append(service.name)
                elif status == "ok":
                    self._told.discard(service.name)
                    if service.name in self._waiting:      # back before he could say it
                        self._waiting.remove(service.name)

    def next(self) -> str | None:
        """The sentence to say now, or None. Asked very often (every 80 ms of microphone sound)."""
        if not self._waiting:
            return None
        with self._lock:
            return SENTENCES[self._waiting.pop(0)] if self._waiting else None

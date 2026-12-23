"""
Phase 7 steps 1-2, live check: do SearXNG, Ollama and the village really run by themselves, and do they come back?

First:  python -m jarvis.autostart install
Run:    python -u test_autostart.py 2>&1 | tee logs/test_autostart.txt        (~15 s, needs internet)
Quit Jarvis first: this test stops all three once, on purpose.

Rule, agreed before the first run with the village (23 Dec 2026). All ten must pass:
  1-3  launchd runs it and it answers                      SearXNG, Ollama, village
  4    searching works in the background, not slower       5 searches: all with results, median <= 2.0 s
  5-7  stopped by force -> answers again, new process      each <= 20 s
  8    searching works again after that crash              1 search with results
  9    the new village sees Jarvis work                    one made-up tool line in logs/ (removed afterwards)
                                                           arrives within 2 s, without any text of sir
  10   the village is light                                RAM <= 50 MB
Prediction: PASS 10/10; village back in ~1 s, ~25 MB.
(Step 1, the same day, without the village: PASS 6/6, search median 0.53 s, back in 0.8 and 0.9 s.)
Part 2 is by hand, at the next restart of the Mac: `python -m jarvis.autostart status` -> three times OK, and macOS
did not ask about the Desktop folder again.
"""

import json
import os
import signal
import statistics
import subprocess
import time
import urllib.parse
import urllib.request

from jarvis.autostart import OLLAMA, SEARXNG, VILLAGE, answers, pid_of, wait_until
from jarvis.core.config import PROJECT_ROOT

QUESTIONS = ("Who founded Microsoft?", "What is the capital of Australia?", "Who wrote The Hobbit?",
             "How tall is the Eiffel Tower?", "Who founded Econopolis?")
MAX_SEARCH_S = 2.0
MAX_BACK_S = 20.0
MAX_SEEN_S = 2.0
MAX_VILLAGE_MB = 50
TEST_LOG = PROJECT_ROOT / "logs" / "session_test_autostart.jsonl"
TEST_LINE = {"role": "tool", "text": "SECRET", "tool": "get_time", "agent": "jarvis", "arguments": {"x": "SECRET"},
             "confirmed": None, "success": True, "message": "SECRET", "duration_s": 0.01}


def search(question: str) -> tuple[int, float]:
    """(number of results, seconds)"""
    query = urllib.parse.urlencode({"q": question, "format": "json", "language": "en"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{SEARXNG.port}/search?{query}", timeout=10) as response:
            data = json.load(response)
        found = len(data.get("results") or []) + len(data.get("infoboxes") or [])
    except (OSError, ValueError):
        found = 0
    return found, time.perf_counter() - start


def crash(service, how) -> tuple[bool, str]:
    """Stop the process by force; does launchd bring a new one that answers?"""
    old = pid_of(service)
    if old is None:
        return False, "launchd does not run it, nothing stopped"
    os.kill(old, how)
    seconds = wait_until(lambda: pid_of(service) not in (None, old) and answers(service), 60)
    if seconds is None:
        return False, "not back within 60 s"
    return seconds <= MAX_BACK_S, f"back in {seconds:.1f} s (pid {old} -> {pid_of(service)})"


def village_events(after=None) -> dict:
    query = "" if after is None else f"?after={after}"
    with urllib.request.urlopen(f"{VILLAGE.url}{query}", timeout=5) as response:
        return json.load(response)


def village_sees_work() -> tuple[bool, str]:
    """Write one made-up tool line in logs/, like Jarvis does, and ask the village what happened."""
    try:
        after = village_events()["next"]
        TEST_LOG.write_text(json.dumps(TEST_LINE) + "\n", encoding="utf-8")
        events = []

        def seen() -> bool:
            events[:] = village_events(after)["events"]
            return any(event.get("tool") == "get_time" for event in events)

        seconds = wait_until(seen, 10)
    except (OSError, ValueError, KeyError) as error:
        return False, f"{type(error).__name__}: {error}"
    finally:
        TEST_LOG.unlink(missing_ok=True)
    if seconds is None:
        return False, "nothing arrived within 10 s: can it read logs/ ?"
    if "SECRET" in json.dumps(events):
        return False, "TEXT ARRIVED at the village: that must never happen"
    return seconds <= MAX_SEEN_S, f"arrived in {seconds:.1f} s, without text"


def memory_mb(pid: int | None) -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(out) / 1024 if out else float("inf")


def main() -> int:
    results = []

    def check(name: str, passed: bool, detail: str) -> None:
        results.append(passed)
        print(f"  {'PASS' if passed else 'FAIL'}  {name:<32} {detail}", flush=True)

    print("AUTOSTART CHECK\n")
    for service in (SEARXNG, OLLAMA, VILLAGE):
        pid, alive = pid_of(service), answers(service)
        check(f"{service.name} runs by itself", bool(pid) and alive, f"pid {pid}, answers: {'yes' if alive else 'no'}")

    runs = [search(question) for question in QUESTIONS]
    median = statistics.median(seconds for _, seconds in runs)
    for question, (found, seconds) in zip(QUESTIONS, runs):
        print(f"          {seconds:5.2f} s  {found:3d} results  {question}")
    check("search in the background", all(found for found, _ in runs) and median <= MAX_SEARCH_S,
          f"median {median:.2f} s (rule <= {MAX_SEARCH_S:.1f} s)")

    check("SearXNG after a crash", *crash(SEARXNG, signal.SIGKILL))
    # Ollama gets a normal stop: after a hard kill its model process can stay behind and keep ~3 GB of RAM.
    check("Ollama after a stop", *crash(OLLAMA, signal.SIGTERM))
    check("Village after a crash", *crash(VILLAGE, signal.SIGKILL))
    found, seconds = search("Who painted the Mona Lisa?")
    check("search after the crash", found > 0, f"{found} results in {seconds:.2f} s")
    check("village sees Jarvis work", *village_sees_work())
    megabytes = memory_mb(pid_of(VILLAGE))
    check("village is light", megabytes <= MAX_VILLAGE_MB, f"{megabytes:.0f} MB (rule <= {MAX_VILLAGE_MB} MB)")

    passed = all(results)
    print(f"\nAUTOSTART CHECK -> {'PASS' if passed else 'FAIL'} ({sum(results)}/{len(results)})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

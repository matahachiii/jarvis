"""
Phase 7 step 1, live check: do SearXNG and Ollama really run by themselves, and do they come back after a crash?

First:  python -m jarvis.autostart install
Run:    python -u test_autostart.py 2>&1 | tee logs/test_autostart.txt        (~1 min, needs internet)
Quit Jarvis first: this test stops Ollama and SearXNG once, on purpose.

Rule, agreed before the first run (23 Dec 2026). All six must pass:
  1-2  launchd runs it and it answers                      SearXNG, Ollama
  3    searching works in the background, not slower       5 searches: all with results, median <= 2.0 s
  4-5  stopped by force -> answers again, new process      SearXNG, Ollama: each <= 20 s
  6    searching works again after that crash              1 search with results
Prediction: PASS 6/6; median ~0.6 s; SearXNG back in 3-8 s, Ollama in 1-3 s.
Part 2 is by hand: restart the Mac, open only a terminal, `python -m jarvis.autostart status` -> two times OK.
"""

import json
import os
import signal
import statistics
import time
import urllib.parse
import urllib.request

from jarvis.autostart import OLLAMA, SEARXNG, answers, pid_of, wait_until

QUESTIONS = ("Who founded Microsoft?", "What is the capital of Australia?", "Who wrote The Hobbit?",
             "How tall is the Eiffel Tower?", "Who founded Econopolis?")
MAX_SEARCH_S = 2.0
MAX_BACK_S = 20.0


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


def main() -> int:
    results = []

    def check(name: str, passed: bool, detail: str) -> None:
        results.append(passed)
        print(f"  {'PASS' if passed else 'FAIL'}  {name:<32} {detail}", flush=True)

    print("AUTOSTART CHECK\n")
    for service in (SEARXNG, OLLAMA):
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
    found, seconds = search("Who painted the Mona Lisa?")
    check("search after the crash", found > 0, f"{found} results in {seconds:.2f} s")

    passed = all(results)
    print(f"\nAUTOSTART CHECK -> {'PASS' if passed else 'FAIL'} ({sum(results)}/{len(results)})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

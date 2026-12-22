"""
Phase 6, research agent, step 2: where does Jarvis find a short, correct answer, SearXNG or Wikipedia?

  searxng    the local SearXNG (127.0.0.1:8888, JSON, started by sir in its own terminal). It asks several
             search engines at once and returns titles + one-line snippets (+ a Wikipedia infobox or a direct
             answer when it has one).
  wikipedia  Wikipedia's own API, no key: 1) search for the question -> best page, 2) that page's summary.

For each question the bench builds the text Jarvis' model would get (at most 400 characters, the registry
limit) and checks whether the answer is in it. Earlier "Who founded Microsoft?" got "I don't know, sir" 3 times.
Only the questions leave this Mac. Nothing is stored. Standard library + psutil (already in requirements.txt).
Wikimedia asks for a User-Agent with a contact: set it in the environment variable JARVIS_CONTACT
(e.g. mailto:you@example.com). Without it the bench still runs, with a generic User-Agent.

Decision rule (set 20 Dec 2026, before the run), per source:
  1. right:  the answer is in the 400 characters for >= 16 of the 20 tries (10 questions x 2 rounds)
  2. fast:   median <= 2.0 s per question, slowest <= 5.0 s
  3. light:  SearXNG uses <= 300 MB RAM after the run (Ollama needs the rest of the 8 GB)
  4. down:   with SearXNG stopped (--down), Jarvis notices within 0.5 s, so the fallback costs nothing
Choice:  both pass 1 and 2 -> SearXNG first (wider: niche and current questions), Wikipedia as fallback when
         SearXNG is down or finds nothing. Only one passes -> that one first, the other as fallback.
         None passes -> tuning attempt 1 (one change, at most 2 attempts). 3 or 4 fails -> fix before step 3.
Prediction: SearXNG 19/20, median ~1.5 s, ~90 MB. Wikipedia ~15/20 (a question is not a page title, and the
answer may sit past the 400 characters), median ~0.7 s. Down noticed in ~0.01 s (connection refused).

Result (20 Dec 2026, home, wifi): SearXNG 18/20, median 0.78 s, slowest 3.01 s, 50 MB: PASS. Wikipedia 6/20
(median 0.49 s): FAIL, mostly because the answer sits past the 400 characters ("Founded in 1993 by Jense...")
or search picks the wrong page ("CFA franc"). Down (--down): noticed in 0.006 s: PASS.
-> SearXNG first, Wikipedia as fallback. The 2 SearXNG misses: the first result's long intro ate the 400
characters. DuckDuckGo did not answer 19 of 20 times (probably blocked), likely the 3.01 s slowest.

Step 3 check, --tool: the same questions, SearXNG's snippets in order ("searxng", as above) against the text the
research tool really sends (jarvis/tools/research.py: sentences that share the most words with the question
first, Wikipedia only as fallback).
Rule (set 21 Dec 2026, before the run): the tool keeps its sentence order when it is right >= 18 of 20 (not
worse than step 2) and its median <= 2.0 s. Otherwise tuning: back to the plain order. Prediction: tool 20/20
(the two misses were the answer sitting behind a long first snippet), same speed as searxng.
Result (21 Dec 2026, home, charger): tool 18/20, median 0.60 s: PASS -> keep the sentence order (plain order
19/20 this run, 0.79 s). Prediction 20/20 was wrong: "capital of Australia" twice put a sentence about an MoU
with Nusantara and an echoed question ("What is the capital of Australia?") before Canberra. The tool fixed the
World Cup miss of the plain order. Every ~3.0 s try was SearXNG waiting for a dead engine: DuckDuckGo answered
with a CAPTCHA every time, Wikidata timed out 13 times.
Then both turned off in ~/searxng/settings.yml (engines: duckduckgo + wikidata disabled: true). Rule (set before):
tool >= 18/20, slowest <= 2.0 s, no dead engines; else back on. Result (21 Dec): tool 18/20, median 0.33 s,
slowest 0.49 s, no dead engines: PASS, they stay off. Plain order 20/20 (0.34 s): the sentence order has not yet
shown it adds anything; test_research.py (step 4) decides. Google CSE is now in practice the only web engine.
Live check (22 Dec 2026) with the village: the sentence order lost the titles, and the founder of Econopolis was only in
the titles ("Capitalism XXL: A Conversation with Geert Noels"): Jarvis said "Jan Noels" (from "Jan 2, 2024 ..."). So
the tool goes back to the search engine's order WITH titles (dates in front of snippets removed, today's date first;
only the Wikipedia fallback keeps the sentence order). Rule for --tool (set before): tool >= 19/20 (as good as the
plain order's last two runs), median <= 2.0 s. Prediction: 20/20 (the tool is now the plain order + the date).
Result (22 Dec 2026): tool 18/20, median 0.41 s; below the 19 of the rule (the script still prints its old 18 rule).
The plain order also 18/20 in the same run, with the same misses: the Berlin Wall snippets say 1990 (the wall taken
down), not 1989 - what Google returns, not the format. The tool now IS the plain order + the date, so it is kept.
Prediction 20/20 was wrong. Live check after it: "Geert Noels", and "Harry Kane ... 2026" thanks to the date.

~1 min.  Usage (SearXNG running):  python -u bench_research.py 2>&1 | tee logs/bench_research.txt
~2 s.    Then stop SearXNG:        python -u bench_research.py --down 2>&1 | tee logs/bench_research_down.txt
~1 min.  Step 3 (SearXNG running): python -u bench_research.py --tool 2>&1 | tee logs/bench_research_tool.txt
"""

import html
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import psutil

from jarvis.tools.registry import MAX_RESULT_CHARS

# ============================================================ 0. Parameters
SEARX_URL = "http://127.0.0.1:8888/search"
WIKI_SEARCH_URL = "https://en.wikipedia.org/w/rest.php/v1/search/page?q={q}&limit=3"
WIKI_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{key}"
CONTACT = os.environ.get("JARVIS_CONTACT", "").strip()
USER_AGENT = "Jarvis/0.6 (personal assistant, non-commercial" + (f"; {CONTACT})" if CONTACT else ")")
ROUNDS = 2              # every question twice per source
PAUSE_S = 1.5           # between two questions: be polite, search engines block who asks too much
TIMEOUT_S = 6
MAX_BYTES = 2_000_000   # never read more than this from a site
SEARX_RESULTS = 5       # results that may go into the 400 characters
MIN_HITS = 16           # rule 1 (of ROUNDS x len(QUESTIONS))
MAX_MEDIAN_S, MAX_SLOWEST_S = 2.0, 5.0      # rule 2
MAX_RAM_MB = 300        # rule 3
MAX_DOWN_S = 0.5        # rule 4
SOURCES = ("searxng", "wikipedia")
TOOL_SOURCES = ("searxng", "tool")    # --tool
MIN_TOOL_HITS = 18      # --tool rule

# (question, answer): every group must be in the text, one word of a group is enough (lower case)
QUESTIONS = [
    ("Who founded Microsoft?", [["gates"], ["allen"]]),
    ("What is the capital of Australia?", [["canberra"]]),
    ("When did the Berlin Wall fall?", [["1989"]]),
    ("Who wrote One Hundred Years of Solitude?", [["márquez", "marquez"]]),
    ("How tall is Mount Everest?", [["8,848", "8848", "8,849", "8849", "8 848", "8 849"]]),
    ("Who is the CEO of Nvidia?", [["huang"]]),
    ("Who is the prime minister of Belgium?", [["de wever"]]),
    ("Who founded the Solvay Business School?", [["ernest"]]),
    ("What does CFA stand for in finance?", [["chartered financial analyst"]]),
    ("Who won the 2022 FIFA World Cup?", [["argentina"]]),
]


# ============================================================ 1. Reading web pages
def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        return response.read(MAX_BYTES)


def clean(text: str) -> str:
    """HTML snippet -> plain text on one line."""
    text = html.unescape(re.sub(r"<[^>]+>", "", text or ""))
    return " ".join(text.split())


# ============================================================ 2. The two sources: question -> text for the model
def searxng_text(question: str) -> tuple[str, list[str]]:
    """Returns (at most 400 characters, engines that did not answer)."""
    query = urllib.parse.urlencode({"q": question, "format": "json", "language": "en", "safesearch": 0})
    data = json.loads(download(f"{SEARX_URL}?{query}"))
    parts = []
    for answer in data.get("answers") or []:                     # direct answers, e.g. a calculation
        parts.append(clean(answer.get("answer", "") if isinstance(answer, dict) else str(answer)))
    for box in (data.get("infoboxes") or [])[:1]:                # Wikipedia, only for an exact title
        parts.append(f"{clean(box.get('infobox', ''))}: {clean(box.get('content', ''))}")
    for result in (data.get("results") or [])[:SEARX_RESULTS]:
        parts.append(f"{clean(result.get('title', ''))}: {clean(result.get('content', ''))}")
    dead = [str(engine[0]) for engine in data.get("unresponsive_engines") or []]
    return " | ".join(p for p in parts if p.strip(": "))[:MAX_RESULT_CHARS], dead


def wikipedia_text(question: str) -> str:
    """Search -> best page -> its summary, at most 400 characters. Empty when nothing is found."""
    pages = json.loads(download(WIKI_SEARCH_URL.format(q=urllib.parse.quote(question)))).get("pages") or []
    if not pages:
        return ""
    key = pages[0]["key"]
    summary = json.loads(download(WIKI_SUMMARY_URL.format(key=urllib.parse.quote(key, safe=""))))
    return f"{summary.get('title', key)}: {clean(summary.get('extract', ''))}"[:MAX_RESULT_CHARS]


def has_answer(text: str, answer: list[list[str]]) -> bool:
    text = text.lower()
    return all(any(word in text for word in group) for group in answer)


def searxng_ram_mb() -> float | None:
    """Memory of the running SearXNG, None when it is not running."""
    for process in psutil.process_iter(["cmdline", "memory_info"]):
        try:
            if "searx.webapp" in " ".join(process.info["cmdline"] or []):
                return process.info["memory_info"].rss / 1024 ** 2
        except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError):
            continue
    return None


# ============================================================ 3. The run
def check(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def main(sources=SOURCES) -> None:
    if "tool" in sources:
        from jarvis.tools.research import research
    try:
        searxng_text("test")
    except (urllib.error.URLError, OSError) as error:
        sys.exit(f"SearXNG does not answer on {SEARX_URL} ({error}). Start it first in its own terminal.")

    print(f"Research bench: {len(QUESTIONS)} questions x {ROUNDS} rounds, max {MAX_RESULT_CHARS} characters")
    print(f"Wikipedia User-Agent {'with' if CONTACT else 'WITHOUT'} contact\n")
    times = {source: [] for source in sources}
    hits = {source: 0 for source in sources}
    misses = []
    dead_engines = {}
    for round_number in range(1, ROUNDS + 1):
        for number, (question, answer) in enumerate(QUESTIONS, 1):
            for source in sources:
                start = time.perf_counter()
                try:
                    if source == "searxng":
                        text, dead = searxng_text(question)
                        for engine in dead:
                            dead_engines[engine] = dead_engines.get(engine, 0) + 1
                    elif source == "tool":
                        text = research(question).message
                    else:
                        text = wikipedia_text(question)
                except Exception as error:                       # one failed try must not stop the bench
                    text = f"ERROR {type(error).__name__}: {error}"
                seconds = time.perf_counter() - start
                hit = has_answer(text, answer) and not text.startswith("ERROR")
                times[source].append(seconds)
                hits[source] += hit
                if not hit:
                    misses.append((round_number, number, source, text))
                shown = text[:70].replace("\n", " ")
                print(f"  r{round_number} Q{number:<2} {source:<9} {seconds:5.2f} s  {'HIT ' if hit else 'MISS'}  {shown}")
            time.sleep(PAUSE_S)
        print()

    tries = ROUNDS * len(QUESTIONS)
    ram = searxng_ram_mb()
    print("============================================================ result")
    verdict = {}
    for source in sources:
        median, slowest = statistics.median(times[source]), max(times[source])
        right, fast = hits[source] >= MIN_HITS, median <= MAX_MEDIAN_S and slowest <= MAX_SLOWEST_S
        verdict[source] = right and fast
        print(f"{source:<9}  right {hits[source]:>2}/{tries} (>= {MIN_HITS}) {check(right)}   "
              f"median {median:.2f} s, slowest {slowest:.2f} s (<= {MAX_MEDIAN_S} / {MAX_SLOWEST_S}) {check(fast)}")
    light = ram is not None and ram <= MAX_RAM_MB
    print(f"SearXNG RAM: {'not found' if ram is None else f'{ram:.0f} MB'} (<= {MAX_RAM_MB}) {check(light)}")
    if dead_engines:
        print("Engines that did not answer (times): " + ", ".join(f"{e} {n}" for e, n in sorted(dead_engines.items())))

    if misses:
        print("\nMisses, full text the model would get:")
        for round_number, number, source, text in misses:
            print(f"  r{round_number} Q{number} {source}: {text}")

    print()
    if "tool" in sources:
        keep = hits["tool"] >= MIN_TOOL_HITS and statistics.median(times["tool"]) <= MAX_MEDIAN_S
        print(f"Tool rule: right {hits['tool']}/{tries} (>= {MIN_TOOL_HITS}) and median <= {MAX_MEDIAN_S} s: "
              f"{check(keep)} -> {'keep the sentence order' if keep else 'tuning: back to the plain order'}.")
        return
    if verdict["searxng"] and verdict["wikipedia"]:
        print("Choice: SearXNG first, Wikipedia as fallback.")
    elif verdict["searxng"] or verdict["wikipedia"]:
        first = "searxng" if verdict["searxng"] else "wikipedia"
        print(f"Choice: {first} first, the other as fallback.")
    else:
        print("Choice: none passes rules 1 and 2 -> tuning attempt 1.")
    if not light:
        print("Rule 3 fails: fix before step 3.")
    print("Next: stop SearXNG (Ctrl+C in its terminal) and run with --down for rule 4.")


def down() -> None:
    """Rule 4: SearXNG stopped. How fast does Jarvis notice?"""
    if searxng_ram_mb() is not None:
        sys.exit("SearXNG is still running. Stop it first (Ctrl+C in its terminal), then run --down again.")
    times = []
    for attempt in range(1, 4):
        start = time.perf_counter()
        try:
            searxng_text("Who founded Microsoft?")
            outcome = "answered?!"
        except (urllib.error.URLError, OSError) as error:
            outcome = f"{type(error).__name__}: {getattr(error, 'reason', error)}"
        times.append(time.perf_counter() - start)
        print(f"  try {attempt}: {times[-1]:.3f} s  {outcome}")
    print(f"\nRule 4, slowest {max(times):.3f} s (<= {MAX_DOWN_S}) {check(max(times) <= MAX_DOWN_S)}")


if __name__ == "__main__":
    if "--down" in sys.argv:
        down()
    else:
        main(TOOL_SOURCES if "--tool" in sys.argv else SOURCES)

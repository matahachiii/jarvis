"""
Can Jarvis play a song by its name, without a Spotify developer key?  (23 Dec 2026)

Spotify's rules for developers forbid an assistant with voice control on their Web API, so no key and no API here. The
idea: find the ordinary public link of the song with sir's own SearXNG and open it in his Spotify app.

Run:  python -u bench_song.py 2>&1 | tee logs/bench_song2.txt        (~5 min; needs SearXNG and Spotify)
Spotify opens by itself. Its own volume is 0 during the test and goes back afterwards; at the end the music is paused.

For each of the 15 songs, searched the way sir would SAY it (4 of his own, also when he remembers a title a bit wrong):
  1. one ordinary search: "<title> <artist> spotify"
  2. choose(): the best Spotify track link whose page names the artist and looks like the title. No good one = "not found"
  3. open it in Spotify and read what REALLY plays: that decides, not the web page

Rule, agreed before the first run. All three:
  right song plays     >= 12 of 15
  a wrong song plays   <= 1 (better "I can't find it" than something else)
  search time          median <= 2.0 s
Prediction: 12 right, 0-1 wrong, ~0.8 s. Most doubtful: Mikasa, Gorik, Escalate.
PASS -> build it in. FAIL -> no songs by name.

Run 1 (23 Dec 2026): 1/15, but not a real test: Google answered "unusual traffic from your network" after a few searches
and SearXNG paused it for 3 minutes, again and again; 11 songs were never searched. The bench called that "not found".
Attempt 2, the last one, agreed before the run: an ordinary search instead of "site:open.spotify.com/track" (the
suspect: 40 ordinary questions of test_facts.py never had this), 15 s between songs, and stop at the first block.
Blocked again = FAIL: then this way is not good enough, and we do not keep asking a search engine that says no.
This tests the search only: whether the speech recognition understands a Dutch or French title is a separate question.
"""

import json
import re
import statistics
import subprocess
import time
import unicodedata
import urllib.parse
import urllib.request
from difflib import SequenceMatcher

from jarvis.tools.mac_apps import _osascript, is_running

SEARX_URL = "http://127.0.0.1:8888/search"
MIN_RIGHT, MAX_WRONG, MAX_MEDIAN_S = 12, 1, 2.0
PAUSE_S = 15               # between songs: be gentle to the search engine
TITLE_LIKE = 0.7           # how much the title must look like what sir said (1 = the same)

# (what sir says: title, artist), (what must play: title, one of these artists)
SONGS = [
    ("Mikasa", "Moha MMZ", "Mikasa", ["Moha MMZ"]),
    ("1000 tranen", "Qlas", "100 Tranen", ["Qlas"]),
    ("It ain't us", "Selena Gomez", "It Ain't Me", ["Kygo", "Selena Gomez"]),
    ("Rondjes", "Siggy and Dins", "Rondjes", ["Siggy & D1ns", "Siggy"]),
    ("Bohemian Rhapsody", "Queen", "Bohemian Rhapsody", ["Queen"]),
    ("Blinding Lights", "The Weeknd", "Blinding Lights", ["The Weeknd"]),
    ("Papaoutai", "Stromae", "Papaoutai", ["Stromae"]),
    ("Djadja", "Aya Nakamura", "Djadja", ["Aya Nakamura"]),
    ("Mia", "Gorki", "Mia", ["Gorki"]),
    ("Ik neem je mee", "Gers Pardoel", "Ik neem je mee", ["Gers Pardoel"]),
    ("Space Song", "Beach House", "Space Song", ["Beach House"]),
    ("Fever", "Balthazar", "Fever", ["Balthazar"]),
    ("Love's a Stranger", "Warhaus", "Love's a Stranger", ["Warhaus"]),
    ("Escalate", "Tsar B", "Escalate", ["Tsar B"]),
    ("Gorik part one", "Zwangere Guy", "Gorik", ["Zwangere Guy"]),
]

TRACK = re.compile(r"^https?://open\.spotify\.com/(?:intl-[a-z-]+/)?track/([A-Za-z0-9]{22})\b")
OTHER_VERSION = re.compile(r"\b(karaoke|remix|live|cover|tribute|instrumental|acoustic|sped|slowed|nightcore|edit)\b")
SMALL_WORDS = {"and", "the", "en", "et", "de", "feat", "ft", "x"}
SAME = {"pt": "part", "one": "1", "two": "2", "three": "3"}      # "Part one" is written "Pt. 1"


# ------------------------------------------------------------ choosing the link
def plain(text: str) -> str:
    """Lower case, no accents, no punctuation: "Siggy & D1ns" -> "siggy d1ns"."""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower().replace("'", "")
    return " ".join(SAME.get(word, word) for word in re.findall(r"[a-z0-9]+", text))


def alike(a: str, b: str) -> float:
    return SequenceMatcher(None, a.replace(" ", ""), b.replace(" ", "")).ratio()


def song_title(page_title: str) -> str:
    """'100 Tranen (feat. X) - song and lyrics by Qlas | Spotify' -> '100 Tranen'"""
    title = re.split(r"\s+[-\u2013|\u2022]\s+", page_title)[0]
    return re.sub(r"\s*[(\[](feat|ft|with|met|avec)\b.*", "", title, flags=re.IGNORECASE)


def names_artist(artist: str, text: str) -> bool:
    """Every word of the artist is on the page, one small difference allowed (dins / d1ns)."""
    words = plain(text).split()
    wanted = [word for word in plain(artist).split() if word not in SMALL_WORDS]
    return bool(wanted) and all(any(alike(word, other) >= 0.75 for other in words) for word in wanted)


def choose(results: list[dict], title: str, artist: str) -> tuple[str, str] | None:
    """(track id, page title) of the best result, or None."""
    best, best_score = None, TITLE_LIKE
    for result in results:
        match = TRACK.match(str(result.get("url", "")))
        page = str(result.get("title", ""))
        if not match or not names_artist(artist, f"{page} {result.get('content', '')}"):
            continue
        score = alike(plain(title), plain(song_title(page)))
        if OTHER_VERSION.search(plain(page)) and not OTHER_VERSION.search(plain(title)):
            score -= 0.35                      # so only when sir asks for it
        if score > best_score:                 # equal: the first one, in the order of the search engine
            best, best_score = (match.group(1), page), score
    return best


class Blocked(Exception):
    """The search engine says no: too many requests."""


def search(query: str) -> list[dict]:
    parameters = urllib.parse.urlencode({"q": query, "format": "json", "language": "all"})
    try:
        with urllib.request.urlopen(f"{SEARX_URL}?{parameters}", timeout=6) as response:
            data = json.load(response)
    except (OSError, ValueError) as error:
        raise Blocked(f"SearXNG does not answer ({type(error).__name__})") from error
    for name, reason in data.get("unresponsive_engines") or []:
        if name == "google cse":               # the only web engine of this SearXNG
            raise Blocked(f"{name}: {reason}")
    return [item for item in data.get("results") or [] if isinstance(item, dict)]


# ------------------------------------------------------------ Spotify
def spotify(command: str) -> str:
    return _osascript(f'tell application "Spotify" to {command}').stdout.strip()


def play(track_id: str) -> tuple[str, str]:
    """Open the track; (title, artist) of what really plays, ("", "") when nothing new started."""
    before = spotify("id of current track")
    _osascript("on run argv", 'tell application "Spotify" to play track (item 1 of argv)', "end run",
               args=(f"spotify:track:{track_id}",))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        now = spotify("id of current track")
        if now.endswith(track_id) or (now and now != before):       # Spotify may swap it for the same song elsewhere
            time.sleep(0.4)
            return spotify("name of current track"), spotify("artist of current track")
        time.sleep(0.25)
    return "", ""


def is_right(played: tuple[str, str], title: str, artists: list[str]) -> bool:
    name, artist = plain(played[0]), plain(played[1])
    return (name == plain(title) or name.startswith(plain(title) + " ")) \
        and any(f"{artist} ".startswith(plain(wanted) + " ") for wanted in artists) \
        and not OTHER_VERSION.search(name)


def main() -> int:
    if not is_running("Spotify"):
        subprocess.run(["open", "-g", "-a", "Spotify"], check=True)
        time.sleep(8)
    volume = spotify("sound volume")
    if not volume.isdigit():
        print("Spotify does not answer. Open it, log in, and run this again.")
        return 1
    print("SONG BENCH (Spotify is silent during the test)\n")
    times, right, wrong, blocked = [], 0, 0, None
    try:
        spotify("set sound volume to 0")
        for title, artist, real_title, artists in SONGS:
            start = time.perf_counter()
            try:
                found = choose(search(f"{title} {artist} spotify"), title, artist)
            except Blocked as error:
                blocked = str(error)
                print(f"  STOP   {title} / {artist}: {blocked}")
                break
            seconds = time.perf_counter() - start
            times.append(seconds)
            if found is None:
                verdict, detail = "none ", "not found"
            else:
                played = play(found[0])
                if is_right(played, real_title, artists):
                    verdict, right = "RIGHT", right + 1
                elif played == ("", ""):
                    verdict = "none "
                else:
                    verdict, wrong = "WRONG", wrong + 1
                detail = f"{' - '.join(played) if played[0] else 'nothing started'}   [page: {found[1][:60]}]"
            print(f"  {verdict}  {seconds:4.1f} s  {title} / {artist}  ->  {detail}", flush=True)
            time.sleep(PAUSE_S)
    finally:
        spotify("pause")
        spotify(f"set sound volume to {int(volume)}")
    median = statistics.median(times) if times else 0.0
    checks = [(blocked is None, f"never blocked ({len(times)} of {len(SONGS)} songs searched)"),
              (right >= MIN_RIGHT, f"right song {right}/{len(SONGS)} (rule >= {MIN_RIGHT})"),
              (wrong <= MAX_WRONG, f"wrong song {wrong} (rule <= {MAX_WRONG})"),
              (median <= MAX_MEDIAN_S,
               f"search median {median:.1f} s, slowest {max(times, default=0):.1f} s (rule <= {MAX_MEDIAN_S:.1f})")]
    print()
    for good, text in checks:
        print(f"  {'PASS' if good else 'FAIL'}  {text}")
    passed = all(good for good, _ in checks)
    print(f"\nSONG BENCH -> {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

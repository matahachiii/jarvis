"""
Phase 5 step 2, part 1: HOW should Jarvis read sir's calendar? AppleScript vs EventKit.

Both read the same calendars as the Calendar app (iCloud, synced with the iPhone). Read-only:
nothing in this script can create, change or delete an event.

  applescript  osascript -> Calendar.app; nothing to install. Known risks: slow (seconds),
               and recurring events: it may only find a repeating event in the week it started.
  eventkit     EventKit (the framework Calendar itself uses) via pyobjc-framework-EventKit
               (7 KB download, ~20 KB on disk; pyobjc-core and Cocoa are already in .venv).
               First run: macOS asks "Terminal would like to access your calendars" -> Allow.

Per method: the events of today + the next DAYS-1 days, the time per fetch (REPEATS fetches),
the number of events per day side by side, and every event with a mark for repeating ones.
Sir compares the lists with the Calendar app.

Decision rule (agreed 17 Dec 2026, before the run):
  1. correct: the events per day match the Calendar app, including a repeating event
  2. fast: one fetch (one week) <= 1.0 s (median, warm)
  3. both correct and fast -> the one without an install (applescript)
Prediction: eventkit wins (applescript slower and misses repeats).

Touches the real system: reads the calendars (and opens Calendar.app for AppleScript). ~1 min.
Usage:  pip install pyobjc-framework-EventKit==13.0     (only once, for the eventkit method)
        python -u bench_calendar.py | tee logs/bench_calendar.txt
"""

import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import date, datetime, timedelta

# ============================================================ 0. Parameters
DAYS = 8               # today + 7 days
REPEATS = 3            # fetches per method (the first one may include launching Calendar / asking access)
MAX_FETCH_S = 1.0      # rule 2
ACCESS_TIMEOUT_S = 60  # time sir has to click "Allow"
TITLE_CHARS = 40       # titles are cut in the printout


# ============================================================ 1. AppleScript
APPLESCRIPT = f'''
set d0 to current date
set time of d0 to 0
set d1 to d0 + ({DAYS} * days)
set out to ""
tell application "Calendar"
    repeat with c in calendars
        set cname to name of c
        set evs to (every event of c whose start date < d1 and end date > d0)
        repeat with e in evs
            set out to out & cname & tab & (summary of e) & tab & ((start date of e) as «class isot» as string) ¬
                & tab & ((end date of e) as «class isot» as string) & tab & (allday event of e) & linefeed
        end repeat
    end repeat
end tell
return out
'''


def fetch_applescript() -> list[dict]:
    done = subprocess.run(["osascript", "-e", APPLESCRIPT], capture_output=True, text=True, timeout=120)
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip()[:300])
    events = []
    for line in done.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) != 5:
            continue
        calendar, title, start, end, all_day = parts
        events.append({"calendar": calendar, "title": title, "start": datetime.fromisoformat(start),
                       "end": datetime.fromisoformat(end), "all_day": all_day == "true", "repeats": None})
    return events


# ============================================================ 2. EventKit
class EventKitReader:
    """Creates the event store once (as Jarvis would) and asks for access if needed."""

    def __init__(self):
        import EventKit   # noqa: F401  (pip install pyobjc-framework-EventKit==13.0)
        from Foundation import NSDate, NSRunLoop
        self.EventKit, self.NSDate, self.NSRunLoop = EventKit, NSDate, NSRunLoop
        self.store = EventKit.EKEventStore.alloc().init()

    def status(self) -> int:
        """0 not asked yet, 1 restricted, 2 denied, 3 full access, 4 write only."""
        return self.EventKit.EKEventStore.authorizationStatusForEntityType_(self.EventKit.EKEntityTypeEvent)

    def ask_access(self) -> bool:
        if self.status() == 3:
            return True
        answer = threading.Event()
        result = {}

        def handler(granted, error):
            result["granted"], result["error"] = bool(granted), error
            answer.set()

        if hasattr(self.store, "requestFullAccessToEventsWithCompletion_"):        # macOS 14+
            self.store.requestFullAccessToEventsWithCompletion_(handler)
        else:
            self.store.requestAccessToEntityType_completion_(self.EventKit.EKEntityTypeEvent, handler)
        deadline = time.monotonic() + ACCESS_TIMEOUT_S
        while not answer.is_set() and time.monotonic() < deadline:   # keep the run loop alive for the dialog
            self.NSRunLoop.currentRunLoop().runUntilDate_(self.NSDate.dateWithTimeIntervalSinceNow_(0.1))
        if not answer.is_set():
            print("  eventkit: no answer to the access question within "
                  f"{ACCESS_TIMEOUT_S} s")
            return False
        if result.get("error"):
            print(f"  eventkit: access error: {result['error']}")
        return result.get("granted", False)

    def fetch(self) -> list[dict]:
        start = datetime.combine(date.today(), datetime.min.time())
        end = start + timedelta(days=DAYS)
        predicate = self.store.predicateForEventsWithStartDate_endDate_calendars_(
            self.NSDate.dateWithTimeIntervalSince1970_(start.timestamp()),
            self.NSDate.dateWithTimeIntervalSince1970_(end.timestamp()), None)
        events = []
        for e in self.store.eventsMatchingPredicate_(predicate) or []:
            events.append({"calendar": str(e.calendar().title()), "title": str(e.title() or "(no title)"),
                           "start": datetime.fromtimestamp(e.startDate().timeIntervalSince1970()),
                           "end": datetime.fromtimestamp(e.endDate().timeIntervalSince1970()),
                           "all_day": bool(e.isAllDay()), "repeats": bool(e.hasRecurrenceRules())})
        return events


# ============================================================ 3. Helpers
def per_day(events: list[dict]) -> Counter:
    """Events per day in the window; an event spanning several days counts on each day."""
    first = date.today()
    counts = Counter()
    for e in events:
        last = (e["end"] - timedelta(seconds=1)).date() if e["end"] > e["start"] else e["start"].date()
        day = max(e["start"].date(), first)
        while day <= last and day < first + timedelta(days=DAYS):
            counts[day] += 1
            day += timedelta(days=1)
    return counts


def show(events: list[dict], name: str) -> None:
    print(f"  --- {name}: {len(events)} events")
    for e in sorted(events, key=lambda x: (x["start"], x["title"])):
        when = "all day" if e["all_day"] else f"{e['start']:%H:%M}-{e['end']:%H:%M}"
        mark = " (repeats)" if e["repeats"] else ""
        print(f"    {e['start']:%a %d %b} {when:<11} {e['title'][:TITLE_CHARS]:<{TITLE_CHARS}} "
              f"[{e['calendar']}]{mark}")


def timed(fetch) -> tuple[list[float], list[dict] | None, str | None]:
    times, events = [], None
    for _ in range(REPEATS):
        start = time.perf_counter()
        try:
            events = fetch()
        except Exception as error:
            return times, None, str(error)
        times.append(time.perf_counter() - start)
    return times, events, None


# ============================================================ 4. Main
def main() -> int:
    print(f"Calendar benchmark: today {date.today():%a %d %b %Y} + {DAYS - 1} days, {REPEATS} fetches per method\n")
    results = {}

    # ---- eventkit
    try:
        start = time.perf_counter()
        reader = EventKitReader()
        granted = reader.ask_access()
        setup = time.perf_counter() - start
        if granted:
            times, events, error = timed(reader.fetch)
            results["eventkit"] = (times, events, error, f"setup + access {setup:.2f} s")
        else:
            results["eventkit"] = ([], None, f"no calendar access (status {reader.status()})", "")
    except ImportError:
        results["eventkit"] = ([], None, "not installed: pip install pyobjc-framework-EventKit==13.0", "")

    # ---- applescript
    times, events, error = timed(fetch_applescript)
    results["applescript"] = (times, events, error, "first fetch may include starting Calendar.app")

    # ---- report
    for name, (times, events, error, note) in results.items():
        if error:
            print(f"{name:<12} ERROR: {error}")
            continue
        warm = times[1:] or times
        print(f"{name:<12} fetch times {', '.join(f'{t:.2f}' for t in times)} s -> warm median "
              f"{statistics.median(warm):.2f} s ({note})")

    days = [date.today() + timedelta(days=n) for n in range(DAYS)]
    counts = {name: per_day(r[1]) for name, r in results.items() if r[1] is not None}
    if counts:
        print("\nEvents per day (compare with the Calendar app):")
        print("  day          " + "".join(f"{name:>13}" for name in counts))
        for day in days:
            row = [counts[name][day] for name in counts]
            flag = "   <- differs" if len(set(row)) > 1 else ""
            print(f"  {day:%a %d %b}   " + "".join(f"{n:>13}" for n in row) + flag)
        print()
        for name, r in results.items():
            if r[1] is not None:
                show(r[1], name)
                print()

    print("Rule: 1 correct (matches Calendar, also a repeating event), 2 warm median <= "
          f"{MAX_FETCH_S} s, 3 tie -> applescript (no install). Sir checks 1, then we decide.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)

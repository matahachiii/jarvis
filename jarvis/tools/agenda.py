"""
Agenda tool (Phase 5 step 2): read sir's calendar. READ-ONLY: nothing here can add, change or delete an event.

Reads the same calendars as the Calendar app (iCloud, synced with the iPhone) through EventKit
(pyobjc-framework-EventKit). Chosen in bench_calendar.py: 0.01 s per week (AppleScript: 22 s).
EventKit does not see the "Siri suggestions" calendar (stays found in Mail): known limitation.

Python works out the dates ("tomorrow", "friday", "next week"), not the model: the 4B model does
not know today's date reliably. The answer is short and speakable, with 12-hour times ("5 pm"),
and never longer than the registry's 400 characters (it says how many events were left out).

Calendar access: macOS asks once per app ("Jarvis would like full access to your calendars", or "Terminal ..."), but
only when a program requests it. Until 23 Dec 2026 only bench_calendar.py did that, so Jarvis.app never got the
question. Now the tool requests it at the first calendar question, does not wait for the click, and says so.
Touches the real system: reads the calendars only.
"""

import re
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from jarvis.tools.registry import MAX_RESULT_CHARS, ToolResult, tool

MAX_DAYS = 7
MAX_TITLE_CHARS = 40
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
NOT_ASKED = 0     # EKAuthorizationStatusNotDetermined: macOS has never asked for this app
FULL_ACCESS = 3   # EKAuthorizationStatusFullAccess (macOS 14+; "authorized" on older macOS)


@dataclass
class Event:
    title: str
    start: datetime
    end: datetime
    all_day: bool
    calendar: str = ""


class CalendarAccessError(Exception):
    """No permission to read the calendars."""


# ------------------------------------------------------------ the real calendar (EventKit)
class EventKitCalendar:
    """One EventKit store for the whole session, created on first use (importing EventKit is slow-ish)."""

    def __init__(self):
        self._store = None
        self._asking = None            # the store that asked for access; kept, or the question could disappear
        self._lock = threading.Lock()

    def _ready(self):
        import EventKit   # noqa: F401  (pip install pyobjc-framework-EventKit==13.0; imported here: macOS only)
        status = EventKit.EKEventStore.authorizationStatusForEntityType_(EventKit.EKEntityTypeEvent)
        if status == NOT_ASKED:
            if self._asking is None:
                self._asking = EventKit.EKEventStore.alloc().init()
                if hasattr(self._asking, "requestFullAccessToEventsWithCompletion_"):        # macOS 14+
                    self._asking.requestFullAccessToEventsWithCompletion_(lambda granted, error: None)
                else:
                    self._asking.requestAccessToEntityType_completion_(EventKit.EKEntityTypeEvent,
                                                                       lambda granted, error: None)
            raise CalendarAccessError("The calendar was not read: macOS is asking sir for access right now. "
                                      "Sir should click Allow and then ask again.")
        if status != FULL_ACCESS:
            raise CalendarAccessError("Jarvis has no access to the calendar. Sir can turn it on in System Settings, "
                                      "Privacy and Security, Calendars.")
        if self._store is None:
            self._store = EventKit.EKEventStore.alloc().init()
        return self._store

    def events(self, start: datetime, end: datetime) -> list[Event]:
        from Foundation import NSDate
        with self._lock:
            store = self._ready()
            predicate = store.predicateForEventsWithStartDate_endDate_calendars_(
                NSDate.dateWithTimeIntervalSince1970_(start.timestamp()),
                NSDate.dateWithTimeIntervalSince1970_(end.timestamp()), None)
            found = store.eventsMatchingPredicate_(predicate) or []
            return [Event(str(e.title() or "untitled"),
                          datetime.fromtimestamp(e.startDate().timeIntervalSince1970()),
                          datetime.fromtimestamp(e.endDate().timeIntervalSince1970()),
                          bool(e.isAllDay()), str(e.calendar().title())) for e in found]


# The calendar and "today" Jarvis uses. Tests swap them:  agenda_tool.calendar = FakeCalendar(...)
calendar = EventKitCalendar()
today = date.today


# ------------------------------------------------------------ dates: Python decides, not the model
def resolve(day: str, now: date) -> tuple[date, int]:
    """
    Turn the model's 'day' into (first day, number of days). Raises ValueError for anything unknown.
    today / tonight / tomorrow / yesterday, a weekday (the coming one; today counts), "next friday"
    (after today), this week (today + 6), next week (next Monday + 6), the weekend, or a date.
    """
    text = " ".join(str(day).lower().replace(",", " ").split())
    text = re.sub(r"^(on|for|the)\s+", "", text)
    if text in ("today", "tonight", "now", "this evening", "this morning", "this afternoon"):
        return now, 1
    if text == "tomorrow":
        return now + timedelta(days=1), 1
    if text == "yesterday":
        return now - timedelta(days=1), 1
    if text in ("this week", "week", "the week", "the coming week", "coming week", "the next 7 days"):
        return now, 7
    if text == "next week":
        return now + timedelta(days=7 - now.weekday()), 7
    if text in ("weekend", "this weekend", "the weekend"):
        saturday = now + timedelta(days=(5 - now.weekday()) % 7)
        return (now, 1) if now.weekday() == 6 else (saturday, 2)
    match = re.fullmatch(r"(next |this |coming )?(\w+)", text)
    if match and match[2] in WEEKDAYS:
        ahead = (WEEKDAYS.index(match[2]) - now.weekday()) % 7
        if match[1] == "next " and ahead == 0:
            ahead = 7
        return now + timedelta(days=ahead), 1
    try:
        return date.fromisoformat(text), 1
    except ValueError:
        pass
    words = text.split()
    if len(words) > 1 and words[0] in WEEKDAYS:          # "friday 18 december": the date decides
        text = " ".join(words[1:])
    return _spoken_date(text, now), 1


def _spoken_date(text: str, now: date) -> date:
    """'20 december', 'december 20th', '20/12', '20 dec 2026'. Without a year: the next such date (a month back counts)."""
    text = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", text)
    day = month = year = None
    if m := re.fullmatch(r"(\d{1,2})[/.](\d{1,2})(?:[/.](\d{4}))?", text):          # 20/12 (day first, Belgian)
        day, month, year = int(m[1]), int(m[2]), m[3] and int(m[3])
    else:
        words = text.replace("of ", "").split()
        numbers = [int(w) for w in words if w.isdigit()]
        names = [i + 1 for w in words for i, name in enumerate(MONTHS) if len(w) >= 3 and name.startswith(w)]
        if len(names) == 1 and 1 <= len(numbers) <= 2 and len(words) == len(numbers) + 1:
            month = names[0]
            day = next((n for n in numbers if n <= 31), None)
            year = next((n for n in numbers if n > 31), None)
    try:
        result = date(year or now.year, month, day)
    except (TypeError, ValueError):
        raise ValueError(f"I don't understand the day '{text}'. Use today, tomorrow, a weekday, "
                         f"this week, next week, or a date like 2026-12-20.") from None
    if not year and result < now - timedelta(days=31):
        result = date(now.year + 1, month, day)
    return result


# ------------------------------------------------------------ speakable text
def _clock(moment: datetime) -> str:
    """17:00 -> '5 pm', 8:30 -> '8:30 am' (the speech normalizer reads both well)."""
    hour = moment.hour % 12 or 12
    minutes = f":{moment.minute:02d}" if moment.minute else ""
    return f"{hour}{minutes} {'am' if moment.hour < 12 else 'pm'}"


def _ordinal(n: int) -> str:
    """18 -> '18th': spoken as 'eighteenth' instead of 'eighteen'."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _day_name(day: date, now: date, capital: bool = True) -> str:
    label = f"{day:%A} {_ordinal(day.day)} {day:%B}"
    relative = {0: "today", 1: "tomorrow", -1: "yesterday"}.get((day - now).days)
    if not relative:
        return label
    return f"{relative.capitalize() if capital else relative}, {label}"


def _describe(event: Event, day: date) -> str:
    title = event.title.strip()
    if len(title) > MAX_TITLE_CHARS:
        title = title[:MAX_TITLE_CHARS].rstrip() + "..."
    last_day = (event.end - timedelta(seconds=1)).date() if event.end > event.start else event.start.date()
    if event.all_day:
        return f"all day, {title}" + (f" (until {last_day:%A})" if last_day > day else "")
    if last_day > event.start.date():           # several days: the times alone would mislead
        return (f"from {event.start:%A} {_clock(event.start)} until {last_day:%A} {_clock(event.end)}, {title}")
    return f"{_clock(event.start)} to {_clock(event.end)}, {title}"


def describe_days(events: list[Event], first: date, count: int, now: date,
                  limit: int = MAX_RESULT_CHARS) -> str:
    """
    One sentence per day ('nothing' for an empty day), events in time order, all-day ones first.
    Never longer than `limit`: what does not fit is counted ('And 3 more events; ask about one day').
    """
    first_moment = datetime.combine(first, datetime.min.time())
    days = []
    for offset in range(count):
        day = first + timedelta(days=offset)
        todays = [e for e in events
                  if e.start.date() == day or (offset == 0 and e.start < first_moment < e.end)]
        todays.sort(key=lambda e: (not e.all_day, e.start, e.title.lower()))
        days.append((_day_name(day, now), [_describe(e, day) for e in todays]))

    total = sum(len(items) for _, items in days)
    if total == 0:
        name = _day_name(first, now, capital=False)
        span = name if count == 1 else f"{name} and the {count - 1} days after"
        return f"Nothing on the calendar for {span}."

    budget = limit - 60                       # room for the "And N more events" sentence
    text, shown = "", 0
    for label, items in days:
        if not items:
            piece = f"{label}: nothing."
            if len(text) + 1 + len(piece) > budget:
                break
            text = f"{text} {piece}".strip()
            continue
        piece, full = None, True
        for item in items:
            candidate = f"{label}: {item}" if piece is None else f"{piece}; {item}"
            if len(text) + 1 + len(candidate) + 1 > budget:
                full = False
                break
            piece = candidate
            shown += 1
        if piece:
            text = f"{text} {piece}.".strip()
        if not full:
            break
    left = total - shown
    if left:
        text = f"{text} And {left} more {'event' if left == 1 else 'events'}; ask about one day for details.".strip()
    return text


# ------------------------------------------------------------ the tool
@tool("Read sir's calendar (read-only): his appointments, deadlines and plans for a day or a few days. "
      "Use it for any question about his schedule or free time. It cannot add, change or delete events.",
      {"day": ("string", "today, tomorrow, a weekday like friday, this week, next week, the weekend, "
                         "or a date like 2026-12-20"),
       "days": ("integer", "how many days from that day, 1 to 7")},
      optional=("days",), agent="agenda")
def agenda(day, days=None):
    now = today()
    try:
        first, implied = resolve(day, now)
    except ValueError as error:
        return ToolResult(False, str(error))
    count = days if days is not None else implied
    if not 1 <= count <= MAX_DAYS:
        return ToolResult(False, f"I can read 1 to {MAX_DAYS} days at once, not {count}.")
    start = datetime.combine(first, datetime.min.time())
    try:
        events = calendar.events(start, start + timedelta(days=count))
    except CalendarAccessError as error:
        return ToolResult(False, str(error))
    except ImportError:
        return ToolResult(False, "The calendar library is missing: pip install pyobjc-framework-EventKit==13.0")
    return ToolResult(True, describe_days(events, first, count, now))

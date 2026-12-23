"""
Unit tests for Phase 5 step 2: the agenda tool (jarvis/tools/agenda.py).

  - resolve(): Python turns "tomorrow", "friday", "next week", "20 december" into dates (not the model)
  - describe_days(): short speakable text, all-day first, multi-day events, never over 400 characters
  - the `agenda` tool through the registry (as the model calls it), with a FAKE calendar
  - EventKitCalendar with a stub EventKit module: no access -> clear message, events converted

No real calendar, no macOS: runs anywhere. "Today" is pinned to Thursday 17th December 2026.
Run:  python -m unittest test_agenda_unit
"""

import sys
import types
import unittest
from datetime import date, datetime
from unittest import mock

import jarvis.tools  # noqa: F401  (registers every tool, including agenda)
import jarvis.tools.agenda as agenda_tool
from jarvis.tools.agenda import (CalendarAccessError, Event, EventKitCalendar, describe_days, resolve)
from jarvis.tools.registry import MAX_RESULT_CHARS, registry

NOW = date(2026, 12, 17)   # a Thursday


def at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute)


class FakeCalendar:
    """Returns its events that overlap the asked window, like EventKit's predicate; remembers the window."""

    def __init__(self, events=(), error=None):
        self.list = list(events)
        self.error = error
        self.asked = []

    def events(self, start, end):
        self.asked.append((start, end))
        if self.error:
            raise self.error
        return [e for e in self.list if e.start < end and e.end > start]


WEEK = [
    Event("nairobi to mombassa", at(17, 0), at(18, 0), True),
    Event("terug naar belgie", at(18, 17), at(18, 18), False),
    Event("ilias sturen", at(19, 11), at(19, 12), False),
    Event("Luna sturen", at(19, 13), at(19, 14), False),
    Event("topanga sturen", at(19, 18), at(19, 19), False),
    Event("raclette manu", at(20, 19), at(20, 20), False),
    Event("lopen huizingen", at(21, 8, 30), at(21, 9, 30), False),
    Event("diploma bachelor ophalen", at(21, 11), at(21, 12), False),
    Event("secret santa", at(21, 20), at(21, 21), False),
    Event("game night anass", at(22, 19), at(22, 20), False),
    Event("kerstmarkt", at(23, 18), at(23, 19), False),
]


# ============================================================ dates
class TestResolve(unittest.TestCase):

    def check(self, text, expected_day, expected_days=1):
        self.assertEqual(resolve(text, NOW), (expected_day, expected_days), text)

    def test_relative_days(self):
        self.check("today", NOW)
        self.check("Tonight", NOW)
        self.check("tomorrow", date(2026, 12, 18))
        self.check("yesterday", date(2026, 12, 16))

    def test_weekdays(self):
        self.check("friday", date(2026, 12, 18))
        self.check("on Monday", date(2026, 12, 21))
        self.check("thursday", NOW)                              # today counts
        self.check("next thursday", date(2026, 12, 24))          # ... but not after "next"
        self.check("this saturday", date(2026, 12, 19))

    def test_ranges(self):
        self.check("this week", NOW, 7)
        self.check("next week", date(2026, 12, 21), 7)          # next Monday
        self.check("the weekend", date(2026, 12, 19), 2)
        self.assertEqual(resolve("weekend", date(2026, 12, 20)), (date(2026, 12, 20), 1))   # on a Sunday

    def test_dates(self):
        self.check("2026-12-20", date(2026, 12, 20))
        self.check("20 december", date(2026, 12, 20))
        self.check("December 20th", date(2026, 12, 20))
        self.check("the 20th of December", date(2026, 12, 20))
        self.check("20/12", date(2026, 12, 20))                 # day first, as in Belgium
        self.check("Friday, 18th December", date(2026, 12, 18))
        self.check("5 january", date(2027, 1, 5))                # no year: the coming one
        self.check("10 december", date(2026, 12, 10))            # a week ago: still this year
        self.check("3 march 2027", date(2027, 3, 3))

    def test_unknown(self):
        for text in ["someday", "13/14", "31 february", "", "the day after the party"]:
            with self.assertRaisesRegex(ValueError, "don't understand"):
                resolve(text, NOW)


# ============================================================ text
class TestDescribe(unittest.TestCase):

    def test_one_day(self):
        text = describe_days(WEEK, date(2026, 12, 18), 1, NOW)
        self.assertEqual(text, "Tomorrow, Friday 18th December: 5 pm to 6 pm, terug naar belgie.")

    def test_all_day_first_then_time_order(self):
        events = [Event("late", at(19, 20), at(19, 21), False), Event("early", at(19, 8, 15), at(19, 9), False),
                  Event("holiday", at(19, 0), at(20, 0), True)]
        text = describe_days(events, date(2026, 12, 19), 1, NOW)
        self.assertEqual(text, "Saturday 19th December: all day, holiday; 8:15 am to 9 am, early; 8 pm to 9 pm, late.")

    def test_empty(self):
        self.assertEqual(describe_days([], NOW, 1, NOW), "Nothing on the calendar for today, Thursday 17th December.")
        self.assertEqual(describe_days([], NOW, 7, NOW),
                         "Nothing on the calendar for today, Thursday 17th December and the 6 days after.")

    def test_empty_day_inside_a_range(self):
        text = describe_days(WEEK, date(2026, 12, 23), 2, NOW)
        self.assertEqual(text, "Wednesday 23rd December: 6 pm to 7 pm, kerstmarkt. Thursday 24th December: nothing.")

    def test_multi_day_events(self):
        trip = Event("Trip to Ghent", at(19, 9), at(21, 17), False)
        holiday = Event("Holiday", at(19, 0), at(22, 0), True)
        text = describe_days([trip, holiday], date(2026, 12, 20), 1, NOW)   # asked on a day in the middle
        self.assertIn("all day, Holiday (until Monday)", text)
        self.assertIn("from Saturday 9 am until Monday 5 pm, Trip to Ghent", text)

    def test_long_title_is_cut(self):
        text = describe_days([Event("x" * 80, at(18, 9), at(18, 10), False)], date(2026, 12, 18), 1, NOW)
        self.assertIn("x" * 40 + "...", text)
        self.assertNotIn("x" * 41, text)

    def test_a_full_week_fits_and_counts_what_is_left(self):
        text = describe_days(WEEK, NOW, 7, NOW)
        self.assertLessEqual(len(text), MAX_RESULT_CHARS)
        shown = sum(e.title in text for e in WEEK)
        self.assertGreater(shown, 2)
        self.assertIn(f"And {len(WEEK) - shown} more events; ask about one day for details.", text)

    def test_one_very_busy_day_is_cut_per_event(self):
        busy = [Event(f"meeting number {n:02d} with a long name", at(18, 8 + n // 2, 30 * (n % 2)),
                      at(18, 9 + n // 2), False) for n in range(20)]
        text = describe_days(busy, date(2026, 12, 18), 1, NOW)
        self.assertLessEqual(len(text), MAX_RESULT_CHARS)
        self.assertTrue(text.startswith("Tomorrow, Friday 18th December: 8 am to 9 am, meeting number 00"))
        shown = sum(f"number {n:02d}" in text for n in range(20))
        self.assertIn(f"And {20 - shown} more events", text)


# ============================================================ the tool
class TestAgendaTool(unittest.TestCase):

    def setUp(self):
        self.calendar = FakeCalendar(WEEK)
        for name, value in (("calendar", self.calendar), ("today", lambda: NOW)):
            patcher = mock.patch.object(agenda_tool, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_tool(self, **args):
        return registry.execute("agenda", args)

    def test_registered(self):
        tool = registry.get("agenda")
        self.assertEqual((tool.agent, tool.risk, tool.optional), ("agenda", "safe", ("days",)))
        self.assertEqual(tool.schema()["function"]["parameters"]["required"], ["day"])

    def test_tomorrow(self):
        result = self.run_tool(day="tomorrow")
        self.assertTrue(result.success)
        self.assertEqual(result.message, "Tomorrow, Friday 18th December: 5 pm to 6 pm, terug naar belgie.")
        self.assertEqual(self.calendar.asked, [(datetime(2026, 12, 18), datetime(2026, 12, 19))])

    def test_days_widens_the_window(self):
        self.run_tool(day="today", days=3)
        self.assertEqual(self.calendar.asked, [(datetime(2026, 12, 17), datetime(2026, 12, 20))])

    def test_days_as_text(self):
        self.assertTrue(self.run_tool(day="today", days="2").success)   # small models send "2"

    def test_week_from_the_word(self):
        self.run_tool(day="next week")
        self.assertEqual(self.calendar.asked, [(datetime(2026, 12, 21), datetime(2026, 12, 28))])

    def test_too_many_days(self):
        for days in (0, 8, 14):
            result = self.run_tool(day="today", days=days)
            self.assertFalse(result.success)
            self.assertIn("1 to 7 days", result.message)
        self.assertEqual(self.calendar.asked, [])

    def test_unknown_day(self):
        result = self.run_tool(day="someday")
        self.assertFalse(result.success)
        self.assertIn("don't understand", result.message)

    def test_no_access(self):
        self.calendar.error = CalendarAccessError("Jarvis has no access to the calendar.")
        result = self.run_tool(day="today")
        self.assertFalse(result.success)
        self.assertIn("no access", result.message)

    def test_library_missing(self):
        self.calendar.error = ImportError("No module named 'EventKit'")
        result = self.run_tool(day="today")
        self.assertFalse(result.success)
        self.assertIn("pip install pyobjc-framework-EventKit", result.message)


# ============================================================ EventKit (stubbed)
class StubDate:
    def __init__(self, moment):
        self.moment = moment

    def timeIntervalSince1970(self):
        return self.moment.timestamp()


class StubEvent:
    def __init__(self, title, start, end, all_day=False):
        self._t, self._s, self._e, self._a = title, start, end, all_day

    def title(self):
        return self._t

    def startDate(self):
        return StubDate(self._s)

    def endDate(self):
        return StubDate(self._e)

    def isAllDay(self):
        return self._a

    def calendar(self):
        return types.SimpleNamespace(title=lambda: "Personnel")


class TestEventKitCalendar(unittest.TestCase):

    def stub_modules(self, status, events):
        store = mock.MagicMock()
        store.eventsMatchingPredicate_.return_value = events
        ek_store = mock.MagicMock()
        ek_store.authorizationStatusForEntityType_.return_value = status
        ek_store.alloc.return_value.init.return_value = store
        eventkit = types.SimpleNamespace(EKEventStore=ek_store, EKEntityTypeEvent=0)
        foundation = types.SimpleNamespace(NSDate=types.SimpleNamespace(dateWithTimeIntervalSince1970_=lambda t: t))
        patcher = mock.patch.dict(sys.modules, {"EventKit": eventkit, "Foundation": foundation})
        patcher.start()
        self.addCleanup(patcher.stop)
        return store

    def test_no_access(self):
        self.stub_modules(status=2, events=[])
        with self.assertRaisesRegex(CalendarAccessError, "System Settings"):
            EventKitCalendar().events(datetime(2026, 12, 17), datetime(2026, 12, 18))
        ek_store = sys.modules["EventKit"].EKEventStore
        ek_store.alloc.return_value.init.return_value.requestFullAccessToEventsWithCompletion_.assert_not_called()

    def test_never_asked_then_allowed(self):
        store = self.stub_modules(status=0, events=[])
        cal = EventKitCalendar()
        for _ in range(2):                                    # a second question while the dialog is still open
            with self.assertRaisesRegex(CalendarAccessError, "click Allow"):
                cal.events(datetime(2026, 12, 17), datetime(2026, 12, 18))
        store.requestFullAccessToEventsWithCompletion_.assert_called_once()
        store.eventsMatchingPredicate_.assert_not_called()
        ek_store = sys.modules["EventKit"].EKEventStore
        ek_store.authorizationStatusForEntityType_.return_value = 3
        self.assertEqual(cal.events(datetime(2026, 12, 17), datetime(2026, 12, 18)), [])
        self.assertEqual(ek_store.alloc.call_count, 2)        # a fresh store: the old one knew no calendars

    def test_never_asked_on_an_older_macos(self):
        store = self.stub_modules(status=0, events=[])
        del store.requestFullAccessToEventsWithCompletion_
        with self.assertRaises(CalendarAccessError):
            EventKitCalendar().events(datetime(2026, 12, 17), datetime(2026, 12, 18))
        store.requestAccessToEntityType_completion_.assert_called_once()

    def test_events_are_converted_and_the_store_is_kept(self):
        store = self.stub_modules(status=3, events=[StubEvent(None, at(18, 17), at(18, 18)),
                                                     StubEvent("Holiday", at(24, 0), at(25, 0), True)])
        cal = EventKitCalendar()
        events = cal.events(datetime(2026, 12, 17), datetime(2026, 12, 25))
        self.assertEqual(events[0], Event("untitled", at(18, 17), at(18, 18), False, "Personnel"))
        self.assertTrue(events[1].all_day)
        start, end, calendars = store.predicateForEventsWithStartDate_endDate_calendars_.call_args[0]
        self.assertEqual((start, end, calendars),
                         (datetime(2026, 12, 17).timestamp(), datetime(2026, 12, 25).timestamp(), None))
        cal.events(datetime(2026, 12, 17), datetime(2026, 12, 18))
        self.assertEqual(sys.modules["EventKit"].EKEventStore.alloc.call_count, 1)   # one store per session


if __name__ == "__main__":
    unittest.main()

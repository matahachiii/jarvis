"""
Unit tests for Phase 6: the live village server (jarvis/village.py).

  - LogFollower: only new lines, new sessions, half-written and broken lines, a restarted server
  - privacy: no question, answer, argument or calendar text ever reaches the page
  - the server: page files, /events, nothing else from this Mac, only our own address

Uses temporary folders and a real server on a free port. No Jarvis, no browser, no internet.
Run:  python -m unittest test_village_unit
"""

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from jarvis.village import LogFollower, make_server, to_village

TOOL = {"timestamp": "2026-12-17T16:30:27", "role": "tool", "text": "agenda(day='tomorrow')", "tool": "agenda",
        "agent": "agenda", "arguments": {"day": "tomorrow"}, "risk": "safe", "confirmed": None, "success": True,
        "message": "Tomorrow: SECRET dentist at 9 am.", "started": "2026-12-17T16:30:26.964", "duration_s": 0.687}
USER = {"role": "user", "text": "SECRET question"}
ANSWER = {"role": "assistant", "text": "SECRET answer", "stats": {}}


class TempLogs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.old = self.folder / "session_2026-12-17_10-00-00.jsonl"
        self.write(self.old, USER, TOOL)

    def write(self, path, *records):
        with path.open("a", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record) + "\n")


class TestToVillage(unittest.TestCase):
    def test_tool_line(self):
        self.assertEqual(to_village(TOOL), {"role": "tool", "tool": "agenda", "agent": "agenda", "success": True,
                                            "declined": False, "duration_s": 0.687})

    def test_nothing_private(self):
        for record in (TOOL, USER, ANSWER):
            text = json.dumps(to_village(record))
            self.assertNotIn("SECRET", text)
            self.assertNotIn("tomorrow", text)

    def test_declined_and_unknown_tool(self):
        self.assertTrue(to_village({**TOOL, "confirmed": False, "success": False})["declined"])
        self.assertFalse(to_village({**TOOL, "confirmed": True})["declined"])
        self.assertEqual(to_village({**TOOL, "agent": None})["agent"], "jarvis")

    def test_other_lines_are_ignored(self):
        self.assertIsNone(to_village({"role": "system", "text": "SECRET prompt"}))
        self.assertIsNone(to_village({"role": "event", "text": "memory refreshed", "agent": "memory"}))


class TestLogFollower(TempLogs):
    def test_old_lines_are_skipped(self):
        self.assertEqual(LogFollower(self.folder).since(None), {"next": 0, "events": []})

    def test_new_lines_in_order_and_only_once(self):
        follower = LogFollower(self.folder)
        self.write(self.old, USER, TOOL, ANSWER)
        answer = follower.since(0)
        self.assertEqual([event["role"] for event in answer["events"]], ["user", "tool", "assistant"])
        self.assertEqual(follower.since(answer["next"])["events"], [])

    def test_new_session_is_read_from_its_first_line(self):
        follower = LogFollower(self.folder)
        self.write(self.folder / "session_2026-12-17_11-00-00.jsonl", USER, TOOL)
        self.assertEqual(len(follower.since(0)["events"]), 2)

    def test_half_written_line_waits(self):
        follower = LogFollower(self.folder)
        line = json.dumps(TOOL) + "\n"
        with self.old.open("a") as file:
            file.write(line[:40])
        self.assertEqual(follower.since(0)["events"], [])
        with self.old.open("a") as file:
            file.write(line[40:])
        self.assertEqual(len(follower.since(0)["events"]), 1)

    def test_broken_lines_do_not_stop_it(self):
        follower = LogFollower(self.folder)
        with self.old.open("a") as file:
            file.write("{broken\n[1, 2]\n\n")
        self.write(self.old, TOOL)
        self.assertEqual(len(follower.since(0)["events"]), 1)

    def test_page_from_before_a_restart_starts_from_now(self):
        follower = LogFollower(self.folder)
        self.write(self.old, TOOL)
        self.assertEqual(follower.since(57), {"next": 1, "events": []})

    def test_two_tabs_both_get_everything(self):
        follower = LogFollower(self.folder)
        self.write(self.old, TOOL)
        self.assertEqual(follower.since(0), follower.since(0))

    def test_no_logs_yet(self):
        empty = self.folder / "empty"
        self.assertEqual(LogFollower(empty).since(None)["next"], 0)


class TestServer(TempLogs):
    def setUp(self):
        super().setUp()
        self.page = self.folder / "village"
        self.page.mkdir()
        for name in ("index.html", "village.js", "sprites.js"):
            (self.page / name).write_text(f"content of {name}")
        (self.folder / ".env").write_text("SECRET key")
        self.server = make_server(self.folder, self.page, port=0)     # 0 = any free port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def get(self, path, host=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        connection.request("GET", path, headers={"Host": host} if host else {})
        response = connection.getresponse()
        body = response.read().decode()
        connection.close()
        return response.status, body

    def test_only_reachable_from_this_mac(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_page_files(self):
        self.assertEqual(self.get("/"), (200, "content of index.html"))
        self.assertEqual(self.get("/village.js?x=1"), (200, "content of village.js"))
        self.assertEqual(self.get("/sprites.js")[0], 200)

    def test_nothing_else(self):
        for path in ("/.env", "/../.env", "/%2e%2e/.env", "//etc/passwd", "/session_2026-12-17_10-00-00.jsonl"):
            status, body = self.get(path)
            self.assertEqual(status, 404, path)
            self.assertNotIn("SECRET", body)

    def test_events(self):
        first = json.loads(self.get("/events?after=")[1])
        self.assertEqual(first, {"next": 0, "events": []})
        self.write(self.old, TOOL)
        status, body = self.get(f"/events?after={first['next']}")
        self.assertEqual((status, json.loads(body)["events"][0]["agent"]), (200, "agenda"))
        self.assertNotIn("SECRET", body)

    def test_strange_numbers(self):
        for after in ("-1", "abc", "999", "1.5"):
            self.assertEqual(self.get(f"/events?after={after}")[0], 200)

    def test_the_hud(self):
        page = Path(__file__).parent / "village"
        for name in ("hud.html", "hud.js"):
            (self.page / name).write_bytes((page / name).read_bytes())
        status, body = self.get("/hud")
        self.assertEqual(status, 200)
        self.assertIn('src="hud.js"', body)
        self.assertEqual(self.get("/hud.js")[0], 200)
        self.assertEqual(self.get("/hud.html")[0], 404)           # only the names in PAGE_FILES

    def test_other_websites_are_refused(self):
        self.assertEqual(self.get("/events?after=0", host="evil.example.com")[0], 403)
        self.assertEqual(self.get("/events?after=0", host="localhost:8765")[0], 200)


if __name__ == "__main__":
    unittest.main()

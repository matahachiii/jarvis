"""
Unit tests for Phase 7 step 4: the live channel (jarvis/core/live.py) and the HUD server (jarvis/hud.py).

  - live: nothing happens before start(); one line per moment, in order; a new session replaces the file
  - the moments of a real turn: typed, spoken, with a tool, "Hey Jarvis" + yes/no, after an error
  - the Speaker says WHEN each sentence starts to sound, and how long it lasts
  - LiveFollower: a page that just opened, news, a new session, a crash, half-written lines, waiting
  - Health: running, restarting, does not restart
  - the server: never to another website; the village still gets no text

Fakes only, temporary folders, a real server on a free port. No Jarvis, no browser, no sound.
Run:  python -m unittest test_hud_unit
"""

import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from jarvis import hud
from jarvis.autostart import SEARXNG
from jarvis.core import live, voice_loop
from jarvis.hud import Health, LiveFollower
from jarvis.village import make_server
from test_agent import INTERRUPT, call
from test_voice_listen import BLOCK, QUESTION, SILENCE, SPEECH, accepted, blocks, run_loop
from test_voice_loop import FakeLog, FakeSpeaker, new_conversation, run_answer
from test_voice_speaker import FakeTTS, feed_words, make_speaker

START = {"kind": "start", "mode": "listen", "pid": os.getpid(), "session": 111}


class Folder(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "live.jsonl"

    def write(self, *moments, mode="a"):
        with self.path.open(mode, encoding="utf-8") as file:
            for moment in moments:
                file.write(json.dumps(moment) + "\n")

    def lines(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]


class TestLive(Folder):
    def test_nothing_before_start(self):
        with mock.patch.object(live, "_moments") as moments:
            live.tell("hearing")
            live.say("Hello.", 1.0)
            live.stop()
            moments.put.assert_not_called()

    def test_one_line_per_moment_in_order(self):
        self.write({"kind": "old"})
        live.start("listen", str(self.folder))
        live.start("text", str(self.folder))                 # a second start changes nothing
        live.tell("question", text="Hoe gaat het, \u00e9\u00e9n?")
        live.say("Fine, sir.", 1.23456)
        live.stop()
        live.tell("late")
        lines = self.lines()
        self.assertEqual([line["kind"] for line in lines], ["start", "question", "say", "off"])
        self.assertEqual((lines[0]["mode"], lines[0]["pid"]), ("listen", os.getpid()))
        self.assertEqual(lines[1]["text"], "Hoe gaat het, \u00e9\u00e9n?")
        self.assertEqual(lines[2], {"kind": "say", "text": "Fine, sir.", "seconds": 1.23})

    def test_written_at_once(self):
        live.start("listen", str(self.folder))
        self.addCleanup(live.stop)
        live.tell("hearing")
        deadline = time.monotonic() + 2
        while len(self.lines()) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.lines()[-1], {"kind": "hearing"})

    def test_a_folder_it_cannot_write_is_no_problem(self):
        (self.folder / "file").touch()
        live.start("text", str(self.folder / "file"))
        live.tell("ready")
        self.assertIsNone(live._thread)


class TestMomentsOfATurn(unittest.TestCase):
    def setUp(self):
        self.moments = []
        patcher = mock.patch.object(live, "tell", lambda kind, **fields: self.moments.append({"kind": kind, **fields}))
        patcher.start()
        self.addCleanup(patcher.stop)

    def kinds(self):
        return [moment["kind"] for moment in self.moments]

    def test_typed(self):
        run_answer([("It is late, sir.", [])])
        self.assertEqual(self.moments, [{"kind": "answer", "text": "It is late, sir."}, {"kind": "ready"}])

    def test_tool_first(self):
        run_answer([("", [call("get_time")]), ("It is late, sir.", [])])
        self.assertEqual(self.kinds(), ["tool", "answer", "ready"])
        self.assertEqual((self.moments[0]["tool"], self.moments[0]["agent"]), ("get_time", "jarvis"))

    def test_the_speaker_reports_to_the_hud(self):
        speaker = FakeSpeaker()
        run_answer([("Late, sir.", [])], speaker=speaker)
        self.assertIs(speaker.on_sentence, live.say)
        self.assertEqual(self.kinds(), ["answer", "ready"])

    def test_ready_again_after_control_c(self):
        run_answer([INTERRUPT])
        self.assertEqual(self.kinds(), ["ready"])

    def test_hey_jarvis(self):
        run_loop([np.zeros(BLOCK, dtype=np.float32)] + QUESTION, [[accepted()]], ["Hey Jarvis, what time is it?"],
                 [("It is late, sir.", [])])
        self.assertEqual(self.kinds(), ["hearing", "question", "answer", "ready"])
        self.assertEqual(self.moments[1]["text"], "What time is it?")

    def test_yes_or_no_by_voice(self):
        run_loop([np.zeros(BLOCK, dtype=np.float32)] + QUESTION + QUESTION, [[accepted()]],
                 ["Hey Jarvis, close Notes.", "Yes, please."],
                 [("", [call("quit_app", app_name="Notes")]), ("Closed, sir.", [])])
        self.assertEqual(self.kinds(), ["hearing", "question", "tool", "hearing", "thinking", "answer", "ready"])
        self.assertEqual(self.moments[3], {"kind": "hearing", "confirm": True})

    def test_push_to_talk(self):
        with mock.patch.object(voice_loop, "flush_typed_input"), mock.patch.object(voice_loop, "Microphone"), \
                mock.patch.object(voice_loop, "Speaker", lambda tts: FakeSpeaker()), \
                mock.patch.object(voice_loop, "listen", return_value=None), \
                mock.patch.object(voice_loop, "answer", return_value=None), \
                mock.patch("builtins.print"), \
                mock.patch("builtins.input", side_effect=["How are you?", "", EOFError]):
            voice_loop.conversation_loop(None, new_conversation(), None, None, "Jarvis", {}, FakeLog())
        self.assertEqual(self.moments[0], {"kind": "question", "text": "How are you?"})
        self.assertEqual(self.kinds()[-1], "ready")

    def test_nothing_said(self):
        run_loop([np.zeros(BLOCK, dtype=np.float32)] + blocks(SPEECH, 0.8) + blocks(SILENCE, 12), [[accepted()]],
                 ["Hey Jarvis."] * 9, [], max_turns=1)
        self.assertEqual(self.kinds(), ["hearing", "hearing", "ready"])       # after "Yes, sir?" he listens again


class TestSpeakerMoments(unittest.TestCase):
    def test_when_it_sounds_not_when_it_is_made(self):
        heard = []
        speaker, streams = make_speaker(FakeTTS(delay_s=0.005))
        speaker.on_sentence = lambda text, seconds: heard.append((text, seconds, len(streams[0].played)))
        feed_words(speaker, "Certainly, sir. The volume is at 40%.")
        speaker.finish()
        self.assertEqual([entry[0] for entry in heard], ["Certainly, sir.", "The volume is at 40%."])     # as written
        self.assertEqual([entry[1] for entry in heard], [0.05, 0.05])                    # 50 samples at 1000 Hz
        for (_, _, block), value in zip(heard, (0.1, 0.2)):
            self.assertIn(np.float32(value), streams[0].played[block])                   # in this very block

    def test_stop_drops_the_texts_too(self):
        heard = []
        speaker, _ = make_speaker(FakeTTS(delay_s=0.02))
        speaker.on_sentence = lambda text, seconds: heard.append(text)
        feed_words(speaker, " ".join(f"Sentence number {i}." for i in range(10)))
        time.sleep(0.05)
        speaker.stop()
        self.assertLess(len(heard), 10)
        self.assertEqual(len(speaker._captions), 0)


class TestFollower(Folder):
    def setUp(self):
        super().setUp()
        self.follower = LiveFollower(self.folder)

    def news(self, session="", after=0, alive=True, wait_s=0.0):
        return self.follower.news(session, after, alive, wait_s)

    def test_no_session_yet(self):
        news = self.news(alive=None)
        self.assertEqual((news["session"], news["alive"], news["events"]), ("", False, []))

    def test_a_new_page_gets_only_how_it_is_now(self):
        self.write(START, {"kind": "question", "text": "a"}, {"kind": "ready"})
        news = self.news()
        self.assertEqual(news, {"session": "111", "next": 3, "alive": True, "mode": "listen",
                                "events": [{"kind": "ready"}]})

    def test_news_in_order(self):
        self.write(START, {"kind": "ready"})
        self.assertEqual(self.news("111", 2)["events"], [])
        self.write({"kind": "hearing"}, {"kind": "question", "text": "a"})
        news = self.news("111", 2)
        self.assertEqual(([event["kind"] for event in news["events"]], news["next"]), (["hearing", "question"], 4))

    def test_another_session(self):
        self.write(START, {"kind": "ready"}, {"kind": "ready"})
        self.write({**START, "session": 222}, mode="w")
        news = self.news("111", 3)
        self.assertEqual((news["session"], news["next"], news["events"][0]["kind"]), ("222", 1, "start"))
        self.path.unlink()
        start = time.monotonic()
        self.assertEqual(self.news("222", 1, alive=False, wait_s=3)["session"], "")
        self.assertLess(time.monotonic() - start, 1)

    def test_quit_and_crash(self):
        self.write(START, {"kind": "off"})
        self.assertFalse(self.news("111", 1)["alive"])
        self.write({**START, "pid": 2 ** 22 + 12345}, {"kind": "say", "text": "a"}, mode="w")
        self.assertFalse(self.news("111", 2)["alive"])

    def test_broken_and_half_lines(self):
        self.write(START)
        with self.path.open("a") as file:
            file.write('broken\n[1]\n{"kind": "ready"}\n{"kind": "hea')
        self.assertEqual([event["kind"] for event in self.follower.read()], ["start", "ready"])
        self.path.write_text('{"kind": "ready"}\n')                  # no start line: not a session
        self.assertEqual(self.follower.read(), [])

    def test_waits_until_something_happens(self):
        self.write(START)
        threading.Timer(0.15, self.write, args=({"kind": "hearing"},)).start()
        start = time.monotonic()
        news = self.news("111", 1, wait_s=5)
        self.assertEqual(news["events"], [{"kind": "hearing"}])
        self.assertTrue(0.1 < time.monotonic() - start < 0.6)
        start = time.monotonic()
        self.assertEqual(self.news("111", 2, wait_s=0.2)["events"], [])
        self.assertTrue(0.19 < time.monotonic() - start < 0.6)

    def test_notices_a_crash_while_waiting(self):
        self.write(START)
        with mock.patch.object(hud, "ALIVE_S", 0.05), \
                mock.patch.object(hud.psutil, "pid_exists", side_effect=[True, True] + [False] * 99):
            start = time.monotonic()
            self.assertFalse(self.news("111", 1, wait_s=5)["alive"])
            self.assertLess(time.monotonic() - start, 1)


class TestHealth(unittest.TestCase):
    def setUp(self):
        self.now, self.port, self.real = 1000.0, True, True
        self.asked = 0

        def answers(service):
            self.asked += 1
            return self.real

        for name, fake in (("port_in_use", lambda port: self.port), ("answers", answers)):
            patcher = mock.patch.object(hud, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.health = Health(clock=lambda: self.now)

    def status(self):
        return self.health.service(SEARXNG)["status"]

    def test_running_and_seldom_a_real_question(self):
        for _ in range(10):
            self.assertEqual(self.status(), "ok")
            self.now += 3
        self.assertEqual(self.asked, 1)
        self.now += 60
        self.status()
        self.assertEqual(self.asked, 2)

    def test_restarting_then_given_up_then_back(self):
        self.assertEqual(self.status(), "ok")
        self.port = False
        self.assertEqual(self.status(), "busy")
        self.now += 29
        self.assertEqual(self.status(), "busy")
        self.now += 2
        self.assertEqual(self.status(), "down")
        self.port = True
        self.assertEqual(self.status(), "ok")
        self.port = False
        self.assertEqual(self.status(), "busy")               # the clock starts again
        self.port, self.asked = True, 0
        self.status()
        self.assertEqual(self.asked, 1)                       # after a restart first a real question

    def test_port_open_but_no_answer(self):
        self.real = False
        self.assertEqual(self.status(), "busy")
        self.now += 31
        self.assertEqual(self.status(), "down")

    def test_report(self):
        report = self.health.report()
        self.assertEqual([system["name"] for system in report["systems"]], ["Ollama", "SearXNG"])
        self.assertTrue(0 < report["ram"]["used"] <= report["ram"]["total"] + 1)
        self.assertTrue(0 <= report["cpu"] <= 100)


class TestServer(Folder):
    def setUp(self):
        super().setUp()
        self.write(START, {"kind": "question", "text": "SECRET"})
        self.server = make_server(self.folder, self.folder, port=0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def get(self, path, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        connection.request("GET", path, headers={key.replace("_", "-"): value for key, value in headers.items()})
        response = connection.getresponse()
        body = response.read().decode()
        connection.close()
        return response.status, body

    def test_the_hud_gets_the_text_the_village_never(self):
        status, body = self.get("/hud/events?session=&after=0&alive=null", Sec_Fetch_Site="same-origin")
        self.assertEqual((status, json.loads(body)["events"][0]["text"]), (200, "SECRET"))
        self.assertNotIn("SECRET", self.get("/events?after=0")[1])

    def test_other_websites_get_nothing(self):
        for path in ("/hud/events", "/hud/systems"):
            self.assertEqual(self.get(path, Sec_Fetch_Site="cross-site")[0], 403)
            self.assertEqual(self.get(path, Sec_Fetch_Site="same-site")[0], 403)
            self.assertEqual(self.get(path, Host="evil.example.com")[0], 403)

    def test_systems(self):
        status, body = self.get("/hud/systems")
        self.assertEqual((status, set(json.loads(body))), (200, {"systems", "ram", "cpu"}))


if __name__ == "__main__":
    unittest.main()

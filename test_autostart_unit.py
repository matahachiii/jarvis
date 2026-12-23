"""
Unit tests for Phase 7 step 1: jarvis/autostart.py.

  - the plist: right program, folder, settings; starts at login, restarts, not slowed down, no log on the Desktop
  - install: refuses when SearXNG is missing or still runs in a terminal; replaces an old one; leaves nothing half
  - uninstall, status, and reading the pid from launchctl

A fake launchctl and a temporary home folder: nothing on this Mac is started, stopped or changed.
Run:  python -m unittest test_autostart_unit
"""

import contextlib
import http.server
import io
import plistlib
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from jarvis import autostart
from jarvis.autostart import OLLAMA, SEARXNG, Service

PRINTED = "gui/501/x = {{\n\tactive count = 1\n\tstate = running\n\n\tpid = {pid}\n\timmediate reason = speculative\n}}"


class FakeLaunchd:
    """Knows which labels are loaded, and remembers every command."""

    def __init__(self, loaded=(), refuse=False, stuck=False):
        self.loaded, self.refuse, self.stuck = dict.fromkeys(loaded, 4321), refuse, stuck
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        code, out, err = 0, "", ""
        if args[0] == "bootstrap":
            if self.refuse:
                code, err = 5, "Bootstrap failed: 5: Input/output error"
            else:
                self.loaded[plistlib.loads(Path(args[2]).read_bytes())["Label"]] = 777
        else:
            label = args[1].split("/")[-1]
            if label not in self.loaded:
                code, err = 113, "Could not find service"
            elif args[0] == "bootout" and not self.stuck:
                del self.loaded[label]
            elif args[0] == "print":
                pid = self.loaded[label]
                out = PRINTED.format(pid=pid) if pid else "gui/501/x = {\n\tstate = not running\n}"
        return subprocess.CompletedProcess(args, code, out, err)

    def did(self, command):
        return [call for call in self.calls if call[0] == command]


class Base(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.path = self.home / "Library" / "LaunchAgents" / "local.jarvis.searxng.plist"
        self.launchd = FakeLaunchd()
        self.alive, self.busy = True, False
        for name, fake in (("launchctl", lambda *a: self.launchd(*a)), ("answers", lambda s: self.alive),
                           ("port_in_use", lambda p: self.busy), ("START_TIMEOUT_S", 0), ("STOP_TIMEOUT_S", 0)):
            patcher = mock.patch.object(autostart, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_searxng(self):
        (self.home / "searxng" / "venv" / "bin").mkdir(parents=True)
        (self.home / "searxng" / "venv" / "bin" / "python").touch()
        (self.home / "searxng" / "searxng-src").mkdir()
        (self.home / "searxng" / "settings.yml").touch()

    def run_quiet(self, function, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = function(*args)
        return result, out.getvalue()


class TestPlist(Base):
    def test_program(self):
        p = autostart.searxng_plist(Path("/Users/x"))
        self.assertEqual(p["ProgramArguments"], ["/Users/x/searxng/venv/bin/python", "-m", "searx.webapp"])
        self.assertEqual(p["WorkingDirectory"], "/Users/x/searxng/searxng-src")
        self.assertEqual(p["EnvironmentVariables"]["SEARXNG_SETTINGS_PATH"], "/Users/x/searxng/settings.yml")

    def test_behaviour(self):
        p = autostart.searxng_plist(Path("/Users/x"))
        self.assertIs(p["RunAtLoad"], True)
        self.assertIs(p["KeepAlive"], True)
        self.assertEqual(p["ProcessType"], "Interactive")
        for key in ("StandardOutPath", "StandardErrorPath"):
            self.assertEqual(p[key], "/Users/x/Library/Logs/Jarvis/searxng.log")


class TestInstall(Base):
    def test_fresh(self):
        self.make_searxng()
        done, text = self.run_quiet(autostart.install, self.home)
        self.assertTrue(done)
        self.assertEqual(plistlib.loads(self.path.read_bytes()), autostart.searxng_plist(self.home))
        self.assertEqual(self.launchd.did("bootstrap"), [("bootstrap", autostart.domain(), str(self.path))])
        self.assertTrue((self.home / "Library" / "Logs" / "Jarvis").is_dir())
        self.assertIn("starts by itself", text)

    def test_searxng_missing(self):
        done, text = self.run_quiet(autostart.install, self.home)
        self.assertFalse(done)
        self.assertIn("settings.yml", text)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.launchd.calls, [])

    def test_still_in_a_terminal(self):
        self.make_searxng()
        self.busy = True
        done, text = self.run_quiet(autostart.install, self.home)
        self.assertFalse(done)
        self.assertIn("Control+C", text)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.launchd.did("bootstrap"), [])

    def test_again_replaces_the_old_one(self):
        self.make_searxng()
        self.launchd = FakeLaunchd(loaded=[SEARXNG.label])
        self.assertTrue(self.run_quiet(autostart.install, self.home)[0])
        order = [call[0] for call in self.launchd.calls if call[0] != "print"]
        self.assertEqual(order, ["bootout", "bootstrap"])

    def test_old_one_does_not_stop(self):
        self.make_searxng()
        self.launchd = FakeLaunchd(loaded=[SEARXNG.label], stuck=True)
        self.assertFalse(self.run_quiet(autostart.install, self.home)[0])
        self.assertEqual(self.launchd.did("bootstrap"), [])

    def test_refused_leaves_nothing(self):
        self.make_searxng()
        self.launchd = FakeLaunchd(refuse=True)
        done, text = self.run_quiet(autostart.install, self.home)
        self.assertFalse(done)
        self.assertIn("Input/output error", text)
        self.assertFalse(self.path.exists())

    def test_never_answers(self):
        self.make_searxng()
        self.alive = False
        done, text = self.run_quiet(autostart.install, self.home)
        self.assertFalse(done)
        self.assertIn("searxng.log", text)


class TestUninstall(Base):
    def test_stops_and_removes(self):
        self.path.parent.mkdir(parents=True)
        self.path.touch()
        self.launchd = FakeLaunchd(loaded=[SEARXNG.label, OLLAMA.label])
        self.assertTrue(self.run_quiet(autostart.uninstall, self.home)[0])
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.launchd.loaded), [OLLAMA.label])       # never touches Ollama

    def test_nothing_installed(self):
        self.assertTrue(self.run_quiet(autostart.uninstall, self.home)[0])
        self.assertEqual(self.launchd.did("bootout"), [])


class TestStatus(Base):
    def test_pid(self):
        self.launchd = FakeLaunchd(loaded=[SEARXNG.label])
        self.assertEqual(autostart.pid_of(SEARXNG), 4321)
        self.assertIsNone(autostart.pid_of(OLLAMA))
        self.launchd.loaded[SEARXNG.label] = None                         # known, but not running
        self.assertIsNone(autostart.pid_of(SEARXNG))

    def test_four_situations(self):
        for loaded, alive, good, words in ((True, True, True, "autostart on"), (True, False, False, "not answering"),
                                           (False, True, False, "launchd has no local.jarvis"),
                                           (False, False, False, "not running")):
            self.launchd = FakeLaunchd(loaded=[SEARXNG.label] if loaded else [])
            self.alive = alive
            ok, text = autostart.describe(SEARXNG)
            self.assertEqual(ok, good, words)
            self.assertIn(words, text)

    def test_all_must_be_good(self):
        self.assertEqual(OLLAMA.label, "sh.brew.ollama")                  # as on sir's Mac, 23 Dec 2026
        self.launchd = FakeLaunchd(loaded=[SEARXNG.label])                # the first one bad, the last one good
        self.assertFalse(self.run_quiet(autostart.status)[0])
        self.alive = False
        good, text = self.run_quiet(autostart.status)
        self.assertFalse(good)
        self.assertIn("brew services start ollama", text)
        self.launchd, self.alive = FakeLaunchd(loaded=[SEARXNG.label, OLLAMA.label]), True
        self.assertTrue(self.run_quiet(autostart.status)[0])


class TestAlive(unittest.TestCase):
    """The real answers() and port_in_use(), against a small server on a free port."""

    def setUp(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response({"/good": 200, "/empty": 204}.get(self.path, 500))
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def service(self, path):
        return Service("x", "x", self.port, path, False, "")

    def test_alive_and_not(self):
        self.assertTrue(autostart.answers(self.service("/good")))
        self.assertFalse(autostart.answers(self.service("/broken")))
        self.assertFalse(autostart.answers(self.service("/empty")))
        self.assertTrue(autostart.port_in_use(self.port))
        self.server.shutdown()
        self.server.server_close()
        self.assertFalse(autostart.answers(self.service("/good")))
        self.assertFalse(autostart.port_in_use(self.port))


class TestWait(unittest.TestCase):
    def test_wait_until(self):
        results = iter([False, False, True])
        self.assertIsNotNone(autostart.wait_until(lambda: next(results), 5, every_s=0))
        self.assertIsNone(autostart.wait_until(lambda: False, 0, every_s=0))


if __name__ == "__main__":
    unittest.main()

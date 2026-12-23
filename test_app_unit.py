"""
Unit tests for Phase 7 step 5: build_app.py (Jarvis.app). The app itself is tested by hand.

  - Info.plist: right folder and page, and a text for every permission that Jarvis or his tools need
  - build: compiles and signs; a failed build leaves the old app alone; never replaces an app that is running

Fake compiler, temporary home folder: nothing is built or replaced on this Mac.
Run:  python -m unittest test_app_unit
"""

import contextlib
import io
import plistlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import build_app
from jarvis.core.config import PROJECT_ROOT


class TestPlist(unittest.TestCase):
    def test_folder_and_page(self):
        plist = build_app.info_plist()
        self.assertEqual(plist["JarvisFolder"], str(PROJECT_ROOT))
        self.assertEqual(plist["JarvisHUD"], "http://127.0.0.1:8765/hud")

    def test_a_text_for_every_permission(self):
        plist = build_app.info_plist()
        for name in ("Microphone", "Calendars", "CalendarsFullAccess", "AppleEvents", "DesktopFolder",
                     "DocumentsFolder", "DownloadsFolder"):
            self.assertGreater(len(plist[f"NS{name}UsageDescription"]), 20, name)

    def test_the_program_reads_the_same_names(self):
        source = build_app.SOURCE.read_text(encoding="utf-8")
        for key in ("JarvisFolder", "JarvisHUD"):
            self.assertIn(f'setting(@"{key}")', source)


class TestBuild(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.app = Path(temp.name) / "Applications" / "Jarvis.app"
        self.running, self.broken, self.commands = False, None, []
        for target, name, fake in ((build_app, "APP", self.app), (build_app.subprocess, "run", self.fake_run)):
            patcher = mock.patch.object(target, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def fake_run(self, command, **kwargs):
        command = list(command)
        self.commands.append(command)
        if command[0] == "pgrep":
            return subprocess.CompletedProcess(command, 0 if self.running else 1)
        if self.broken and self.broken in command:
            return subprocess.CompletedProcess(command, 1, "", "main.m:1: error: broken")
        if "clang" in command:
            Path(command[command.index("-o") + 1]).write_text("program")
        return subprocess.CompletedProcess(command, 0, "", "")

    def build(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            return build_app.main(), out.getvalue()

    def old_app(self):
        self.app.mkdir(parents=True)
        (self.app / "old").touch()

    def test_new_and_again(self):
        self.old_app()
        code, text = self.build()
        self.assertEqual(code, 0, text)
        contents = self.app / "Contents"
        self.assertEqual(plistlib.loads((contents / "Info.plist").read_bytes()), build_app.info_plist())
        self.assertEqual((contents / "MacOS" / "Jarvis").read_text(), "program")
        self.assertGreater((contents / "Resources" / "Jarvis.icns").stat().st_size, 10_000)
        self.assertFalse((self.app / "old").exists())
        self.assertEqual([command[0] for command in self.commands], ["pgrep", "xcrun", "codesign"])

    def test_a_failed_build_keeps_the_old_app(self):
        for tool in ("clang", "--sign"):
            with self.subTest(tool):
                self.broken = tool
                if not self.app.exists():
                    self.old_app()
                code, text = self.build()
                self.assertEqual(code, 1)
                self.assertIn("error: broken", text)
                self.assertTrue((self.app / "old").exists())

    def test_not_while_it_runs(self):
        self.old_app()
        self.running = True
        code, text = self.build()
        self.assertEqual((code, len(self.commands)), (1, 1))
        self.assertIn("Command+Q", text)


if __name__ == "__main__":
    unittest.main()

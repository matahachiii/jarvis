"""
Autostart (Phase 7 step 1): the background helpers start by themselves when sir logs in, no terminals needed.

    python -m jarvis.autostart status        what runs, and who started it
    python -m jarvis.autostart install       start SearXNG now and at every login, restart it when it crashes
    python -m jarvis.autostart uninstall     undo that (SearXNG itself stays in ~/searxng)

macOS does the work: launchd reads a small settings file (a "plist") in ~/Library/LaunchAgents, starts the program
at login and starts it again whenever it stops.
  searxng   our own plist, written by `install`
  ollama    has its own already (`brew services start ollama`): only checked here, never changed. Older versions of
            Homebrew call it homebrew.mxcl.ollama instead of sh.brew.ollama (see `launchctl list | grep ollama`)
Jarvis himself is NOT started here: the microphone only goes on when sir asks for it (agreed 23 Dec 2026).

The output of SearXNG goes to ~/Library/Logs/Jarvis/searxng.log. Not to the project's logs/: that is on the Desktop,
a folder macOS protects against background programs. Standard library only.
"""

import argparse
import os
import plistlib
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

START_TIMEOUT_S = 60       # the first start can be slow (Python compiles, SearXNG loads its engines)
STOP_TIMEOUT_S = 15


@dataclass(frozen=True)
class Service:
    name: str
    label: str             # its name in launchd
    port: int
    check_path: str        # a cheap page that answers when the service is healthy
    ours: bool             # True = we write the plist; False = only checked
    hint: str              # what to do when it does not run

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}{self.check_path}"


SEARXNG = Service("SearXNG", "local.jarvis.searxng", 8888, "/healthz", True, "python -m jarvis.autostart install")
OLLAMA = Service("Ollama", "sh.brew.ollama", 11434, "/api/version", False, "brew services start ollama")
SERVICES = (OLLAMA, SEARXNG)


# ------------------------------------------------------------ launchd
def launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, timeout=30)


def domain() -> str:
    return f"gui/{os.getuid()}"            # sir's own login session: no sudo


def plist_path(service: Service, home: Path) -> Path:
    return home / "Library" / "LaunchAgents" / f"{service.label}.plist"


def is_loaded(service: Service) -> bool:
    """Does launchd know this service (running or not)?"""
    return launchctl("print", f"{domain()}/{service.label}").returncode == 0


def pid_of(service: Service) -> int | None:
    """The process launchd started for this service. None = launchd does not run it."""
    match = re.search(r"^\s*pid = (\d+)", launchctl("print", f"{domain()}/{service.label}").stdout, re.MULTILINE)
    return int(match.group(1)) if match else None


def searxng_plist(home: Path) -> dict:
    folder = home / "searxng"
    log = str(home / "Library" / "Logs" / "Jarvis" / "searxng.log")
    return {
        "Label": SEARXNG.label,
        "ProgramArguments": [str(folder / "venv" / "bin" / "python"), "-m", "searx.webapp"],
        "WorkingDirectory": str(folder / "searxng-src"),
        "EnvironmentVariables": {"SEARXNG_SETTINGS_PATH": str(folder / "settings.yml"), "PYTHONUNBUFFERED": "1"},
        "RunAtLoad": True,                 # start at login
        "KeepAlive": True,                 # start again whenever it stops
        "ProcessType": "Interactive",      # sir waits for the answer: macOS must not slow it down
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }


# ------------------------------------------------------------ is it alive?
def answers(service: Service, timeout_s: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(service.url, timeout=timeout_s) as response:
            return response.status == 200
    except (OSError, ValueError):          # refused, time-out, HTTP error, no HTTP at all
        return False


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_until(condition, timeout_s: float, every_s: float = 0.25) -> float | None:
    """Seconds until condition() was true, or None when it took longer than timeout_s."""
    start = time.monotonic()
    while True:
        if condition():
            return time.monotonic() - start
        if time.monotonic() - start >= timeout_s:
            return None
        time.sleep(every_s)


# ------------------------------------------------------------ the commands
def unload(service: Service) -> bool:
    """Stop the service and make launchd forget it (until the next login, when its plist still exists)."""
    if not is_loaded(service):
        return True
    launchctl("bootout", f"{domain()}/{service.label}")
    return wait_until(lambda: not is_loaded(service), STOP_TIMEOUT_S) is not None      # bootout returns too early


def install(home: Path) -> bool:
    settings = searxng_plist(home)
    needed = (Path(settings["ProgramArguments"][0]), Path(settings["WorkingDirectory"]),
              Path(settings["EnvironmentVariables"]["SEARXNG_SETTINGS_PATH"]))
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        print("SearXNG is not where I expect it. Missing: " + ", ".join(missing))
        return False
    if not unload(SEARXNG):
        print("The old SearXNG service does not stop. Log out and in again, then try once more.")
        return False
    if port_in_use(SEARXNG.port):          # otherwise two of them fight for the port, forever
        print(f"Port {SEARXNG.port} is in use: SearXNG probably still runs in a terminal.\n"
              "Press Control+C in that terminal, then run this again. Nothing was changed.")
        return False

    Path(settings["StandardOutPath"]).parent.mkdir(parents=True, exist_ok=True)
    path = plist_path(SEARXNG, home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(plistlib.dumps(settings))
    result = launchctl("bootstrap", domain(), str(path))
    if result.returncode != 0:
        path.unlink()                      # no half installation that comes back at the next login
        print(f"launchd refused the service: {(result.stderr or result.stdout).strip()}")
        return False
    print("SearXNG is starting...", flush=True)
    seconds = wait_until(lambda: answers(SEARXNG), START_TIMEOUT_S)
    if seconds is None:
        print(f"It did not answer within {START_TIMEOUT_S} s. Look in {settings['StandardOutPath']}")
        return False
    print(f"SearXNG answers after {seconds:.1f} s. From now on it starts by itself when you log in.")
    return True


def uninstall(home: Path) -> bool:
    stopped = unload(SEARXNG)
    plist_path(SEARXNG, home).unlink(missing_ok=True)
    print("SearXNG no longer starts by itself." if stopped else
          "SearXNG will not start at the next login, but the running one did not stop.")
    return stopped


def describe(service: Service) -> tuple[bool, str]:
    """(all good?, one line for sir)"""
    pid, alive = pid_of(service), answers(service)
    if pid and alive:
        return True, f"running, autostart on (pid {pid})"
    if pid:
        return False, f"started by launchd (pid {pid}) but not answering: starting up, or stuck"
    if alive:
        return False, f"running, but launchd has no {service.label}: started by hand, or under another name"
    return False, f"not running  ->  {service.hint}"


def status() -> bool:
    good = True
    for service in SERVICES:
        ok, text = describe(service)
        good = good and ok
        print(f"  {'OK ' if ok else '-- '} {service.name:<8} {text}")
    return good


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m jarvis.autostart", description="Background helpers of Jarvis.")
    parser.add_argument("command", choices=("status", "install", "uninstall"))
    command = parser.parse_args(argv).command
    if command == "status":
        return 0 if status() else 1
    done = install(Path.home()) if command == "install" else uninstall(Path.home())
    if done and command == "install":
        done = status()
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())

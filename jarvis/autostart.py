"""
Autostart (Phase 7 steps 1-2): the background helpers start by themselves when sir logs in, no terminals needed.

    python -m jarvis.autostart status        what runs, and who started it
    python -m jarvis.autostart install       start SearXNG and the village now and at every login, restart after a crash
    python -m jarvis.autostart uninstall     undo that (the programs themselves stay)

macOS does the work: launchd reads a small settings file (a "plist") in ~/Library/LaunchAgents, starts the program
at login and starts it again whenever it stops.
  searxng   our own plist, written by `install`
  village   the same: the village page is always there at http://127.0.0.1:8765. It runs the code of this folder as it
            was when it started: after a change in jarvis/village.py, run `install` again
  ollama    has its own already (`brew services start ollama`): only checked here, never changed. Older versions of
            Homebrew call it homebrew.mxcl.ollama instead of sh.brew.ollama (see `launchctl list | grep ollama`)
Jarvis himself is NOT started here: the microphone only goes on when sir asks for it (agreed 23 Dec 2026).

Their output goes to ~/Library/Logs/Jarvis/<name>.log. Not to the project's logs/: that is on the Desktop, a folder
macOS protects against background programs. The village has to read it: sir allowed that once for python3.11
(diag_background.py, 23 Dec 2026). After an update of Python macOS may ask it again.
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

from jarvis.core.config import PROJECT_ROOT
from jarvis.village import PORT as VILLAGE_PORT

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
VILLAGE = Service("Village", "local.jarvis.village", VILLAGE_PORT, "/events", True,
                  "python -m jarvis.autostart install")
SERVICES = (OLLAMA, SEARXNG, VILLAGE)
OURS = tuple(service for service in SERVICES if service.ours)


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


def plist_for(service: Service, home: Path) -> dict:
    """What launchd must know to run one of OUR services."""
    if service is SEARXNG:
        python, folder = home / "searxng" / "venv" / "bin" / "python", home / "searxng" / "searxng-src"
        arguments = ["-m", "searx.webapp"]
        extra = {"SEARXNG_SETTINGS_PATH": str(home / "searxng" / "settings.yml")}
    elif service is VILLAGE:
        python, folder = PROJECT_ROOT / ".venv" / "bin" / "python", PROJECT_ROOT
        arguments, extra = ["-m", "jarvis.village", "--no-browser"], {}
    else:
        raise ValueError(f"{service.name} is not ours to start")
    log = str(home / "Library" / "Logs" / "Jarvis" / f"{service.name.lower()}.log")
    return {
        "Label": service.label,
        "ProgramArguments": [str(python), *arguments],
        "WorkingDirectory": str(folder),
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1", **extra},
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


def install(service: Service, home: Path) -> bool:
    settings = plist_for(service, home)
    needed = [settings["ProgramArguments"][0], settings["WorkingDirectory"]]
    needed += [value for key, value in settings["EnvironmentVariables"].items() if key.endswith("_PATH")]
    missing = [path for path in needed if not Path(path).exists()]
    if missing:
        print(f"{service.name} is not where I expect it. Missing: " + ", ".join(missing))
        return False
    if not unload(service):
        print(f"The old {service.name} service does not stop. Log out and in again, then try once more.")
        return False
    if port_in_use(service.port):          # otherwise two of them fight for the port, forever
        print(f"Port {service.port} is in use: {service.name} probably still runs in a terminal.\n"
              "Press Control+C in that terminal, then run this again.")
        return False

    Path(settings["StandardOutPath"]).parent.mkdir(parents=True, exist_ok=True)
    path = plist_path(service, home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(plistlib.dumps(settings))
    result = launchctl("bootstrap", domain(), str(path))
    if result.returncode != 0:
        path.unlink()                      # no half installation that comes back at the next login
        print(f"launchd refused the service: {(result.stderr or result.stdout).strip()}")
        return False
    print(f"{service.name} is starting...", flush=True)
    seconds = wait_until(lambda: answers(service), START_TIMEOUT_S)
    if seconds is None:
        print(f"It did not answer within {START_TIMEOUT_S} s. Look in {settings['StandardOutPath']}")
        return False
    print(f"{service.name} answers after {seconds:.1f} s. From now on it starts by itself when you log in.")
    return True


def uninstall(service: Service, home: Path) -> bool:
    stopped = unload(service)
    plist_path(service, home).unlink(missing_ok=True)
    print(f"{service.name} no longer starts by itself." if stopped else
          f"{service.name} will not start at the next login, but the running one did not stop.")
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
    action = install if command == "install" else uninstall
    done = [action(service, Path.home()) for service in OURS]      # one that fails does not stop the others
    if command == "install":
        done.append(status())
    return 0 if all(done) else 1


if __name__ == "__main__":
    raise SystemExit(main())

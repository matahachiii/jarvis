"""
Phase 7 step 2, first check: may a background program read the Jarvis folder?

The folder is on the Desktop, and macOS protects the Desktop against programs that sir did not start himself. The
village and the HUD server must run in the background AND read logs/, so this has to work before we build on it.

Run:  python -u diag_background.py 2>&1 | tee logs/diag_background.txt        (at most ~2 min)
macOS may ask: "python3.11 would like to access files in your Desktop folder". Click Allow.

It starts one small job through launchd, twice: the same Python and the same folder as the village will use.
The job only reads: it lists logs/, reads the first letters of the newest session log and imports jarvis.village.

Rule, agreed before the first run (23 Dec 2026):
  run 1   everything read; sir may have to click Allow once
  run 2   everything read within 10 s, WITHOUT a new question
  both    -> the village runs in the background from this folder
  else    -> no background job on the Desktop: move the Jarvis folder, or start the village together with Jarvis (sir chooses)
Prediction: one question from macOS at run 1, none at run 2 -> PASS.
Everything it makes (a job, a temporary folder) is removed at the end.
"""

import json
import plistlib
import sys
import tempfile
import time
from pathlib import Path

from jarvis.autostart import Service, domain, launchctl, unload, wait_until
from jarvis.core.config import PROJECT_ROOT

JOB = Service("test job", "local.jarvis.diag", 0, "", True, "")
FIRST_WAIT_S = 90          # sir needs time to read the question and click
SECOND_WAIT_S = 10

# What the background job does. It writes its answer outside the Desktop, so we also hear it when it is refused.
CHILD = """
import json, os, sys, time
start, answer = time.time(), {}
try:
    logs = sorted(name for name in os.listdir("logs") if name.startswith("session_"))
    answer["session logs"] = len(logs)
    with open(os.path.join("logs", logs[-1]), encoding="utf-8") as file:
        answer["read"] = len(file.read(100))
    import jarvis.village
    answer["village"] = "imported"
    answer["ok"] = True
except BaseException as error:
    answer["ok"], answer["error"] = False, f"{type(error).__name__}: {error}"
answer["seconds"] = round(time.time() - start, 2)
with open(sys.argv[1] + ".part", "w") as file:
    json.dump(answer, file)
os.rename(sys.argv[1] + ".part", sys.argv[1])
"""


def run_job(number: int, folder: Path, timeout_s: float) -> dict | None:
    """Start the job through launchd and wait for its answer. None = no answer in time."""
    answer, errors = folder / f"answer{number}.json", folder / f"errors{number}.txt"
    plist = folder / f"job{number}.plist"
    plist.write_bytes(plistlib.dumps({
        "Label": JOB.label,
        "ProgramArguments": [str(PROJECT_ROOT / ".venv" / "bin" / "python"), "-c", CHILD, str(answer)],
        "WorkingDirectory": str(PROJECT_ROOT),
        "RunAtLoad": True,
        "StandardOutPath": str(errors),
        "StandardErrorPath": str(errors),
    }))
    result = launchctl("bootstrap", domain(), str(plist))
    if result.returncode != 0:
        print(f"  launchd refused the job: {(result.stderr or result.stdout).strip()}")
        return None
    try:
        if wait_until(answer.exists, timeout_s) is not None:
            return json.loads(answer.read_text())
        for line in launchctl("print", f"{domain()}/{JOB.label}").stdout.splitlines():
            if line.strip().startswith(("state =", "last exit code =", "last exit reason =", "pid =")):
                print(f"  {line.strip()}")
        if errors.exists() and errors.read_text(errors="replace").strip():
            print("  its messages: " + errors.read_text(errors="replace").strip()[-600:])
        return None
    finally:
        unload(JOB)


def main() -> int:
    print("BACKGROUND CHECK\nIf macOS asks whether python may read your Desktop folder: click Allow.\n", flush=True)
    unload(JOB)                                # left over from a run that was broken off
    passed = []
    with tempfile.TemporaryDirectory(prefix="jarvis_diag_") as temp:
        for number, timeout_s in ((1, FIRST_WAIT_S), (2, SECOND_WAIT_S)):
            print(f"run {number} (at most {timeout_s} s)...", flush=True)
            start = time.monotonic()
            answer = run_job(number, Path(temp), timeout_s)
            seconds = time.monotonic() - start
            good = bool(answer and answer.get("ok"))
            passed.append(good)
            print(f"  {'PASS' if good else 'FAIL'}  {answer or 'no answer'}  ({seconds:.1f} s)\n", flush=True)
            if not good:
                break
    done = len(passed) == 2 and all(passed)
    print(f"BACKGROUND CHECK -> {'PASS' if done else 'FAIL'}")
    print("Did macOS ask something? At run 1 or at run 2? Tell Claude.")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())

"""
Phase 4 step 4 (23 Dec 2026): what does always-on Jarvis cost on the battery?

Runs in a second Terminal window, on battery. Every 20 s it reads the battery from macOS (ioreg, no sudo) and notes
whether `python -m jarvis --listen` is running. So: start this first, wait 5 minutes (the baseline: the same Mac without
Jarvis), start Jarvis, use him, quit him. It stops by itself after that and prints the result.

  power = voltage x current of the battery: the whole Mac, screen included

Decision rule (set 23 Dec 2026, before the run): with Jarvis on, a full battery must last at least 6 hours at the
measured average (questions included). Under that: look at the screen (keep_display_on = false -> caffeinate -i) first.

Usage:  python -u measure_battery.py 2>&1 | tee -i logs/battery.txt     (Control+C = stop now, still prints the result)
Output: logs/battery.csv (every reading) and, if matplotlib is installed, logs/battery.png
"""

import csv
import plistlib
import statistics
import subprocess
import time
from pathlib import Path

EVERY_S = 20
MIN_HOURS = 6.0
CSV_FILE, PNG_FILE = Path("logs/battery.csv"), Path("logs/battery.png")


def signed(value: int) -> int:
    """ioreg writes a negative current as a huge positive number (64 bits)."""
    return value - 2 ** 64 if value >= 2 ** 63 else value


def parse(battery: dict) -> dict:
    """The fields we need. watts > 0 = using the battery."""
    volts = battery["Voltage"] / 1000
    return {"watts": -signed(battery["Amperage"]) / 1000 * volts,
            "charge_mah": battery.get("AppleRawCurrentCapacity", 0), "full_mah": battery.get("AppleRawMaxCapacity", 0),
            "volts": volts, "charger": bool(battery.get("ExternalConnected"))}


def read_battery() -> dict:
    output = subprocess.run(["ioreg", "-r", "-a", "-n", "AppleSmartBattery"], capture_output=True, check=True).stdout
    return parse(plistlib.loads(output)[0])


def jarvis_running() -> bool:
    import psutil

    for process in psutil.process_iter(["cmdline"]):
        command = process.info["cmdline"] or []
        if "jarvis" in command and "--listen" in command:
            return True
    return False


def summary(rows: list[dict]) -> dict:
    """Average power without and with Jarvis, and how long a full battery would last with him."""
    base = [row["watts"] for row in rows if not row["jarvis"]]
    with_jarvis = [row for row in rows if row["jarvis"]]
    if not with_jarvis:
        return {}
    watts = statistics.mean(row["watts"] for row in with_jarvis)
    first, last = with_jarvis[0], with_jarvis[-1]
    full_wh = first["full_mah"] / 1000 * statistics.mean(row["volts"] for row in with_jarvis)
    return {"base_w": statistics.mean(base) if base else None, "jarvis_w": watts,
            "median_w": statistics.median(row["watts"] for row in with_jarvis),
            "minutes": (last["t"] - first["t"]) / 60, "used_mah": first["charge_mah"] - last["charge_mah"],
            "full_wh": full_wh, "hours": full_wh / watts if watts > 0 else None}


def plot(rows: list[dict]) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    figure, axis = plt.subplots(figsize=(9, 4))
    for running, label, color in ((False, "without Jarvis", "tab:gray"), (True, "with Jarvis", "tab:blue")):
        part = [row for row in rows if row["jarvis"] == running]
        axis.plot([row["t"] / 60 for row in part], [row["watts"] for row in part], "o", ms=4, label=label, color=color)
    axis.set(xlabel="minutes", ylabel="power (W, whole Mac)", title="Battery use of always-on Jarvis", ylim=(0, None))
    axis.legend()
    figure.tight_layout()
    figure.savefig(PNG_FILE, dpi=130)
    return True


def main() -> int:
    if read_battery()["charger"]:
        print("The charger is connected: unplug it first, then start this again.")
        return 1
    print("Measuring. Leave this window open. Start Jarvis after 5 minutes; this stops by itself after he quits.")
    rows, seen_jarvis, start = [], False, time.perf_counter()
    try:
        while True:
            row = {"t": round(time.perf_counter() - start, 1), "jarvis": jarvis_running(), **read_battery()}
            if seen_jarvis and not row["jarvis"]:
                break
            if row["charger"]:
                print("  charger connected: this reading is skipped")
            else:
                rows.append(row)
                seen_jarvis = seen_jarvis or row["jarvis"]
                print(f"  {row['t'] / 60:5.1f} min  {row['watts']:5.2f} W  {row['charge_mah']} mAh  "
                      f"{'Jarvis on' if row['jarvis'] else 'without Jarvis'}")
            time.sleep(EVERY_S)
    except KeyboardInterrupt:
        print()
    if not rows:
        print("Nothing measured.")
        return 1

    with CSV_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = summary(rows)
    if not result:
        print("Jarvis was never on: no result.")
        return 1
    base = "not measured" if result["base_w"] is None else f"{result['base_w']:.2f} W"
    print(f"\nWithout Jarvis {base}; with Jarvis {result['jarvis_w']:.2f} W on average "
          f"(median {result['median_w']:.2f} W) over {result['minutes']:.0f} min, {result['used_mah']} mAh used")
    if result["hours"] is None:
        print("No battery use measured.")
        return 1
    print(f"A full battery ({result['full_wh']:.0f} Wh) would last {result['hours']:.1f} h with Jarvis on")
    print(f"Plot: {PNG_FILE}" if plot(rows) else "(no plot: matplotlib is not installed)")
    ok = result["hours"] >= MIN_HOURS
    print(f"\nBATTERY CHECK -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

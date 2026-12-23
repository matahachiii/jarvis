"""
Phase 7 step 4: what does the open HUD cost this Mac while nothing happens?

Run:  python -u measure_hud.py 2>&1 | tee logs/measure_hud.txt        (~2.5 min, on the charger)
Before: close every tab with the HUD or the village, quit Jarvis, and leave the Mac alone while it runs.

It measures the whole Mac for 60 s without the HUD, opens the HUD in the browser, waits 20 s, and measures 60 s again.
The browser and macOS' own drawing are in the numbers, so this is the real price, not only our own code.

Rule, agreed before the first run (23 Dec 2026):
  processor   at most 10 points more (100 = all 8 cores busy)
  memory      at most 500 MB more
Prediction: +5 points, +300 MB. Fails? First attempt: slower pictures while he waits (village.js pace), then no blur.
"""

import statistics
import subprocess
import time

import psutil

SECONDS = 60
MAX_CPU, MAX_MB = 10.0, 500


def measure(name: str) -> tuple[float, float]:
    """(median processor %, median memory in use in MB) of the whole Mac"""
    cpu, memory = [], []
    psutil.cpu_percent()
    for _ in range(SECONDS // 2):
        time.sleep(2)
        cpu.append(psutil.cpu_percent())
        ram = psutil.virtual_memory()
        memory.append((ram.total - ram.available) / 1024 ** 2)
    result = statistics.median(cpu), statistics.median(memory)
    print(f"  {name:<12} processor {result[0]:5.1f} %   memory {result[1]:6.0f} MB", flush=True)
    return result


def main() -> int:
    print("HUD COST\n", flush=True)
    without = measure("without HUD")
    subprocess.run(["open", "http://127.0.0.1:8765/hud"], check=True)
    print("  HUD opened: leave it in front...", flush=True)
    time.sleep(20)
    with_hud = measure("with HUD")
    cpu, memory = with_hud[0] - without[0], with_hud[1] - without[1]
    good = [cpu <= MAX_CPU, memory <= MAX_MB]
    print(f"\n  {'PASS' if good[0] else 'FAIL'}  processor {cpu:+.1f} points (rule <= {MAX_CPU:.0f})")
    print(f"  {'PASS' if good[1] else 'FAIL'}  memory {memory:+.0f} MB (rule <= {MAX_MB})")
    print(f"\nHUD COST -> {'PASS' if all(good) else 'FAIL'}")
    return 0 if all(good) else 1


if __name__ == "__main__":
    raise SystemExit(main())

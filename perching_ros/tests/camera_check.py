#!/usr/bin/env python3
"""Open the flight camera the way the vision does and report frame size, rate and exposure.

    python3 camera_check.py <detection_pipeline dir> [seconds]
"""
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from sources.EconSource import EconSource

seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
source = EconSource()
n, shape, brightness = 0, None, 0.0
t0 = time.monotonic()
while time.monotonic() - t0 < seconds:
    ok, frame, _ = source.read()
    if not ok:
        raise SystemExit("camera read failed")
    n, shape, brightness = n + 1, frame.shape, brightness + float(frame.mean())
dt = time.monotonic() - t0
device = source.device
source.release()
print(f"frames {n} in {dt:.1f} s = {n / dt:.1f} fps, size {shape[1]}x{shape[0]}, mean brightness {brightness / n:.0f}")
print(subprocess.run(["v4l2-ctl", "-d", device, "-C", "auto_exposure,exposure_time_absolute,gain"],
                     capture_output=True, text=True).stdout.strip())

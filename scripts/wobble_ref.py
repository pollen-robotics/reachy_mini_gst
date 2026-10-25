"""Reference for reachywobble (tests/wobble.rs): the Python daemon's head
wobbler DSP (motion/speech_tapper.SwayRollRT) on a fixed 16 kHz signal fed
in odd-sized chunks. Writes tests/data/wobble_ref.json: the oscillator
phases seed 7 draws, the signal's recipe, and one offset per 50 ms hop
(x, y, z in m, roll, pitch, yaw in rad, set_speech_offsets' order). Run
with reachy_mini's venv:

    <reachy_mini>/.venv/bin/python -I scripts/wobble_ref.py
"""

import json
import math
import pathlib

import numpy as np
from reachy_mini.motion.speech_tapper import SwayRollRT

RATE = 16_000
CHUNK = 1234


def signal():
    """0.5 s silence, 2 s of a 220 Hz tone with a 3 Hz swell, 0.6 s silence."""
    t = np.arange(int(3.1 * RATE)) / RATE
    tone = 0.3 * (0.6 + 0.4 * np.sin(2 * math.pi * 3 * t)) * np.sin(2 * math.pi * 220 * t)
    on = (t >= 0.5) & (t < 2.5)
    return np.where(on, tone, 0.0).astype(np.float32)


rt = SwayRollRT(sample_rate=RATE)
pcm = signal()
hops = []
for i in range(0, len(pcm), CHUNK):
    for h in rt.feed(pcm[i : i + CHUNK]):
        hops.append([h["x_mm"] / 1000, h["y_mm"] / 1000, h["z_mm"] / 1000, h["roll_rad"], h["pitch_rad"], h["yaw_rad"]])

fresh = SwayRollRT(sample_rate=RATE)
phases = [fresh.phase_pitch, fresh.phase_yaw, fresh.phase_roll, fresh.phase_x, fresh.phase_y, fresh.phase_z]
out = pathlib.Path(__file__).resolve().parent.parent / "tests" / "data" / "wobble_ref.json"
out.write_text(json.dumps({"rate": RATE, "chunk": CHUNK, "phases": phases, "hops": hops}) + "\n")
print(f"{len(hops)} hops, phases {phases} -> {out}")

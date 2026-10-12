"""Summarise a face_perf.sh run (camera to IK, no motors).

    python3 scripts/face_perf_summary.py <perf dir>

Per-element cost: a pad push returns once everything downstream on that
thread is done, so cost(E) = push(pad feeding E) - push(E's src pad),
paired buffer by buffer within each thread (the leaky queue "drop" splits
the pipeline in two). Lateness at a pad is how far behind the capture
timestamp a buffer is when it leaves that pad, i.e. latency since capture.
"""

import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

CAPTURE = ["camera:src", "capsfilter0:src", "scale:src", "capsfilter1:src", "pad:src"]
INFERENCE = ["drop:src", "onnx:src", "decoder:src", "tracker:src", "ik:src"]
# (upstream pad, downstream pad, label). Pad names shift by one when a
# videorate (detection cap) leads the chain.
COSTS = [
    ("drop:src", "onnx:src", "onnxinference (YuNet)"),
    ("onnx:src", "decoder:src", "yunettensordec"),
]
COSTS_CAPTURE = [
    ("capsfilter0:src", "scale:src", "scale: NV21 1280x720 -> RGB 320x180"),
    ("capsfilter1:src", "pad:src", "videobox (pad to 320x192)"),
]
COSTS_CAPTURE_RATE = [
    ("capsfilter0:src", "rate:src", "videorate (detection cap)"),
    ("capsfilter1:src", "scale:src", "scale: NV21 1280x720 -> RGB 320x180"),
    ("capsfilter2:src", "pad:src", "videobox (pad to 320x192)"),
]

d = Path(sys.argv[1])


def rows(name: str) -> dict[str, list[list[int]]]:
    by_pad: dict[str, list[list[int]]] = defaultdict(list)
    for r in csv.reader((d / name).open()):
        by_pad[r[1]].append([int(x) for x in [r[0], *r[3:]]])
    return by_pad


def stats(values: list[float], unit: str) -> str:
    v = sorted(values)
    p95 = v[min(len(v) - 1, round(0.95 * (len(v) - 1)))]
    return f"n={len(v):<4} median={statistics.median(v):8.2f} p95={p95:8.2f} max={v[-1]:8.2f} {unit}"


push = rows("pad_push_timings.csv")
late = rows("buffer_lateness.csv")

span_s = (push["camera:src"][-1][0] - push["camera:src"][0][0]) / 1e9
camera_n, inferred_n, ik_n = len(push["camera:src"]), len(push["drop:src"]), len(push["ik:src"])
print(f"Run: {span_s:.1f} s of camera")
print(f"  camera frames      {camera_n:4}  {camera_n / span_s:5.1f} fps")
if "rate:src" in push:
    kept = len(push["rate:src"])
    print(f"  kept by videorate  {kept:4}  {kept / span_s:5.1f} fps")
print(f"  through inference  {inferred_n:4}  {inferred_n / span_s:5.1f} fps  ({camera_n - inferred_n} dropped by the leaky queue)")
print(f"  targets out of IK  {ik_n:4}  {ik_n / span_s:5.1f} Hz   ({len(push['tracker:src']) - ik_n} of {len(push['tracker:src'])} dropped as out of reach)")

print("\nPer-element cost (ms):")
for up, down, label in (COSTS_CAPTURE_RATE if "rate:src" in push else COSTS_CAPTURE) + COSTS:
    a, b = push.get(up, []), push.get(down, [])
    if a and len(a) == len(b):
        print(f"  {label:<48} {stats([(x[1] - y[1]) / 1e6 for x, y in zip(a, b)], 'ms')}")
# The tracker's per-frame side ends the inference thread: decoder:src's push is it.
print(f"  {'reachyfacetrack per frame (decoder:src push)':<48} {stats([x[1] / 1e6 for x in push['decoder:src']], 'ms')}")
# The tracker's 50 Hz task pushes into IK; ik:src only fires for reachable targets.
print(f"  {'reachyik + fakesink (tracker:src push)':<48} {stats([x[1] / 1e6 for x in push['tracker:src']], 'ms')}")

ticks = [x[0] for x in push["tracker:src"]]
if len(ticks) > 1:
    gaps = [(b - a) / 1e6 for a, b in zip(ticks, ticks[1:])]
    print(f"\nControl output (tracker:src): {len(ticks) / span_s:.1f} Hz, interval {stats(gaps, 'ms')}")
    print(f"  intervals over 25 ms: {sum(g > 25 for g in gaps)} of {len(gaps)}")

print("\nLatency since capture when leaving the pad (ms); a tick takes the decoder's output:")
for pad in ["pad:src", "drop:src", "onnx:src", "decoder:src"]:
    if pad in late:
        print(f"  {pad:<16} {stats([x[3] / 1e6 for x in late[pad]], 'ms')}")

levels = [int(r[5]) for r in csv.reader((d / "queue_levels.csv").open()) if r[1] == "drop"]
print(f"\nLeaky queue level (buffers): {stats([float(x) for x in levels], 'buf')}")

log = (d / "gst.log").read_text(errors="replace")
proc = re.findall(r"proc-rusage.*?average-cpuload=\(uint\)(\d+)", log)
threads: dict[str, int] = {}
for tid, load in re.findall(r"thread-rusage, thread-id=\(guint64\)(\d+).*?average-cpuload=\(uint\)(\d+)", log):
    threads[tid] = int(load)
print(f"\nCPU (rusage, per mille of all cores): process average {proc[-1] if proc else '?'}")
print("  busiest threads:", sorted(threads.values(), reverse=True)[:6])
top = d / "top_threads.txt"
if top.exists():
    print("  top, per thread (% of one core):")
    for line in top.read_text().splitlines():
        f = line.split()
        if len(f) > 11 and f[0].isdigit() and float(f[8]) > 0.5:
            print(f"    {f[8]:>6}%  {f[11]}")

track = re.findall(r"<tracker> (\d+) faces, tracking (None|Some\(\[([-\d.e]+), ([-\d.e]+)\]\))", log)
with_faces = sum(1 for n, *_ in track if int(n) > 0)
tracking = [(float(x), float(y)) for _, s, x, y in track if s != "None"]
print(f"\nTracker: {len(track)} frames, {with_faces} with a face, {len(tracking)} tracking")
if tracking:
    xs, ys = zip(*tracking)
    print(f"  tracked center x {min(xs):+.2f}..{max(xs):+.2f}, y {min(ys):+.2f}..{max(ys):+.2f} (normalized -1..1)")

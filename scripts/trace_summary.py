"""Summarise the gst-plugins-rs tracer CSVs of a reachymoveparse ! reachyik run.

    python3 scripts/trace_summary.py <dir with pad_push_timings.csv, buffer_lateness.csv>

pad-push-timings: ts, element:pad, ptr, push duration (ns). A push out of
parse:src returns once IK and the sink are done, a push out of ik:src once
the sink is, so their difference per buffer is the IK cost.
buffer-lateness: ts, element:pad, ptr, buffer clock time, pipeline clock
time, lateness (ns, negative = early), min latency.
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def rows(path: Path) -> dict[str, list[list[int]]]:
    by_pad = defaultdict(list)
    for r in csv.reader(path.open()):
        by_pad[r[1]].append([int(x) for x in r[3:]])
    return by_pad


def stats(name: str, values_ns: list[int], unit: float, label: str) -> None:
    v = sorted(x / unit for x in values_ns)
    p99 = v[min(len(v) - 1, round(0.99 * (len(v) - 1)))]
    print(f"{name:<28} n={len(v):<4} min={v[0]:9.3f} median={statistics.median(v):9.3f} "
          f"p99={p99:9.3f} max={v[-1]:9.3f} {label}")


d = Path(sys.argv[1])
push = rows(d / "pad_push_timings.csv")
late = rows(d / "buffer_lateness.csv")

print("Push duration (includes the sink's clock wait downstream):")
for pad, r in sorted(push.items()):
    stats(f"  {pad}", [x[0] for x in r], 1e3, "us")

parse, ik = push.get("parse:src", []), push.get("ik:src", [])
if parse and len(parse) == len(ik):
    print("IK cost per frame (parse:src push - ik:src push):")
    stats("  reachyik", [p[0] - i[0] for p, i in zip(parse, ik)], 1e3, "us")

print("Lateness when pushed (negative = ahead of the clock):")
for pad, r in sorted(late.items()):
    stats(f"  {pad}", [x[2] for x in r], 1e6, "ms")

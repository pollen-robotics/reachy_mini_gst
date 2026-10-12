"""Print the daemon's RecordedMove.evaluate targets on a fixed time grid.

Ground truth for the reachyinterp test. Run with reachy_mini's venv:

    <reachy_mini>/.venv/bin/python -I scripts/interp_ref.py <move.json> <rate> <k>...

Grid time k / rate is relative to the first frame, as reachymoveparse stamps
it, so Python is evaluated at time[0] + k / rate. Each line is
(k, [head row-major x16, body_yaw, antenna right, antenna left]).
"""

import json
import sys

from reachy_mini.motion.recorded_move import RecordedMove

path, rate, ks = sys.argv[1], int(sys.argv[2]), [int(k) for k in sys.argv[3:]]
move = RecordedMove(json.load(open(path)))
for k in ks:
    head, antennas, body_yaw = move.evaluate(move.timestamps[0] + k / rate)
    print(f"({k}, {[*head.flatten().tolist(), body_yaw, *antennas.tolist()]}),")

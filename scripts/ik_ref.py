"""Print the daemon's IK joints for a few frames of a recorded move.

Ground truth for the reachyik test. Run with reachy_mini's venv:

    <reachy_mini>/.venv/bin/python -I scripts/ik_ref.py <move.json>
"""

import json
import sys

import numpy as np

from reachy_mini.kinematics import AnalyticalKinematics

frames = json.load(open(sys.argv[1]))["set_target_data"]
kin = AnalyticalKinematics()
for i in (0, len(frames) // 2, len(frames) - 1):
    f = frames[i]
    joints = kin.ik(np.array(f["head"]), body_yaw=f.get("body_yaw", 0.0))
    print(f"({i}, {[*joints.tolist(), *f['antennas']]}),")

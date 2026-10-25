"""Print the daemon's IK joints for a few frames of a recorded move, then
for one head pose with automatic body yaw off (set_automatic_body_yaw).

Ground truth for the reachyik tests. Run with reachy_mini's venv:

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

# A head yawed 80 deg (past the 65 deg the body lets it turn alone), 1 cm
# up, the body told 0: kept as given.
pose = np.eye(4)
c, s_ = np.cos(np.radians(80)), np.sin(np.radians(80))
pose[:2, :2] = [[c, -s_], [s_, c]]
pose[2, 3] = 0.01
kin.set_automatic_body_yaw(False)
print(f"fixed body yaw: {kin.ik(pose, body_yaw=0.0).tolist()}")

"""Print the daemon's FK head poses along a short head sweep.

Ground truth for the reachyfk test. The joints come from IK of a sweep, then
a fresh AnalyticalKinematics runs FK on them in order, as RobotBackend does:
20 iterations from the sleep pose first, then 3 per tick, warm-started.
Run with reachy_mini's venv:

    <reachy_mini>/.venv/bin/python -I scripts/fk_ref.py
"""

import numpy as np

from reachy_mini.kinematics import AnalyticalKinematics
from reachy_mini.utils import create_head_pose

ANTENNAS = [0.1, -0.2]
ik = AnalyticalKinematics()
fk = AnalyticalKinematics()
for i in range(12):
    s = i / 11
    head = create_head_pose(z=0.01 * s, roll=5 * s, pitch=-10 + 20 * s, yaw=30 * s, degrees=True)
    joints = [*ik.ik(head, body_yaw=0.2 * s).tolist(), *ANTENNAS]
    pose = fk.fk(np.array(joints[:7]), no_iterations=20 if i == 0 else 3)
    print(f"({joints}, {pose.flatten().tolist()}),")

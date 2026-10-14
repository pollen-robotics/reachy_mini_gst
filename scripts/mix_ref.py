"""Print the daemon's composed head target for a few mixer inputs.

Ground truth for the reachymix test: the pose the control tick hands to IK
after the SDK target, the tracking aim (blended by weight) and the speech
offsets are combined, exactly as Backend.update_target_head_joints_from_ik
does (daemon/backend/abstract.py). Run with reachy_mini's venv:

    <reachy_mini>/.venv/bin/python -I scripts/mix_ref.py

Prints (case, [head row-major x16, body_yaw]).
"""

import numpy as np

from reachy_mini.daemon.backend.mockup_sim.backend import MockupSimBackend
from reachy_mini.utils import create_head_pose

backend = MockupSimBackend(use_audio=False)
TARGET = create_head_pose(x=0.005, y=-0.003, z=0.005, roll=5, pitch=-10, yaw=15)
AIM = create_head_pose(yaw=30, pitch=5)
OFFSETS = (0.002, -0.001, 0.003, 0.05, -0.02, 0.1)  # m and rad, as set_speech_offsets


def show(case: str) -> None:
    backend.update_target_head_joints_from_ik()
    print(f'("{case}", {[*backend._last_target_head_pose.flatten().tolist(), backend._last_target_body_yaw]}),')


backend.set_target(head=TARGET, antennas=np.array([0.1, -0.2]), body_yaw=0.1)
show("target")
backend._tracking_aim = AIM
backend._tracking_weight = 0.4
show("blend")
backend.set_speech_offsets(OFFSETS)
show("blend+offsets")
backend._tracking_weight = 0.0
show("offsets")

"""Print the daemon's GotoMove targets for wake_up's lift and nod.

Ground truth for the reachygoto test. Run with reachy_mini's venv:

    <reachy_mini>/.venv/bin/python -I scripts/goto_ref.py

Each line is (k, [head row-major x16, body_yaw, antenna right, antenna left])
at k / 50 s; k = None is the end (fraction 1).
"""

import numpy as np

from reachy_mini.daemon.backend.abstract import Backend as B
from reachy_mini.motion.goto import GotoMove
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.interpolation import InterpolationTechnique, distance_between_poses


def show(name: str, move: GotoMove, ks: list[int]) -> None:
    print(f"{name}: duration {move.duration!r}")
    for k in ks:
        t = move.duration if k is None else k / 50
        head, antennas, body_yaw = move.evaluate(t)
        print(f"({k}, {[*head.flatten().tolist(), body_yaw, *antennas.tolist()]}),")


lift = GotoMove(
    start_head_pose=B.SLEEP_HEAD_POSE,
    target_head_pose=B.INIT_HEAD_POSE,
    start_antennas=B.SLEEP_ANTENNAS_JOINT_POSITIONS,
    target_antennas=B.INIT_ANTENNAS_JOINT_POSITIONS,
    start_body_yaw=0.0,
    target_body_yaw=0.0,
    duration=distance_between_poses(B.SLEEP_HEAD_POSE, B.INIT_HEAD_POSE)[2] * 20 / 1000,
    method=InterpolationTechnique.MIN_JERK,
)
show("lift", lift, [0, 10, 36, 72, None])

nod = GotoMove(
    start_head_pose=np.eye(4),
    target_head_pose=create_head_pose(roll=20),
    start_antennas=B.INIT_ANTENNAS_JOINT_POSITIONS,
    target_antennas=None,
    start_body_yaw=0.0,
    target_body_yaw=0.0,
    duration=0.2,
    method=InterpolationTechnique.MIN_JERK,
)
show("nod", nod, [3, 7])

"""Print the daemon's head-tracking aim for a scripted face sequence.

Ground truth for the reachyfacetrack test. Uses reachy_mini's own Tracker,
_AdaptiveCenterFilter, to_observation, look_at_image_pose and intrinsics,
glued as the daemon runs them: the detector handles every 30 fps frame and
leaves its latest observation, and each 50 Hz control tick (from 20 ms on)
takes it as Backend.step_head_tracking / set_tracking_face do. The one
substitution reachyfacetrack makes: the head pose for look-at is the last
commanded aim (no FK yet).

Run with reachy_mini's venv:

    <reachy_mini>/.venv/bin/python -I scripts/facetrack_ref.py

Prints (tick j, [head row-major x16, body_yaw, antenna right, antenna left]),
the target of the tick at j * 20 ms.
"""

import numpy as np

from reachy_mini.media.camera_constants import ReachyMiniWirelessCamSpecs
from reachy_mini.media.camera_utils import intrinsics_for_size
from reachy_mini.utils.interpolation import linear_pose_interpolation
from reachy_mini.utils.rotation import Rotation as R
from reachy_mini.vision.face_detector import Face
from reachy_mini.vision.face_tracking import Tracker, _AdaptiveCenterFilter, to_observation
from reachy_mini.vision.look_at import default_head_to_camera_transform, look_at_image_pose

W, H = 320, 180
FRAME_NS = 33_333_333
TRIM = float(np.radians(15.0))  # _TRACKING_PITCH_TRIM_RAD
ALPHA, LOST = 0.15, 2.0  # _tracking_alpha, _tracking_lost_timeout
ANTENNAS = [-0.1745, 0.1745]

spec = ReachyMiniWirelessCamSpecs()
K = intrinsics_for_size(spec.K, spec.default_resolution.value[3], (W, H))
D = spec.D
T_HEAD_CAM = default_head_to_camera_transform()


def face(nose_x: int, nose_y: int, size: int = 40) -> Face:
    """A face box around an integer nose, eyes level above it."""
    return Face(
        bbox=(nose_x - size // 2, nose_y - size // 2, size, size + 10),
        right_eye=(nose_x - 8, nose_y - 8),
        left_eye=(nose_x + 8, nose_y - 8),
        nose=(nose_x, nose_y),
    )


def faces_at(k: int) -> list[Face]:
    """The scripted sequence, also used by tests/facetrack.rs.

    Open loop: faces don't move as the head turns. They sit about 37 px
    (15 degrees) above the image center, where the 15 degree pitch trim
    cancels the look-at pitch, as it settles on the robot; otherwise the trim
    compounds every frame and the aim drifts towards gimbal lock.
    """
    if k < 30:  # acquire, then follow a face slightly right
        return [face(166 - k // 6, 52)]
    if k < 36:  # brief detection gap: hold
        return []
    if k < 50:  # back, with a far bigger face (jump > 0.5) to ignore
        return [face(158, 50 + (k - 36) // 4), face(30, 150, 60)]
    if k < 53:  # a speck: kept, the size gate only applies when acquiring
        return [face(150, 90, 4)]
    return []  # gone: recenter after 2 s


TICK_NS = 20_000_000
LAST_FRAME = 140

selector, center_filter = Tracker(), _AdaptiveCenterFilter()
aim = np.eye(4)
target = None
last_seen_ns = None
pending = None  # latest observation not yet taken by a tick
next_frame = 0
show = {1, 2, 5, 25, 49, 55, 66, 75, 82, 88, 100, 180, 186, 200, 235}
for j in range(1, 236):
    now_ns = j * TICK_NS
    # Detector thread: every frame captured by now.
    while next_frame <= LAST_FRAME and next_frame * FRAME_NS <= now_ns:
        k, next_frame = next_frame, next_frame + 1
        tracked = selector.select(faces_at(k), W, H)
        if tracked is None and not selector.has_target:
            center_filter.reset()
        obs = to_observation(tracked, W, H, K, D, k * FRAME_NS / 1e9)
        if obs.center is not None:
            obs.center = center_filter.update(obs.center)
        pending = obs
    # Control tick: step_head_tracking.
    if pending is not None:
        obs, pending = pending, None
        if obs.center is not None:  # set_tracking_face
            u = (obs.center[0] + 1.0) * 0.5 * max(W - 1, 1)
            v = (obs.center[1] + 1.0) * 0.5 * max(H - 1, 1)
            target = look_at_image_pose(u=u, v=v, K=K, D=D, T_world_head=aim, T_head_cam=T_HEAD_CAM)
            roll, pitch, yaw = R.from_matrix(target[:3, :3]).as_euler("xyz")
            target[:3, :3] = R.from_euler("xyz", [roll, pitch + TRIM, yaw]).as_matrix()
            last_seen_ns = now_ns
    if last_seen_ns is not None and now_ns - last_seen_ns >= LOST * 1e9:
        target = np.eye(4)
    if target is not None:
        aim = linear_pose_interpolation(aim, target, ALPHA)
    if j in show:
        print(f"({j}, {[*aim.flatten().tolist(), 0.0, *ANTENNAS]}),")

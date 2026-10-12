"""Print the daemon's head-tracking aim for a scripted face sequence.

Ground truth for the reachyfacetrack test. Uses reachy_mini's own Tracker,
_AdaptiveCenterFilter, to_observation, look_at_image_pose and intrinsics,
glued as Backend.set_tracking_face / step_head_tracking do, with the two
substitutions reachyfacetrack makes:

- the head pose for look-at is the last commanded aim (no FK yet);
- easing is per frame: 1 - (1 - 0.15) ** (dt / 20 ms), exact for a fixed
  target, instead of 0.15 per 50 Hz control tick.

Run with reachy_mini's venv:

    <reachy_mini>/.venv/bin/python -I scripts/facetrack_ref.py

Prints (k, [head row-major x16, body_yaw, antenna right, antenna left]).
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
ALPHA, TICK, LOST = 0.15, 0.02, 2.0  # _tracking_alpha, control period, _tracking_lost_timeout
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
    if k < 53:  # a speck below the minimum area: miss
        return [face(150, 90, 4)]
    return []  # gone: recenter after 2 s


selector, center_filter = Tracker(), _AdaptiveCenterFilter()
aim = np.eye(4)
target = None
last_seen = None
prev_t = None
show = {0, 1, 5, 15, 29, 33, 40, 45, 49, 52, 60, 110, 113, 120, 140}
for k in range(141):
    t = k * FRAME_NS / 1e9
    faces = faces_at(k)
    tracked = selector.select(faces, W, H)
    if tracked is None and not selector.has_target:
        center_filter.reset()
    obs = to_observation(tracked, W, H, K, D, t)
    if obs.center is not None:
        obs.center = center_filter.update(obs.center)
        u = (obs.center[0] + 1.0) * 0.5 * max(W - 1, 1)
        v = (obs.center[1] + 1.0) * 0.5 * max(H - 1, 1)
        target = look_at_image_pose(u=u, v=v, K=K, D=D, T_world_head=aim, T_head_cam=T_HEAD_CAM)
        roll, pitch, yaw = R.from_matrix(target[:3, :3]).as_euler("xyz")
        target[:3, :3] = R.from_euler("xyz", [roll, pitch + TRIM, yaw]).as_matrix()
        last_seen = t
    if last_seen is not None and t - last_seen >= LOST:
        target = np.eye(4)
    dt = FRAME_NS / 1e9 if prev_t is None else t - prev_t
    prev_t = t
    if target is not None:
        aim = linear_pose_interpolation(aim, target, 1 - (1 - ALPHA) ** (dt / TICK))
    if k in show:
        print(f"({k}, {[*aim.flatten().tolist(), 0.0, *ANTENNAS]}),")

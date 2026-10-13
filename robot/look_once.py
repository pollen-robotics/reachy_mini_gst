"""One-shot look-at check, with the daemon's own maths. Run with its venv.

    look_once.py target <decoder log> <trim deg>   -> reachygoto head (16 values)
    look_once.py offset <decoder log>               -> where the face landed

`target` takes the largest face of the last frame yunettensordec logged,
and aims at its nose from the init pose as Backend.set_tracking_face does
(look_at_image_pose, Wireless intrinsics at 320x180, plus the pitch trim).
With trim 0 the nose should land at the image center after the move.
"""

import re
import sys

import numpy as np

from reachy_mini.media.camera_constants import ReachyMiniWirelessCamSpecs
from reachy_mini.media.camera_utils import intrinsics_for_size
from reachy_mini.utils.rotation import Rotation as R
from reachy_mini.vision.look_at import default_head_to_camera_transform, look_at_image_pose

W, H = 320, 180
spec = ReachyMiniWirelessCamSpecs()
K = intrinsics_for_size(spec.K, spec.default_resolution.value[3], (W, H))
FACE = re.compile(r"bbox: \[([^\]]+)\].*?nose: \[([^\]]+)\]")


def last_face(log: str) -> tuple[float, float]:
    """The nose of the largest face in the last frame with faces."""
    frames = [line for line in open(log, errors="replace") if re.search(r"<\w+> [1-9]\d* faces: ", line)]
    if not frames:
        sys.exit("no face detected: is someone in front of the camera?")
    faces = []
    for bbox, nose in FACE.findall(frames[-1]):
        x, y, w, h = map(float, bbox.split(","))
        faces.append((w * h, tuple(map(float, nose.split(",")))))
    area, (u, v) = max(faces)
    print(f"{len(frames)} frames with faces; last one: {len(faces)} face(s), nose at ({u:.1f}, {v:.1f}) px", file=sys.stderr)
    return u, v


def angles_deg(u: float, v: float) -> tuple[float, float]:
    """Yaw and pitch of the ray through pixel (u, v), from the camera axis."""
    pose = look_at_image_pose(u=u, v=v, K=K, D=spec.D, T_world_head=np.eye(4))
    _, pitch, yaw = R.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True)
    return yaw, pitch


mode, log = sys.argv[1], sys.argv[2]
u, v = last_face(log)
yaw, pitch = angles_deg(u, v)
if mode == "target":
    trim = float(sys.argv[3])
    target = look_at_image_pose(u=u, v=v, K=K, D=spec.D, T_world_head=np.eye(4), T_head_cam=default_head_to_camera_transform())
    roll_t, pitch_t, yaw_t = R.from_matrix(target[:3, :3]).as_euler("xyz")
    target[:3, :3] = R.from_euler("xyz", [roll_t, pitch_t + np.radians(trim), yaw_t]).as_matrix()
    print(f"face at yaw {yaw:+.1f} deg, pitch {pitch:+.1f} deg; target with {trim:g} deg trim", file=sys.stderr)
    print("<" + ", ".join(f"{x:.9f}" for x in target.flatten()) + ">")
else:
    print(f"face now at yaw {yaw:+.1f} deg, pitch {pitch:+.1f} deg from the camera axis "
          f"(nose {u - (W - 1) / 2:+.1f}, {v - (H - 1) / 2:+.1f} px from the image center)")

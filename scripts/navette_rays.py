"""navscan's rays-file: the viewing ray of every floor-mask pixel, through its
centre then through its lower edge, from a camera calibration.

Navette's `navette.rays.mask_rays` (OpenCV's undistortPoints on the
calibrated lens), copied so that the robot needs no OpenCV: computed once
per camera and mask size, written as f64 LE, rays then rays_low, row-major.

    uv run --no-project --with opencv-python-headless --with numpy \
      python scripts/navette_rays.py <calib.json> <out.bin> [width height]

calib.json: {"image_resolution": [W, H], "K": 3x3, "D": OpenCV distortion}
(Navette's robots/calib/calib.json). Default mask: 320x192.
"""

import json
import sys

import cv2
import numpy as np


def mask_rays(cal, w, h, dv):
    """Navette's mask_rays: undistorted rays (h*w, 3), z = 1; the mask need not keep the aspect ratio."""
    W0, H0 = cal["image_resolution"]
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    u = (uu + 0.5) * W0 / w - 0.5
    v = (vv + 0.5 + dv) * H0 / h - 0.5
    pts = np.stack([u.ravel(), v.ravel()], -1)[:, None, :]
    xy = cv2.undistortPoints(pts, np.array(cal["K"]), np.array(cal["D"]),
                             criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-9))[:, 0]
    return np.hstack([xy, np.ones((len(xy), 1))])


calib, out = sys.argv[1:3]
w, h = (int(v) for v in sys.argv[3:5]) if len(sys.argv) > 3 else (320, 192)
with open(calib) as f:
    cal = json.load(f)
rays = np.vstack([mask_rays(cal, w, h, 0.0), mask_rays(cal, w, h, 0.5)]).astype("<f8")
rays.tofile(out)
print(f"{out}: {w}x{h} mask, {rays.shape[0] // 2} rays twice, {rays.nbytes} bytes")

"""Write tests/data/yunet_frame.bgr and print the daemon's FaceDetector output on it.

Ground truth for the yunettensordec test. Like reachy_mini's own detector
test, a low score threshold forces detections on a synthetic faceless frame.
Run with reachy_mini's venv:

    <reachy_mini>/.venv/bin/python -I scripts/yunet_ref.py

Each line is one face: [x, y, w, h, right eye x, y, left eye x, y, nose x, y].
"""

from pathlib import Path

import numpy as np

from reachy_mini.vision.face_detector import FaceDetector

WIDTH, HEIGHT, SCORE = 320, 180, 0.015
OUT = Path(__file__).parent.parent / "tests" / "data" / "yunet_frame.bgr"

# Deterministic smooth texture: random 16 px blocks.
rng = np.random.default_rng(5)
blocks = rng.integers(0, 255, (HEIGHT // 16 + 1, WIDTH // 16, 3), dtype=np.uint8)
frame = np.kron(blocks, np.ones((16, 16, 1), dtype=np.uint8))[:HEIGHT, :WIDTH]
frame = np.ascontiguousarray(frame)
OUT.parent.mkdir(exist_ok=True)
OUT.write_bytes(frame.tobytes())

faces = FaceDetector(score_threshold=SCORE).detect(frame)
print(f"{len(faces)} faces at score >= {SCORE}")
for f in faces:
    print([*f.bbox, *f.right_eye, *f.left_eye, *f.nose])

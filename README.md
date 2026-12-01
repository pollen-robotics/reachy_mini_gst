# reachy_mini_gst

GStreamer elements that drive Reachy Mini's motors, to try GStreamer as the
orchestrator of a Rust daemon. First use case: play a recorded move.

```
filesrc location=wake-mini-up.json ! reachymoveparse ! reachyinterp ! reachyik ! reachyminisink serial-port=<motor bus port>
```

| Element | Role |
|---|---|
| `reachymoveparse` | Recorded-move JSON (the HF emotions/dances libraries) in, one timestamped target buffer per frame out. The sink's clock sync paces the move. |
| `reachygoto` | Source: a goto trajectory, port of the daemon's `GotoMove` (min-jerk by default, head through `linear_pose_interpolation` with yaw as a scalar). Poses are `<x, y, z (m), roll, pitch, yaw (deg)>` or 16 values. Defaults are `wake_up`'s lift: sleep pose to init pose, duration 20 ms per magic-mm. Starts from a given pose, not a measured one (no position source yet). |
| `reachyinterp` | Resamples targets onto a fixed `rate` grid (default 50 Hz, the daemon's motor write rate) with the Python player's maths: `RecordedMove.evaluate` and `linear_pose_interpolation`, ported line for line. Evens out recordings with irregular timestamps. |
| `yunettensordec` | YuNet output tensors (from `onnxinference`) to face boxes, with 1x1 eye and nose boxes the face CONTAINs, as analytics relation meta. Port of the daemon's `FaceDetector` decode. |
| `reachyfacetrack` | Face detections to head targets at a steady 50 Hz, like the daemon's control tick: each video frame runs the tracker and center filter, and a task on the pipeline clock takes the latest observation every 20 ms (`look_at_image_pose`, 15 degree pitch trim, 15% aim easing, recenter after 2 s). Camera rate and inference stalls never slow the targets. Pushes nothing until a first face (Python's aim is None until then), then eases from the latest measured pose. Each frame posts a `reachyfacetrack-face` element message (`detected`; `x`, `y` the filtered nose in [-1, 1] and `roll` from the eyes when seen; `captured` running time): the daemon's `get_tracked_face`. Projects each face from the head pose at the frame's capture (#1396), the measured pose on its `pose` pad (`reachyminisrc ! reachyfk`); without poses, faces aren't projected. Camera calibration as `CameraSpecs`: `camera-matrix` (K), `distortion` (D), `calibration-width`/`-height` and `crop-scale`, Wireless values by default; `pitch-trim` (15, #1399) to tune the gaze height. |
| `navfloormask` | Navette's floor model logits (from `onnxinference`, `scripts/floor_gst_model.py`) to the drivable mask, a GRAY8 frame (navette-core's `drive_mask`): a video stream that can be shown, overlaid or recorded. |
| `navscan` | The drivable mask to a per-bearing scan, a virtual laser scan, with navette-core's `FreeSpace` and the camera's rays (`scripts/navette_rays.py`); `application/x-navette-scan` out. 'Up' and camera height are properties for now (the navigation pose). |
| `navigator` | One Navette navigation step per scan (`Navigator::step`: occupancy grid, behaviour, collision monitor, resume gate); odometry on a second pad; `application/x-navette-command` out. `behaviour` explore / forward / teleop (`set-request`); `running` and `stale` set as `navcontrol`'s (a fresh navigator per START). |
| `navcontrol` | Navette's controller at 20 Hz on the pipeline clock: nothing before `running` (START); the latest command capped keeping its arc; halts on stale perception (`navcontrol-halt` message). `application/x-navette-base` out. Navette: docs/NAVETTE.md. |
| `reachymix` | The daemon's control tick: one head target out every 20 ms, from whoever drives the head, with `Backend._update`'s precedence. `head`/`body-yaw`/`antennas` properties are the SDK's `set_target` (ignored while a move runs); the `move` pad takes a goto or recorded move (linked and not at EOS = move running; its last value is held afterwards, and a `reachymix-move-ended` message is posted); `tracking-aim` (or the `aim` pad, from another pipeline)/`tracking-weight` blend the tracker's aim in; `speech-offsets`, plus while `wobble` is on the sum of the `offsets_%u` request pads' latest offsets (one per sound or client, a released pad takes its offsets with it), are composed on top (`compose_world_offset`). The `pose` pad (measured pose) is what a partial first target merges into. Nothing is emitted while there is no target, so the goals the sink pinned to the present joints stay put; `pin` forgets the target when torque comes back on, as `enable_motors` pins the targets in joint space. |
| `reachyik` | Head pose, body yaw and antennas in, the 9 motor goals out. Same IK as the daemon's default `AnalyticalKinematics`: with `automatic-body-yaw` (default) the body turns once the head is more than 65° past it; off (`set_automatic_body_yaw false`), the body stays at the target's yaw. Unreachable poses are dropped. |
| `reachyminisink` | Writes goals to the motors. `mode` is the daemon's motor control mode: `enabled` pins the goals to the present pose and turns torque on (`enable_motors`, no snap), `disabled` turns torque off and ignores goals. Mode changes and `set-torque-ids` (an action signal with motor names) go to the bus right away, answered by a `reachyminisink-mode` or `reachyminisink-torque` message (`ok`, `error`). Writes failing for a second are fatal. Torque is left as it is on stop: lowering the head is the application's job (`goto_sleep`). |
| `reachyminisrc` | Live source: the 9 present joint positions, `rate` times a second (default 50), stamped at the middle of the read; reports one read of latency (2 ms, raised with a LATENCY message if a read takes longer). Shares the serial connection with a `reachyminisink` on the same port through a `reachy-mini.motor-bus` GstContext (the bus is half-duplex and opened exclusively); alone, it opens the port and only reads. Carries `RobotBackend`'s housekeeping: a second without a read is fatal, a `reachyminisrc-stats` message every second (mean frequency, max interval, errors), and one motor's hardware error register every fifth tick, posting a warning per faulty motor. |
| `reachyfk` | Joints in, head pose, body yaw and antennas out: the daemon's `AnalyticalKinematics.fk`, warm-started from the previous pose like the robot backend's loop. |
| `reachyimusrc` | Live source: the Wireless's BMI088 IMU over i2c-dev (`device`, default `/dev/i2c-4`), `rate` times a second (default 50), set up as Pollen's `bmi088` library does (±3 g, ±500 °/s, 100 Hz). Each buffer: acceleration (m/s²), angular rate (rad/s), temperature (°C), stamped at the middle of the read on the pipeline clock. A failed read is skipped with one warning per failing streak, never an error. `mock` stands for a robot at rest. The datasheet's signed temperature (the library reads ~279 °C below 23 °C). |
| `reachymadgwick` | IMU readings in, the same plus the orientation quaternion (w first) out: ahrs' Madgwick `updateIMU` (`gain` 0.033), as the daemon's `bmi088.get_quat` runs it, equal to it within 1e-12 (`scripts/imu_ref.py`). Steps by the time between buffer timestamps rather than a nominal 20 ms. |
| `reachywobble` | Speech in (mono F32 audio), head sway out: the daemon's head wobbler (`SwayRollRT`): every 50 ms hop, a VAD and the loudness drive six oscillators, out as speech offsets (x, y, z, roll, pitch, yaw) stamped with the hop's first sample, equal to Python within 1e-6 (`scripts/wobble_ref.py`). A `sync=true` sink downstream applies each one when the hop is heard; EOS ends with a zero offset. |

`tests/wake_up.json` is the daemon's `wake_up` motion (lift, pause, 20° roll
nod, back) as a recorded move, generated from `GotoMove` by
`scripts/gen_wake_up.py`. It starts at the sleep pose:

```sh
gst-launch-1.0 -e filesrc location=tests/wake_up.json ! reachymoveparse ! reachyinterp ! reachyik ! reachyminisink serial-port=<motor bus port>
```

The same motion live from `reachygoto`, chained with `concat` (torque stays on afterwards):

```sh
I="<0.0, 0.0, 0.0, 0.0, 0.0, 0.0>"; R="<0.0, 0.0, 0.0, 20.0, 0.0, 0.0>"; A="<-0.1745, 0.1745>"
gst-launch-1.0 -e concat name=c ! reachyik ! reachyminisink serial-port=<motor bus port> \
  reachygoto ! c. \
  reachygoto start-head="$I" head="$I" start-antennas="$A" antennas="$A" duration=0.1 ! c. \
  reachygoto start-head="$I" head="$R" start-antennas="$A" antennas="$A" duration=0.2 ! c. \
  reachygoto start-head="$R" head="$I" start-antennas="$A" antennas="$A" duration=0.2 ! c.
```

Caps: `application/x-reachy-target` (19 f64: 4x4 head pose row-major, body
yaw, antennas), `application/x-reachy-joints` (9 f64: body yaw, stewart
1-6, antennas), `application/x-reachy-imu` (7 f64: acceleration xyz m/s²,
angular rate xyz rad/s, temperature °C) and `application/x-reachy-imu-orientation`
(the same 7, then the quaternion w, x, y, z), little-endian.

Depends on the `optional-python` branches of `reachy_mini_rust_kinematics`
and `reachy-mini-motor-controller` (git dependencies, pinned by
`Cargo.lock`), which make pyo3 optional.
`data/kinematics_data.json` is a copy of reachy_mini's asset.

## Build and test

GStreamer dev packages come from Docker, nothing is installed on the host.
Both images are Debian trixie, like ReachyMiniOS.

```sh
docker build --target native -t reachy-mini-gst:native docker/
docker build --target cross -t reachy-mini-gst:cross docker/

run() {  # run <image> <target-subdir> <cmd...>
  docker run --rm --user "$(id -u):$(id -g)" \
    -v "$PWD:$PWD" -v "$PWD/target-docker:/build" \
    -v "$HOME/.cache/huggingface/hub:/hf:ro" -e HF_HUB_CACHE=/hf \
    -e CARGO_HOME=/build/cargo -e CARGO_TARGET_DIR="/build/$2" -w "$PWD" "$1" "${@:3}"
}
mkdir -p target-docker
run reachy-mini-gst:native native cargo test           # no hardware needed
run reachy-mini-gst:cross cross cargo build --release --target aarch64-unknown-linux-gnu
# -> target-docker/cross/aarch64-unknown-linux-gnu/release/libgstreachymini.so
```

The tests need `pollen-robotics/reachy-mini-emotions-library` in the HF
cache. They check the IK against the daemon's Python IK (reference values from
`scripts/ik_ref.py`), the interpolation against `RecordedMove.evaluate`
(`scripts/interp_ref.py`), the goto against `GotoMove`
(`scripts/goto_ref.py`), timestamps, output caps and TIME segment, and
dropped frames. `cargo test` doesn't refresh the plugin `.so`: run
`cargo build` before using it with `gst-launch-1.0`.

## On the robot

Stop the daemon first, it owns the motor bus. Copy the `.so` to a directory
on `GST_PLUGIN_PATH`, then run the pipeline above. Start from the sleep pose:
`wake-mini-up.json` begins there, so torque on doesn't snap.

## Dry run (no motors)

Swap the sink for `fakesink sync=true`: same elements, same clock, no serial
port. Tracers come from a gst-plugins-rs checkout, built in the native image:

```sh
(cd ~/Dev/Rust/gst-plugins-rs && docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD:$PWD:ro" -v "$OLDPWD/target-docker:/build" -e CARGO_HOME=/build/cargo \
  -e CARGO_TARGET_DIR=/build/gst-plugins-rs -w "$PWD" reachy-mini-gst:native \
  cargo build -p gst-plugin-tracers --features v1_26)

run reachy-mini-gst:native native sh -c 'cd /build && mkdir -p dryrun && \
  GST_PLUGIN_PATH=/build/native/debug:/build/gst-plugins-rs/debug \
  GST_DEBUG_DUMP_DOT_DIR=/build/dryrun \
  GST_TRACERS="buffer-lateness(file=/build/dryrun/buffer_lateness.csv);pad-push-timings(file=/build/dryrun/pad_push_timings.csv);rusage" \
  gst-launch-1.0 -e filesrc location=/hf/.../wake-mini-up.json ! reachymoveparse name=parse ! reachyinterp name=interp ! reachyik name=ik ! fakesink sync=true'
python3 scripts/trace_summary.py target-docker/dryrun   # push timings, IK cost, lateness
dot -Tsvg target-docker/dryrun/*PAUSED_PLAYING.dot      # pipeline graph (graphviz is in the image)
```

`gst-launch-1.0`'s automatic dumps truncate long property values. For a
full-detail graph, add `pipeline-snapshot(dot-dir=/build/dryrun)` to
`GST_TRACERS` and send the process `SIGUSR1` while it plays. Properties at
their default value never appear in DOT dumps; set them explicitly to see them.

The core `latency` tracer hangs with trixie's GStreamer 1.26.2, even on
`audiotestsrc ! fakesink`. Leave it out.

## Face detection on the robot

`onnxinference` from Debian's `gstreamer1.0-plugins-bad` runs YuNet, through
the ONNX Runtime shim in `robot/ort-shim` (Debian's library crashes on the
CM4). The model is used through a copy made by
`scripts/yunet_gst_model.py` (needs `python3-onnx`): onnxinference 1.26 needs
a tensor id for every output, and always feeds RGB while YuNet expects BGR,
so the copy has ids, a channel swap at its input, and pads frames to multiples
of 32 as FaceDetector does. On the robot it keeps up with the camera at 30 fps:

Face tracking driving the head:

```sh
libcamerasrc ! video/x-raw,width=1280,height=720 \
  ! videorate drop-only=true ! video/x-raw,framerate=10/1 ! v4l2convert \
  ! video/x-raw,format=RGB,width=320,height=180 \
  ! queue leaky=downstream max-size-buffers=1 \
  ! onnxinference model-file=face_detection_yunet_2026may_gst.onnx input-image-format=chw \
  ! yunettensordec ! reachyfacetrack \
  ! reachyik ! reachyminisink serial-port=<motor bus port> sync=false
```

Detection runs at 10 fps, like the daemon (its camera IPC feed is capped at
10 fps, #1263, and #1288 adds the same videorate). The model copy pads frames
to multiples of 32 itself, like FaceDetector, so 320x180 goes straight in.
On the robot: targets at 50.8 Hz (max interval 20.2 ms), about half a core,
56 ms from capture to observation.

## Face tracking session

`examples/face_tracking.rs` orchestrates a whole session, one pipeline per
phase, built element by element:

1. stand up: `reachygoto` from the measured pose (`reachyminisrc ! reachyfk`)
   to the init pose, with wake_up's lift timing;
2. track faces (the pipeline above, plus `reachyminisrc ! reachyfk` on the
   tracker's `pose` pad) until Ctrl-C, which sends EOS;
3. go to sleep like the daemon's `goto_sleep`: init pose in 1 s, 0.2 s pause,
   sleep pose in 2 s, then the soft torque release.

Torque stays on between phases, and each sink pins its goals to the present
pose when it starts, so the head never snaps.

```sh
run reachy-mini-gst:cross cross cargo build --release --example face_tracking --target aarch64-unknown-linux-gnu
# on the robot, next to the model and the ORT shim:
robot/face_tracking.sh [--port /dev/ttyAMA3] [--model <yunet copy>] [--pitch-trim 15]
```

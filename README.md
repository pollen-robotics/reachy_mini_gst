# reachy_mini_gst

GStreamer elements that drive Reachy Mini's motors, to try GStreamer as the
orchestrator of a Rust daemon. First use case: play a recorded move.

```
filesrc location=wake-mini-up.json ! reachymoveparse ! reachyinterp ! reachyik ! reachyminisink serial-port=<motor bus port>
```

| Element | Role |
|---|---|
| `reachymoveparse` | Recorded-move JSON (the HF emotions/dances libraries) in, one timestamped target buffer per frame out. The sink's clock sync paces the move. |
| `reachyinterp` | Resamples targets onto a fixed `rate` grid (default 50 Hz, the daemon's motor write rate) with the Python player's maths: `RecordedMove.evaluate` and `linear_pose_interpolation`, ported line for line. Evens out recordings with irregular timestamps. |
| `reachyik` | Head pose, body yaw and antennas in, the 9 motor goals out. Same IK as the daemon's default `AnalyticalKinematics`. Unreachable poses are dropped. |
| `reachyminisink` | Writes goals to the motors. Torque on at start, after pinning goals to the present pose. On stop, ramps the P gains to 0 over `release-duration` ms (default 2000, 0 keeps torque) so the head sinks instead of dropping. |

Caps: `application/x-reachy-target` (19 f64: 4x4 head pose row-major, body
yaw, antennas) and `application/x-reachy-joints` (9 f64: body yaw, stewart
1-6, antennas), little-endian.

Depends on local `optional-python` branches of `reachy_mini_rust_kinematics`
and `reachy_mini_motor_controller`, which make pyo3 optional.
`data/kinematics_data.json` is a copy of reachy_mini's asset.

## Build and test

GStreamer dev packages come from Docker, nothing is installed on the host.
Both images are Debian trixie, like ReachyMiniOS.

```sh
docker build --target native -t reachy-mini-gst:native docker/
docker build --target cross -t reachy-mini-gst:cross docker/

run() {  # run <image> <target-subdir> <cmd...>
  docker run --rm --user "$(id -u):$(id -g)" \
    -v "$(realpath ..):$(realpath ..):ro" -v "$PWD/target-docker:/build" \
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
(`scripts/interp_ref.py`), timestamps, output caps and TIME segment, and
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

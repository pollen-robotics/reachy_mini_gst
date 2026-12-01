# Navette as GStreamer elements

[Navette](https://github.com/pollen-robotics/Navette) is Pollen's navigation stack for a robot with one
camera: floor mask -> per-bearing scan (a virtual laser scan) -> occupancy grid -> behaviour (frontier
exploration, straight ahead, or a joystick) -> collision monitor -> resume gate -> (v, w). Its core
(`crates/navette-core`) is pure Rust; around it, a Python runtime runs the loop, the watchdogs and a phone
page. First robot: a Reachy Mini on the Poussah self-balancing base.

Decided (2026-12-01): navigation is a service of the Rust daemon (`reachy_mini_daemon_rs`), offered when the
robot sits on a base. This port replaces Navette's Python runtime with elements here; navette-core stays the
logic, as a git dependency. Read Navette's README, `docs/PLAN.md` and its `CLAUDE.md` safety rules first.

Status: perception to controller done and tested, robot-checked with nothing driving
(`robot/navette.sh`). No base yet, no 'up' from the IMU, not in the daemon yet. Branch `navette`.

## The pipeline

```text
libcamerasrc src_0 (ISP, 320x192) ! tee
  ├─ 10 fps  ! onnxinference (YuNet 320x192) ! yunettensordec ! reachyfacetrack ...   (face tracking, as today)
  └─ 7.5 fps ! onnxinference (floor model) ! navfloormask ! navscan ! navigator ! navcontrol ! <base sink>
                                                  (GRAY8 mask: a tee                ↑ odometry
                                                   can show or record it)    <base source>
```

| Element | Job | In | Out | Rate | Pattern it shows |
|---|---|---|---|---|---|
| `onnxinference` | the floor model (stock, gst-plugins-bad) | RGB 320x192 | the frame + tensor meta `floor-seg-out-logits` | 7.5 fps | a stock element, with a model prepared for it |
| `navfloormask` | logits -> drivable mask (`seg_probs`, `drive_mask`), the thresholds | video + tensor meta | GRAY8 video, the frame's size | per frame | a decoder of tensor meta into a plain video stream |
| `navscan` | mask -> scan (`FreeSpace::scan`): geometry only | GRAY8 video | `application/x-navette-scan` | per frame | one in, one out, stateless |
| `navigator` | one `Navigator::step` per scan: map, behaviour, collision monitor, resume gate | scan + odometry | `application/x-navette-command` | per frame | several inputs, one owner of shared state (the map) |
| `navcontrol` | START / STOP, stale-perception watchdog, speed cap | command | `application/x-navette-base` | 20 Hz, clock | an output on its own clock, independent of perception |

Why these cuts:

- **One job per element, cut where the data is small and a stream.** A mask, a scan and a command are
  streams; the occupancy grid is not (every step reads and writes it), so the grid, the behaviour and the
  collision monitor stay in one element, as in navette-core's `Navigator::step`.
- **The mask is a video stream of its own.** What counts as floor (the model and its thresholds,
  `navfloormask`) is apart from the geometry (`navscan`): a new floor model needs a new decoder only, and
  the mask can be teed to the phone or a file, the first thing to look at when a doorstep or a rug reads
  as an obstacle.
- **The logic stays in navette-core.** Elements are thin adapters: buffers in, a core call, buffers out.
  Navette keeps its golden tests; the tests here check that each element gives exactly the core's output.
- **Safety runs on its own clock.** `navcontrol` ticks at the base's rate whatever perception does: a
  stalled camera, a slow frame or a stopped navigator ends in a halt, not in the last command repeated.
  Navette's runtime has the same split (perception thread, 20 Hz command thread).

## GStreamer, the patterns used

- **Caps are the contract.** Each stream has a media type with a fixed layout, little-endian f64, written in
  `src/lib.rs` (`NAVETTE_*_CAPS`) and encoded in one place, `src/navette.rs` (also used by the tests).
- **Timestamps are capture times.** A scan, then a command, carries its frame's PTS (running time):
  `navcontrol`'s watchdog measures the age of perception from it, and replay keeps the timing.
- **Several inputs:** `navigator` keeps the latest odometry and steps on each scan, as `reachymix` keeps the
  latest pose. (A `GstAggregator` would time-align them; not needed at these rates.)
- **A clock-driven output:** `navcontrol` pushes from a pad task waiting on the pipeline clock (`ticker.rs`,
  shared with `reachymix` and `reachyfacetrack`). A late tick is not replayed.
- **A stream that is silent on purpose sends GAP events.** Before START, `navcontrol` sends no command, but a
  GAP per tick, or a normal (async) sink after it never prerolls and holds the whole pipeline out of PLAYING
  (found on the robot: the other branches stalled after 4 frames). `tests/navcontrol.rs` keeps it fixed.
- **EOS ends things in order.** `navcontrol` turns its input's EOS into a last zero command (if it was
  driving) and its own EOS, so `gst-launch -e` and the daemon can stop cleanly.
- **Settings are properties, commands are action signals, events up are element messages:** `behaviour`,
  `rays-file`, speed caps (properties); `set-request` (the teleop joystick), `reset` (signals);
  `navcontrol-halt` with its reason (message, for the daemon's API to report).
- **State that two elements share is set on both by their owner, not linked back.** START / STOP is
  `running` on `navcontrol` and on `navigator` (a fresh navigator per START; the speed it assumes sent is 0
  while stopped), and on a halt (`navcontrol`'s `running` notifies) the owner clears the navigator's too.
  The oldest perception allowed to drive is `stale` on both: `navcontrol` halts past it, `navigator` plans
  its stops for it (latency = `stale` + `base-lag`). A feedback link from `navcontrol` to `navigator`
  would make a loop in the graph.
- **Tests with `gst_check::Harness`:** push buffers, pull the output, compare with the core called directly
  (`tests/navscan.rs`, `tests/navigator.rs`); a test clock cranked tick by tick for a clocked element
  (`tests/navcontrol.rs`); a real pipeline when the issue is between elements (the preroll test).

## Formats

| Caps | Layout (f64 LE, but the mask) |
|---|---|
| `video/x-raw, format=GRAY8` (navfloormask out) | the drivable mask at the frame's size: 255 drivable, 0 not (navscan takes any non-zero) |
| `application/x-navette-scan, sectors=N` | camera height (m), then per sector: bearing (deg, 0 ahead, + left), seen, obstacle (m, inf none), near, floor (m), closest (m) |
| `application/x-navette-odometry` | x, y (m), theta (rad) in the odometry's fixed frame; v (m/s), w (rad/s), a (m/s²) measured |
| `application/x-navette-command` | v, w to send (after the collision monitor), v_req, w_req, state (`navette::STATES` index), finished, blind_stop |
| `application/x-navette-base` | v (m/s), w (rad/s) |

Frames as Navette's: x forward, y left, theta counter-clockwise.

## Models, rays, settings

- Floor model: `hf download SteveNguyen/reachy-mini-floor-seg-dev --include "v10c_crossdoor/floor.onnx"`,
  then `uv run --no-project --with onnx python scripts/floor_gst_model.py floor.onnx floor_gst_320x192.onnx`
  (bakes in the ImageNet normalisation and the tensor id; same output as the original to 4e-6).
- YuNet for the shared stream: `scripts/yunet_gst_model.py <yunet.onnx> yunet_gst_320x192.onnx 320 192`
  (the model: `pollen-robotics/face_detection_yunet_2026may`). 192 is a multiple of 32: no padding.
- Camera rays: `uv run --no-project --with opencv-python-headless --with numpy python
  scripts/navette_rays.py calib.json rays_320x192.bin` (Navette's `mask_rays`; calib.json from Navette's
  `robots/calib/`, the reference unit's: calibrate each robot eventually).
- Defaults are the Reachy Mini on the Poussah base (Navette's `robots/reachy_poussah.toml`): floor 0.7 and
  under 0.5 thresholds; footprint 0.13 m + 0.05 margin; `stale` 0.9 s (both elements) and `base-lag`
  0.63 s, a planned latency of 1.53 s; controller caps 0.15 m/s, 0.5 rad/s. Navette derives more from its
  config (`runtime/loop.py` `navigator_params`: grid size, frontier and explore parameters): still the
  core's defaults here.

## On the robot (a Wireless, 2026-12-01)

The ISP's second output gives 320x192 directly, the same view as the 1280x720 main stream, so YuNet and the
floor model share one small stream with no rescaling (faces come 6.7% taller; positions as fractions of the
frame don't change). One process, camera included, ORT shim with XNNPACK on 1 thread:

| On the 320x192 stream | CPU (one core) | Rate |
|---|---|---|
| YuNet | 37.8% | 10 fps |
| floor model | 51.6% | 7.5 fps |
| both | 88.3% | both full rate |
| both + mask and scan (then one element) | 99.4% | 7.5 scans/s |

`robot/navette.sh` runs the whole chain with gst-launch (Python daemon stopped, it holds the camera; no
motors, no base, `navcontrol` never STARTed): 7.5 steps/s, a clean EOS on Ctrl-C. Logs:
`GST_DEBUG=navfloormask:4,navscan:5,navigator:6,navcontrol:5`. Its distances mean nothing yet: 'up' and the camera height
are fixed properties (15 deg down, 0.27 m), not the head's real pose.

## Next, in order

1. **'up' and camera height from the robot.** Navette computes them per frame from the IMU (attitude
   filter, `navette-core` `state_estimation`) and the head pose (kinematics, `T_head_cam` hand-eye,
   `R_cam_imu`): `runtime/loop.py` `camera_pose`. Here: a pad on `navscan` (or a small element before it)
   fed by `reachyimusrc` and the measured pose (`intersink "measured-pose"` in the daemon), aligned on the
   frame's PTS minus the camera latency (`camera_latency_s` 0.038).
2. **The base.** `poussahsrc` (odometry and state) and `poussahsink` (commands, dead-man), from Navette's
   `robots/reachy_poussah/poussah_base.py` and `poussah_link.py` (serial / BLE: no GStreamer element for
   those, so a custom source and sink). The sink must not move before START, and stop on a zero command.
3. **`navcontrol`'s other watchdogs:** the base's state (not DRIVING, FAULT) and a client dead-man (Navette's
   page silent for 2 s), as Navette's `runtime/controller.py`.
4. **Into the daemon:** tracking moves to the shared 320x192 stream; the navigation branch behind a valve,
   built when a base is found; an API (start / stop, behaviour, joystick, status, halts) on the daemon's
   REST / WebSocket, mirroring Navette's page; `navigator_params` ported for the config-derived parameters.
5. **Recording and replay:** a `tee` to files while running, a file source instead of the camera to replay.
   Never commit recorded runs: they show people's homes (Navette's rule).
6. **Later:** head glances (`Navigator::observe`), SLAM and relocalisation (XFeat 640x352, asynchronous: a
   side branch to a worker, not the per-frame path).

## Finer elements: what Navette could split upstream

Navette's per-frame sentence (floor mask -> scan -> occupancy grid -> behaviour -> collision monitor ->
velocity smoother -> (v, w)) reads like a pipeline, but past the scan it is one function,
`Navigator::step`, and the parts share state within a frame. With the reference robot's config:

- the near filter (`near_k` 2 of `near_n` 3) changes the scan's near flags before every other part;
- the grid answers `blind_known` (which image-bottom obstacles the map explains) before it takes the frame;
- the behaviour plans on the grid; the collision monitor takes the request, the scan, the grid's obstacle
  points and `blind_known`;
- the "velocity smoother" is the resume gate, and with `resume_margin` 0.10 it runs the collision monitor
  again with a wider margin, on the same scan and points.

So here these parts stay one element: splitting them in this repo would rewrite `step`'s ordering outside
navette-core, and the elements would no longer be the core that Navette's golden tests check.

If we want to control each part as an element of its own (its rate, its latency, its queue, a debug tap on
its output, a behaviour swapped in a pipeline), the split belongs in navette-core: `step` cut into modules
with explicit inputs and outputs, so that each element stays a thin wrapper and the golden tests cover
every module. A possible cut, to propose to Navette:

| Module | In | Out | Would become |
|---|---|---|---|
| near filter | scan, pose | scan (filtered near flags) | a scan-to-scan element |
| map | scan, pose, motion | grid updates; per frame: obstacle points near the robot, `blind_known` | the grid's owner, the context for the next two |
| behaviour (explore, forward, teleop, goto) | grid, scan, pose, v_prev | (v_req, w_req, state) | swappable elements: one per behaviour, a joystick a source |
| safety | (v_req, w_req), scan, obstacle points, `blind_known` | (v, w), blind_stop | one collision monitor for every behaviour, as Nav2's |
| resume gate | v_req, v_ok, a wider-margin check | v | inside safety, or after it if the margin check is passed along |

The cost: the per-frame context (obstacle points, `blind_known`, near flags) travels in buffers between
elements, and the map stays one owner. Worth it when a second behaviour source appears (a "go to", a
person to follow) or when the parts need different rates (planning slower than safety).

## Safety

From Navette: nothing moves the robot (base or head) without an explicit go from a human; never weaken the
collision monitor, the resume gate or a watchdog to make something drive.

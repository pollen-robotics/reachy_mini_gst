# ONNX Runtime + XNNPACK for the CM4

`build.sh` cross-compiles ONNX Runtime (1.27.0, the version of the daemon's
pip one) for the Wireless's Cortex-A72: aarch64, ARMv8.0 baseline, Debian
trixie's glibc, with the XNNPACK execution provider compiled in. Use it as
`ORT_SHIM_TARGET` behind `../ort-shim` to compare YuNet on the CPU and XNNPACK
providers. Temporary: the lasting fix is this build in reachy_mini_os.

Built as a Hugging Face job (about 25 min on cpu-performance), uploaded to the
private `pollen-robotics/onnxruntime-cm4-xnnpack` model repo:

```sh
hf jobs run --detach --namespace pollen-robotics --flavor cpu-performance --timeout 2h \
  --secrets HF_TOKEN -e HF_REPO=pollen-robotics/onnxruntime-cm4-xnnpack \
  debian:trixie bash -c "$(cat robot/ort-xnnpack/build.sh)"
```

Check the setup locally first (stops after cmake configure, a few minutes):

```sh
docker run --rm -e ORT_STEPS=--update -v "$PWD/robot/ort-xnnpack/build.sh:/build.sh:ro" debian:trixie bash /build.sh
```

## Measured (2026-10-24, a Wireless at rest, `onnx_bench`)

YuNet 2026may on camera frames scaled to RGB 320x180 by the ISP, unthrottled
(onnxinference runs back to back, capped by the camera's 30 fps):

| Model, ONNX Runtime, provider | fps | inference mean | p95 | process CPU |
|---|---|---|---|---|
| run-time padding, pip 1.27, CPU (as before) | 28.0 | 35.7 ms | 36.2 | 118.5% |
| fixed input, pip 1.27, CPU | 28.2 | 35.2 ms | 35.8 | 119.2% |
| fixed input, this build, CPU | 29.3 | 33.8 ms | 34.4 | 119.0% |
| fixed input, this build, XNNPACK 1 thread | 30.2 | 26.3 ms | 26.4 | 93.9% |
| fixed input, this build, XNNPACK 2 threads | 30.2 | 19.1 ms | 19.2 | 103.2% |

XNNPACK only takes a Conv whose input C, H and W are known when the session
is built: with run-time padding (Shape, Mod, Pad, as yunet_gst_model.py first
did) it takes nothing, all 113 nodes stay on the CPU provider. The model copy
now has a fixed input (1x3x180x320 by default) and constant padding; XNNPACK
then runs 57 nodes (convolutions with their ReLUs, max pools), 29 stay on the
CPU (reshapes, transposes, sigmoids, the input gather and pad).
`ORT_SHIM_VERBOSE=1` prints the placements.

Same frames, real face (99 frames recorded from the daemon's camera socket
with the head up and a person in view, then replayed from a file through
onnxinference ! yunettensordec ! reachyfacetrack, `onnx_detect`): the face is
found in all 99 frames by every configuration, and the tracker's per-frame
face (detected, nose x/y, eye roll) is identical to pip's CPU run on every
frame (yunettensordec rounds to pixels). Inference per frame, no camera
load: pip CPU 28.8 ms, this build CPU 27.7 ms, XNNPACK 1 thread 21.6 ms,
XNNPACK 2 threads 14.5 ms.

Threads, same 99 frames (CPU per frame includes ~1 ms of replay overhead):

| Provider | inference | CPU per frame | CPU at 10 fps | cores busy flat out |
|---|---|---|---|---|
| pip, CPU | 28.4 ms | 29.8 ms | 29.8% of a core | 1.0 |
| this build, CPU | 27.7 ms | 29.0 ms | 29.0% | 1.0 |
| XNNPACK 1 thread | 21.5 ms | 22.8 ms | 22.8% | 1.0 |
| XNNPACK 2 threads | 14.6 ms | 26.4 ms | 26.4% | 1.7 |
| XNNPACK 3 threads | 13.1 ms | 31.8 ms | 31.8% | 2.2 |
| XNNPACK 4 threads | 12.7 ms | 36.0 ms | 36.0% | 2.6 |

The daemon takes 2 threads: half the latency for less CPU than today's CPU
provider. More threads buy little (29 nodes stay single-threaded on the CPU
provider) and take cores the motor loop, WebRTC and audio need.

## Live, at the daemon's 10 fps detection (2026-10-24)

Process CPU over 20 s, camera at 30 fps, YuNet 320x180:

| Pipeline | process CPU |
|---|---|
| camera 720p only | 6.4% of a core |
| 720p tee + videorate + v4l2convert to RGB (the daemon's branch), XNNPACK 2 | 53.8% |
| libcamerasrc second stream 320x180 NV12 + videoconvert, XNNPACK 2 | 48.9% |
| libcamerasrc second stream 320x180 YUY2 + videoconvert, XNNPACK 2 | 48.3% |

The ISP's second output (libcamerasrc `src_0`, configured with the main
stream: `(0) 1280x720-YUYV (1) 320x180-YUYV`) saves the v4l2convert pass on
the 720p frame. It only comes as YUV (RGB is adjusted to YUYV), so a small
videoconvert remains; each pad needs its own queue (one streaming thread
pushes both: without, the pipeline stalls after a frame).

Second stream YUY2, by provider:

| Provider | process CPU |
|---|---|
| CPU | 47.8% |
| XNNPACK 1 thread | 41.2% |
| XNNPACK 2 threads | 48.4% |

At a 10 fps duty cycle, inference costs more than flat out (~36 ms of CPU a
frame on the CPU provider instead of ~29: cores clocking down and cold caches
between frames, likely) and a second XNNPACK thread mostly adds wake-ups: 2
threads cost what the CPU provider does, for half its latency; 1 thread is
the cheapest.

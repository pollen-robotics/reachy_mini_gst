#!/bin/sh
# Face tracking on the robot, with the plugin and model from /tmp/reachy_gst.
#   face.sh       drive the head
#   face.sh dry   stop at reachyik, no motors
#   SKIP_WAKE=1 face.sh  don't stand up first (head already at the init pose)
#   DOT=10 face.sh  snapshot the running pipeline's graph after 10 s of
#                   tracking, into /tmp/reachy_gst/dot (pipeline-snapshot tracer)
#   TRIM=25 face.sh  pitch trim in degrees (default 15, #1399; higher looks lower)
#   FACETRACK="camera-matrix=..." face.sh  extra reachyfacetrack properties
#   POSE=commanded face.sh  project faces from the commanded aim, not the
#                            measured pose (reachyminisrc ! reachyfk)
# Log (tracker trace, goals and positions every tick): /tmp/reachy_gst/face.log
D=/tmp/reachy_gst
export LD_LIBRARY_PATH=$D/lib GST_PLUGIN_PATH=$D GST_REGISTRY=$D/registry.bin
export ORT_SHIM_TARGET=/venvs/mini_daemon/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.27.0
# A plugin that once failed to load stays blacklisted in the registry cache
# (e.g. scanned mid-deploy): rebuild the cache if onnxinference is missing.
gst-inspect-1.0 onnxinference >/dev/null 2>&1 || rm -f "$GST_REGISTRY"
export GST_DEBUG="${GST_DEBUG:-reachyfacetrack:7,yunettensordec:4,reachyik:4,reachyminisink:7,reachyminisrc:7,reachyfk:4}" GST_DEBUG_FILE=$D/face.log
PORT=/dev/ttyAMA3
if [ "$1" = dry ]; then
  SINK="fakesink sync=false"
else
  SINK="reachyminisink serial-port=$PORT sync=false"
fi
# Stand up smoothly first, like the daemon's wake_up: tracking starts at the
# init pose, and snapping there from rest can reset the motors (torque off).
# Torque stays on in between, and the tracking sink pins goals to it.
if [ "$1" != dry ] && [ -z "$SKIP_WAKE" ]; then
  echo "Standing up"
  gst-launch-1.0 -q -e filesrc location=$D/wake_up.json ! reachymoveparse ! reachyinterp ! reachyik \
    ! reachyminisink serial-port=$PORT release-duration=0 > $D/wake.out 2>&1 || { cat $D/wake.out; exit 1; }
fi
if [ -n "$DOT" ]; then
  rm -rf $D/dot && mkdir -p $D/dot
  export GST_PLUGIN_PATH=$D:$D/tracers GST_TRACERS="pipeline-snapshot(dot-dir=$D/dot,dot-ts=false)"
  # exec keeps this PID: the signal reaches gst-launch.
  (sleep "$DOT"; kill -USR1 $$) &
fi
# Measured head pose for the look-at; the sink shares the source's bus.
if [ "${POSE:-measured}" = measured ]; then
  POSES="reachyminisrc serial-port=$PORT ! reachyfk ! ft.pose"
fi
# Detection rate, as the daemon's (10 fps IPC feed, #1263; videorate in #1288).
DETECT_FPS=${DETECT_FPS:-10}
exec gst-launch-1.0 -e $POSES libcamerasrc ! video/x-raw,width=1280,height=720 \
  ! videorate drop-only=true ! video/x-raw,framerate=$DETECT_FPS/1 ! v4l2convert \
  ! video/x-raw,format=RGB,width=320,height=180 \
  ! queue leaky=downstream max-size-buffers=1 \
  ! onnxinference model-file=$D/face_detection_yunet_2026may_gst.onnx input-image-format=chw \
  ! yunettensordec ! reachyfacetrack name=ft pitch-trim=${TRIM:-15} $FACETRACK ! reachyik ! $SINK

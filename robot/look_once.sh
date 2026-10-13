#!/bin/sh
# One-shot look-at check: one detection, one move, one check. No tracking loop.
#   look_once.sh            stand up, look at the face, check where it landed
#   SKIP_WAKE=1 look_once.sh  the head is already at the init pose
#   TRIM=15 look_once.sh      the daemon's pitch trim (default 0: face should end centered)
# Snapshots with the detections drawn: /tmp/reachy_gst/look/{before,after}.png
set -e
D=/tmp/reachy_gst; L=$D/look
export LD_LIBRARY_PATH=$D/lib GST_PLUGIN_PATH=$D GST_REGISTRY=$D/registry.bin
export ORT_SHIM_TARGET=/venvs/mini_daemon/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.27.0
gst-inspect-1.0 onnxinference >/dev/null 2>&1 || rm -f "$GST_REGISTRY"
PY=/venvs/mini_daemon/bin/python
IDENTITY="<1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0>"
ANTENNAS="<-0.1745, 0.1745>"
rm -rf $L && mkdir -p $L

# Detect for 3 s; keep the decoder log and the last frame with its boxes drawn.
detect() {
  GST_DEBUG=yunettensordec:7 GST_DEBUG_FILE=$L/$1.log GST_DEBUG_NO_COLOR=1 \
  gst-launch-1.0 -e libcamerasrc ! video/x-raw,width=1280,height=720 \
    ! videorate drop-only=true ! video/x-raw,framerate=10/1 ! v4l2convert \
    ! video/x-raw,format=RGB,width=320,height=180 \
    ! onnxinference model-file=$D/face_detection_yunet_2026may_gst.onnx input-image-format=chw \
    ! yunettensordec ! objectdetectionoverlay ! videoconvert ! pngenc \
    ! multifilesink location=$L/$1-%03d.png max-files=1 > $L/$1.out 2>&1 &
  pid=$!; sleep 3; kill -INT $pid; wait $pid || true
  mv "$(ls $L/$1-*.png | tail -1)" $L/$1.png
}

if [ -z "$SKIP_WAKE" ]; then
  echo "1/5 standing up"
  gst-launch-1.0 -q -e filesrc location=$D/wake_up.json ! reachymoveparse ! reachyinterp ! reachyik \
    ! reachyminisink serial-port=/dev/ttyAMA3 release-duration=0 > $L/wake.out 2>&1
fi
echo "2/5 detecting from the init pose"
detect before
echo "3/5 computing the look-at target"
HEAD=$($PY -I $D/look_once.py target $L/before.log "${TRIM:-0}")
echo "4/5 moving the head (1 s), holding it"
gst-launch-1.0 -q -e reachygoto start-head="$IDENTITY" head="$HEAD" \
  start-antennas="$ANTENNAS" antennas="$ANTENNAS" duration=1.0 ! reachyik \
  ! reachyminisink serial-port=/dev/ttyAMA3 release-duration=0 > $L/move.out 2>&1
echo "5/5 detecting again"
detect after
$PY -I $D/look_once.py offset $L/after.log
echo "Head held with torque on. Snapshots: $L/before.png $L/after.png"

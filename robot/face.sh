#!/bin/sh
# Face tracking with gst-launch, plugin and model from /tmp/reachy_gst. The
# head must already be up (face_tracking.sh stands it up and puts it to sleep).
#   face.sh       drive the head
#   face.sh dry   stop at reachyik, no motors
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
# Detection rate, as the daemon's (10 fps IPC feed, #1263; videorate in #1288).
exec gst-launch-1.0 -e reachyminisrc serial-port=$PORT ! reachyfk ! ft.pose \
  libcamerasrc ! video/x-raw,width=1280,height=720 \
  ! videorate drop-only=true ! video/x-raw,framerate=10/1 ! v4l2convert \
  ! video/x-raw,format=RGB,width=320,height=180 \
  ! queue leaky=downstream max-size-buffers=1 \
  ! onnxinference model-file=$D/face_detection_yunet_2026may_gst.onnx input-image-format=chw \
  ! yunettensordec ! reachyfacetrack name=ft ! reachyik ! $SINK

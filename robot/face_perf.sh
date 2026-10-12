#!/bin/sh
# Camera-to-IK performance run, no motors. face_perf.sh <seconds>
# Outputs in /tmp/reachy_gst/perf: tracer CSVs, GStreamer log, full-detail DOT graph.
D=/tmp/reachy_gst; P=$D/perf
rm -rf $P && mkdir -p $P
export LD_LIBRARY_PATH=$D/lib GST_PLUGIN_PATH=$D:$D/tracers GST_REGISTRY=$D/registry.bin
export ORT_SHIM_TARGET=/venvs/mini_daemon/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.27.0
# A plugin that once failed to load stays blacklisted in the registry cache
# (e.g. scanned mid-deploy): rebuild the cache if onnxinference is missing.
gst-inspect-1.0 onnxinference >/dev/null 2>&1 || rm -f "$GST_REGISTRY"
export GST_TRACERS="pad-push-timings(file=$P/pad_push_timings.csv);buffer-lateness(file=$P/buffer_lateness.csv);queue-levels(file=$P/queue_levels.csv);rusage;pipeline-snapshot(dot-dir=$P,dot-ts=false)"
export GST_DEBUG="GST_TRACER:7,reachyfacetrack:7,yunettensordec:4" GST_DEBUG_FILE=$P/gst.log GST_DEBUG_NO_COLOR=1
# Detection rate, as the daemon's (10 fps IPC feed, #1263; videorate in #1288).
DETECT_FPS=${DETECT_FPS:-10}
gst-launch-1.0 -e libcamerasrc name=camera ! video/x-raw,width=1280,height=720 \
  ! videorate name=rate drop-only=true ! video/x-raw,framerate=$DETECT_FPS/1 \
  ! v4l2convert name=scale ! video/x-raw,format=RGB,width=320,height=180 \
  ! queue name=drop leaky=downstream max-size-buffers=1 \
  ! onnxinference name=onnx model-file=$D/face_detection_yunet_2026may_gst.onnx input-image-format=chw \
  ! yunettensordec name=decoder ! reachyfacetrack name=tracker \
  ! reachyik name=ik ! fakesink name=motors sync=false > $P/launch.txt 2>&1 &
PID=$!
sleep $(( $1 / 2 )); kill -USR1 $PID
top -H -b -n 2 -d 3 -p $PID | awk '/^top -/{n++} n==2' > $P/top_threads.txt
sleep $(( $1 - $1 / 2 - 3 )); kill -INT $PID; wait $PID
top -bn1 | head -5 > $P/top_after.txt

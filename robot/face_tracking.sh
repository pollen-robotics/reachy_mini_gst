#!/bin/sh
# Face tracking session (examples/face_tracking.rs): stand up, track faces,
# Ctrl-C to go to sleep. Options go through: --port, --model, --pitch-trim.
# The program registers the reachymini elements itself: keep /tmp/reachy_gst
# off GST_PLUGIN_PATH, and use a registry of its own.
D=/tmp/reachy_gst
export LD_LIBRARY_PATH=$D/lib GST_REGISTRY=$D/app-registry.bin
export ORT_SHIM_TARGET=/venvs/mini_daemon/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.27.0
unset GST_PLUGIN_PATH
# Each pipeline's graph once playing: <timestamp>-<goto|track|measure>.dot
export GST_DEBUG_DUMP_DOT_DIR=$D/dot
mkdir -p $GST_DEBUG_DUMP_DOT_DIR && rm -f $GST_DEBUG_DUMP_DOT_DIR/*.dot
gst-inspect-1.0 onnxinference >/dev/null 2>&1 || rm -f "$GST_REGISTRY"
exec $D/face_tracking "$@"

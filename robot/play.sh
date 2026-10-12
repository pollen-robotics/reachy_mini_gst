#!/bin/sh
# Plays a move on the robot with the reachymini plugin from /tmp/reachy_gst.
#   play.sh [move.json] [extra reachyminisink properties, e.g. release-duration=8000]
# Debug log of the sink (release trace included): /tmp/reachy_gst/release.log
export GST_PLUGIN_PATH=/tmp/reachy_gst GST_REGISTRY=/tmp/reachy_gst/registry.bin
export GST_DEBUG="${GST_DEBUG:-reachyminisink:5}" GST_DEBUG_FILE=/tmp/reachy_gst/release.log
MOVE=${1:-/tmp/reachy_gst/wake_up.json}
[ $# -gt 0 ] && shift
exec gst-launch-1.0 -e filesrc location="$MOVE" ! reachymoveparse ! reachyinterp ! reachyik \
  ! reachyminisink serial-port=/dev/ttyAMA3 "$@"

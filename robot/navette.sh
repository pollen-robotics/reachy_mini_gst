#!/bin/sh
# Navette's perception and navigation on the robot camera, with gst-launch:
# one 320x192 ISP stream feeding YuNet (10 fps) and the floor model +
# navfloormask + navscan + navigator + navcontrol (7.5 fps), no motors and no
# base (fakesink). The Python daemon must be stopped (it holds the camera).
# docs/NAVETTE.md.
#   navette.sh            the default (explore) behaviour, never STARTed: no command leaves navcontrol
#   navette.sh forward    the forward behaviour
# Needs in $D: libgstreachymini.so, yunet_gst_320x192.onnx, floor_gst_320x192.onnx,
# rays_320x192.bin, and the ORT shim in $D/lib (robot/ort-shim). Log: $D/navette.log
D=${D:-/tmp/reachy_nav}
export LD_LIBRARY_PATH=$D/lib:/usr/local/lib/aarch64-linux-gnu/
export LIBCAMERA_IPA_MODULE_PATH=/usr/local/lib/aarch64-linux-gnu/libcamera/ipa
export LIBCAMERA_IPA_CONFIG_PATH=/usr/local/share/libcamera/ipa
export GST_PLUGIN_PATH=$D GST_REGISTRY=$D/registry.bin
# The XNNPACK ONNX Runtime if deployed, else the Python daemon's.
if [ -f $D/lib/libonnxruntime.so.1.27.0 ]; then
  export ORT_SHIM_TARGET=$D/lib/libonnxruntime.so.1.27.0 ORT_SHIM_XNNPACK=1
else
  ORT_SHIM_TARGET=$(ls /venvs/mini_daemon/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so.1.* | head -1)
  export ORT_SHIM_TARGET
fi
export ORT_SHIM_THREADS=1
# A blacklist sticks until the plugin file changes: start from a fresh registry.
rm -f "$GST_REGISTRY"
export GST_DEBUG="${GST_DEBUG:-navfloormask:4,navscan:5,navigator:6,navcontrol:5}" GST_DEBUG_FILE=$D/navette.log
LEAKY="queue leaky=downstream max-size-buffers=1"
exec gst-launch-1.0 -e libcamerasrc name=cam \
  cam.src ! video/x-raw,width=1280,height=720,format=YUY2 ! queue ! fakesink \
  cam.src_0 ! video/x-raw,width=320,height=192,format=YUY2 ! tee name=t \
  t. ! $LEAKY ! videorate drop-only=true ! video/x-raw,framerate=10/1 ! v4l2convert ! video/x-raw,format=RGB \
     ! $LEAKY ! onnxinference model-file=$D/yunet_gst_320x192.onnx input-image-format=chw ! yunettensordec ! fakesink \
  t. ! $LEAKY ! videorate drop-only=true ! video/x-raw,framerate=15/2 ! v4l2convert ! video/x-raw,format=RGB \
     ! $LEAKY ! onnxinference model-file=$D/floor_gst_320x192.onnx input-image-format=chw \
     ! navfloormask ! navscan rays-file=$D/rays_320x192.bin ! navigator behaviour="${1:-explore}" \
     ! navcontrol ! fakesink

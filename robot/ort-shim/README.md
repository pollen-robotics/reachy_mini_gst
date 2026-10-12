# ONNX Runtime shim for `onnxinference` on the CM4

Debian trixie ships `onnxinference` in `gstreamer1.0-plugins-bad` (1.26.2),
linked to `libonnxruntime1.21`. On the Wireless's CM4 (Cortex-A72, ARMv8.0)
that library dies with SIGILL when loaded, so GStreamer blacklists
`libgstonnx.so`. The pip ONNX Runtime in the daemon's venv runs fine.

The plugin imports only `OrtGetApiBase` and
`OrtSessionOptionsAppendExecutionProvider_CPU` (symbol version `VERS_1.21`);
the rest goes through the OrtApi table, which newer ONNX Runtime still serves
for API 21. This stand-in `libonnxruntime.so.1.21` forwards both to the
library named by `ORT_SHIM_TARGET`.

```sh
aarch64-linux-gnu-gcc -O2 -shared -fPIC -Wl,-soname,libonnxruntime.so.1.21 \
  -Wl,--version-script=ort_shim.map -o libonnxruntime.so.1.21 ort_shim.c -ldl
```

On the robot, with the shim in `/tmp/reachy_gst/lib`:

```sh
export LD_LIBRARY_PATH=/tmp/reachy_gst/lib
export ORT_SHIM_TARGET=/venvs/mini_daemon/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.27.0
export GST_REGISTRY=/tmp/reachy_gst/registry.bin   # the default registry has the plugin blacklisted
```

The real fix is an ONNX Runtime built for ARMv8.0 in the OS image.

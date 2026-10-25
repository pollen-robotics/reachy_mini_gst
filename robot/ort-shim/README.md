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

It also caps ONNX Runtime's threads, which onnxinference 1.26 can't do:
the default pool (a thread per core, busy-waiting between runs) took all four
CM4 cores. The table handed to the plugin wraps session creation to use
`ORT_SHIM_THREADS` intra-op threads (default 1, like the daemon's
FaceDetector), one inter-op thread, and no spinning; `ORT_SHIM_THREADS=0`
keeps ONNX Runtime's defaults. `onnxruntime_c_api.h` is ONNX Runtime
v1.21.0's (MIT), the plugin's API version.

```sh
aarch64-linux-gnu-gcc -O2 -shared -fPIC -I. -Wl,-soname,libonnxruntime.so.1.21 \
  -Wl,--version-script=ort_shim.map -o libonnxruntime.so.1.21 ort_shim.c -ldl -lpthread
```

On the robot, with the shim in `/tmp/reachy_gst/lib`:

```sh
export LD_LIBRARY_PATH=/tmp/reachy_gst/lib
export ORT_SHIM_TARGET=/venvs/mini_daemon/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.27.0
export GST_REGISTRY=/tmp/reachy_gst/registry.bin   # the default registry has the plugin blacklisted
```

`ORT_SHIM_XNNPACK=<n>` puts the XNNPACK execution provider first, with `n`
threads (onnxinference only offers CPU and CUDA). It needs an ONNX Runtime
built with XNNPACK (`../ort-xnnpack`) as `ORT_SHIM_TARGET`; otherwise the
session logs why and stays on the CPU provider.

The real fix is an ONNX Runtime built for ARMv8.0 in the OS image.

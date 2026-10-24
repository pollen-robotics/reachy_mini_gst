# ONNX Runtime + XNNPACK for the CM4

`build.sh` cross-compiles ONNX Runtime (1.27.0, the version of the daemon's
pip one) for the Wireless's Cortex-A72: aarch64, ARMv8.0 baseline, Debian
trixie's glibc, with the XNNPACK execution provider compiled in. Use it as
`ORT_SHIM_TARGET` behind `../ort-shim` to compare YuNet on the CPU and XNNPACK
providers. Temporary: the lasting fix is this build in reachy_mini_os.

Built as a Hugging Face job (about 25 min on cpu-performance), uploaded to the
private `FabienDanieau/onnxruntime-cm4-xnnpack` model repo:

```sh
hf jobs run --detach --flavor cpu-performance --timeout 2h \
  --secrets HF_TOKEN -e HF_REPO=FabienDanieau/onnxruntime-cm4-xnnpack \
  debian:trixie bash -c "$(cat robot/ort-xnnpack/build.sh)"
```

Check the setup locally first (stops after cmake configure, a few minutes):

```sh
docker run --rm -e ORT_STEPS=--update -v "$PWD/robot/ort-xnnpack/build.sh:/build.sh:ro" debian:trixie bash /build.sh
```

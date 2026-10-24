#!/bin/bash
# ONNX Runtime with the XNNPACK execution provider, for the Wireless's CM4
# (Cortex-A72, ARMv8.0, Debian trixie). Cross-compiled on x86-64 trixie so it
# links against the robot's glibc; the same version as the pip ONNX Runtime
# the daemon uses, so the two compare like for like. Runs in an HF job
# (README.md), or any `debian:trixie` container.
#
#   ORT_VERSION   ONNX Runtime tag without the v (default 1.27.0)
#   ORT_STEPS     build.py steps (default "--update --build"; "--update" stops
#                 after cmake configure, to check the setup cheaply)
#   HF_REPO       model repo to upload to (skipped if unset), with HF_TOKEN
set -euxo pipefail

VER=${ORT_VERSION:-1.27.0}
STEPS=${ORT_STEPS:---update --build}
export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates git python3 python3-venv cmake ninja-build build-essential \
  gcc-aarch64-linux-gnu g++-aarch64-linux-gnu curl unzip file binutils-aarch64-linux-gnu

git clone --depth 1 --branch "v$VER" https://github.com/microsoft/onnxruntime /src
cd /src
git submodule update --init --depth 1 --recursive

# Cross builds need a host protoc of the version ONNX Runtime fetches.
PB=$(grep -E '^protobuf;' cmake/deps.txt | sed -E 's|.*/v([0-9.]+)\.zip.*|\1|')
curl -fsSL -o /tmp/protoc.zip \
  "https://github.com/protocolbuffers/protobuf/releases/download/v$PB/protoc-$PB-linux-x86_64.zip"
mkdir -p /protoc && unzip -q /tmp/protoc.zip -d /protoc

cat > /toolchain.cmake <<'EOF'
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)
set(CMAKE_FIND_ROOT_PATH /usr/aarch64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
# The CM4's baseline; MLAS and XNNPACK pick newer kernels at run time.
set(CMAKE_C_FLAGS_INIT "-march=armv8-a")
set(CMAKE_CXX_FLAGS_INIT "-march=armv8-a")
EOF

# shellcheck disable=SC2086
python3 tools/ci_build/build.py \
  --build_dir /build --config Release $STEPS --parallel \
  --build_shared_lib --use_xnnpack --skip_tests --allow_running_as_root \
  --compile_no_warning_as_error \
  --path_to_protoc_exe /protoc/bin/protoc \
  --cmake_extra_defines CMAKE_TOOLCHAIN_FILE=/toolchain.cmake onnxruntime_BUILD_UNIT_TESTS=OFF

case "$STEPS" in *--build*) ;; *) echo "configured only"; exit 0 ;; esac

OUT=/out
mkdir -p $OUT
cp -L /build/Release/libonnxruntime.so."$VER" $OUT/
cp -L /build/Release/libonnxruntime_providers_shared.so $OUT/ 2>/dev/null || true
file $OUT/*
aarch64-linux-gnu-readelf -d $OUT/libonnxruntime.so."$VER" | grep -E 'NEEDED|SONAME'
# The plugin's two imports, and XNNPACK compiled in.
aarch64-linux-gnu-nm -D --defined-only $OUT/libonnxruntime.so."$VER" | grep -E 'OrtGetApiBase|OrtSessionOptionsAppendExecutionProvider_CPU'
grep -c XnnpackExecutionProvider $OUT/libonnxruntime.so."$VER"
(cd $OUT && sha256sum ./* | tee SHA256SUMS)

if [ -n "${HF_REPO:-}" ]; then
  python3 -m venv /hf && /hf/bin/pip install -q huggingface_hub
  /hf/bin/hf upload "$HF_REPO" $OUT "onnxruntime-$VER-xnnpack-aarch64-armv8" \
    --repo-type model --private --commit-message "ONNX Runtime $VER + XNNPACK, aarch64 ARMv8.0, trixie"
fi

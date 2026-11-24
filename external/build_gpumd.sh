#!/bin/bash
# GPUMD (CUDA), whose dftd3 keyword adds D3(BJ) to a NEP potential. Usage: build_gpumd.sh SOURCE_DIR PREFIX CUDA_ARCH (e.g. 120). Set MAKE to choose the make binary (GNU make 4.2 at /usr/local/bin segfaulted on its makefile on one system, where /usr/bin/make worked). CUDA 13 needs C++17, so CFLAGS replaces the makefile's C++14 flags.
set -euo pipefail
src=$1; prefix=$2; arch=$3
cd "$src/src"
"${MAKE:-make}" clean >/dev/null 2>&1 || true
"${MAKE:-make}" -j 8 gpumd CFLAGS="-std=c++17 -O3 -arch=sm_$arch"
mkdir -p "$prefix/bin"
cp gpumd "$prefix/bin/gpumd"

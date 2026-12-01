#!/bin/bash
# LASP-D3 (CUDA, https://github.com/LipidL/LASP-D3). Builds the original 5-reference and the extended 7-reference variants. Benchmarked: 3.0.1 (ef0fa8f). Usage: build_lasp_d3.sh SOURCE_DIR PREFIX CUDA_ARCH (e.g. 120 for RTX 5090)
set -euo pipefail
src=$1; prefix=$2; arch=$3
for variant in original extended; do
    build="$prefix/build-$variant"
    flag=OFF; [ "$variant" = extended ] && flag=ON
    cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" -DUSE_EXTENDED_PARAMETERS=$flag -DCMAKE_Fortran_COMPILER=gfortran -DCMAKE_CUDA_COMPILER="$(command -v nvcc)"
    cmake --build "$build" -j 8 --target d3_shared
    mkdir -p "$prefix/$variant"
    find "$build" -name "libd3*.so" -exec cp {} "$prefix/$variant/" \;
done
ls -l "$prefix"/original "$prefix"/extended

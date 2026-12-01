#!/bin/bash
# Grimme's original dftd3 program (Fortran, CPU), from the loriab/dftd3 mirror of the reference code (https://github.com/loriab/dftd3). Benchmarked: commit 8e5463e. Usage: build_dftd3_original.sh SOURCE_DIR PREFIX
set -euo pipefail
src=$1; prefix=$2
mkdir -p "$prefix/bin"
cd "$src"
make clean >/dev/null 2>&1 || true
make FC=gfortran LINKER=gfortran FFLAGS="-O3 -ffree-line-length-none" LFLAGS="-O3"
cp dftd3 "$prefix/bin/dftd3"
"$prefix/bin/dftd3" 2>&1 | head -3 || true

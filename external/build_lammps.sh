#!/bin/bash
# LAMMPS with EXTRA-PAIR (pair_style dispersion/d3) as a shared library with its Python module, serial, CPU (https://github.com/lammps/lammps). Benchmarked: stable_30Sep2026_update1 (098ffde). Usage: build_lammps.sh SOURCE_DIR PREFIX
set -euo pipefail
src=$1; prefix=$2
cmake -S "$src/cmake" -B "$prefix/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=on -DLAMMPS_EXCEPTIONS=on -DBUILD_MPI=off -DBUILD_OMP=on -DPKG_EXTRA-PAIR=on -DPKG_PYTHON=on -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$prefix/build" -j 8
cmake --install "$prefix/build"
mkdir -p "$prefix/python"
cp -r "$src/python/lammps" "$prefix/python/"
cp "$prefix/build/liblammps.so"* "$prefix/python/lammps/"

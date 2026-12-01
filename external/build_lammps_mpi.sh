#!/bin/bash
# LAMMPS with MPI and the EXTRA-PAIR package (pair_style dispersion/d3) as the program lmp_mpi, for the lammps-mpi entry. Benchmarked: stable_30Sep2026_update1 (098ffde), built with g++ and Intel MPI 2021.6. Usage: build_lammps_mpi.sh SOURCE_DIR PREFIX [MPI_ENVIRONMENT_SCRIPT]; the optional script (for example oneAPI's setvars.sh) is sourced first so mpicxx is on PATH. The config's "lammps-mpi" block then names PREFIX/bin/lmp_mpi as "executable" and the same script as "environment_script".
if [ -n "${3:-}" ]; then source "$3" > /dev/null; fi
set -euo pipefail
src=$1; prefix=$2
cmake -S "$src/cmake" -B "$prefix/build" -D BUILD_MPI=on -D BUILD_OMP=off -D PKG_EXTRA-PAIR=on -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_COMPILER=g++ -D MPI_CXX_COMPILER=mpicxx -D CMAKE_INSTALL_PREFIX="$prefix" -D LAMMPS_MACHINE=mpi
cmake --build "$prefix/build" -j 8
cmake --install "$prefix/build"

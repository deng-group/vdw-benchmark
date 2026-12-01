#!/bin/bash
# Builds every compiled implementation into PREFIX/<name> from sources in SRC. Compile on a machine with the C/C++ headers and nvcc (a GPU is not needed; nvcc, gcc, g++, gfortran and cmake >= 3.25 on PATH); CUDA_ARCH is the compute capability of the card that will run the benchmark. Usage: build_all.sh SRC PREFIX CUDA_ARCH, with MPI_ENVIRONMENT_SCRIPT set to a script that puts mpicxx on PATH if it is not already there. SRC holds one checkout per code at the version its build script names
set -uo pipefail
src=$1; prefix=$2; arch=$3
here=$(cd "$(dirname "$0")" && pwd)
"$here/build_dftd3_original.sh" "$src/dftd3-original" "$prefix/dftd3-original" > "$prefix/build-dftd3-original.log" 2>&1; echo "dftd3-original exit $?"
"$here/build_lasp_d3.sh" "$src/lasp-d3" "$prefix/lasp-d3" "$arch" > "$prefix/build-lasp-d3.log" 2>&1; echo "lasp-d3 exit $?"
"$here/build_gpumd.sh" "$src/gpumd" "$prefix/gpumd" "$arch" > "$prefix/build-gpumd.log" 2>&1; echo "gpumd exit $?"
"$here/build_simple_dftd3_openmp.sh" "$src/simple-dftd3" "$prefix/simple-dftd3-openmp" "$(python3 -c 'import dftd3, os; print(os.path.dirname(dftd3.__file__))')" > "$prefix/build-simple-dftd3-openmp.log" 2>&1; echo "simple-dftd3-openmp exit $?"
"$here/build_lammps.sh" "$src/lammps" "$prefix/lammps" > "$prefix/build-lammps.log" 2>&1; echo "lammps exit $?"
"$here/build_lammps_mpi.sh" "$src/lammps" "$prefix/lammps-mpi" "${MPI_ENVIRONMENT_SCRIPT:-}" > "$prefix/build-lammps-mpi.log" 2>&1; echo "lammps-mpi exit $?"

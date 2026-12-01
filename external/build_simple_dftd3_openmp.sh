#!/bin/bash
# simple-dftd3 with OpenMP (the PyPI wheel of dftd3 1.7.0 is serial), with its Python package rebuilt against the OpenMP library through CFFI. Usage: build_simple_dftd3_openmp.sh SOURCE_DIR PREFIX SITE_PACKAGES_DFTD3
# SOURCE_DIR is a checkout of github.com/dftd3/simple-dftd3 at v1.7.0 (84cb7cd); SITE_PACKAGES_DFTD3 is the installed dftd3 Python package (its pure-Python files are reused). The result is PREFIX/python, to be put on PYTHONPATH.
set -euo pipefail
src=$1; prefix=$2; package=$3
cmake -S "$src" -B "$prefix/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DSDFTD3_WITH_OpenMP=ON -DSDFTD3_WITH_API=ON -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_Fortran_COMPILER=gfortran
cmake --build "$prefix/build" -j 8
cmake --install "$prefix/build"
lib=$(dirname "$(find "$prefix" -name 'libs-dftd3.so' | head -1)")
mkdir -p "$prefix/python"
rm -rf "$prefix/python/dftd3"
cp -r "$package" "$prefix/python/dftd3"
rm -rf "$prefix/python/dftd3/__pycache__" "$prefix/python/dftd3"/_libdftd3*
cd "$prefix/python"
gcc -E -P -DDFTD3_API_ENTRY= -DDFTD3_API_CALL= $(for v in 0 1 2 3 4 5 6 7; do printf -- '-DDFTD3_API_SUFFIX__V_1_%s= ' $v; done) -I"$prefix/include" "$prefix/include/dftd3.h" -o dftd3_preprocessed.h
CC=gcc LDSHARED="gcc -shared" python3 - "$prefix/include" "$lib" <<'PY'
import sys
import cffi
include, lib = sys.argv[1], sys.argv[2]
ffi = cffi.FFI()
ffi.cdef(open("dftd3_preprocessed.h").read())
ffi.set_source("dftd3._libdftd3", '#include "dftd3.h"', libraries=["s-dftd3"], include_dirs=[include], library_dirs=[lib], extra_link_args=[f"-Wl,-rpath,{lib}"])
print(ffi.compile(verbose=False))
PY
ldd "$lib/libs-dftd3.so" | grep -q gomp && echo "OpenMP linked"

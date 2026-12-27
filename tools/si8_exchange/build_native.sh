#!/bin/bash
# Standalone synthetic driver only. Use an empty build directory.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
src="$root/runtime/sources/solver/src"
bench="$root/tools/si8_exchange"
checker="${CHECKER:?workspace prohibition checker required}"
fftw="${FFTW_ROOT:?FFTW prefix required}"
blas="${BLAS_ROOT:?OpenBLAS prefix required}"
mkdir "$1"
cd "$1"
python3 "$checker" --source-root "$src"
python3 "$checker" --source-root "$bench"
echo '#define USE_MPI 1' > config.h
flags=(-cpp -I. -I"$fftw/include" -O3 -c)
mpifort "${flags[@]}" "$src/misc/nvtx_wrapper.f90"
mpifort "${flags[@]}" -fallow-argument-mismatch "$src/parallel/communication.f90"
mpifort "${flags[@]}" "$src"/xc/{rsh_parameters,exx_collinear_fft,exx_k_backend,exx_blas_threads,exx_k_exchange,exx_symmetry,exx_k_orbits,exx_ace,exx_fft_consensus}.f90
mpifort "${flags[@]}" "$bench/native_compare.f90"
cc -c "$bench/peak.c"
python3 "$checker" --object-tree "$PWD"
mpifort ./*.o -L"$fftw/lib" -lfftw3 -L"$blas/lib" -lopenblas -o compare

shasum -a 256 compare > checksum

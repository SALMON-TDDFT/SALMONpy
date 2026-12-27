#!/bin/bash
# From repository root, use a fresh scratch tree with an audited HSE MPI
# CMake Unix Makefiles build in $1/prod (mpifort, gfortran, no LTO).
# Pass the workspace check_forbidden_eigensolvers.py as argument 2.
set -eu
d=$1
checker=$2
src=$PWD/runtime/sources/solver
test -f "$d/prod/src/CMakeFiles/salmon.dir/link.txt"
test "$(sysctl -n hw.physicalcpu)" -ge 16
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$PWD/tools/si8_exchange" python3 -c 'from native_fixture import prepare,Path;import sys;prepare(Path(sys.argv[1]),12,4,True,diagonal=True)' "$d/input"
python3 tools/check_source_portability.py
python3 "$checker" --source-root "$src/src"
python3 "$checker" --source-root "$PWD/tools/si8_exchange"
b=$(mktemp -d "$d"/prod/bench.XXXXXX)
mpifort -J"$b" -O2 -c tools/si8_exchange/learned_payload.f90 -o "$b"/payload.o
mpifort -I"$b" -fopenmp -O2 -g -fcheck=all -I"$d/prod" -c tools/si8_exchange/learned_compare.f90 -o "$b"/test.o
cc -c tools/si8_exchange/peak.c -o "$b"/peak.o
python3 "$checker" --object-tree "$d/prod"
cd "$d/prod/src"
python3 - "$b" <<'PY'
import subprocess,shlex,sys
a=shlex.split(open("CMakeFiles/salmon.dir/link.txt").read())
i=a.index('CMakeFiles/salmon.dir/main.f90.o')
a[i:i+1]=[sys.argv[1]+'/test.o',sys.argv[1]+'/peak.o',sys.argv[1]+'/payload.o']
a[a.index('-o')+1]=sys.argv[1]+'/learned'
subprocess.run(a,check=True)
PY
shasum -a 256 "$b"/learned >"$d"/sha
echo "$b" >"$d"/latest
cd "$b"
cp "$d"/input/{in.bin,diamond.dat} .
for m in auto crystal_pair; do
  shasum -a 256 -c "$d/sha"
  mpirun -np 16 "$b/learned" "$m" 96 >"$m.log" 2>&1
  tail -2 "$m.log"
done
test "$(grep -c EXX_FFT_ORBITS auto.log)" = 167

#!/usr/bin/env bash
# Run from repository root. Pass a new results parent and the workspace checker.
set -eu
checker=${2:-"$PWD/tools/check_forbidden_eigensolvers.py"}
case "$checker" in /*) ;; *) checker="$PWD/$checker" ;; esac
python3 tools/check_source_portability.py --root .
src=$PWD/runtime/sources/solver/src
python3 "$checker" --source-root "$src"
out=$(mktemp -d "${1:?results directory}/checked16.XXXXXX")
out=$(cd "$out" && pwd)
echo "$out"
build=$(mktemp -d "${TMPDIR:-/tmp}"/checked16.XXXXXX)
mkdir "$build/src"
cp tools/check_ace_sketch_mpi.f90 "$src/misc/nvtx_wrapper.f90" "$src"/xc/{exx_ace,exx_blas_threads,exx_factor_history,exx_sparse_orbitals,exx_distributed_metric,exx_orbitals}.f90 "$build/src/"
cd "$build/src"
touch config.h
# Expose the private diagnostic only in this synthetic fault-injection build.
sed 's/public :: orbital_layout,/public :: packed_sketch,orbital_layout,/' "$src/xc/exx_orbitals.f90" > exx_orbitals.f90
sed -e '/integer, private, save :: hse_attempt/a\
  integer,public :: probe_calls=0
' -e "/^    call nvtxStartRange('comm_summation_array2d_dcomplex'/i\\
    probe_calls=probe_calls+1
" "$src/parallel/communication.f90" > communication.f90
python3 "$checker" --source-root "$build/src"
for mode in debug release; do
mkdir "$build/$mode"
cd "$build/$mode"
flags=(-O3 -ffp-contract=off -fno-fast-math)
if test "$mode" = debug;then flags=(-O0 -fcheck=all);fi
mpifort -fallow-argument-mismatch -cpp -DUSE_MPI -DUSE_SCALAPACK -ffree-line-length-none "${flags[@]}" -c ../src/{nvtx_wrapper,communication,exx_ace,exx_blas_threads,exx_factor_history,exx_sparse_orbitals,exx_distributed_metric,exx_orbitals,check_ace_sketch_mpi}.f90 2>"$out/$mode.compiler" || { tail -20 "$out/$mode.compiler";exit 1; }
python3 "$checker" --object-tree "$PWD"
mpifort *.o -lscalapack -lopenblas -o check
shasum -a 256 check > "$out/$mode.sha256"
mpirun --timeout 55 --bind-to none -np 16 ./check > "$out/$mode.log" 2>&1 || { head -15 "$out/$mode.log";exit 1; }
python3 - "$out/$mode.log" <<'PY'
import sys
from pathlib import Path
lines = Path(sys.argv[1]).read_text(encoding='utf-8').splitlines()
packed = [(float(s.split()[4]),float(s.split()[6])) for s in lines if 'Packed ACE sketch' in s]
oracle = [tuple(map(float,s.split()[1:])) for s in lines if s.strip().startswith('oracle')]
assert len(packed)==4 and len(oracle)==2, (packed,oracle)
for actual,expected in zip(packed,oracle):
    assert all(abs(x-y)<1e-12 for x,y in zip(actual,expected)), (actual,expected)
assert packed[2][1]>1e-3 and packed[3][0]>0 and packed[3][1]<1e-12
print('packed',packed)
rows = [s.split() for s in lines if s.startswith('ACE sketch')]
pairs = [(float(s[3]), float(s[5])) for s in rows]
assert len(pairs)==6, pairs
assert pairs.count((0.,0.))==2, pairs
assert sum(a>0 and b==0 for a,b in pairs)==3, pairs
assert sum(a>0 and b>0 for a,b in pairs)==1, pairs
print(pairs)
PY
shasum -a 256 -c "$out/$mode.sha256"
mpirun --timeout 55 --bind-to none -np 16 ./check frequency > "$out/$mode-frequency.log" 2>&1 || {
    tail -20 "$out/$mode-frequency.log"
    exit 1
}
python3 - "$out/$mode-frequency.log" <<'PY'
from pathlib import Path
import sys
rows = [s for s in Path(sys.argv[1]).read_text(encoding='utf-8').splitlines() if 'ACE spectrum' in s]
expected = [f'ACE spectrum attempt={n} rank=0 status=0 evaluated=9 near=5 near_rejected=3 unavailable=0'
            for n in (11, 21, 31)]
expected.append('ACE spectrum attempt=41 rank=0 status=1 evaluated=1 near=1 near_rejected=1 unavailable=3')
expected.append('ACE spectrum attempt=42 rank=0 status=1 evaluated=2 near=1 near_rejected=1 unavailable=0')
if rows != expected:
    raise ValueError(rows)
print(*rows, sep='\n')
PY
shasum -a 256 -c "$out/$mode.sha256"
if mpirun --timeout 55 --bind-to none -np 16 ./check reject > "$out/$mode-reject.log" 2>&1; then
    echo 'expected performance rejection' >&2
    exit 1
fi
grep -aq 'stage=metric spectrum status=1' "$out/$mode-reject.log"
if grep -aq 'ACE spectrum attempt=' "$out/$mode-reject.log"; then exit 1; fi
done

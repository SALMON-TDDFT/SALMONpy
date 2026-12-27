#!/usr/bin/env bash
# Synthetic only. Run from the repository root with GNU Fortran and Open MPI.
# The optional third argument supplies the pinned baseline from a full Git checkout.
set -eu
checker=${2:-"$PWD/tools/check_forbidden_eigensolvers.py"}
case "$checker" in /*) ;; *) checker="$PWD/$checker" ;; esac
python3 tools/check_source_portability.py --root .
python3 "$checker" --source-root runtime/sources/solver/src
out=$(mktemp -d "${1:?results directory}/ace-roundoff16.XXXXXX")
out=$(cd "$out" && pwd)
echo "$out"
build=$(mktemp -d "${TMPDIR:-/tmp}"/ace-roundoff16.XXXXXX)
mkdir "$build/src"
for test in apply roundoff gate; do
    python3 -B "tools/prepare_ace_${test}_mpi.py" "${3:-$PWD}" > "$build/src/$test.F90"
done
python3 "$checker" --source-root "$build/src"
cp "$build/src/"*.F90 "$out/"
for mode in debug release scalar; do
    flags=(-O3 -fno-fast-math -ffp-contract=off)
    case "$mode" in
        debug) flags=(-O0 -fcheck=all) ;;
        scalar) flags+=(-fno-tree-vectorize) ;;
    esac
    mkdir "$build/$mode"
    cd "$build/$mode"
    for test in apply roundoff gate; do
        if [[ $mode == scalar && $test != roundoff ]]; then continue; fi
        mpifort -cpp -DUSE_MPI "${flags[@]}" -c "../src/$test.F90"
    done
    python3 "$checker" --object-tree "$PWD"
    for obj in *.o; do
        test=${obj%.o}
        if [[ $test == gate ]]; then
            mpifort "$obj" -lscalapack -o "$test"
        else
            mpifort "$obj" -o "$test"
        fi
        digest="$out/$mode-$test.sha256"
        shasum -a 256 "$test" > "$digest"
        mpirun --timeout 60 --bind-to none -np 16 "./$test" > "$out/$mode-$test.log"
        if [[ $test == roundoff || $test == apply ]]; then
            extra=spectrum
            if [[ $test == apply ]]; then extra=replay; fi
            shasum -a 256 -c "$digest"
            mpirun --timeout 60 --bind-to none -np 16 "./$test" "$extra" > "$out/$mode-$extra.log"
        fi
    done
done
python3 - "$out" <<'PY'
from pathlib import Path
import math
import sys

out = Path(sys.argv[1])
def rows(mode, test, count):
    lines = (out / f'{mode}-{test}.log').read_text(encoding='utf-8').splitlines()
    if len(lines) != count+1:
        raise ValueError((mode, test, len(lines)))
    if test in ('apply', 'replay'):
        if not lines.pop().strip().startswith('PASS'):
            raise ValueError('missing application verdict')
        return [line.split() for line in lines]
    data = [list(map(float, line.split())) for line in lines[1:]]
    if not all(math.isfinite(v) for row in data for v in row):
        raise ValueError('nonfinite diagnostic')
    return data

for mode in ('debug', 'release', 'scalar'):
    if mode != 'scalar':
        calls = rows(mode, 'apply', 192)
        if calls != rows(mode, 'replay', 192) or sum(row[5]=='T' for row in calls) != 60:
            raise ValueError('unexpected dispatch')
        gate = rows(mode, 'gate', 39)
        print(mode, 'accepted', sum(row[3]==16 for row in gate))
    history = rows(mode, 'roundoff', 49)
    spectrum = rows(mode, 'spectrum', 384)
    weak = [row for row in spectrum if row[0]<=5 and row[3]>0]
    print(mode, 'peak gap', max(row[-1] for row in history),
          'weak cases with error above signal (old, new)',
          [sum(row[k]>row[3] for row in weak) for k in (4, 5)])
PY

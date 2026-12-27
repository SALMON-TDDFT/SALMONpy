#!/usr/bin/env bash
# Run from the checkout root with GNU Fortran, Open MPI and ScaLAPACK.
set -euo pipefail
py=$(command -v "${2:-python3}")
checker=${3:-"$PWD/tools/check_forbidden_eigensolvers.py"}
out=$(mktemp -d "${1:?existing results directory}/ace-probes.XXXXXX")
out=$(cd "$out" && pwd)
echo "$out"
build=$(mktemp -d "${TMPDIR:-/tmp}"/ace-probes.XXXXXX)
mkdir "$build/src"
python3 "$checker" --source-root runtime/sources/solver/src
tests=(metric drift boundary cost)
for name in "${tests[@]}"; do
    "$py" -B "tools/prepare_ace_${name}_mpi.py" > "$build/src/$name.F90"
done
python3 "$checker" --source-root "$build/src"
cp "$build/src/"*.F90 "$out/"
for name in "${tests[@]}"; do
    mkdir "$build/$name"
    (cd "$build/$name" && mpifort -cpp -DUSE_MPI -O2 -fno-fast-math -ffp-contract=off -fcheck=bounds -c "../src/$name.F90")
done
python3 "$checker" --object-tree "$build"
mpi=(mpirun --timeout 300 --bind-to none -np 16)
"${mpi[@]}" "$py" -B -m mpi4py tools/check_ace_diagnostics_mpi.py > "$out/diagnostics.csv"
cd "$build"
for name in "${tests[@]}"; do
    libs=()
    case "$name" in
        boundary|drift) libs=(-lscalapack) ;;
    esac
    if [[ "$name" == drift ]]; then
        if [[ $(uname) == Darwin ]]; then libs+=(-framework Accelerate); else libs+=(-llapack); fi
    fi
    mpifort "$name/$name.o" ${libs[@]+"${libs[@]}"} -o "$name/probe"
    shasum -a 256 "$name/probe" >> "$out/probes.sha256"
    "${mpi[@]}" "./$name/probe" > "$out/$name.log"
    wc -l "$out/$name.log"
done
"$py" -B - "$out" <<'PY'
from pathlib import Path
import sys

out = Path(sys.argv[1])
def rows(name, count):
    lines = (out / name).read_text().splitlines()
    if len(lines) != count:
        raise ValueError((name, len(lines), count))
    return [line.split() for line in lines]

rows("diagnostics.csv", 101)
if rows("metric.log", 46)[-1] != ["PASS", "all", "panels"]:
    raise ValueError("missing panel verdict")
drift = rows("drift.log", 408)
if sum(r[0] == "TRD" for r in drift) != 256:
    raise ValueError("incomplete tridiagonal comparison")
boundary = rows("boundary.log", 641)[1:]
for index in (7, 8, 9):
    misses = sum(r[6] != r[index] for r in boundary)
    print(("raw", "ray", "shifted")[index-7], "disagreements", misses)
if misses:
    raise ValueError("shifted decision differs from analytic reference")
cost = rows("cost.log", 43)[1:]
if len({tuple(r[:4]) for r in cost}) != 42 or any(len(r) != 16 for r in cost):
    raise ValueError("invalid reconstruction sweep")
PY

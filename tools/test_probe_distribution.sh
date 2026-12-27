#!/bin/sh
# Run from the repository root. Only mock communication is linked.
set -e
out=$(mktemp -d "${TMPDIR:-/tmp}"/obs-shard.XXXXXXXX)
echo "$out"
src=runtime/sources/solver/src
python3 -B tools/check_forbidden_eigensolvers.py --source-root "$src"
python3 -B tools/check_forbidden_eigensolvers.py --source-root tests/native
sed -n '/^module salmonpy_point_shards$/,/^end module salmonpy_point_shards$/p' "$src/maxwell/fdtd_eh.f90" > "$out/shard.f90"
python3 -B - "$out" <<'PY'
from pathlib import Path
import sys
src=Path("runtime/sources/solver/src/maxwell/fdtd_eh.f90").read_text()
start=src.index("  subroutine distribute_probes(")
end=src.index("  end subroutine",start)+len("  end subroutine")
test=Path("tests/native/test_probe_distribution.f90").read_text()
(Path(sys.argv[1])/"distribution.f90").write_text(test.replace("! INSERT_DISTRIBUTE_PROBES",src[start:end]))
start=src.index("  subroutine finish_probe_output(")
end=src.index("  end subroutine",start)+len("  end subroutine")
test=Path("tests/native/test_point_shards.f90").read_text()
(Path(sys.argv[1])/"test.f90").write_text(test.replace("! INSERT_FINISH_PROBE_OUTPUT",src[start:end]))
PY
python3 -B tools/check_forbidden_eigensolvers.py --source-root "$out"
gfortran -cpp -fcheck=all -J"$out" -I"$out" -c "$src/io/salmon_global.f90" -o "$out/global.o"
gfortran -std=f2008 -Wall -fcheck=all -J"$out" -I"$out" -c "$out/shard.f90" -o "$out/shard.o"
gfortran -std=f2008 -Wall -fcheck=all -J"$out" -I"$out" -c "$out/test.f90" -o "$out/test.o"
gfortran -std=f2008 -fcheck=all -J"$out" -I"$out" -c "$out/distribution.f90" -o "$out/dist.o"
mkdir "$out/threaded"
gfortran -std=f2008 -fopenmp -fcheck=all -J"$out/threaded" -c "$out/shard.f90" -o "$out/threaded/shard_omp.o"
python3 -B tools/check_forbidden_eigensolvers.py --object-tree "$out"
gfortran "$out/shard.o" "$out/test.o" -o "$out/test"
gfortran "$out/global.o" "$out/shard.o" "$out/dist.o" -o "$out/dist"
gfortran -fopenmp "$out/threaded/shard_omp.o" "$out/test.o" -o "$out/threaded/test"
cd "$out"
./dist
# A directory at the publication path forces rename to fail.
mkdir bad9.data
./test
cmp check64.data skew64.data
wc -l obs_group*
(cd threaded && mkdir bad9.data && OMP_NUM_THREADS=4 ./test)
for name in below threshold tail batch; do
  cmp "$name.data.partial" "threaded/$name.data.partial"
done
cmp obs_group_0_rt.data threaded/obs_group_0_rt.data
echo "serial and threaded probe bytes PASS"

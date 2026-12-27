#!/usr/bin/env bash
# From the source root, pass an existing results parent. Only synthetic U and W.
set -eu
repo=$PWD
src=$repo/runtime/sources/solver/src
checker=$repo/tools/check_forbidden_eigensolvers.py
out=$(mktemp -d "${1:?results parent}/gamma16.XXXXXX")
out=$(cd "$out" && pwd)
echo "$out"
build=$(mktemp -d "${TMPDIR:-/tmp}"/gamma16.XXXXXX)
python3 -B tools/check_source_portability.py
python3 -B "$checker" --source-root "$src"
python3 -B "$checker" --source-root "$repo/salmonpy/native_adapters"
mkdir "$build/src"
cp "$repo/salmonpy/native_adapters/hse_checkpoint.f90" "$src"/xc/{rsh_parameters,exx_collinear_fft,exx_k_backend,exx_k_exchange,exx_symmetry}.f90 "$build/src/"
cp "$src/misc/nvtx_wrapper.f90" "$src/parallel/communication.f90" "$src"/xc/{exx_ace,exx_blas_threads,exx_factor_history,exx_sparse_orbitals,exx_distributed_metric,exx_orbitals}.f90 "$build/src/"
python3 -B - "$build/src/check.f90" <<'PY'
from pathlib import Path
import sys
# Keep the real kernel and numerical state. Unused spatial/isolated owners are inert.
sys.path.insert(0, 'tools')
from prepare_ace_abi import type_module
state = type_module(Path.cwd(), 'exx_rt_state', 's_exx_rt_state', """
 use exx_k_exchange
 use exx_symmetry
 use exx_ace
 use exx_factor_history
 use inert_resources""")
Path(sys.argv[1]).with_name('state.f90').write_text("""module inert_resources
 implicit none
 type spatial_exx_state
 end type
 type isolated_pair_team
 end type
 type taylor_plan
 end type
end module
""" + state, encoding='utf-8')
s = Path('salmonpy/native_adapters/hse_checkpoint.f90').read_text(encoding='utf-8')
t = Path('tests/runtime/gamma_ace_mpi.f90.in').read_text(encoding='utf-8')
for marker, kind, name in [('!IO_ACE','subroutine','io_ace'), ('!VALID_PACKED','function','hse_valid_packed_ace')]:
    start = s.index(('logical ' if kind == 'function' else '') + kind + ' ' + name + '(')
    end = s.index('end ' + kind, start) + len('end ' + kind)
    t = t.replace(marker, s[start:end])
native = Path('runtime/sources/solver/src/xc/exx_native.f90').read_text(encoding='utf-8')
start = native.index('  subroutine gamma_orbital_refresh(')
end = native.index('  end subroutine gamma_orbital_refresh', start)
t = t.replace('!GAMMA_REFRESH', native[start:end]+'  end subroutine gamma_orbital_refresh')
Path(sys.argv[1]).write_text(t, encoding='utf-8')
PY
touch "$build/src/config.h"
python3 -B "$checker" --source-root "$build/src"
for mode in debug release; do
 mkdir "$build/$mode"
 cd "$build/$mode"
 flags=(-O3 -ffp-contract=off -fno-fast-math)
 if test "$mode" = debug; then flags=(-O0 -fcheck=all); fi
 mpifort -fallow-argument-mismatch -cpp -DUSE_MPI -DUSE_SCALAPACK -ffree-line-length-none "${flags[@]}" -c ../src/{nvtx_wrapper,communication,exx_ace,exx_blas_threads,exx_factor_history,exx_sparse_orbitals,exx_distributed_metric,exx_orbitals,rsh_parameters,exx_collinear_fft,exx_k_backend,exx_k_exchange,exx_symmetry,state,hse_checkpoint,check}.f90 2>"$out/$mode.compiler" || { tail -15 "$out/$mode.compiler";exit 1; }
 python3 -B "$checker" --object-tree "$PWD"
 mpifort *.o -lscalapack -lfftw3 -lopenblas -o check
 shasum -a 256 check > "$out/$mode.sha256"
 mpirun --timeout 60 --bind-to none -np 16 ./check > "$out/$mode.log" 2>&1 || { head -15 "$out/$mode.log";exit 1; }
 grep PASS "$out/$mode.log"
done

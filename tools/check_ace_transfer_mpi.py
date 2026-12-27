"""python3 -B tools/check_ace_transfer_mpi.py NEW_DIRECTORY

Compile dense and packed checkpoint transfer functions and a synthetic MPI driver.
Only synthetic owners receive candidates. No solver initialization.
"""
import hashlib
from pathlib import Path
import subprocess
import sys

from prepare_ace_abi import generate


def driver(repo):
    native = repo/'salmonpy/native_adapters'
    hse = (native/'hse_checkpoint.f90').read_text(encoding='utf-8')
    ctx = (native/'tddft_context.f90').read_text(encoding='utf-8')

    def routine(text, name):
        marker = 'subroutine ' + name + '('
        if text.count(marker) != 1:
            raise ValueError(name)
        start = text.index(marker)
        return text[start:text.index('end subroutine', start)] + 'end subroutine\n'

    modules = generate(repo).split('! Mock owner', 1)[0]
    # The numerical installer never touches FFT plans.
    modules = modules.replace(' type spatial_exx_state', ' type taylor_plan\n end type\n type spatial_exx_state')
    marker = 'public :: numeric_payload,hse_checkpoint_install,hse_merge_r_payload'
    first = ctx.index('  if(stage==4)then\n   if(allocated(ctx%pending))')
    discard = ctx[first:ctx.index('\n  endif', first)+8]
    modules = modules.replace(marker, marker + ',hse_merge_o_payload,hse_merge_k_payload')
    modules = modules.replace(marker, marker + ',hse_merge_packed_columns')
    start = hse.index('logical function hse_valid_packed_ace(')
    extra = routine(hse, 'hse_merge_packed_columns')
    extra += hse[start:hse.index('end function', start)] + 'end function\n'
    extra += routine(hse, 'hse_merge_star_cache')
    for mode in ('o', 'k'):
        for item in ('payload', 'array', 'ace', 'history'):
            extra += routine(hse, f'hse_merge_{mode}_{item}')
    end = 'end module\nmodule fixture_coverage'
    if modules.count(end) != 1 or not modules.rstrip().endswith('end module'):
        raise ValueError('unexpected ACE fixture module boundary')
    modules = modules.replace(end, extra + end)
    template = (repo/'tests/runtime/ace_transfer_mpi.f90.in').read_text(encoding='utf-8')
    packed = (repo/'tests/runtime/packed_ace_transfer_mpi.f90.in').read_text(encoding='utf-8')
    native_source = (repo/'runtime/sources/solver/src/xc/exx_native.f90').read_text(encoding='utf-8')
    adapter = (native/'fast_hse_mpi.f90').read_text(encoding='utf-8')
    for text, symbol in ((native_source, 'gamma'), (adapter, 'orbital')):
        start = text.index('integer(c_int) function sp_fast_hse_' + symbol + '_ace_protocol()')
        packed += text[start:text.index('end function', start)] + 'end function\n'
    start = ctx.index(' if(nproc_ob>1.and.all(num_kgrid==1))then')
    packed = packed.replace('!RT_ADMISSION', ctx[start:ctx.index(' if(nproc_size_global>1)then', start)].rstrip())
    owner = native_source.index('logical function native_owner_supported(')
    start = native_source.index('    orbital_gs=.false.', owner)
    stop = native_source.index('    if(.not.ok)return', start)
    packed = packed.replace('!OWNER_PROFILE', native_source[start:stop].replace('#ifdef USE_MPI', '').replace('#endif', '').rstrip())
    call = ctx.index('   call hse_merge_o_payload(')
    stop = ctx.index('   call rt_merge_o_orbital(', call)
    template = template.replace('!PACKED_TRIALS', packed.replace('!ORBITAL_CALL', ctx[call:stop].rstrip()))
    owner_check, = (line for line in ctx.splitlines() if 'header(29)/=donor_layout(1)' in line)
    template = template.replace('!OWNER_CHECK', owner_check)
    template = template.replace("!DISCARD", discard)
    return modules + template.replace('!AGREEMENT', routine(ctx, 'checkpoint_collective_status'))


def main():
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    src, obj = root/'src', root/'obj'
    src.mkdir()
    obj.mkdir()

    def run(*args):
        subprocess.run(args, cwd=root, check=True)

    checker = repo/'tools/check_forbidden_eigensolvers.py'
    for tree in (repo/'runtime/sources/solver/src', repo/'salmonpy/native_adapters'):
        run(sys.executable, '-B', checker, '--source-root', tree)
    source = src/'ace.f90'
    fixture, program = driver(repo).split('program check_ace\n')
    source.write_text(fixture, encoding='utf-8')
    main_src = src/'main.f90'
    main_src.write_text('program check_ace\n'+program, encoding='utf-8')
    run(sys.executable, '-B', checker, '--source-root', src)
    run('mpifort', '-O2', '-fcheck=all', '-J', obj, '-fPIC', '-c', source, '-o', obj/'ace.o')
    run('mpifort', '-O2', '-fcheck=all', '-J', obj, '-c', main_src, '-o', obj/'main.o')
    run(sys.executable, '-B', checker, '--object-tree', obj)
    exe = root/'transfer'
    run('mpifort', obj/'ace.o', obj/'main.o', '-o', exe)
    lib = root/'fixture.so'
    run('mpifort', '-dynamiclib' if sys.platform == 'darwin' else '-shared', obj/'ace.o', '-o', lib)
    print('fixture SHA256', hashlib.sha256(lib.read_bytes()).hexdigest(), flush=True)
    print('SHA256', hashlib.sha256(exe.read_bytes()).hexdigest(), flush=True)
    run('mpirun', '--timeout', '90', '-np', '16', exe)
    run('mpirun', '--timeout', '90', '-np', '16', sys.executable, '-B', '-m', 'mpi4py',
        repo/'tools/check_ace_publication_mpi.py', lib)


if __name__ == '__main__':
    main()

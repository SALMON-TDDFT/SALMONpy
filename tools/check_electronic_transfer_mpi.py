"""Run with python3 -B tools/check_electronic_transfer_mpi.py NEW_DIRECTORY.

Build just the production transfer routines with synthetic types and data.
No solver initialization, state deserialization or candidate application.
"""
from pathlib import Path
import hashlib
import subprocess
import sys

repo = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(repo))
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    src = root/'src'
    obj = root/'obj'
    src.mkdir()
    obj.mkdir()
    solver = repo/'runtime/sources/solver/src'
    checker = repo/'tools/check_forbidden_eigensolvers.py'

    def run(*args):
        subprocess.run(args, cwd=root, check=True)

    run(sys.executable, '-B', checker, '--source-root', solver)
    text = (solver/'rt/electronic_repartition.inc').read_text(encoding='utf-8')
    types = (repo/'tools/test_checkpoint_tile_transfer.py').read_text(encoding='utf-8')
    types = types[types.index('module tile_fixture'):types.index(' contains')]
    # Compile the same donor selection and coverage calls as the native loop.
    body = text[text.index('  donor_lo=header'):text.index(' deallocate(donor)')]
    end = text[text.index(' if(first.or..not.checkpoint_cover_complete'):text.index(' call comm_get_max(ios', text.index(' ! IOSTAT'))]
    orbital = text[text.index('subroutine repartition_periodic_orbital'):]
    orbital = orbital[:orbital.index('end subroutine')+len('end subroutine')]
    template = (repo/'tests/runtime/electronic_transfer_mpi.f90.in').read_text(encoding='utf-8')
    code = types + template.replace('!MERGE_LOOP', body).replace('!COVER_END', end).replace('!ORBITAL', orbital)
    code = code.replace('!TRANSFER', (solver/'rt/checkpoint_tile_transfer.inc').read_text(encoding='utf-8'))
    source = src/'transfer.f90'
    source.write_text(code, encoding='utf-8')
    run(sys.executable, '-B', checker, '--source-root', src)
    run('mpifort', '-O2', '-fcheck=all', '-J', obj, '-c', source, '-o', obj/'transfer.o')
    run(sys.executable, '-B', checker, '--object-tree', obj)
    exe = root/'transfer'
    run('mpifort', obj/'transfer.o', '-o', exe)
    print('SHA256', hashlib.sha256(exe.read_bytes()).hexdigest(), flush=True)
    run('mpirun', '--timeout', '60', '-np', '16', exe)


if __name__ == '__main__':
    main()

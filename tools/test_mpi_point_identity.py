"""Bounded local 3/4-rank point identity regression; no native solver required."""
import argparse
import os
from pathlib import Path
import sys
# Locate the launcher helper; --installed-root isolates and pins child package imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_parallel_mpi_tests import run_bounded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--installed-root', type=Path,
                        help='site-packages/target directory containing an installed salmonpy; use isolated child Python')
    args = parser.parse_args()
    installed = None
    if args.installed_root is not None:
        installed = args.installed_root.expanduser().resolve()
        if not (installed / 'salmonpy' / '__init__.py').is_file():
            parser.error('--installed-root must contain salmonpy/__init__.py')
    args.directory.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for case, ranks in (('success', 3), ('success', 4), ('mismatch', 3), ('mismatch_internal', 4), ('malformed', 3), ('writefailure', 3), ('writefailure', 4), ('ioerror', 3), ('ioerror', 4)):
        output = args.directory/f'{case}-{ranks}'
        # repr is Python syntax in a direct argv, never a shell fragment.
        code = f'from salmonpy.examples.mpi_point_identity import run; run({str(output)!r}, scenario={case!r})'
        python_flags = []
        if installed is not None:
            python_flags = ['-I']
            bootstrap = (
                'import sys; from pathlib import Path; '
                f'sys.path.insert(0, {str(installed)!r}); '
                'import salmonpy; '
                f'assert Path(salmonpy.__file__).resolve().parent == Path({str(installed / "salmonpy")!r}); '
                'print("IMPORTED", salmonpy.__file__, flush=True); '
            )
            code = bootstrap + code
        with (args.directory/f'{case}-{ranks}.log').open('w', encoding='utf-8') as log:
            run_bounded(['mpiexec', '-n', str(ranks), sys.executable, *python_flags, '-c', code], env=env, log=log, timeout=45)
        print(case, ranks, 'PASS', flush=True)


if __name__ == '__main__':
    main()

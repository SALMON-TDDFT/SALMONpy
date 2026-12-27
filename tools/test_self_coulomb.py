"""Explicit GS-free Fortran polarization/self-Coulomb verification.

Usage: python -m tools.test_self_coulomb NEW_OUTPUT
No calculation or compilation occurs on import.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def run(output):
    root = Path(__file__).resolve().parents[1]
    compiler = shutil.which('gfortran')
    if compiler is None:
        raise RuntimeError('gfortran is required for this explicit synthetic check')
    output = output.resolve()
    output.mkdir(exist_ok=False)
    checker = root / 'tools/check_forbidden_eigensolvers.py'
    sources = (root / 'native/self_coulomb.f90', root / 'native/molecular_source_transfer.f90',
               root / 'tests/native/test_self_coulomb.f90', root / 'tests/native/test_molecular_transfer.f90')
    with (output / 'validation.log').open('w', encoding='utf-8') as log:
        def execute(argv):
            subprocess.run(argv, cwd=output, stdout=log, stderr=subprocess.STDOUT, check=True)
        for directory in (root / 'native', root / 'tests/native'):
            execute([sys.executable, str(checker), '--source-root', str(directory)])
        objects = []
        for index, source in enumerate(sources):
            obj = output / f'source{index}.o'
            execute([compiler, '-std=f2008', '-O2', '-fcheck=all', '-J'+str(output),
                     '-I'+str(output), '-c', str(source), '-o', str(obj)])
            objects.append(str(obj))
        execute([sys.executable, str(checker), '--object-tree', str(output)])
        executable = output / ('check.exe' if sys.platform == 'win32' else 'check')
        execute([compiler, objects[0],objects[2], '-o', str(executable)])
        execute([str(executable)])
        transfer_executable=output / ('transfer.exe' if sys.platform=='win32' else 'transfer')
        execute([compiler, objects[0],objects[1],objects[3], '-o', str(transfer_executable)])
        execute([str(transfer_executable)])
    resolution = []
    for line in (output / 'validation.log').read_text(encoding='utf-8').splitlines():
        if line.strip().startswith('SOURCE_RESOLUTION '):
            values = [float(v) for v in line.split()[1:]]
            resolution.append(dict(zip((
                'coarse_to_fine_spacing', 'fine_origin_shift',
                'dipole_absolute_error', 'dipole_relative_error',
                'uniform_field_absolute_error', 'power_adjoint_error',
                'charge_moment_identity_error', 'total_charge_error',
                'charge_continuity_error', 'uniform_H_absolute_error', 'magnetic_curl_error'), values)))
    (output / 'validation.json').write_text(json.dumps({
        'schema': 'salmonpy.synthetic-self-coulomb/1', 'status': 'passed',
        'scope': 'serial compact polarization; open infinite-lattice Green quadrature; no molecular feedback',
        'sources': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'executable_sha256': hashlib.sha256(executable.read_bytes()).hexdigest(),
        'transfer_executable_sha256': hashlib.sha256(transfer_executable.read_bytes()).hexdigest(),
        'log': 'validation.log', 'GS_calculated_or_collected': False,
        'compiler': compiler,
        'source_resolution': resolution,
        'source_transfer': 'charge-cloud / dual-face overlap; compatible incidence and volume adjoint',
        'source_halo': 'at least max(0, (coarse spacing - fine spacing)/2) around the complete fine source box',
        'resolution_scope': 'unit compact face polarization; Gaussian atomic units; not a material convergence claim',
        'source_reference': {'fine_spacing_bohr': [1., 1., 1.],
                             'dipole_e_bohr': [1., .6, -.2],
                             'uniform_E_au': [1., 1., 1.]},
        'resolution_units': {'dipole_absolute_error': 'e*bohr',
                             'dipole_relative_error': 'dimensionless, max-component norm',
                             'uniform_field_absolute_error': 'atomic electric field unit',
                             'charge_moment_identity_error': 'e*bohr',
                             'total_charge_error': 'e'},
    }, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)

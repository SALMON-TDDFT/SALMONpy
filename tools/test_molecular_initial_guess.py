"""Manual molecular SCF initial-guess ownership check from external JSON.

Uses the molecular_scf example configuration and one caller-owned MPI rank.
No GS wavefunction, density or restart files are saved. Physical convergence
and real-material calculations are not mandatory CI tests.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from mpi4py import MPI

from salmonpy.dft import DFT, Pseudopotential, SCFSettings
from salmonpy.gs_initial_guess import GSInitialGuess
from salmonpy.native_gs import NativeGSBackend
from salmonpy.errors import InputError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-steps', type=int)
    parser.add_argument('--target-steps', type=int)
    args = parser.parse_args()
    if MPI.COMM_WORLD.size != 1:
        parser.error('molecular SCF currently requires one MPI rank')
    from salmonpy.examples._inputs import read_example
    config = read_example('molecular_scf', args.input)['parameters']
    source_steps = config['steps'] if args.source_steps is None else args.source_steps
    target_steps = config['continue_steps'] if args.target_steps is None else args.target_steps
    if source_steps < 1 or target_steps < 1:
        parser.error('positive source and target iteration counts required')
    pseudos = [Pseudopotential.from_file(
        args.input.parent / p['file'], atomic_number=p['atomic_number'],
        local_channel=p['local_channel']) for p in config['pseudopotentials']]
    model = DFT.molecule(config['numbers'], config['positions_bohr'], config['box_bohr'],
        pseudos, electrons=config['electrons'], states=config['states'],
        grid=config['grid'], xc=config['xc'])
    scf = SCFSettings(**config['scf'])
    args.output.mkdir(parents=True, exist_ok=False)
    backend = NativeGSBackend(args.build, args.output)
    context = SimpleNamespace(solver_comm=MPI.COMM_WORLD, closed=False, _dependents=0)
    quantities = ('density', 'orbitals', 'occupations', 'scf_history')
    with backend.open(context) as session:
        with session.run(model, scf=scf, steps=source_steps,
                         material_id=config['material_id']) as source:
            before = {name: source.array(name).values.copy() for name in quantities}
            info = source.info
            source_status = source.scf_status
            with session.run(model, scf=scf, steps=target_steps, initial_guess=source) as first:
                expected = {name: first.array(name).values.copy() for name in quantities}
                target_info = first.info
                assert first.scf_status['iterations'] == target_steps
            orbital = source.array('orbitals')
            density = source.array('density')
            slices = tuple(slice(core - lo, core - lo + n)
                           for lo, core, n in zip(orbital.lower_indices,
                                                 density.lower_indices, model.grid))
            waves = orbital.values[slices + (0, slice(None), slice(None), 0)].transpose(4, 3, 2, 1, 0)
            occupations = source.array('occupations').values[:, :, 0].T
            seed = GSInitialGuess.from_arrays(model, wavefunctions=waves,
                occupations=occupations, kpoints=np.zeros((1, 3)), weights=[1.])
            provider = GSInitialGuess.from_provider(model,
                read_wavefunctions=seed.read_wavefunctions, occupations=occupations,
                kpoints=np.zeros((1, 3)), weights=[1.])
            comparison_errors = []
            for guess in (source, seed, provider):
                with session.run(model, scf=scf, steps=target_steps, initial_guess=guess) as target:
                    for name, value in expected.items():
                        actual = target.array(name).values
                        comparison_errors.append(float(np.max(np.abs(actual - value))))
                        np.testing.assert_allclose(actual, value, rtol=2e-10, atol=2e-12)
                    np.testing.assert_allclose(
                        [target.info.energy_hartree, target.info.residual],
                        [target_info.energy_hartree, target_info.residual], rtol=2e-10, atol=2e-12)
                for name, value in before.items():
                    np.testing.assert_array_equal(source.array(name).values, value)
                assert source.info == info and source.scf_status == source_status
            resources = session.resources()

            def broken(bounds):
                raise ValueError('injected provider failure')

            bad = GSInitialGuess.from_provider(model, read_wavefunctions=broken,
                occupations=occupations, kpoints=np.zeros((1, 3)), weights=[1.])
            try:
                session.run(model, scf=scf, steps=target_steps, initial_guess=bad)
            except InputError:
                pass
            else:
                raise AssertionError('broken provider accepted')
            assert session.resources()['states'] == resources['states']
            for name, value in before.items():
                np.testing.assert_array_equal(source.array(name).values, value)
            with session.run(model, scf=scf, steps=target_steps, initial_guess=seed) as retry:
                for name, value in expected.items():
                    actual = retry.array(name).values
                    comparison_errors.append(float(np.max(np.abs(actual - value))))
                    np.testing.assert_allclose(actual, value, rtol=2e-10, atol=2e-12)
            assert not list(args.output.rglob('wfn.bin'))
            assert not list(args.output.rglob('density.bin'))
            record = {
                'source_unchanged': True,
                'independent_targets_match': True,
                'max_initial_guess_array_difference': max(comparison_errors),
                'array_and_provider_targets_match': True,
                'rtol': 2e-10,
                'atol': 2e-12,
                'provider_failure_preserves_source_and_retry': True,
                'source_info': asdict(info),
                'target_info': asdict(target_info),
                'source_scf_status': source_status,
                'GS_files_created': False,
                'xc': model.xc,
                'source_steps': source_steps,
                'target_steps': target_steps,
                'library_sha256': backend.sha256,
                'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
                'physical_convergence': False,
            }
            (args.output / 'verification.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print('PASS', flush=True)


if __name__ == '__main__':
    main()

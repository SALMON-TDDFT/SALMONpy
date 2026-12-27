"""Manual existing molecular GS -> retained handle -> E-controller check.

Run on caller-launched MPI ranks: one controller plus electronic solver ranks. No SCF, build or download is performed.
The existing B3LYP/VWN C2H2 bundle and an independent response.npz are explicit
inputs. Three sequential response lifetimes borrow one GS session, including a
process-local fresh-response direct restart. Real-material checks are not CI.
"""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from mpi4py import MPI

from salmonpy.isolated_tddft import MolecularMPIController
from salmonpy.native_gs import NativeGSBackend
from salmonpy.near_field import GridFieldSeries


def inventory(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob('*')) if path.is_file()
    }


def row(observation):
    return np.r_[
        observation.dipole,
        observation.electronic_change,
        observation.electron_number,
        0. if observation.internal_energy is None else observation.internal_energy,
        float(observation.internal_energy is not None),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--resume-from', type=Path,
                        help='prior driver output; restore its save/checkpoint on this layout')
    parser.add_argument('--verify-read-retry', action='store_true',
                        help='reject a truncated donor before restoring the original checkpoint')
    parser.add_argument('--dt', type=float, default=.003)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--split', type=int, default=3)
    parser.add_argument('--decomposition', type=int, nargs=5,
                        help='k=1, orbital, x, y, z; product is electronic rank count')
    parser.add_argument('--drive', type=float, nargs=3, default=[1., -.5, .75])
    parser.add_argument('--field-origin', type=float, nargs=3, default=[-40.] * 3)
    parser.add_argument('--field-spacing', type=float, nargs=3, default=[80.] * 3)
    args = parser.parse_args()
    world = MPI.COMM_WORLD
    if world.size < 2 or not 0 < args.split < args.steps or not args.dt > 0:
        parser.error('controller plus electronic ranks, positive dt and 0 < split < steps required')
    layout = tuple(args.decomposition or (1, world.size - 1, 1, 1, 1))
    if layout[0] != 1 or min(layout) < 1 or np.prod(np.asarray(layout, dtype=object)) != world.size - 1:
        parser.error('positive molecular decomposition matching electronic ranks required')
    control = world.Dup()
    solver = world.Split(0 if world.rank == 0 else 1, world.rank)
    output = args.output.resolve()
    bundle = args.bundle.resolve()
    gs_directory = (bundle / 'data_for_restart').resolve()
    try:
        if world.rank == 0:
            original_inventory = inventory(gs_directory)
            output.mkdir(parents=True, exist_ok=False)
            for name in ('continuous', 'save', 'resumed'):
                work = output / name
                work.mkdir()
                zero = np.zeros((args.steps + 2, 2, 2, 2, 3))
                GridFieldSeries(args.field_origin, args.field_spacing,
                                np.arange(args.steps + 2) * args.dt, zero, zero).write(
                                    work / 'salmonpy-near-eh.dat')
        world.Barrier()
        if world.rank:
            session = NativeGSBackend(args.build, output,
                                      decomposition=layout).open(
                SimpleNamespace(solver_comm=solver, closed=False, _dependents=0))
            gs = session.load(bundle, 'input.inp', material_id='C2H2')
            before = {name: gs.array(name).values.copy()
                      for name in ('density', 'orbitals', 'occupations')}
            info = gs.info
            resources = session.resources()
            resource_trace = []
            reject = session.lib.sp_molecular_gs_run
            reject.argtypes = [c.c_int64, c.c_int, c.c_int]
            reject.restype = c.c_int
            assert reject(-1, control.py2f(), 0) != 0
        else:
            traces = {}
        if world.rank and solver.size > 1:
            from salmonpy.errors import InputError
            try:
                gs.run_molecular_mpi(
                    control, controller_rank=0 if solver.rank == 0 else control.rank,
                    work_directory=output / 'continuous')
            except InputError:
                pass
            else:
                raise AssertionError('rank-dependent bad controller accepted')
            assert not (output / 'continuous/salmonpy-molecular-initial.json').exists()
            for quantity, expected in before.items():
                np.testing.assert_array_equal(gs.array(quantity).values, expected)
        world.Barrier()
        cases = [('continuous', args.steps, False), ('save', args.split, False),
                 ('resumed', args.steps, True)]
        for name, limit, resume in cases:
            if world.rank:
                gs.run_molecular_mpi(control, controller_rank=0, work_directory=output / name)
                assert gs.info == info
                for quantity, expected in before.items():
                    np.testing.assert_array_equal(gs.array(quantity).values, expected)
                after = session.resources()
                resource_trace.append(after)
                for quantity in ('states', 'live_child_communicators'):
                    assert after[quantity] == resources[quantity]
                assert after['communicator_slots'] == resource_trace[0]['communicator_slots']
                assert not (output / name / 'data_for_restart').exists()
                assert not (output / name / 'no-gs-files').exists()
            else:
                controller = MolecularMPIController(
                    control, solver_root=1, work_directory=output / name,
                    dt=args.dt, max_steps=args.steps, decomposition=layout)
                start = 0
                values = [row(controller.observables)]
                if resume:
                    prior = args.resume_from.resolve() if args.resume_from else output
                    checkpoint = prior / 'save/checkpoint'
                    saved = np.load(prior / 'save.npy')
                    if args.verify_read_retry:
                        import shutil
                        from salmonpy.errors import RuntimeFailure
                        damaged = output / 'damaged-checkpoint'
                        shutil.copytree(checkpoint, damaged)
                        manifest = json.loads((damaged / 'manifest.json').read_text(encoding='utf-8'))
                        donor = sorted(manifest['files'])[min(2, len(manifest['files']) - 1)]
                        path = damaged / donor
                        path.write_bytes(path.read_bytes()[:20])
                        manifest['files'][donor] = hashlib.sha256(path.read_bytes()).hexdigest()
                        (damaged / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
                        initial = row(controller.observables)
                        try:
                            controller.restore_direct_checkpoint(damaged)
                        except RuntimeFailure:
                            pass
                        else:
                            raise AssertionError('truncated donor accepted')
                        controller._send('OBSERVE_E')
                        np.testing.assert_array_equal(row(controller._receive(0)), initial)
                        assert controller.worker_statistics()['updates'] == 0
                    controller.restore_direct_checkpoint(checkpoint)
                    start = controller.step_index
                    assert start == args.split and len(saved) == start + 1
                    assert controller.worker_statistics()['updates'] == 0
                    np.testing.assert_allclose(row(controller.observables), saved[-1],
                                               rtol=2e-10, atol=2e-12)
                    values = list(saved)
                for step in range(start + 1, limit + 1):
                    fields = np.zeros((2, 2, 2, 2, 3))
                    window = GridFieldSeries(args.field_origin, args.field_spacing,
                                             [0., args.dt], fields, fields,
                                             time_origin=step * args.dt)
                    observation = controller.step_grid_field(
                        window, step_index=step,
                        E_extra=np.asarray(args.drive) * step * args.dt)
                    values.append(row(observation))
                if name == 'save':
                    controller.save_direct_checkpoint(output / 'save/checkpoint')
                controller.close()
                traces[name] = np.asarray(values)
                np.save(output / (name + '.npy'), traces[name])
            world.Barrier()
        if world.rank:
            gs.close()
            session.close()
        local_record = None
        if world.rank:
            local_record = {
                'resource_trace': resource_trace,
                'local_orbital_export_bytes': before['orbitals'].nbytes,
                'local_orbital_export_shape': list(before['orbitals'].shape),
            }
        records = world.gather(local_record, root=0)
        if world.rank == 0:
            if args.resume_from:
                np.testing.assert_allclose(traces['resumed'], traces['continuous'],
                                           rtol=2e-10, atol=2e-12)
            else:
                np.testing.assert_array_equal(traces['resumed'], traces['continuous'])
            reference = np.load(args.reference)['observations']
            assert reference.shape == traces['continuous'].shape
            np.testing.assert_allclose(traces['continuous'], reference, rtol=2e-10, atol=2e-12)
            file_checks = {}
            for suffix in ('_rt.data', '_rt_energy.data'):
                actual = output / 'resumed' / ('memory_molecule' + suffix)
                expected = output / 'continuous' / actual.name
                if args.resume_from:
                    actual_values = np.loadtxt(actual)
                    expected_values = np.loadtxt(expected)
                    assert actual_values.shape == expected_values.shape
                    np.testing.assert_allclose(actual_values, expected_values,
                                               rtol=2e-10, atol=2e-12)
                    file_checks[actual.name] = 'numerically equal within tolerance'
                else:
                    assert actual.read_bytes() == expected.read_bytes()
                    file_checks[actual.name] = 'byte-identical'
            assert inventory(gs_directory) == original_inventory
            result = {
                'library_sha256': json.loads(args.build.read_text(encoding='utf-8'))['sha256'],
                'input_sha256': hashlib.sha256((bundle / 'input.inp').read_bytes()).hexdigest(),
                'reference_sha256': hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                'dt': args.dt,
                'steps': args.steps,
                'split': args.split,
                'max_file_reference_abs_error': float(np.max(np.abs(reference - traces['continuous']))),
                'restart_bit_exact': bool(np.array_equal(traces['resumed'], traces['continuous'])),
                'restart_max_abs_error': float(np.max(np.abs(traces['resumed'] - traces['continuous']))),
                'resume_from': str(args.resume_from.resolve()) if args.resume_from else None,
                'truncated_donor_rejected_and_retried': args.verify_read_retry,
                'normal_output_streams': file_checks,
                'source_GS_values_and_files_unchanged': True,
                'live_GS_and_MPI_resource_counts_unchanged': True,
                'communicator_slots_reused_after_first_response': True,
                'electronic_ranks': world.size - 1,
                'decomposition': list(layout),
                'source_records_by_electronic_rank': records[1:],
                'GS_files_created': False,
                'new_SCF_calls': 0,
                'restore_updates': 0,
                'sequential_lifetimes': 3,
                'stale_GS_token_rejected': True,
                'rank_local_bad_controller_rejected_and_retried': world.size > 2,
                'physical_convergence': False,
            }
            (output / 'verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
            print(result, flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        world.Abort(1)
    finally:
        solver.Free()
        control.Free()


if __name__ == '__main__':
    main()

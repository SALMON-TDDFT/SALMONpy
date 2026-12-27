"""Run coupled, resume, replay, restore and reject as separate 2-rank jobs with a synthetic c2z bundle.

python -m mpi4py tools/test_current_projector_native_mpi.py BUILD_JSON BUNDLE ROOT MODE
Use prepare_fast_hse_symmetry_fixture.py --group c2z --orbital-phase .19.
Only uses fresh synthetic files. ROOT must be new for coupled.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mpi4py import MPI
from salmonpy.coupled import CoordinateEHField, FieldSubcycledStepper
from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup
from salmonpy.fast_hse import FastHSEMaterialProvider
from salmonpy.fast_hse_mpi import NativeFastHSEBackend
from salmonpy.fdtd import FDTD
from salmonpy.errors import InputError, RuntimeFailure
from salmonpy.material_response import MaterialBinding, ResponseSession

world = MPI.COMM_WORLD
steps, split, dt = 10, 5, .001


class DirectModelBackend(NativeFastHSEBackend):
    def open_model(self, *args, **kwargs):
        model = super().open_model(*args, **kwargs)
        # Exercise the same initial condition as direct model construction.
        model._current_projector = None
        return model


def synthetic_field():
    shape = (3, 8, 8, 8)
    source = np.zeros(shape)
    source[2, :, :, 4] = 1.
    return FDTD._from_coordinate_data(dict(
        schema='salmonpy.fdtd-coordinates/1', cell_faces=[list(range(9))]*3,
        materials=[], dt=dt, steps=steps, boundaries=['periodic']*6,
        source_profile=source, source_samples=np.full(steps, .001),
        material_ids=np.zeros(shape, dtype=int), pml_thickness=[[0., 0.]]*3,
        pml_order=4., pml_reflection=1e-7, tensor_rtol=1e-10, tensor_maxiter=200,
        observations=[[4., 4., 4.]]))


def projected(j):
    assert np.isfinite(j).all() and np.all(j[..., :2] == 0), j


def coupled(root, provider, backend, mode, policy):
    plan = ParallelPlan((SolverGroup('field', [0], role='field'),
                         SolverGroup('matter', [1], point_ids=(0,))))
    with ParallelContext.create(world, plan) as context:
        field = response = None
        try:
            if world.rank == 0:
                field = CoordinateEHField(context, synthetic_field(), root/('field-'+mode),
                                          points={0: (4, 4, 4)}, grid=(1, 1, 1),
                                          execution_mode='checked')
            response = ResponseSession(context, {0: MaterialBinding('hse', provider, backend)},
                                       dt=dt, execution_mode='checked')
            if field is None:
                state = response.states[0]
                matrix = state._current_projector
                assert matrix is not None
                state._current_projector = None
            try:
                FieldSubcycledStepper(response, field, field_steps=1, current_policy=policy)
            except InputError as exc:
                assert 'missing current projector' in str(exc)
            else:
                raise AssertionError('missing projector accepted')
            if field is None:
                state._current_projector = matrix
            try:
                FieldSubcycledStepper(response, field, field_steps=1, current_policy=policy,
                                      initial_current={0: [1e-21, 0., 1.]})
            except InputError as exc:
                assert 'symmetry' in str(exc)
            else:
                raise AssertionError('forbidden initial current accepted')
            assert response.step_index == 0
            loop = FieldSubcycledStepper(response, field, field_steps=1, current_policy=policy,
                                         initial_current={0: [0., 0., 0.]})
            rows = []
            assert 0 in response._current_projectors
            if mode == 'resume':
                loop.restore_checkpoint(root/'checkpoint', comm=world)
                assert loop.step_index == split
            for k in range(loop.step_index, steps):
                frame = loop.step()
                if world.rank == 0:
                    j = frame['J_charge'][0]
                    projected(j)
                    rows.append(np.r_[frame['A_electronic_over_c'][0], j])
                else:
                    projected(response.states[0].current)
                if k+1 == split:
                    for key in ('J_accepted', 'J_preceding'):
                        bad = loop.export_history()
                        if field is not None:
                            bad[key][0][0] = 1e-21
                        before = loop.export_history()
                        try:
                            loop.restore_history(bad)
                        except InputError as exc:
                            assert 'symmetry' in str(exc)
                        else:
                            raise AssertionError('forbidden scheduler current accepted')
                        assert loop.export_history() == before
                    loop.save_checkpoint(root/'checkpoint', comm=world)
            if world.rank == 0:
                trace = np.array(rows)
                assert np.any(trace[:, 2]) and np.any(trace[:, 5])
                if mode == 'resume':
                    expected = np.load(root/'trace.npy')[split:]
                    np.testing.assert_array_equal(trace.view('u8'), expected.view('u8'))
                else:
                    np.save(root/'trace.npy', trace)
        finally:
            if response is not None:
                response.close()
            if field is not None:
                field.close()


def standalone(root, mode, provider, backend):
    diagonal = mode.startswith('diagonal-')
    if not diagonal:
        trace = np.load(root/'trace.npy')
    comm = world.Split(world.rank, 0)
    context = SimpleNamespace(solver_comm=comm, point_ids=(0,))
    state = backend.create_state(provider.prepare(context), 0, dt, context)
    path = root/f'invalid-{world.rank}.bin'
    rows = []
    try:
        if diagonal:
            shard = root/f'diagonal-{world.rank}.bin'
            reference = shard.with_suffix('.npy')
            if mode == 'diagonal-save':
                for k in range(1, split+1):
                    state.step(np.full(3, 1e-5*k))
                state.checkpoint(shard, False)
                assert np.isfinite(state.current).all() and np.any(state.current)
                np.testing.assert_allclose(state.current, state.current[0], atol=0, rtol=1e-12)
                np.save(reference, state.current)
            else:
                state.checkpoint(shard, True)
                np.testing.assert_array_equal(state.current.view('u8'), np.load(reference).view('u8'))
            return
        if mode.startswith('reject'):
            if mode != 'reject':
                path = root/f'{mode}-{world.rank}.bin'
            try:
                state.checkpoint(path, True)
            except RuntimeFailure as exc:
                assert 'checkpoint failed' in str(exc) and state.steps == 0
            else:
                raise AssertionError('forbidden native current accepted')
            return
        if mode == 'restore':
            state.checkpoint(root/f'clean-{world.rank}.bin', True)
            assert state.steps == split
            np.testing.assert_array_equal(state.current, trace[split-1, 3:])
            rows.append(state.current.copy())
        for i in range(state.steps, steps):
            state.step(trace[i, :3].copy())
            projected(state.current)
            rows.append(state.current.copy())
            np.testing.assert_array_equal(state.current, trace[i, 3:])
            if mode == 'replay' and i+1 == split:
                clean = root/f'clean-{world.rank}.bin'
                state.checkpoint(clean, False)
                # Inject transverse roundoff into a separate invalid copy.
                payload = bytearray(clean.read_bytes())
                marker = np.float64(-state.current[2]).tobytes()
                assert payload.count(marker) == 1
                offset = payload.index(marker)-16
                assert offset >= 0 and not np.frombuffer(payload, 'f8', 2, offset).any()
                # Preserve the complete following records, including the footer.
                start = offset-24*split
                end = start+24*(steps+2)
                def bounds(lo, hi):
                    return np.array([1, 1, lo, 3, hi], dtype='=i4').tobytes()
                assert payload[start-20:start] == bounds(0, steps+1)
                for name, replacement in (
                    ('short', bounds(0, split)+payload[start:start+24*(split+1)]),
                    ('shift', bounds(1, steps+2)+payload[start:end]),
                    ('absent', bytes(4)),
                ):
                    with (root/f'reject-{name}-{world.rank}.bin').open('xb') as stream:
                        stream.write(payload[:start-20]+replacement+payload[end:])
                payload[offset:offset+16] = np.array([1e-21, -2e-21]).tobytes()
                with path.open('xb') as stream:
                    stream.write(payload)
        reference = trace[split-1 if mode == 'restore' else 0:, 3:]
        actual = np.array(rows)
        np.save(root/f'{mode}-{world.rank}.npy', actual)
        np.testing.assert_array_equal(actual.view(np.uint64), reference.view(np.uint64))
    finally:
        state.close()
        comm.Free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'bundle', 'root'):
        parser.add_argument(name, type=Path)
    parser.add_argument('mode', choices=('coupled', 'resume', 'replay', 'restore', 'reject', 'reject-short', 'reject-shift', 'reject-absent', 'diagonal-save', 'diagonal-load'))
    parser.add_argument('--direct-model', action='store_true')
    parser.add_argument('--policy', default='linear-extrapolation')
    args = parser.parse_args()
    assert world.size == 2
    root = args.root.resolve()
    if args.mode in ('coupled', 'diagonal-save') and world.rank == 0:
        root.mkdir()
    world.Barrier()
    work = root/f'{args.mode}-{world.rank}'
    work.mkdir()
    provider = FastHSEMaterialProvider(args.bundle.resolve(), max_steps=steps)
    backend_type = DirectModelBackend if args.direct_model else NativeFastHSEBackend
    backend = backend_type(args.build.resolve(), work, allow_symmetry=True, shared_model=args.direct_model,
                                   execution_mode='checked')
    if args.mode in ('coupled', 'resume'):
        coupled(root, provider, backend, args.mode, args.policy)
    else:
        standalone(root, args.mode, provider, backend)
    world.Barrier()
    if world.rank == 0:
        print('PASS', args.mode, flush=True)


if __name__ == '__main__':
    main()

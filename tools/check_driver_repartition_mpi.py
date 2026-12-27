"""Synthetic CLI test. Run from the repository root with

PYTHONPATH=. mpirun -np 16 python -m mpi4py tools/check_driver_repartition_mpi.py EMPTY_DIR

Supply a fresh directory per run. With no case argument both drivers must pass.
Append performance for the default execution mode. Append early, equal or layout separately to check native collective rejection.
For separate jobs use --job PHASE DRIVER MODE instead of a case argument.
Run baseline (16), manual (16), periodic (12), final (16) in that order using
one new directory per driver and mode. DRIVER is models or native, MODE is
checked or performance. The layout and fault jobs use 12 ranks after manual.
After fault, use recovery (16) to resume the preceding generation.
Each standalone negative run must print UNANIMOUS and terminate via MPI_Abort with code 1.
"""
from contextlib import ExitStack, redirect_stderr
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

from mpi4py import MPI
import numpy as np

from salmonpy import native_steps, sbe, _checkpoint_frames
from salmonpy.coupled import NativeEHField
from salmonpy.examples import mixed_hse_models as models, mpi_mixed_native as native
from salmonpy.stepping import StepTarget
from salmonpy.errors import RuntimeFailure
from salmonpy.examples import _field_history
from salmonpy.examples._direct_checkpoint import DirectCheckpoints, RepartitionStepper


class Kernel:
    def __init__(self, *args, **kwargs):
        self.model = NS(shape=(1, 1))
        self.current = np.zeros(3)
        self.rho = np.zeros((1, 1, 1), complex)

    def density(self):
        return self.rho.copy()

    def step(self, a):
        self.rho += 1
        self.current = a * 2
        return self.current

    def replace(self, rho, a, current):
        self.rho, self.current = rho, current

    def close(self):
        pass


class Field(NativeEHField):
    donor_count = 8

    def __init__(self, context, calculation, build, output, *, points, execution_mode, grid):
        self.context, self.calculation = context, calculation
        self.point_ids = context.plan.point_ids
        self._execution_mode = execution_mode
        self.dt, self.capacity = calculation.dt, calculation.steps
        self.current_rows = None
        self.A = np.zeros((len(points), 3))
        self.E = self.A.copy()
        self.closed = self.failed = False
        self.step_index = 0
        self.checkpoint_decomposition = grid
        self._manifest = dict(library_sha256='synthetic', grid_indices=list(self.point_ids))
        self.point_id = 'field'
        self._restore_candidate = None
        self.staged = False

        def slab(path, op):
            return self.slab(path, op)
        self.lib = NS(sp_eh_checkpoint=slab, sp_eh_spatial_checkpoint=slab,
                      sp_eh_spatial_checkpoint_protocol=lambda: 1)

    def _call(self, fn, path, op):
        return fn(path, op)

    def slab(self, path, op):
        path = Path(os.fsdecode(path))
        if op == 0:
            with path.open('xb') as stream:
                stream.write(bytes([self.context.solver_comm.rank, self.step_index]))
        elif op == 2:
            self.staged = True
            lines = path.read_text(encoding='utf-8').splitlines()
            donors = [Path(name).read_bytes() for name in lines[1:]]
            assert len(donors) == int(lines[0]) == self.donor_count
            self.pending = donors[0][1]
            assert donors == [bytes([i, self.pending]) for i in range(self.donor_count)]
        elif op == 3:
            self.accepted = self.pending
        elif op != 4:
            raise AssertionError(op)
        return 0

    def advance(self, j):
        assert self.step_index == getattr(self, 'accepted', 0)
        if self.step_index:
            np.testing.assert_array_equal(j, -2*self.A)
        self.step_index += 1
        self.accepted = self.step_index
        self.E = np.arange(self.A.size).reshape(self.A.shape) + float(self.step_index)
        self.A = self.A - self.dt*self.E
        return self.A

    def close(self):
        self.closed = True


def targets(coupled):
    f = coupled.field
    def capture():
        return f.A, f.E, f.step_index
    def rollback(token):
        f.A, f.E, f.step_index = token
        f.accepted = f.step_index
    custom = () if f is None else (StepTarget('fixture', f, capture, rollback),)
    return original_targets(coupled, custom_targets=custom)


original_targets = native_steps.native_step_targets


def observe_rejection(case, observed_errors):
    # Test-only agreement before the native driver aborts the job.
    restore = DirectCheckpoints.restore

    def observed(direct, path, **kwargs):
        try:
            result = restore(direct, path, **kwargs)
        except ValueError as exc:
            message = str(exc)
            coupled = direct.coupled
            f = coupled.field
            untouched = (not coupled.step_index and not coupled.response.step_index
                         and not hasattr(coupled, 'checkpoint_frames')
                         and (f is None or (not f.staged and not f.step_index))
                         and all(not state._steps for state in coupled.response.states.values()))
            votes = direct.world.allgather((message, untouched))
            expected = 'repartition fixed inputs' if case == 'layout' else 'must advance beyond restored step'
            assert expected in message and votes == [(message, True)] * direct.world.size, votes
            if not direct.world.rank:
                print('UNANIMOUS', case, message, flush=True)
            observed_errors.append(exc)
            direct.world.Barrier()
            raise
        raise AssertionError(f'unexpected restore at {result}')

    return patch.object(DirectCheckpoints, 'restore', observed)


def bits(actual, expected):
    actual = np.asarray(actual)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def verify_checkpoint(directory, step, count, reference, mixed):
    manifest = json.loads((directory/'complete.json').read_bytes())
    assert manifest['step'] == step and manifest['ranks'] == count + 8
    assert manifest['field_repartitionable']
    groups = manifest['signature']['groups']
    assert groups[0]['ranks'] == list(range(count))
    assert [(g['point_ids'], g['ranks']) for g in groups[1:]] == [
        ([i+1], [count+i]) for i in range(8)]
    for name, digest in manifest['files'].items():
        assert sha256((directory/name).read_bytes()).hexdigest() == digest, name
    record = json.loads((directory/'frames.json').read_bytes())
    if isinstance(record, list):
        frames, samples = record, list(range(1, len(record)+1))
    else:
        frames, samples = record['history'], record['sample_steps']
        assert record['accepted_step'] == step and record['sample_count'] == len(frames)
    assert samples == [n for n in range(1, step+1) if n <= 3 or n % 2 == 0]
    dt = .001 if mixed else .003
    for frame, n in zip(frames, samples, strict=True):
        assert frame['field_time'] == frame['electronic_local_time'] == n*dt
        assert frame['electronic_field_clock'] == (n+.5)*dt
        for key, array in reference.items():
            bits(frame[key], array[n-1])
        if n > 1:
            bits(frame['J_previous'], reference['J_charge'][n-2])
    print('PASS checkpoint', step, count, len(manifest['files']), samples, flush=True)


def independent_job(root, phase, mixed, run):
    world = MPI.COMM_WORLD
    prefix = 'mixed_hse_models-' if mixed else 'mpi_mixed_native-'
    first = root/(prefix+'manual')/('checkpoint' if mixed else 'direct-checkpoint')
    second = root/(prefix+'periodic')/'checkpoint-00000006'
    previous = root/(prefix+'fault')/'checkpoint-00000004'
    source = {'final': second, 'recovery': previous, 'periodic': first,
              'layout': first, 'fault': first}.get(phase)
    Field.donor_count = 4 if phase in ('final', 'recovery') else 8
    grid = (2, 2, 1) if world.size == 12 else (2, 2, 2)
    if phase == 'layout':
        grid = (5, 1, 1)  # Seven points in place of eight.
    original_step = RepartitionStepper.step
    visited = []

    def observe(coupled):
        n = coupled.step_index
        r = coupled.response
        owners = world.size - 8
        if world.rank < owners:
            assert coupled.field is not None and not r.states
        else:
            point = world.rank - owners + 1
            assert list(r.states) == [point] and r.states[point]._steps == n
        visited.append(n+1)
        return original_step(coupled)

    original_write = _checkpoint_frames.write_index

    def fail_index(path, *args, **kwargs):
        if path.parent.name == 'checkpoint-00000006':
            prior = path.parent.parent/'checkpoint-00000004'/'complete.json'
            print('PRIOR', sha256(prior.read_bytes()).hexdigest(), flush=True)
            raise OSError('synthetic step six index failure')
        return original_write(path, *args, **kwargs)

    original_after = _field_history.checkpoint_after_step

    def observe_failure(schedule, step, save, **kwargs):
        try:
            return original_after(schedule, step, save, **kwargs)
        except RuntimeFailure as exc:
            # Observe every driver's failure before its fatal handler runs.
            votes = world.allgather((step, str(exc)))
            assert votes == [(6, str(exc))] * world.size
            assert 'synthetic step six index failure' in str(exc)
            if not world.rank:
                print('UNANIMOUS fault', step, world.size, flush=True)
            world.Barrier()
            raise

    with ExitStack() as stack:
        stack.enter_context(patch.object(RepartitionStepper, 'step', observe))
        if phase == 'fault':
            stack.enter_context(patch.object(_checkpoint_frames, 'write_index', fail_index))
            stack.enter_context(patch.object(_field_history, 'checkpoint_after_step', observe_failure))
        output = run(phase, grid, source, manual=3 if phase == 'manual' else None,
                     periodic=phase in ('periodic', 'fault'))
    assert visited == {'baseline': [], 'manual': [1, 2, 3], 'periodic': [4, 5, 6, 7], 'final': [7],
                       'recovery': [5, 6, 7]}[phase]
    if not world.rank:
        file = 'history.npz' if mixed else 'response.npz'
        keys = ('A_over_c', 'J_charge', 'E_at_points')
        columns = keys if mixed else ('A_over_c', 'j', 'E')
        with np.load(root/(prefix+'baseline')/file) as baseline:
            reference = {k: baseline[c] for k, c in zip(keys, columns)}
        if phase != 'baseline':
            verify_checkpoint(first, 3, 8, reference, mixed)
        if phase in ('periodic', 'final'):
            verify_checkpoint(second, 6, 4, reference, mixed)
            assert not (second.parent/'checkpoint-00000004').exists()
        if phase == 'recovery':
            verify_checkpoint(previous, 4, 4, reference, mixed)
            assert not (previous.parent/'checkpoint-00000006'/'complete.json').exists()
        if phase in ('baseline', 'final', 'recovery'):
            assert not list(output.rglob('complete.json'))
        if mixed or phase != 'manual':
            selected = visited if mixed and visited else list(range(1, 8))
            with np.load(output/file) as actual:
                if not mixed:
                    np.testing.assert_array_equal(actual['point_ids'], np.arange(1, 9))
                    if phase == 'final':
                        selected = [1, 2, 3, 4, 6, 7]
                        np.testing.assert_array_equal(actual['accepted_steps'], selected)
                for k, c in zip(keys, columns):
                    bits(actual[c], reference[k][np.asarray(selected)-1])
        print('PASS independent', phase, world.size, flush=True)
    world.Barrier()


def main():
    world = MPI.COMM_WORLD
    job = sys.argv[2:3] == ['--job']
    phase = None
    if job:
        phase, which, mode = sys.argv[3:]
        assert phase in ('baseline', 'manual', 'periodic', 'final', 'layout', 'fault', 'recovery')
        assert which in ('native', 'models') and mode in ('performance', 'checked')
    size = 12 if phase in ('periodic', 'layout', 'fault') else 16
    if world.size != size or not __debug__:
        raise RuntimeError(f'requires {size} ranks with assertions')
    reject = sys.argv[2] if not job and len(sys.argv) > 2 else None
    checked = mode == 'checked' if job else reject != 'performance'
    if not checked:
        reject = None
    assert reject in (None, 'equal', 'early', 'layout')
    root = Path(sys.argv[1])/'driver'
    layout, build, catalog = (root/name for name in ('layers.json', 'build.json', 'materials.json'))
    if not world.rank and phase in (None, 'baseline'):
        root.mkdir()
        inputs = dict(schema='salmonpy.native-layers/1', length_unit='bohr', axis=0,
                      origin_cell=[16, 20, 20], layers=[dict(id='sbe', material_id='sbe-point',
                                                          thickness=16, transverse_cells=[1, 1])])
        layout.write_text(json.dumps(inputs), encoding='utf-8')
        inputs['layers'][0]['thickness'] = 14
        (root/'other.json').write_text(json.dumps(inputs), encoding='utf-8')
        build.write_text(json.dumps(dict(library=str(layout), sha256='fixture')), encoding='utf-8')
        catalog.write_text(json.dumps(dict(schema='salmonpy.native-tddft-materials/1', materials={})), encoding='utf-8')
    world.Barrier()
    drivers = (native,) if reject else (models, native)
    if job:
        drivers = (native if which == 'native' else models,)
    for driver in drivers:
        mixed = driver is models
        observed_errors = []

        def run(name, grid, resume=None, manual=None, periodic=False):
            output = root/(driver.__name__.split('.')[-1]+'-'+name)
            saving = periodic or manual is not None
            argv = ['fixture', str(build), str(build), str(catalog), str(output),
                    '--layers', str(layout), '--steps', '7', '--field-grid', *map(str, grid),
                    '--confirm-checkpoint', 'yes' if saving else 'no', '--confirm-timed-checkpoint', 'no']
            if mixed:
                argv.append('--separate')
            if checked:
                argv += ['--audit'] if mixed else [
                    '--outer-execution-mode', 'checked', '--field-execution-mode', 'checked',
                    '--matter-execution-mode', 'checked']
            if saving or resume:
                argv.append('--checkpoint-repartition')
            if saving:
                argv += ['--non-pjm', '--job-limit-seconds', '600', '--checkpoint-save-seconds', '10',
                         '--checkpoint-margin-seconds', '20']
            if resume:
                argv += ['--resume' if mixed else '--direct-resume', str(resume)]
            if manual:
                argv += ['--save-at' if mixed else '--direct-save-at', str(manual)]
            if periodic:
                argv += ['--checkpoint-interval-steps', '2' if job else '4']
            if name == 'manual' and not reject:
                # Check the real CLI before any output directory is created.
                for flag, extra, expected in (
                    ('--confirm-checkpoint', [], 'must match the requested save policy'),
                    ('--confirm-timed-checkpoint', ['--stop-after-seconds', '570'], 'must be below'),
                ):
                    invalid = argv + extra
                    invalid[invalid.index(flag)+1] = 'yes' if extra else 'no'
                    errors = StringIO()
                    with patch.object(sys, 'argv', invalid), redirect_stderr(errors):
                        try:
                            driver.main()
                        except SystemExit as exc:
                            assert exc.code == 2 and expected in errors.getvalue(), errors.getvalue()
                        else:
                            raise AssertionError('invalid save request accepted')
                    assert not output.exists()
                    world.Barrier()
                if not world.rank:
                    print('PASS confirmation and budget', driver.__name__, flush=True)
            if name == 'layout':
                argv[argv.index('--layers')+1] = str(root/'other.json')
            with ExitStack() as stack:
                stack.enter_context(patch.object(sys, 'argv', argv))
                if name in ('early', 'equal', 'layout'):
                    stack.enter_context(observe_rejection(name, observed_errors))
                driver.main()
            world.Barrier()
            if not world.rank:
                print('PASS', driver.__name__, name, flush=True)
            return output

        if job:
            independent_job(root, phase, mixed, run)
            return
        a, b = (2, 2, 2), (4, 2, 1)
        if not reject:
            baseline = run('baseline', a)
        first = run('manual', a, manual=3)
        source = first/('checkpoint' if mixed else 'direct-checkpoint')
        cases = ('early', 'equal', 'layout') if mixed else ()
        for case in ((reject,) if reject else cases):
            try:
                run(case, (3, 3, 1) if case == 'layout' else b, source,
                    manual={'early': 2, 'equal': 3, 'layout': 5}[case])
            except ValueError as exc:
                assert mixed and observed_errors.pop() is exc
                if not world.rank:
                    print('REJECT', case, str(exc)[:180], flush=True)
                continue
            raise AssertionError('invalid resume was accepted')
        second = run('periodic', b, source, periodic=True)
        third = run('again', a, second/'checkpoint-00000004', manual=5)
        final = run('final', b, third/('checkpoint' if mixed else 'direct-checkpoint'))
        if not world.rank:
            for directory, step in ((source, 3), (second/'checkpoint-00000004', 4),
                                    (third/('checkpoint' if mixed else 'direct-checkpoint'), 5)):
                manifest = json.loads((directory/'complete.json').read_bytes())
                assert manifest['step'] == step and manifest['field_repartitionable']
                assert manifest['signature']['descriptors']['0']['field']['decomposition'] == list(b if step == 4 else a)
            if mixed:
                for case in cases:
                    assert not (root/('mixed_hse_models-'+case)/'checkpoint').exists()
            assert not list(baseline.rglob('complete.json')) and not list(final.rglob('complete.json'))
            assert [p.name for p in second.glob('checkpoint-*') if p.is_dir()] == ['checkpoint-00000004']
            file = 'history.npz' if mixed else 'response.npz'
            with np.load(baseline/file) as expected:
                for folder, start, stop in ((first, 0, 3), (second, 3, 7), (third, 4, 5), (final, 5, 7)):
                    if not mixed and folder in (first, third):
                        continue
                    with np.load(folder/file) as actual:
                        for key in (('A_over_c', 'J_charge', 'E_at_points') if mixed else ('A_over_c', 'j', 'E')):
                            want = expected[key][start:stop] if mixed else expected[key]
                            assert actual[key].shape == want.shape and actual[key].tobytes() == want.tobytes(), key
            print('PASS bitwise histories', driver.__name__, flush=True)
        world.Barrier()


if __name__ == '__main__':
    with ExitStack() as stack:
        for driver in (models, native):
            stack.enter_context(patch.object(driver, 'NativeEHField', Field))
        stack.enter_context(patch.object(native_steps, 'native_step_targets', targets))
        stack.enter_context(patch.object(sbe, '_model_handle', lambda initial: NS(new_state=Kernel)))
        main()

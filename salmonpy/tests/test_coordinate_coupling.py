"""Conservative crystal ports, CP persistence and rejected candidate isolation."""
import tempfile
from contextlib import ExitStack
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from salmonpy.coupled import CoordinateEHField
from salmonpy.errors import InputError, NumericalError
from salmonpy.fdtd import FDTD, CurrentSource, Boundaries
from salmonpy.geometry import Geometry, Grid
from salmonpy.critical_point import CriticalPoint, CPTerm


def calculation(*, uniform=False, cp=True):
    x = list(range(-40, 50, 10)) if uniform else [-40, -30, -20, -10, 0, 5, 10, 20, 30, 40]
    faces = [x, [-20, -10, 0, 10, 20], [-20, -10, 0, 10, 20]]
    grid = Grid.from_local_plan({'schema': 'salmonpy.local-grid-plan/1', 'coordinates': faces})
    shape = (3, *grid.counts[::-1])
    ids = np.zeros(shape, dtype=np.int64)
    materials = ()
    if cp:
        ids[:, :, :, 6:8] = 1
        materials = (CriticalPoint([CPTerm(.05, .01, .5, .1)], epsilon_infinity=1.5),)
    profile = np.zeros(shape)
    profile[2, :, :, 3] = 1.
    return FDTD(Geometry(grid), materials=materials, dt=.0025, steps=16,
                source=CurrentSource(profile, [.001] * 16), material_ids=ids,
                boundaries=Boundaries(('periodic',) * 6))


def context():
    return SimpleNamespace(group=SimpleNamespace(role='field'),
                           solver_comm=SimpleNamespace(size=1, rank=0),
                           plan=SimpleNamespace(point_ids=(10,)))


class CrystalCoordinatePorts(unittest.TestCase):
    def test_port_workspace_reuses_outputs_without_overwriting_accepted_samples(self):
        import ctypes as ct
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            f = CoordinateEHField(context(), calculation(), Path(folder)/'field',
                                  points={10: (4, 2, 2)}, execution_mode='checked')
            stack.callback(f.close)
            port = f._local_state._port_workspace
            old = f.E
            expected = old.tobytes()
            addresses = []
            for _ in range(4):
                f.advance_owned([[.001, -.002, .003]])
                addresses.append(f._local_E.ctypes.data)
            self.assertIs(port, f._local_state._port_workspace)
            self.assertEqual(addresses[:2], addresses[2:])
            self.assertNotEqual(*addresses[:2])
            self.assertEqual(old.tobytes(), expected)
            accepted = f._local_E.tobytes(), f._local_volumes.tobytes()
            def fail(*args):
                ct.memset(args[6], 255, 24)
                ct.memset(args[7], 255, 8)
                return 4
            with patch.object(f, '_fn', fail), self.assertRaises(NumericalError):
                f.advance_owned([[.003, .002, .001]])
            self.assertEqual(accepted, (f._local_E.tobytes(), f._local_volumes.tobytes()))

    def test_diagnostics_follow_absolute_clock_independently_of_observations(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            def make(name, interval, analysis=1):
                field = CoordinateEHField(context(), calculation(), Path(folder)/name,
                    points={10: (4, 2, 2)}, execution_mode='checked',
                    diagnostic_interval_steps=interval, analysis_interval_steps=analysis)
                stack.callback(field.close)
                return field

            for bad in (True, 0, -1, 1.5, 2**31):
                with self.assertRaisesRegex(InputError, 'diagnostic_interval'):
                    make('bad', bad)
            ref, sampled = make('full', 1), make('sampled', 4, 3)
            for _ in range(6):
                for f in (ref, sampled):
                    f.advance_owned([[.001, -.002, .003]])
            saved = Path(folder)/'six.bin'
            sampled.checkpoint(saved)
            resumed = make('resume', 4, 3)
            for f in (ref, resumed):
                candidate = f.restore_candidate(saved, expected_step=6,
                    expected_A=sampled.A.tolist(), expected_E=sampled.E.tolist())
                if f is ref:
                    with self.assertRaisesRegex(InputError, 'diagnostic interval'):
                        candidate.stage()
                    candidate.discard()
                    continue
                candidate.stage()
                candidate.publish()
                f.step_index = 6
                f.A, f.E = sampled.A.copy(), sampled.E.copy()
            for _ in range(6):
                for f in (ref, sampled, resumed):
                    f.advance_owned([[.001, -.002, .003]])
                    self.assertEqual(f.gather_fields().tobytes(), ref.gather_fields().tobytes())
            self.assertEqual(list(resumed.analysis_steps), [9, 12])
            self.assertEqual(sampled.gather_work().tobytes(), ref.gather_work()[2::3].tobytes())
            self.assertEqual(sampled.gather_energy_balance().tobytes(), ref.gather_energy_balance()[::12].tobytes())
            self.assertEqual(resumed.gather_energy_balance().shape, (1, 7))

    def test_port_geometry_cache_tracks_indices_and_reuses_storage(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            def make(name, x):
                field = CoordinateEHField(context(), calculation(), Path(folder)/name,
                                          points={10: (x, 2, 2)}, execution_mode='checked')
                stack.callback(field.close)
                return field

            target, reference = make('target', 2), make('reference', 4)
            for field in (target, reference):
                field.advance_owned([[0., 0., 0.]])
            # Change the node in place without changing the count or pointer.
            target.indices[:] = reference.indices
            current = [[.001, -.002, .003]]
            for i in range(4):
                for f in (target, reference):
                    f.advance_owned(current)
                if not i:
                    size = target._local_state.numerical_state_bytes
                self.assertEqual(target._local_state.numerical_state_bytes, size)
                for key in ('A', 'E', 'volumes', 'work_history'):
                    self.assertEqual(np.asarray(getattr(target, key)).tobytes(),
                                     np.asarray(getattr(reference, key)).tobytes())
                self.assertEqual(target.gather_fields().tobytes(), reference.gather_fields().tobytes())

    def test_substep_mix_matches_individual_updates(self):
        with tempfile.TemporaryDirectory() as folder:
            with ExitStack() as stack:
                def make(mode):
                    f = CoordinateEHField(context(), calculation(), Path(folder)/mode,
                                          points={10: (4, 2, 2)}, execution_mode=mode)
                    stack.callback(f.close)
                    return f
                block, single = make('performance'), make('checked')
                now = np.array([[.001, -.002, .003]])
                previous = np.zeros_like(now)
                results = []
                for _ in range(4):
                    for i in range(3):
                        single.advance_owned(now + ((i + .5) / 3) * (now - previous))
                    result = block.advance_substeps(now, previous, field_steps=3,
                                                    current_policy='linear-extrapolation')
                    results.append((result, single.A.tobytes()))
                    self.assertEqual(block.E.tobytes(), single.E.tobytes())
                    now, previous = -now, now
                for result, expected in results:
                    self.assertEqual(result.tobytes(), expected)

    def test_performance_cp_matches_checked_and_restores_without_replay(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(InputError):
                CoordinateEHField(context(), calculation(), root/'invalid',
                                  points={10: (4, 2, 2)}, execution_mode='fast')
            self.assertFalse((root/'invalid').exists())
            with self.assertRaises(InputError):
                CoordinateEHField(context(), calculation(), root/'overlap',
                                  points={10: (7, 2, 2)}, execution_mode='performance')
            checked = CoordinateEHField(context(), calculation(), root/'checked',
                                        points={10: (4, 2, 2)}, execution_mode='checked')
            performance = CoordinateEHField(context(), calculation(), root/'performance',
                                            points={10: (4, 2, 2)}, execution_mode='performance')
            receiver = CoordinateEHField(context(), calculation(), root/'receiver',
                                         points={10: (4, 2, 2)}, execution_mode='performance')
            try:
                self.assertEqual(performance.manifest['execution_mode'], 'performance')
                self.assertEqual(performance._fn.__name__, 'sp_grid_session_crystal_step_performance')
                for _ in range(8):
                    checked.advance_owned([[.001, .002, .003]])
                    performance.advance_owned([[.001, .002, .003]])
                saved = root/'field.bin'
                performance.checkpoint(saved)
                rejected = checked.restore_candidate(saved, expected_step=8,
                    expected_A=performance.A.tolist(), expected_E=performance.E.tolist())
                with self.assertRaisesRegex(InputError, 'execution mode'):
                    rejected.stage()
                rejected.discard()
                old_workspace = receiver._local_state._port_workspace
                before = receiver.gather_fields()
                bad = receiver.restore_candidate(saved, expected_step=7,
                    expected_A=performance.A.tolist(), expected_E=performance.E.tolist())
                with self.assertRaises(InputError):
                    bad.stage()
                bad.discard()
                np.testing.assert_array_equal(before, receiver.gather_fields())
                candidate = receiver.restore_candidate(saved, expected_step=8,
                    expected_A=performance.A.tolist(), expected_E=performance.E.tolist())
                with patch.object(type(receiver), 'advance_owned', side_effect=AssertionError('replay')):
                    candidate.stage()
                    candidate.publish()
                receiver.step_index = 8
                receiver.A = performance.A.copy()
                receiver.E = performance.E.copy()
                for _ in range(8):
                    for field in (checked, performance, receiver):
                        field.advance_owned([[.002, .003, .004]])
                self.assertIsNot(receiver._local_state._port_workspace, old_workspace)
                for field in (performance, receiver):
                    np.testing.assert_array_equal(field.gather_fields(), checked.gather_fields())
                    np.testing.assert_array_equal(field.A, checked.A)
                    np.testing.assert_array_equal(field.work_history, checked.work_history)
            finally:
                checked.close()
                performance.close()
                receiver.close()

    @patch.dict('sys.modules', {'mpi4py': SimpleNamespace(MPI=SimpleNamespace(MIN='min'))})
    def test_mpi_execution_modes_must_agree_before_creating_state(self):
        ctx = context()
        ctx.solver_comm = SimpleNamespace(
            size=2, rank=1, allgather=lambda error: [None, error],
            bcast=lambda header, root: (1, False, 'checked', None),
            Bcast=lambda block, root: block.__setitem__(slice(None), [[4, 2, 2]]),
            Allreduce=lambda flags, totals, **kw: np.copyto(totals, flags))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'field'
            with self.assertRaisesRegex(InputError, 'execution modes'):
                CoordinateEHField(ctx, calculation(), target,
                                  points={10: (4, 2, 2)}, grid=(2, 1, 1))
            self.assertFalse(target.exists())

    def test_cp_work_restart_and_rejected_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            field = CoordinateEHField(context(), calculation(), Path(folder)/'a', points={10: (4, 2, 2)})
            other = CoordinateEHField(context(), calculation(), Path(folder)/'b', points={10: (4, 2, 2)})
            try:
                for _ in range(8):
                    field.advance_owned([[.001, .002, .003]])
                saved = Path(folder)/'field.bin'
                field.checkpoint(saved)
                before = other.gather_fields()
                bad = other.restore_candidate(saved, expected_step=7,
                    expected_A=field.A.tolist(), expected_E=field.E.tolist())
                with self.assertRaises(InputError):
                    bad.stage()
                bad.discard()
                np.testing.assert_array_equal(before, other.gather_fields())
                candidate = other.restore_candidate(saved, expected_step=8,
                    expected_A=field.A.tolist(), expected_E=field.E.tolist())
                candidate.stage()
                candidate.publish()
                other.step_index = 8
                other.A = field.A.copy()
                other.E = field.E.copy()
                for _ in range(8):
                    field.advance_owned([[.002, .003, .004]])
                    other.advance_owned([[.002, .003, .004]])
                np.testing.assert_array_equal(field.gather_fields(), other.gather_fields())
                np.testing.assert_array_equal(field.A, other.A)
                work = np.asarray(field.work_history)
                np.testing.assert_allclose(work[:, 0], work[:, 1], atol=1e-18, rtol=1e-14)
                self.assertGreater(np.max(np.abs(work)), 0.)
            finally:
                field.close()
                other.close()

    def test_zero_current_matches_uncoupled_uniform_and_nonuniform(self):
        for uniform in (False, True):
            with self.subTest(uniform=uniform), tempfile.TemporaryDirectory() as folder:
                calc = calculation(uniform=uniform)
                field = CoordinateEHField(context(), calc, Path(folder)/'field', points={10: (4, 2, 2)})
                independent = calc.new_state()
                try:
                    for _ in range(16):
                        field.advance_owned([[0., 0., 0.]])
                        independent.step()
                    np.testing.assert_array_equal(field.gather_fields(), independent.fields_split)
                finally:
                    field.close()
                    independent.close()

    def test_bad_current_and_material_overlap_preserve_state(self):
        with tempfile.TemporaryDirectory() as folder:
            calc = calculation()
            with self.assertRaises(InputError):
                CoordinateEHField(context(), calc, Path(folder)/'overlap', points={10: (7, 2, 2)})
            field = CoordinateEHField(context(), calc, Path(folder)/'field', points={10: (4, 2, 2)})
            try:
                original = field.gather_fields()
                for value in (float('nan'), float('inf')):
                    with self.assertRaises(InputError):
                        field.advance_owned([[value, 0., 0.]])
                    self.assertEqual(field.step_index, 0)
                    np.testing.assert_array_equal(original, field.gather_fields())
                field.advance_owned([[.001, 0., 0.]])
            finally:
                field.close()

    def test_missing_mpi_grid_is_rejected_before_creation(self):
        ctx = context()
        ctx.solver_comm.size = 2
        ctx.solver_comm.allgather = lambda v: [v, v]
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/'field'
            with self.assertRaises(InputError):
                CoordinateEHField(ctx, calculation(), dest, points={10: (4, 2, 2)})
            self.assertFalse(dest.exists())

    def test_uniform_nonzero_current_matches_half_edge_deposition(self):
        with tempfile.TemporaryDirectory() as folder:
            calc = calculation(uniform=True, cp=False)
            field = CoordinateEHField(context(), calc, Path(folder)/'field', points={10: (4, 2, 2)})
            control = calc.new_state()
            current = np.zeros((3, *calc.geometry.grid.counts[::-1]))
            vector = [.001, .002, .003]
            for d in range(3):
                for side in (0, 1):
                    edge = [4, 2, 2]
                    edge[d] -= side
                    current[d, edge[2], edge[1], edge[0]] += .5 * vector[d]
            try:
                for _ in range(16):
                    field.advance_owned([vector])
                    control.step(current=current)
                np.testing.assert_array_equal(field.gather_fields(), control.fields_split)
            finally:
                field.close()
                control.close()

    def test_old_port_protocol_rejected_before_field_initialization(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            with patch('salmonpy.coordinate_coupling.kernel_function', return_value=lambda: 1):
                with patch.object(FDTD, 'new_state') as initialize:
                    with self.assertRaises(InputError):
                        CoordinateEHField(context(), calculation(), Path(folder)/'field', points={10: (4, 2, 2)})
                    initialize.assert_not_called()

    def test_bad_grid_rejected_before_field_initialization(self):
        from unittest.mock import patch
        for grid in ((), (0, 1, 1), (2, 1, 1), (True, 1, 1)):
            with self.subTest(grid=grid), tempfile.TemporaryDirectory() as folder:
                with patch.object(FDTD, 'new_state') as initialize:
                    with self.assertRaises(InputError):
                        CoordinateEHField(context(), calculation(), Path(folder)/'field',
                                          points={10: (4, 2, 2)}, grid=grid)
                    initialize.assert_not_called()

    def test_history_transport_preserves_clock_maxima_work_and_rejects_nonfinite(self):
        import ctypes as c
        from salmonpy._material_handles import kernel_function
        fn = kernel_function('sp_grid_crystal_history_add', [c.c_int, c.c_int] + [c.c_void_p] * 4)
        first = np.ones((3, 33))
        first[:, 0] = [0., .1, .2]
        second = np.full((3, 33), 2.)
        second[:, 0] = first[:, 0]
        work = np.ones((2, 2))
        total = np.zeros_like(first)
        total_work = np.zeros_like(work)
        def call(values, initial):
            return fn(2, initial, values.ctypes.data, work.ctypes.data,
                      total.ctypes.data, total_work.ctypes.data)
        self.assertEqual(call(first, 1), 0)
        self.assertEqual(call(second, 0), 0)
        np.testing.assert_array_equal(total[:, 0], first[:, 0])
        np.testing.assert_array_equal(total[:, [8, 9, 25, 32]], 2.)
        np.testing.assert_array_equal(total[:, 1:8], 3.)
        np.testing.assert_array_equal(total_work, 2.)
        for value in (float('nan'), float('inf')):
            invalid = first.copy()
            invalid[-1, -1] = value
            self.assertNotEqual(call(invalid, 1), 0)
        self.assertEqual(call(first, 1), 0)
        wrong_clock = first.copy()
        wrong_clock[-1, 0] = 1.
        self.assertNotEqual(call(wrong_clock, 0), 0)

    def test_retile_donor_metadata_rejection_preserves_live_field(self):
        import json
        import zipfile
        from salmonpy.coordinate_coupling import _CoordinateRetileCandidate
        with tempfile.TemporaryDirectory() as folder:
            field = CoordinateEHField(context(), calculation(), Path(folder)/'field', points={10: (4, 2, 2)})
            try:
                for _ in range(8):
                    field.advance_owned([[.001, .002, .003]])
                path = Path(folder)/'source.bin'
                field.checkpoint(path)
                before = field.gather_fields()
                with zipfile.ZipFile(path) as archive:
                    members = {name: archive.read(name) for name in archive.namelist()}
                owner = SimpleNamespace(_tiled=True, calculation=field.calculation, A=field.A,
                                        manifest=field.manifest, execution_mode=field.execution_mode)
                other_mode = 'checked' if field.execution_mode == 'performance' else 'performance'
                for key, value, reason in [
                    ('execution_mode', other_mode, 'execution mode differs'),
                    ('global_indices', [[99, 2, 2]], 'point map differs'),
                    ('input_fingerprint', 'wrong', 'input differs'),
                    ('grid', [2, 1, 1], 'invalid coordinate donor Cartesian grid'),
                ]:
                    info = json.loads(members['coupling.json'])
                    info[key] = value
                    invalid = Path(folder)/(key+'.bin')
                    with zipfile.ZipFile(invalid, 'x') as archive:
                        for name, body in members.items():
                            archive.writestr(name, json.dumps(info) if name == 'coupling.json' else body)
                    candidate = _CoordinateRetileCandidate(owner, [invalid], 8, field.A.tolist(), field.E.tolist())
                    with self.assertRaisesRegex(InputError, reason):
                        candidate.stage()
                    candidate.discard()
                    np.testing.assert_array_equal(before, field.gather_fields())
            finally:
                field.close()

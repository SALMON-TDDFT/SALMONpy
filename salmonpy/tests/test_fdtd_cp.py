"""Critical-point (CP) block in the nonuniform tensor LD FDTD kernel."""
import ctypes as c
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from salmonpy.critical_point import CPTerm, CriticalPoint
from salmonpy.errors import InputError
from unittest import mock

from salmonpy.fdtd import (FDTD, Boundaries, CurrentSource, Dielectric, FDTDState, Impulse, PlaneWave,
                           SalmonExecutable)
from salmonpy.subpixel import SubpixelSmoothing, _material_data
from salmonpy.geometry import Geometry, Grid
from salmonpy.ld import LDState, LDStateConfig, LDTensorModelConfig, LorentzDrude

REFERENCE_PATH = Path(__file__).with_name('data') / 'ld_bitwise_reference.json'
STEPS = 400
_PLAN = {'schema': 'salmonpy.local-grid-plan/1',
         'coordinates': [[-512, -384, -256, -192, -128, -64, 0, 64, 128, 192, 256, 384, 512],
                         [-128, 0, 128], [-128, 0, 128]]}


def ld_material():
    return LorentzDrude(plasma_frequency=.4, strength=[.8, .2], resonance=[.6, 0.], damping=[.1, .05],
                        epsilon_infinity=2.)


def cp_material():
    """Passive model with a b != 0 Lorentz-like term and a Drude term."""
    return CriticalPoint([CPTerm(.05, .01, .5, .1), CPTerm(.1, 0., 0., .05)], epsilon_infinity=1.5)


def slab(material, steps=STEPS):
    """The LD slab of test_fdtd.test_owned_steps_input_and_reference, scalar material, longer run."""
    grid = Grid.from_local_plan(_PLAN)
    shape = (3, 2, 2, 12)
    ids = np.zeros(shape, dtype=np.int64)
    ids[:, :, :, 5:7] = 1
    profile = np.zeros(shape)
    profile[1, :, :, 3] = 1.
    samples = np.zeros(steps)
    samples[:4] = [.001, -.002, .001, 0.]
    return FDTD(Geometry(grid), materials=(material,), dt=.05, steps=steps,
                boundaries=Boundaries(('pml', 'pml', 'periodic', 'periodic', 'periodic', 'periodic')),
                source=CurrentSource(profile, samples), material_ids=ids,
                pml_thickness=((128, 128), (0, 0), (0, 0)))


def toolchain_identity():
    try:
        compiler = subprocess.run(['gfortran', '--version'], capture_output=True, text=True,
                                  encoding='utf-8', check=True).stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        compiler = 'unknown'
    return {'sys.platform': sys.platform, 'machine': platform.machine(), 'compiler': compiler}


def run_ld_reference(folder):
    """E/H full-array SHA256 and save-file SHA256 after STEPS LD steps."""
    with slab(ld_material()).new_state() as state:
        for _ in range(STEPS):
            state.step()
        fields = state.fields_split
        state.save_checkpoint(Path(folder) / 'ld')
    payload = (Path(folder) / 'ld' / 'state.bin').read_bytes()
    return {'steps': STEPS,
            'E_sha256': hashlib.sha256(np.ascontiguousarray(fields[:6]).tobytes()).hexdigest(),
            'H_sha256': hashlib.sha256(np.ascontiguousarray(fields[6:]).tobytes()).hexdigest(),
            'save_sha256': hashlib.sha256(payload).hexdigest()}


def _electric(fields):
    split = np.asarray(fields)
    return split[0:6:2] + split[1:6:2]


class CPKernelTest(unittest.TestCase):
    def test_ld_only_bitwise_unchanged(self):
        reference = json.loads(REFERENCE_PATH.read_text(encoding='utf-8'))
        identity = toolchain_identity()
        if reference['toolchain'] != identity:
            self.skipTest(f"bitwise LD reference recorded with {reference['toolchain']}, running {identity}")
        with tempfile.TemporaryDirectory() as folder:
            actual = run_ld_reference(folder)
        self.assertEqual(actual, reference['result'])

    def test_cp_b0_matches_ld_fdtd(self):
        ld = ld_material()
        cp = CriticalPoint.from_lorentz_drude(ld)
        results = []
        for material in (ld, cp):
            with slab(material).new_state() as state:
                if material is cp:
                    self.assertEqual(state._lib.sp_grid_session_energy_applicable(state._handle), 0)
                else:
                    self.assertEqual(state._lib.sp_grid_session_energy_applicable(state._handle), 1)
                for _ in range(STEPS):
                    state.step()
                results.append(_electric(state.fields_split))
        scale = np.max(np.abs(results[0]))
        self.assertGreater(scale, 0.)
        self.assertLessEqual(np.max(np.abs(results[1] - results[0])), 1e-12 * scale)

    def test_cp_plus_not_positive_rejected(self):
        calculation = slab(cp_material())
        state = FDTDState.__new__(FDTDState)
        coords, probe = state._allocate(calculation)
        nm, poles, arrays, profile, thickness, cp = state._material_parameters()
        self.assertIsNotNone(cp)
        ncp, cp_arrays = cp
        cp_arrays = [v.copy() for v in cp_arrays]
        cp_arrays[1][0, 0] = -1e3  # b: bypasses CriticalPoint passivity, direct C entry
        create = state._lib.sp_grid_session_create_cp
        create.restype = c.c_int
        create.argtypes = state._lib.sp_grid_session_create.argtypes + [c.c_int] + [c.c_void_p] * 4
        handle = c.c_void_p()
        code = create(*calculation.geometry.grid.counts, calculation.dt, *(v.ctypes.data for v in coords),
                      probe.ctypes.data, nm, poles, arrays[0].size, *(v.ctypes.data for v in arrays),
                      calculation.tensor_rtol, calculation.tensor_maxiter, profile.size, profile.ctypes.data,
                      thickness.ctypes.data, calculation.pml_order, calculation.pml_reflection, c.byref(handle),
                      *(v.ctypes.data for v in state._buffers), state._fields.ctypes.data,
                      ncp, *(v.ctypes.data for v in cp_arrays))
        self.assertEqual(code, 5)
        self.assertFalse(handle)
        error = FDTDState._cp_plus_error(state._lib, calculation.dt, arrays[5], ncp, cp_arrays)
        self.assertIsInstance(error, InputError)
        self.assertRegex(str(error), 'smaller dt')
        self.assertRegex(str(error), 'eigenvalue')
        self.assertIsNone(FDTDState._cp_plus_error(state._lib, calculation.dt, arrays[5], ncp, cp[1]))

    def test_cp_save_load_resume(self):
        calculation = slab(cp_material())
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with calculation.new_state() as control:
                for _ in range(STEPS):
                    control.step()
                expected = control.fields_split
                histories = [control.history, control.material_history]
            with calculation.new_state() as first:
                for _ in range(STEPS // 2):
                    first.step()
                first.save_checkpoint(folder / 'half')
            payload = (folder / 'half' / 'state.bin').read_bytes()
            self.assertIn(b'cp1', payload[-200000:])
            with FDTDState.from_checkpoint(folder / 'half') as resumed:
                self.assertEqual(resumed.step_number, STEPS // 2)
                self.assertEqual(resumed._lib.sp_grid_session_energy_applicable(resumed._handle), 0)
                for _ in range(STEPS - STEPS // 2):
                    resumed.step()
                self.assertEqual(resumed.fields_split.tobytes(), expected.tobytes())
                self.assertEqual(resumed.history.tobytes(), histories[0].tobytes())
                self.assertEqual(resumed.material_history.tobytes(), histories[1].tobytes())

    def test_local_current_updates_charge_on_both_ends(self):
        from dataclasses import replace
        calc = slab(ld_material(), 8)
        profile = np.zeros((3, 2, 2, 12))
        # Cross a periodic seam and the graded x spacing. The next edge is empty.
        profile[1, 0, 1, 4] = profile[0, 0, 0, 4] = 1.e-6
        samples = np.array([1., 0., -1., 0., -1., 1., 0., 0.])
        fixed = replace(calc, source=CurrentSource(profile, samples))
        empty = replace(calc, source=CurrentSource(np.zeros_like(profile), samples))
        with fixed.new_state() as a, empty.new_state() as b:
            for sample in samples:
                a.step()
                b.step(current=profile * sample)
                self.assertEqual(a.fields_split.tobytes(), b.fields_split.tobytes())
                self.assertAlmostEqual(b.source_history[-1, 3], 0., delta=1.e-14)
            self.assertGreater(np.max(np.abs(b.fields_split)), 0.)

    def test_ld_active_edges_cached(self):
        from dataclasses import replace
        calc = slab(ld_material())
        empty = replace(calc, material_ids=np.zeros_like(calc.material_ids))
        with calc.new_state() as state, empty.new_state() as vacuum, tempfile.TemporaryDirectory() as tmp:
            edge = calc.material_ids == 1
            cells = np.logical_or.reduce([edge[d] | np.roll(edge[d], 1, axis=2-d) for d in range(3)])
            # Four 3-component channels per pole, plus one shared index.
            expected = vacuum.numerical_state_bytes + (12 + 4 * 3 * 8 * 2) * np.count_nonzero(cells)
            self.assertEqual(state.numerical_state_bytes, expected)
            path = Path(tmp) / 'initial'
            state.save_checkpoint(path)
            with FDTDState.from_checkpoint(path) as resumed:
                for _ in range(8):
                    state.step()
                    resumed.step()
                self.assertEqual(state.fields_split.tobytes(), resumed.fields_split.tobytes())
                self.assertEqual(state.numerical_state_bytes, expected)
                self.assertEqual(resumed.numerical_state_bytes, expected)

    def test_cp_storage_bytes_include_cp_state(self):
        # Dielectric with the same background has the same LD layout (one zero pole).
        with slab(Dielectric(epsilon=1.5)).new_state() as plain, slab(cp_material()).new_state() as cp:
            ncp = 2
            coefficients = 8 * ncp * 8
            self.assertEqual(cp.numerical_state_bytes - plain.numerical_state_bytes, coefficients)
            plain.step()
            cp.step()
            owner = cp.calculation.material_ids == 1
            active = np.logical_or.reduce([owner[d] | np.roll(owner[d], 1, axis=2-d) for d in range(3)])
            self.assertLess(np.count_nonzero(active), active.size)
            states = np.count_nonzero(active) * (4 * 3 * ncp * 8 + 3 * 4)
            self.assertEqual(cp.numerical_state_bytes - plain.numerical_state_bytes, states + coefficients)

    def test_cp_checkpoint_lower_bound_tamper_rejected(self):
        import struct
        calculation = slab(cp_material())
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with calculation.new_state() as state:
                for _ in range(3):
                    state.step()
                state.save_checkpoint(folder / 'saved')
            for name, rank in (('cp_a', 2), ('cp_p', 6)):
                bad = folder / ('bad-' + name)
                shutil.copytree(folder / 'saved', bad)
                payload = bytearray((bad / 'state.bin').read_bytes())
                tag = payload.index(b'SALMONPY_COORDINATE_FDTD_CP_cp1')
                position = tag + 32 + 4  # tag, ncp
                if name == 'cp_p':
                    for _ in range(8):  # skip the eight (ncp,nm) arrays: flag, limits(2,2), data
                        flag, l1, u1, l2, u2 = struct.unpack_from('=5i', payload, position)
                        self.assertEqual(flag, 1)
                        position += 4 * 5 + 8 * (u1 - l1 + 1) * (u2 - l2 + 1)
                flag, lower, upper = struct.unpack_from('=3i', payload, position)
                self.assertEqual((flag, lower), (1, 1))
                # Same extent, lower bound shifted to 0.
                struct.pack_into('=2i', payload, position + 4, lower - 1, upper - 1)
                (bad / 'state.bin').write_bytes(payload)
                manifest = json.loads((bad / 'checkpoint.json').read_text(encoding='utf-8'))
                manifest['files']['state.bin'] = {'sha256': hashlib.sha256(payload).hexdigest(),
                                                  'size': len(payload)}
                (bad / 'checkpoint.json').write_text(json.dumps(manifest), encoding='utf-8')
                with self.subTest(array=name, rank=rank), self.assertRaises((ValueError, RuntimeError)):
                    with FDTDState.from_checkpoint(bad):
                        pass
            with FDTDState.from_checkpoint(folder / 'saved') as restored:
                self.assertEqual(restored.step_number, 3)

    def test_cp_mpi_tiles(self):
        mpirun = shutil.which('mpirun')
        try:
            import mpi4py  # noqa: F401
        except ImportError:
            self.skipTest('mpi4py is not installed')
        if mpirun is None:
            self.skipTest('mpirun is not available')
        from _subprocess import run_source_python
        from salmonpy.fdtd import _worker_environment
        script = Path(__file__).resolve().parents[2] / 'tools' / 'test_fdtd_cp_mpi.py'
        calculation = slab(cp_material())
        with calculation.new_state() as serial:
            for _ in range(STEPS):
                serial.step()
            expected = serial.fields_split
        scale = np.max(np.abs(expected))
        with tempfile.TemporaryDirectory() as folder:
            outputs = {}
            for ranks, grid, retile in ((1, '1 1 1', None), (2, '2 1 1', '1 2 1')):
                target = Path(folder) / f'ranks-{ranks}'
                command = [mpirun, '-n', str(ranks), sys.executable, str(script), str(target), '--grid', *grid.split()]
                if retile:
                    command += ['--retile-grid', *retile.split()]
                env = _worker_environment(1, local_ranks=ranks)
                done = run_source_python(command, capture_output=True, text=True, timeout=900, env=env)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                with np.load(target / 'fields.npz', allow_pickle=False) as data:
                    outputs[ranks] = data['fields'].copy()
                    if retile:
                        self.assertTrue(bool(data['retiled']))
                    # energy-balance columns are NaN on the MPI public views as well
                    for key, column in (('material_history', 4), ('balance_history', 5), ('source_history', 2)):
                        self.assertTrue(np.all(np.isnan(data[key][:, column])), key)
                        self.assertTrue(np.all(np.isfinite(np.delete(data[key], column, axis=1))), key)
                if retile:
                    with np.load(target / 'half' / 'observations.npz', allow_pickle=False) as data:
                        for key, column in (('material_history', 4), ('balance_history', 5), ('source_history', 2)):
                            self.assertTrue(np.all(np.isnan(data[key][:, column])), key)
                            self.assertTrue(np.all(np.isfinite(np.delete(data[key], column, axis=1))), key)
        self.assertLessEqual(np.max(np.abs(outputs[2] - outputs[1])), 1e-12 * scale)
        self.assertLessEqual(np.max(np.abs(outputs[1] - expected)), 1e-12 * scale)


def two_region_slab(materials, steps=STEPS):
    """Material 1 in cells 3-4 and material 2 in cells 7-8 of the slab geometry."""
    base = slab(materials[0], steps)
    ids = np.zeros(base.material_ids.shape, dtype=np.int64)
    ids[:, :, :, 3:5] = 1
    ids[:, :, :, 7:9] = 2
    return FDTD(base.geometry, materials=tuple(materials), dt=base.dt, steps=steps, boundaries=base.boundaries,
                source=base.source, material_ids=ids, pml_thickness=base.pml_thickness)


class CPIntegrationTest(unittest.TestCase):
    def test_material_work_balance_and_direct_restart(self):
        # CP exchange includes reversible storage: do not label it all as heat.
        with tempfile.TemporaryDirectory() as folder:
            calculation = slab(cp_material(), steps=80)
            with calculation.new_state() as state:
                for _ in range(40):
                    state.step()
                path = state.save_checkpoint(Path(folder) / 'saved')
                for _ in range(40):
                    state.step()
                full = state.work_balance_history.copy()
                self.assertFalse(state.energy_balance_applicable)
                self.assertTrue(np.isfinite(full).all())
                self.assertLess(np.max(np.abs(full[:, -1])), 1e-9)
                self.assertGreater(np.max(np.abs(full[:, 2])), 1e-8)
                fields = state.fields_split.copy()
            with FDTDState.from_checkpoint(path) as resumed:
                for _ in range(40):
                    resumed.step()
                np.testing.assert_array_equal(resumed.work_balance_history, full)
                np.testing.assert_array_equal(resumed.fields_split, fields)

    def test_mixed_ld_and_cp_materials(self):
        ld1 = ld_material()
        ld2 = LorentzDrude(plasma_frequency=.3, strength=[.5, .3], resonance=[.45, 0.], damping=[.08, .04],
                           epsilon_infinity=1.7)
        cp2 = CriticalPoint.from_lorentz_drude(ld2)
        self.assertTrue(all(t.b == 0. for t in cp2.config.terms))
        runs = []
        for second in (ld2, cp2):
            with two_region_slab((ld1, second)).new_state() as state:
                self.assertEqual(state.energy_balance_applicable, second is ld2)
                for _ in range(STEPS):
                    state.step()
                runs.append((state.history[:, 2:5].copy(), _electric(state.fields_split)))
        scale = np.max(np.abs(runs[0][0]))
        self.assertGreater(scale, 0.)
        self.assertLessEqual(np.max(np.abs(runs[1][0] - runs[0][0])), 1e-12 * scale)
        field_scale = np.max(np.abs(runs[0][1]))
        self.assertLessEqual(np.max(np.abs(runs[1][1] - runs[0][1])), 1e-12 * field_scale)

    def test_cp_energy_balance_marked_not_applicable(self):
        material = FDTDState.material_history_columns.index('energy_balance_error')
        balance = FDTDState.balance_history_columns.index('energy_balance_error')
        source = FDTDState.source_history_columns.index('energy_balance_without_boundary_work')
        self.assertEqual(source, 2)
        with slab(cp_material(), 60).new_state() as state:
            for _ in range(60):
                state.step()
            self.assertIs(state.energy_balance_applicable, False)
            for history, column in ((state.material_history, material), (state.balance_history, balance),
                                    (state.source_history, source)):
                self.assertTrue(np.all(np.isnan(history[:, column])))
                others = np.delete(history, column, axis=1)
                self.assertTrue(np.all(np.isfinite(others)))
            self.assertGreater(np.max(np.abs(state.material_history[:, 3])), 0.)
        with slab(ld_material(), 60).new_state() as state:
            for _ in range(60):
                state.step()
            self.assertIs(state.energy_balance_applicable, True)
            self.assertTrue(np.all(np.isfinite(state.material_history)))
            self.assertTrue(np.all(np.isfinite(state.balance_history)))
            self.assertTrue(np.all(np.isfinite(state.source_history)))

    def test_cp_energy_balance_not_applicable_after_resume(self):
        material = FDTDState.material_history_columns.index('energy_balance_error')
        with tempfile.TemporaryDirectory() as folder:
            with slab(cp_material(), 40).new_state() as state:
                for _ in range(20):
                    state.step()
                state.save_checkpoint(Path(folder) / 'ck')
            with FDTDState.from_checkpoint(Path(folder) / 'ck') as resumed:
                self.assertIs(resumed.energy_balance_applicable, False)
                resumed.step()
                self.assertTrue(np.all(np.isnan(resumed.material_history[:, material])))
                self.assertEqual(len(resumed.material_history), 22)

    def test_unchecked_nonpassive_cp_rejected_by_fdtd_states(self):
        # min Im epsilon = -1.47: passivity_check=False must not reach a native session
        bad = CriticalPoint([CPTerm(1., -.5, .1, .01)], epsilon_infinity=1.5, passivity_check=False)
        with self.assertRaisesRegex(InputError, 'not passive'):
            slab(bad, 50)
        # a calculation whose materials were swapped after validation is rechecked by the state
        calculation = slab(cp_material(), 50)
        object.__setattr__(calculation, 'materials', (bad.config,))
        with self.assertRaisesRegex(InputError, 'not passive'):
            FDTDState(calculation)
        with self.assertRaisesRegex(InputError, 'not passive'):
            calculation.new_state()

    def test_unchecked_nonpassive_cp_rejected_by_mpi_state(self):
        try:
            import mpi4py  # noqa: F401
        except ImportError:
            self.skipTest('mpi4py is not installed')
        from _subprocess import run_source_python
        from salmonpy.fdtd import _worker_environment
        script = (
            'import sys\n'
            'from mpi4py import MPI\n'
            'from salmonpy.critical_point import CPTerm, CriticalPoint\n'
            'from salmonpy.errors import InputError\n'
            'sys.path.insert(0, sys.argv[1])\n'
            'from test_fdtd_cp import cp_material, slab\n'
            'bad = CriticalPoint([CPTerm(1., -.5, .1, .01)], epsilon_infinity=1.5, passivity_check=False)\n'
            'calculation = slab(cp_material(), 50)\n'
            "object.__setattr__(calculation, 'materials', (bad.config,))\n"
            'try:\n'
            '    calculation.new_state(comm=MPI.COMM_WORLD, grid=(1, 1, 1))\n'
            "    print('ACCEPTED')\n"
            'except InputError as exc:\n'
            "    print('REJECTED', exc)\n")
        done = run_source_python([sys.executable, '-c', script, str(Path(__file__).resolve().parent)],
                                 capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn('REJECTED', done.stdout, done.stdout + done.stderr)
        self.assertIn('not passive', done.stdout)

    def test_cp_rejected_on_unsupported_paths(self):
        cp = cp_material()
        grid = Grid((4, 4, 4), (1., 1., 1.))
        pulse_source = PlaneWave(__import__('salmonpy.fields', fromlist=['AcosPulse']).AcosPulse(.001, 1., .1), 0, -1.5)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'run'
            executable = object.__new__(SalmonExecutable)
            with self.assertRaisesRegex(InputError, 'FDTDState'):
                executable.run(slab(cp), target)
            self.assertFalse(target.exists())
            # uniform-grid namelist path and embedded coupled stepping both start from a uniform-grid FDTD
            for material in (cp, cp.config):
                with self.assertRaisesRegex(InputError, 'FDTDState'):
                    FDTD(Geometry(grid), (material,), .001, 2, source=pulse_source)
                with self.assertRaisesRegex(InputError, 'FDTDState'):
                    FDTD(Geometry(grid), (material,), .001, 2, source=Impulse(), smoothing=SubpixelSmoothing(.5))
        # subpixel smoothing on the coordinate grid
        base = slab(cp)
        with self.assertRaisesRegex(InputError, 'FDTDState'):
            FDTD(base.geometry, materials=(cp,), dt=base.dt, steps=base.steps, boundaries=base.boundaries,
                 source=base.source, material_ids=base.material_ids, pml_thickness=base.pml_thickness,
                 smoothing=SubpixelSmoothing(.5))
        for material in (cp, cp.config):
            with self.assertRaisesRegex(InputError, 'FDTDState'):
                _material_data(material)
            # point LD state and tensor material specifications
            with self.assertRaisesRegex(InputError, 'FDTDState'):
                LDState(material, .05, (0., 0., 0.))
            with self.assertRaisesRegex(InputError, 'FDTDState'):
                LorentzDrude.from_config(material)
        with self.assertRaisesRegex(InputError, 'FDTDState'):
            LDStateConfig(cp.config, .05, (0., 0., 0.))
        with self.assertRaisesRegex(InputError, 'FDTDState'):
            LDTensorModelConfig(component=cp.config)
        with self.assertRaisesRegex(InputError, 'FDTDState'):
            FDTD(Geometry(grid), (LDTensorModelConfig(component=cp.config),), .001, 2, source=Impulse())

    def test_cp_checkpoint_metadata(self):
        cp = cp_material()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with slab(cp, 20).new_state() as state:
                state.step()
                state.save_checkpoint(folder / 'cp')
            with slab(ld_material(), 20).new_state() as state:
                state.step()
                state.save_checkpoint(folder / 'ld')
            metadata = json.loads((folder / 'cp' / 'checkpoint.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['cp_materials'], [
                {'material': 1, 'terms': [[t.a, t.b, t.resonance, t.damping] for t in cp.config.terms],
                 'epsilon_infinity': cp.config.epsilon_infinity,
                 'valid_frequency_range': cp.config.valid_frequency_range}])
            self.assertNotIn('cp_materials', json.loads((folder / 'ld' / 'checkpoint.json').read_text(encoding='utf-8')))
            # metadata that disagrees with the input is rejected
            metadata['cp_materials'][0]['terms'][0][0] *= 2
            (folder / 'cp' / 'checkpoint.json').write_text(json.dumps(metadata), encoding='utf-8')
            with self.assertRaises(InputError):
                FDTDState.from_checkpoint(folder / 'cp')

    def test_histories_readable_after_close(self):
        for material, applicable in ((ld_material(), True), (cp_material(), False)):
            with slab(material, 10).new_state() as state:
                state.step()
            self.assertIs(state.energy_balance_applicable, applicable)
            for history, column in ((state.material_history, 4), (state.balance_history, 5),
                                    (state.source_history, 2)):
                self.assertEqual(history.shape[0], 2)
                self.assertEqual(bool(np.all(np.isnan(history[:, column]))), not applicable)
                self.assertTrue(np.all(np.isfinite(np.delete(history, column, axis=1))))
            self.assertEqual(state.history.shape, (2, 10))

    def test_cp_observations_file_marks_energy_balance_nan(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            calculation = slab(cp_material(), 40)
            with calculation.new_state() as control:
                for _ in range(40):
                    control.step()
                expected = control.fields_split
                expected_history = (control.material_history.copy(), control.balance_history.copy(),
                                    control.source_history.copy())
            with calculation.new_state() as state:
                for _ in range(20):
                    state.step()
                state.save_checkpoint(folder / 'ck')
            with np.load(folder / 'ck' / 'observations.npz', allow_pickle=False) as data:
                for key, column in (('material_history', 4), ('balance_history', 5), ('source_history', 2)):
                    self.assertTrue(np.all(np.isnan(data[key][:, column])))
                    self.assertTrue(np.all(np.isfinite(np.delete(data[key], column, axis=1))))
                self.assertTrue(np.all(np.isfinite(data['history'])))
            with FDTDState.from_checkpoint(folder / 'ck') as resumed:
                for _ in range(20):
                    resumed.step()
                self.assertEqual(resumed.fields_split.tobytes(), expected.tobytes())
                self.assertEqual(resumed.material_history.tobytes(), expected_history[0].tobytes())
                self.assertEqual(resumed.balance_history.tobytes(), expected_history[1].tobytes())
                self.assertEqual(resumed.source_history.tobytes(), expected_history[2].tobytes())
            # NaN anywhere else (or a finite value in a marked column) is rejected
            for key, column in (('history', 3), ('material_history', 2), ('material_history', 4),
                                ('source_history', 1), ('source_history', 2)):
                bad = folder / f'bad-{key}-{column}'
                shutil.copytree(folder / 'ck', bad)
                with np.load(bad / 'observations.npz', allow_pickle=False) as data:
                    arrays = {k: data[k].copy() for k in data.files}
                marked = (key, column) in (('material_history', 4), ('source_history', 2))
                arrays[key][:, column] = 1. if marked else np.nan
                np.savez(bad / 'observations.npz', **arrays)
                from salmonpy.preparation import _hash
                record = json.loads((bad / 'checkpoint.json').read_text(encoding='utf-8'))
                digest, size = _hash(bad / 'observations.npz')
                record['files']['observations.npz'] = {'sha256': digest, 'size': size}
                (bad / 'checkpoint.json').write_text(json.dumps(record), encoding='utf-8')
                with self.assertRaises(InputError):
                    FDTDState.from_checkpoint(bad)

    def test_cp_plus_error_end_to_end_uses_state_library(self):
        calculation = slab(cp_material(), 10)
        original = FDTDState._material_parameters

        def tampered(self):
            result = list(original(self))
            ncp, arrays = result[5]
            arrays = [v.copy() for v in arrays]
            arrays[1][0, 0] = -1e3  # b: bypasses CriticalPoint passivity validation
            result[5] = (ncp, tuple(arrays))
            return tuple(result)

        with mock.patch.object(FDTDState, '_material_parameters', tampered):
            with self.assertRaisesRegex(InputError, 'smaller dt'):
                FDTDState(calculation)

    def test_cp_plus_error_queries_the_given_library(self):
        calculation = slab(cp_material(), 10)
        with calculation.new_state() as state:
            _, _, arrays, _, _, cp = state._material_parameters()
            seen = []

            class Library:
                def __getattr__(self, name):
                    seen.append(name)
                    return getattr(state._lib, name)

            self.assertIsNone(FDTDState._cp_plus_error(Library(), calculation.dt, arrays[5], *cp))
            self.assertEqual(seen, ['sp_grid_cp_plus_eigenvalue'])


def _validation_tool():
    """tools/validate_cp_fdtd.py, the physical-validation helpers shared with the recorded run."""
    import importlib.util
    path = Path(__file__).resolve().parents[2] / 'tools' / 'validate_cp_fdtd.py'
    spec = importlib.util.spec_from_file_location('validate_cp_fdtd', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CPPhysicalValidationTest(unittest.TestCase):
    """Brief thresholds of Task 7; heavier sweeps are recorded by tools/validate_cp_fdtd.py."""

    @classmethod
    def setUpClass(cls):
        cls.tool = _validation_tool()

    def test_discrete_susceptibility_passive(self):
        # Every catalog CP candidate at the dt it uses in test_cp_long_run_stable and
        # test_cp_slab_fresnel: 0.99 x the accepted dt on the 2 nm one-dimensional grid; also the
        # 1 nm grid of the recorded Fresnel run.
        tool = self.tool
        for identifier in tool.CANDIDATES:
            material = tool.candidate(identifier)
            for dt in (tool.LONG_RUN_FRACTION * tool.accepted_dt(material.config, tool.slab_grid(dx)[1])
                       for dx in (2., 1.)):
                with self.subTest(candidate=identifier, dt=dt):
                    result = tool.discrete_passivity(material, dt, points=20001)
                    self.assertEqual(result['points'], 20001)
                    self.assertGreaterEqual(result['min_imag_chi_d'], -1e-12)
                    self.assertLessEqual(result['max_relative_difference'], 1e-10)

    def test_discrete_susceptibility_detects_sign_error(self):
        # The phasor solve is sensitive to the d (b) channel and to the frequency mapping.
        tool = self.tool
        material = tool.candidate(tool.FRESNEL_CANDIDATE)
        dt = tool.accepted_dt(material.config, tool.slab_grid(2.0)[1])
        omega = np.linspace(.05, .2, 7)
        chi = tool.discrete_susceptibility(material.config, dt, omega)
        flipped = tool.discrete_susceptibility(material.config, dt, omega, b_sign=-1.)
        exact = material.permittivity(tool.mapped_frequency(omega, dt)) - material.config.epsilon_infinity
        self.assertLessEqual(np.max(np.abs(chi - exact) / np.maximum(1., np.abs(exact))), 1e-10)
        self.assertGreater(np.max(np.abs(flipped - exact) / np.maximum(1., np.abs(exact))), 1e-2)

    def test_cp_homogeneous_medium_matches_mapped_permittivity(self):
        # Fully periodic uniform CP medium driven by a uniform current: H stays zero and the
        # FDTD E update reduces to the single-cell material ODE. epsilon_d(omega) from the
        # ratio to a vacuum run equals CriticalPoint.permittivity at Omega=(2/dt)tan(omega dt/2).
        tool = self.tool
        cases = ((cp_material(), .05, 30000, .4, .3, np.array([.1, .3, .45, .5, .55, .8])),
                 (tool.candidate(tool.FRESNEL_CANDIDATE), .05, 60000, None, None, None))
        for material, dt, steps, carrier, width, omega in cases:
            with self.subTest(material=material.config.epsilon_infinity):
                result = tool.homogeneous_response(material, dt, steps, carrier=carrier, width=width, omega=omega)
                self.assertEqual(result['max_abs_H'], 0.)
                self.assertEqual(result['max_spatial_spread_E'], 0.)
                self.assertLessEqual(result['tail_ratio'], 1e-10)
                self.assertLessEqual(result['max_relative_error'], 1e-6)
                # A sign error in the d*(E^{n+1}-E^n) channel would be visible by orders of magnitude.
                self.assertGreater(result['min_relative_difference_b_flipped'], 1e-3)

    @unittest.skipUnless(os.environ.get('SALMONPY_RUN_CP_PHYSICS') == '1',
                         'manual CP physical-observable validation')
    def test_cp_slab_fresnel(self):
        tool = self.tool
        result = tool.fresnel_slab(tool.candidate(tool.FRESNEL_CANDIDATE), dx_nm=2.0, end_time=550.)
        self.assertEqual(result['thickness_nm'], 20.)
        self.assertEqual((result['energies_ev'][0], result['energies_ev'][-1]), (1.5, 3.5))
        self.assertLessEqual(result['max_abs_error_R'], .01)
        self.assertLessEqual(result['max_abs_error_T'], .01)

    @unittest.skipUnless(os.environ.get('SALMONPY_RUN_CP_PHYSICS') == '1',
                         'manual CP long-run validation')
    def test_cp_long_run_stable(self):
        tool = self.tool
        for identifier in tool.CANDIDATES:
            with self.subTest(candidate=identifier):
                result = tool.long_run(tool.candidate(identifier), steps=20000)
                self.assertEqual(result['steps'], 20000)
                self.assertEqual(result['dt_fraction_of_accepted'], .99)
                self.assertTrue(result['finite'])
                self.assertTrue(result['envelope_nonincreasing'], result['block_maxima'])
                self.assertLess(result['block_maxima'][-1], result['block_maxima'][0])

    def test_accepted_dt_matches_solver(self):
        # accepted_dt mirrors the solver rule: dt below the vacuum limit times sqrt(min(1, eps_inf)).
        tool = self.tool
        for identifier in (tool.FRESNEL_CANDIDATE, 'cu-johnson-1972'):
            with self.subTest(candidate=identifier):
                accepted, rejected = tool.solver_accepts(tool.candidate(identifier), (.999, 1.001))
                self.assertTrue(accepted)
                self.assertFalse(rejected)


class CPGuideExampleTest(unittest.TestCase):
    """The complete Au example of the Japanese and English CP guide sections runs as written."""

    def test_guide_example_runs(self):
        import contextlib
        import io
        import re
        root = Path(__file__).resolve().parents[1]
        for name in ('FDTD_MATERIALS.md', 'FDTD_MATERIALS.en.md'):
            text = (root / name).read_text(encoding='utf-8')
            blocks = [b for b in re.findall(r'```python\n(.*?)```', text, re.S) if "cp_model('drude+3cp-free-phase')" in b]
            self.assertEqual(len(blocks), 1, name)
            out = io.StringIO()
            with self.subTest(guide=name), contextlib.redirect_stdout(out):
                exec(compile(blocks[0], name, 'exec'), {'__name__': 'guide_example'})
            self.assertEqual(out.getvalue().split(), ['drude+3cp-free-phase', 'True', 'False', 'True'])

    def test_guide_fit_example_runs(self):
        # the fitting snippet runs as written, except starts=8 -> starts=1 to keep the test short
        import contextlib
        import io
        import re
        import warnings
        root = Path(__file__).resolve().parents[1]
        snippets = {}
        for name in ('FDTD_MATERIALS.md', 'FDTD_MATERIALS.en.md'):
            text = (root / name).read_text(encoding='utf-8')
            blocks = [b for b in re.findall(r'```python\n(.*?)```', text, re.S) if 'fit_critical_point(' in b]
            self.assertEqual(len(blocks), 1, name)
            self.assertIn('starts=8', blocks[0])
            snippets[name] = blocks[0]
        if importlib.util.find_spec('scipy') is None:
            # Optional fit extra: both guide blocks are checked above; running them needs SciPy.
            self.skipTest('optional SciPy fitting')
        for name, snippet in snippets.items():
            out = io.StringIO()
            with self.subTest(guide=name), contextlib.redirect_stdout(out), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                exec(compile(snippet.replace('starts=8', 'starts=1'), name, 'exec'), {'__name__': 'guide_fit'})
            passive, rms = out.getvalue().split()
            self.assertEqual(passive, 'True')
            self.assertLess(float(rms), 0.2)


if __name__ == '__main__':
    unittest.main()

"""Synthetic harmonic models; no QE process or electronic calculation."""
import unittest
from unittest.mock import patch
import numpy as np

try:
    import ase
    import phonopy
except ImportError:
    ase = phonopy = None


@unittest.skipIf(ase is None or phonopy is None, 'optional ASE/phonopy dependencies')
class ThermalDisorderTests(unittest.TestCase):
    def model(self, mass=10.0):
        from ase import Atoms
        from salmonpy.thermal_disorder import PhononModel
        # Diatomic harmonic dimer repeated periodically, three rigid translations.
        from phonopy import Phonopy
        from phonopy.structure.atoms import PhonopyAtoms
        cell = PhonopyAtoms(symbols=['Si', 'Si'], masses=[mass, mass],
                            cell=np.eye(3)*5, scaled_positions=[[0,0,0],[.4,0,0]])
        ph = Phonopy(cell, np.eye(3, dtype=int), primitive_matrix=np.eye(3), is_symmetry=False)
        fc = np.empty((2,2,3,3))
        for i in range(2):
            for j in range(2):
                fc[i,j] = (1 if i == j else -1)*np.diag([1., 2., 3.])
        ph.force_constants = fc
        return PhononModel.from_phonopy(ph, provenance={'program':'synthetic'}), ph

    def test_analytic_covariance_quantum_classical_and_zero_point(self):
        from salmonpy.thermal_disorder import harmonic_sample
        model, ph = self.model()
        for temp in (0., 300.):
            for quantum in (True, False):
                with self.subTest(temp=temp, quantum=quantum):
                    result = harmonic_sample(model, temperature_k=temp, quantum=quantum, seed=7)
                    freq = model.frequencies_thz
                    omega = 2*np.pi*1e12*freq
                    variance = 1.054571817e-34/(2*1.66053906660e-27*omega)*1e20
                    if quantum and temp:
                        variance /= np.tanh(1.054571817e-34*omega/(2*1.380649e-23*temp))
                    if not quantum:
                        variance = 1.380649e-23*temp/(1.66053906660e-27*omega**2)*1e20
                    expected = np.diag(variance/(2*10.))
                    np.testing.assert_allclose(result.report['thermal_covariance_angstrom2'][0], expected, rtol=2e-14, atol=1e-20)
                    np.testing.assert_allclose(result.atoms.positions.sum(axis=0), model.atoms.positions.sum(axis=0), atol=2e-15)
        self.assertEqual(len(model.excluded_modes), 3)
        self.assertEqual(ph.force_constants.tobytes(), self.model()[1].force_constants.tobytes())

    def test_samples_independent_and_phonopy_thermal_covariance(self):
        from salmonpy.thermal_disorder import harmonic_sample
        model, ph = self.model()
        first = harmonic_sample(model, temperature_k=300, seed=21)
        repeated = harmonic_sample(model, temperature_k=300, seed=21)
        np.testing.assert_array_equal(first.atoms.positions, repeated.atoms.positions)
        first.atoms.positions[:] = 0
        self.assertFalse(np.array_equal(first.atoms.positions, repeated.atoms.positions))
        pristine = model.atoms
        pristine.positions[:] = 9
        self.assertFalse(np.array_equal(model.atoms.positions, pristine.positions))
        # Independent phonopy covariance, same commensurate Gamma mesh.
        ph.init_random_displacements()
        ph.random_displacements.run_correlation_matrix(300)
        expected = ph.random_displacements.uu[0,0]
        np.testing.assert_allclose(repeated.report['thermal_covariance_angstrom2'][0], expected, rtol=2e-6, atol=1e-12)
        samples = np.array([harmonic_sample(model, temperature_k=300, seed=i).atoms.positions-model.atoms.positions for i in range(1000)])
        measured = np.mean(samples[:,0,:,None]*samples[:,0,None,:], axis=0)
        np.testing.assert_allclose(np.diag(measured), np.diag(expected), rtol=.12)

    def test_invalid_temperature_unstable_modes_and_nontranslation_zero(self):
        from salmonpy.errors import InputError
        from salmonpy.thermal_disorder import PhononModel, harmonic_sample
        model, ph = self.model()
        for value in (-1, float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises(InputError):
                harmonic_sample(model, temperature_k=value, seed=1)
        ph.force_constants *= -1
        with self.assertRaisesRegex(InputError, 'unstable'):
            PhononModel.from_phonopy(ph)
        ph.force_constants[:] = 0
        with self.assertRaisesRegex(InputError, 'translation'):
            PhononModel.from_phonopy(ph)

    def test_structure_import_does_not_wrap_and_checks_correspondence(self):
        import tempfile
        from pathlib import Path
        from ase.io import write
        from salmonpy.thermal_disorder import import_displaced_structure
        from salmonpy.errors import InputError
        model, _ = self.model()
        atoms = model.atoms
        atoms.positions[1,0] += 6
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'zg.extxyz'
            write(path, atoms)
            source = {'program':'ZG.x','version':'test','inputs_sha256':'a'*64}
            result = import_displaced_structure(path, reference=model, source=source)
            np.testing.assert_allclose(result.atoms.positions, atoms.positions)
            self.assertGreater(result.report['actual_second_moment_angstrom2'][1][0][0], 30)
            self.assertEqual(result.report['provenance'], model.provenance)
            atoms.set_cell(np.eye(3)*6)
            write(path, atoms)
            with self.assertRaisesRegex(InputError, 'cell'):
                import_displaced_structure(path, reference=model, source=source)

    def test_import_has_no_process_or_compilation_side_effect(self):
        import importlib
        import salmonpy.thermal_disorder as module
        with patch('subprocess.run', side_effect=AssertionError('no process on import')):
            importlib.reload(module)

    def test_periodic_chain_commensurate_modes_and_unequal_masses(self):
        from phonopy import Phonopy
        from phonopy.structure.atoms import PhonopyAtoms
        from salmonpy.thermal_disorder import PhononModel, harmonic_sample
        cell = PhonopyAtoms(symbols=['Si'], masses=[28.], cell=np.eye(3)*3,
                            scaled_positions=[[0,0,0]])
        ph = Phonopy(cell, [4,1,1], primitive_matrix=np.eye(3), is_symmetry=False)
        fc = np.zeros((4,4,3,3))
        for i in range(4):
            fc[i,i] = 2*np.diag([1.,2.,3.])
            fc[i,(i-1)%4] = -np.diag([1.,2.,3.])
            fc[i,(i+1)%4] = -np.diag([1.,2.,3.])
        ph.force_constants = fc
        model = PhononModel.from_phonopy(ph)
        self.assertEqual(len(model.frequencies_thz), 9)
        result = harmonic_sample(model, temperature_k=300, seed=1)
        ph.init_random_displacements()
        ph.random_displacements.run_correlation_matrix(300)
        expected = np.array([ph.random_displacements.uu[i,i] for i in range(4)])
        np.testing.assert_allclose(result.report['thermal_covariance_angstrom2'], expected, rtol=2e-6, atol=1e-12)
        # Mass dependence and rigid-translation removal remain correct for isotopes.
        dimer, original = self.model()
        original.supercell.masses = [10., 20.]
        unequal = PhononModel.from_phonopy(original)
        sample = harmonic_sample(unequal, temperature_k=300, seed=1)
        change = sample.atoms.positions-unequal.atoms.positions
        np.testing.assert_allclose((change*unequal.atoms.get_masses()[:,None]).sum(axis=0), 0, atol=2e-14)

    def test_nonfinite_force_constants_and_native_inputs_rejected(self):
        from salmonpy.thermal_disorder import PhononModel, _kernel
        from salmonpy.errors import InputError
        model, ph = self.model()
        for invalid in (np.nan, np.inf, -np.inf):
            fc = ph.force_constants.copy()
            fc[0,0,0,0] = invalid
            ph.force_constants = fc
            with self.assertRaises(InputError):
                PhononModel.from_phonopy(ph)
        # Direct ABI checks: every mode element is checked by a scalar IEEE inquiry.
        frequencies = np.ones(1)
        masses = np.ones(1)
        modes = np.ones((3,1,1), order='F')
        coefficients = np.ones(1)
        u = np.empty((3,1), order='F')
        covariance = np.empty((3,3,1), order='F')
        actual = np.empty_like(covariance)
        for invalid in (np.nan, np.inf):
            modes[2,0,0] = invalid
            with self.assertRaises(InputError):
                _kernel().call('sp_thermal_displacement', 1, 1, frequencies.ctypes.data,
                               masses.ctypes.data, modes.ctypes.data, coefficients.ctypes.data,
                               300., 1, u.ctypes.data, covariance.ctypes.data, actual.ctypes.data)

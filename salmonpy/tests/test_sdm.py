"""Synthetic SDM gauge/sign invariants; no external executable or GS."""
import unittest
import numpy as np
from salmonpy.errors import InputError
from salmonpy.thermal_disorder import _smooth_modes, _optimize_mode_signs


class SDMKernelTests(unittest.TestCase):
    def test_gauge_phase_degeneracy_and_eigenproblem_preservation(self):
        rng=np.random.default_rng(12)
        basis=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))[0]
        frequency=np.array([1.,1.,2.,3.])
        canonical, metrics=_smooth_modes(frequency,basis)
        rotation=np.eye(4,dtype=complex)
        rotation[:2,:2]=np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)))[0]
        rotation[2,2]=np.exp(.7j)
        rotation[3,3]=np.exp(-.9j)
        changed=basis@rotation
        second, _=_smooth_modes(frequency,changed)
        np.testing.assert_allclose(canonical,second,atol=2e-13)
        aligned, metrics=_smooth_modes(frequency,changed,reference=basis)
        np.testing.assert_allclose(aligned,basis,atol=2e-13)
        self.assertLess(metrics[0],1e-13)
        self.assertLess(metrics[1],1e-13)
        # Close but distinct frequencies cannot be rotated by this tolerance.
        separate=np.array([1.,1.+1e-6,2.,3.])
        aligned, metrics=_smooth_modes(separate,changed,reference=basis,tolerance=1e-10)
        projector=abs(changed.conj().T@aligned)
        np.testing.assert_allclose(projector,np.eye(4),atol=2e-13)
        self.assertLess(metrics[1],1e-13)

        # Non-origin multi-atom C-type -> periodic phase conversion is checked
        # independently, not only with a monatomic origin cell.
        from salmonpy.thermal_disorder import _kernel
        n = 6
        f = np.arange(1., n+1)
        modes = np.asfortranarray(np.linalg.qr(rng.normal(size=(n,n))
                                             + 1j*rng.normal(size=(n,n)))[0])
        tau = np.asfortranarray([[0., .3], [0., .2], [0., .1]])
        qp = np.array([.25, .125, .375])
        ref = np.zeros((n,n), dtype=complex, order='F')
        aligned = np.empty_like(ref)
        features = np.empty_like(ref)
        metrics = np.empty(3)
        _kernel().call('sp_sdm_features', n, f.ctypes.data, modes.ctypes.data,
                       qp.ctypes.data, tau.ctypes.data, ref.ctypes.data, 0,
                       1e-10, 300., 1, aligned.ctypes.data, features.ctypes.data,
                       metrics.ctypes.data)
        phases = np.repeat(np.exp(2j*np.pi*(qp @ tau)), 3)
        expected, _ = _smooth_modes(f, phases[:, None]*modes)
        np.testing.assert_allclose(aligned, expected, atol=2e-13)
        omega = 2*np.pi*1e12*f
        variance = 1.054571817e-34/(2*1.66053906660e-27*omega)*1e20
        variance /= np.tanh(1.054571817e-34*omega/(2*1.380649e-23*300))
        np.testing.assert_allclose(features, expected*np.sqrt(variance), atol=2e-13)

    def test_complex_pair_synthesis_matches_published_equation_two(self):
        from salmonpy.thermal_disorder import _kernel

        # Two primitive atoms with unequal masses and a complex mode basis.
        # The four translations include sine and cosine phases; a monatomic
        # real-basis variance check alone cannot distinguish a pi/4 rotation.
        rng = np.random.default_rng(52)
        n = 6
        ncell = 4
        ns = 2 * ncell
        qpoints = np.asfortranarray([[0.25], [0.0], [0.0]])
        basis = np.linalg.qr(
            rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        )[0]
        amplitudes = np.arange(1.0, n + 1) / 10
        features = np.asfortranarray((basis * amplitudes)[..., None])
        signs = np.asfortranarray([[1], [-1], [1], [1], [-1], [1]], dtype=np.int32)
        lattice = np.zeros((3, ns), order='F')
        lattice[0] = np.tile(np.arange(ncell), 2)
        mapping = np.repeat([1, 2], ncell).astype(np.int32)
        masses = np.array([12.0, 28.0])
        full = np.zeros((3, 3, ns), order='F')
        displacement = np.empty((3, ns), order='F')
        thermal = np.empty((3, 3, 2), order='F')
        sampled = np.empty_like(thermal)
        stats = np.empty(2)
        originals = [x.copy() for x in (features, signs, lattice, masses)]

        _kernel().call(
            'sp_sdm_displace', n, 1, ncell, ns,
            qpoints.ctypes.data, features.ctypes.data, signs.ctypes.data,
            lattice.ctypes.data, mapping.ctypes.data, masses.ctypes.data,
            full.ctypes.data, displacement.ctypes.data, thermal.ctypes.data,
            sampled.ctypes.data, stats.ctypes.data,
        )

        expected = np.zeros_like(displacement)
        rotated = np.zeros_like(displacement)
        for atom in range(ns):
            primitive = mapping[atom] - 1
            phase = np.exp(2j * np.pi * (qpoints[:, 0] @ lattice[:, atom]))
            modes = features[3 * primitive:3 * primitive + 3, :, 0]
            weighted = phase * modes * signs[:, 0]
            scale = 2 / np.sqrt(ncell * masses[primitive])
            expected[:, atom] = scale * weighted.real.sum(axis=1)
            rotated[:, atom] = scale * (
                weighted * (1 + 1j) / np.sqrt(2)
            ).real.sum(axis=1)
        np.testing.assert_allclose(displacement, expected, rtol=2e-14, atol=2e-16)
        self.assertGreater(np.linalg.norm(displacement - rotated), 0.01)
        for primitive in range(2):
            values = expected[:, primitive * ncell:(primitive + 1) * ncell]
            np.testing.assert_allclose(
                sampled[:, :, primitive], values @ values.T / ncell,
                rtol=2e-14, atol=2e-16,
            )
        for current, original in zip((features, signs, lattice, masses), originals):
            np.testing.assert_array_equal(current, original)

    def objective(self, features, signs, floor):
        n, _, nq=features.shape
        den=np.zeros((n,n))
        num=np.zeros((n,n))
        for q in range(nq):
            for j in range(n):
                den+=np.real(np.outer(features[:,j,q].conj(),features[:,j,q]))
                for k in range(j+1,n):
                    num+=np.real(np.outer(features[:,j,q].conj(),features[:,k,q]))*signs[j,q]*signs[k,q]
        return np.sum(abs(num)/np.maximum(abs(den),floor*np.max(abs(den))))

    def test_sign_search_matches_direct_objective_and_repeats_independently(self):
        rng=np.random.default_rng(7)
        features=rng.normal(size=(3,3,8))+1j*rng.normal(size=(3,3,8))
        original=features.copy()
        previous=float('inf')
        for sweeps in (0,1,2,10):
            signs, stats=_optimize_mode_signs(features,seed=21,max_sweeps=sweeps,denominator_floor=1e-6)
            self.assertLessEqual(stats[1],previous+1e-10)
            self.assertLessEqual(stats[1],stats[0]+1e-10)
            self.assertAlmostEqual(stats[1],self.objective(features,signs,1e-6),places=9)
            self.assertTrue(np.isin(signs,[-1,1]).all())
            previous=stats[1]
        repeated, _=_optimize_mode_signs(features,seed=21,max_sweeps=10,denominator_floor=1e-6)
        np.testing.assert_array_equal(repeated,signs)
        np.testing.assert_array_equal(features,original)

    def test_invalid_basis_nonfinite_modes_and_seed_rejected(self):
        for modes in (np.zeros((3,3)),np.full((3,3),np.nan),np.full((3,3),np.inf)):
            with self.assertRaises(InputError):
                _smooth_modes([1,2,3],modes)
        with self.assertRaises(InputError):
            _smooth_modes([2,1,3],np.eye(3))
        for value in (np.nan,np.inf):
            with self.assertRaises(InputError):
                _optimize_mode_signs(np.full((3,3,4),value))
        for options in ({'seed':-1},{'max_sweeps':-1},{'denominator_floor':0}):
            with self.assertRaises(InputError):
                _optimize_mode_signs(np.ones((3,3,4)),**options)


try:
    import phonopy
    import ase
except ImportError:
    phonopy = ase = None


@unittest.skipIf(phonopy is None or ase is None, 'optional ASE/phonopy dependencies')
class SDMStructureTests(unittest.TestCase):
    def model(self, size):
        from phonopy import Phonopy
        from phonopy.structure.atoms import PhonopyAtoms
        from salmonpy.thermal_disorder import PhononModel
        cell = PhonopyAtoms(symbols=['Si'], masses=[28.], cell=np.eye(3)*3,
                            scaled_positions=[[0, 0, 0]])
        ph = Phonopy(cell, [size]*3, primitive_matrix=np.eye(3), is_symmetry=False)
        coordinates = np.rint(ph.supercell.scaled_positions*size).astype(int) % size
        lookup = {tuple(x): i for i, x in enumerate(coordinates)}
        fc = np.zeros((size**3, size**3, 3, 3))
        spring = np.diag([1., 2., 3.])
        for i, coord in enumerate(coordinates):
            fc[i, i] = 6*spring
            for axis in range(3):
                for direction in (-1, 1):
                    neighbor = coord.copy()
                    neighbor[axis] = (neighbor[axis]+direction) % size
                    fc[i, lookup[tuple(neighbor)]] -= spring
        ph.force_constants = fc
        return PhononModel.from_phonopy(ph), ph

    def test_four_cubed_pair_covariance_and_owned_reproducible_structure(self):
        from salmonpy.thermal_disorder import special_displacement
        model, ph = self.model(4)
        first = special_displacement(model, temperature_k=300, seed=17)
        # The model owns its force constants and geometry after construction.
        ph.force_constants[:] = 0
        repeated = special_displacement(model, temperature_k=300, seed=17)
        np.testing.assert_array_equal(first.atoms.positions, repeated.atoms.positions)
        self.assertEqual(first.report['paired_q_count'], 28)
        self.assertEqual(first.report['self_inverse_q_count'], 8)
        target = np.array(first.report['b_thermal_covariance_angstrom2'])[0]
        actual = np.array(first.report['actual_primitive_second_moment_angstrom2'])[0]
        np.testing.assert_allclose(np.diag(actual), np.diag(target), rtol=2e-13)
        self.assertGreater(first.report['omitted_self_inverse_trace_fraction'], 0)
        self.assertLess(first.report['omitted_self_inverse_trace_fraction'], 1)
        self.assertLessEqual(first.report['final_objective'], first.report['initial_objective'])
        classical_zero = special_displacement(model, temperature_k=0, quantum=False)
        np.testing.assert_array_equal(classical_zero.atoms.positions, model.atoms.positions)
        quantum_zero = special_displacement(model, temperature_k=0, quantum=True)
        self.assertGreater(np.linalg.norm(quantum_zero.atoms.positions-model.atoms.positions), 0)
        np.testing.assert_allclose((first.atoms.positions-model.atoms.positions).sum(axis=0), 0, atol=1e-12)
        first.atoms.positions[:] = 0
        self.assertFalse(np.array_equal(first.atoms.positions, repeated.atoms.positions))

    def test_small_cell_and_invalid_configuration_are_rejected(self):
        from salmonpy.thermal_disorder import special_displacement, harmonic_sample
        model, _ = self.model(2)
        with self.assertRaisesRegex(InputError, 'harmonic_sample'):
            special_displacement(model, temperature_k=300)
        self.assertGreater(np.linalg.norm(harmonic_sample(model, temperature_k=300, seed=1).atoms.positions
                                          - model.atoms.positions), 0)
        for options in ({'restarts': 0}, {'seed': -1}, {'temperature_k': np.nan},
                        {'denominator_floor': 0}, {'quantum': 'yes'}):
            args = {'temperature_k': 300, **options}
            with self.assertRaises(InputError):
                special_displacement(model, **args)

import unittest
import numpy as np
from salmonpy.coupling_energy import energy_balance, material_work, directional_fluence, wave_fluence


class CouplingEnergyTests(unittest.TestCase):
    def test_functional_and_field_closure(self):
        r = energy_balance(10, 2, 5, 2, xc_name='PBE', electronic=2,
                           electronic_kind='functional', field_change=1, other_outgoing=0)
        self.assertEqual(r['field_budget_residual'], 0)
        self.assertEqual(r['electronic_minus_work'], 0)

    def test_tbmbj_and_unknown(self):
        for xc in ('TB-mBJ', 'tmbj', 'MGGA_X_TB09', 'Libxc MGGA_X_TB09', 'unidentified'):
            r = energy_balance(10, 2, 5, 3, xc_name=xc, electronic=9,
                               electronic_kind='unknown')
            self.assertIsNone(r['electronic_minus_work'])
            self.assertEqual(r['flux_minus_work'], 0)
            self.assertEqual(r['electronic_status'], 'unknown' if xc == 'unidentified' else 'not_applicable')
        r = energy_balance(10, 2, 5, 3, xc_name='TB-mBJ', electronic=9, electronic_kind='functional')
        self.assertEqual(r['electronic_status'], 'not_applicable')

    def test_distinct_reference_and_mismatch(self):
        r = energy_balance(10, 1, 7, 2, xc_name='LDA', electronic=4,
                           electronic_kind='functional', vacuum_transmitted=8)
        self.assertEqual(r['T'], .7)
        self.assertEqual(r['T_vacuum_normalized'], .875)
        self.assertEqual(r['electronic_to_work_ratio'], 2)
        self.assertIsNone(r['field_budget_residual'])

    def test_work_and_direction(self):
        j = np.ones((2, 2, 3)); e = j.copy(); e[1] *= -1
        np.testing.assert_allclose(material_work(j, e, [1, 2], [1, 3]), [12, -12])
        a = np.zeros((3, 3, 3)); a[:, :, 2] = np.arange(3)
        e = np.zeros_like(a); e[:, :, 2] = 1
        f, b = directional_fluence(a, e, 1, 1, 1, light_speed=1)
        np.testing.assert_allclose(b, 0)
        self.assertAlmostEqual(wave_fluence(f, 1, light_speed=1), 2/(4*np.pi))
        with self.assertRaises(ValueError):
            material_work(j, e, [1, 2], [1, 3])
        with self.assertRaises(ValueError):
            energy_balance(1, 0, float('nan'), 0, xc_name='PBE')

    def test_partial_field_budget_and_missing_electronic(self):
        r = energy_balance(10, 2, 5, 2, xc_name='PBE',
                           electronic_kind='functional', field_change=1)
        self.assertEqual(r['field_change'], 1)
        self.assertIsNone(r['other_outgoing'])
        self.assertIsNone(r['field_budget_residual'])
        self.assertEqual(r['electronic_status'], 'unavailable')
        self.assertIsNone(r['electronic_minus_work'])
        with self.assertRaises(ValueError):
            energy_balance(10, 2, 5, 2, xc_name='PBE', field_change=float('nan'))
        with self.assertRaises(ValueError):
            energy_balance([10], [2], [5], [2], xc_name='PBE')

    def test_nonfinite_derived_values_and_invalid_index(self):
        with self.assertRaises(ValueError):
            energy_balance(1e-300, 1e300, 0, 0, xc_name='PBE')
        a = np.zeros((2, 3, 3))
        with self.assertRaises(ValueError):
            directional_fluence(a, a, 1, 1, 1.5)

"""Material-aware fit planning and explicit comparison, without adoption."""
import hashlib
from dataclasses import asdict
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from salmonpy.optical_fit import plan_optical_fit, fit_optical_candidates
from salmonpy.errors import InputError


class OpticalFitSelectionTests(unittest.TestCase):
    def test_planning_needs_no_calculation(self):
        with patch('salmonpy.ld._handles_api', side_effect=AssertionError('kernel loaded')):
            metal = plan_optical_fit(material_kind='metal', band_ev=[1.5, 6.])
            self.assertEqual(metal['suggested_families'], ['cp', 'ld'])
            self.assertTrue(metal['suggest_drude'])
            gap = plan_optical_fit(material_kind='gapped', band_ev=[1., 6.],
                                   edge_in_band=True, tail='urbach')
            self.assertEqual(gap['suggested_families'], ['cl', 'tl'])
            zero = plan_optical_fit(material_kind='gapped', band_ev=[1., 6.],
                                    edge_in_band=True, tail='zero')
            self.assertEqual(zero['suggested_families'][0], 'tl')
            transparent = plan_optical_fit(material_kind='gapped', band_ev=[1., 3.],
                                           edge_in_band=False)
            self.assertEqual(transparent['suggested_families'], ['ld'])
            doped = plan_optical_fit(material_kind='gapped', band_ev=[1., 6.],
                                     edge_in_band=True, free_carriers=True)
            self.assertTrue(doped['combined_model_required'])
            self.assertEqual(doped['suggested_families'], [])
            self.assertFalse(metal['automatic_adoption'])
        metal['suggested_families'].clear()
        self.assertEqual(plan_optical_fit(material_kind='metal', band_ev=[1., 3.])['suggested_families'], ['cp', 'ld'])

    def test_bad_plans_rejected(self):
        for kwargs in (
            {'material_kind': 'mteal', 'band_ev': [1., 3.]},
            {'material_kind': 'metal', 'band_ev': [3., 1.]},
            {'material_kind': 'metal', 'band_ev': [1., float('nan')]},
            {'material_kind': 'gapped', 'band_ev': [1., 3.]},
            {'material_kind': 'metal', 'band_ev': [1., 3.], 'free_carriers': 'no'},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(InputError):
                plan_optical_fit(**kwargs)

    def test_real_fit_failure_continuation_and_no_adoption(self):
        from salmonpy.ld import LorentzDrude
        from salmonpy import optical_materials
        source = Path(str(optical_materials._root().joinpath('catalog.json')))
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        model = LorentzDrude(plasma_frequency=1., strength=[.2], resonance=[.15], damping=[.03],
                             epsilon_infinity=1.)
        omega = np.linspace(.04, .3, 301)
        epsilon = model.permittivity(omega)
        plan = plan_optical_fit(material_kind='metal', band_ev=[1., 9.])
        cases = [
            {'id': 'failed', 'family': 'cl', 'fit': {}},
            {'id': 'lorentz', 'family': 'ld',
             'initial': asdict(model.config),
             'fit': dict(poles=1, units='atomic_gaussian', drude=False,
                         epsilon_infinity=1., starts=1, max_iterations=30, rtol=.01)},
        ]
        result = fit_optical_candidates(omega, epsilon, plan=plan, cases=cases,
                                        windows_ev={'low': [1.1, 2.], 'high': [6., 8.]})
        self.assertEqual(result['candidates'][0]['status'], 'failed')
        fitted = result['candidates'][1]
        self.assertEqual(fitted['status'], 'fitted')
        self.assertTrue(fitted['advisories'])
        self.assertLess(fitted['measured']['relative_rms'], .001)
        self.assertIn('low', fitted['windows'])
        self.assertIn('shape_reference', fitted)
        self.assertFalse(result['automatic_adoption'])
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), before)
        with self.assertRaises(InputError):
            fit_optical_candidates(omega, epsilon, plan=plan, cases=cases + [cases[0]], windows_ev={})

    def test_cp_unit_mismatch_is_recorded_before_optimizer(self):
        from salmonpy.ld import LorentzDrude
        model = LorentzDrude(plasma_frequency=1., strength=[.2], resonance=[.15], damping=[.03])
        w = np.linspace(.05, .2, 10)
        plan = plan_optical_fit(material_kind='metal', band_ev=[1., 6.])
        with patch('salmonpy.critical_point_fit.fit_critical_point') as fit:
            result = fit_optical_candidates(w, model.permittivity(w), plan=plan,
                cases=[{'id': 'wrong-unit', 'family': 'cp', 'fit': {'units': 'ev'}}], windows_ev={})
            fit.assert_not_called()
        self.assertEqual(result['candidates'][0]['status'], 'failed')
        self.assertIn('units must be au', result['candidates'][0]['error'])

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'optional SciPy fitting')
    def test_existing_cp_tl_cl_dispatch(self):
        from salmonpy.band_edge import BandEdge, BandOscillator
        w = np.linspace(.04, .3, 40)
        initial = dict(gap=.06, epsilon_infinity=1.,
                       oscillators=[dict(amplitude=.01, resonance=.15, damping=.03)],
                       quadrature_order=32, units='au')
        target = BandEdge('tl', gap=.06, epsilon_infinity=1.,
                          oscillators=[BandOscillator(.01, .15, .03)]).permittivity(w)
        plan = plan_optical_fit(material_kind='gapped', band_ev=[1., 9.], edge_in_band=True)
        cases = [
            {'id': 'tl', 'family': 'tl', 'initial': initial,
             'fit': {'starts': 1, 'max_evaluations': 5}},
            {'id': 'cl', 'family': 'cl',
             'initial': dict(initial, edge_width=.1, urbach_energy=.004),
             'fit': {'starts': 1, 'max_evaluations': 5}},
            {'id': 'cp', 'family': 'cp',
             'initial': dict(epsilon_infinity=1., units='au',
                             terms=[dict(a=.0015, b=0., resonance=.15, damping=.03)]),
             'fit': dict(terms=1, drude=False, units='au', starts=1,
                         max_iterations=5, minimum_epsilon_infinity=1.)},
        ]
        result = fit_optical_candidates(w, target, plan=plan, cases=cases, windows_ev={})
        for row in result['candidates']:
            with self.subTest(family=row['family']):
                self.assertEqual(row['status'], 'fitted', row.get('error'))
                self.assertIn('term_count', row)
                if row['family'] in ('tl', 'cl'):
                    self.assertIn('quadrature_check', row)

    def test_example_plan_only_never_loads_material(self):
        import contextlib
        import io
        from salmonpy.examples.optical_fit_selection import main
        with patch('sys.argv', ['optical_fit_selection']), \
             patch('salmonpy.optical_materials.load_material', side_effect=AssertionError('material loaded')), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            main()
        self.assertIn('suggested_families', output.getvalue())

    def test_plan_displays_actual_cases_and_mismatch_before_any_fit(self):
        import contextlib
        import io
        import json
        import tempfile
        from salmonpy.examples._inputs import read_example
        from salmonpy.examples.optical_fit_selection import main
        document = read_example('optical_fit_selection')
        document['parameters']['plan'].update(
            material_kind='gapped', edge_in_band=True, free_carriers=False
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.json'
            path.write_text(json.dumps(document), encoding='utf-8')
            with patch('sys.argv', ['sample', '--input', str(path)]), \
                 patch('salmonpy.optical_materials.load_material', side_effect=AssertionError('data loaded')), \
                 patch('salmonpy.optical_fit._fit_case', side_effect=AssertionError('fit started')), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                main()
        review = json.loads(output.getvalue())
        self.assertEqual(review['suggested_families'], ['cl', 'tl'])
        self.assertEqual([case['family'] for case in review['cases']], ['cp', 'ld'])
        self.assertTrue(all(case['fit']['drude'] for case in review['cases']))
        self.assertTrue(all(case['advisories'] for case in review['cases']))
        self.assertEqual(review['material'], 'ag-johnson-1972')
        self.assertEqual(review['windows_ev'], document['parameters']['windows_ev'])
        self.assertEqual(review['cases'][0]['fit'], document['parameters']['cases'][0]['fit'])

    def test_bilingual_listing_reports_adopted_models(self):
        import contextlib
        import io
        import re
        from importlib.resources import files
        from salmonpy.optical_materials import list_materials

        ids = [row['id'] for row in list_materials()]
        for guide in ('OPTICAL_DATA.md', 'OPTICAL_DATA.en.md'):
            text = files('salmonpy').joinpath(guide).read_text(encoding='utf-8')
            first = re.search(r'```python\n(.*?)```', text, re.S).group(1)
            listing = first.split('\ndata = load_material(', 1)[0]
            with contextlib.redirect_stdout(io.StringIO()) as output:
                exec(compile(listing, guide, 'exec'), {})
            self.assertEqual([line.split()[0] for line in output.getvalue().splitlines()], ids)
            self.assertIn('ag-johnson-1972 cp8-refit-20261209', output.getvalue())
            self.assertIn('tio2-siefke-2016 cl4-urbach-20261209', output.getvalue())

    def test_error_regions_have_neutral_names_and_distinguish_missing_samples(self):
        from salmonpy.ld import LorentzDrude
        model = LorentzDrude(plasma_frequency=1., strength=[.2],
                             resonance=[.15], damping=[.03])
        omega = np.array([.04, .08, .12, .16])
        target = model.permittivity(omega) + 1j * np.array([.1, .2, .3, .4])
        plan = plan_optical_fit(material_kind='metal', band_ev=[1., 5.])
        case = {'id': 'known-errors', 'family': 'ld', 'fit': {'drude': True}}
        for upper, below, above in ((None, None, None), (2.5, 2, 2), (5., 4, 0), (.5, 0, 4)):
            with self.subTest(transparent_max_ev=upper), \
                 patch('salmonpy.optical_fit._fit_case', return_value=(model, {})):
                options = {} if upper is None else {'transparent_max_ev': upper}
                result = fit_optical_candidates(omega, target, plan=plan, cases=[case],
                    windows_ev={'high_frequency': [3., 5.], 'empty': [6., 7.]}, **options)
                row = result['candidates'][0]
                self.assertEqual(row['status'], 'fitted', row.get('error'))
                high = row['windows']['high_frequency']
                self.assertEqual(high['samples'], 2)
                self.assertAlmostEqual(high['max_abs_imag_error'], .4)
                self.assertNotIn('high_energy_max_abs_imag_error', high)
                self.assertNotIn('low_energy_max_abs_imag_error', high)
                self.assertEqual(row['windows']['empty']['status'], 'no_samples')
                self.assertIsNone(row['windows']['empty']['max_abs_imag_error'])
                total = row['measured']
                self.assertAlmostEqual(total['max_abs_imag_error'], .4)
                if upper is None:
                    self.assertNotIn('transparent_region', total)
                    self.assertNotIn('above_transparent_region', total)
                else:
                    self.assertAlmostEqual(total['transparent_max_energy_au'], upper / 27.211386245988)
                    for key, count in [('transparent_region', below), ('above_transparent_region', above)]:
                        region = total[key]
                        self.assertEqual(region['samples'], count)
                        if count == 0:
                            self.assertEqual(region['status'], 'no_samples')
                            self.assertIsNone(region['max_abs_imag_error'])
                        else:
                            self.assertEqual(region['status'], 'available')
                    if upper == 2.5:
                        self.assertAlmostEqual(total['transparent_region']['max_abs_imag_error'], .2)
                        self.assertAlmostEqual(total['above_transparent_region']['max_abs_imag_error'], .4)

    def test_zero_error_has_samples_and_contradictory_plans_only_advise(self):
        from salmonpy.ld import LorentzDrude
        model = LorentzDrude(plasma_frequency=1., strength=[.2],
                             resonance=[.15], damping=[.03])
        omega = np.array([.04, .08, .12, .16])
        plan = plan_optical_fit(material_kind='transparent', band_ev=[1., 5.], edge_in_band=True)
        self.assertTrue(any('conflicts' in note for note in plan['advisories']))
        with patch('salmonpy.optical_fit._fit_case', return_value=(model, {})):
            result = fit_optical_candidates(omega, model.permittivity(omega), plan=plan,
                cases=[{'id': 'zero', 'family': 'ld', 'fit': {'drude': False}}],
                windows_ev={'sampled': [1., 5.]}, transparent_max_ev=2.5)
        region = result['candidates'][0]['windows']['sampled']
        self.assertEqual(region['status'], 'available')
        self.assertEqual(region['samples'], 4)
        self.assertEqual(region['max_abs_imag_error'], 0.)

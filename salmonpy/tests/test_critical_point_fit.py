import importlib.util
import json
import sys
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

from salmonpy.bands import HARTREE_EV
from salmonpy.critical_point import CPTerm, CriticalPoint
from salmonpy.errors import InputError, RuntimeFailure
from salmonpy.critical_point_fit import CPFitReport, fit_critical_point

REFERENCE = json.loads(Path(__file__).with_name('data').joinpath('cp_au_reference.json').read_text(encoding='utf-8'))


def _truth():
    terms = [CPTerm(0.02, 0.5 * 0.02 * 0.04 / 0.15**2, 0.15, 0.04),
             CPTerm(0.03, 1.0 * 0.03 * 0.05 / 0.25**2, 0.25, 0.05)]
    return CriticalPoint(terms, epsilon_infinity=2.0)


def _au_data():
    from salmonpy.optical_materials import load_material
    data = load_material('au-johnson-1972')
    lo, hi = REFERENCE['fit_band_eV']
    keep = (data.energy_eV >= lo - 1e-9) & (data.energy_eV <= hi + 1e-9)
    order = np.argsort(data.omega[keep])
    return data.omega[keep][order], data.epsilon[keep][order]


# The fit itself needs the optional fit extra; input refusal and the missing-SciPy error do not.
needs_scipy = unittest.skipUnless(importlib.util.find_spec('scipy'), 'optional SciPy fitting')


class FitCriticalPointTests(unittest.TestCase):
    @needs_scipy
    def test_background_lower_bound_is_explicit(self):
        from salmonpy.critical_point_fit import _Problem
        w = np.linspace(.05, .4, 20)
        problem = _Problem(w, np.full(w.shape, 2.0 + .1j), 1, False,
                           'abs', .01, .01, minimum_epsilon_infinity=1.0)
        self.assertEqual(problem.lo[0], 1.0)
        signed = _Problem(w, np.full(w.shape, 2.0 + .1j), 1, False,
                          'abs', .01, .01, minimum_epsilon_infinity=1.0,
                          signed_amplitudes=True)
        self.assertLess(signed.lo[1], 0.0)
        self.assertFalse(signed.log[1])
        self.assertGreater(problem.lo[1], 0.0)
        wide = _Problem(w, np.full(w.shape, 2.0 + .1j), 1, False,
                        'abs', .01, .01, phase_bounds=(-3., 32.))
        self.assertEqual(wide.lo[-1], -3.)
        self.assertEqual(wide.hi[-1], 32.)
        transparent = _Problem(w, np.full(w.shape, 2.0 + 0j), 1, False,
                               'im_rel', .01, .01, imaginary_error_floor=1e-4,
                               passivity_margin=0.)
        self.assertEqual(transparent.imaginary_error_floor, 1e-4)
        self.assertTrue(np.all(transparent.margin == 0.))
        for setting in ({'imaginary_error_floor': 0}, {'passivity_margin': -1},
                        {'imaginary_error_floor': float('nan')}):
            with self.assertRaises(InputError):
                fit_critical_point(w, np.full(w.shape, 2.0 + .1j), terms=1,
                                   drude=False, units='au', **setting)
        for bounds in ((1., 1.), (2., 1.), (0., float('nan')), (1.,)):
            with self.assertRaises(InputError):
                fit_critical_point(w, np.full(w.shape, 2.0 + .1j), terms=1,
                                   drude=False, units='au', phase_bounds=bounds)
        for bad in (0, -1, float('nan'), float('inf'), True, 31):
            with self.subTest(value=bad), self.assertRaises(InputError):
                fit_critical_point(w, np.full(w.shape, 2.0 + .1j), terms=1,
                                   drude=False, units='au', minimum_epsilon_infinity=bad)

    @needs_scipy
    def test_recovers_synthetic(self):
        truth = _truth()
        w = np.linspace(0.05, 0.4, 120)
        near = CriticalPoint([CPTerm(t.a * f, t.b * f, t.resonance * f2, t.damping / f)
                              for t, f, f2 in zip(truth.config.terms, (1.15, 0.85), (0.9, 1.1))],
                             epsilon_infinity=1.8)
        model, report = fit_critical_point(w, truth.permittivity(w), terms=2, drude=False, units='au',
                                           weighting='abs', initial=near, starts=1, seed=1)
        self.assertIsInstance(report, CPFitReport)
        self.assertTrue(report.passive)
        got = sorted(model.config.terms, key=lambda t: t.resonance)
        want = sorted(truth.config.terms, key=lambda t: t.resonance)
        for g, t in zip(got, want):
            for name in ('a', 'b', 'resonance', 'damping'):
                self.assertLessEqual(abs(getattr(g, name) / getattr(t, name) - 1), 1e-4, name)
        self.assertLessEqual(abs(model.config.epsilon_infinity / 2.0 - 1), 1e-4)

    @needs_scipy
    def test_final_verdict_uses_high_frequency_rule(self):
        # a start that passes the grid scan but fails the exact high-frequency rule is never returned
        truth = _truth()
        w = np.linspace(0.05, 0.4, 120)
        failing = {'sum_b': -1e-6, 'next_coefficient': 0., 'passive': False}
        with mock.patch.object(CriticalPoint, '_high_frequency', return_value=failing):
            with self.assertRaises(RuntimeFailure):
                fit_critical_point(w, truth.permittivity(w), terms=2, drude=False, units='au',
                                   weighting='abs', initial=truth, starts=1, seed=1)
        model, report = fit_critical_point(w, truth.permittivity(w), terms=2, drude=False, units='au',
                                           weighting='abs', initial=truth, starts=1, seed=1)
        self.assertTrue(report.passive)
        self.assertTrue(model.passivity()['passive'])

    @needs_scipy
    def test_au_reference_quality(self):
        w, eps = _au_data()
        model, report = fit_critical_point(w, eps, terms=3, drude=True, units='au', weighting='abs',
                                           starts=4, seed=0)
        self.assertLessEqual(report.relative_rms_error, 0.035)
        self.assertTrue(report.passive)
        self.assertGreaterEqual(report.min_imag, -1e-12)
        self.assertEqual(report.weighting, 'abs')
        self.assertLessEqual(report.starts_passive, report.starts)
        self.assertEqual(len(model.config.terms), 4)
        drude = [t for t in model.config.terms if t.resonance == 0]
        self.assertEqual(len(drude), 1)
        self.assertEqual(drude[0].b, 0.0)
        self.assertEqual(model.passivity()['min_imag'], report.min_imag)

    def test_au_reference_fixture_is_consistent(self):
        w, eps = _au_data()
        terms = [CPTerm(t['a'], t['b'], t['resonance'], t['damping']) for t in REFERENCE['terms_au']]
        ref = CriticalPoint(terms, epsilon_infinity=REFERENCE['epsilon_infinity'])
        rms = np.linalg.norm(ref.permittivity(w) - eps) / np.linalg.norm(eps)
        self.assertAlmostEqual(rms, REFERENCE['metrics']['relative_rms_error'], places=9)
        self.assertEqual(len(REFERENCE['provenance']['sha256']), 64)

    @needs_scipy
    def test_weightings_and_units(self):
        w, eps = _au_data()
        for weighting in ('im_rel', 'nk'):
            _, report = fit_critical_point(w, eps, terms=2, drude=True, units='au', weighting=weighting,
                                           starts=2, seed=3)
            self.assertTrue(report.passive)
            self.assertEqual(report.weighting, weighting)
            self.assertIsNotNone(report.im_rel_max)
        model, report = fit_critical_point(w * HARTREE_EV, eps, terms=2, drude=True, units='ev',
                                           weighting='abs', starts=2, seed=3)
        self.assertLessEqual(model.config.valid_frequency_range[0] - w[0], 1e-12)
        nk = np.sqrt(eps.astype(complex))
        nk = np.where(nk.imag < 0, -nk, nk)
        _, rep_nk = fit_critical_point(w, nk=np.column_stack([nk.real, nk.imag]), terms=2, drude=True,
                                       units='au', weighting='abs', starts=2, seed=3)
        self.assertTrue(rep_nk.passive)

    @needs_scipy
    def test_initial_model_is_used(self):
        w, eps = _au_data()
        terms = [CPTerm(t['a'], t['b'], t['resonance'], t['damping']) for t in REFERENCE['terms_au']]
        ref = CriticalPoint(terms, epsilon_infinity=REFERENCE['epsilon_infinity'])
        _, report = fit_critical_point(w, eps, terms=3, drude=True, units='au', weighting='im_rel',
                                       initial=ref, starts=1, seed=0, signed_amplitudes=True)
        self.assertTrue(report.passive)
        self.assertLessEqual(report.relative_rms_error, 0.035)

    @needs_scipy
    def test_result_always_passive_or_raises(self):
        truth = _truth()
        w = np.linspace(0.05, 0.4, 60)
        clean = truth.permittivity(w)
        passed = 0
        for seed in range(20):
            rng = np.random.default_rng(seed)
            noisy = clean + 0.05 * np.abs(clean) * (rng.standard_normal(w.size) + 1j * rng.standard_normal(w.size))
            try:
                # short max_iterations may legitimately end unconverged (RuntimeWarning fallback)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model, report = fit_critical_point(w, noisy, terms=2, drude=False, units='au',
                                                       weighting='abs', starts=2, seed=seed, max_iterations=60)
            except RuntimeFailure:
                continue
            self.assertEqual(report.converged, report.slsqp_status == 0)
            self.assertEqual(any(issubclass(x.category, RuntimeWarning) for x in caught), not report.converged)
            passed += 1
            self.assertTrue(report.passive)
            self.assertGreaterEqual(model.passivity()['min_imag'], -1e-12)
            self.assertGreaterEqual(report.min_imag, -1e-12)
        self.assertGreater(passed, 0)

    def _setup(self):
        w = np.linspace(0.05, 0.4, 40)
        return w, _truth().permittivity(w)

    @needs_scipy
    def test_all_starts_nonpassive_raises(self):
        w, eps = self._setup()
        bad = {'min_imag': -1e-9, 'at_frequency': 0.1, 'grid': 'mock'}
        with mock.patch.object(CriticalPoint, 'passivity', return_value=bad):
            with self.assertRaises(RuntimeFailure):
                fit_critical_point(w, eps, terms=2, drude=False, units='au', starts=3, max_iterations=20)

    @needs_scipy
    def test_nonpassive_starts_are_skipped(self):
        w, eps = self._setup()
        real = CriticalPoint.passivity
        calls = []

        def flaky(self):
            calls.append(1)
            if len(calls) % 2 == 1:
                return {'min_imag': -1e-9, 'at_frequency': 0.1, 'grid': 'mock'}
            return real(self)

        # Test candidate rejection independently of platform-specific SLSQP
        # trajectories. Every unmodified candidate is the known passive model;
        # the alternating checker alone determines which starts are rejected.
        from types import SimpleNamespace
        from salmonpy.critical_point_fit import _Problem

        config = _truth().config

        def starts(problem, count, rng):
            parameters = problem.terms_to_x(
                config.epsilon_infinity,
                [(t.a, t.b, t.resonance, t.damping) for t in config.terms],
            )
            return [(f'candidate-{i}', parameters.copy()) for i in range(count)]

        def minimize(objective, initial, **kwargs):
            return SimpleNamespace(x=initial.copy(), fun=objective(initial), status=0)

        with mock.patch.object(_Problem, 'starts', starts), \
                mock.patch('scipy.optimize.minimize', minimize), \
                mock.patch.object(CriticalPoint, 'passivity', flaky):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model, report = fit_critical_point(w, eps, terms=2, drude=False, units='au', starts=4,
                                                   max_iterations=40)
        self.assertEqual(report.converged, report.slsqp_status == 0)
        self.assertEqual(any(issubclass(x.category, RuntimeWarning) for x in caught), not report.converged)
        self.assertEqual(report.starts, 4)
        self.assertEqual(report.starts_passive, 2)
        self.assertLess(report.starts_passive, report.starts)
        self.assertTrue(report.passive)
        self.assertGreaterEqual(model.passivity()['min_imag'], -1e-12)

    def _wrapped_minimize(self, statuses):
        import scipy.optimize
        real = scipy.optimize.minimize
        count = []

        def wrapper(*args, **kwargs):
            sol = real(*args, **kwargs)
            i = len(count)
            count.append(i)
            sol.status = statuses(i)
            if i == 0:
                sol.fun = sol.fun * 1e-3   # unconverged but apparently best objective
            return sol
        return mock.patch('scipy.optimize.minimize', wrapper)

    @needs_scipy
    def test_converged_start_beats_lower_objective_unconverged(self):
        w, eps = self._setup()
        with self._wrapped_minimize(lambda i: 1 if i == 0 else 0):
            model, report = fit_critical_point(w, eps, terms=2, drude=False, units='au', starts=3,
                                               max_iterations=40)
        self.assertEqual(report.starts_passive, report.starts)  # start 0 was passive, so it was a real rival
        self.assertNotEqual(report.selected_start, 'spread')
        self.assertTrue(report.converged)
        self.assertEqual(report.slsqp_status, 0)

    @needs_scipy
    def test_unconverged_fallback_warns(self):
        w, eps = self._setup()
        with self._wrapped_minimize(lambda i: 9):
            with self.assertWarns(RuntimeWarning):
                _, report = fit_critical_point(w, eps, terms=2, drude=False, units='au', starts=2,
                                               max_iterations=40)
        self.assertFalse(report.converged)
        self.assertTrue(report.passive)

    def test_invalid_inputs(self):
        w = np.linspace(0.05, 0.4, 30)
        eps = _truth().permittivity(w)
        with self.assertRaises(InputError):
            fit_critical_point(w, eps, terms=2, drude=False, units='au', weighting='bogus')
        with self.assertRaises(InputError):
            fit_critical_point(w, eps, terms=2, drude=False, units='hartree')
        with self.assertRaises(InputError):
            fit_critical_point(w, eps, nk=np.ones((30, 2)), terms=2, drude=False, units='au')
        with self.assertRaises(InputError):
            fit_critical_point(w[::-1], eps, terms=2, drude=False, units='au')
        with self.assertRaises(InputError):
            fit_critical_point(w, eps, terms=0, drude=False, units='au')
        with self.assertRaises(InputError):
            fit_critical_point(w, eps, terms=2, drude=1, units='au')

    def test_missing_scipy(self):
        w = np.linspace(0.05, 0.4, 30)
        with mock.patch.dict(sys.modules, {'scipy.optimize': None}):
            with self.assertRaisesRegex(InputError, 'requires SciPy in the active environment'):
                fit_critical_point(w, _truth().permittivity(w), terms=2, drude=False, units='au')

    def test_exports(self):
        import salmonpy
        self.assertIs(salmonpy.fit_critical_point, fit_critical_point)
        self.assertIs(salmonpy.CPFitReport, CPFitReport)


if __name__ == '__main__':
    unittest.main()

"""Continuous band-edge reference models; no FDTD/GS execution."""
import unittest
import importlib.util
import numpy as np
from salmonpy.band_edge import BandEdge, BandOscillator
from salmonpy.errors import InputError

try:
    from scipy.interpolate import AAA as _AAA
except ImportError:
    _AAA = None


class BandEdgeTests(unittest.TestCase):
    def test_tl_gap_lorentz_limit_and_independence(self):
        pole = BandOscillator(.5, .2, .04)
        w = np.array([.04, .1, .18, .2, .3, .5])
        model = BandEdge('tl', gap=0., oscillators=[pole], epsilon_infinity=2.)
        expected = 2. + .5*.2/(.2**2-w*w-1j*.04*w)
        np.testing.assert_allclose(model.permittivity(w), expected, rtol=2e-8, atol=2e-8)
        gapped = BandEdge('tl', gap=.12, oscillators=[pole])
        values = gapped.permittivity(np.array([.05, .1, .12, .13, .2]))
        np.testing.assert_array_equal(values[:3].imag, 0.)
        self.assertTrue(np.all(values[3:].imag > 0))
        self.assertFalse(values.flags.writeable)
        np.testing.assert_allclose(model.permittivity(w), expected, rtol=2e-8, atol=2e-8)

    def test_causal_impulse_matches_lorentz_and_refines(self):
        model = BandEdge('tl', gap=0., oscillators=[BandOscillator(.5, .2, .04)])
        times = np.array([-1., 0., .5, 2., 10., 30.])
        kernel, report = model.impulse_response(times, cutoff=4., panels=128)
        positive = np.maximum(times, 0.)
        resonance = np.sqrt(.2**2 - .04**2 / 4)
        expected = .1 * np.exp(-.02 * positive) * np.sin(resonance * positive) / resonance
        self.assertLess(np.max(np.abs(kernel - expected)), report['spectral_tail_absolute_bound'])
        np.testing.assert_array_equal(kernel[:2], 0.)
        self.assertFalse(kernel.flags.writeable)
        refined, _ = model.impulse_response(times, cutoff=4., panels=256)
        np.testing.assert_allclose(kernel, refined, atol=1e-12, rtol=1e-12)
        with self.assertRaises(InputError):
            model.impulse_response(times, cutoff=.1, panels=64)
        with self.assertRaises(InputError):
            model.impulse_response([float('inf')], cutoff=4., panels=64)
        with self.assertRaises(InputError):
            model.impulse_response(times, cutoff=4., panels=4294967424)
        with self.assertRaises(InputError):
            model.impulse_response(times, cutoff=True, panels=64)

    @unittest.skipUnless(_AAA is not None, "optional SciPy interpolate.AAA")
    def test_rational_lorentz_conversion_and_impulse(self):
        from salmonpy.band_edge import approximate_band_edge
        model = BandEdge('tl', gap=0., oscillators=[BandOscillator(.5, .2, .04)])
        w = np.linspace(.01, 1., 250)
        cp, report = approximate_band_edge(model, w, rtol=1e-10, max_terms=20,
                                           repair_pole=1., transparent_max_energy=.1)
        self.assertIsNotNone(cp, report)
        self.assertTrue(report['passivity']['passive'])
        np.testing.assert_allclose(cp.permittivity(w), model.permittivity(w), atol=1e-8, rtol=1e-8)
        t = np.array([-1., 0., .5, 2., 10., 30.])
        expected = .1 * np.exp(-.02 * np.maximum(t, 0.)) * np.sin(
            np.sqrt(.0396) * np.maximum(t, 0.)) / np.sqrt(.0396)
        np.testing.assert_allclose(cp.impulse_response(t), expected, atol=1e-8, rtol=1e-8)
        self.assertFalse(cp.impulse_response(t).flags.writeable)
        from salmonpy.band_edge import _rational_model
        for pole, residue in [(1.+1j, 1.), (complex('nan'), 1.), (-1., complex('inf'))]:
            with self.subTest(pole=pole, residue=residue):
                with self.assertRaises(InputError):
                    _rational_model([pole], [residue], 0., 1.)
        from salmonpy.critical_point import CriticalPoint, CPTerm
        critical = CriticalPoint([CPTerm(1., 0., 1., 2.)])
        np.testing.assert_allclose(critical.impulse_response(t),
                                   np.maximum(t, 0.) * np.exp(-np.maximum(t, 0.)), atol=1e-14)
        debye = CriticalPoint([CPTerm(1., 1., 1., 2.)])
        expected = np.where(t >= 0., np.exp(-np.maximum(t, 0.)), 0.)
        np.testing.assert_allclose(debye.impulse_response(t), expected, atol=1e-14)
        with self.assertRaises(InputError):
            cp.impulse_response([float('inf')])
        # Analytic gain -1/(s+1) requires one unit of positive Debye strength.
        import ctypes as ct
        from salmonpy.band_edge import _entry
        terms = np.array([[-1., -1., 1., 2.]])
        grid = np.geomspace(1e-6, 1e8, 1000)
        correction = np.empty(4)
        strength = ct.c_double()
        repair = _entry('sp_be_repair')
        repair.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p,
                           ct.c_double, ct.c_void_p, ct.c_void_p]
        repair.restype = ct.c_int
        self.assertEqual(repair(1, terms.ctypes.data, grid.size, grid.ctypes.data,
                                1., ct.byref(strength), correction.ctypes.data), 0)
        self.assertAlmostEqual(strength.value, 1., places=6)
        repaired = CriticalPoint([CPTerm(*terms[0]), CPTerm(*correction)])
        self.assertTrue(repaired.passivity()['passive'])

    def test_cl_tail_join_and_slope(self):
        model = BandEdge('cl', gap=.12, edge_width=.08, urbach_energy=.003,
                         oscillators=[BandOscillator(.5, .2, .04)])
        join = model.tail_join
        self.assertGreater(join, .12)
        h = 1e-7
        w = np.array([join-h, join, join+h])
        y = w*model.permittivity(w).imag
        np.testing.assert_allclose((y[1]-y[0])/h, (y[2]-y[1])/h, rtol=2e-4)
        w = np.array([join-.02, join-.01])
        y = w*model.permittivity(w).imag
        self.assertAlmostEqual(np.log(y[1]/y[0])/(w[1]-w[0]), 1/.003, places=7)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "optional SciPy integration")
    def test_kk_independent_integral_and_refinement(self):
        from scipy.integrate import quad
        m = BandEdge('tl', gap=.12, oscillators=[BandOscillator(.5, .2, .04)],
                     quadrature_order=48)
        for e in [.08, .12, .17, .25]:
            def g(x):
                if x <= .12:
                    return 0.
                return .5*.2*.04*(x-.12)**2/((x*x-.2**2)**2+.04**2*x*x)
            cut = 30.
            # Independent finite principal-value integral plus smooth infinity tail.
            pv = quad(lambda x: g(x)/(x+e), 0., cut, weight='cauchy', wvar=e,
                      epsabs=1e-10, epsrel=1e-10, limit=500)[0]
            tail = quad(lambda x: g(x)/(x*x-e*e), cut, np.inf, epsabs=1e-11)[0]
            expected = 1.+2/np.pi*(pv+tail)
            self.assertAlmostEqual(m.permittivity([e])[0].real, expected, places=7)
        cl = BandEdge('cl', gap=.12, edge_width=.08, urbach_energy=.003,
                      oscillators=[BandOscillator(.5,.2,.04)], quadrature_order=48)
        join = cl.tail_join
        def cg(x):
            if x < join:
                return cg(join)*np.exp((x-join)/.003)
            return ((x-.12)**2/((x-.12)**2+.08**2)
                    *.5*.2*.04*x*x/((x*x-.2**2)**2+.04**2*x*x))
        for e in [.08, join, .17, .25]:
            pv = quad(lambda x: cg(x)/(x+e), 0., 30., weight='cauchy', wvar=e,
                      epsabs=1e-10, epsrel=1e-10, limit=500)[0]
            tail = quad(lambda x: cg(x)/(x*x-e*e), 30., np.inf, epsabs=1e-11)[0]
            self.assertAlmostEqual(cl.permittivity([e])[0].real, 1+2/np.pi*(pv+tail), places=7)
        times = np.array([.3, 10., 100.])
        response, _ = cl.impulse_response(times, cutoff=4., panels=256)
        for t, value in zip(times, response):
            expected = 2 / np.pi * quad(
                lambda x: cg(x) * t * np.sinc(x * t / np.pi),
                0., 4., points=[join, .2], epsabs=1e-10, limit=1000,
            )[0]
            self.assertAlmostEqual(value, expected, places=8)
        coarse = BandEdge('tl', gap=.12, oscillators=[BandOscillator(.5, .2, .04)],
                          quadrature_order=24)
        np.testing.assert_allclose(coarse.permittivity([.08,.12,.17,.25]),
                                   m.permittivity([.08,.12,.17,.25]), rtol=1e-7, atol=1e-7)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "optional SciPy fitting")
    def test_synthetic_fit_and_explicit_units(self):
        from salmonpy.band_edge import fit_band_edge
        from salmonpy.bands import HARTREE_EV
        truth = BandEdge('tl', gap=.12, epsilon_infinity=2.,
                         oscillators=[BandOscillator(.5,.2,.04)])
        same = BandEdge('tl', gap=.12*HARTREE_EV, epsilon_infinity=2.,
                        oscillators=[BandOscillator(.5*HARTREE_EV,.2*HARTREE_EV,.04*HARTREE_EV)],
                        units='ev')
        w = np.linspace(.04,.4,100)
        np.testing.assert_allclose(truth.permittivity(w), same.permittivity(w), rtol=1e-13)
        initial = BandEdge('tl', gap=.11, epsilon_infinity=1.8,
                           oscillators=[BandOscillator(.45,.21,.05)])
        model, report = fit_band_edge(w, truth.permittivity(w), initial=initial,
                                      starts=1, max_evaluations=200)
        self.assertTrue(report['converged'])
        self.assertLess(report['relative_rms'], 1e-6)
        self.assertFalse(report['time_domain_supported'])

    def test_export_starts_no_calculation(self):
        import contextlib
        import importlib
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        for name in ('band_edge_fit', 'band_edge_rational'):
            main = importlib.import_module('salmonpy.examples.' + name).main
            with tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / 'input.json'
                with patch('sys.argv', [name, '--write-input', str(target)]), \
                        patch('ctypes.CDLL', side_effect=AssertionError('loaded native')), \
                        patch('subprocess.Popen', side_effect=AssertionError('launched process')), \
                        contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as stopped:
                        main()
                self.assertEqual(stopped.exception.code, 0)
                self.assertTrue(target.is_file())

    def test_invalid_nonfinite_parameters_and_frequencies(self):
        for pole in (BandOscillator(float('nan'), .2, .04),
                     BandOscillator(.5, float('inf'), .04), BandOscillator(.5, .2, -.01)):
            with self.assertRaises(InputError):
                BandEdge('tl', gap=.1, oscillators=[pole])
        m = BandEdge('tl', gap=.1, oscillators=[BandOscillator(.5,.2,.04)])
        for w in ([0.], [-1.], [float('nan')], [float('inf')]):
            with self.assertRaises(InputError):
                m.permittivity(w)
        with self.assertRaises(InputError):
            BandEdge('tl', gap=.1, oscillators=m.config.oscillators, urbach_energy=.01)


if __name__ == '__main__':
    unittest.main()

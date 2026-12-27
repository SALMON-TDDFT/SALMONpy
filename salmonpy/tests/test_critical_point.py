import ctypes as c
import unittest

import numpy as np

from salmonpy.errors import InputError
from salmonpy.ld import LDModelConfig, LorentzDrude, _handles_api
from salmonpy.critical_point import CPModelConfig, CPTerm, CriticalPoint


def _lib():
    return _handles_api().library


def _d(values):
    return np.ascontiguousarray(values, dtype=np.float64)


def cp_permittivity(a, b, omega0, gamma, eps, w):
    a, b, omega0, gamma, w = map(_d, (a, b, omega0, gamma, w))
    out = np.empty(w.size, dtype=np.complex128)
    fn = _lib().sp_cp_permittivity
    fn.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
                   c.c_double, c.c_int, c.c_void_p, c.c_void_p]
    fn.restype = c.c_int
    status = fn(a.size, a.ctypes.data, b.ctypes.data, omega0.ctypes.data, gamma.ctypes.data,
                eps, w.size, w.ctypes.data, out.ctypes.data)
    return status, out


def cp_passivity(a, b, omega0, gamma, eps, w):
    a, b, omega0, gamma, w = map(_d, (a, b, omega0, gamma, w))
    fn = _lib().sp_cp_passivity
    fn.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
                   c.c_double, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    fn.restype = c.c_int
    value = c.c_double()
    at = c.c_double()
    status = fn(a.size, a.ctypes.data, b.ctypes.data, omega0.ctypes.data, gamma.ctypes.data,
                eps, w.size, w.ctypes.data, c.byref(value), c.byref(at))
    return status, value.value, at.value


def cp_high_frequency(a, b, omega0, gamma, eps):
    a, b, omega0, gamma = map(_d, (a, b, omega0, gamma))
    fn = _lib().sp_cp_high_frequency
    fn.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
                   c.c_double, c.c_void_p, c.c_void_p, c.c_void_p]
    fn.restype = c.c_int
    leading, following, passive = c.c_double(), c.c_double(), c.c_int()
    status = fn(a.size, a.ctypes.data, b.ctypes.data, omega0.ctypes.data, gamma.ctypes.data,
                eps, c.byref(leading), c.byref(following), c.byref(passive))
    return status, leading.value, following.value, passive.value


class CriticalPointNativeTests(unittest.TestCase):
    def test_cp_b0_matches_ld(self):
        wp, f, w0, g, einf = 1.0, np.array([0.5, 0.2]), np.array([0.1, 0.3]), np.array([0.01, 0.02]), 2.0
        w = np.linspace(0.02, 0.5, 200)
        ld = LorentzDrude(plasma_frequency=wp, strength=f, resonance=w0, damping=g,
                          epsilon_infinity=einf).permittivity(w)
        status, cp = cp_permittivity(f * wp**2, np.zeros(2), w0, g, einf, w)
        self.assertEqual(status, 0)
        self.assertLessEqual(np.max(abs(cp - ld)), 1e-13 * np.max(abs(ld)))

    def test_cp_etchegoin_mapping(self):
        A, W, G, phi, einf = 1.2, 0.09, 0.01, -0.7, 1.5
        w = np.linspace(0.02, 0.4, 150)
        direct = einf + A * W * (np.exp(1j * phi) / (W - w - 1j * G)
                                 + np.exp(-1j * phi) / (W + w + 1j * G))
        a = 2 * A * W * (W * np.cos(phi) - G * np.sin(phi))
        b = -2 * A * W * np.sin(phi)
        status, cp = cp_permittivity([a], [b], [np.sqrt(W**2 + G**2)], [2 * G], einf, w)
        self.assertEqual(status, 0)
        self.assertLessEqual(np.max(abs(cp - direct) / abs(direct)), 1e-13)

    def test_cp_validate_rejects(self):
        w = [0.1]
        cases = {
            'gamma_nan': ([1.0], [0.0], [0.1], [np.nan], 1.0, 4),
            'omega_negative': ([1.0], [0.0], [-1.0], [0.01], 1.0, 1),
            'eps_zero': ([1.0], [0.0], [0.1], [0.01], 0.0, 1),
            'omega_gamma_zero': ([1.0], [0.0], [0.0], [0.0], 1.0, 1),
            'a_inf': ([np.inf], [0.0], [0.1], [0.01], 1.0, 4),
        }
        for name, (a, b, o, g, e, code) in cases.items():
            with self.subTest(name):
                self.assertEqual(cp_permittivity(a, b, o, g, e, w)[0], code)
                self.assertEqual(cp_passivity(a, b, o, g, e, w)[0], code)

    def test_cp_passivity_min_imag(self):
        w = np.linspace(0.01, 0.4, 400)
        a, b, o, g = [0.5], [0.02], [0.1], [0.01]
        status, eps = cp_permittivity(a, b, o, g, 1.0, w)
        pstatus, value, at = cp_passivity(a, b, o, g, 1.0, w)
        self.assertEqual((status, pstatus), (0, 0))
        k = np.argmin(eps.imag)
        self.assertEqual(value, eps.imag[k])
        self.assertEqual(at, w[k])

# Source: .superpowers/sdd/2026-12-07-salmonpy-critical-point-terms/au-d3cp-coefficients.json
# (Au Johnson 1972 "D+3CP free phase", atomic Gaussian units): (a, resonance, damping, b)
AU_D3CP = [(0.10380273927968514, 0.0, 0.004603572081983204, 0.0),
           (0.003948524160955088, 0.09822956222648502, 0.022074328794028444, 0.029700673199108196),
           (0.047404194271317195, 0.10473014420082566, 0.12855244314990152, 1.0414420700259455),
           (-0.020109154753380615, 0.18974017613294997, 0.0817025342950098, -0.0656801272248218)]
AU_EINF = 0.0010000000000000022


class CriticalPointMaterialTests(unittest.TestCase):
    def test_config_roundtrip_and_digest(self):
        def make():
            return CriticalPoint([CPTerm(1.0, 0.1, 0.2, 0.01)], epsilon_infinity=2.0).config
        self.assertEqual(repr(make()), repr(make()))
        self.assertIsInstance(make(), CPModelConfig)
        self.assertEqual(make().units, 'atomic_gaussian')
        self.assertEqual(make().background_permittivity, 2.0)

    def test_ld_digest_unchanged(self):
        self.assertEqual(
            repr(LDModelConfig(1., (0.5,), (0.1,), (0.01,))),
            "LDModelConfig(plasma_frequency=1.0, strength=(0.5,), resonance=(0.1,), damping=(0.01,), "
            "units='atomic_gaussian', epsilon_infinity=1.0, valid_frequency_range=None)")

    def test_rejects_globally_nonpassive(self):
        with self.assertRaises(InputError) as cm:
            CriticalPoint([CPTerm(a=1.0, b=-0.5, resonance=0.1, damping=0.01)])
        self.assertIn('Im', str(cm.exception))
        self.assertRegex(str(cm.exception), r'\d\.\d+e?[-+]?\d*')
        # explicit opt-out still validates inputs
        CriticalPoint([CPTerm(1.0, -0.5, 0.1, 0.01)], passivity_check=False)
        with self.assertRaises(InputError):
            CriticalPoint([CPTerm(1.0, 0.0, -0.1, 0.01)], passivity_check=False)
        with self.assertRaises(InputError):
            CriticalPoint([CPTerm(1.0, 0.0, 0.1, np.nan)], passivity_check=False)

    def test_rejects_nonpassive_above_scan_range(self):
        # grid minimum is +1.25e-9 at 200 au, but Im eps ~ sum(b)/omega < 0 above it
        term = CPTerm(1.0, -1e-6, 0.5, 0.05)
        unchecked = CriticalPoint([term], passivity_check=False)
        self.assertLess(unchecked.permittivity([300., 1000.]).imag.max(), 0.)
        info = unchecked.passivity()
        self.assertFalse(info['passive'])
        self.assertFalse(info['high_frequency']['passive'])
        self.assertEqual(info['high_frequency']['sum_b'], -1e-6)
        with self.assertRaisesRegex(InputError, 'not passive'):
            CriticalPoint([term])

    def test_high_frequency_rule(self):
        # sum(b) > 0 passes, < 0 fails
        self.assertEqual(cp_high_frequency([1.], [1e-3], [.5], [.05], 1.)[3], 1)
        self.assertEqual(cp_high_frequency([1.], [-1e-3], [.5], [.05], 1.)[3], 0)
        # sum(b) == 0: the omega**-3 coefficient sum(a*gamma + b*w0**2 - b*gamma**2) decides
        status, leading, following, passive = cp_high_frequency([0., 0.], [1., -1.], [1., 2.], [1., 1.], 1.)
        self.assertEqual((status, leading, following, passive), (0, 0., -3., 0))
        status, leading, following, passive = cp_high_frequency([0., 0.], [-1., 1.], [1., 2.], [1., 1.], 1.)
        self.assertEqual((status, leading, following, passive), (0, 0., 3., 1))
        # LD terms (b = 0): coefficient sum(a*gamma) >= 0
        self.assertEqual(cp_high_frequency([.5, .2], [0., 0.], [.1, 0.], [.01, .02], 2.)[1:], (0., .5 * .01 + .2 * .02, 1))
        # sum(b) zero only up to rounding (0.1 + 0.2 - 0.3 = 5.6e-17) is treated as zero
        status, leading, following, passive = cp_high_frequency([0., 0., 0.], [.1, .2, -.3], [1., 1., 2.],
                                                                [1., 1., 1.], 1.)
        self.assertGreater(leading, 0.)
        self.assertLess(following, 0.)
        self.assertEqual((status, passive), (0, 0))
        self.assertEqual(cp_high_frequency([0., 0., 0.], [.1, .2, -.3], [1., 1., 1.], [1., 1., 1.], 1.)[3], 1)
        # inputs are validated
        self.assertEqual(cp_high_frequency([1.], [0.], [-1.], [.1], 1.)[0], 1)
        self.assertEqual(cp_high_frequency([1.], [np.nan], [1.], [.1], 1.)[0], 4)
        # the public verdict uses the same rule
        model = CriticalPoint([CPTerm(0., 1., 1., 1.), CPTerm(0., -1., 2., 1.)], passivity_check=False)
        info = model.passivity()
        self.assertEqual(info['high_frequency'], {'sum_b': 0., 'next_coefficient': -3., 'passive': False})
        self.assertFalse(info['passive'])

    def test_accepts_globally_passive_with_negative_b(self):
        terms = [CPTerm(a=a, b=b, resonance=r, damping=g) for a, r, g, b in AU_D3CP]
        mat = CriticalPoint(terms, epsilon_infinity=AU_EINF)
        info = mat.passivity()
        self.assertGreaterEqual(info['min_imag'], -1e-12)
        self.assertEqual(info['grid'], 'log 1e-6..200 au, 40001; tail log 200..1e8 au, 2000')
        self.assertTrue(info['passive'])
        self.assertTrue(info['high_frequency']['passive'])

    def test_from_lorentz_drude_equivalence(self):
        ld = LorentzDrude(plasma_frequency=1.0, strength=[0.5, 0.2], resonance=[0.1, 0.3],
                          damping=[0.01, 0.02], epsilon_infinity=2.0)
        cp = CriticalPoint.from_lorentz_drude(ld)
        w = np.linspace(0.02, 0.5, 200)
        ref = ld.permittivity(w)
        self.assertLessEqual(np.max(abs(cp.permittivity(w) - ref)), 1e-13)
        self.assertEqual(cp.config.epsilon_infinity, 2.0)

    def test_from_etchegoin_and_ev_units(self):
        A, W, G, phi, einf = 1.2, 0.09, 0.01, -0.7, 1.5
        cp = CriticalPoint.from_etchegoin(einf, drude=(0.3, 0.005), terms=[(A, W, G, phi)], units='au')
        w = np.linspace(0.02, 0.4, 150)
        direct = (einf + A * W * (np.exp(1j * phi) / (W - w - 1j * G)
                                  + np.exp(-1j * phi) / (W + w + 1j * G))
                  - 0.3**2 / (w**2 + 1j * 0.005 * w))
        self.assertLessEqual(np.max(abs(cp.permittivity(w) - direct) / abs(direct)), 1e-12)
        from salmonpy.bands import HARTREE_EV as H
        ev = CriticalPoint([CPTerm(1.0 * H**2, 0.0, 0.1 * H, 0.01 * H)], units='ev')
        au = CriticalPoint([CPTerm(1.0, 0.0, 0.1, 0.01)])
        self.assertLessEqual(np.max(abs(ev.permittivity(w) - au.permittivity(w))), 1e-12)

    def test_ev_conversion_of_b_band_and_etchegoin(self):
        from salmonpy.bands import HARTREE_EV as H
        w = np.linspace(0.02, 0.4, 150)
        ev = CriticalPoint([CPTerm(0.5 * H**2, 0.02 * H, 0.1 * H, 0.01 * H)], epsilon_infinity=1.5,
                           units='ev', valid_frequency_range=(0.01 * H, 0.5 * H))
        au = CriticalPoint([CPTerm(0.5, 0.02, 0.1, 0.01)], epsilon_infinity=1.5,
                           valid_frequency_range=(0.01, 0.5))
        self.assertLessEqual(np.max(abs(ev.permittivity(w) - au.permittivity(w))), 1e-12)
        for x, y in zip(ev.config.terms[0].__class__.__slots__, ev.config.terms[0].__class__.__slots__):
            self.assertAlmostEqual(getattr(ev.config.terms[0], x), getattr(au.config.terms[0], x), places=12)
        self.assertAlmostEqual(ev.config.valid_frequency_range[0], 0.01, places=14)
        self.assertAlmostEqual(ev.config.valid_frequency_range[1], 0.5, places=14)
        A, W, G, phi = 1.2, 0.09, 0.01, -0.7
        e1 = CriticalPoint.from_etchegoin(1.5, drude=(0.3 * H, 0.005 * H),
                                          terms=[(A, W * H, G * H, phi)], units='ev')
        a1 = CriticalPoint.from_etchegoin(1.5, drude=(0.3, 0.005), terms=[(A, W, G, phi)])
        self.assertLessEqual(np.max(abs(e1.permittivity(w) - a1.permittivity(w))), 1e-12)

    def test_public_export(self):
        import salmonpy
        for n in ('CPTerm', 'CPModelConfig', 'CriticalPoint'):
            self.assertTrue(hasattr(salmonpy, n))
            self.assertIn(n, salmonpy.__all__)


if __name__ == '__main__':
    unittest.main()

"""Critical-point (CP) dielectric terms in atomic Gaussian units; numerics live in native code.

epsilon(omega) = epsilon_infinity + sum((a - i*omega*b) / (w0**2 - omega**2 - i*gamma*omega)),
time convention exp(-i*omega*t). A term with b=0 is a Lorentz-Drude pole with a = f*wp**2.
"""
import ctypes as c
from dataclasses import dataclass, field

import numpy as np

from .bands import HARTREE_EV
from .errors import InputError, RuntimeFailure
from .ld import LorentzDrude, _array, _handles_api

_GRID_POINTS = 40001
_GRID_LOW, _GRID_HIGH = 1e-6, 200.0
_TAIL_POINTS, _TAIL_HIGH = 2000, 1e8
_GRID_LABEL = 'log 1e-6..200 au, 40001; tail log 200..1e8 au, 2000'
_PASSIVITY_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class CPTerm:
    """One critical-point term: numerator a - i*omega*b over w0**2 - omega**2 - i*gamma*omega."""
    a: float
    b: float
    resonance: float
    damping: float


@dataclass(frozen=True, slots=True)
class CPModelConfig:
    """Resolved immutable CP material definition; obtained through material.config."""
    terms: tuple[CPTerm, ...]
    epsilon_infinity: float = 1.0
    valid_frequency_range: tuple | None = None
    units: str = field(default='atomic_gaussian', init=False)

    @property
    def background_permittivity(self):
        return self.epsilon_infinity


def _function(name):
    try:
        fn = getattr(_handles_api().library, name)
    except AttributeError as exc:
        raise RuntimeFailure('native critical-point ABI missing; explicitly rebuild kernels') from exc
    return fn


def _status_error(status):
    if status == 1:
        return InputError('critical-point parameters out of range (epsilon_infinity must be positive; '
                          'resonance and damping nonnegative, not both zero; singular denominator)')
    if status == 4:
        return InputError('critical-point parameters or frequencies are nonfinite')
    return RuntimeFailure(f'native critical-point call failed with status {status}')


class CriticalPoint:
    """Isotropic CP model with native passivity admission. units='ev': a in eV**2; b, resonance, damping in eV."""
    __slots__ = ('_config', '_a', '_b', '_w', '_g', '_eps', '_info')

    def __init__(self, terms, *, epsilon_infinity=1.0, units='au', valid_frequency_range=None,
                 passivity_check=True):
        if units not in ('au', 'ev'):
            raise InputError("units must be 'au' or 'ev'")
        terms = tuple(terms)
        if not terms or not all(isinstance(t, CPTerm) for t in terms):
            raise InputError('terms must be a nonempty sequence of CPTerm')
        raw = _array([[t.a, t.b, t.resonance, t.damping] for t in terms], 'terms', (len(terms), 4))
        eps = _array(epsilon_infinity, 'epsilon_infinity', ())
        if units == 'ev':
            raw[:, 0] /= HARTREE_EV**2
            raw[:, 1:] /= HARTREE_EV
        band = None
        if valid_frequency_range is not None:
            bounds = _array(valid_frequency_range, 'valid_frequency_range', (2,))
            if units == 'ev':
                bounds = bounds / HARTREE_EV
            if bounds[0] < 0 or bounds[1] <= bounds[0]:
                raise InputError('valid_frequency_range must be increasing and nonnegative')
            band = tuple(map(float, bounds))
        self._a, self._b, self._w, self._g = (np.ascontiguousarray(raw[:, i]) for i in range(4))
        self._eps = float(eps)
        self._info = None
        # Native validation always runs; the full passivity check (grid scan plus exact
        # high-frequency rule) only when requested. FDTD paths always rerun it.
        if passivity_check:
            info = self.passivity()
            if info['min_imag'] < -_PASSIVITY_TOLERANCE:
                raise InputError(f"critical-point model is not passive: min Im epsilon = "
                                 f"{info['min_imag']:.6e} at omega = {info['at_frequency']:.6e} au")
            if not info['passive']:
                tail = info['high_frequency']
                raise InputError(f"critical-point model is not passive at high frequency: Im epsilon ~ "
                                 f"{tail['sum_b']:.6e}/omega + {tail['next_coefficient']:.6e}/omega**3 "
                                 f"fails the asymptotic passivity check (inspect the leading and next coefficients)")
        else:
            self._passivity_on(np.array([1.0]))
        self._config = CPModelConfig(
            tuple(CPTerm(*map(float, (a, b, w, g)))
                  for a, b, w, g in zip(self._a, self._b, self._w, self._g)),
            epsilon_infinity=self._eps, valid_frequency_range=band)
        self._a, self._b, self._w, self._g = (np.frombuffer(x.tobytes(), dtype=np.float64)
                                              for x in (self._a, self._b, self._w, self._g))

    def _passivity_on(self, grid):
        fn = _function('sp_cp_passivity')
        fn.argtypes = [c.c_int] + [c.c_void_p] * 4 + [c.c_double, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
        fn.restype = c.c_int
        value, at = c.c_double(), c.c_double()
        grid = np.ascontiguousarray(grid, dtype=np.float64)
        status = fn(self._a.size, *(x.ctypes.data for x in (self._a, self._b, self._w, self._g)),
                    self._eps, grid.size, grid.ctypes.data, c.byref(value), c.byref(at))
        if status:
            raise _status_error(status)
        return value.value, at.value

    @property
    def config(self):
        return self._config

    def permittivity(self, omega):
        """Continuous-model dielectric function. Raise at a real-axis pole."""
        omega = _array(omega, 'omega')
        out = np.empty(omega.shape, dtype=np.complex128)
        fn = _function('sp_cp_permittivity')
        fn.argtypes = [c.c_int] + [c.c_void_p] * 4 + [c.c_double, c.c_int, c.c_void_p, c.c_void_p]
        fn.restype = c.c_int
        status = fn(self._a.size, *(x.ctypes.data for x in (self._a, self._b, self._w, self._g)),
                    self._eps, omega.size, omega.ctypes.data, out.ctypes.data)
        if status:
            raise _status_error(status)
        return out

    def impulse_response(self, times):
        """Causal dispersive susceptibility kernel in atomic units.

        P=chi*E/(4*pi), excluding the instantaneous background. At t=0 return
        the right-hand limit sum(b); at negative times return zero.
        """
        times = _array(times, 'times')
        out = np.empty(times.shape)
        fn = _function('sp_be_cp_impulse')
        fn.argtypes = [c.c_int] + [c.c_void_p] * 4 + [c.c_int] + [c.c_void_p] * 2
        fn.restype = c.c_int
        status = fn(self._a.size, *(v.ctypes.data for v in (self._a, self._b, self._w, self._g)),
                    times.size, times.ctypes.data, out.ctypes.data)
        if status:
            raise _status_error(status)
        return np.frombuffer(out.tobytes(), dtype=np.float64).reshape(times.shape)

    def _high_frequency(self):
        fn = _function('sp_cp_high_frequency')
        fn.argtypes = [c.c_int] + [c.c_void_p] * 4 + [c.c_double] + [c.c_void_p] * 3
        fn.restype = c.c_int
        leading, following, passive = c.c_double(), c.c_double(), c.c_int()
        status = fn(self._a.size, *(x.ctypes.data for x in (self._a, self._b, self._w, self._g)),
                    self._eps, c.byref(leading), c.byref(following), c.byref(passive))
        if status:
            raise _status_error(status)
        return {'sum_b': leading.value, 'next_coefficient': following.value, 'passive': bool(passive.value)}

    def passivity(self):
        """Sampled-grid/tail and asymptotic passivity checks, all in native code.

        min_imag/at_frequency: minimum Im(epsilon) on a fixed log grid 1e-6..200 au (40001 points)
        plus a log tail 200..1e8 au (2000 points). high_frequency: the exact asymptotic rule
        Im eps ~ sum(b)/omega + sum(a*gamma + b*w0**2 - b*gamma**2)/omega**3, requiring sum(b) >= 0
        and, when sum(b) == 0 up to rounding, the omega**-3 coefficient >= 0. passive: both hold
        (min_imag >= -1e-12).
        """
        grid = np.concatenate([np.geomspace(_GRID_LOW, _GRID_HIGH, _GRID_POINTS),
                               np.geomspace(_GRID_HIGH, _TAIL_HIGH, _TAIL_POINTS + 1)[1:]])
        value, at = self._passivity_on(grid)
        tail = self._high_frequency()
        return {'min_imag': value, 'at_frequency': at, 'grid': _GRID_LABEL, 'high_frequency': tail,
                'passive': value >= -_PASSIVITY_TOLERANCE and tail['passive']}

    @classmethod
    def from_lorentz_drude(cls, ld):
        """Exact b=0 CP equivalent of a LorentzDrude model (a = strength * plasma_frequency**2)."""
        if not isinstance(ld, LorentzDrude):
            raise InputError('LorentzDrude required')
        cfg = ld.config
        terms = [CPTerm(f * cfg.plasma_frequency**2, 0.0, w, g)
                 for f, w, g in zip(cfg.strength, cfg.resonance, cfg.damping)]
        return cls(terms, epsilon_infinity=cfg.epsilon_infinity,
                   valid_frequency_range=cfg.valid_frequency_range)

    @classmethod
    def from_etchegoin(cls, epsilon_infinity, drude=None, terms=(), *, units='au',
                       valid_frequency_range=None, passivity_check=True):
        """Etchegoin-Le Ru terms (A, W, G, phi) and optional Drude (wp, gamma) as CP terms."""
        out = []
        if drude is not None:
            wp, gamma = drude
            out.append(CPTerm(wp**2, 0.0, 0.0, gamma))
        for A, W, G, phi in terms:
            out.append(CPTerm(2 * A * W * (W * np.cos(phi) - G * np.sin(phi)),
                              -2 * A * W * np.sin(phi),
                              float(np.sqrt(W**2 + G**2)), 2 * G))
        return cls(out, epsilon_infinity=epsilon_infinity, units=units,
                   valid_frequency_range=valid_frequency_range, passivity_check=passivity_check)

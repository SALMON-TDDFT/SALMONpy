"""Continuous-frequency TL/CL references. Not a time-domain material kernel.

Atomic Gaussian units at the API boundary; explicit units='ev' converts energy
parameters when constructing a model. Returned model units
and later permittivity frequencies are always atomic units.
"""
import ctypes as c
from dataclasses import asdict, dataclass, field
import numpy as np
from .bands import HARTREE_EV
from .errors import InputError, RuntimeFailure
from .ld import _array, _handles_api


@dataclass(frozen=True)
class BandOscillator:
    amplitude: float
    resonance: float
    damping: float


@dataclass(frozen=True)
class BandEdgeConfig:
    model: str
    epsilon_infinity: float
    gap: float
    oscillators: tuple
    edge_width: float
    urbach_energy: float
    quadrature_order: int
    units: str = field(default='atomic_gaussian', init=False)


def _entry(name):
    try:
        return getattr(_handles_api().library, name)
    except AttributeError as exc:
        raise RuntimeFailure('band-edge reference ABI missing; use a matching wheel or explicitly build kernels') from exc


def _status(code):
    if code == 3:
        raise RuntimeFailure('band-edge workspace allocation failed')
    if code:
        raise InputError('invalid/nonfinite band-edge parameters, frequencies or quadrature; status=' + str(code))


def _quadrature(order):
    if type(order) is not int or not 4 <= order <= 256:
        raise InputError('quadrature_order must be an integer from 4 to 256')
    x, w = np.empty(order), np.empty(order)
    fn = _entry('sp_be_quadrature')
    fn.argtypes = [c.c_int, c.c_void_p, c.c_void_p]
    fn.restype = c.c_int
    _status(fn(order, x.ctypes.data, w.ctypes.data))
    return x, w


def _evaluate(kind, n, parameters, omega, nodes, weights):
    out = np.empty(omega.size, dtype=np.complex128)
    join = c.c_double()
    fn = _entry('sp_be_eval')
    fn.argtypes = [c.c_int]*4 + [c.c_void_p]*6
    fn.restype = c.c_int
    _status(fn(kind, n, omega.size, nodes.size, parameters.ctypes.data, omega.ctypes.data,
               nodes.ctypes.data, weights.ctypes.data, out.ctypes.data, c.byref(join)))
    return out, join.value


class BandEdge:
    """Immutable positive-frequency reference model; all spectral numerics are Fortran.

    TL has an exact zero-loss gap. CL requires edge_width and may use a positive
    urbach_energy. Its tail joins the total absorption at the first point where
    d log(E*epsilon2)/dE = 1/urbach_energy, ensuring value and slope continuity.
    Positive amplitudes give nonnegative absorption by construction. There is no
    FDTD new_state/step operation; a time-domain approximation needs validation.
    """
    __slots__ = ('_config', '_parameters', '_nodes', '_weights', '_join')

    def __init__(self, model, *, gap, oscillators, epsilon_infinity=1.,
                 edge_width=None, urbach_energy=None, quadrature_order=32, units='au'):
        if model not in ('tl', 'cl') or units not in ('au', 'ev'):
            raise InputError("model is 'tl'/'cl'; units is 'au'/'ev'")
        poles = tuple(oscillators)
        if not poles or not all(isinstance(p, BandOscillator) for p in poles):
            raise InputError('nonempty BandOscillator sequence required')
        if model == 'tl' and (edge_width is not None or urbach_energy is not None):
            raise InputError('TL has no Cody width or Urbach tail')
        if model == 'cl' and edge_width is None:
            raise InputError('CL requires an explicit edge_width')
        raw = _array([epsilon_infinity, gap, *[v for p in poles for v in
                     (p.amplitude, p.resonance, p.damping)],
                      0. if edge_width is None else edge_width,
                      0. if urbach_energy is None else urbach_energy], 'band-edge parameters')
        if units == 'ev':
            raw[1:] /= HARTREE_EV
        nodes, weights = _quadrature(quadrature_order)
        _, join = _evaluate(int(model == 'cl'), len(poles), raw, np.array([1.]), nodes, weights)
        converted = tuple(BandOscillator(*map(float, raw[2+3*i:5+3*i])) for i in range(len(poles)))
        self._config = BandEdgeConfig(model, float(raw[0]), float(raw[1]), converted,
                                      float(raw[-2]), float(raw[-1]), quadrature_order)
        self._parameters = np.frombuffer(raw.tobytes(), dtype=np.float64)
        self._nodes = np.frombuffer(nodes.tobytes(), dtype=np.float64)
        self._weights = np.frombuffer(weights.tobytes(), dtype=np.float64)
        self._join = join

    @classmethod
    def from_config(cls, config, *, quadrature_order=None):
        """Recreate an independent continuous reference; no time propagation."""
        if not isinstance(config, BandEdgeConfig):
            raise InputError('BandEdgeConfig required')
        return cls(config.model, gap=config.gap, oscillators=config.oscillators,
                   epsilon_infinity=config.epsilon_infinity,
                   edge_width=config.edge_width if config.model == 'cl' else None,
                   urbach_energy=config.urbach_energy if config.model == 'cl' else None,
                   quadrature_order=config.quadrature_order if quadrature_order is None else quadrature_order)

    @property
    def config(self):
        return self._config

    @property
    def tail_join(self):
        """Derived tail-join photon energy, atomic units; gap for a hard edge."""
        return self._join

    def permittivity(self, omega):
        """Evaluate strictly positive angular frequencies in atomic units."""
        w = _array(omega, 'omega')
        flat = np.ascontiguousarray(w.reshape(-1))
        result, _ = _evaluate(int(self.config.model == 'cl'), len(self.config.oscillators),
                              self._parameters, flat, self._nodes, self._weights)
        return np.frombuffer(result.tobytes(), dtype=np.complex128).reshape(w.shape)


    def impulse_response(self, times, *, cutoff, panels):
        """Return the causal dispersive susceptibility kernel, in atomic units.

        P(t) = integral chi(t-s)*E(s) ds/(4*pi); epsilon_infinity is separate.
        Explicit spectral cutoff and panel count are required. The returned
        analytic tail bound does not include numerical quadrature error; refine
        panels/order separately. This is a reference, not an FDTD stepper.
        """
        if type(panels) is not int or not 1 <= panels <= 2147483647:
            raise InputError('panels must be an integer from 1 to 2147483647')
        if isinstance(cutoff, (bool, np.bool_)):
            raise InputError('cutoff must be a finite positive energy in atomic units')
        try:
            cutoff = float(cutoff)
        except (TypeError, ValueError) as exc:
            raise InputError('cutoff must be a finite positive energy in atomic units') from exc
        t = _array(times, 'times')
        flat = np.ascontiguousarray(t.reshape(-1))
        out = np.empty(flat.size)
        tail = c.c_double()
        fn = _entry('sp_be_impulse')
        fn.argtypes = [c.c_int] * 5 + [c.c_void_p] * 2 + [c.c_double] + [c.c_void_p] * 4
        fn.restype = c.c_int
        _status(fn(int(self.config.model == 'cl'), len(self.config.oscillators),
                   flat.size, self._nodes.size, panels, self._parameters.ctypes.data,
                   flat.ctypes.data, cutoff, self._nodes.ctypes.data,
                   self._weights.ctypes.data, out.ctypes.data, c.byref(tail)))
        values = np.frombuffer(out.tobytes(), dtype=np.float64).reshape(t.shape)
        return values, {
            'spectral_cutoff_au': float(cutoff),
            'panels': panels,
            'quadrature_order': self.config.quadrature_order,
            'spectral_tail_absolute_bound': tail.value,
            'quadrature_error_bounded': False,
        }


def fit_band_edge(omega, epsilon, *, initial, imaginary_weighting='relative',
                  imaginary_floor=.05, minimum_epsilon_infinity=1.,
                  starts=3, seed=11, max_evaluations=400):
    """Fit a TL/CL reference with SciPy; Fortran evaluates spectrum and residuals.

    Frequencies and initial model use atomic units. The 'log' imaginary residual
    resolves the transparent tail using an explicit positive imaginary_floor.
    These weights define the fit, not a physical acceptance criterion.
    """
    if not isinstance(initial, BandEdge):
        raise InputError('explicit initial BandEdge required')
    if imaginary_weighting not in ('relative', 'log'):
        raise InputError("imaginary_weighting is 'relative' or 'log'")
    for name, value in [('starts', starts), ('max_evaluations', max_evaluations)]:
        if type(value) is not int or value < 1:
            raise InputError(name + ' must be a positive integer')
    if type(seed) is not int or seed < 0:
        raise InputError('seed must be a nonnegative integer')
    if not np.isfinite(imaginary_floor) or imaginary_floor <= 0:
        raise InputError('imaginary_floor must be finite and positive')
    if not np.isfinite(minimum_epsilon_infinity) or minimum_epsilon_infinity <= 0:
        raise InputError('minimum_epsilon_infinity must be finite and positive')
    w = _array(omega, 'omega')
    target = np.asarray(epsilon, dtype=np.complex128).copy()
    if (w.ndim != 1 or target.shape != w.shape or w.size < 2
            or np.any(w <= 0) or np.any(np.diff(w) <= 0)):
        raise InputError('ordered positive frequency samples and matching epsilon required')
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise InputError('band-edge fitting requires SciPy in the active environment') from exc
    cfg = initial.config
    n = len(cfg.oscillators)
    base = initial._parameters.copy()
    active = [0, 1, *range(2, 2+3*n)]
    if cfg.model == 'cl':
        active.append(2+3*n)
        if cfg.urbach_energy > 0:
            active.append(3+3*n)
    active = np.asarray(active)
    lower = np.full(base.size, 1e-8)
    upper = np.full(base.size, np.inf)
    lower[0] = minimum_epsilon_infinity
    lower[1] = 0.
    upper[1] = .99*w[-1]
    for i in range(n):
        upper[3+3*i] = 10*w[-1]
        upper[4+3*i] = 10*w[-1]
    best = None
    residual_fn = _entry('sp_be_residual')
    residual_fn.argtypes = [c.c_int, c.c_int, c.c_double] + [c.c_void_p]*4
    residual_fn.restype = c.c_int

    def residual(x):
        p = base.copy()
        p[active] = x
        values, _ = _evaluate(int(cfg.model == 'cl'), n, p, w, initial._nodes, initial._weights)
        r, stats = np.empty(2*w.size), np.empty(3)
        _status(residual_fn(w.size, int(imaginary_weighting == 'log'), imaginary_floor,
                            target.ctypes.data, values.ctypes.data, r.ctypes.data, stats.ctypes.data))
        return r

    # Reject invalid targets before invoking the optimizer.
    x0 = np.maximum(base[active], lower[active]+1e-12)
    x0 = np.minimum(x0, upper[active]-1e-12)
    residual(x0)
    rng = np.random.default_rng(seed)
    for start in range(starts):
        x = x0.copy()
        if start:
            x[2:] *= np.exp(rng.uniform(-.35, .35, x.size-2))
            x = np.clip(x, lower[active]+1e-12, upper[active]-1e-12)
        sol = least_squares(residual, x, bounds=(lower[active], upper[active]),
                            x_scale='jac', max_nfev=max_evaluations,
                            ftol=1e-10, xtol=1e-10, gtol=1e-10)
        key = (not sol.success, float(sol.cost))
        if best is None or key < best[0]:
            best = key, sol
    sol = best[1]
    p = base.copy()
    p[active] = sol.x
    model = BandEdge(cfg.model, gap=p[1], epsilon_infinity=p[0],
                     oscillators=[BandOscillator(*p[2+3*i:5+3*i]) for i in range(n)],
                     edge_width=p[-2] if cfg.model == 'cl' else None,
                     urbach_energy=p[-1] if cfg.model == 'cl' and cfg.urbach_energy else None,
                     quadrature_order=cfg.quadrature_order)
    values = model.permittivity(w)
    r, stats = np.empty(2*w.size), np.empty(3)
    _status(residual_fn(w.size, int(imaginary_weighting == 'log'), imaginary_floor,
                        target.ctypes.data, values.ctypes.data, r.ctypes.data, stats.ctypes.data))
    return model, {'converged': bool(sol.success), 'status': int(sol.status),
                   'message': str(sol.message), 'evaluations': int(sol.nfev),
                   'relative_rms': float(stats[0]), 'max_weighted_error': float(stats[1]),
                   'max_imag_absolute_error': float(stats[2]),
                   'imaginary_weighting': imaginary_weighting, 'imaginary_floor': imaginary_floor,
                   'minimum_epsilon_infinity': minimum_epsilon_infinity,
                   'starts': starts, 'seed': seed, 'time_domain_supported': False}


def reference_diagnostics(omega, measured, fitted, *, transparent_max_energy):
    """Fortran diagnostics for a caller-selected low-energy window, in atomic units.

    The window is an analysis choice, not an inferred band gap or acceptance test.
    """
    w = _array(omega, 'omega')
    a = np.ascontiguousarray(measured, dtype=np.complex128)
    b = np.ascontiguousarray(fitted, dtype=np.complex128)
    if w.ndim != 1 or a.shape != w.shape or b.shape != w.shape:
        raise InputError('matching one-dimensional reference arrays required')
    stats, residual, region = np.empty(3), np.empty(2*w.size), np.empty(5)
    fn = _entry('sp_be_residual')
    fn.argtypes = [c.c_int,c.c_int,c.c_double] + [c.c_void_p]*4
    fn.restype = c.c_int
    _status(fn(w.size, 0, 1., a.ctypes.data,b.ctypes.data,residual.ctypes.data,stats.ctypes.data))
    fn = _entry('sp_be_region')
    fn.argtypes = [c.c_int,c.c_void_p,c.c_double] + [c.c_void_p]*3
    fn.restype = c.c_int
    _status(fn(w.size,w.ctypes.data,transparent_max_energy,a.ctypes.data,b.ctypes.data,region.ctypes.data))
    return {'relative_rms':float(stats[0]), 'max_weighted_error':float(stats[1]),
            'low_energy_measured_max_imag':float(region[0]),
            'low_energy_model_max_imag':float(region[1]),
            'low_energy_max_abs_imag_error':float(region[2]),
            'high_energy_max_abs_imag_error':float(region[3]),
            'low_energy_samples':int(region[4]),
            'transparent_max_energy_au':transparent_max_energy}


def _rational_model(poles, residues, constant, epsilon_infinity):
    from .critical_point import CPTerm, CriticalPoint
    poles = np.ascontiguousarray(poles, dtype=np.complex128)
    residues = np.ascontiguousarray(residues, dtype=np.complex128)
    if poles.ndim != 1 or residues.shape != poles.shape or poles.size < 1:
        raise InputError('matching nonempty pole/residue vectors required')
    terms = np.empty((poles.size, 4))
    background = c.c_double()
    constant_array = np.array([constant], dtype=np.complex128)
    fn = _entry('sp_be_rational')
    fn.argtypes = [c.c_int] + [c.c_void_p] * 3 + [c.c_double] + [c.c_void_p] * 2
    fn.restype = c.c_int
    _status(fn(poles.size, poles.ctypes.data, residues.ctypes.data,
               constant_array.ctypes.data, epsilon_infinity, terms.ctypes.data, c.byref(background)))
    return CriticalPoint([CPTerm(*row) for row in terms], epsilon_infinity=background.value,
                         passivity_check=False), terms


def approximate_band_edge(reference, omega, *, rtol=1e-8, max_terms=80,
                          repair_pole=None, transparent_max_energy):
    """Create an explicit CP candidate with SciPy AAA, without FDTD execution.

    All energies are atomic units. Unstable poles are rejected, not reflected.
    The real-symmetrized rational function is converted by Fortran. Optional
    repair_pole selects a positive Debye relaxation rate; the added absorption
    and response errors are recorded. A failed passivity check returns None
    and its report. Accuracy and applicability remain the caller's judgment.
    """
    if not isinstance(reference, BandEdge):
        raise InputError('BandEdge reference required')
    if type(max_terms) is not int or max_terms < 2:
        raise InputError('max_terms must be an integer >= 2')
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise InputError('rtol must be finite and between zero and one')
    if repair_pole is not None and (isinstance(repair_pole, (bool, np.bool_))
                                    or not np.isfinite(repair_pole) or repair_pole <= 0):
        raise InputError('repair_pole must be a positive finite energy or None')
    w = _array(omega, 'omega')
    if w.ndim != 1 or w.size < 2 or np.any(w <= 0) or np.any(np.diff(w) <= 0):
        raise InputError('strictly increasing positive frequency samples required')
    if not np.isfinite(transparent_max_energy) or transparent_max_energy <= 0:
        raise InputError('transparent_max_energy must be finite and positive')
    try:
        from scipy.interpolate import AAA
    except ImportError as exc:
        raise InputError('rational approximation requires SciPy >= 1.15 with interpolate.AAA') from exc
    target = reference.permittivity(w)
    points = np.empty(2 * w.size, dtype=np.complex128)
    values = np.empty_like(points)
    prepare = _entry('sp_be_samples')
    prepare.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_double, c.c_void_p, c.c_void_p]
    prepare.restype = c.c_int
    _status(prepare(w.size, w.ctypes.data, target.ctypes.data,
                    reference.config.epsilon_infinity, points.ctypes.data, values.ctypes.data))
    rational = AAA(points, values, rtol=rtol, max_terms=max_terms)
    poles = rational.poles()
    residues = rational.residues()
    constant = complex(rational(1e30))
    report = {
        'method': 'scipy-AAA-real-symmetrized',
        'rtol': float(rtol),
        'max_terms': max_terms,
        'pole_count': int(poles.size),
        'repair_pole_au': repair_pole,
        'repair_strength': 0.,
        'automatic_physical_acceptance': False,
        'samples': int(w.size),
        'sample_range_au': [float(w[0]), float(w[-1])],
        'poles': [[float(p.real), float(p.imag)] for p in poles],
        'residues': [[float(p.real), float(p.imag)] for p in residues],
        'constant': [constant.real, constant.imag],
    }
    try:
        candidate, terms = _rational_model(poles, residues, constant, reference.config.epsilon_infinity)
    except InputError as exc:
        report['failure'] = 'unstable_or_invalid_rational_model'
        report['detail'] = str(exc)
        return None, report
    report['before_repair'] = reference_diagnostics(
        w, target, candidate.permittivity(w), transparent_max_energy=transparent_max_energy)
    if repair_pole is not None:
        from .critical_point import CPTerm, CriticalPoint
        grid = np.unique(np.concatenate((np.geomspace(1e-6, 200., 40001),
                                         np.geomspace(200., 1e8, 2000), w)))
        strength = c.c_double()
        correction = np.empty(4)
        fn = _entry('sp_be_repair')
        fn.argtypes = [c.c_int, c.c_void_p, c.c_int, c.c_void_p, c.c_double,
                       c.c_void_p, c.c_void_p]
        fn.restype = c.c_int
        _status(fn(terms.shape[0], terms.ctypes.data, grid.size, grid.ctypes.data,
                   repair_pole, c.byref(strength), correction.ctypes.data))
        report['repair_strength'] = strength.value
        if strength.value > 0:
            candidate = CriticalPoint([*candidate.config.terms, CPTerm(*correction)],
                                      epsilon_infinity=candidate.config.epsilon_infinity,
                                      passivity_check=False)
    report['parameters'] = asdict(candidate.config)
    report['passivity'] = candidate.passivity()
    report['after_repair'] = reference_diagnostics(
        w, target, candidate.permittivity(w), transparent_max_energy=transparent_max_energy)
    if not report['passivity']['passive']:
        report['failure'] = 'passivity_check_failed'
        return None, report
    return candidate, report

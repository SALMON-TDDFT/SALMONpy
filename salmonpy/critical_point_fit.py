"""Passivity-constrained SLSQP fitting of critical-point (CP) models.

Port of the offline prototype (smooth_fit / slsqp_fit / slsqp_imweight_fit /
template_fit). Model: epsilon = eps_inf + sum (a - i*w*b)/(w0**2 - w**2 - i*gamma*w), atomic
Gaussian units, exp(-i*w*t). A CP phase c (b = c*a*gamma/w0**2, c in [-2, 4]) is fitted, so
passivity is a global constraint, not term by term:

* Im eps >= 1e-6*min(1, w/w_lo, w_hi/w) on 3000 log points 1e-5..20 au plus 400 band points,
  scaled by CON_SCALE (SLSQP tolerates small violations; scaling tightens them);
* sum(b) >= 0 (Im eps ~ sum(b)/w as w -> infinity);
* without a Drude term, low-frequency slope sum (a*gamma - b*w0**2)/w0**4 >= 0.

The objective and constraints are evaluated in NumPy inside the SLSQP loop (thousands of calls
on 3400-point grids; a ctypes round trip with model validation each time buys nothing). The
final passivity verdict is the native CriticalPoint.passivity() check (40001-point log scan
1e-6..200 au plus a 2000-point log tail to 1e8 au, min Im eps >= -1e-12, and the exact
high-frequency rule sum(b) >= 0); a non-passive candidate is never returned.
"""
import warnings
from dataclasses import dataclass

import numpy as np

from .bands import HARTREE_EV
from .critical_point import CPTerm, CriticalPoint, CPModelConfig
from .errors import InputError, RuntimeFailure

CON_GRID = np.geomspace(1e-5, 20.0, 3000)
CON_SCALE = 1e4
MARGIN = 1e-6
DENSE = 400
LAMBDA = 1.0
IM_FLOOR = 0.05
PASSIVITY_TOLERANCE = 1e-12
WEIGHTINGS = ('abs', 'im_rel', 'nk')
_A_LOW, _A_HIGH = 1e-8, 10.0
_C_LOW, _C_HIGH = -2.0, 4.0
_EINF_LOW, _EINF_HIGH = 1e-3, 30.0


@dataclass(frozen=True, slots=True)
class CPFitReport:
    """Diagnostics of fit_critical_point; errors refer to the supplied samples."""
    relative_rms_error: float
    pointwise_weighted_max: float
    im_rel_max: float | None
    passive: bool
    min_imag: float
    selected_start: str
    starts_passive: int
    starts: int
    weighting: str
    slsqp_status: int
    converged: bool = True


def _permittivity(w, einf, a, w0, g, b):
    """NumPy epsilon(w) for term arrays (T,), frequencies (N,)."""
    w = np.asarray(w, dtype=float)
    num = a[:, None] - 1j * w[None, :] * b[:, None]
    den = w0[:, None] ** 2 - w[None, :] ** 2 - 1j * g[:, None] * w[None, :]
    return einf + np.sum(num / den, axis=0)


def _nk(eps):
    root = np.sqrt(np.asarray(eps, dtype=complex))
    return np.where(root.imag < 0, -root, root)


class _Problem:
    """Free-structure CP problem: x = [eps_inf, (drude a, gamma), (a, w0, gamma, c) * terms]."""

    def __init__(self, w, eps, terms, drude, weighting, gamma_floor, drude_floor,
                 minimum_epsilon_infinity=_EINF_LOW, signed_amplitudes=False,
                 phase_bounds=(_C_LOW, _C_HIGH), imaginary_error_floor=IM_FLOOR,
                 passivity_margin=MARGIN):
        self.w, self.eps, self.n, self.drude, self.weighting = w, eps, terms, drude, weighting
        self.weight = np.maximum(1.0, np.abs(eps))
        self.imaginary_error_floor = imaginary_error_floor
        self.dense = np.linspace(w[0], w[-1], DENSE)
        from scipy.interpolate import PchipInterpolator
        self.ref = (PchipInterpolator(w, eps.real)(self.dense)
                    + 1j * PchipInterpolator(w, eps.imag)(self.dense))
        self.dense_factor = np.sqrt(DENSE / w.size) / LAMBDA
        self.nk_data, self.nk_ref = _nk(eps), _nk(self.ref)
        if weighting == 'nk' and (np.any(self.nk_data.real <= 0) or np.any(self.nk_data.imag <= 0)
                                  or np.any(self.nk_ref.real <= 0) or np.any(self.nk_ref.imag <= 0)):
            raise InputError("weighting 'nk' requires n > 0 and k > 0 at every sample")
        self.gamma_floor, self.drude_floor = gamma_floor, drude_floor
        w_lo = min(0.01, 0.5 * w[0])
        lo, hi, log = [minimum_epsilon_infinity], [_EINF_HIGH], [False]
        if drude:
            lo += [_A_LOW, drude_floor]; hi += [_A_HIGH, 1.0]; log += [True, True]
        for _ in range(terms):
            lo += [-_A_HIGH if signed_amplitudes else _A_LOW, w_lo, gamma_floor, phase_bounds[0]]
            hi += [_A_HIGH, 3.0 * w[-1], 1.0, phase_bounds[1]]
            log += [not signed_amplitudes, False, True, False]
        self.lo, self.hi, self.log = np.array(lo), np.array(hi), np.array(log)
        self.ulo = np.where(self.log, np.log(np.where(self.log, self.lo, 1.0)), self.lo)
        self.uhi = np.where(self.log, np.log(np.where(self.log, self.hi, 1.0)), self.hi)
        self.cgrid = np.concatenate([CON_GRID, self.dense])
        self.margin = passivity_margin * np.minimum.reduce([np.ones_like(self.cgrid), self.cgrid / w[0], w[-1] / self.cgrid])

    def x(self, u):
        return np.where(self.log, np.exp(u), u)

    def u(self, x):
        x = np.clip(x, self.lo, self.hi)
        return np.where(self.log, np.log(np.where(self.log, x, 1.0)), x)

    def unpack(self, x):
        einf, rest = x[0], x[1:]
        a, w0, g, b = (np.empty(0) for _ in range(4))
        if self.drude:
            a, w0, g, b = (np.array([v]) for v in (rest[0], 0.0, rest[1], 0.0))
            rest = rest[2:]
        t = rest.reshape(-1, 4)
        ta, tw, tg, tc = t.T
        return (einf, np.concatenate([a, ta]), np.concatenate([w0, tw]), np.concatenate([g, tg]),
                np.concatenate([b, tc * ta * tg / tw**2]))

    def _part(self, model, data, data_nk, scale=1.0):
        if self.weighting == 'abs':
            r = (model - data) / np.maximum(1.0, np.abs(data)) / scale
            return [r.real, r.imag]
        if self.weighting == 'im_rel':
            re = (model.real - data.real) / np.maximum(1.0, np.abs(data))
            im = (model.imag - data.imag) / np.maximum(data.imag, self.imaginary_error_floor)
        else:
            m = _nk(model)
            re = (m.real - data_nk.real) / np.abs(data_nk.real)
            im = (m.imag - data_nk.imag) / np.abs(data_nk.imag)
        return [re / scale, im / scale]

    def objective(self, u):
        einf, a, w0, g, b = self.unpack(self.x(u))
        out = self._part(_permittivity(self.w, einf, a, w0, g, b), self.eps, self.nk_data)
        out += self._part(_permittivity(self.dense, einf, a, w0, g, b), self.ref, self.nk_ref, self.dense_factor)
        value = float(np.sum(np.concatenate(out) ** 2))
        return value if np.isfinite(value) else 1e30

    def constraints(self, u):
        einf, a, w0, g, b = self.unpack(self.x(u))
        im = _permittivity(self.cgrid, einf, a, w0, g, b).imag - self.margin
        extra = [float(np.sum(b))]
        if not self.drude:
            res = w0 > 0
            extra.append(float(np.sum((a[res] * g[res] - b[res] * w0[res]**2) / w0[res]**4)))
        out = CON_SCALE * np.concatenate([im, extra])
        return np.where(np.isfinite(out), out, -1e30)

    def terms_to_x(self, einf, terms):
        """Map CPTerm-like (a, b, w0, g) tuples to x; the Drude term (w0 == 0) is split off."""
        terms = list(terms)
        x = [einf]
        if self.drude:
            d = min(terms, key=lambda t: t[2])
            terms.remove(d)
            x += [d[0], d[3]]
        terms = sorted(terms, key=lambda t: -t[0])[:self.n]
        while len(terms) < self.n:
            terms.append((1e-6, 0.0, 0.1 + 0.03 * len(terms), 0.01))
        for a, b, w0, g in terms:
            w0 = max(w0, self.lo[-3])
            x += [a, w0, g, b * w0**2 / (a * g) if a * g > 0 else 0.0]
        return np.array(x, float)

    def starts(self, count, rng):
        """Deterministic spread start followed by seeded random starts."""
        w = self.w
        scale = max(float(np.median(self.eps.imag)), IM_FLOOR)
        out = []
        for k in range(count):
            x = []
            spread = k == 0
            x.append(2.0 if spread else rng.uniform(1.0, 4.0))
            if self.drude:
                a_d = max(-float(self.eps.real[0]) * w[0]**2, 1e-3)
                x += [a_d if spread else a_d * np.exp(rng.uniform(-1, 1)),
                      max(self.drude_floor, 0.002) if spread else
                      np.exp(rng.uniform(np.log(self.drude_floor), np.log(max(0.01, 2 * self.drude_floor))))]
            for j in range(self.n):
                if spread:
                    w0 = w[0] + (1.2 * w[-1] - w[0]) * (j + 0.5) / self.n
                    g, c = max(0.02, 2 * self.gamma_floor), 0.3
                else:
                    w0 = rng.uniform(w[0], 1.3 * w[-1])
                    g = np.exp(rng.uniform(np.log(self.gamma_floor), np.log(max(0.1, 3 * self.gamma_floor))))
                    c = rng.uniform(0, 1)
                a = scale * g * w0 * (1.0 if spread else np.exp(rng.uniform(-1.5, 1.5)))
                x += [a, w0, g, c]
            out.append(('spread' if spread else f'random{k}', np.clip(np.array(x), self.lo, self.hi)))
        return out


def _count(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise InputError(f'{name} must be an integer >= {minimum}')
    return int(value)


def fit_critical_point(omega, epsilon=None, *, nk=None, terms, drude, units, weighting='im_rel',
                       initial=None, starts=8, seed=0, max_iterations=600,
                       minimum_damping_ev=0.1, minimum_drude_damping_ev=0.01,
                       minimum_epsilon_infinity=_EINF_LOW, signed_amplitudes=False,
                       phase_bounds=(_C_LOW, _C_HIGH), imaginary_error_floor=IM_FLOOR,
                       passivity_margin=MARGIN):
    """Fit a passive CP model: `terms` CP terms plus an optional Drude term (resonance 0, b=0).

    omega: increasing positive frequencies (units 'au' or 'ev'); data is epsilon (N,) or nk (N, 2).
    weighting: 'abs' |d eps|/max(1,|eps|); 'im_rel' adds relative Im error (Im floor 0.05);
    'nk' relative n,k errors. Constrained SLSQP from `starts` seeded starts (plus `initial`, a
    CriticalPoint or CPModelConfig, if given); the lowest-objective start that passes the native
    passivity check (grid scan plus exact high-frequency rule) is returned; converged starts (SLSQP status 0) are preferred over
    unconverged ones (then a RuntimeWarning is issued and report.converged is False). No
    minimum_epsilon_infinity sets the fitted background lower bound (default 0.001);
    set it to 1.0 for candidates that avoid a sub-vacuum background CFL penalty.
    signed_amplitudes=True permits signed resonant coefficients; Drude weight
    stays positive and the same total-model passivity checks apply. phase_bounds
    explicitly sets the resonant phase-parameter interval (default -2 to 4).
    imaginary_error_floor controls the im_rel denominator (default .05);
    passivity_margin=0 avoids forcing positive absorption in a transparent band. No
    global-optimum guarantee is given: SLSQP is local, so use several starts. Raises
    RuntimeFailure when no start is passive.
    """
    for name, value, zero in (('imaginary_error_floor', imaginary_error_floor, False),
                               ('passivity_margin', passivity_margin, True)):
        value_array = np.asarray(value)
        if (value_array.ndim != 0 or value_array.dtype.kind not in 'iuf'
                or not np.isfinite(float(value_array))
                or (float(value_array) < 0 if zero else float(value_array) <= 0)):
            requirement = 'nonnegative' if zero else 'positive'
            raise InputError(name + ' must be a finite ' + requirement + ' scalar')
    phase = np.asarray(phase_bounds)
    if (phase.shape != (2,) or phase.dtype.kind not in 'iuf'
            or not np.isfinite(phase).all() or phase[0] >= phase[1]):
        raise InputError('phase_bounds must contain two finite increasing real bounds')
    phase_bounds = tuple(map(float, phase))
    lower = np.asarray(minimum_epsilon_infinity)
    if (lower.ndim != 0 or lower.dtype.kind not in 'iuf'
            or not np.isfinite(float(lower)) or not 0 < float(lower) < _EINF_HIGH):
        raise InputError('minimum_epsilon_infinity must be finite, positive and below 30')
    minimum_epsilon_infinity = float(lower)
    if units not in ('au', 'ev'):
        raise InputError("units must be 'au' or 'ev'")
    if weighting not in WEIGHTINGS:
        raise InputError(f'weighting must be one of {WEIGHTINGS}')
    if type(signed_amplitudes) is not bool:
        raise InputError('signed_amplitudes must be boolean')
    if type(drude) is not bool:
        raise InputError('drude must be boolean')
    terms = _count(terms, 'terms', 1 if not drude else 0)
    if terms < 1 and not drude:
        raise InputError('terms must be at least 1')
    starts = _count(starts, 'starts', 1)
    max_iterations = _count(max_iterations, 'max_iterations', 1)
    seed = _count(seed, 'seed', 0)
    floors = []
    for name, value in (('minimum_damping_ev', minimum_damping_ev), ('minimum_drude_damping_ev', minimum_drude_damping_ev)):
        value = np.asarray(value)
        if value.ndim != 0 or value.dtype.kind not in 'iuf' or not 0 < float(value) < HARTREE_EV:
            raise InputError(f'{name} must be a positive real scalar below one hartree')
        floors.append(float(value) / HARTREE_EV)
    try:
        from scipy.optimize import minimize
        import scipy.interpolate  # noqa: F401
    except ImportError as exc:
        raise InputError('Critical-point fitting requires SciPy in the active environment; '
                         'install the fit dependencies for your supplied SALMONpy wheel') from exc
    w = np.array(omega, dtype=float)
    if w.ndim != 1 or w.size < 2 or not np.isfinite(w).all() or np.any(w <= 0) or np.any(np.diff(w) <= 0):
        raise InputError('omega must be finite, positive and strictly increasing with at least 2 samples')
    if nk is not None:
        if epsilon is not None:
            raise InputError('supply epsilon or nk, not both')
        data = np.array(nk, dtype=float)
        if data.shape != (w.size, 2) or not np.isfinite(data).all() or np.any(data < 0):
            raise InputError('nk must be finite and nonnegative with shape (N, 2)')
        eps = (data[:, 0] + 1j * data[:, 1])**2
    elif epsilon is None:
        raise InputError('supply epsilon or nk')
    else:
        eps = np.array(epsilon, dtype=complex)
        if eps.shape != w.shape or not np.isfinite(eps).all():
            raise InputError('epsilon must be finite with shape (N,)')
    if units == 'ev':
        w = w / HARTREE_EV
    prob = _Problem(w, eps, terms, drude, weighting, floors[0], floors[1],
                    minimum_epsilon_infinity=minimum_epsilon_infinity,
                    signed_amplitudes=signed_amplitudes, phase_bounds=phase_bounds,
                    imaginary_error_floor=float(imaginary_error_floor),
                    passivity_margin=float(passivity_margin))
    rng = np.random.default_rng(seed)
    candidates = prob.starts(starts, rng)
    if initial is not None:
        cfg = initial.config if isinstance(initial, CriticalPoint) else initial
        if not isinstance(cfg, CPModelConfig):
            raise InputError('initial must be a CriticalPoint or CPModelConfig')
        if not signed_amplitudes and any(t.a <= 0 for t in cfg.terms):
            raise InputError('initial signed amplitudes require signed_amplitudes=True')
        n_drude = sum(1 for t in cfg.terms if t.resonance == 0)
        if len(cfg.terms) != terms + int(drude) or n_drude != int(drude):
            raise InputError('initial model must match terms and drude')
        candidates.insert(0, ('initial', prob.terms_to_x(cfg.epsilon_infinity,
                                                         [(t.a, t.b, t.resonance, t.damping) for t in cfg.terms])))
    band = (float(w[0]), float(w[-1]))
    best = None
    n_passive = 0
    for label, x0 in candidates:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with np.errstate(all='ignore'):
                sol = minimize(prob.objective, np.clip(prob.u(x0), prob.ulo, prob.uhi), method='SLSQP', bounds=list(zip(prob.ulo, prob.uhi)),
                               constraints=[{'type': 'ineq', 'fun': prob.constraints}],
                               options={'maxiter': max_iterations, 'ftol': 1e-12})
        einf, a, w0, g, b = prob.unpack(prob.x(sol.x))
        try:
            model = CriticalPoint([CPTerm(float(p), float(q), float(r), float(s)) for p, q, r, s in zip(a, b, w0, g)],
                                  epsilon_infinity=float(einf), units='au', valid_frequency_range=band,
                                  passivity_check=False)
            info = model.passivity()
        except InputError:
            continue
        min_imag = info['min_imag']
        if not (min_imag >= -PASSIVITY_TOLERANCE and info['passive']):
            continue
        n_passive += 1
        key = (int(sol.status) != 0, float(sol.fun))   # converged starts first, then objective
        if best is None or key < best[0]:
            best = (key, model, min_imag, label, int(sol.status))
    if best is None:
        raise RuntimeFailure(f'no passive critical-point fit among {len(candidates)} starts; '
                             'try more starts, another seed or fewer terms')
    _, model, min_imag, label, status = best
    if status != 0:
        warnings.warn(f'no converged SLSQP start passed passivity; returning an unconverged passive result '
                      f'(SLSQP status {status}); inspect the fit quality', RuntimeWarning, stacklevel=2)
    fitted = model.permittivity(w)
    err = np.abs(fitted - eps)
    pos = eps.imag > 0
    im_rel = float(np.max(np.abs(fitted.imag[pos] - eps.imag[pos]) / eps.imag[pos])) if pos.any() else None
    report = CPFitReport(
        relative_rms_error=float(np.linalg.norm(fitted - eps) / np.linalg.norm(eps)),
        pointwise_weighted_max=float(np.max(err / np.maximum(1.0, np.abs(eps)))),
        im_rel_max=im_rel, passive=True, min_imag=float(min_imag), selected_start=label,
        starts_passive=n_passive, starts=len(candidates), weighting=weighting, slsqp_status=status,
        converged=status == 0)
    return model, report

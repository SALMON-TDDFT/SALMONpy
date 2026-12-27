"""Physical validation of critical-point (CP) materials in the coordinate-grid FDTD.

python tools/validate_cp_fdtd.py OUTPUT_DIRECTORY

Writes OUTPUT_DIRECTORY/validation.json and README.md (refuses to overwrite an existing
validation.json). Records the SHA256 of this script, the git commit and the native library
SHA256. The helpers are also used, with reduced sizes, by
salmonpy.tests.test_fdtd_cp.CPPhysicalValidationTest.

Checks (atomic Gaussian units, exp(-i omega t)):
1. Discrete susceptibility: the trapezoid J/P update solved as a phasor with E^n=exp(-i omega n dt)
   in Python (independent of native code); Im chi_d >= -1e-12 on 20001 points in 0<omega<pi/dt and
   |chi_d(omega)-chi_c(Omega)| <= 1e-10*max(1,|chi_c(Omega)|), Omega=(2/dt)tan(omega dt/2).
   chi is the total CP susceptibility epsilon-epsilon_inf (individual terms are not passive).
2. Homogeneous medium (b != 0): fully periodic uniform CP medium, uniform current drive, native
   FDTD. epsilon_d(omega)=E_vacuum(omega)/E_CP(omega) (same source, the source timing cancels)
   against CriticalPoint.permittivity(Omega).
3. Fresnel slab: 20 nm Au CP slab, normal incidence, R and T on 1.5-3.5 eV against the analytic
   slab formula with the same epsilon(omega); absolute difference <= 0.01.
4. Long run: each candidate slab, dt=0.99 x the accepted dt, 20000 steps; domain max|E| block
   maxima after the incidence are nonincreasing.
5. Stability experiment (no solver change): von Neumann spectral radius of the CP-Yee scheme and a
   Python one-dimensional periodic run of the same update (cross-checked against the native
   kernel) at dt from the epsilon_inf rule, the plus-matrix rule and the vacuum limit.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from salmonpy.bands import HARTREE_EV  # noqa: E402
from salmonpy.critical_point import CPTerm, CriticalPoint  # noqa: E402
from salmonpy.errors import InputError  # noqa: E402
from salmonpy.fdtd import FDTD, Boundaries, CurrentSource, Dielectric  # noqa: E402
from salmonpy.geometry import Geometry, Grid  # noqa: E402
from salmonpy.optical_materials import load_material  # noqa: E402

LIGHT_SPEED = 137.035999084
BOHR_PER_NM = 10 / 0.529177210903
CANDIDATES = ('au-johnson-1972', 'cu-johnson-1972', 'ag-johnson-1972', 'si-aspnes-1983', 'tio2-siefke-2016')
FRESNEL_CANDIDATE = 'au-johnson-1972'
LONG_RUN_FRACTION = .99
FRESNEL_FRACTION = .99
TRANSVERSE = 1e5  # bohr; periodic transverse cells, negligible in the CFL sum
SLAB_NM = 20.
HALF_NM, PML_NM = 40., 30.
SOURCE_NM, REFLECTION_NM, TRANSMISSION_NM = 8., 3., 5.
FRESNEL_ENERGIES = np.linspace(1.5, 3.5, 21)


def candidate(identifier):
    """Catalog CP candidate as CriticalPoint."""
    data = load_material(identifier)
    return data.cp_model(data.cp_fits[0]['name'])[0]


# 1. Discrete susceptibility (pure Python) -------------------------------------------------

def mapped_frequency(omega, dt):
    """Omega=(2/dt)tan(omega dt/2): the frequency the trapezoid update responds at."""
    return 2 / dt * np.tan(np.asarray(omega, dtype=float) * dt / 2)


def cp_coefficients(config, dt, b_sign=1.):
    """Plan coefficients (A, c2, d, c3) per term and the implicit E factors plus/minus."""
    terms = []
    for t in config.terms:
        c0 = 1 + t.damping * dt / 2 + t.resonance**2 * dt**2 / 4
        terms.append(((1 - t.damping * dt / 2 - t.resonance**2 * dt**2 / 4) / c0, t.a * dt / (8 * np.pi * c0),
                      b_sign * t.b / (4 * np.pi * c0), t.resonance**2 * dt / c0))
    plus = config.epsilon_infinity + 2 * np.pi * dt * sum(c2 + d for _, c2, d, _ in terms)
    minus = config.epsilon_infinity - 2 * np.pi * dt * sum(c2 - d for _, c2, d, _ in terms)
    return terms, plus, minus


def discrete_susceptibility(config, dt, omega, b_sign=1.):
    """Total chi_d=sum 4 pi P/E of the trapezoid J/P update for E^n=exp(-i omega n dt).

    J^{n+1}=A J^n+c2(E^{n+1}+E^n)+d(E^{n+1}-E^n)-c3 P^n, P^{n+1}=P^n+dt/2(J^{n+1}+J^n), z=exp(-i omega dt):
    P=(dt/2)(z+1)/(z-1) J and J[(z-A)+c3(dt/2)(z+1)/(z-1)]=[c2(z+1)+d(z-1)]E.
    """
    z = np.exp(-1j * np.asarray(omega, dtype=float) * dt)
    chi = np.zeros(z.shape, dtype=complex)
    for A, c2, d, c3 in cp_coefficients(config, dt, b_sign)[0]:
        ratio = dt / 2 * (z + 1) / (z - 1)
        current = (c2 * (z + 1) + d * (z - 1)) / ((z - A) + c3 * ratio)
        chi += 4 * np.pi * ratio * current
    return chi


def discrete_passivity(material, dt, points=20001):
    """Im chi_d on omega_k=(pi/dt)k/(points+1), k=1..points, and its distance from chi_c(Omega)."""
    omega = np.pi / dt * np.arange(1, points + 1) / (points + 1)
    chi = discrete_susceptibility(material.config, dt, omega)
    exact = material.permittivity(mapped_frequency(omega, dt)) - material.config.epsilon_infinity
    relative = np.abs(chi - exact) / np.maximum(1., np.abs(exact))
    k = int(np.argmin(chi.imag))
    return {'dt': float(dt), 'points': int(points), 'omega_max': float(omega[-1]),
            'min_imag_chi_d': float(chi.imag[k]), 'at_omega': float(omega[k]),
            'max_relative_difference': float(np.max(relative)),
            'normalisation': 'max(1,|chi_c(Omega)|)'}


# Grids and the solver's dt rule ----------------------------------------------------------

def slab_grid(dx_nm):
    """One-dimensional x grid with periodic 2x2 transverse cells: (Grid, vacuum dt limit, layout)."""
    dx = dx_nm * BOHR_PER_NM
    cells = lambda length: int(round(length / dx_nm))
    half, pml, slab = cells(HALF_NM), cells(PML_NM), cells(SLAB_NM)
    nx = 2 * (half + pml)
    faces = (np.arange(nx + 1) - nx / 2) * dx
    plan = {'schema': 'salmonpy.local-grid-plan/1',
            'coordinates': [faces.tolist(), [-TRANSVERSE, 0., TRANSVERSE], [-TRANSVERSE, 0., TRANSVERSE]]}
    vacuum = 1 / (LIGHT_SPEED * np.sqrt(1 / dx**2 + 2 / TRANSVERSE**2))
    source = pml + cells(SOURCE_NM)
    layout = {'dx': dx, 'dx_nm': dx_nm, 'nx': nx, 'pml_cells': pml, 'slab_cells': slab,
              'slab_start': nx // 2 - slab // 2, 'source': source, 'reflection': source - cells(REFLECTION_NM),
              'transmission': nx - pml - cells(TRANSMISSION_NM)}
    return Grid.from_local_plan(plan), vacuum, layout


def accepted_dt(config, vacuum_dt):
    """Solver rule (native sp_grid_session_create): dt < vacuum limit * sqrt(min(1, eps_inf))."""
    return vacuum_dt * np.sqrt(min(1., config.epsilon_infinity))


def slab_calculation(material, dx_nm, dt, samples, with_slab=True):
    grid, _, layout = slab_grid(dx_nm)
    nx = layout['nx']
    ids = np.zeros((3, 2, 2, nx), dtype=np.int64)
    if with_slab:
        ids[:, :, :, layout['slab_start']:layout['slab_start'] + layout['slab_cells']] = 1
    profile = np.zeros((3, 2, 2, nx))
    profile[2, :, :, layout['source']] = 1.
    thickness = layout['pml_cells'] * layout['dx']
    return FDTD(Geometry(grid), materials=(material,), dt=dt, steps=len(samples),
                boundaries=Boundaries(('pml', 'pml', 'periodic', 'periodic', 'periodic', 'periodic')),
                source=CurrentSource(profile, samples), material_ids=ids,
                pml_thickness=((thickness, thickness), (0., 0.), (0., 0.)), observations=((0., 0., 0.),))


def solver_accepts(material, fractions, dx_nm=2.):
    """Whether the native solver creates the slab state at fraction x accepted_dt (no stepping)."""
    _, vacuum, _ = slab_grid(dx_nm)
    result = []
    for fraction in fractions:
        try:
            with slab_calculation(material, dx_nm, fraction * accepted_dt(material.config, vacuum),
                                  np.zeros(2)).new_state():
                result.append(True)
        except InputError:
            result.append(False)
    return tuple(result)


def odd_pulse(dt, steps, carrier, width, centre_widths):
    """Gaussian-modulated sine sampled at (n+1/2)dt, exactly antisymmetric (zero sum), then zero."""
    half = int(round(centre_widths / width / dt))
    if 2 * half > steps:
        raise ValueError('pulse longer than the run')
    x = (np.arange(2 * half) - half + .5) * dt
    samples = np.zeros(steps)
    samples[:2 * half] = np.exp(-(x * width)**2 / 2) * np.sin(carrier * x)
    return samples, 2 * half * dt


# 2. Homogeneous medium -----------------------------------------------------------------

def homogeneous_response(material, dt, steps, carrier=None, width=None, omega=None, cell=1000.):
    """epsilon_d from a fully periodic uniform medium against CriticalPoint.permittivity(Omega)."""
    carrier = 2.5 / HARTREE_EV if carrier is None else carrier
    width = 1.5 / HARTREE_EV if width is None else width
    omega = np.linspace(1.5, 3.5, 5) / HARTREE_EV if omega is None else np.asarray(omega, dtype=float)
    grid = Grid.from_local_plan({'schema': 'salmonpy.local-grid-plan/1', 'coordinates': [[0., cell, 2 * cell]] * 3})
    samples, _ = odd_pulse(dt, steps, carrier, width, 6.)
    profile = np.zeros((3, 2, 2, 2))
    profile[2] = 1.
    series, spread, magnetic = [], 0., 0.
    for medium in (material, Dielectric(epsilon=1.)):
        calculation = FDTD(Geometry(grid), materials=(medium,), dt=dt, steps=steps,
                           boundaries=Boundaries(('periodic',) * 6), source=CurrentSource(profile, samples),
                           material_ids=np.ones((3, 2, 2, 2), dtype=np.int64), pml_thickness=((0., 0.),) * 3,
                           observations=((cell / 2,) * 3,))
        with calculation.new_state() as state:
            for _ in range(steps):
                state.step()
            fields = state.fields_split
            series.append(state.history[:, 4].copy())
        electric = fields[0:6:2] + fields[1:6:2]
        spread = max(spread, float(max(np.ptp(electric[d]) for d in range(3))))
        magnetic = max(magnetic, float(np.max(np.abs(fields[6:]))))
    phase = np.exp(1j * np.outer(omega, np.arange(steps + 1) * dt))
    measured = (phase @ series[1]) / (phase @ series[0])
    Omega = mapped_frequency(omega, dt)
    exact = material.permittivity(Omega)
    flipped = CriticalPoint([CPTerm(t.a, -t.b, t.resonance, t.damping) for t in material.config.terms],
                            epsilon_infinity=material.config.epsilon_infinity,
                            passivity_check=False).permittivity(Omega)
    scale = np.maximum(1., np.abs(exact))
    return {'dt': float(dt), 'steps': int(steps), 'cell_bohr': float(cell),
            'omega_au': omega.tolist(), 'Omega_au': Omega.tolist(),
            'epsilon_fdtd': [[float(v.real), float(v.imag)] for v in measured],
            'epsilon_model_at_Omega': [[float(v.real), float(v.imag)] for v in exact],
            'max_relative_error': float(np.max(np.abs(measured - exact) / scale)),
            'min_relative_difference_b_flipped': float(np.min(np.abs(flipped - exact) / scale)),
            'relative_error_if_b_flipped': float(np.max(np.abs(measured - flipped) / scale)),
            'tail_ratio': float(np.max(np.abs(series[0][-100:])) / np.max(np.abs(series[0]))),
            'max_abs_H': magnetic, 'max_spatial_spread_E': spread,
            'normalisation': 'max(1,|epsilon(Omega)|)'}


# 3. Fresnel slab -----------------------------------------------------------------------

def slab_fresnel(epsilon, omega, thickness):
    """Analytic R, T of a slab in vacuum at normal incidence."""
    n = np.sqrt(np.asarray(epsilon, dtype=complex))
    n = np.where(n.imag < 0, -n, n)
    beta = n * omega / LIGHT_SPEED * thickness
    r12 = (1 - n) / (1 + n)
    phase = np.exp(2j * beta)
    r = r12 * (1 - phase) / (1 - r12**2 * phase)
    t = (1 - r12**2) * np.exp(1j * beta) / (1 - r12**2 * phase)
    return np.abs(r)**2, np.abs(t)**2


def _probe_runs(material, dx_nm, dt, samples):
    _, _, layout = slab_grid(dx_nm)
    traces = []
    for with_slab in (False, True):
        left, right = np.zeros(len(samples) + 1), np.zeros(len(samples) + 1)
        with slab_calculation(material, dx_nm, dt, samples, with_slab).new_state() as state:
            fields = state._fields  # read in place; written by the native step
            for n in range(len(samples)):
                state.step()
                left[n + 1] = fields[4, 0, 0, layout['reflection']] + fields[5, 0, 0, layout['reflection']]
                right[n + 1] = fields[4, 0, 0, layout['transmission']] + fields[5, 0, 0, layout['transmission']]
            final = float(np.max(np.abs(fields[4] + fields[5])))
        traces.append((left, right, final))
    return traces


def fresnel_slab(material, dx_nm=2., end_time=550., fraction=FRESNEL_FRACTION, energies=FRESNEL_ENERGIES):
    """R, T of a 20 nm slab from a vacuum reference run and a slab run (incident field subtracted)."""
    started = time.time()
    _, vacuum, layout = slab_grid(dx_nm)
    dt = fraction * accepted_dt(material.config, vacuum)
    steps = int(end_time / dt)
    samples, pulse_end = odd_pulse(dt, steps, 2.5 / HARTREE_EV, 1.5 / HARTREE_EV, 5.)
    (left0, right0, final0), (left1, right1, final1) = _probe_runs(material, dx_nm, dt, samples)
    omega = np.asarray(energies) / HARTREE_EV
    phase = np.exp(1j * np.outer(omega, np.arange(steps + 1) * dt))
    R = np.abs(phase @ (left1 - left0) / (phase @ left0))**2
    T = np.abs(phase @ right1 / (phase @ right0))**2
    thickness = layout['slab_cells'] * layout['dx']
    R0, T0 = slab_fresnel(material.permittivity(omega), omega, thickness)
    return {'dx_nm': dx_nm, 'thickness_nm': layout['slab_cells'] * dx_nm, 'nx': layout['nx'],
            'dt': float(dt), 'dt_fraction_of_accepted': fraction, 'steps': steps, 'end_time_au': float(end_time),
            'pulse': {'carrier_ev': 2.5, 'spectral_width_ev': 1.5, 'duration_au': pulse_end},
            'energies_ev': [float(v) for v in energies], 'R_fdtd': R.tolist(), 'T_fdtd': T.tolist(),
            'R_analytic': R0.tolist(), 'T_analytic': T0.tolist(),
            'max_abs_error_R': float(np.max(np.abs(R - R0))), 'max_abs_error_T': float(np.max(np.abs(T - T0))),
            'final_max_abs_E_reference': final0, 'final_max_abs_E_slab': final1,
            'seconds': time.time() - started}


# 4. Long run ---------------------------------------------------------------------------

def long_run(material, steps=20000, dx_nm=2., fraction=LONG_RUN_FRACTION, blocks=10, tolerance=1e-9):
    """Slab run at fraction x accepted dt; block maxima of the domain max|E| after the incidence.

    Incidence ends when the source has stopped and twice the domain transit time has elapsed.
    envelope_nonincreasing (the brief's criterion): the nonincreasing envelope anchored at the first
    post-incidence block bounds every later block, block k <= max(block 0*(1+tolerance), 1e-12*peak),
    and the last block is below the first. blocks_nonincreasing is the stricter block-to-block
    diagnostic, block k+1 <= max(block k*(1+tolerance), 1e-12*peak); a decaying oscillation slower
    than one block (Au: Drude damping 0.0046 au over a 173 au run) can violate it without growth.
    """
    started = time.time()
    _, vacuum, layout = slab_grid(dx_nm)
    dt = fraction * accepted_dt(material.config, vacuum)
    samples, pulse_end = odd_pulse(dt, steps, 2.5 / HARTREE_EV, 1 / 3., 6.)
    transit = layout['nx'] * layout['dx'] / LIGHT_SPEED
    start = int(np.ceil((pulse_end + 2 * transit) / dt))
    if start >= steps - blocks:
        raise ValueError('run too short for the envelope check')
    maxima = np.zeros(steps + 1)
    with slab_calculation(material, dx_nm, dt, samples).new_state() as state:
        fields = state._fields
        for n in range(steps):
            state.step()
            electric = fields[0:6:2] + fields[1:6:2]
            maxima[n + 1] = np.sqrt(np.max(np.sum(electric**2, axis=0)))
    finite = bool(all(np.isfinite(v) for v in maxima))
    block = [float(np.max(v)) for v in np.array_split(maxima[start:], blocks)]
    peak = float(np.max(maxima))
    floor = 1e-12 * peak
    strict = finite and all(block[k + 1] <= max(block[k] * (1 + tolerance), floor) for k in range(blocks - 1))
    ok = finite and all(v <= max(block[0] * (1 + tolerance), floor) for v in block) and block[-1] < block[0]
    return {'dx_nm': dx_nm, 'dt': float(dt), 'dt_fraction_of_accepted': fraction, 'steps': steps,
            'time_au': float(steps * dt), 'pulse_end_au': pulse_end, 'check_start_step': start,
            'peak': peak, 'block_maxima': block, 'finite': finite, 'envelope_nonincreasing': bool(ok),
            'blocks_nonincreasing': bool(strict),
            'seconds': time.time() - started}


# 5. Stability experiment ---------------------------------------------------------------

def amplification_radius(config, dt, courant, samples=2001):
    """max over 0<=sigma<=2*courant of the spectral radius of the CP-Yee one-step matrix.

    Mode reduction of h^{n+1/2}=h+sigma E^n, plus E^{n+1}=minus E^n-sigma h^{n+1/2}-2 pi dt sum((1+A)J-c3 P),
    then the J/P updates; sigma=c dt k_discrete, courant=dt/vacuum limit (2*courant is the largest sigma).
    """
    terms, plus, minus = cp_coefficients(config, dt)
    q = len(terms)
    worst = 0.
    for sigma in np.linspace(0., 2 * courant, samples):
        M = np.zeros((2 + 2 * q, 2 + 2 * q))
        M[0, 0] = minus - sigma**2
        M[0, 1] = -sigma
        for i, (A, c2, d, c3) in enumerate(terms):
            M[0, 2 + i] = -2 * np.pi * dt * (1 + A)
            M[0, 2 + q + i] = 2 * np.pi * dt * c3
        M[0] /= plus
        M[1, 0], M[1, 1] = sigma, 1.
        for i, (A, c2, d, c3) in enumerate(terms):
            j, p = 2 + i, 2 + q + i
            M[j] = (c2 + d) * M[0]
            M[j, 0] += c2 - d
            M[j, j] += A
            M[j, p] -= c3
            M[p] = dt / 2 * M[j]
            M[p, j] += dt / 2
            M[p, p] += 1.
        worst = max(worst, float(np.max(np.abs(np.linalg.eigvals(M)))))
    return worst


def plus_rule_dt(config, vacuum_dt):
    """Root of dt = vacuum_dt*sqrt(min(1, plus(dt))) (the CFL rule with plus in place of eps_inf)."""
    def gap(dt):
        plus = cp_coefficients(config, dt)[1]
        return dt - vacuum_dt * np.sqrt(min(1., max(plus, 0.)))
    low, high = 0., vacuum_dt
    if gap(high) <= 0:
        return vacuum_dt
    for _ in range(80):
        middle = .5 * (low + high)
        low, high = (middle, high) if gap(middle) < 0 else (low, middle)
    return low


def von_neumann_threshold(config, vacuum_dt, tolerance=1e-9, samples=801):
    """Largest dt/vacuum_dt (bisection to 1e-4) with spectral radius <= 1+tolerance."""
    stable = lambda f: amplification_radius(config, f * vacuum_dt, f, samples) <= 1 + tolerance
    low, high = 0., 1.
    if stable(high):
        return 1.
    while high - low > 1e-4:
        middle = .5 * (low + high)
        low, high = (middle, high) if stable(middle) else (low, middle)
    return low


def python_1d_run(config, dt, dx, steps=20000, cells=256, seed=20261207, source=None):
    """Periodic one-dimensional Ez/Hy run of the CP-Yee update (numpy); random initial E or a sheet source."""
    terms, plus, minus = cp_coefficients(config, dt)
    ratio = LIGHT_SPEED * dt / dx
    if source is None:
        electric = np.random.default_rng(seed).standard_normal(cells)
    else:
        electric = np.zeros(cells)
    h = np.zeros(cells)
    current = np.zeros((len(terms), cells))
    polarization = np.zeros((len(terms), cells))
    initial = float(np.max(np.abs(electric))) or 1.
    history = np.empty(steps)
    with np.errstate(over='ignore', invalid='ignore'):
        for n in range(steps):
            h = h + ratio * (np.roll(electric, -1) - electric)
            rhs = minus * electric + ratio * (h - np.roll(h, 1))
            for i, (A, c2, d, c3) in enumerate(terms):
                rhs -= 2 * np.pi * dt * ((1 + A) * current[i] - c3 * polarization[i])
            if source is not None:
                rhs[source[0]] -= 4 * np.pi * dt * source[1][n]
            new = rhs / plus
            for i, (A, c2, d, c3) in enumerate(terms):
                updated = A * current[i] + (c2 + d) * new + (c2 - d) * electric - c3 * polarization[i]
                polarization[i] += dt / 2 * (updated + current[i])
                current[i] = updated
            electric = new
            history[n] = np.max(np.abs(electric))
            if not np.isfinite(history[n]) or history[n] > 1e100 * initial:
                history[n + 1:] = np.inf
                break
    return electric, history / initial


def native_crosscheck(material, steps=3000, cells=64, dx_nm=1.):
    """Native periodic 1D CP run against python_1d_run with the same sheet source (max relative difference)."""
    dx = dx_nm * BOHR_PER_NM
    plan = {'schema': 'salmonpy.local-grid-plan/1',
            'coordinates': [(np.arange(cells + 1) * dx).tolist(), [0., TRANSVERSE, 2 * TRANSVERSE],
                            [0., TRANSVERSE, 2 * TRANSVERSE]]}
    vacuum = 1 / (LIGHT_SPEED * np.sqrt(1 / dx**2 + 2 / TRANSVERSE**2))
    dt = .99 * accepted_dt(material.config, vacuum)
    samples, _ = odd_pulse(dt, steps, 2.5 / HARTREE_EV, max(1 / 3., 30. / (steps * dt)), 6.)
    profile = np.zeros((3, 2, 2, cells))
    profile[2, :, :, cells // 3] = 1.
    calculation = FDTD(Geometry(Grid.from_local_plan(plan)), materials=(material,), dt=dt, steps=steps,
                       boundaries=Boundaries(('periodic',) * 6), source=CurrentSource(profile, samples),
                       material_ids=np.ones((3, 2, 2, cells), dtype=np.int64), pml_thickness=((0., 0.),) * 3,
                       observations=((dx, TRANSVERSE, TRANSVERSE),))
    with calculation.new_state() as state:
        for _ in range(steps):
            state.step()
        fields = state.fields_split
    native = (fields[4] + fields[5])[0, 0]
    model, _ = python_1d_run(material.config, dt, dx, steps=steps, cells=cells, source=(cells // 3, samples))
    return {'dt': float(dt), 'steps': steps, 'cells': cells, 'dx_nm': dx_nm,
            'max_abs_native': float(np.max(np.abs(native))),
            'max_relative_difference': float(np.max(np.abs(model - native)) / np.max(np.abs(native)))}


def stability_experiment(material, dx_values=(.5, 1., 2.), time_domain_dx=2., steps=20000):
    config = material.config
    out = {'epsilon_infinity': config.epsilon_infinity, 'grids': []}
    for dx_nm in dx_values:
        _, vacuum, layout = slab_grid(dx_nm)
        rules = {'eps_inf_rule_x0.99': .99 * accepted_dt(config, vacuum),
                 'plus_rule_x0.99': .99 * plus_rule_dt(config, vacuum),
                 'vacuum_x0.99': .99 * vacuum}
        grid = {'dx_nm': dx_nm, 'vacuum_dt': vacuum, 'sqrt_min_1_eps_inf': float(np.sqrt(min(1., config.epsilon_infinity))),
                'von_neumann_threshold_fraction_of_vacuum': von_neumann_threshold(config, vacuum), 'rules': {}}
        for name, dt in rules.items():
            record = {'dt': float(dt), 'fraction_of_vacuum': float(dt / vacuum),
                      'fraction_of_accepted': float(dt / accepted_dt(config, vacuum)),
                      'plus': float(cp_coefficients(config, dt)[1]),
                      'spectral_radius_minus_1': amplification_radius(config, dt, dt / vacuum) - 1}
            if dx_nm == time_domain_dx:
                _, history = python_1d_run(config, dt, layout['dx'], steps=steps)
                finite = bool(np.isfinite(history[-1]))
                record['python_1d'] = {'steps': steps, 'cells': 256, 'final_max_over_initial': float(history[-1]) if finite else None,
                                       'max_over_initial': float(np.max(history)) if finite else None,
                                       'blew_up_at_step': None if finite else int(np.argmax(~np.isfinite(history)))}
                # Random initial E exchanges energy with the polarization, so max|E| may exceed its
                # initial value transiently; growth means the last tenth exceeds the first tenth.
                tenth = steps // 10
                record['python_1d']['stable'] = bool(finite and np.max(history[-tenth:]) <= np.max(history[:tenth]))
            record['von_neumann_stable'] = bool(record['spectral_radius_minus_1'] <= 1e-9)
            grid['rules'][name] = record
        out['grids'].append(grid)
    return out


# Records ---------------------------------------------------------------------------------

def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance():
    library = ROOT / 'salmonpy' / '_native' / 'libsalmonpy_ld.dylib'
    git = lambda *a: subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    recorded = library.with_name(library.name + '.sha256')
    return {'script': str(Path(__file__).resolve().relative_to(ROOT)), 'script_sha256': _sha256(__file__),
            'git_commit': git('rev-parse', 'HEAD'), 'git_branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
            'git_tracked_changes': git('status', '--porcelain', '--untracked-files=no'),
            'library': str(library.relative_to(ROOT)), 'library_sha256': _sha256(library) if library.exists() else None,
            'library_sha256_recorded': recorded.read_text(encoding='utf-8').split()[0] if recorded.exists() else None,
            'python': sys.version.split()[0], 'numpy': np.__version__, 'platform': platform.platform(),
            'started_local': time.strftime('%Y-%m-%dT%H:%M:%S%z')}


def run_all():
    results = {'schema': 'salmonpy.cp-fdtd-validation/1', 'provenance': provenance(), 'thresholds': {
        'discrete_imag_chi_min': -1e-12, 'discrete_relative_difference': 1e-10, 'discrete_points': 20001,
        'homogeneous_relative_error': 1e-6, 'fresnel_abs_RT': .01, 'long_run_steps': 20000,
        'long_run_dt_fraction': .99, 'long_run_block_tolerance': 1e-9}}
    started = time.time()
    materials = {k: candidate(k) for k in CANDIDATES}
    discrete = {}
    for k, m in materials.items():
        dts = {}
        for dx_nm in (.5, 1., 2.):
            vacuum = slab_grid(dx_nm)[1]
            dts[f'eps_inf_rule_x0.99_dx{dx_nm}nm'] = .99 * accepted_dt(m.config, vacuum)
            dts[f'plus_rule_x0.99_dx{dx_nm}nm'] = .99 * plus_rule_dt(m.config, vacuum)
            dts[f'vacuum_x0.99_dx{dx_nm}nm'] = .99 * vacuum
        dts['homogeneous_0.05'] = .05
        discrete[k] = {name: discrete_passivity(m, dt) for name, dt in dts.items()}
    results['discrete_susceptibility'] = discrete
    print('discrete done', time.time() - started, flush=True)
    synthetic = CriticalPoint([CPTerm(.05, .01, .5, .1), CPTerm(.1, 0., 0., .05)], epsilon_infinity=1.5)
    homogeneous = {'synthetic_b_positive': homogeneous_response(synthetic, .05, 30000, carrier=.4, width=.3,
                                                                omega=np.array([.1, .3, .45, .5, .55, .8]))}
    for k, m in materials.items():
        homogeneous[k] = homogeneous_response(m, .05, 200000)
    results['homogeneous_medium'] = homogeneous
    print('homogeneous done', time.time() - started, flush=True)
    results['fresnel'] = [fresnel_slab(materials[FRESNEL_CANDIDATE], dx_nm=dx, end_time=end)
                          for dx, end in ((2., 550.), (2., 900.), (1., 900.))]
    print('fresnel done', time.time() - started, flush=True)
    results['solver_dt_acceptance'] = {k: dict(zip(('0.99', '0.999', '1.001'), solver_accepts(m, (.99, .999, 1.001))))
                                       for k, m in materials.items()}
    results['long_run'] = {}
    for k, m in materials.items():
        runs = [long_run(m, dx_nm=dx) for dx in (2., 1.)]
        # Same physical time (>= 2000 au) for every candidate, 20 blocks.
        runs.append(long_run(m, steps=max(20000, int(np.ceil(2000. / runs[0]['dt']))), blocks=20))
        results['long_run'][k] = runs
    print('long run done', time.time() - started, flush=True)
    results['native_python_crosscheck'] = {k: native_crosscheck(m) for k, m in materials.items()}
    results['stability_experiment'] = {k: stability_experiment(m) for k, m in materials.items()}
    print('stability done', time.time() - started, flush=True)
    results['seconds'] = time.time() - started
    results['summary'] = summarize(results)
    return results


def summarize(r):
    t = r['thresholds']
    discrete = all(v['min_imag_chi_d'] >= t['discrete_imag_chi_min'] and
                   v['max_relative_difference'] <= t['discrete_relative_difference']
                   for c in r['discrete_susceptibility'].values() for v in c.values())
    homogeneous = all(v['max_relative_error'] <= t['homogeneous_relative_error'] for v in r['homogeneous_medium'].values())
    fresnel = all(max(v['max_abs_error_R'], v['max_abs_error_T']) <= t['fresnel_abs_RT'] for v in r['fresnel'])
    long = all(v['envelope_nonincreasing'] for c in r['long_run'].values() for v in c)
    acceptance = all(v['0.99'] and v['0.999'] and not v['1.001'] for v in r['solver_dt_acceptance'].values())
    return {'discrete_susceptibility_pass': discrete, 'homogeneous_medium_pass': homogeneous, 'fresnel_pass': fresnel,
            'long_run_pass': long, 'solver_dt_rule_matches_accepted_dt': acceptance}


def readme(r):
    p = r['provenance']
    lines = ['# salmonpy CP 項 FDTD 物理検証 (Task 7)', '',
             f"- 実行: `python {p['script']} <この directory>` ({p['started_local']}, 所要 {r['seconds']:.0f} s)",
             f"- スクリプト SHA256: `{p['script_sha256']}`",
             f"- git commit: `{p['git_commit']}` (branch `{p['git_branch']}`; 追跡ファイルの未コミット変更: "
             f"{'なし' if not p['git_tracked_changes'] else '`' + p['git_tracked_changes'] + '`'})",
             f"- ライブラリ `{p['library']}` SHA256: `{p['library_sha256']}` (記録値 `{p['library_sha256_recorded']}`)",
             f"- Python {p['python']}, NumPy {p['numpy']}, {p['platform']}",
             '- 保存先は指定した出力先。クラウド同期は未確認。',
             '- 単位は原子 Gaussian 単位、時間依存 exp(−iωt)。全数値は `validation.json`。', '',
             '## 判定', '']
    for k, v in r['summary'].items():
        lines.append(f'- {k}: {"PASS" if v else "FAIL"}')
    lines += ['', '## 1. 離散感受率 (Python 位相子解, native 非依存)', '',
              '台形 J/P 更新に E^n = e^{−iωn dt} を代入して χ_d = Σ4πP/E (全項の和) を求め、0<ω<π/dt の 20001 点',
              '(ω_k = (π/dt)k/20002) で Im χ_d ≥ −1e−12、|χ_d(ω) − χ_c(Ω)| ≤ 1e−10·max(1,|χ_c(Ω)|)、',
              'Ω = (2/dt)tan(ωdt/2) を確認。dt は各候補の ε∞ 則・plus 則・真空限界 (各 ×0.99, dx = 0.5/1/2 nm) と 0.05 au。', '',
              '| 候補 | 最小 Im χ_d (全 dt) | 最大相対差 (全 dt) |', '|---|---|---|']
    for k, c in r['discrete_susceptibility'].items():
        lines.append(f"| {k} | {min(v['min_imag_chi_d'] for v in c.values()):.3e} | "
                     f"{max(v['max_relative_difference'] for v in c.values()):.3e} |")
    lines += ['', '## 2. 均一媒質 (b ≠ 0 の d·(E^{n+1}−E^n) 経路)', '',
              '2×2×2 全周期格子 (セル 1000 bohr) を CP 媒質で満たし、一様な電流 (Ez, 奇関数の Gauss 変調正弦, 和ゼロ) で駆動。',
              'H ≡ 0 で E 更新は 1 セルの物質 ODE に帰着する。同じ電流で真空 (Dielectric ε=1) を回し',
              'ε_d(ω) = Ê_vac(ω)/Ê_CP(ω) (電流の時刻規約は相殺) を CriticalPoint.permittivity(Ω) と比較 (dt = 0.05 au)。',
              '"b 反転" は b の符号を反転したモデルとの差 (符号誤りの検出感度)。', '',
              '| 材料 | steps | 最大相対誤差 | b 反転との最小差 | 末尾 |E|/max |', '|---|---|---|---|---|']
    for k, v in r['homogeneous_medium'].items():
        lines.append(f"| {k} | {v['steps']} | {v['max_relative_error']:.2e} | "
                     f"{v['min_relative_difference_b_flipped']:.2e} | {v['tail_ratio']:.1e} |")
    lines += ['', '## 3. Fresnel スラブ (Au CP 候補, 20 nm, 垂直入射)', '',
              f'x 方向 1 次元格子 (横方向 2×2 周期, 横幅 {TRANSVERSE:g} bohr)、両端 PML {PML_NM:g} nm、中心に 20 nm スラブ (Ez 節点 N = 20 nm/dx)。',
              '電流シート (2.5 eV 搬送波, 1.5 eV 幅, 奇関数) を左側に置き、真空参照 run との差から反射波、右側 probe から透過波を得る。',
              'R, T を 1.5–3.5 eV の 21 点で解析式 (同じ ε(ω), 厚さ N·dx) と比較。dt = 0.99 × 受理 dt。', '',
              '| dx [nm] | dt [au] | steps | 終了時刻 [au] | max|ΔR| | max|ΔT| |', '|---|---|---|---|---|---|']
    for v in r['fresnel']:
        lines.append(f"| {v['dx_nm']} | {v['dt']:.5g} | {v['steps']} | {v['end_time_au']:.0f} | "
                     f"{v['max_abs_error_R']:.2e} | {v['max_abs_error_T']:.2e} |")
    lines += ['', '## 4. 長時間安定性 (受理 dt の 0.99 倍, 20000 steps)', '',
              '各候補の 20 nm スラブ (Fresnel と同じ配置) を短パルス (幅 1/3 au^-1) で励振。入射終了 (電流停止 + 領域通過時間の 2 倍) 以降を',
              '10 区間 (延長 run は 20 区間) に分け、領域全体の max|E| の区間最大値を見る。判定 (brief の基準) は、最初の区間を起点とする',
              '非増加包絡にすべての区間が収まり (許容 1e−9 相対, 1e−12·peak 以下は無視)、最後の区間が最初より小さいこと。',
              '「区間単調」は隣接区間ごとの非増加 (より厳しい参考値)。延長 run は全候補で物理時間 ≥ 2000 au。', '',
              '| 候補 | dx [nm] | steps | dt [au] | 時間 [au] | 判定 | 区間単調 | 最初/最後の区間最大 |', '|---|---|---|---|---|---|---|---|']
    for k, c in r['long_run'].items():
        for v in c:
            lines.append(f"| {k} | {v['dx_nm']} | {v['steps']} | {v['dt']:.4g} | {v['time_au']:.0f} | "
                         f"{'OK' if v['envelope_nonincreasing'] else 'NG'} | {'yes' if v['blocks_nonincreasing'] else 'no'} | "
                         f"{v['block_maxima'][0]:.2e} / {v['block_maxima'][-1]:.2e} |")
    lines += ['', '受理 dt の確認 (native が状態を作るか): 0.99/0.999 倍で受理、1.001 倍で拒否されること。', '',
              '| 候補 | 0.99 | 0.999 | 1.001 |', '|---|---|---|---|']
    for k, v in r['solver_dt_acceptance'].items():
        lines.append(f"| {k} | {v['0.99']} | {v['0.999']} | {v['1.001']} |")
    lines += ['', '## 5. 安定性実験 (CFL 規則は変更していない)', '',
              'native は ε∞ 則より大きい dt を拒否するため、大きい dt は同じ更新式の独立実装で測った。',
              '(a) von Neumann: 1 ステップ行列の spectral radius を σ ∈ [0, 2·dt/dt_vac] で最大化。',
              '(b) Python 1 次元周期 run (256 セル, 乱数初期 E, 20000 steps)。',
              '(b) の判定: 有限で、最後の 1/10 の max|E| が最初の 1/10 を超えないこと (分極とのエネルギー交換で一時的に初期値を超えるのは許す)。',
              'この Python 実装は native と同じ解を出すことを確認済み (下表 cross-check, 3000 steps, 周期 1D)。', '',
              '| 候補 | native vs Python 最大相対差 |', '|---|---|']
    for k, v in r['native_python_crosscheck'].items():
        lines.append(f"| {k} | {v['max_relative_difference']:.2e} |")
    lines += ['', '安定限界の要約 (dt/dt_vac): von Neumann 二分法 (分解能 1e−4) と sqrt(min(1, ε∞)) の比較。', '',
              '| 候補 | dx [nm] | von Neumann 限界 | sqrt(min(1, ε∞)) |', '|---|---|---|---|']
    for k, s in r['stability_experiment'].items():
        for g in s['grids']:
            lines.append(f"| {k} | {g['dx_nm']} | {g['von_neumann_threshold_fraction_of_vacuum']:.4f} | {g['sqrt_min_1_eps_inf']:.4f} |")
    lines += ['', '| 候補 | dx [nm] | von Neumann 安定限界 (dt/dt_vac) | 規則 | dt/dt_vac | plus | ρ−1 | VN 安定 | Python 20000 steps |',
              '|---|---|---|---|---|---|---|---|---|']
    for k, s in r['stability_experiment'].items():
        for g in s['grids']:
            for name, v in g['rules'].items():
                td = v.get('python_1d')
                tds = '' if td is None else ('安定' if td['stable'] else f"発散 (step {td['blew_up_at_step']})" if td['blew_up_at_step'] is not None else f"増大 (max ×{td['max_over_initial']:.3g})")
                lines.append(f"| {k} | {g['dx_nm']} | {g['von_neumann_threshold_fraction_of_vacuum']:.4f} | {name} | "
                             f"{v['fraction_of_vacuum']:.4f} | {v['plus']:.4g} | {v['spectral_radius_minus_1']:.2e} | "
                             f"{'yes' if v['von_neumann_stable'] else 'no'} | {tds} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    target = args.directory
    if (target / 'validation.json').exists():
        raise SystemExit(f'{target / "validation.json"} exists; choose a new directory')
    target.mkdir(parents=True, exist_ok=True)
    results = run_all()
    (target / 'validation.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
    (target / 'README.md').write_text(readme(results), encoding='utf-8')
    print(json.dumps(results['summary'], indent=1))
    return 0 if all(results['summary'].values()) else 1


if __name__ == '__main__':
    sys.exit(main())

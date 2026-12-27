"""Offline energy diagnostics for coupled field and matter observations.

All integrated terms use Hartree/bohr². Work is signed energy delivered to
matter, including reversible storage. No solver or native library is called.
"""
import math
from numbers import Integral

import numpy as np


def _finite(value, name):
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f'{name} must be finite')
    return result


def _scalar(value, name):
    result = _finite(value, name)
    if result.shape != ():
        raise ValueError(f'{name} must be scalar')
    return float(result)


def material_work(current, electric, durations, thickness):
    """Integrate collocated J·E over intervals and representative volume/area.

    J and E have shape (intervals, points, 3), durations are in atomic units,
    and thickness is the representative volume divided by transverse area.
    Returns signed cumulative work, one value per interval.
    """
    j = _finite(current, 'current')
    e = _finite(electric, 'electric')
    dt = _finite(durations, 'durations')
    dx = _finite(thickness, 'thickness')
    if j.ndim != 3 or j.shape[-1] != 3 or not j.size or j.shape != e.shape:
        raise ValueError('current and electric must have matching (intervals, points, 3) shape')
    if dt.shape != (j.shape[0],) or dx.shape != (j.shape[1],) or np.any(dt <= 0) or np.any(dx <= 0):
        raise ValueError('positive duration per interval and thickness per point required')
    return _finite(np.cumsum(dt * np.sum(j * e * dx[None, :, None], axis=(1, 2))), 'work')


def directional_fluence(A_over_c, E, spacing, dt, index, *, light_speed=137.035999084):
    """Return forward/backward transverse E samples on a uniform x grid.

    A rows are n*dt and E rows are (n-1)*dt. The returned samples use
    A[:-1] and E[1:] at common times. Caller must verify recorded clocks.
    """
    a = _finite(A_over_c, 'A/c')
    e = _finite(E, 'E')
    if a.ndim != 3 or a.shape[-1] != 3 or a.shape != e.shape or a.shape[0] < 2:
        raise ValueError('matching field histories required')
    if (isinstance(index, bool) or not isinstance(index, Integral)
            or not 0 < index < a.shape[1]-1
            or any(not math.isfinite(v) or v <= 0 for v in (spacing, dt, light_speed))):
        raise ValueError('interior monitor and positive grid/time spacing and light speed required')
    grad = (a[:-1, index+1, 1:] - a[:-1, index-1, 1:]) / (2*spacing)
    field = e[1:, index, 1:]
    return (_finite((field + light_speed*grad)/2, 'forward field'),
            _finite((field - light_speed*grad)/2, 'backward field'))


def wave_fluence(wave, dt, *, light_speed=137.035999084):
    """Integrate a directional transverse wave in atomic Gaussian units."""
    wave = _finite(wave, 'wave')
    if wave.ndim != 2 or wave.shape[1] != 2 or not len(wave) or any(not math.isfinite(v) or v <= 0 for v in (dt, light_speed)):
        raise ValueError('transverse wave and positive timestep/light speed required')
    return float(_finite(light_speed/(4*math.pi)*dt*np.sum(wave*wave), 'fluence'))


def energy_balance(incident, reflected, transmitted, work, *, xc_name,
                   electronic=None, electronic_kind='unknown', electronic_reason=None,
                   field_change=None, other_outgoing=None, vacuum_transmitted=None):
    """Compare flux, work and optional functional-based electronic energy gain.

    Electronic_kind is 'functional', 'potential_only' or 'unknown'. A printed
    energy from a model potential can be retained by the caller as raw evidence,
    but cannot establish energy conservation. Field storage and other outgoing
    flux must be supplied to evaluate a complete field budget.
    """
    incident, reflected, transmitted, work = (
        _scalar(value, name) for value, name in zip(
            (incident, reflected, transmitted, work), ('incident', 'reflected', 'transmitted', 'work')))
    if incident <= 0 or min(reflected, transmitted) < 0:
        raise ValueError('positive incident and nonnegative outgoing fluences required')
    if electronic_kind not in ('functional', 'potential_only', 'unknown'):
        raise ValueError('invalid electronic energy kind')
    if not isinstance(xc_name, str) or not xc_name.strip():
        raise ValueError('XC identification required')
    xc = ''.join(c for c in xc_name.casefold() if c.isalnum())
    if xc in ('tbmbj', 'tmbj', 'mbj', 'tb09', 'mggaxtb09', 'libxcmggaxtb09', 'libxctb09'):
        electronic_kind = 'potential_only'
        electronic_reason = 'TB-mBJ is a model potential without a corresponding energy functional.'
    deficit = incident-reflected-transmitted
    result = {'units': 'Ha/bohr^2', 'incident': incident, 'reflected': reflected,
              'transmitted': transmitted, 'work': work, 'R': reflected/incident,
              'T': transmitted/incident, 'flux_deficit': deficit,
              'flux_deficit_fraction': deficit/incident, 'work_fraction': work/incident,
              'flux_minus_work': deficit-work, 'flux_minus_work_fraction': (deficit-work)/incident,
              'field_change': None, 'other_outgoing': None,
              'field_budget_residual': None, 'field_budget_reason': 'field storage or other outgoing flux unavailable',
              'xc_name': xc_name, 'electronic_kind': electronic_kind, 'electronic': None,
              'electronic_fraction': None, 'electronic_minus_work': None, 'electronic_to_work_ratio': None}
    if vacuum_transmitted is not None:
        vacuum_transmitted = _scalar(vacuum_transmitted, 'vacuum transmitted')
        if vacuum_transmitted <= 0:
            raise ValueError('positive vacuum transmitted fluence required')
        result['vacuum_transmitted'] = vacuum_transmitted
        result['T_vacuum_normalized'] = transmitted/vacuum_transmitted
    if field_change is not None:
        result['field_change'] = _scalar(field_change, 'field energy change')
    if other_outgoing is not None:
        result['other_outgoing'] = _scalar(other_outgoing, 'other outgoing energy')
    if field_change is not None and other_outgoing is not None:
        result['field_budget_residual'] = deficit-work-result['field_change']-result['other_outgoing']
        result['field_budget_reason'] = None
    if electronic_kind == 'functional' and electronic is not None:
        electronic = _scalar(electronic, 'electronic gain')
        result.update(electronic_status='available', electronic_reason=None, electronic=electronic,
                      electronic_fraction=electronic/incident, electronic_minus_work=electronic-work,
                      electronic_to_work_ratio=electronic/work if work else None)
    else:
        status = {'potential_only': 'not_applicable', 'unknown': 'unknown', 'functional': 'unavailable'}[electronic_kind]
        result.update(electronic_status=status, electronic_reason=electronic_reason or 'compatible electronic energy gain has not been established')
    for name, value in result.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{name} must be finite')
    return result

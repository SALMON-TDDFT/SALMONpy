"""Advisory material-aware plans and explicit comparison with existing kernels."""
from dataclasses import asdict
import math
import time
import warnings
from .errors import InputError

__all__ = ['plan_optical_fit', 'fit_optical_candidates']


def _band(values, name):
    try:
        if isinstance(values, (str, bytes)):
            raise ValueError
        low, high = values
        if isinstance(low, bool) or isinstance(high, bool):
            raise ValueError
        low, high = float(low), float(high)
        if not math.isfinite(low) or not math.isfinite(high) or not 0 < low < high:
            raise ValueError
    except (TypeError, ValueError):
        raise InputError(name + ' requires increasing positive finite energies in eV') from None
    return [low, high]


def plan_optical_fit(*, material_kind, band_ev, edge_in_band=None,
                     tail=None, free_carriers=None):
    """Propose families without loading a kernel or inferring a material class.

    A gapped material requires explicit edge_in_band. Doped gap-edge combinations
    need a combined model, which this interface does not silently substitute.
    """
    if material_kind not in ('metal', 'gapped', 'transparent'):
        raise InputError('material_kind must be metal, gapped or transparent')
    band = _band(band_ev, 'band_ev')
    for name, value in [('edge_in_band', edge_in_band), ('free_carriers', free_carriers)]:
        if value is not None and type(value) is not bool:
            raise InputError(name + ' must be boolean when supplied')
    if material_kind == 'gapped' and edge_in_band is None:
        raise InputError('gapped material requires explicit edge_in_band')
    if tail is None and material_kind == 'gapped' and edge_in_band:
        tail = 'urbach'
    if tail not in (None, 'urbach', 'zero'):
        raise InputError('tail must be null, urbach or zero')
    carriers = material_kind == 'metal' if free_carriers is None else free_carriers
    combined = carriers and material_kind == 'gapped' and edge_in_band is True
    notes = ['Proposal only: compare plots and ask the user to adopt a candidate.']
    if material_kind == 'transparent' and edge_in_band:
        notes.append('Transparent-band declaration conflicts with an edge in the band; review the explicit choices.')
    if material_kind == 'metal' and free_carriers is False:
        notes.append('Metal declared with free carriers explicitly excluded; verify the intended response.')
    if combined:
        families = []
        notes.append('Drude plus gap-edge response needs a combined model; not provided here.')
    elif material_kind == 'metal' or carriers:
        families = ['cp', 'ld']
    elif material_kind == 'gapped' and edge_in_band:
        families = ['cl', 'tl'] if tail == 'urbach' else ['tl', 'cl']
        notes.append('CL/TL are candidate shapes, not a universal crystalline absorption law.')
    else:
        families = ['ld']
        notes.append('Use few Lorentz terms; a gap outside the band is not determined by this fit.')
    return {
        'material_kind': material_kind,
        'band_ev': band,
        'edge_in_band': edge_in_band,
        'tail': tail,
        'free_carriers': free_carriers,
        'suggest_drude': carriers,
        'suggested_families': families,
        'combined_model_required': combined,
        'automatic_adoption': False,
        'advisories': notes,
    }


def _case_advisories(plan, case):
    """Describe explicit overrides before fitting; do not forbid alternatives."""
    notes = []
    if case.get('family') not in plan['suggested_families']:
        notes.append('Explicit alternative outside proposed families; compare applicability.')
    options = case.get('fit', {})
    if not isinstance(options, dict):
        notes.append('Fit options must be a mapping for this candidate to execute.')
    elif case.get('family') in ('ld', 'cp') and options.get('drude') != plan['suggest_drude']:
        notes.append('Explicit Drude choice differs from the proposal.')
    return notes


def _fit_case(omega, epsilon, case):
    from .ld import LorentzDrude, fit_lorentz_drude
    from .critical_point import CriticalPoint, CPTerm
    from .critical_point_fit import fit_critical_point
    from .band_edge import BandEdge, BandOscillator, fit_band_edge
    family, options = case['family'], dict(case['fit'])
    initial = None if case.get('initial') is None else dict(case['initial'])
    if initial is not None and initial.get('units') == 'atomic_gaussian':
        if family == 'ld':
            initial.pop('units')
        else:
            initial['units'] = 'au'
    if family == 'ld':
        if initial is not None:
            options['initial'] = LorentzDrude(**initial)
        config, report = fit_lorentz_drude(omega, epsilon, **options)
        if config is None:
            raise InputError('LD fitting produced no finite candidate')
        return LorentzDrude.from_config(config), report.as_dict()
    if family == 'cp':
        if options.get('units') != 'au':
            raise InputError('comparison frequencies use au; CP fit units must be au')
        if initial is not None:
            values = dict(initial)
            values['terms'] = [CPTerm(**row) for row in values['terms']]
            options['initial'] = CriticalPoint(**values)
        model, report = fit_critical_point(omega, epsilon, **options)
        return model, asdict(report)
    if initial is None:
        raise InputError('TL/CL require explicit initial parameters')
    values = dict(initial)
    if values.pop('model', family) != family:
        raise InputError('initial model family differs from the case')
    values['oscillators'] = [BandOscillator(**row) for row in values['oscillators']]
    model, report = fit_band_edge(omega, epsilon, initial=BandEdge(family, **values), **options)
    return model, report


def _diagnostic_record(raw, samples, transparent_max_energy):
    """Relabel existing kernel reductions; an empty partition is not zero error."""
    record = {
        'status': 'available',
        'samples': samples,
        'relative_rms': raw['relative_rms'],
        'max_weighted_error': raw['max_weighted_error'],
        'max_abs_imag_error': max(raw['low_energy_max_abs_imag_error'],
                                  raw['high_energy_max_abs_imag_error']),
    }
    if transparent_max_energy is not None:
        record['transparent_max_energy_au'] = transparent_max_energy
        below = raw['low_energy_samples']
        for name, count, error in (
            ('transparent_region', below, raw['low_energy_max_abs_imag_error']),
            ('above_transparent_region', samples - below, raw['high_energy_max_abs_imag_error']),
        ):
            record[name] = {
                'status': 'available' if count else 'no_samples',
                'samples': count,
                'max_abs_imag_error': error if count else None,
            }
    return record


def _comparison_diagnostics(omega, measured, fitted, *, transparent_max_energy=None):
    from .band_edge import reference_diagnostics
    if len(omega) == 0:
        return {
            'status': 'no_samples',
            'samples': 0,
            'relative_rms': None,
            'max_weighted_error': None,
            'max_abs_imag_error': None,
        }
    # The existing kernel needs a partition pivot. Without a physical limit,
    # the first sample only partitions the reduction; expose the union maximum
    # and no transparency fields. This pivot is not an inferred absorption edge.
    pivot = float(omega[0]) if transparent_max_energy is None else transparent_max_energy
    raw = reference_diagnostics(omega, measured, fitted, transparent_max_energy=pivot)
    return _diagnostic_record(raw, len(omega), transparent_max_energy)


def fit_optical_candidates(omega, epsilon, *, plan, cases, windows_ev, transparent_max_ev=None):
    """Run explicit cases and return errors/curves without adopting coefficients.

    Frequencies use atomic units; reporting windows and optional
    transparent_max_ev use eV. No transparency split is inferred when omitted. Existing fit APIs
    provide optimization; Fortran/C provides spectrum evaluation and comparison
    diagnostics. PCHIP is not new measured data.
    Failed trials are recorded; supported alternatives outside the plan are allowed.
    """
    import numpy as np
    from .bands import HARTREE_EV
    from .ld import _array, _fit_reference, _handles_api, _positive
    from .band_edge import BandEdge, approximate_band_edge
    checked = plan_optical_fit(**{key: plan[key] for key in (
        'material_kind', 'band_ev', 'edge_in_band', 'tail', 'free_carriers'
    )})
    if not cases or any(not isinstance(row, dict) for row in cases):
        raise InputError('nonempty candidate records required')
    ids = [row.get('id') for row in cases]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise InputError('candidate IDs must be distinct nonempty strings')
    if any(row.get('family') not in ('ld', 'cp', 'tl', 'cl') for row in cases):
        raise InputError('supported fit families are ld, cp, tl and cl')
    windows = {name: _band(bounds, 'window ' + name) for name, bounds in windows_ev.items()}
    cutoff = (None if transparent_max_ev is None
              else _positive(transparent_max_ev, 'transparent_max_ev') / HARTREE_EV)
    if np.iscomplexobj(omega):
        raise InputError('omega must be real')
    w, target = _array(omega, 'omega'), np.asarray(epsilon, dtype=np.complex128)
    if w.ndim != 1 or target.shape != w.shape or len(w) < 2 or not np.isfinite(target).all():
        raise InputError('matching finite spectral vectors required')
    if np.any(w <= 0) or np.any(np.diff(w) <= 0):
        raise InputError('positive increasing omega required')
    keep = (w >= checked['band_ev'][0] / HARTREE_EV) & (w <= checked['band_ev'][1] / HARTREE_EV)
    w, target = w[keep], target[keep]
    if len(w) < 2:
        raise InputError('at least two measurements inside the requested band required')
    rw, rt, _ = _fit_reference(_handles_api().library, w, target, poles=128)
    rw, indices = np.unique(rw, return_index=True)
    rt = rt[indices]
    rows, curves = [], []
    for case in cases:
        start = time.perf_counter()
        row = {
            'id': case['id'],
            'family': case['family'],
            'advisories': _case_advisories(checked, case),
        }
        try:
            with warnings.catch_warnings(record=True) as notices:
                model, report = _fit_case(w, target, case)
            row.update(status='fitted', parameters=asdict(model.config), fit=report,
                       warnings=[str(notice.message) for notice in notices])
            parameters = row['parameters']
            terms = parameters.get('terms', parameters.get('oscillators', parameters.get('strength')))
            row['term_count'] = len(terms)
            row['epsilon_infinity'] = parameters['epsilon_infinity']
            value, dense = model.permittivity(w), model.permittivity(rw)
            row['measured'] = _comparison_diagnostics(w, target, value, transparent_max_energy=cutoff)
            row['shape_reference'] = _comparison_diagnostics(rw, rt, dense, transparent_max_energy=cutoff)
            row['windows'] = {}
            for name, (low, high) in windows.items():
                mask = (w >= low / HARTREE_EV) & (w <= high / HARTREE_EV)
                row['windows'][name] = _comparison_diagnostics(w[mask], target[mask], value[mask])
            curve = {'id': case['id'], 'omega': rw, 'epsilon': dense}
            if isinstance(model, BandEdge):
                if model.config.model == 'cl' and checked['tail'] == 'urbach' and model.config.urbach_energy == 0:
                    row['advisories'].append('CL has no Urbach tail in these explicit parameters.')
                fine = BandEdge.from_config(model.config, quadrature_order=case.get('check_quadrature_order', max(128, 2 * model.config.quadrature_order)))
                row['quadrature_check'] = _comparison_diagnostics(rw, dense, fine.permittivity(rw), transparent_max_energy=cutoff)
                if 'fdtd_approximation' in case:
                    options = dict(case['fdtd_approximation'])
                    low, high = options.pop('sample_range_au')
                    sample = np.geomspace(low, high, options.pop('samples'))
                    converted, conversion = approximate_band_edge(model, sample, **options)
                    for key in ('before_repair', 'after_repair'):
                        if key in conversion:
                            conversion[key] = _diagnostic_record(
                                conversion[key], len(sample), options['transparent_max_energy']
                            )
                    row['fdtd_approximation'] = conversion
                    if converted is not None:
                        approximation = converted.permittivity(rw)
                        conversion['independent_error'] = _comparison_diagnostics(
                            rw, dense, approximation,
                            transparent_max_energy=options['transparent_max_energy']
                        )
                        conversion['time_domain_terms'] = len(converted.config.terms)
                        conversion['windows'] = {}
                        for name, (low, high) in windows.items():
                            mask = (rw >= low / HARTREE_EV) & (rw <= high / HARTREE_EV)
                            conversion['windows'][name] = _comparison_diagnostics(
                                rw[mask], dense[mask], approximation[mask]
                            )
                        curve['fdtd_epsilon'] = approximation
            curves.append(curve)
        except Exception as exc:
            row.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        row['seconds'] = time.perf_counter() - start
        rows.append(row)
    return {
        'plan': checked,
        'automatic_adoption': False,
        'measured_samples': len(w),
        'shape_reference': '4096 PCHIP samples plus measurements; interpolation is not new evidence',
        'candidates': rows,
        'curves': curves,
        'interpolation_reference': {'omega': rw, 'epsilon': rt},
        'measurements': {'omega': w, 'epsilon': target},
    }

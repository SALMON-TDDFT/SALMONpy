"""Pure checks on the effective SALMON namelist. No solver or MPI calls."""
import math

from ._hse_geometry import _numeric, _string
from .bands import _input_groups
from .errors import InputError


def factor_mode(groups, propagator):
    body = groups.get('functional', '')
    mode = _string(body, 'exx_factor_mode', 'off').lower()
    if mode not in ('off', 'strict', 'learned') or (propagator == 'hse_taylor4_full' and mode != 'off'):
        raise InputError('unsupported factor mode; full-action remains factor-off test-only')
    interval = _numeric(body, 'exx_factor_exact_interval', integer=True, default=8)[0]
    if (_numeric(body, 'exx_factor_history_frames', integer=True, default=3)[0] != 3
            or _numeric(body, 'exx_factor_warmup_steps', integer=True)[0] < 0):
        raise InputError('ACE history requires three frames and nonnegative warmup')
    if interval < 1:
        raise InputError('exx_factor_exact_interval must be positive')
    if propagator == 'hse_ptcn' and mode != 'off' and (mode != 'learned' or interval != 1):
        raise InputError('learned PT-CN requires exx_factor_mode=learned and exx_factor_exact_interval=1')
    return mode


def audit(text, *, layout=None, symmetry=None, final=False, operations=None, report=None):
    """Validate shared restrictions. Backend admission still checks assets, ABI and supported XC."""
    groups = _input_groups(text)
    f = groups.get('functional', '')
    xc = _string(f, 'xc', '').lower()
    algorithm = _string(f, 'exx_k_algorithm', 'auto').lower()
    if algorithm == 'crystal_pair' and xc != 'hse06':
        raise InputError('crystal_pair requires HSE06')
    if xc not in ('hse06', 'pbe0', 'b3lyp', 'b3lyp3', 'b3lyp5') and not xc.startswith('hyb_gga_xc_'):
        return
    system = groups.get('system', '')
    calc = groups.get('calculation', '')
    par = groups.get('parallel', '')
    prop = _string(groups.get('propagation', ''), 'propagator', '').lower()
    theory = _string(calc, 'theory', 'tddft').lower()
    rt = theory in ('tddft_response', 'tddft_pulse')
    if not prop and (rt or theory == 'tddft') and not xc.startswith('b3lyp'):
        prop = 'hse_taylor4'
    mode = factor_mode(groups, prop)
    if algorithm not in ('auto', 'reference', 'pair', 'orbits', 'crystal_pair'):
        raise InputError('unknown exx_k_algorithm')
    soc = _string(system, 'yn_spinorbit', 'n').lower() == 'y'
    setting = _string(system, 'yn_symmetry', 'n')
    if not 1 <= len(setting) <= 3 or any(c not in 'yn' for c in setting):
        raise InputError('invalid yn_symmetry')
    sym = 'y' in setting
    if symmetry is not None and sym != symmetry:
        raise InputError('final yn_symmetry differs from the selected symmetry route')
    mesh = _numeric(groups.get('kgrid', ''), 'num_kgrid', 3, integer=True, default=1)
    dense = math.prod(map(int, mesh)) > 1
    cpu = _string(f, 'exx_kpoint_backend', 'cpu').lower() == 'cpu'
    full_q = all(_numeric(f, 'hse_q_reduction', 3, integer=True, default=1) == 1)
    fixed = all(_string(calc, key, 'n').lower() == 'n' for key in ('yn_md', 'yn_dc'))
    trimmed = any(_numeric(f, name)[0] != 0 for name in ('exx_mlwf_radius', 'exx_mlwf_norm_fraction'))
    thermal = any(_numeric(system, key, default=-1)[0] >= 0 for key in ('temperature', 'temperature_k'))
    if not all(mesh > 0):
        raise InputError('invalid hybrid k mesh')
    if sym and dense and xc != 'hse06' and (thermal or trimmed or
            _string(f, 'exx_ace_support', 'occupied').lower() != 'occupied'
            or _string(f, 'yn_hse_wannier', 'n').lower() != 'n'):
        raise InputError('global hybrid symmetry requires fixed occupations and full occupied support')
    if sym and xc == 'hse06' and prop.startswith('hse_') and soc:
        raise InputError('SOC fast HSE RT requires symmetry off')
    manual = algorithm in ('pair', 'orbits', 'crystal_pair')
    if manual:
        if algorithm == 'crystal_pair' and (soc or not sym or min(mesh) != max(mesh)
                or _string(system, 'spin', 'unpolarized') != 'unpolarized'
                or _string(f, 'yn_hse_wannier', 'n').lower() != 'n'
                or _string(f, 'exx_ace_support', 'occupied').lower() != 'occupied'):
            raise InputError('crystal_pair requires scalar HSE06, symmetry, cubic k mesh and occupied support')
        if theory != 'dft' and not rt:
            raise InputError('manual exchange requires DFT or fixed-ion RT')
        if soc and algorithm == 'pair' and xc != 'hse06':
            raise InputError('manual spinor pair exchange requires HSE06')
        learned_pairs = (algorithm == 'crystal_pair' and rt and prop == 'hse_taylor4'
                         and mode == 'learned' and _numeric(f, 'exx_factor_exact_interval', integer=True, default=8)[0] == 8
                         and _string(f, 'exx_pair_screening', 'off').lower() == 'off'
                         and _numeric(f, 'hse_sr_tolerance')[0] == 0)
        if mode != 'off' and not learned_pairs and not (soc and thermal and mode == 'learned'):
            raise InputError('manual pair/orbits conflicts with ACE history; use exx_k_algorithm=auto')
        if not (fixed and full_q and cpu) or trimmed or _string(calc, 'yn_opt', 'n') != 'n':
            raise InputError('manual exchange requires fixed ions, full support, CPU and all q points')
        if not soc and (thermal or not dense or 2 * int(_numeric(system, 'nstate', integer=True)[0])
                        != _numeric(system, 'nelec', integer=True)[0]):
            raise InputError('manual scalar exchange requires a dense mesh and occupied spin pairs')
        if (algorithm == 'orbits' and not sym) or (algorithm == 'pair' and sym and not soc):
            raise InputError('manual exchange conflicts with yn_symmetry')
    if sym and (algorithm == 'orbits' or (dense and xc != 'hse06')):
        if not (dense and cpu and full_q and fixed):
            raise InputError('hybrid symmetry requires dense CPU exchange with all q points')
    cn = prop == 'hse_ptcn' and mode != 'off'
    if mode != 'off':
        if cn:
            if (_string(f, 'exx_ace_support', 'occupied').lower() != 'occupied'
                    or _string(f, 'exx_pair_screening', 'off').lower() != 'off'
                    or _string(f, 'yn_hse_wannier', 'n').lower() != 'n'
                    or _numeric(f, 'hse_sr_tolerance')[0] != 0
                    or xc != 'hse06' or not (dense and fixed and cpu and full_q) or thermal or soc or trimmed
                    or not rt or _string(groups['propagation'], 'yn_predictor_corrector', 'n').lower() != 'n'
                    or _string(groups.get('control', ''), 'yn_restart', 'n').lower() != 'n'):
                raise InputError('learned PT-CN requires fresh fixed-ion full-support HSE06 without external predictor-corrector')
        elif (not fixed or prop != 'hse_taylor4' or
              not (xc == 'hse06' or (xc == 'pbe0' and dense and
                   _string(f, 'pbe0_rsh_file', '').strip()))):
            raise InputError('ACE history requires static Taylor4 HSE06 or range-separated PBE0')
    # Source bundles may still have the GS decomposition. Only the final
    # rewritten input can be compared with the actual solver subgroup.
    if layout is None and not final:
        return xc
    dims = tuple(int(_numeric(par, name, integer=True, default=1)[0])
                 for name in ('nproc_k', 'nproc_ob')) + tuple(
                     _numeric(par, 'nproc_rgrid', 3, integer=True, default=1))
    if min(dims) < 1 or (layout is not None and dims != tuple(layout)):
        raise InputError('final hybrid decomposition differs from solver layout')
    if dims[0] > math.prod(map(int, mesh)) and 'num_kgrid' in groups.get('kgrid', '').lower():
        raise InputError('more k ranks than k points')
    if prop.startswith('hse_') and any(d != 1 for d in dims[1:]):
        if sym or soc or (dims[0] > 1 and any(d != 1 for d in dims[2:])):
            raise InputError('unsupported fast hybrid RT symmetry, SOC or spatial/k layout')
    if (manual or cn or (sym and dense)) and any(d != 1 for d in dims[1:]):
        raise InputError('selected hybrid route requires k-only MPI')
    if dense and fixed and full_q and cpu and not (soc or thermal or trimmed) and max(dims[1:]) == 1:
        _compare_fft(groups, mesh, dims[0], setting, algorithm, mode, operations, report)
    elif report is not None:
        report['exchange_estimate'] = {'decision': 'outside_profile'}
    return xc


def _compare_fft(groups, mesh, ranks, setting, algorithm, mode, operations, report):
    """Compare the two synthetic kernels without changing the solver's input."""
    from ._exchange_estimate import PROFILE, estimate, layout

    system = groups.get('system', '')
    grid = groups.get('rgrid', '')
    kgrid = groups.get('kgrid', '')
    functional = groups.get('functional', '')
    nr = _numeric(grid, 'num_rgrid', 3, integer=True)
    electrons = int(_numeric(system, 'nelec', integer=True)[0])
    bands = electrons // 2
    if report is not None:
        report['exchange_estimate'] = {'decision': 'outside_profile', 'algorithm': algorithm}
    if (min(nr) < 1 or min(nr) != max(nr) or min(mesh) != max(mesh)
            or max(mesh) > 64 or ranks > 65536 or bands < 1 or electrons % 2
            or bands != _numeric(system, 'nstate', integer=True)[0]
            or _string(system, 'spin', 'unpolarized') != 'unpolarized'
            or _string(system, 'yn_periodic', 'y') != 'y'
            or any(_numeric(grid, 'dl', 3)) or any(_numeric(kgrid, 'dk_shift', 3))
            or _string(kgrid, 'file_kw', 'none') != 'none'
            or _string(functional, 'yn_hse_wannier', 'n') != 'n'
            or _string(functional, 'exx_ace_support', 'occupied') != 'occupied'):
        return
    lengths = _numeric(system, 'al', 3)
    vectors = [_numeric(system, 'al_vec'+str(i+1), 3) for i in range(3)]
    if any(any(v) for v in vectors):
        if any(v[j] != 0 for i,v in enumerate(vectors) for j in range(3) if i != j):
            return
        lengths = [v[i] for i,v in enumerate(vectors)]
    if max(lengths) != min(lengths):
        return
    symmetry = 'identity'
    if 'y' in setting:
        if operations is None:
            raise InputError('FFT comparison needs the retained sym.dat alongside the final input')
        if not hasattr(operations, 'tobytes'):
            from .fast_hse_mpi import _symmetry_preflight
            operations = _symmetry_preflight(operations, setting)
        if len(operations) > 384:
            return
        symmetry = operations.tobytes()
    data = layout(int(nr[0]), int(mesh[0]), bands, symmetry, ranks)
    method = {'crystal_pair': 'pair', 'orbits': 'kfft', 'pair': 'pair'}.get(algorithm, 'auto')
    result = estimate(data, PROFILE, method)
    result['algorithm'] = algorithm
    result['gap_percent'] = 100 * (max(result['kfft_ms'], result['pair_ms']) /
                                   min(result['kfft_ms'], result['pair_ms']) - 1)
    result['pair_scope'] = 'synthetic estimate; scalar HSE06 crystal_pair may fall back to orbits'
    if algorithm == 'reference' or (mode != 'off' and algorithm != 'crystal_pair'):
        result.update(method=algorithm, decision='explicit' if algorithm == 'reference' else 'ace_requires_auto')
    if report is not None:
        report['exchange_estimate'] = result
    if result['decision'] == 'ask_user':
        raise InputError(
            f"FFT estimates within 10% (kfft {result['kfft_ms']:.3g} ms, pair {result['pair_ms']:.3g} ms). "
            "Ask the user to choose a supported exx_k_algorithm and re-audit. "
            "orbits and crystal_pair require symmetry, scalar pair requires symmetry off. Do not switch automatically.")


def _main():
    """Offline review of a final namelist, using its actual sibling symmetry file."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=_main.__doc__)
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    report = {}
    try:
        xc = audit(args.input.read_text(encoding='utf-8'), final=True,
                   operations=args.input.with_name('sym.dat'), report=report)
        if xc is None:
            raise InputError('expected a hybrid input')
    except (OSError, ValueError, OverflowError) as exc:
        if report:
            print(json.dumps(report, indent=2, allow_nan=False))
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    _main()

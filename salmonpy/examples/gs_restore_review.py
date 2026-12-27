"""Collectively review an already authenticated NativeGS restart before RT.

All owning ranks call review_restore(comm, state, manifest['info'], ...).
Supply the same reviewed tolerances and pinned manifest on every rank.
Keep the returned evidence even on failure. All ranks must check report['ok']
before any further solver calls. This does not adopt a GS or authorize RT.
"""
import json
import math


def review_restore(comm, state, expected, *, energy_atol_ha, residual_atol):
    """Gather small diagnostics only. Never continue SCF or restore a second time."""
    limits = dict(energy_hartree=energy_atol_ha, residual=residual_atol)
    row = dict(rank=comm.rank, observed={}, errors=[], differences={})
    try:
        # NativeGSState.info itself performs a collective. No local checks before it.
        info = vars(state.info)
        row["executed_iterations"] = state.scf_status["executed_iterations"]
        if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0
               for v in limits.values()):
            raise ValueError('invalid absolute tolerances')
        if type(row["executed_iterations"]) is not int or row["executed_iterations"] != 0:
            row['errors'].append('additional SCF iterations')
        fields = {'atoms', 'bands', 'iterations', 'converged', 'tolerance', *limits}
        if set(info) != fields or set(expected) != fields:
            raise ValueError('unexpected GS fields')
        row['criteria'] = json.dumps([expected, limits], sort_keys=True, allow_nan=False)
        for key, value in info.items():
            ref = expected[key]
            if key in limits or key == 'tolerance':
                if not all(type(x) in (float, int) and math.isfinite(x) for x in (value, ref)):
                    row['observed'][key] = str(value)
                    row['errors'].append(key)
                    continue
                diff = abs(value - ref)
                row['differences'][key] = diff if math.isfinite(diff) else str(diff)
                matches = diff <= limits.get(key, 0)
            else:
                kind = bool if key == 'converged' else int
                matches = type(ref) is type(value) is kind and value == ref
            row['observed'][key] = value
            if not matches:
                row['errors'].append(key)
    except Exception as exc:
        row['errors'].append(f'{type(exc).__name__}: {exc}')
    rows = comm.allgather(row)
    # Compare the review inputs in the same collective, even if each local test passed.
    criteria = [item.pop('criteria', None) for item in rows]
    agreed = criteria[0] is not None and all(c == criteria[0] for c in criteria)
    reference, common_limits = json.loads(criteria[0]) if agreed else (None, None)
    return dict(ok=agreed and not any(item['errors'] for item in rows), ranks=rows,
                criteria_agree=agreed, expected=reference, absolute_limits=common_limits)

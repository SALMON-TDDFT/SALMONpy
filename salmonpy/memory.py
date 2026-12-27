"""Advisory aggregate memory estimates; never a scheduler or hard RSS limit."""
from dataclasses import dataclass, replace
import operator
import sys
import warnings
from .errors import InputError

__all__=['resource_reference_from_record','project_resources','MemoryEstimate','MemoryReport','MemoryBudgetWarning','process_memory','memory_advice']


def _bytes(value, name, *, optional=False):
    if value is None and optional:
        return None
    try:
        if isinstance(value,bool):
            raise TypeError()
        result=operator.index(value)
    except TypeError as exc:
        raise InputError(name+' must be a nonnegative integer byte count') from exc
    if result<0:
        raise InputError(name+' must be nonnegative')
    return result


@dataclass(frozen=True,slots=True)
class MemoryEstimate:
    """One rank's live storage, extra candidate/copy storage and reserve.

    None means unavailable, not zero. Components are additive; candidate_bytes
    must be *extra* storage, not a second estimate of the whole process.
    """
    live_bytes: int | None
    candidate_bytes: int | None = 0
    reserve_bytes: int = 0
    basis: str = 'caller supplied'
    unknown: tuple = ()

    def __post_init__(self):
        for name in ('live_bytes','candidate_bytes'):
            object.__setattr__(self,name,_bytes(getattr(self,name),name,optional=True))
        object.__setattr__(self,'reserve_bytes',_bytes(self.reserve_bytes,'reserve_bytes'))
        if not isinstance(self.basis,str) or not self.basis:
            raise InputError('memory estimate basis must be a nonempty string')
        if isinstance(self.unknown,str):
            raise InputError('unknown must be a sequence of descriptions')
        values=tuple(self.unknown)
        if any(not isinstance(value,str) or not value for value in values):
            raise InputError('unknown entries must be nonempty strings')
        object.__setattr__(self,'unknown',values)


class MemoryBudgetWarning(UserWarning):
    """Advisory only: exceeding a budget never refuses scientific work."""


@dataclass(frozen=True,slots=True)
class MemoryReport:
    label: str
    budget_bytes: int | None
    ranks: tuple
    known_peak_bytes: int
    estimated_peak_bytes: int | None
    unknown: tuple
    warning_error: str | None = None

    @property
    def exceeds_budget(self):
        if self.budget_bytes is None:
            return None
        if self.known_peak_bytes>self.budget_bytes:
            return True
        return None if self.unknown else False

    def _metadata(self):
        return {'schema':'salmonpy.memory-advice/1','label':self.label,
            'budget_bytes':self.budget_bytes,'rank_count':len(self.ranks),
            'known_peak_bytes':self.known_peak_bytes,'estimated_peak_bytes':self.estimated_peak_bytes,
            'exceeds_budget':self.exceeds_budget,
            'excess_bytes':(max(0,self.known_peak_bytes-self.budget_bytes) if self.exceeds_budget is not None else None),
            'warning_error':self.warning_error,'hard_limit':False}

    @staticmethod
    def _rank_dict(r):
        return {'live_bytes':r.live_bytes,'candidate_bytes':r.candidate_bytes,
                'reserve_bytes':r.reserve_bytes,'basis':r.basis,'unknown':list(r.unknown)}

    def to_dict(self):
        return dict(self._metadata(),unknown=list(self.unknown),
                    ranks=[self._rank_dict(r) for r in self.ranks])


def _peak_rss():
    if sys.platform not in ('darwin','linux'):
        raise OSError('process peak RSS probe unavailable on '+sys.platform)
    import resource
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value)*(1 if sys.platform=='darwin' else 1024)


def process_memory():
    """Return (peak_RSS_bytes, basis), or (None, reason) on probe failure.

    Linux/macOS process high-water RSS, not current use or an aggregate peak.
    Child processes are not included. Imports no MPI and performs no allocation
    probe. Other platforms can supply their own MemoryEstimate.
    """
    try:
        value=_bytes(_peak_rss(),'peak RSS')
        if value==0:
            raise OSError('peak RSS probe returned zero')
        return value,'observed process peak RSS (children excluded)'
    except Exception as exc:
        return None,type(exc).__name__+': '+str(exc)


def memory_advice(estimate, *, budget_bytes=None, comm=None, label='memory', warn=True):
    """Collect supplied rank estimates and optionally warn on rank0 only.

    Budget covers the sum across this communicator, not each node separately.
    No job admission, MPI initialization or scientific callback. Unknown data
    stays unknown. Warning-filter errors are captured, never computation errors.
    All participating ranks must call; communicator failure is not recoverable.
    """
    rank=0 if comm is None else comm.rank
    gather=(lambda value:[value]) if comm is None else comm.allgather
    rows=gather(_estimate_row(estimate,budget_bytes,label,warn))
    report=_aggregate_estimates(rows,rank)
    return replace(report,warning_error=_root_diagnostic(comm,report.warning_error))


def _estimate_row(estimate,budget_bytes,label,warn):
    error=None
    try:
        if estimate is None:
            estimate=MemoryEstimate(None,None,basis='estimate unavailable')
        if not isinstance(estimate,MemoryEstimate):
            raise InputError('MemoryEstimate required')
        budget_bytes=_bytes(budget_bytes,'budget_bytes',optional=True)
        if not isinstance(label,str) or not label or type(warn) is not bool:
            raise InputError('nonempty label and boolean warn required')
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc)
    if error is not None:
        return error,None,None,None,None
    return None,estimate,budget_bytes,label,warn


def _aggregate_estimates(rows,rank,*,storage=None):
    estimates,unknown = ([],[]) if storage is None else storage
    total = 0
    any_budget = different_budget = different_settings = False
    for i,(error,r,budget,label,warn) in enumerate(rows):
        if error is not None:
            raise InputError(f'memory advice input error: rank{i}: {error}')
        if i == 0:
            budget_bytes,settings = budget,(label,warn)
        any_budget |= budget is not None
        different_budget |= budget != budget_bytes
        different_settings |= (label,warn) != settings
        estimates.append(r)
        total += (r.live_bytes or 0)+(r.candidate_bytes or 0)+r.reserve_bytes
        for value in r.unknown:
            unknown.append(f'rank{i}: {value}')
        for name in ('live_bytes','candidate_bytes'):
            if getattr(r,name) is None:
                unknown.append(f'rank{i}: {name} unavailable')
    if different_budget:
        budget_bytes=None
        unknown.append('memory budgets differ across ranks')
    if different_settings:
        unknown.append('memory advice labels/warning settings differ across ranks')
    if storage is None:
        estimates,unknown = tuple(estimates),tuple(unknown)
    report=MemoryReport(settings[0],budget_bytes,estimates,total,None if unknown else total,unknown)
    message=None
    if report.exceeds_budget:
        message=(report.label+': estimated aggregate memory '+format(total/2**30,'.3f')+' GiB exceeds budget '
                 +format(budget_bytes/2**30,'.3f')+' GiB by '+format((total-budget_bytes)/2**30,'.3f')
                 +' GiB; continuing (advisory, not a hard RSS limit)')
    elif any_budget and unknown:
        reasons = '; '.join(unknown) if storage is None else f'{len(unknown)} unknowns (see memory log)'
        message=report.label+': incomplete memory estimate; '+ reasons+'; continuing (advisory only)'
    warning_error=None
    if rank==0 and settings[1] and message:
        try:
            warnings.warn(message,MemoryBudgetWarning,stacklevel=2)
        except Exception as exc:
            warning_error=type(exc).__name__+': '+str(exc)
    return replace(report,warning_error=warning_error)


def _root_diagnostic(comm, error):
    """Only rank zero performs the operation that can produce this error."""
    if comm is None:
        return error
    if hasattr(comm,'bcast'):
        return comm.bcast(error,root=0)
    return comm.allgather(error)[0]


def project_resources(reference, candidates, *, memory_budget_bytes=None, core_budget=None, warn=True):
    """Advisory table from a measured reference and explicit caller scaling.

    No grid/k-point rule or parallel speedup is inferred. Candidates require a
    matching nonempty profile and identical ranks/threads for extrapolation.
    Memory is an explicitly supplied aggregate peak, not one rank's RSS. All
    scaling, core products and budget comparisons run in Fortran. No solver/MPI
    starts and budgets never admit/reject work.
    """
    import ctypes as c
    from .config import _copy_json, _identifier
    from .errors import NumericalError
    from ._material_handles import default_kernel_api

    reference = _copy_json(reference)
    candidates = _copy_json(list(candidates))
    if not isinstance(reference, dict) or any(not isinstance(row, dict) for row in candidates):
        raise InputError('reference and candidates must be JSON mappings')
    if type(warn) is not bool:
        raise InputError('warn must be boolean')
    memory_budget_bytes = _bytes(memory_budget_bytes, 'memory_budget_bytes', optional=True)
    core_budget = _bytes(core_budget, 'core_budget', optional=True)

    def integer(value, name):
        value = _bytes(value, name, optional=True)
        if value is not None and (value == 0 or value > 2**63 - 1):
            raise InputError(name + ' must be positive and fit int64, or None')
        return value

    def number(value, name):
        if value is None:
            return None
        if type(value) not in (int, float):
            raise InputError(name + ' must be a finite JSON number or None')
        try:
            return float(value)
        except (OverflowError, ValueError) as exc:
            raise InputError(name + ' cannot be represented') from exc

    memory_budget = number(memory_budget_bytes, 'memory budget')
    if core_budget is not None and core_budget > 2**63 - 1:
        raise InputError('core_budget must fit int64')
    api = default_kernel_api()
    fn = api.function('sp_resource_projection',
        [c.c_void_p]*3 + [c.c_int64]*2 + [c.c_double, c.c_int64] + [c.c_void_p]*4)
    base = [number(reference.get(key), key) for key in ('elapsed_seconds', 'aggregate_peak_bytes')]
    reference_parallel = (integer(reference.get('ranks'), 'reference ranks'),
                          integer(reference.get('threads'), 'reference threads'))
    rows = []
    ids = set()
    for index, row in enumerate([reference, *candidates]):
        identifier = _identifier(row.get('id'), 'resource row id')
        if identifier in ids:
            raise InputError('duplicate resource row id')
        ids.add(identifier)
        parallel = (integer(row.get('ranks'), 'ranks'), integer(row.get('threads'), 'threads'))
        reasons = []
        compatible = index == 0 or (
            isinstance(reference.get('profile'), dict) and bool(reference['profile'])
            and row.get('profile') == reference['profile']
            and None not in reference_parallel and parallel == reference_parallel)
        if not compatible:
            reasons.append('profile or ranks/threads differ, or compatibility is unknown')
        factors = [1., 1.] if index == 0 else [number(row.get(key), key) for key in ('time_scale', 'memory_scale')]
        has_basis = index == 0 or isinstance(row.get('basis'), str) and bool(row['basis'].strip())
        if not has_basis:
            reasons.append('explicit scaling basis unavailable')
        known = [int(compatible and has_basis and value is not None and factor is not None)
                 for value, factor in zip(base, factors)]
        for label, present in zip(('time', 'aggregate memory'), known):
            if not present:
                reasons.append(label + ' unavailable; no zero substitution')
        reference_buffer = (c.c_double*2)(*[value if value is not None else 0. for value in base])
        scale_buffer = (c.c_double*2)(*[value if value is not None else 0. for value in factors])
        known_buffer = (c.c_int*2)(*known)
        budget_buffer = (c.c_int*2)(int(memory_budget_bytes is not None), int(core_budget is not None))
        projected = (c.c_double*2)()
        exceeds = (c.c_int*2)()
        cores = c.c_int64()
        code = fn(reference_buffer, scale_buffer, known_buffer,
                  parallel[0] or 0, parallel[1] or 0, memory_budget or 0., core_budget or 0,
                  budget_buffer, projected, c.byref(cores), exceeds)
        if code:
            raise NumericalError('resource projection rejected invalid or nonfinite arithmetic: ' + identifier)
        kind = 'measured' if index == 0 else 'extrapolated'
        rows.append({
            'id': identifier,
            'input': row,
            'time': {'kind': kind if known[0] else 'unknown', 'seconds': projected[0] if known[0] else None},
            'memory': {'kind': kind if known[1] else 'unknown', 'bytes': projected[1] if known[1] else None,
                       'scope': 'caller-supplied aggregate peak'},
            'requested_cores': cores.value if cores.value else None,
            'memory_exceeds_budget': None if exceeds[0] == -1 else bool(exceeds[0]),
            'cores_exceed_budget': None if exceeds[1] == -1 else bool(exceeds[1]),
            'unknown': reasons,
        })
    over = [row['id'] for row in rows if row['memory_exceeds_budget'] or row['cores_exceed_budget']]
    warning_error = None
    if warn and over:
        try:
            warnings.warn('Resource projections exceed advisory budgets for ' + ', '.join(over)
                          + '; no calculation is refused', MemoryBudgetWarning, stacklevel=2)
        except Exception as exc:
            warning_error = type(exc).__name__ + ': ' + str(exc)
    return {
        'schema': 'salmonpy.resource-projection/1',
        'rows': rows,
        'memory_budget_bytes': memory_budget_bytes,
        'core_budget': core_budget,
        'hard_limit': False,
        'calculation_started': False,
        'warning_error': warning_error,
        'scope': 'Caller-declared scaling, not a feasibility, accuracy or convergence guarantee',
    }


def resource_reference_from_record(path, *, id, profile, ranks, threads,
                                   manifest_sha256=None):
    """Read original measured costs, without loading calculation libraries.

    Only cost.elapsed_seconds and cost.aggregate_peak_bytes are used. Adapter
    time and individual-process RSS are never substitutes. Profiles and parallel
    counts are caller declarations, checked against recorded counts when present.
    Evidence files are not read; the exact metadata bytes are hash-bound.
    """
    import hashlib
    import math
    from pathlib import Path
    from .outputs import read_research_record
    from .config import _copy_json, _identifier

    source = Path(path).expanduser().resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if manifest_sha256 is not None and digest != manifest_sha256:
        raise InputError('research record checksum mismatch')
    record = read_research_record(source, verify=False, manifest_sha256=digest)
    identifier = _identifier(id, 'resource reference id')
    profile = _copy_json(profile)
    if not isinstance(profile, dict):
        raise InputError('profile must be a JSON mapping')
    conditions = record['conditions']
    if set(conditions) == {'requested', 'recorded'}:
        conditions = conditions['recorded']
    if not isinstance(conditions, dict):
        raise InputError('recorded conditions must be a JSON mapping')
    parallel = {}
    for name, value, recorded_name in (
        ('ranks', ranks, 'mpi_ranks'), ('threads', threads, 'threads')
    ):
        value = _bytes(value, name, optional=True)
        if value is not None and not 0 < value < 2**63:
            raise InputError(name + ' must be positive and fit int64, or None')
        recorded = conditions.get(recorded_name)
        if recorded is not None and value is not None and recorded != value:
            raise InputError(name + ' differs from recorded conditions')
        parallel[name] = value
    measured = {}
    for name in ('elapsed_seconds', 'aggregate_peak_bytes'):
        value = record['cost'].get(name)
        if value is not None:
            if type(value) not in (int, float):
                raise InputError(name + ' must be a finite nonnegative number or None')
            try:
                valid = math.isfinite(value) and value >= 0
            except OverflowError:
                valid = False
            if not valid:
                raise InputError(name + ' must be a finite nonnegative number or None')
        measured[name] = value
    return {
        'id': identifier,
        'profile': profile,
        **parallel,
        **measured,
        'source': {
            'record': str(source),
            'sha256': digest,
            'material': record['material'],
            'outcome': record['outcome'],
            'cost': record['cost'],
            'conditions': record['conditions'],
            'evidence_files_verified': False,
            'profile_and_parallel_counts': 'caller declared',
        },
    }

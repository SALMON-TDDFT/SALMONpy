"""Local MPI launcher, batch request diagnostics and per-host CPU checks."""
import argparse
import ctypes
import json
import os
import re
from pathlib import Path
import subprocess
import sys

from .errors import InputError

_BLAS = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')
_JOBS = ('SLURM_JOB_ID', 'PBS_JOBID', 'PJM_JOBID', 'LSB_JOBID')
_LOCAL = ('OMPI_COMM_WORLD_LOCAL_SIZE', 'MPI_LOCALNRANKS', 'MV2_COMM_WORLD_LOCAL_SIZE')


def _sysctl(name):
    result = ctypes.c_uint64()
    size = ctypes.c_size_t(8)
    if ctypes.CDLL(None).sysctlbyname(name, ctypes.byref(result), ctypes.byref(size), None, 0) == 0:
        return result.value


def machine():
    logical = os.cpu_count()
    physical = memory = available = quota = None
    if sys.platform == 'darwin':
        physical = _sysctl(b'hw.physicalcpu')
        memory = _sysctl(b'hw.memsize')
    elif sys.platform.startswith('linux'):
        def cores(ids):
            return len({(Path('/sys/devices/system/cpu') / f'cpu{i}' / 'topology' /
                         'thread_siblings_list').read_text(encoding='ascii').strip() for i in ids})
        try:
            available = cores(os.sched_getaffinity(0))
            physical = cores(range(logical))
        except (OSError, AttributeError, TypeError):
            pass
        try:
            memory = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
            limit, period = Path('/sys/fs/cgroup/cpu.max').read_text(encoding='ascii').split()
            if limit != 'max':
                quota = max(1, int(limit) // int(period))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    elif sys.platform == 'win32':
        api = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
        length = ctypes.c_ulong()
        api(0, None, ctypes.byref(length))
        data = ctypes.create_string_buffer(length.value)
        if api(0, data, ctypes.byref(length)):
            offset = physical = 0
            while offset < length.value:
                offset += ctypes.c_ulong.from_buffer(data, offset+4).value
                physical += 1
    return dict(physical_cores=physical, logical_cpus=logical, affinity_cores=available,
                quota_cores=quota, memory_bytes=memory)


def _count(value, name):
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        value = int(value)
    if type(value) is not int or value < 1:
        raise InputError(f'{name} must be a positive integer, got {value!r}')
    return value


def _resource_issue(notes, message):
    if notes is None:  # A local launcher owns its CPU budget.
        raise InputError(message)
    notes.append(dict(phase='resources', message=message))


def _job_id(env):
    ids = [env[k] for k in _JOBS if env.get(k)]
    if len(ids) != 1 or not ids[0].strip():
        raise InputError('missing or ambiguous scheduler job ID')
    if env.get('SLURM_JOB_ID') and (not re.fullmatch('[0-9]+', ids[0]) or not int(ids[0])):
        raise InputError('invalid Slurm job ID')
    return ids[0]


def _demand(ranks, omp, blas, cap=None, notes=None):
    if omp > 1 and blas > 1:
        _resource_issue(notes, 'potential nested OpenMP and BLAS threads')
    if cap is not None and omp * blas > _count(cap, 'CPUs per task'):
        _resource_issue(notes, 'OpenMP x BLAS exceeds the Slurm allocation per task')
    return ranks * omp * blas


def _layout(value):
    """Slurm compressed counts, without expanding a large allocation."""
    for item in value.split(','):
        match = re.fullmatch(r'([0-9]+)(?:\(x([0-9]+)\))?', item)
        if not match:
            raise InputError('invalid Slurm per-node count')
        yield _count(match[1], 'per-node count'), _count(match[2] or 1, 'node repetitions')


def _node_count(value):
    index = os.environ.get('SLURM_NODEID', '0')
    if not re.fullmatch('[0-9]+', index):
        raise InputError('invalid Slurm node index')
    node = int(index)
    for count, repeat in tuple(_layout(value)):
        if node < repeat:
            return count
        node -= repeat
    raise InputError('missing Slurm node allocation')


def batch_resources(ranks, threads, blas=1, *, allocated=False, cores=None):
    """Request arithmetic or allocation bounds. Never probe a login host as a worker."""
    ranks = _count(ranks, 'MPI ranks')
    omp, blas = _count(threads, 'OpenMP'), _count(blas, 'BLAS')
    env = os.environ if allocated else {}
    notes = []
    required = _demand(ranks, omp, blas, env.get('SLURM_CPUS_PER_TASK'), notes)
    if cores is not None and required > _count(cores, 'total CPU budget'):
        _resource_issue(notes, 'requested MPI team exceeds total CPU budget')
    result = dict(context='allocated' if allocated else 'login', ranks=ranks, omp=omp,
                  blas=blas, required=required, allocation_checked=False, warnings=notes)
    if not allocated:
        return result
    _job_id(env)
    if env.get('SLURM_JOB_ID'):
        nodes = env.get('SLURM_JOB_NUM_NODES')
        if nodes is not None:
            nodes = _count(nodes, 'nodes')
        if 'SLURM_JOB_CPUS_PER_NODE' in env:
            layout = list(_layout(env['SLURM_JOB_CPUS_PER_NODE']))
            if nodes is not None and nodes != sum(n for _, n in layout):
                raise InputError('inconsistent Slurm node counts')
            slots = sum((cpus // (omp * blas)) * n for cpus, n in layout)
            if ranks > slots:
                _resource_issue(notes, 'MPI teams do not fit allocated CPUs per node')
            result.update(allocation_checked=True, rank_capacity=slots)
        elif 'SLURM_CPUS_ON_NODE' in env and nodes == 1:
            if required > _count(env['SLURM_CPUS_ON_NODE'], 'allocated CPUs'):
                _resource_issue(notes, 'MPI team exceeds allocated CPUs')
            result['allocation_checked'] = True
    if not result['allocation_checked']:
        _resource_issue(notes, 'Node capacity unavailable; check local ranks at startup')
    return result


def plan_resources(plan, *, handoff=False, batch=False):
    """Use the declared launch route, never SSH or portal session markers."""
    resources = plan.get('resources')
    scheduled = batch or 'slurm' in plan or 'scheduler' in plan
    if not isinstance(resources, dict):
        if scheduled:
            raise InputError('scheduler requires a resources mapping')
        return
    context = resources.get('context', 'login' if scheduled else None)
    if context is None and 'context' not in resources:
        return  # Existing unscheduled plans may only describe an estimated cost.
    ranks, threads = resources.get('mpi_ranks'), resources.get('threads')
    blas = resources.get('blas_threads', 1)
    if context == 'local' and not scheduled:
        return dict(check(ranks, threads, blas, budget=os.getenv('SALMONPY_CPU_BUDGET')), context=context)
    if context not in ('login', 'allocated') or (context == 'login' and handoff and not batch):
        raise InputError('login requests require a scheduler handoff, not direct execution')
    report = batch_resources(ranks, threads, blas, allocated=handoff or context == 'allocated')
    for resource in ('memory_mib_per_node', 'walltime_seconds'):
        estimate, limit = resources.get('estimated_' + resource), resources.get('limit_' + resource)
        if estimate is not None and limit is not None and _count(estimate, resource) > _count(limit, resource):
            _resource_issue(report['warnings'], 'Estimated ' + resource + ' exceeds declared limit')
    return report


def check(ranks, omp, blas, *, budget=None, bound=False):
    return _team(ranks, omp, blas, budget, bound=bound, auto=False)


def _team(ranks, omp, blas, budget, *, bound, auto, notes=None):
    ranks, blas = _count(ranks, 'local MPI'), _count(blas, 'BLAS')
    host = machine()
    caps = [host['physical_cores'], host['quota_cores']]
    if not host['physical_cores']:
        _resource_issue(notes, 'cannot verify physical CPU capacity on this host')
    env = os.environ
    if env.get('SLURM_JOB_ID'):
        if 'SLURM_CPUS_ON_NODE' in env:
            caps.append(_count(env['SLURM_CPUS_ON_NODE'], 'allocated CPUs'))
        if 'SLURM_JOB_CPUS_PER_NODE' in env and 'SLURM_NODEID' in env:
            caps.append(_node_count(env['SLURM_JOB_CPUS_PER_NODE']))
    if budget is not None:
        caps.append(_count(budget, 'CPU budget'))
    # A launched rank may see only its own binding, not the launcher's CPU set.
    affinity = host['affinity_cores']
    if not bound:
        caps.append(affinity)
    limit = min((v for v in caps if v is not None), default=None)
    cap = os.environ.get('SLURM_CPUS_PER_TASK')
    if auto:
        per_task = limit if cap is None else _count(cap, 'CPUs per task')
        omp = max(1, min(limit // ranks, per_task)) if blas == 1 else 1
    omp = _count(omp, 'OpenMP')
    demand = _demand(ranks, omp, blas, cap, notes)
    if (limit is not None and demand > limit) or (bound and affinity and omp*blas > affinity):
        _resource_issue(notes, f'local MPI {ranks} x OpenMP {omp} x BLAS {blas} = {demand} exceeds '
                         f'CPU limit {limit} or process affinity {affinity}')
    return dict(host, local_ranks=ranks, omp=omp, blas=blas, required=demand, limit=limit)


def scheduled_multinode(env):
    """A batch job ID alone does not establish a multi-node allocation."""
    for key in ('SLURM_JOB_NUM_NODES', 'SLURM_NNODES', 'PJM_NODE', 'PBS_NUM_NODES', 'LSB_DJOB_NUMHOSTS'):
        if key in env and str(env[key]).isdigit() and int(env[key]) > 1:
            return True
    if 'SLURM_JOB_CPUS_PER_NODE' in env:
        return sum(n for _, n in _layout(env['SLURM_JOB_CPUS_PER_NODE'])) > 1
    if env.get('PBS_JOBID') and env.get('PBS_NODEFILE'):
        with open(env['PBS_NODEFILE'], encoding='ascii') as nodes:
            first = None
            for line in nodes:
                host = line.strip()
                if host:
                    if first and first != host:
                        return True
                    first = host
    return False


def check_native(comm):
    env = os.environ
    sizes = {_count(env[key],key) for key in _LOCAL if key in env}
    if len(sizes)>1:
        raise InputError('inconsistent MPI local sizes')
    multi = not sizes and scheduled_multinode(env)
    tasks = env.get('SLURM_STEP_TASKS_PER_NODE', env.get('SLURM_TASKS_PER_NODE'))
    if not sizes and tasks is not None and ('SLURM_NODEID' in env or not multi):
        sizes.add(_node_count(tasks))
    if not sizes and not any(k in env for k in ('PMI_SIZE','OMPI_COMM_WORLD_SIZE','SLURM_PROCID','PMIX_RANK')):
        if not type(comm).__module__.startswith('mpi4py'):
            return  # simulated communicator
    # No communicator-wide probes here. The solver may be a subgroup.
    task_only = multi and not sizes
    ranks = 1 if task_only else next(iter(sizes)) if sizes else _count(env.get('PMI_SIZE',env.get('OMPI_COMM_WORLD_SIZE',
                                                env.get('SLURM_NTASKS',comm.size))), 'MPI size')
    if env.get('OMP_NESTED', 'false').strip().lower() not in ('false','0') or \
            _count(env.get('OMP_MAX_ACTIVE_LEVELS', 1), 'OMP_MAX_ACTIVE_LEVELS') > 1:
        raise InputError('nested OpenMP teams are prohibited')
    omp = _count(env.get('OMP_NUM_THREADS'), 'OMP_NUM_THREADS')
    blas = max(_count(env.get(key,1),key) for key in _BLAS)
    if any(key not in env for key in _BLAS):
        raise InputError('set explicit BLAS thread counts via salmonpy.local_mpi before MPI startup')
    return worker_check(ranks, omp, blas, comm=comm, task_only=task_only)


def worker_check(ranks, omp, blas, *, comm=None, task_only=False):
    """Keep local limits strict. Worker warnings do not grant a scheduler allocation."""
    env = os.environ
    notes = None
    if any(env.get(k) for k in _JOBS):
        _job_id(env)
        notes = []
        if task_only:
            _resource_issue(notes, 'Local MPI occupancy unavailable; checked one task')
    report = _team(ranks, omp, blas, env.get('SALMONPY_CPU_BUDGET'), bound=comm is not None, auto=False, notes=notes)
    if notes:
        report['warnings'] = notes
        if getattr(comm, 'rank', 0) == 0:
            for note in notes:
                print('SALMONpy warning:', note['message'], file=sys.stderr)
    if env.get('SLURM_JOB_ID') and env.get('SLURM_MEM_PER_NODE') not in (None, '0'):
        cap = _count(env['SLURM_MEM_PER_NODE'], 'Slurm memory per node') * 2**20
        report['memory_bytes'] = min(cap, report.get('memory_bytes') or cap)
    if task_only:
        # Unknown local occupancy cannot authorize a whole node's memory for one rank.
        report.update(local_ranks=None, required=None)
    return report


def check_runtime():
    """Check after loading the solver as the parent may already use OpenMP."""
    if sys.platform.startswith('linux'):
        rows = Path('/proc/self/maps').read_text(encoding='utf-8', errors='surrogateescape')
        images = [fields[5] for row in rows.splitlines()
                  if len(fields := row.split(None, 5)) == 6 and fields[5].startswith('/')]
    elif sys.platform == 'darwin':
        dyld = ctypes.CDLL(None)
        name = dyld._dyld_get_image_name
        name.argtypes = [ctypes.c_uint32]
        name.restype = ctypes.c_char_p
        images = [os.fsdecode(name(i)) for i in range(dyld._dyld_image_count())]
    else:
        return
    runtimes = {Path(p).resolve() for p in images
                if re.fullmatch(r'lib(?:omp|gomp|iomp5)(?:[-.][\w-]+)*\.(?:so(?:\.\d+)*|dylib)', Path(p).name)}
    if len(runtimes) > 1:
        raise InputError(f'mixed OpenMP runtimes: {sorted(map(str, runtimes))}')


def launch_team(ranks, threads, blas, budget):
    """Spend available local slots on the outer team unless explicitly overridden."""
    return _team(ranks, threads, blas, budget, bound=False, auto=threads == 'auto')


def worker_environment(report, environment=None):
    """Apply only the validated team to the child. Never alter the parent."""
    env = dict(os.environ if environment is None else environment,
               OMP_NUM_THREADS=str(report['omp']), OMP_MAX_ACTIVE_LEVELS='1',
               NUMEXPR_NUM_THREADS='1')
    env.pop('OMP_NESTED', None)
    env.update(dict.fromkeys(_BLAS, str(report['blas'])))
    return env


def _check_python(cmd):
    """Never execute the requested command during --check-only."""
    import ast
    import shutil
    import tokenize
    if not cmd or not Path(cmd[0]).name.lower().startswith(('python', 'pypy')):
        return None
    exe = shutil.which(cmd[0])
    if not exe:
        raise InputError(f'Python executable not found: {cmd[0]}')
    args = cmd[1:]
    while args and args[0].startswith('-'):
        opt, args = args[0], args[1:]
        if opt == '--':
            break
        if opt in ('-W', '-X'):
            args = args[1:]
        elif not (opt.startswith(('-W', '-X')) or set(opt[1:]) <= set('uBOqvbd')):
            return {'warning': f'Python option {opt} requires a separate launch-environment check'}
    if not args or not args[0].endswith('.py'):
        return None
    from salmonpy.preparation import _mpi_import, _mpi_location
    with tokenize.open(args[0]) as stream:
        dep = _mpi_import(ast.parse(stream.read(), filename=args[0]))
    if not dep:
        return None
    return {'python': exe, 'mpi4py': _mpi_location(args[0], dep, exe), **dep}


def inside_mpi():
    """Do not import mpi4py here. Importing MPI may itself initialize it."""
    mpi = sys.modules.get('mpi4py.MPI')
    markers = (*_LOCAL, 'PMI_RANK', 'PMIX_RANK', 'SLURM_PROCID', 'OMPI_COMM_WORLD_RANK', 'MPI_LOCALRANKID')
    return any(k in os.environ for k in markers) or (
        mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized())


def preflight_launch(ranks, threads, blas, cores=None, cmd=(), *, context='local'):
    """Batch modes are diagnostics only. The local launcher never selects them."""
    from .preparation import _decide
    report = {'errors': []}
    phase = 'resources'
    try:
        if inside_mpi():
            raise InputError('nested MPI launch')
        if context == 'local':
            budget = min(_count(cores, 'cores'), _count(os.environ.get('SALMONPY_CPU_BUDGET', cores), 'CPU budget'))
            report.update(launch_team(ranks, threads, blas, budget), context=context)
        elif context in ('login', 'allocated'):
            report.update(batch_resources(ranks, threads, blas, allocated=context == 'allocated', cores=cores))
        else:
            raise InputError('expected local, login or allocated context')
        phase = 'python'
        if cmd and (cmd[0].startswith('-') or ':' in cmd):
            raise InputError('expected executable after --')
        dep = _check_python(cmd)
        if dep:
            report['python_dependency'] = dep
            if 'warning' in dep:
                report.setdefault('warnings', []).append(dict(phase=phase, message=dep['warning']))
    except (InputError, SyntaxError, OSError, UnicodeError) as exc:
        report['errors'].append(dict(phase=phase, message=str(exc)))
    return _decide(report)


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-n','--ranks',type=int,required=True)
    parser.add_argument('--cores',type=int,required=True,help='authorized CPU budget')
    parser.add_argument('--threads',default='auto',help='outer OpenMP threads per rank (default: auto)')
    parser.add_argument('--blas',type=int,default=1)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ['--'] else args.command
    report = preflight_launch(args.ranks, args.threads, args.blas, args.cores, cmd)
    if report['errors']:
        parser.error(report['errors'][0]['message'])
    print(json.dumps(report),file=sys.stderr,flush=True)
    if args.check_only:
        return 0
    if not cmd:
        parser.error('expected executable after --')
    env = worker_environment(report)
    env['SALMONPY_CPU_BUDGET'] = str(report['limit'])
    return subprocess.run(['mpiexec','-n',str(args.ranks),*cmd],env=env).returncode


if __name__ == '__main__':
    sys.exit(main())

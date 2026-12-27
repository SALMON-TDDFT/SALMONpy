"""Caller-owned MPI groups for prepared structure batches; no MPI on import."""
from pathlib import Path

from .errors import InputError, RuntimeFailure


def _layout(group_sizes, size=None):
    if (not isinstance(group_sizes, (list, tuple)) or not group_sizes
            or any(type(count) is not int or count <= 0 for count in group_sizes)
            or (size is not None and sum(group_sizes) != size)):
        raise InputError('positive group_sizes must sum to the caller communicator size')
    groups = []
    first = 0
    for count in group_sizes:
        groups.append(tuple(range(first, first + count)))
        first += count
    return tuple(groups)


def _selected(items, item_ids):
    all_ids = [item['id'] for item in items]
    if item_ids is None:
        return all_ids
    if (not isinstance(item_ids, (list, tuple))
            or any(not isinstance(key, str) for key in item_ids)
            or len(set(item_ids)) != len(item_ids)
            or not set(item_ids) <= set(all_ids)):
        raise InputError('item_ids must select distinct known batch items')
    wanted = set(item_ids)
    return [key for key in all_ids if key in wanted]


def plan_structure_batch(directory, *, group_sizes, item_ids=None, manifest_sha256=None):
    """Inspect all staged assets/structures and assign cases; never import MPI.

    Checks structure syntax and file integrity, not arbitrary backend settings,
    runtime capability, scheduler allocation or physical convergence. The caller
    should also run the selected backend's explicit input/runtime audits.
    """
    from .preparation import verify_structure_batch, _audit_references
    groups = _layout(group_sizes)
    root = Path(directory).expanduser().resolve()
    verified = verify_structure_batch(root, manifest_sha256=manifest_sha256)
    items = verified['record']['items']
    selected = _selected(items, item_ids)
    checks = {'checks': {}, 'errors': [], 'not_checked': []}
    _audit_references(checks, root, None, [
        {'path': item['structure'], 'format': item['format']} for item in items
    ])
    if checks['errors']:
        raise InputError('batch input audit failed: ' + str(checks['errors']))
    return {
        'status': 'prepared-not-run',
        'calculation_started': False,
        'input_manifest_sha256': verified['manifest_sha256'],
        'total_ranks': sum(group_sizes),
        'groups': [
            {'ranks': list(ranks), 'item_ids': selected[index::len(groups)]}
            for index, ranks in enumerate(groups)
        ],
        'input_checks': checks['checks'],
        'not_checked': [
            *checks['not_checked'],
            'Custom backend settings and runtime/Libxc capability.',
            'Scheduler allocation, memory capacity and physical convergence.',
        ],
    }


def _invoke(runner, group, request):
    """Reconcile Python errors only after all ranks return from the callback."""
    structure, conditions, keywords = request
    result = None
    failure = None
    original = None
    try:
        result = runner(structure, conditions, comm=group, **keywords)
    except (Exception, KeyboardInterrupt, SystemExit) as error:
        original = error
        failure = {'rank': group.rank, 'type': type(error).__name__, 'message': str(error)}
    failures = group.allgather(failure)
    if any(value is not None for value in failures):
        if group.rank == 0:
            if original is not None:
                raise original
            raise RuntimeFailure('batch group runner failed: ' + str(failures))
    return result


def run_structure_batch_mpi(directory, output_directory, *, runner, comm,
                            group_sizes, item_ids=None, manifest_sha256=None, runner_factory=None):
    """Collective on comm; return the merged report on rank zero only.

    All group ranks call runner(..., comm=group); only its leader's result is
    recorded. The runner owns collective solver error handling and cleanup.
    Rank/process crashes and a callback stuck in an MPI call are not recoverable.
    Fixed round-robin queues do not redistribute unfinished work between groups.
    """
    from mpi4py import MPI
    import threading
    import os
    from .preparation import verify_structure_batch, _run_verified_structure_batch, _read, _write

    if (MPI.Is_finalized() or comm == MPI.COMM_NULL or comm.Is_inter()
            or threading.current_thread() is not threading.main_thread()):
        raise InputError('batch execution requires a live caller intracommunicator on the main thread')
    error = None
    signature = None
    try:
        groups = _layout(group_sizes, comm.size)
        if ((runner is None) == (runner_factory is None)
                or (runner is not None and not callable(runner))
                or (runner_factory is not None and not callable(runner_factory))):
            raise InputError('select exactly one callable runner or runner_factory')
        if item_ids is not None and (not isinstance(item_ids, (list, tuple))
                                     or any(not isinstance(key, str) for key in item_ids)
                                     or len(set(item_ids)) != len(item_ids)):
            raise InputError('item_ids must contain distinct explicit item IDs')
        root = Path(directory).expanduser().resolve()
        dest = Path(output_directory).expanduser().resolve()
        if dest == root or root in dest.parents:
            raise InputError('batch outputs must be outside prepared inputs')
        signature = (str(root), str(dest), groups, None if item_ids is None else tuple(item_ids), manifest_sha256, runner_factory is not None)
    except Exception as failure:
        error = str(failure)
    entries = comm.allgather((error, signature))
    if any(value[0] is not None for value in entries):
        raise InputError('MPI batch setup rejected: ' + str([value[0] for value in entries if value[0]]))
    if any(value[1] != signature for value in entries):
        raise InputError('MPI batch arguments differ across caller ranks')

    setup = None
    if comm.rank == 0:
        try:
            verified = verify_structure_batch(root, manifest_sha256=manifest_sha256)
            items = verified['record']['items']
            selected = _selected(items, item_ids)
            dest.mkdir(parents=True, exist_ok=False)
            (dest/'groups').mkdir()
            if runner_factory is not None:
                (dest/'workers').mkdir()
                for index in range(len(groups)):
                    if selected[index::len(groups)]:
                        (dest/'workers'/f'{index:06d}').mkdir()
            setup = (None, verified, selected)
        except Exception as failure:
            setup = (str(failure), None, None)
    error, verified, selected = comm.bcast(setup, root=0)
    if error is not None:
        raise InputError('MPI batch preparation rejected: ' + error)
    group_index = next(index for index, ranks in enumerate(groups) if comm.rank in ranks)
    group = comm.Split(group_index, comm.rank)
    assigned = selected[group_index::len(groups)]
    group_output = dest/'groups'/f'{group_index:06d}'
    from contextlib import ExitStack, nullcontext
    group_error = None
    try:
        with ExitStack() as stack:
            local_runner = None
            initialization_error = None
            try:
                manager = (runner_factory(comm=group, work_directory=dest/'workers'/f'{group_index:06d}')
                           if runner_factory is not None and assigned else nullcontext(runner))
                local_runner = stack.enter_context(manager)
                if assigned and not callable(local_runner):
                    raise InputError('runner_factory must yield a callable runner')
            except (Exception, KeyboardInterrupt, SystemExit) as failure:
                initialization_error = str(failure)
            initialization_errors = group.allgather(initialization_error)
            if any(value is not None for value in initialization_errors):
                raise RuntimeFailure('group runner initialization failed: '+str(initialization_errors))
            if group.rank == 0:
                def collective_runner(structure, conditions, **keywords):
                    request = (structure, conditions, keywords)
                    group.bcast(request, root=0)
                    return _invoke(local_runner, group, request)

                try:
                    _run_verified_structure_batch(
                        root, group_output, runner=collective_runner, item_ids=assigned,
                        verified=verified)
                except (Exception, KeyboardInterrupt, SystemExit) as failure:
                    group_error = {'type': type(failure).__name__, 'message': str(failure)}
                finally:
                    group.bcast(None, root=0)
            else:
                while True:
                    request = group.bcast(None, root=0)
                    if request is None:
                        break
                    _invoke(local_runner, group, request)
    except (Exception, KeyboardInterrupt, SystemExit) as failure:
        group_error = {'type': type(failure).__name__, 'message': str(failure)}
    finally:
        # Lifecycle errors are reconciled before freeing the private communicator.
        errors = group.allgather(group_error)
        if any(value is not None for value in errors):
            group_error = {'type': 'GroupRunnerError', 'message': str(errors)}
        group.Free()

    # One final reporting operation; no application-wide communication per item.
    reports = comm.gather((group_index, group_error) if comm.rank == groups[group_index][0] else None, root=0)
    final = None
    error = None
    if comm.rank == 0:
        try:
            outcomes = {item['id']: {
                'id': item['id'],
                'material_id': item['material_id'],
                'outcome': 'not-run' if item['id'] in selected else 'not-selected',
            } for item in verified['record']['items']}
            failures = []
            for entry in reports:
                if entry is None:
                    continue
                index, failure = entry
                folder = dest/'groups'/f'{index:06d}'
                path = folder/'batch-results.json'
                if failure is not None:
                    failures.append({'group': index, **failure})
                if path.is_file():
                    report = _read(path)
                    for item in report['items']:
                        if item['outcome'] == 'not-selected':
                            continue
                        item = dict(item)
                        if 'record' in item:
                            item['record'] = (folder.relative_to(dest)/item['record']).as_posix()
                        outcomes[item['id']] = item
            final = {
                'schema': 'salmonpy.structure-batch-results/1',
                'input_manifest_sha256': verified['manifest_sha256'],
                'input_manifest': Path(os.path.relpath(root/'structure-batch.json', dest)).as_posix(),
                'execution': 'caller-mpi-groups',
                'group_sizes': list(group_sizes),
                'status': 'interrupted' if failures else 'finished',
                'group_errors': failures,
                'items': list(outcomes.values()),
            }
            temporary = dest/'.batch-results.json.tmp'
            _write(temporary, final)
            temporary.replace(dest/'batch-results.json')
        except Exception as failure:
            error = str(failure)
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeFailure('MPI batch result aggregation failed: ' + error)
    return final

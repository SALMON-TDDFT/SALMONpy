"""Prepare a resource/connection proposal only; never start MPI or calculations."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
from salmonpy.examples._inputs import example_args


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    from salmonpy.distributed import SolverGroup, ParallelPlan
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new proposal JSON; no calculation starts')
    args, parameters = example_args(parser, 'lmc_connection')
    expected = {'transport', 'dt_au', 'field_ranks', 'materials', 'threads_per_rank'}
    if set(parameters) != expected:
        raise ValueError('unknown or missing connection proposal parameter')
    if parameters['transport'] not in ('MPI', 'TCP'):
        raise ValueError('transport must be MPI or TCP')
    dt = parameters['dt_au']
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
        raise ValueError('dt_au must be positive and finite')
    threads = parameters['threads_per_rank']
    if type(threads) is not int or threads < 1:
        raise ValueError('threads_per_rank must be a positive integer')
    groups = [SolverGroup('field', tuple(parameters['field_ranks']), role='field')]
    if not parameters['materials']:
        raise ValueError('at least one material group is needed')
    engine_ranks = 0
    for material in parameters['materials']:
        if set(material) != {'id', 'ranks', 'point_ids', 'engine_ranks'}:
            raise ValueError('invalid material group proposal')
        count = material['engine_ranks']
        if type(count) is not int or count < 1:
            raise ValueError('engine_ranks must be positive')
        groups.append(SolverGroup(material['id'], tuple(material['ranks']), point_ids=tuple(material['point_ids'])))
        engine_ranks += count
    plan = ParallelPlan(tuple(groups))
    host_ranks = sum(len(group.ranks) for group in groups)
    plan.validate(host_ranks)
    try:
        mdi_version = version('pymdi')
    except PackageNotFoundError:
        mdi_version = None
    proposal = {
        'example': 'lmc_connection',
        'calculation_started': False,
        'parameters': parameters,
        'host_ranks': host_ranks,
        'external_engine_ranks': engine_ranks,
        'requested_cpu_slots': (host_ranks + engine_ranks) * threads,
        'installed_pymdi': mdi_version,
        'required_pymdi': '1.4.40',
        'next_steps': [
            'Select the actual engine, protocol provider and compatible MPI installation.',
            'Show parameters, comparisons and resources; obtain human confirmation before execution.',
            'Run preparation only, save reports/residual plots, then stop for human GS adoption.',
            'Use the site launcher externally; do not start nested MPI launchers from Python.',
        ],
    }
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(proposal, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    print('Connection proposal written; no MPI, engine or calculation started:', args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

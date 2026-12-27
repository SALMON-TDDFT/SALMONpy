"""Use check_gamma_shared_mpi.py arguments after a fresh 11-donor save.

Two synthetic field ranks and 14 real shared HSE ranks at step zero.
"""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from mpi4py import MPI
from check_gamma_shared_mpi import arguments, run_model
from check_gamma_native_mpi import inspect_shard
from salmonpy import _coupled_checkpoint as cp
from salmonpy.checkpointing import CheckpointCapability
from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup
from salmonpy.errors import RuntimeFailure


def inventory(root):
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}


def main():
    args = arguments()
    groups = (SolverGroup('field', (0, 1), role='field'),
              SolverGroup('gamma', tuple(range(2, 16)), (0, 1)))
    pack_groups(args, groups, run_model)


def pack_groups(args, groups, runner):
    world = MPI.COMM_WORLD
    rank = world.rank
    plan = ParallelPlan(groups)
    fields = len(groups[0].ranks)
    total = sum(len(g.point_ids) for g in groups)
    members = sum(len(g.ranks)*len(g.point_ids) for g in groups)
    good, bad = (args.root.resolve()/name for name in ('accepted', 'failed'))

    def exercise(states=(), read=None, baseline=()):
        def write(path, *, restore):
            if restore:
                raise RuntimeError('unexpected field restore')
            with Path(path).open('xb') as stream:
                stream.write(bytes([rank+1]))

        field = None if states else NS(checkpoint_protocol='salmonpy.direct-state/1',
            checkpoint_capability=CheckpointCapability('mock/1', ('save',), (fields,)),
            checkpoint=write, A=np.zeros(3), E=np.zeros(3), current=np.zeros(3))
        points = context.group.point_ids
        rows = np.arange(rank, total, fields) if not states else np.array(points)
        response = NS(context=context, failed=False, states=dict(zip(points, states)),
                      _A=np.zeros((len(rows), 3)))
        if states:
            response._local_rows = rows
        else:
            response._owned_rows = rows
            response._direct_routes = NS(drives=[(fields, np.arange(len(rows)))])
        coupled = NS(response=response, field=field, J=np.zeros_like(response._A), step_index=0)
        snapshots = [read(s) for s in states]
        cp.checkpoint(world, coupled, good, {'steps': 1})
        before = None
        if not rank:
            before = inventory(good)
            files = json.loads((good/'complete.json').read_bytes())['files']
            if any(before[name] != value for name, value in files.items()):
                raise RuntimeError('manifest SHA256 mismatch')
            if {name for name in files if name.endswith('.group')} != {cp._group_file(g.ranks[0]) for g in groups[1:]}:
                raise RuntimeError('wrong electronic group inventory')
        if states:
            owners = context.group.ranks
            ordinal = context.solver_comm.rank
            with (good/cp._group_file(owners[0])).open('rb') as stream:
                for i, (first, _, w, metric, _) in enumerate(snapshots):
                    point = points[i]
                    slot = len(points)*ordinal+i
                    start, size, digest = cp.read_record_range(stream, slot, len(points)*len(owners), rank)
                    stream.seek(start)
                    raw = stream.read(size)
                    key = f'worker-{rank}-point-{point}.bin'.encode()
                    if len(raw) != size or sha256(key+raw).digest() != digest:
                        raise RuntimeError('member SHA256 mismatch')
                    inspect_shard(raw, ordinal, first, w, metric, len(owners))
        world.Barrier()
        original = cp._ElectronicGroup.write_member
        faults = []

        def fail(pack, point, owner, payload):
            original(pack, point, owner, payload)
            if owner == 5 and point == 1:
                faults.append(owner)
                raise OSError('injected second Gamma member failure')

        with patch.object(cp._ElectronicGroup, 'write_member', fail):
            try:
                cp.checkpoint(world, coupled, bad, {'steps': 1})
            except RuntimeFailure as exc:
                error = str(exc)
            else:
                error = ''
        results = world.allgather((error, response.failed, len(faults)))
        if (not all(e and failed for e, failed, _ in results)
                or sum(n for _, _, n in results) != 1
                or not any('injected second Gamma' in e for e, _, _ in results)):
            raise RuntimeError(results)
        for state, expected in zip(states, baseline):
            observed = tuple(sha256(x.tobytes()).digest() for x in read(state)[1:])
            if observed != expected or state.failed or state.steps:
                raise RuntimeError('active state changed')
        if not rank:
            if (bad/'complete.json').exists() or inventory(good) != before:
                raise RuntimeError('generation protection failed')
            print('PASS pack', args.mode, args.no, members, 'members, 16 rejections', flush=True)

    with ParallelContext.create(world, plan) as context:
        if rank < fields:
            exercise()
        else:
            runner(args, context.solver_comm, exercise)


if __name__ == '__main__':
    main()

"""Run with the same arguments after check_gamma_pack_mpi.py in a new fixture.

Use the protected publication path with synthetic field participants and
step-zero metadata. The electronic members come from the actual group file.
"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from mpi4py import MPI
from check_gamma_shared_mpi import arguments, run_model
from check_gamma_native_mpi import inspect_shard
from salmonpy import _coupled_checkpoint as cp
from salmonpy._native_checkpoint import NativeRestoreCandidate
from salmonpy.checkpointing import AtomicRestoreError, CheckpointCapability
from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup
from salmonpy.material_response import _StepAdapter


def main():
    args = arguments()
    groups = (SolverGroup('field', tuple(range(4)), role='field'),
              SolverGroup('gamma', tuple(range(4, 16)), (0, 1)))
    def receive(args, comm, exercise):
        run_model(args, comm, redistribute=exercise)

    move_groups(args, groups, {'gamma': tuple(range(2, 16))}, receive)


def move_groups(args, groups, sources, runner):
    world = MPI.COMM_WORLD
    rank = world.rank
    root = args.root.resolve()/'accepted'
    plan = ParallelPlan(groups)
    layout = [(len(sources[g.name]), len(g.ranks)) for g in groups[1:]]

    def exercise(states=(), read=None, baseline=()):
        comm = context.solver_comm
        events = []
        points = context.group.point_ids
        donors = sources.get(context.group.name, ())
        peers = len(donors)
        field = None if states else NS(checkpoint_protocol='salmonpy.direct-state/1',
            checkpoint_capability=CheckpointCapability('mock/1', ('save','restore'), (4,)),
            checkpoint=lambda: None, restore_candidate=lambda *a, **kw: NS(
                stage=object, discard=lambda: events.append('discard'),
                publish=lambda: events.append('publish')))
        r = NS(context=context, states=dict(zip(points, states)), failed=False,
               _adapters={p: object.__new__(_StepAdapter) for p in points})
        coupled = NS(response=r, field=field, step_index=0)
        zero = np.zeros((len(points) if states else 1, 3))
        data = dict(step=0, coupling_rows=list(points), response_A=zero, J=zero,
                    field_A=zero, field_E=zero,
                    states={str(p): dict(current=np.zeros(3)) for p in r.states})
        caps = cp._compatibility(world, coupled, restore=False, root_only=True)
        shards = {}
        if states:
            archive = cp._ElectronicGroup(root, r, donors)
            if not comm.rank:
                digest = json.loads((root/'complete.json').read_bytes())['files'][archive.path.name]
                if sha256(archive.path.read_bytes()).hexdigest() != digest:
                    raise RuntimeError('group checksum')
            for owner in donors:
                archive.copy_members(scratch, owner, r.states)
            shards = {p: [archive.member(p, owner) for owner in donors] for p in r.states}

        stage = NativeRestoreCandidate.stage
        publish = NativeRestoreCandidate.publish
        discard = NativeRestoreCandidate.discard

        def observe(candidate):
            events.append(('attempt', states.index(candidate.owner)))
            result = stage(candidate)
            events.append(('stage', states.index(candidate.owner)))
            return result

        def release(candidate):
            discard(candidate)
            if not candidate.finished:
                raise RuntimeError('unfinished discard')
            events.append(('discard', states.index(candidate.owner)))

        def record(candidate):
            events.append(('publish', states.index(candidate.owner)))
            return publish(candidate)

        for failing in (*groups[1:], None):
            fault = failing is not None
            events.clear()
            selected = {p: names.copy() for p, names in shards.items()}
            if fault and rank == failing.ranks[3]:
                selected[failing.point_ids[-1]][-1] = 'missing-point.bin'
            with patch.object(NativeRestoreCandidate, 'stage', observe), patch.object(
                    NativeRestoreCandidate, 'publish', record), patch.object(
                    NativeRestoreCandidate, 'discard', release):
                try:
                    cp._restore_protected(world, coupled, root, data, caps, None,
                        electronic_shards=selected, electronic_root=scratch,
                        electronic_source_layouts={p: (1, peers, 1, 1, 1) for p in selected})
                except AtomicRestoreError as exc:
                    if not fault or exc.cleanup_errors or not exc.original_preserved:
                        raise
                    rejected = True
                else:
                    rejected = False
            if world.allgather(rejected) != [fault]*16:
                raise RuntimeError('publication vote')
            if states:
                attempted = min(len(states), len(failing.point_ids)) if fault else len(states)
                expected = []
                for i in range(attempted):
                    expected.append(('attempt', i))
                    if not (fault and context.group.name == failing.name and i == attempted-1):
                        expected.append(('stage', i))
                if fault:
                    expected.extend(('discard', i) for i in reversed(range(attempted)))
                else:
                    expected.extend(('publish', i) for i in range(attempted))
            else:
                expected = ['discard' if fault else 'publish']
            if events != expected or r.failed:
                raise RuntimeError((rank, events))
            for p, state in enumerate(states):
                if state._restore_candidate is not None or state.failed or state.steps:
                    raise RuntimeError('candidate retained or owner invalid')
                snap = read(state)
                observed = tuple(sha256(x.tobytes()).digest() for x in snap[1:])
                if observed != baseline[p if fault else p-1]:
                    raise RuntimeError('incorrect state after vote')
                if not fault:
                    # Reassemble receiver columns and compare against every saved
                    # donor range, including packed offsets, rows and metric bits.
                    w = np.concatenate(comm.allgather(snap[2]), axis=1)
                    for i, name in enumerate(shards[points[p]]):
                        lo, hi = i*args.no//peers, (i+1)*args.no//peers
                        inspect_shard((scratch/name).read_bytes(), i, lo+1, w[:, lo:hi], snap[3], peers)
            world.Barrier()
            if not rank:
                print('PASS transfer', args.mode, args.no, layout, failing.name if fault else 'installed', flush=True)

    scratch = None
    with ParallelContext.create(world, plan) as context:
        if rank < 4:
            exercise()
        else:
            with TemporaryDirectory(dir=args.root, prefix=f'unpacked-{rank}-') as directory:
                scratch = Path(directory)
                runner(args, context.solver_comm, exercise)


if __name__ == '__main__':
    main()

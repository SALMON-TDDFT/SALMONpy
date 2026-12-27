"""Synthetic transport audit invoked by check_gamma_multi_mpi.py session.

The transport counter advances independently of the frozen step-zero native
payload. These fixtures are for inspection only, never for restarting a run.
"""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from mpi4py import MPI
from check_gamma_native_mpi import inspect_shard
from check_gamma_pack_mpi import inventory
from salmonpy import _coupled_checkpoint as cp
from salmonpy.checkpointing import CheckpointCapability
from salmonpy.errors import RuntimeFailure


class SessionAudit:
    """Retain real point-to-point requests until each test boundary."""

    def __init__(self, args, response, groups):
        self.root = args.root
        self.r = response
        response._point_metadata = None
        self.groups = groups
        self.world = response.context._error_comm
        self.pending = []
        self.posts = 0
        response.context._error_comm = self

    def __getattr__(self, name):
        return getattr(self.world, name)

    def Isend(self, *args, **kwargs):
        req = self.world.Isend(*args, **kwargs)
        self.pending.append(req)
        return req

    def Irecv(self, *args, **kwargs):
        req = self.world.Irecv(*args, **kwargs)
        self.pending.append(req)
        return req

    def attach(self, states, read, baseline, coupled=None):
        r = self.r
        self.read, self.baseline = read, baseline
        if coupled is None:
            r.states = dict(zip(r.context.group.point_ids, states))
        self.drained()  # Exclude route setup from A/J counts.
        self.local = np.empty((len(states), 3))
        self.resumed = coupled is not None
        if self.resumed:
            self.coupled = coupled
            if coupled.field is not None:
                # Route setup compacted A after the dense step-zero restore.
                # The scheduler's field history must follow the same owner map.
                if r._owned_rows is not None:
                    coupled._initial_E = coupled._initial_E[r._owned_rows]
                coupled.field.checkpoint = self.field_write
            return
        field = None
        if states:
            r._local_rows = np.asarray(r._local_rows)
        else:
            field = NS(checkpoint_protocol='salmonpy.direct-state/1',
                       checkpoint_capability=CheckpointCapability('mock/1', ('save',), (4,)),
                       checkpoint=self.field_write, A=np.zeros(3), E=np.zeros(3), current=np.zeros(3))
        self.coupled = NS(response=r, field=field, step_index=0)

    def field_write(self, path, *, restore):
        if restore:
            raise RuntimeError('unexpected restore')
        with Path(path).open('xb') as out:
            out.write(self.coupled.J.tobytes())

    def drained(self, *, transport=False):
        r = self.r
        if any(req != MPI.REQUEST_NULL for req in self.pending) or getattr(r, '_inflight_current_sum', None) is not None:
            raise RuntimeError('uncompleted A/J request')
        if transport:
            self.posts += len(self.pending)
        self.pending.clear()
        self.world.Barrier()
        for comm in (self.world, r.context.solver_comm, r.context.leaders):
            if comm and comm.Iprobe():
                raise RuntimeError('unexpected pending message')
        self.world.Barrier()

    def snapshot(self):
        snaps = [self.read(state) for state in self.r.states.values()]
        for snap, expected in zip(snaps, self.baseline):
            if tuple(sha256(x.tobytes()).digest() for x in snap[1:]) != expected:
                raise RuntimeError('ACE changed at save boundary')
        return snaps

    def after_step(self, j):
        r = self.r
        step = r.step_index
        comm = r.context.solver_comm
        # Preserve uninterrupted stretches of transport between save boundaries.
        if step not in (3, 4, 7, 8):
            return
        self.drained(transport=True)
        if r.states:
            # Leader reduction: only its projected current is the group result.
            comm.Bcast(self.local, root=0)
            j = self.local
        self.coupled.J = j
        before = r._A.tobytes(), j.tobytes()
        snapshots = self.snapshot()
        prefix = 'resumed' if self.resumed else 'session'
        out = self.root/f'{prefix}-step-{step}'
        signature = dict(synthetic_transport_step=step, native_step=0)
        failure = step == 8 and not self.resumed
        if failure:
            self.fail_save(out, signature)
        else:
            cp.checkpoint(self.world, self.coupled, out, signature)
            self.verify(out, snapshots, signature)
        if r.failed != failure or r.step_index != step or before != (r._A.tobytes(), self.coupled.J.tobytes()):
            raise RuntimeError('checkpoint changed A/J')
        self.snapshot()
        self.drained()
        if step == 8:
            posts = self.world.allreduce(self.posts)
            if r.execution_mode == 'performance' and not posts:
                raise RuntimeError('no asynchronous A/J requests observed')
            if not self.world.rank:
                print('PASS resumed' if self.resumed else 'PASS save failure, 16 rejections',
                      'completed requests', posts, flush=True)

    def verify(self, out, snapshots, signature):
        r = self.r
        rank = self.world.rank
        if not rank:
            self.previous = out, inventory(out)
            manifest = json.loads((out/'complete.json').read_bytes())
            files = manifest['files']
            if manifest['signature'] != signature or any(self.previous[1][n] != h for n, h in files.items()):
                raise RuntimeError('manifest mismatch')
            if {n for n in files if n.endswith('.group')} != {cp._group_file(g.ranks[0]) for g in self.groups[1:]}:
                raise RuntimeError('missing group')
        record = json.loads((out/f'rank-{rank}.json').read_bytes())
        for key, value in [('response_A', r._A), ('J', self.coupled.J)]:
            saved = np.asarray(record[key], dtype=float)
            if r._owned_rows is not None and 'coupling_rows' not in record:
                saved = saved[r._owned_rows]
            if saved.tobytes() != value.tobytes():
                raise RuntimeError('checkpoint vector mismatch')
        if r.states:
            group = r.context.group
            ordinal = r.context.solver_comm.rank
            with (out/cp._group_file(group.ranks[0])).open('rb') as stream:
                for i, (first, _, w, metric, _) in enumerate(snapshots):
                    slot = len(snapshots)*ordinal+i
                    start, size, digest = cp.read_record_range(stream, slot, len(snapshots)*len(group.ranks), rank)
                    stream.seek(start)
                    raw = stream.read(size)
                    key = f'worker-{rank}-point-{group.point_ids[i]}.bin'.encode()
                    if len(raw) != size or sha256(key+raw).digest() != digest:
                        raise RuntimeError('member SHA256 mismatch')
                    inspect_shard(raw, ordinal, first, w, metric, len(group.ranks))
                    if self.resumed:
                        # Physical offsets can differ when writers reserve in a different order.
                        path = self.root/'republished'/cp._group_file(group.ranks[0])
                        with path.open('rb') as prior:
                            pos, length, checksum = cp.read_record_range(
                                prior, slot, len(snapshots)*len(group.ranks), rank)
                            prior.seek(pos)
                            if length != size or checksum != digest or prior.read(length) != raw:
                                raise RuntimeError(f're-saved electronic member changed: {key!r}')
        elif (out/f'field-{rank}.bin').read_bytes() != self.coupled.J.tobytes():
            raise RuntimeError('field J mismatch')
        if not rank:
            print('PASS session checkpoint', r.step_index, flush=True)

    def fail_save(self, out, signature):
        original = cp._ElectronicGroup.write_member

        def fail(pack, point, owner, payload):
            original(pack, point, owner, payload)
            if owner == 12 and point == 4:
                raise OSError('synthetic final member failure')

        with patch.object(cp._ElectronicGroup, 'write_member', fail):
            try:
                cp.checkpoint(self.world, self.coupled, out, signature)
            except RuntimeFailure as exc:
                error = str(exc)
            else:
                error = ''
        votes = self.world.allgather((error, self.r.failed))
        if not all(e and failed for e, failed in votes) or not any('synthetic final member failure' in e for e, _ in votes):
            raise RuntimeError(votes)
        if not self.world.rank:
            good, saved = self.previous
            if (out/'complete.json').exists() or inventory(good) != saved:
                raise RuntimeError('failed checkpoint exposed or prior save modified')

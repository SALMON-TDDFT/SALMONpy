"""mpirun -np 16 python -m mpi4py tools/check_checkpoint_publication_mpi.py NEW_DIR.

Only the manifest phase is metered. Receive counts are MPI.BYTE payloads,
excluding MPI protocol overhead and implementation-specific collective traffic.
"""
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

from mpi4py import MPI
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _coupled_checkpoint as cp
from salmonpy._checkpoint_frames import CheckpointHistory
from salmonpy.checkpointing import CheckpointCapability, CheckpointSchedule
from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup
from salmonpy.errors import RuntimeFailure
from salmonpy.examples._field_history import _ScheduledSave, checkpoint_after_step

world = MPI.COMM_WORLD
rank = world.rank
fields = tuple(range(4))
# Single-rank material groups avoid nondeterministic reservation order.
plan = ParallelPlan((SolverGroup('field', fields, role='field'), *(
    SolverGroup(f'material-{i}', (4+i,), point_ids=(i,)) for i in range(12))))
faults = {'gap': 'noncontiguous checkpoint extent',
          'overlap': 'noncontiguous checkpoint extent',
          'missing': 'checkpoint member stamp count differs',
          'truncated': 'invalid checkpoint stamp block',
          'corrupt': 'corrupt checkpoint stamp block',
          'reject': 'synthetic relay failure'}


class Trace:
    def __init__(self, fault):
        self.fault = fault
        self.injected = 0
        self.sent = []
        self.received = []
        self.collectives = []

    def publish(self, comm, root, names, completion, transport, **kwargs):
        self.transport = transport
        self.rank, self.size = comm.rank, comm.size
        cp_publish(self, root, names, completion, self, **kwargs)

    def Exscan(self, send, recv):
        self.collectives.append(('Exscan', send.nbytes))
        world.Exscan(send, recv)

    def bcast(self, value, root):
        result = world.bcast(value, root=root)
        self.collectives.append(('bcast', len(MPI.pickle.dumps(result))))
        return result

    def send(self, packet, dest, tag):
        # Rank 7 relays the middle subtree (writers 7, 9, 11). Keep the
        # message envelope intact so all dependent receives can drain.
        if rank == 9 and dest == 7 and tag == 27118 and self.fault == 'truncated':
            # Writer 11 still has to be received by the same relay.
            assert isinstance(packet[3], bytes)
            packet = (*packet[:3], packet[3][:-1])
            self.injected += 1
        if rank == 7 and dest == 0 and self.fault:
            if tag == 27116 and self.fault in ('gap', 'overlap'):
                error, lo, hi, left, right = packet
                assert (error, lo, hi) == (None, 6, 11)
                packet = error, lo, hi, left + (1 if self.fault == 'gap' else -1), right
                self.injected += 1
            if tag == 27118 and self.fault in ('missing', 'reject', 'corrupt'):
                error, count, frames, stamps = packet
                assert not error and isinstance(stamps, bytes)
                if self.fault == 'missing':
                    decoded = cp._unpack_verification(stamps, count)
                    decoded.pop('rank-11.json')
                    packet = error, count, frames, cp._pack_verification(decoded)
                elif self.fault == 'corrupt':
                    packet = error, count, frames, stamps[:-1]+bytes([stamps[-1] ^ 1])
                else:
                    packet = faults['reject'], 0, 0
                self.injected += 1
        self.sent.append((rank, dest, tag, len(MPI.pickle.dumps(packet))))
        self.transport.send(packet, dest=dest, tag=tag)

    def recv(self, source, tag):
        status = MPI.Status()
        packet = self.transport.recv(source=source, tag=tag, status=status)
        self.received.append((status.Get_source(), rank, status.Get_tag(), status.Get_count(MPI.BYTE)))
        return packet


cp_publish = cp._write_rank_blocks


def metrics(logs, writers, branches, fault):
    sent = [item for s, _, _, _ in logs for item in s]
    assert Counter(sent) == Counter(item for _, r, _, _ in logs for item in r)
    assert sum(i for _, _, _, i in logs) == int(bool(fault))
    assert all(c == [('Exscan', 8), ('bcast', len(MPI.pickle.dumps(None)))] for _, _, c, _ in logs)
    counts = Counter(t for _, _, t, _ in sent)
    assert counts == Counter({27115: 16-writers, 27116: writers, 27117: writers,
                              27118: 0 if fault in ('gap', 'overlap') else writers}), counts
    outgoing = [(s, d, t, n) for s, d, t, n in sent if s == 0]
    incoming = [(s, d, t, n) for s, d, t, n in sent if d == 0]
    assert len(outgoing) == branches+1
    assert len(incoming) == branches*(1 if fault in ('gap', 'overlap') else 2)
    return dict(verification_bytes=sum(n for _, _, tag, n in sent if tag == 27118),
                messages=len(sent), payload=sum(n for _, _, _, n in sent),
                root_recv=len(incoming), root_recv_bytes=sum(item[3] for item in incoming),
                root_send=len(outgoing), root_send_bytes=sum(item[3] for item in outgoing),
                collectives=logs[0][2])


def snapshot(path):
    return {p.name: (p.stat().st_ino, sha256(p.read_bytes()).hexdigest()) for p in path.iterdir()}


def run(folder, label, group, width, fault=None):
    if not rank:
        folder.mkdir()
    world.Barrier()
    context = ParallelContext.create(world, plan)

    def component(point):
        def payload():
            return f'{rank}/{point}/{step}|'.encode()*(128+rank)

        def write(path, *, restore):
            assert not restore
            with Path(path).open('xb') as stream:
                stream.write(payload())

        return NS(checkpoint_protocol='salmonpy.direct-state/1', _checkpoint_bytes=payload,
                  checkpoint_capability=CheckpointCapability('mock/1', ('save',), (len(context.group.ranks),)),
                  checkpoint=write, A=np.zeros(3), E=np.zeros(3), current=np.zeros(3))

    response = NS(context=context, failed=False, _A=np.zeros((1, 3)),
                  states={p: component(p) for p in context.group.point_ids})
    coupled = NS(response=response, field=component(None) if rank in fields else None,
                 J=np.zeros((1, 3)), step_index=0)
    with ExitStack() as stack:
        history = []
        if rank in fields:
            rows = response._owned_rows = np.arange(rank, 12, 4)
            response._direct_routes = NS(drives=[(4+i, np.array([j])) for j, i in enumerate(rows)])
            response._A = np.repeat(rows[:, None], 3, axis=1).astype(float)
            coupled.J = response._A + 10
            history = CheckpointHistory(folder)
            stack.callback(history.close)
        else:
            response._local_rows = np.array(context.group.point_ids)
        schedule = CheckpointSchedule(comm=world, interval_steps=1)
        writer = _ScheduledSave(world, coupled, folder, {'steps': 3}, history)
        # Identical synthetic run identity in isolated exclusive directories.
        if not rank:
            writer.run = '0123456789abcdef'*2
        stack.enter_context(patch.object(cp, '_WRITE_GROUP', group))
        stack.enter_context(patch.object(cp, '_PUBLICATION_WIDTH', width))
        if label == 'uncompressed':
            stack.enter_context(patch.object(cp, '_pack_verification', lambda stamps: stamps))
        for step in (1, 2):
            current = folder/f'checkpoint-{step:08d}'
            coupled.step_index = step
            if coupled.field:
                history.append(dict.fromkeys(history.clocks, float(step)) |
                               {key: response._A+step+i for i, key in enumerate(history.keys)})
            inject = fault if step == 2 else None
            trace = Trace(inject)
            reason = None
            with patch.object(cp, '_write_rank_blocks', trace.publish):
                try:
                    checkpoint_after_step(schedule, step, writer, retention=writer)
                except (RuntimeError, RuntimeFailure) as exc:
                    reason = str(exc)
            errors = world.allgather(reason)
            logs = world.gather((trace.sent, trace.received, trace.collectives, trace.injected), root=0)
            if inject:
                assert all(e and faults[inject] in e for e in errors), errors
            else:
                assert not any(errors), errors
            accepted = 1 if inject else step
            assert schedule.last_saved_step == accepted
            if not rank:
                writers = 16//group
                branches = writers if writers < width else (writers+width-1)//width
                stats = metrics(logs, writers, branches, inject)
                assert writer.latest.step == accepted and writer.retirement is None
                assert writer.last_cleanup_error is None and not (current/'complete.tmp').exists()
                if inject:
                    assert not (current/'complete.json').exists()
                    assert snapshot(previous) == before
                    print('PASS', inject, '16 rejections, prior generation unchanged', stats, flush=True)
                else:
                    assert list(folder.glob('checkpoint-*')) == [current]
                    manifest = (current/'complete.json').read_bytes()
                    assert sha256(manifest).digest() == writer.latest.manifest_sha256
                    before = snapshot(current)
                    assert json.loads(manifest)['files'] == {k: v[1] for k, v in before.items()
                                                             if k != 'complete.json'}
                    if label == 'default':
                        reference[step] = manifest
                    else:
                        assert reference[step] == manifest, (label, step)
                    if label == 'uncompressed':
                        baseline[step] = stats
                    if label == 'tree':
                        prev = baseline[step]
                        for key in ('messages', 'root_recv', 'root_send', 'collectives'):
                            assert stats[key] == prev[key]
                        for key in ('verification_bytes', 'payload', 'root_recv_bytes'):
                            assert stats[key] < prev[key]
                    if not fault:
                        print('PASS', label, step, sha256(manifest).hexdigest(), stats, flush=True)
                    previous = current
            world.Barrier()
    context.close()


if __name__ == '__main__':
    if not __debug__ or world.size != 16 or len(sys.argv) != 2:
        raise RuntimeError('requires 16 ranks and enabled assertions')
    root = Path(sys.argv[1]).resolve()
    if not rank:
        root.mkdir()
    world.Barrier()
    reference = {}
    baseline = {}
    defaults = cp._WRITE_GROUP, cp._PUBLICATION_WIDTH
    run(root/'default', 'default', *defaults)
    run(root/'flat', 'flat', 2, defaults[1])
    run(root/'uncompressed', 'uncompressed', 2, 3)
    run(root/'tree', 'tree', 2, 3)
    for fault in faults:
        run(root/fault, fault, 2, 3, fault)
    assert (cp._WRITE_GROUP, cp._PUBLICATION_WIDTH) == defaults

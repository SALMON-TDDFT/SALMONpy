"""Run with mpirun -np 16 python -B -m mpi4py tools/check_checkpoint_relay_mpi.py NEW_DIR [--second]."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

from mpi4py import MPI
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_checkpoint_history_mpi import (cf, frame, snapshot, columns, ParallelContext,
    ParallelPlan, SolverGroup, CheckpointCapability, CheckpointSchedule, RuntimeFailure,
    _ScheduledSave, checkpoint_after_step)

world = MPI.COMM_WORLD
rank = world.rank
fields = tuple(range(15))
points = 180


class Trace:
    def __init__(self, comm):
        self.comm = comm
        self.sent = []
        self.damage = False

    def __getattr__(self, name):
        return getattr(self.comm, name)

    def issend(self, packet, dest, tag):
        if tag in (cf._RELAY_TAG, cf._TAG):
            ids, t, data = packet if tag == cf._RELAY_TAG else packet[1]
            size = len(data) if isinstance(data, bytes) else data.nbytes
            size += 0 if ids is None else 8 if type(ids) is int else ids.nbytes
            self.sent.append((tag, dest, size, len(MPI.pickle.dumps(packet))))
            if self.damage and tag == cf._TAG and rank == 0 and dest == 1 and '--second' in sys.argv:
                # A valid message with a time index outside the append interval.
                packet = packet[0], (ids, t + 1, data)
            if self.damage and tag == cf._RELAY_TAG and rank == 1 and '--second' not in sys.argv:
                assert isinstance(data, bytes)
                packet = ids, t, data[:-1] + bytes([data[-1] ^ 1])
        return self.comm.issend(packet, dest=dest, tag=tag)


def values(rows, step):
    # Several sources compress, the others retain unique row values.
    return frame(np.where(rows % 15 < 9, rows % 15, rows), step)


def inspect(folder):
    hashes = snapshot(folder)
    for name, digest in json.loads((folder/'complete.json').read_bytes())['files'].items():
        assert hashes[name][1] == digest
    header = json.loads((folder/'frames.json').read_bytes())
    assert header['writers'] == list(range(12)) and header['columns'] == list(columns)
    assert header['segment_ends'] == [1, 2]
    for w in range(12):
        body = b''
        for step in (1, 2):
            f = values(np.arange(15*w, 15*w+15), step)
            body += np.stack([f[k] for k in columns], axis=1).astype('<f8').tobytes()
        assert (folder/f'frames-{w}.bin').read_bytes() == body, w
    return hashes


def run(root, context, relay):
    def component(point):
        def payload():
            return f'{rank}/{point}/{coupled.step_index}'.encode()

        def write(path, *, restore):
            assert not restore
            with Path(path).open('xb') as stream:
                stream.write(payload())

        return NS(checkpoint_protocol='salmonpy.direct-state/1', _checkpoint_bytes=payload,
                  checkpoint_capability=CheckpointCapability('mock/1', ('save',), (len(context.group.ranks),)),
                  checkpoint=write, A=np.zeros(3), E=np.zeros(3), current=np.zeros(3))

    response = NS(context=context, failed=False, _A=np.zeros((points, 3)),
                  states={p: component(p) for p in context.group.point_ids})
    coupled = NS(response=response, field=component(None) if rank in fields else None,
                 J=np.zeros((points, 3)), step_index=0)
    trace = Trace(context.solver_comm)
    with ExitStack() as stack:
        stack.enter_context(patch.object(context, 'solver_comm', trace))
        stack.enter_context(patch.object(cf, '_RELAY_SIZE', 3))
        stack.enter_context(patch.object(cf, '_TARGET', 1500))
        if not relay:
            stack.enter_context(patch.object(cf, '_relay_mask', return_value=0))
        history = []
        if rank in fields:
            rows = np.arange(rank, points, 15)
            if rank == 13:
                rows = np.r_[rows, np.arange(104, points, 15)]
            if rank == 14:
                rows = rows[:6]
            if rank >= 9:
                rows = rows[::-1]
            response._owned_rows = rows
            response._direct_routes = NS(drives=[(15, np.arange(len(rows)))])
            response._A = np.zeros((len(rows), 3))
            coupled.J = response._A.copy()
            history = cf.CheckpointHistory(root)
            stack.callback(history.close)
        else:
            response._local_rows = np.arange(points)
        schedule = CheckpointSchedule(comm=world, interval_steps=1)
        writer = _ScheduledSave(world, coupled, root, {'steps': 4}, history)
        for step in range(1, 4 if relay else 3):
            trace.sent.clear()
            trace.damage = step == 3
            coupled.step_index = step
            current = root/f'checkpoint-{step:08d}'
            if rank in fields:
                history.append(values(rows, step))
                prior = history.published
            try:
                checkpoint_after_step(schedule, step, writer, retention=writer)
            except (RuntimeError, RuntimeFailure) as exc:
                if step != 3:
                    raise
                errors = world.allgather(str(exc))
                reason = 'invalid contiguous checkpoint relay range' if '--second' in sys.argv else 'damaged representative'
                assert all(errors) and any(reason in e for e in errors), errors[0]
                assert schedule.last_saved_step == 2
                if rank in fields:
                    assert history.published is prior
                if not rank:
                    assert writer.latest.step == 2 and writer.retirement is None
                    assert not (current/'complete.json').exists()
                    assert snapshot(previous) == before
                    print('PASS', reason, 'rejected on 16 ranks, preceding generation unchanged')
                break
            assert step < 3
            if not rank:
                assert writer.last_cleanup_error is None
            if step == 2:
                reports = world.gather(trace.sent, root=0)
                if not rank:
                    previous = current
                    before = inspect(current)
                    packets = [p for report in reports for p in report]
                    leaders = {d for tag, d, _, _ in packets if tag == cf._RELAY_TAG}
                    assert leaders == ({0, 1, 2} if relay else set())
                    traffic = sum(n for _, _, n, _ in packets)
                    loads = Counter(d for _, d, _, _ in packets)
                    received = Counter()
                    for _, d, _, serialized in packets:
                        received[d] += serialized
                    print('serialized total and peak bytes', sum(received.values()), max(received.values()))
                    metrics = len(packets), traffic, max(loads.values())
                    print('relay', relay, 'leaders', sorted(leaders), 'packets bytes peak', metrics, flush=True)
                world.Barrier()
    if not rank:
        return metrics, {k: v[1] for k, v in before.items() if k.startswith('frames')}


if __name__ == '__main__':
    if not __debug__ or world.size != 16:
        raise RuntimeError('requires 16 ranks and enabled assertions')
    root = Path(sys.argv[1]).resolve()
    if not rank:
        root.mkdir()
        (root/'direct').mkdir()
        (root/'relay').mkdir()
    world.Barrier()
    plan = ParallelPlan((SolverGroup('field', fields, role='field'),
                         SolverGroup('material', (15,), point_ids=tuple(range(points)))))
    context = ParallelContext.create(world, plan)
    a = run(root/'direct', context, False)
    b = run(root/'relay', context, True)
    if not rank:
        assert a[1] == b[1] and b[0][2] <= a[0][2]
        assert b[0][0] < a[0][0] and 8*b[0][1] <= 9*a[0][1]
        print('PASS bitwise frame comparison')
    context.close()

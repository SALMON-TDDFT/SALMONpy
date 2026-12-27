"""mpirun -np 16 python -m mpi4py tools/check_checkpoint_history_mpi.py NEW_DIR [--no-clone]."""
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
from salmonpy import _checkpoint_frames as cf
from salmonpy.checkpointing import CheckpointCapability, CheckpointSchedule
from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup
from salmonpy.errors import RuntimeFailure
from salmonpy.examples._field_history import _ScheduledSave, checkpoint_after_step

no_clone = '--no-clone' in sys.argv
world = MPI.COMM_WORLD
rank = world.rank
points = 1218
fields = tuple(range(4))
columns = ('A_over_c', 'E_at_points', 'J_previous', 'J_charge')
width = 96
start = 1147


class History(cf.CheckpointHistory):
    def __getitem__(self, index):
        self.reads.append(index)
        return super().__getitem__(index)


def frame(rows, t):
    result = dict(field_time=float(t), electronic_local_time=float(t),
                  electronic_field_clock=float(t), E_time=float(t))
    for i, key in enumerate(columns):
        values = ((rows[:, None]*2048 + t)*16 + i*3 + np.arange(3)).astype('<f8') / 10
        values[:, 1] *= -1
        if i == 2:
            values[rows == 0, 2] = -0.0
        result[key] = values
    return result


def snapshot(folder):
    hashes = {}
    for path in folder.iterdir():
        digest = sha256()
        with path.open('rb') as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
        hashes[path.name] = (path.stat().st_ino, digest.hexdigest())
    return hashes


def inspect(folder, step):
    hashes = snapshot(folder)
    for name, digest in json.loads((folder/'complete.json').read_bytes())['files'].items():
        assert hashes[name][1] == digest
    header = json.loads((folder/'frames.json').read_bytes())
    assert header['steps'] == step and header['points'] == points
    assert header['columns'] == list(columns) and header['writers'] == [0, 1]
    assert header.get('segment_ends', [step]) == list(range(start, step+1))
    assert header['schema'] == (cf._COMPACT if step == start else cf._SEALED if no_clone else cf._PARTITIONED)
    assert header['frames'] == dict.fromkeys(cf.CheckpointHistory.clocks, ['scaled', 1, 1.0])
    # Decode raw parts independently of the production frame reader.
    for owner in (0, 1):
        body = (folder/f'frames-{owner}.bin').read_bytes()
        if step > start:
            assert header['part_bytes'] == 64 << 20
            assert len(body) == (609*start*width if no_clone else 64 << 20)
            body += (folder/f'frames-{owner}-part-1.bin').read_bytes()
        assert len(body) == 609*width*step
        offset = 0
        for end in header.get('segment_ends', [step]):
            times = np.arange(offset+1, end+1)
            for row in range(609*owner, 609*(owner+1)):
                expected = (row*32768 + times[:, None]*16 + np.arange(12)).astype('<f8') / 10
                expected[:, 1::3] *= -1
                if row == 0:
                    expected[:, 8] = -0.0
                pos = (609*offset + (row % 609)*len(times))*width
                assert body[pos:pos+expected.nbytes] == expected.tobytes(), (row, end)
            offset = end
    return hashes


def run(root, context):
    def component(point):
        def payload():
            return f'{rank}/{point}/{coupled.step_index}'.encode()

        def write(path, *, restore):
            assert not restore
            with Path(path).open('xb') as f:
                f.write(payload())

        return NS(checkpoint_protocol='salmonpy.direct-state/1', _checkpoint_bytes=payload,
                  checkpoint_capability=CheckpointCapability('mock/1', ('save',), (len(context.group.ranks),)),
                  checkpoint=write, A=np.zeros(3), E=np.zeros(3), current=np.zeros(3))

    response = NS(context=context, failed=False, _A=np.zeros((points, 3)),
                  states={p: component(p) for p in context.group.point_ids})
    coupled = NS(response=response, field=component(None) if rank in fields else None,
                 J=np.zeros((points, 3)), step_index=0)
    writes, clones, failures = [], [], []
    write_part, clone = cf._PartStream.write, cf._copy_private

    def append(stream, values):
        pos = stream.tell()
        size = write_part(stream, values)
        writes.append((pos, size))
        if rank == 1 and step == 1150 and len(writes) == 1:
            failures.append(rank)
            raise OSError('synthetic history append failure')
        return size

    def copy(source, destination, *, probe=False):
        ok = clone(source, destination, probe=probe)
        if probe:
            return ok
        clones.append((source.stat().st_size, ok))
        return ok

    with ExitStack() as stack:
        history = []
        if rank in fields:
            rows = response._owned_rows = np.arange(rank, points, 4)[::-1]
            response._direct_routes = NS(drives=[(4, np.arange(len(rows)))])
            response._A = np.zeros((len(rows), 3))
            coupled.J = response._A.copy()
            history = History(root)
            stack.callback(history.close)
            for t in range(1, start):
                history.append(frame(rows, t))
        else:
            response._local_rows = np.arange(points)
        if no_clone:
            # Skip only platform clone APIs, exercising the actual portable copy.
            stack.enter_context(patch.object(cf, 'sys', NS(platform='portable')))
        stack.enter_context(patch.object(cf._PartStream, 'write', append))
        stack.enter_context(patch.object(cf, '_copy_private', copy))
        schedule = CheckpointSchedule(comm=world, interval_steps=1)
        writer = _ScheduledSave(world, coupled, root, {'steps': 1151}, history)
        for step in range(start, 1151):
            current = root/f'checkpoint-{step:08d}'
            writes.clear()
            clones.clear()
            coupled.step_index = step
            if rank in fields:
                history.reads = []
                history.append(frame(rows, step))
                prior = history.published
            try:
                checkpoint_after_step(schedule, step, writer, retention=writer)
            except (RuntimeError, RuntimeFailure) as exc:
                if step != 1150:
                    raise
                errors = world.allgather(str(exc))
                assert all(errors) and any('synthetic history append failure' in e for e in errors), errors[0]
                assert world.allgather(failures) == [[], [1]] + [[]]*14
                assert schedule.last_saved_step == 1149
                if rank in fields:
                    assert history.published is prior
                if rank == 0:
                    assert writer.latest.step == 1149 and writer.retirement is None
                    assert not (current/'complete.json').exists()
                    assert snapshot(previous) == before
                    assert all(p.stat().st_nlink == 1 for p in previous.iterdir())
                    assert not any(p.samefile(previous/p.name) for p in current.glob('frames-*.bin')
                                   if (previous/p.name).exists())
                    print('PASS partial append rejected on 16 ranks, step 1149 unchanged')
                break
            assert step < 1150 and schedule.last_saved_step == step
            if rank in fields:
                assert history.reads == (list(range(start)) if step == start else [step-1])
            if rank < 2 and step > start:
                prefix = 609*(step-1)*width
                assert sorted(writes) == [(prefix+i*width, width) for i in range(609)]
                if no_clone:
                    assert clones == ([] if step == 1148 else [(609*width, False)]), clones
                    assert (current/f'frames-{rank}.bin').stat().st_ino == original
                else:
                    assert sum(n for n, ok in clones if ok) == prefix, clones
            else:
                assert not writes and not clones
            if rank < 2 and step == start:
                original = (current/f'frames-{rank}.bin').stat().st_ino
            if rank == 0:
                assert writer.last_cleanup_error is None
                assert list(root.glob('checkpoint-*')) == [current]
                before = inspect(current, step)
                previous = current
                assert all(p.stat().st_nlink == 1 for p in current.iterdir())
                if step > start:
                    # Read only frame bytes, with no solver or restoration.
                    selection = np.array([1217, 609, 0, 608])
                    samples = cf.read_frames(current, json.loads((current/'frames.json').read_bytes()),
                                             points, step, selection, fields)
                    for t in (1, start, step):
                        reference = frame(selection, t)
                        for key in columns:
                            assert samples[t-1][key].tobytes() == reference[key].tobytes()
                print('PASS', step, 'writers 2, bitwise order and SHA256, history bytes',
                      'copied' if no_clone else 'cloned', 2*sum(n for n, _ in clones), 'written',
                      points*width*(step if step == start else 1), flush=True)
            world.Barrier()


if __name__ == '__main__':
    if not __debug__ or world.size != 16:
        raise RuntimeError('requires 16 ranks and enabled assertions')
    root = Path(sys.argv[1]).resolve()
    if rank == 0:
        root.mkdir()
    world.Barrier()
    assert [cf._fresh_writer_count(points, 4, n, 4) for n in (1147, 1148)] == [2, 3]
    plan = ParallelPlan((SolverGroup('field', fields, role='field'),
                         SolverGroup('material', tuple(range(4, 16)), point_ids=tuple(range(points)))))
    # On assertion failure let python -m mpi4py abort before collective close.
    context = ParallelContext.create(world, plan)
    run(root, context)
    context.close()

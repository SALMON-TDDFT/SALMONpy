"""Run with mpirun -np 16 python -m mpi4py tools/check_checkpoint_output_mpi.py NEW_DIR.

Pass --same-tick to corrupt shared packs before and after the publisher hashes them.
Pass --field-cuts for adaptive field packs, distributed verification and fault copies.
Compare --field-cuts (one electronic pack) with --equal-2, --bytes-2,
--bytes-3 and --bytes-4 in separate new directories. Byte-based runs
scale the electronic threshold and extra file budget for this fixture.
For three material groups use --budget-base, --budget-order-{1,2},
--budget-largest-{1,2} (one split per selected group), --budget-auto-2
or --budget-moving-2 (production allocation with scaled limits).
Pass --capacity to cross the production 1 GiB electronic split threshold.
The large records have distinct prefixes followed by sparse zero tails.
"""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

from mpi4py import MPI
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _coupled_checkpoint as cp, _checkpoint_inventory as inventory
from salmonpy._checkpoint_frames import CheckpointHistory
from salmonpy._checkpoint_inventory import _RECORD, read_rank_record
from salmonpy.checkpointing import CheckpointCapability, CheckpointSchedule
from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup
from salmonpy.examples._field_history import _ScheduledSave, checkpoint_after_step
from salmonpy.errors import RuntimeFailure

world = MPI.COMM_WORLD
rank = world.rank
points = (10, 12, 14, 16)
fields = tuple(range(4))
workers = tuple(range(4, 16))
mode = sys.argv[2] if len(sys.argv) == 3 else None
multi = mode in ('--budget-base', '--budget-order-1', '--budget-order-2',
                 '--budget-largest-1', '--budget-largest-2', '--budget-auto-2', '--budget-moving-2')
groups = ((workers[:3], points[:1]), (workers[3:9], points[1:2]),
          (workers[9:], points[2:])) if multi else ((workers, points),)
group_points = {r: pts for ranks, pts in groups for r in ranks}
plan = ParallelPlan((SolverGroup('field', fields, role='field'),
                     *(SolverGroup(f'material{i}' if multi else 'material', ranks, point_ids=pts)
                       for i, (ranks, pts) in enumerate(groups))))
budgets = {'--bytes-2': 1, '--bytes-3': 2, '--bytes-4': 3}
adaptive_field = multi or mode in ('--field-cuts', '--equal-2') or mode in budgets


def partitions(step, capacity):
    if multi:
        # Expected boundaries for groups of 3, 6 and 3 equal-size writers.
        cuts = {'--budget-order-1': (1,), '--budget-order-2': (1, 6),
                '--budget-largest-1': (6,), '--budget-largest-2': (6, 10),
                '--budget-auto-2': (5, 7),
                '--budget-moving-2': (5, 7) if step == 2 else (1, 2)}
        edges = (0, 3, 9, 12)
        if step > 1:
            edges = sorted((*edges, *cuts.get(mode, ())))
        return tuple(workers[i:j] for i, j in zip(edges, edges[1:]))
    if step > 1 and (mode in budgets or mode == '--equal-2'):
        # Independent oracle for the small synthetic group. The production
        # planner reads slot lengths from the last accepted generation.
        from itertools import combinations
        weights = [sum(len(data(r, p, step-1)) + _RECORD.size for p in points) for r in workers]

        def peak(cuts):
            return max(sum(weights[i:j]) for i, j in zip((0, *cuts), (*cuts, len(workers))))

        cuts = ((6,) if mode == '--equal-2' else
                min(combinations(range(1, len(workers)), budgets[mode]), key=peak))
        return tuple(workers[i:j] for i, j in zip((0, *cuts), (*cuts, len(workers))))
    # A large generation selects the next layout. Four heavy writers
    # produce 576 MiB, eight lighter writers produce 512 MiB.
    return (workers[:4], workers[4:]) if capacity and step in (2, 3, 5) else (workers,)


def data(owner, point, step, capacity=False):
    if adaptive_field and point is None:
        heavy = 0 if step == 1 else 3
        return bytes([owner+step]) * (65536 if owner == heavy else 8192)
    if multi:
        kib = 80 if owner < 7 else 180 if owner < 13 else 70
        if mode == '--budget-moving-2' and step >= 2:
            kib = 400 if owner < 7 else 50 if owner < 13 else 70
        return bytes([owner, point, step, 1]) * (kib << 8)
    if capacity and point is not None and step in (1, 2, 4):
        return f'{owner}/{point}/{step}|'.encode().ljust((36 if owner < 8 else 16) << 20, b'\0')
    return f'{owner}/{point}/{step}|'.encode() * (512 + owner * 231 + (point or 0))


def checksum(path):
    with path.open('rb') as stream:
        digest = sha256()
        while block := stream.read(1 << 20):
            digest.update(block)
        return digest.hexdigest()


def snapshot(root):
    return {p.name: (p.stat().st_ino, checksum(p))
            for p in root.iterdir()}


def inspect_generation(root, packed, step, capacity):
    saved = snapshot(root)
    files = json.loads((root/'complete.json').read_bytes())['files']
    for name, digest in files.items():
        assert saved[name][1] == digest, name
    packs = [(cp._group_file(part[0]), part, group_points[part[0]]) for part in partitions(step, capacity)]
    assert {n for n in files if n.endswith('.group')} == {n for n, _, _ in packs}
    if packed:
        if adaptive_field:
            cut = {1: 2, 2: 1, 3: 3}[step]
            rows = json.loads((root/'complete.json').read_bytes())['pack_ranges']['field']
            assert rows == [[0, cut, 0], [cut, 4, cut]], rows
            assert sum(name.startswith('field-') and name.endswith('.pack') for name in files) == 2
            for part in (fields[:cut], fields[cut:]):
                packs.append((cp._field_pack_name(part[0]), part, (None,)))
            print('PASS field cuts', step, rows, flush=True)
        else:
            packs.append((cp._field_pack_name(0), fields, (None,)))
        for owner in range(16):
            json.loads(read_rank_record(root, owner))
    else:
        for owner in fields:
            assert (root/f'field-{owner}.bin').read_bytes() == data(owner, None, step)
    for name, owners, members in packs:
        assert name in files
        slots = len(owners)*len(members)
        spans = []
        with (root/name).open('rb') as stream:
            for owner in owners:
                for point in members:
                    start, n, digest = cp.read_record_range(stream, len(spans), slots, owner)
                    stream.seek(start)
                    raw = stream.read(n)
                    key = f'field-{owner}.bin' if point is None else f'worker-{owner}-point-{point}.bin'
                    assert raw == data(owner, point, step, capacity)
                    assert sha256(key.encode()+raw).digest() == digest
                    spans.append((start, start+n))
        end = slots*_RECORD.size
        for start, stop in sorted(spans):
            assert start == end
            end = stop
        assert end == (root/name).stat().st_size
    return saved


def verify_generation(root, step, fault=None):
    """Verify the published bytes without invoking any state loader."""
    spans, hashes = [], []
    load, hash_file = cp.load_ranges, cp._hash_checkpoint_file

    def observe(stream, ranges, stamp):
        spans.extend(ranges)
        return load(stream, ranges, stamp)

    def record(path, planned=None):
        digest, length = hash_file(path, planned)
        hashes.append((path.name, length, digest))
        return digest, length

    token = summary = expected = error = failure = None
    with patch.object(cp, 'load_ranges', observe), patch.object(cp, '_hash_checkpoint_file', record):
        try:
            meta, token, shard, listing = cp._verification_manifest(world, root, False)
            expected = meta['_directory_summary']
            report = cp._verify_shard(root, shard, rank, listing)
            summary = cp.inventory_summary(name for name, _ in shard)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
    try:
        cp._agree_checkpoint(world, world, error, token, summary=summary, expected=expected)
    except ValueError as exc:
        failure = str(exc)
    outcomes = world.allgather(failure)
    assert len(set(outcomes)) == 1, outcomes
    if fault:
        assert failure and all(part in failure for part in fault), outcomes
        if not rank:
            print('PASS 16 rejections', failure, flush=True)
        return
    assert failure is None, failure
    assert meta['step'] == step and report['files_checked'] == len(hashes)
    assert report['bytes_checked'] == sum(n for _, n, _ in hashes)
    observations = world.gather((token, spans, meta['files'], hashes), root=0)
    if rank:
        return
    raw = (root/'complete.json').read_bytes()
    manifest = json.loads(raw)
    files = manifest['files']
    rows = manifest['pack_ranges']['field']
    assert inventory.rank_pack(0) in files
    offset = len(inventory.BLOCK_PREFIX)
    seen, loads = set(), []
    for owner, (digest, ranges, names, records) in enumerate(observations):
        assert digest == sha256(raw).hexdigest()
        (source, start, length, block_hash), = ranges
        assert source == owner and start == offset
        offset += length
        assert sha256(raw[start:offset]).digest() == block_hash
        logical = [cp._field_pack_name(r) for _, _, r in rows if r == owner]
        if any(owner == part[0] for part in partitions(step, False)):
            logical.append(cp._group_file(owner))
        assert names == logical, (owner, names, logical)
        for name, n, sha in records:
            assert name not in seen and sha == files[name] == checksum(root/name)
            assert n == (root/name).stat().st_size
            seen.add(name)
        loads.append(sum(n for _, n, _ in records))
    assert raw[offset:].startswith(b'},\n'+inventory.RANGE_PREFIX)
    assert seen == set(files) == {p.name for p in root.iterdir()} - {'complete.json'}
    parts = partitions(step, False)
    sizes = [(root/cp._group_file(part[0])).stat().st_size for part in parts]
    assert sum(sizes) == sum(len(data(r, p, step)) + _RECORD.size for r in workers for p in group_points[r])
    assert max(loads) >= max(sizes)
    print('PASS electronic layout', step, 'widths', list(map(len, parts)), 'bytes', sizes, flush=True)
    print('PASS distributed read', step, 'payload_B', sum(loads), 'peak_B', max(loads),
          'rank', loads.index(max(loads)), 'peak/mean', round(max(loads)*world.size/sum(loads), 3),
          'largest_B', max((root/k).stat().st_size for k in files), flush=True)


def verify_fault_copies(root, step):
    # No hard links. Omit missing members when constructing the new fixture.
    for kind, name in [('corrupt', cp._group_file(part[0])) for part in partitions(step, False)] + [
                       ('corrupt', cp._field_pack_name(3)),
                       ('corrupt', inventory.rank_pack(0)),
                       ('missing', cp._field_pack_name(0))]:
        reason = 'missing checkpoint pack' if kind == 'missing' else 'checksum mismatch'
        target = root.parent.parent/f'{kind}-{name}'
        if not rank:
            target.mkdir()
            for path in root.iterdir():
                if path.name == name and kind == 'missing':
                    continue
                raw = path.read_bytes()
                if path.name == name:
                    raw = raw[:-1] + bytes([raw[-1] ^ 1])
                with (target/path.name).open('xb') as stream:
                    stream.write(raw)
        world.Barrier()
        verify_generation(target, step, (reason, name))


def exercise(output, packed, context, peers, cleanup, *, capacity=False, same_tick=None):
    if rank == 0:
        output.mkdir()
    world.Barrier()
    first = output/'checkpoint-00000001'
    last = 5 if capacity else 4
    candidate = output/f'checkpoint-{last:08d}'
    tail = partitions(last, capacity)[-1]
    corrupt_path = candidate/cp._group_file(tail[0])
    group = context.group

    def component(point=None):
        def payload():
            return data(rank, point, coupled.step_index, capacity)

        def write(path, *, restore):
            assert not restore
            with Path(path).open('xb') as stream:
                stream.write(payload())

        return NS(checkpoint_protocol='salmonpy.direct-state/1', _checkpoint_bytes=payload,
                  checkpoint_capability=CheckpointCapability('mock/1', ('save',), (len(group.ranks),)),
                  checkpoint=write, A=np.zeros(3), E=np.zeros(3), current=np.zeros(3))

    response = NS(context=context, failed=False, _A=np.zeros((4, 3)),
                  states={p: component(p) for p in group.point_ids})
    coupled = NS(response=response, field=component() if rank in fields else None,
                 J=np.zeros((4, 3)), step_index=0)
    if rank in fields:
        response._owned_rows = np.array([rank])
        response._direct_routes = NS(drives=[(4, np.arange(1))])
        response._A = np.full((1, 3), float(rank))
        coupled.J = response._A + 10
    else:
        response._local_rows = np.array([points.index(p) for p in group.point_ids])
        response._A = np.zeros((len(group.point_ids), 3))
        coupled.J = np.zeros_like(response._A)

    reserve, verify, replace = cp.reserve_records, cp.check_local_records, Path.replace
    reservations, checks, faults = [], [], []

    @contextmanager
    def overlap(path, index, slots, owner, lengths):
        with reserve(path, index, slots, owner, lengths) as result:
            if path == first/cp._group_file(group.ranks[0]) and (not capacity or index % 4 == 0):
                assert owner == rank and len(lengths) == (1 if capacity else len(group_points[rank]))
                reservations.append(rank)
                # Test rendezvous after unlock, before any of the 12 bodies is written.
                if not multi:
                    peers.Barrier()
            yield result

    begin = cp._PayloadPack.begin_verification

    stamp = cp._payload_stamp
    frozen = {}
    original_checksum = cp._PayloadPack.checksum
    finish = cp._PayloadPack.finish_verification
    rereads = []

    def coarse(info):
        actual = stamp(info)
        return actual[:3] + frozen.get(actual[:2], actual[3:])

    def damage(pack):
        kind, late = same_tick
        if not isinstance(pack, kind) or pack.path.parent != candidate:
            return original_checksum(pack)
        if late:
            result = original_checksum(pack)
        with pack.path.open('r+b') as stream:
            start, _, _ = cp.read_record_range(stream, pack.slots-len(pack.points),
                                                pack.slots, pack.ranks[-1])
            stream.seek(start)
            value = stream.read(1)[0]
            stream.seek(start)
            assert stream.write(bytes([value ^ 1])) == 1
        assert coarse(pack.path.stat()) == pack.verification_stamp
        faults.append('checksum mismatch')
        return result if late else original_checksum(pack)

    def timed_finish(pack):
        start = MPI.Wtime()
        finish(pack)
        if pack.publication_digest is not None:
            rereads.append((rank, pack.path.name, pack.path.stat().st_size, MPI.Wtime()-start))

    def synchronized_begin(pack, owner):
        if same_tick:
            begin(pack, owner)
            if pack.path.parent == candidate:
                before = stamp(pack.path.stat())
                frozen[before[:2]] = before[3:]
                # Test only: the target peer must finish its read before damage.
                world.Barrier()
            return
        # All material ranks participate, including the unaffected pack.
        if not cleanup and packed and rank in workers and pack.path.parent == candidate:
            if rank == 15:
                assert pack.path == corrupt_path
                with pack.path.open('r+b') as stream:
                    start, _, _ = cp.read_record_range(stream, tail.index(rank)*len(group_points[rank]), pack.slots, owner)
                    stream.seek(start)
                    stream.write(b'!')
            peers.Barrier()
        return begin(pack, owner)

    def check(path, slots, owner, index, keys, **kwargs):
        keys = tuple(keys)
        if path.parent == first:
            checks.append((owner, len(keys)))
        try:
            return verify(path, slots, owner, index, keys, **kwargs)
        except ValueError as exc:
            if packed and rank == 15 and path == corrupt_path and 'checksum mismatch' in str(exc):
                faults.append('checksum mismatch')
            raise

    def publish(path, target):
        if not cleanup and not packed and path == candidate/'complete.tmp' and target == candidate/'complete.json':
            faults.append('synthetic rename failure')
            raise OSError(faults[-1])
        return replace(path, target)

    # Count live inodes at the first unlink, when both complete generations
    # and the private retirement directory coexist. Include unnamed history
    # files by descriptor identity, but exclude the test harness parent.
    def usage():
        named = {(st.st_dev, st.st_ino) for st in (p.stat() for p in output.rglob('*'))}
        return len(named | scratch)

    # Record actual full-file hash owners and keyed member verification
    # ranges. The leader may verify a peer's members in the same pass.
    verify_run = inventory._verify_run
    work = []

    def measure(stream, info, ranges, start, end, digest=None, originals=None, **kwargs):
        verify_run(stream, info, ranges, start, end, digest, originals, **kwargs)
        if str(stream.name).endswith('.group'):
            work.append((rank, Path(stream.name).name, info.st_size if digest is not None else 0,
                         [(key, size) for _, size, _, key in ranges if key is not None]))

    unlink = os.unlink
    peaks = []
    removed = []

    def observe_unlink(name, *, dir_fd=None):
        if dir_fd is not None and writer.retirement_path is not None:
            st = os.fstat(dir_fd)
            if (st.st_dev, st.st_ino) == previous_id:
                if not removed:
                    peaks.append(usage())
                    assert inspect_generation(current, packed, step, capacity)
                    assert snapshot(writer.retirement_path) == before
                if cleanup and step == 4 and removed:
                    raise OSError('synthetic partial retirement')
                unlink(name, dir_fd=dir_fd)
                removed.append(name)
                return
        unlink(name, dir_fd=dir_fd)

    with ExitStack() as stack:
        if same_tick:
            stack.enter_context(patch.object(cp, '_payload_stamp', coarse))
            stack.enter_context(patch.object(cp._PayloadPack, 'checksum', damage))
            stack.enter_context(patch.object(cp._PayloadPack, 'finish_verification', timed_finish))
        if capacity:
            stack.enter_context(patch.object(inventory, '_verify_run', measure))
        if packed:
            # Exercise large-world branches without changing production thresholds.
            for name in ('_field_pack_enabled', '_group_rank_records'):
                stack.enter_context(patch.object(cp, name, return_value=True))
        stack.enter_context(patch.object(cp._PayloadPack, 'begin_verification', synchronized_begin))
        stack.enter_context(patch.object(cp, 'reserve_records', overlap))
        stack.enter_context(patch.object(cp, 'check_local_records', check))
        stack.enter_context(patch.object(Path, 'replace', publish))
        schedule = CheckpointSchedule(comm=world, interval_steps=1)
        history = []
        if coupled.field:
            history = CheckpointHistory(output)
            stack.callback(history.close)
        identity = None
        if coupled.field:
            st = os.fstat(history._file.fileno())
            identity = (st.st_dev, st.st_ino)
        scratch = set(world.allgather(identity)) - {None}
        assert len(scratch) == len(fields)
        writer = _ScheduledSave(world, coupled, output, {'steps': last+1}, history)
        if rank == 0:
            writer.retirement_path = None
            stack.enter_context(patch.object(os, 'unlink', observe_unlink))
        for step in range(1, last+1):
            current = output/f'checkpoint-{step:08d}'
            removed.clear()
            work.clear()
            rereads.clear()
            coupled.step_index = step
            if coupled.field:
                history.append(dict(field_time=float(step), electronic_local_time=float(step),
                                    electronic_field_clock=float(step), E_time=float(step),
                                    A_over_c=response._A, E_at_points=response._A+1,
                                    J_charge=coupled.J+step, J_previous=coupled.J-1))
            try:
                checkpoint_after_step(schedule, step, writer, retention=writer)
            except (RuntimeError, RuntimeFailure) as exc:
                if step != last or cleanup:
                    raise
                errors = world.allgather(str(exc))
                injected = [s for batch in world.allgather(faults) for s in batch]
                assert len(injected) == 1 and all(errors) and any(injected[0] in e for e in errors)
                if same_tick:
                    assert all(injected[0] in e for e in errors), errors
                assert schedule.last_saved_step == last-1
                if rank == 0:
                    assert writer.latest.step == last-1 and writer.retirement is None
                    assert not (current/'complete.json').exists() and not removed
                    assert snapshot(previous) == before
                    assert usage() <= max(peaks)
                    print('PASS', output.name, injected[0], f'rejected by 16 ranks, step {last-1} unchanged, live {usage()}')
                if adaptive_field:
                    verify_fault_copies(output/f'checkpoint-{last-1:08d}', last-1)
                    verify_generation(output/f'checkpoint-{last-1:08d}', last-1)
                    if not rank:
                        assert snapshot(previous) == before
                break
            assert step < last or cleanup, 'published failed generation'
            assert schedule.last_saved_step == step
            assert reservations == ([rank] if rank in workers else [])
            expected = [(rank, 4)] if rank > 4 else ([(rank, 1)] if packed and 0 < rank < 4 else [])
            if multi and rank in workers:
                expected = [] if rank == group.ranks[0] else [(rank, len(group_points[rank]))]
            if adaptive_field and rank == 2:
                expected = []
            assert checks == expected, (rank, checks)
            if same_tick:
                passes = [item for batch in world.allgather(rereads) for item in batch]
                expected_sizes = [(r, name, (current/name).stat().st_size) for r, name in
                                  [(0, cp._field_pack_name(0)), (4, cp._group_file(4))]]
                assert sorted(item[:3] for item in passes) == expected_sizes, passes
                if rank == 0:
                    print('final passes (rank, file, bytes, seconds)', passes, flush=True)
            reports = world.gather(work, root=0) if capacity else None
            if rank == 0:
                if capacity:
                    runs = [item for batch in reports for item in batch]
                    # The publisher rereads shared packs after the distributed
                    # pass. Verify both inventories separately, including sizes.
                    primary, final = [], []
                    seen = set()
                    for item in runs:
                        owner, name, size, keys = item
                        target = final if size and name in seen else primary
                        target.append(item)
                        if size:
                            seen.add(name)
                    hashes = sorted((r, name, n) for r, name, n, _ in primary if n)
                    expected_final = []
                    expected_hashes = []
                    expected_keys = []
                    for part in partitions(step, capacity):
                        name = cp._group_file(part[0])
                        expected_hashes.append((part[0], name, (current/name).stat().st_size))
                        if len(part) > 1:
                            keys = sorted((f'worker-{r}-point-{p}.bin'.encode(), len(data(r, p, step, True)))
                                          for r in part for p in points)
                            expected_final.append((*expected_hashes[-1], keys))
                        for owner in part:
                            for point in points:
                                key = f'worker-{owner}-point-{point}.bin'.encode()
                                expected_keys.append((key, len(data(owner, point, step, True))))
                    assert hashes == expected_hashes, hashes
                    assert sorted(k for _, _, _, keys in primary for k in keys) == sorted(expected_keys)
                    assert sorted((r, name, n, sorted(keys)) for r, name, n, keys in final) == sorted(expected_final)
                    print('final verification bytes', sum(n for _, _, n, _ in final))
                    if step == 1:
                        baseline = sum(n for _, _, n in hashes)
                    if step == 2:
                        assert sum(n for _, _, n in hashes) == baseline
                        assert max(n for _, _, n in hashes) < baseline * 0.54
                    print('hashes', step, hashes, 'member bytes by rank',
                          [sum(n for _, _, _, keys in batch for _, n in keys) for batch in reports])
                assert writer.latest.step == step and writer.retirement is None
                saved = inspect_generation(current, packed, step, capacity)
                assert list(output.glob('checkpoint-*')) == [current]
                if step > 1:
                    assert not previous.exists()
                    # Two generation directories and one quarantine directory.
                    assert len(peaks) == step-1
                    assert peaks[-1] == len(before)+len(saved)+3+len(scratch)
                if step == last:
                    assert 'synthetic partial retirement' in writer.last_cleanup_error
                    assert len(removed) == 1
                    assert snapshot(writer.retirement_path) == {
                        k: v for k, v in before.items() if k not in removed}
                    print('PASS', output.name, 'partial retirement diagnosed, step 4 intact')
                else:
                    assert writer.last_cleanup_error is None
                    assert not list(output.glob('.retiring-*'))
                    assert step == 1 or sorted(removed) == sorted(before)
                    assert usage() == len(saved)+1+len(scratch)
                print(output.name, 'step', step, 'files', len(saved), 'live', usage(),
                      'peak', max(peaks, default=usage()), flush=True)
                before, previous = saved, current
                st = current.stat()
                previous_id = (st.st_dev, st.st_ino)
            world.Barrier()
            if adaptive_field:
                verify_generation(current, step)


if __name__ == '__main__':
    if not __debug__ or world.size != 16:
        raise RuntimeError('requires 16 ranks and enabled assertions')
    root = Path(sys.argv[1]).resolve()
    if rank == 0:
        root.mkdir()
    world.Barrier()
    peers = world.Split(int(rank in workers), rank)
    if adaptive_field:
        with ParallelContext.create(world, plan) as context, patch.object(cp, '_FIELD_SAVE_WIDTH', 2):
            with ExitStack() as overrides:
                if multi and mode != '--budget-base':
                    budget = int(mode[-1])
                    if mode.startswith('--budget-order'):
                        # Give one cut each to groups in plan order.
                        layout = {}
                        for i, (ranks, _) in enumerate(groups[:budget]):
                            cut = len(ranks)//2
                            layout[f'material{i}'] = [[0, cut, ranks[0]], [cut, len(ranks), ranks[cut]]]
                        overrides.enter_context(patch.object(cp, '_scheduled_electronic_ranges', return_value=layout))
                    else:
                        overrides.enter_context(patch.object(cp, '_ELECTRONIC_SPLIT_BYTES', 192 << 10))
                        overrides.enter_context(patch.object(cp, '_ELECTRONIC_EXTRA_FILES', budget))
                        if mode.startswith('--budget-largest'):
                            # Previous policy when the selected groups exhaust the budget.
                            overrides.enter_context(patch.object(cp, '_electronic_refinements',
                                lambda offsets, totals, budget, floor: dict.fromkeys(totals)))
                elif mode in budgets:
                    overrides.enter_context(patch.object(cp, '_ELECTRONIC_SPLIT_BYTES', 192 << 10))
                    overrides.enter_context(patch.object(cp, '_ELECTRONIC_EXTRA_FILES', budgets[mode]))
                elif mode == '--equal-2':
                    overrides.enter_context(patch.object(cp, '_scheduled_electronic_ranges',
                        return_value={'material': [[0, 6, 4], [6, 12, 10]]}))
                exercise(root/'field-cuts', True, context, peers, False)
    elif mode == '--same-tick':
        for kind in (cp._FieldPack, cp._ElectronicGroup):
            for late in (False, True):
                name = kind.__name__ + ('-after' if late else '-before')
                with ParallelContext.create(world, plan) as context:
                    exercise(root/name, True, context, peers, False, same_tick=(kind, late))
    elif sys.argv[2:] == ['--capacity']:
        with ParallelContext.create(world, plan) as context:
            exercise(root/'capacity', True, context, peers, False, capacity=True)
    elif sys.argv[2:]:
        raise ValueError('unknown option')
    else:
        for packed in (False, True):
            for cleanup in (False, True):
                name = ('packed' if packed else 'default') + ('-cleanup' if cleanup else '-save')
                with ParallelContext.create(world, plan) as context:
                    exercise(root/name, packed, context, peers, cleanup)
    peers.Free()

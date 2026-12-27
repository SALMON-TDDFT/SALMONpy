"""mpirun -np 16 python -B -m mpi4py tools/check_checkpoint_repartition_mpi.py

Use --packed for production aggregate saves with synthetic state bytes.
Use --arm-packed with a SHA2 native build for 7 -> 16 aggregate validation.
Use --auto for scheduled saves with moving material sizes and scaled test thresholds.
Synthetic manifest publication and verification only. No solver or state loading.
All generated fixtures remain in a fresh temporary directory.
"""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _coupled_checkpoint as cp
from salmonpy import _checkpoint_inventory as inv


def layout(counts):
    groups, refs, descriptors = [], [], {}
    for i, count in enumerate(counts):
        first = len(refs)
        ranks = list(reversed(range(first, first+count)))
        groups.append(dict(name=str(i), role='material' if i else 'field',
                           ranks=ranks, point_ids=[i] if i else []))
        refs.extend([first]*count)
        backend = dict(electronic_repartition='orbital-k-space/2', decomposition=[count, 1, 1, 1, 1])
        descriptors[str(first)] = dict(field=None if i else dict(decomposition=[count]),
                                       states={str(i): dict(backend=backend)} if i else {})
    return dict(groups=groups, participants=refs, descriptors=descriptors, steps=8, timing={'dt': 1})


def publish(comm, root, counts):
    saved = layout(counts)
    rows = [None]*comm.size
    for group in saved['groups']:
        for r in group['ranks']:
            rows[r] = dict(rank=r, group=group['name'])
    r = comm.rank
    gid = int(rows[r]['group'])
    name = f'worker-{r}-point-{gid}.bin' if gid else f'field-spatial-{r}.bin'
    data = {f'rank-{r}.json': json.dumps(rows[r]).encode(),
            name: bytes([r+1])*(262144 if r < comm.size//2 else 4096)}
    if not r:
        data['frames.json'] = b'[]'
    for key, raw in data.items():
        with (root/key).open('xb') as stream:
            stream.write(raw)
    cp._write_rank_blocks(comm, root, list(data), lambda: dict(
        schema='salmonpy.native-direct/4', ranks=comm.size, signature=saved,
        compatibility=dict(participants=rows)))
    return comm.gather({k: (len(v), sha256(v).hexdigest()) for k, v in data.items()}, root=0)


def packed_layout(counts, *, reader=False):
    signature = layout(counts)
    for i, group in enumerate(signature['groups']):
        if not reader:
            group['ranks'].reverse()
        descriptor = signature['descriptors'][str(min(group['ranks']))]
        if not i:
            descriptor['field']['repartition_kind'] = 'coordinate-crystal/3'
        else:
            backend = descriptor['states'][str(i)]['backend']
            backend['material'] = ['Si', 'GaAs'][i-1]
            if i == 2:
                backend['electronic_repartition'] = 'hse-k-orbital/4'
    return signature


def payload(owner, point, step=0):
    if step:
        large = (1, 1, 2, 2, 0, 0)[step-1]
        copies = 32768 if point and point == large else 1024
        return bytes([owner+1, point or 0, step, 255]) * (copies*(1+owner % 3))
    return bytes([owner+1, point or 0, 0, 255]) * (4096*(1+owner % 5))


def save_packed(comm, root, counts, *, automatic=False):
    import numpy as np
    from salmonpy.checkpointing import CheckpointCapability
    from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected state operation')

    signature = packed_layout(counts)
    groups = signature['groups']
    plan = ParallelPlan(tuple(SolverGroup(g['name'], tuple(g['ranks']),
                                          point_ids=tuple(g['point_ids']), role=g['role']) for g in groups))
    cuts = {g['name']: [1, len(g['ranks'])] for g in groups if len(g['ranks']) > 2}
    with ExitStack() as stack:
        # Activate the large-world pack formats only inside this synthetic save.
        for name in ('_field_pack_enabled', '_group_rank_records'):
            stack.enter_context(patch.object(cp, name, return_value=True))
        ctx = stack.enter_context(ParallelContext.create(comm, plan))
        group = ctx.group

        def component(point):
            return NS(checkpoint_protocol='salmonpy.direct-state/1',
                      checkpoint_capability=CheckpointCapability('mock/1', ('save',), (len(group.ranks),)),
                      checkpoint=forbidden, repartition_candidate=forbidden,
                      _checkpoint_bytes=lambda: payload(comm.rank, point, coupled.step_index),
                      A=np.zeros(3), E=np.zeros(3), current=np.zeros(3))

        response = NS(context=ctx, failed=False, _A=np.zeros((2, 3)),
                      states={p: component(p) for p in group.point_ids})
        coupled = NS(response=response, field=component(None) if group.role == 'field' else None,
                     J=np.zeros((2, 3)), step_index=0, _prepare_history=forbidden)
        if automatic:
            from salmonpy.checkpointing import CheckpointSchedule
            from salmonpy.examples._field_history import _ScheduledSave, _LatestCheckpoint

            stack.enter_context(patch.object(cp, '_ELECTRONIC_SPLIT_BYTES', 192 << 10))
            stack.enter_context(patch.object(cp, '_ELECTRONIC_EXTRA_FILES', 1))
            schedule = CheckpointSchedule(comm=comm, interval_steps=1)
            writer = _ScheduledSave(comm, coupled, root, signature, [])
            records = []
            for step in range(1, 7):
                coupled.step_index = step
                if comm.rank:
                    schedule._after_synchronized_step(step, writer)
                else:
                    # Accept production receipts but retain all fixtures for independent reads.
                    prior = writer.latest.next_ranges if writer.latest else {}
                    _LatestCheckpoint.after_step(writer, schedule, step, writer)
                    assert writer.latest.step == step
                    assert list(prior) == [[], ['1'], ['1'], ['2'], ['2'], []][step-1]
                    path = root/writer.name
                    bounds = {key: [row[1] for row in rows] for key, rows in prior.items()}
                    records.append(inspect_packed(path, signature, bounds, step))
            return records
        cp._checkpoint(comm, coupled, root, signature, False, [], True, True, stack, pack_cuts=cuts)
    if comm.rank:
        return
    return inspect_packed(root, signature, cuts)


def inspect_packed(root, signature, cuts, step=0):
    groups = signature['groups']
    manifest = json.loads((root/'complete.json').read_bytes())
    assert manifest['step'] == step
    assert set(manifest.get("pack_ranges") or {}) == set(cuts)
    assert manifest['field_repartitionable'] and manifest['electronic_groups']
    assert manifest['signature'] == signature
    reference = [{} for g in groups for _ in g["ranks"]]

    def register(rank, name):
        raw = (root/name).read_bytes()
        reference[rank][name] = len(raw), sha256(raw).hexdigest()

    register(0, inv.rank_pack(0))
    register(0, 'frames.json')
    for i, g in enumerate(groups):
        ranks = g['ranks']
        start = 0
        expected = []
        for stop in cuts.get(g['name'], [len(ranks)]):
            leader = ranks[start]
            expected.append([start, stop, leader])
            name = cp._group_file(leader) if i else cp._field_pack_name(leader)
            register(leader, name)
            spans = []
            with (root/name).open('rb') as stream:
                for slot, owner in enumerate(ranks[start:stop]):
                    pos, n, digest = cp.read_record_range(stream, slot, stop-start, owner)
                    stream.seek(pos)
                    raw = stream.read(n)
                    key = f'worker-{owner}-point-{i}.bin' if i else f'field-{owner}.bin'
                    assert raw == payload(owner, i, step) and sha256(key.encode()+raw).digest() == digest
                    spans.append((pos, pos+n))
            end = (stop-start)*inv._RECORD.size
            for a, b in sorted(spans):
                assert a == end
                end = b
            assert end == (root/name).stat().st_size
            start = stop
        if g['name'] in cuts:
            assert manifest['pack_ranges'][g['name']] == expected
    return reference


def verify(comm, root, counts, fault, reference, saved=None):
    current = packed_layout(counts, reader=True) if saved else layout(counts)
    if fault == 'material':
        current['descriptors'][str(counts[0])]['states']['1']['backend']['material'] = 'GaAs'
    plan = NS(groups=[NS(**g) for g in current['groups']])
    gid = next(i for i, group in enumerate(plan.groups) if comm.rank in group.ranks)
    group = plan.groups[gid]
    local = comm.Split(gid, group.ranks.index(comm.rank))
    context = NS(plan=plan, group=group, group_id=gid, solver_comm=local)
    spans, initial, checked = [], [], []
    load, hash_file = cp.load_ranges, cp._hash_checkpoint_file

    def observe(stream, ranges, stamp):
        spans.extend(ranges)
        result = load(stream, ranges, stamp)
        initial.extend(name for name, _ in result)
        return result

    def hash_one(path, planned=None):
        digest, length = hash_file(path, planned)
        checked.append((path.name, length, digest))
        return digest, length

    messages = 0

    def send(value, dest, tag):
        nonlocal messages
        if tag in (27127, 27128):
            messages += 1
        if tag == 27126 and fault == 'range':
            value = (value[0], value[1]+1, *value[2:])
        comm.send(value, dest=dest, tag=tag)

    token = error = expected = summary = failure = None
    with patch.object(cp, 'load_ranges', observe), patch.object(cp, '_hash_checkpoint_file', hash_one):
        try:
            meta, token, shard, inventory = cp._verification_manifest(
                comm, root, True, current, NS(send=send, recv=comm.recv), context)
            expected = meta['_directory_summary']
            source = cp._distributed_source(meta, current, comm.rank)
            family = ('worker', str(gid)) if gid else 'field-spatial'
            if saved:
                family = 'electronic-group' if gid else 'field-pack'
                old = packed_layout(saved)['groups'][gid]['ranks']
                assert meta['field_repartitionable'] and meta['electronic_groups']
                assert source == old[local.rank % len(old) if gid else 0]
            if not cp._has_donors(meta, family, []):
                raise ValueError('missing donor family')
            if comm.rank == 0 and fault in ('drop', 'duplicate'):
                assert shard
                shard = shard[1:] if fault == 'drop' else [*shard, shard[0]]
            report = cp._verify_shard(root, shard, comm.rank, inventory)
            for name, (_, checksum, length) in getattr(shard, 'verified', {}).items():
                checked.append((name, length, checksum))
            summary = cp.inventory_summary(name for name, _ in shard)
        except Exception as exc:
            error = str(exc)
    try:
        cp._agree_checkpoint(comm, comm, error, token, summary=summary, expected=expected)
    except ValueError as exc:
        failure = str(exc)
    local.Free()
    outcomes = comm.allgather(failure)
    assert len(set(outcomes)) == 1, outcomes
    if fault:
        reason = dict(range='helper range differs', corrupt='checksum mismatch',
                      missing='missing checkpoint payload', drop='inventory mismatch',
                      owner='invalid checkpoint rank range', material='repartition fixed inputs',
                      field='checksum mismatch: field-1.pack', index='checksum mismatch: ranks-0.pack',
                      duplicate='inventory mismatch')[fault]
        if saved and fault == 'missing':
            reason = 'missing checkpoint pack'
        assert failure and reason in failure, (fault, outcomes)
        if not comm.rank:
            print('PASS', fault, comm.size, 'rejections', failure, flush=True)
        return
    assert not failure, failure
    assert report['bytes_checked'] == sum(n for _, n, _ in checked)
    messages = comm.reduce(messages, op=MPI.SUM, root=0)
    observations = comm.gather((token, spans, initial, checked), root=0)
    if comm.rank:
        return
    files = {k: v for row in reference for k, v in row.items()}
    raw = (root/'complete.json').read_bytes()
    assert json.loads(raw)['files'] == {k: v[1] for k, v in files.items()}
    offset = len(inv.BLOCK_PREFIX)
    blocks = sorted(row for _, ranges, _, _ in observations for row in ranges)
    assert len(blocks) == len(reference)
    for i, (owner, start, length, digest) in enumerate(blocks):
        assert owner == i and start == offset and sha256(raw[start:start+length]).digest() == digest
        offset += length
    assert raw[offset:].startswith(b'},\n'+inv.RANGE_PREFIX)
    before, after, seen = [], [], set()
    for token, ranges, names, records in observations:
        assert token == sha256(raw).hexdigest()
        assert len(ranges) <= (len(reference)+comm.size-1)//comm.size
        assert sorted(names) == sorted(k for r, *_ in ranges for k in reference[r])
        before.append(sum(files[k][0] for k in names))
        after.append(sum(n for _, n, _ in records))
        for key, length, digest in records:
            assert key not in seen and files[key] == (length, digest)
            seen.add(key)
    if saved and len(reference) < comm.size:
        assert sum(not o[1] for o in observations) == comm.size-len(reference)
    if len(reference) == 16 and comm.size == 4:
        assert max(after) < 0.55*max(before)
    assert seen == set(files) and sum(before) == sum(after) and max(after) <= max(before)
    print('verified', len(reference), '->', comm.size, counts, 'blocks', [len(o[1]) for o in observations],
          'files', len(seen), 'peak_B', max(before), max(after),
          'peak/mean', round(max(after)*comm.size/sum(after), 3), flush=True)
    return max(after), messages


def compare_routes(comm, root, counts, reference):
    original = cp._split_verification_work

    def legacy_axes(size):
        return tuple(dict.fromkeys((size-1, size//2-1, 1)))

    def legacy_split(work, gap, *, compare=False):
        return original(work, gap)

    with patch.object(cp, '_repartition_axes', legacy_axes), patch.object(
            cp, '_split_verification_work', legacy_split):
        baseline = verify(comm, root, counts, None, reference)
    current = verify(comm, root, counts, None, reference)
    if not comm.rank:
        peak, sends = current
        assert peak <= baseline[0] and sends <= baseline[1], (baseline, current)
        if comm.size == 7:
            assert peak < 0.52*baseline[0]
        print('PASS', len(reference), '->', comm.size, 'peak_B/sends', baseline, current, flush=True)


def arm_packed(world, base):
    from salmonpy import _checkpoint_sha as arm
    old, new = (3, 2, 2), (5, 4, 7)
    root = base/'arm-packed'
    writers = world.Split(0 if world.rank < sum(old) else MPI.UNDEFINED, world.rank)
    reference = None
    if writers:
        original = payload

        def large(owner, point, step=0):
            data = original(owner, point, step)
            return data * 512 if point == 1 else data

        with patch.object(sys.modules[__name__], 'payload', large):
            reference = save_packed(writers, root, old)
        writers.Free()
    world.Barrier()
    name = cp._group_file(old[0])
    path = root/name
    before = {p.name: p.stat().st_ino for p in root.iterdir()}
    original_part = arm._part
    reads = []

    def observe(file, stamp, start, length):
        assert file == path
        reads.append((start, length))
        return original_part(file, stamp, start, length)

    with patch.object(arm, '_part', observe):
        verify(world, root, new, None, reference, saved=old)
    rows = world.gather(reads, root=0)
    if not world.rank:
        assert all(rows)
        pos = 0
        for start, length in sorted(pair for row in rows for pair in row):
            assert start == pos
            pos += length
        assert pos == path.stat().st_size
        print('PASS packed ARM 7 -> 16, bytes', pos, 'max_B', max(sum(n for _, n in row) for row in rows))
        # Only damage the new synthetic fixture after its clean verification.
        with path.open('r+b') as stream:
            stream.seek(pos-1)
            byte = stream.read(1)
            stream.seek(pos-1)
            stream.write(bytes([byte[0] ^ 1]))
    world.Barrier()
    verify(world, root, new, 'corrupt', reference, saved=old)
    assert before == {p.name: p.stat().st_ino for p in root.iterdir()}


def automatic_cases(world, base):
    old = (4, 7, 5)
    records = save_packed(world, base, old, automatic=True)
    world.Barrier()
    for count, new in [(7, (1, 4, 2)), (16, (5, 4, 7))]:
        readers = world.Split(0 if world.rank < count else MPI.UNDEFINED, world.rank)
        peaks = []
        if readers:
            for step in range(1, 7):
                root = base/f'checkpoint-{step:08d}'
                reference = records[step-1] if not readers.rank else None
                if not readers.rank:
                    paths = [root, *root.iterdir()]
                    nodes = {p.stat().st_ino for p in paths}
                    assert len(nodes) == len(paths) == 7 + int(2 <= step <= 5)
                    print('step', step, 'inodes', len(nodes), 'ranges',
                          json.loads((root/'complete.json').read_bytes()).get('pack_ranges'), flush=True)
                result = verify(readers, root, new, None, reference, saved=old)
                target = base/f'fault-{count}-{step}'
                if not readers.rank:
                    peaks.append(result[0])
                    target.mkdir()
                    largest = max(root.glob('*.group'), key=lambda p: p.stat().st_size)
                    for path in root.iterdir():
                        raw = path.read_bytes()
                        if path == largest:
                            raw = raw[:-1]+bytes([raw[-1] ^ 1])
                        with (target/path.name).open('xb') as out:
                            out.write(raw)
                readers.Barrier()
                verify(readers, target, new, 'corrupt', reference, saved=old)
            if not readers.rank:
                assert peaks[1] < peaks[0] and peaks[3] < peaks[2], peaks
            readers.Free()
        world.Barrier()


def packed_cases(world, base):
    for old, new in [((4, 7, 5), (2, 2, 4)), ((4, 7, 5), (1, 4, 2)),
                     ((3, 2, 2), (5, 4, 7))]:
        root = base/f'packed-{sum(old)}-{sum(new)}'
        writers = world.Split(0 if world.rank < sum(old) else MPI.UNDEFINED, world.rank)
        reference = None
        if writers:
            reference = save_packed(writers, root, old)
            writers.Free()
        world.Barrier()
        readers = world.Split(0 if world.rank < sum(new) else MPI.UNDEFINED, world.rank)
        if readers:
            corruptions = {'corrupt': cp._group_file(old[0]), 'field': cp._field_pack_name(1),
                           'index': inv.rank_pack(0)}
            for fault in (None, *corruptions, 'missing', 'owner', 'material'):
                target = root
                if fault and fault != 'material':
                    target = base/f'{root.name}-{fault}'
                    if not readers.rank:
                        target.mkdir()
                        for path in root.iterdir():
                            if fault == 'missing' and path.name == cp._field_pack_name(1):
                                continue
                            raw = path.read_bytes()
                            if fault == 'owner' and path.name == cp._field_pack_name(0):
                                # One declared field slot. Change only its owner, keeping
                                # offsets, lengths, member digest and body intact.
                                owner, pos, digest = inv._DETAIL.unpack_from(raw, inv._LENGTH.size)
                                assert owner == 0
                                raw = (raw[:inv._LENGTH.size] + inv._DETAIL.pack(1, pos, digest)
                                       + raw[inv._RECORD.size:])
                            if path.name == corruptions.get(fault):
                                raw = raw[:-1]+bytes([raw[-1] ^ 1])
                            with (target/path.name).open('xb') as out:
                                out.write(raw)
                    readers.Barrier()
                verify(readers, target, new, fault, reference, saved=old)
            readers.Free()
        world.Barrier()


if __name__ == '__main__':
    world = MPI.COMM_WORLD
    if world.size != 16 or not __debug__:
        raise RuntimeError('requires 16 ranks with assertions')
    base = Path(world.bcast(tempfile.mkdtemp(prefix='reshard16-', dir='/tmp') if not world.rank else None))
    if not world.rank:
        print(base, flush=True)
    if sys.argv[1:] == ["--arm-packed"]:
        arm_packed(world, base.resolve())
        sys.exit(0)
    if sys.argv[1:] == ["--auto"]:
        automatic_cases(world, base.resolve())
        sys.exit(0)
    if sys.argv[1:] == ["--packed"]:
        packed_cases(world, base)
        sys.exit(0)
    cases = [((3, 1), (1, 15), None), ((8, 8), (2, 2), None),
             ((5, 1, 1), (1, 3, 9), None), ((7, 4, 1, 1), (1, 1, 3, 2), None),
             ((8, 4, 1, 1), (1, 1, 3, 2), None)]
    cases.extend(((8, 4, 1, 1), (1, 1, 3, 2), fault)
                 for fault in ('range', 'missing', 'corrupt', 'drop', 'duplicate'))
    cases.extend(((5, 1, 1), (1, 3, 12), fault)
                 for fault in ('range', 'missing', 'corrupt', 'drop', 'duplicate'))
    for i, (old, new, fault) in enumerate(cases):
        root = base/str(i)
        if not world.rank:
            root.mkdir()
        writers = world.Split(0 if world.rank < sum(old) else MPI.UNDEFINED, world.rank)
        reference = None
        if writers:
            reference = publish(writers, root, old)
            writers.Free()
        if not world.rank:
            target = root/'field-spatial-0.bin'
            if fault == 'corrupt':
                with target.open('r+b') as stream:
                    stream.write(b'!')
            if fault == 'missing':
                target.rename(base/f'absent-{i}.bin')
        world.Barrier()
        readers = world.Split(0 if world.rank < sum(new) else MPI.UNDEFINED, world.rank)
        if readers:
            if fault:
                verify(readers, root, new, fault, reference)
            else:
                compare_routes(readers, root, new, reference)
            readers.Free()
        world.Barrier()

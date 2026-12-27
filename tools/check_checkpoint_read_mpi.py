"""mpirun -np 16 python -B -m mpi4py tools/check_checkpoint_read_mpi.py

Use --arm for the installed kernel or --arm LIB SHA256 for an audited standalone kernel.
Use --widths to compare synthetic field pack widths.
Use --overlap separately for the local SHA256 pipeline comparison.
Synthetic direct/4 inventory only. Never call checkpoint restore or load state.
Each invocation uses a fresh local directory and leaves the fixtures intact.
"""
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from statistics import median
from time import perf_counter
import tracemalloc
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _coupled_checkpoint as cp
from salmonpy import _checkpoint_inventory as inv

world = MPI.COMM_WORLD
rank = world.rank


def fixture(root, case, leaders=None):
    """Encode independent offsets and checksums. Faults exist at creation."""
    if not leaders:
        root.mkdir()
    manifest = bytearray(inv.BLOCK_PREFIX)
    slots = []
    files = {}
    for r in range(16):
        names = [f'rank-{r}.json', f'field-{r}.bin']
        if leaders:
            names = [f'rank-{r}.json']
            if r in leaders:
                names.append(cp._field_pack_name(r))
        if case == 'packed':
            names = [f'field-{r}.bin']
            if r == 0:
                names.append(inv.rank_pack(0))
        if r == 0:
            names.append('frames.json')
        if case in ('many', 'moved-corrupt', 'dropped') and r == 13:
            names.extend(f'frames-13-part-{i}.bin' for i in range(1, 17))
        entries = {}
        for name in names:
            if leaders and name.endswith('.pack'):
                data = (root/name).read_bytes()
                entries[name] = sha256(data).hexdigest()
                files[name] = (r, len(data), entries[name])
                continue
            size = 256 if name.endswith('.json') else 65536
            target = name == 'field-13.bin'
            if case.startswith('arm-') and target:
                size = (int(case.split('-')[1]) << 20) + 55
            if case == 'skew' and target:
                size *= 64
            if '-part-' in name:
                size = 262144
            data = bytes([r+1])*size
            entries[name] = sha256(data).hexdigest()
            files[name] = (r, size, entries[name])
            if target and case.endswith('-damage'):
                data = data[:size//2] + b'!' + data[size//2+1:]
            if target and case == 'missing':
                continue
            if (target and case == 'corrupt') or (case == 'moved-corrupt' and name == 'frames-13-part-1.bin'):
                data = data[:-1] + b'!'
            with (root/name).open('xb') as stream:
                stream.write(data)
        line = (b',' if r else b'') + json.dumps(entries, sort_keys=True).encode()[1:-1] + b'\n'
        if case == 'packed' and r:
            line = b'\t' + line
        slots.append(f'{len(manifest):016x}{len(line):016x}'.encode() + sha256(line).hexdigest().encode())
        if case == 'block' and r == 9:
            line = line.replace(b'field-9', b'field-8')
        manifest.extend(line)
    end = len(manifest)
    if case == 'overlap':
        slots[11] = slots[10]
    manifest.extend(b'},\n' + inv.RANGE_PREFIX + b''.join(slots))
    manifest.extend(b'",\n"schema":"salmonpy.native-direct/4","ranks":16,"step":1}')
    if case != 'no-manifest':
        with (root/'complete.json').open('xb') as stream:
            stream.write(manifest)
    return sha256(manifest).hexdigest(), end, files


def snapshot(root):
    return {p.name: (p.stat().st_ino, sha256(p.read_bytes()).digest()) for p in root.iterdir()}


def check(root, case, reason, leaders=None):
    if rank == 0:
        digest, end, files = fixture(root, case, leaders)
        before = snapshot(root)
    world.Barrier()
    ranges, checked = [], []
    load = cp.load_ranges
    hash_file = cp._hash_checkpoint_file

    def observe(stream, spans, stamp):
        ranges.extend(spans)
        if case == 'local-block' and rank == 7:
            # Simulate an inconsistent read after the root checked the
            # manifest. Preserve the open descriptor and all file bytes.
            class BadRead:
                def __getattr__(self, name):
                    return getattr(stream, name)

                def read(self, n):
                    data = stream.read(n)
                    return data[:-1] + b'!'
            return load(BadRead(), spans, stamp)
        return load(stream, spans, stamp)

    def hash_one(path, planned=None):
        checksum, length = hash_file(path, planned)
        checked.append((path.name, length, checksum))
        return checksum, length

    class Transport:
        def send(self, message, dest, tag):
            # Remove one assigned file from the first handoff. The
            # directory vote must reject the otherwise valid checksums.
            if case == 'dropped' and rank == 13 and dest == 5 and tag == 27127:
                load_bytes, outgoing = message
                message = load_bytes, outgoing[1:]
            world.send(message, dest=dest, tag=tag)

        recv = staticmethod(world.recv)

    token = summary = expected = error = None
    with patch.object(cp, 'load_ranges', observe), patch.object(cp, '_hash_checkpoint_file', hash_one):
        try:
            metadata, token, shard, inventory = cp._verification_manifest(world, root, False, transport=Transport())
            if leaders:
                assert metadata['files'] == ([] if rank not in leaders else [cp._field_pack_name(rank)])
            else:
                assert metadata['files'] == [f'field-{rank}.bin']
            expected = metadata['_directory_summary']
            report = cp._verify_shard(root, shard, rank, inventory)
            for name, (_, checksum, length) in getattr(shard, 'verified', {}).items():
                checked.append((name, length, checksum))
            summary = cp.inventory_summary(name for name, _ in shard)
        except Exception as exc:
            error = str(exc)
    failure = None
    try:
        cp._agree_checkpoint(world, world, error, token, summary=summary, expected=expected)
    except ValueError as exc:
        failure = str(exc)
    # Test-only observations after production agreement.
    outcomes = world.allgather(failure)
    assert len(set(outcomes)) == 1, outcomes
    if reason:
        assert failure and reason in failure, (case, failure)
        if case == 'moved-corrupt':
            assert not failure.startswith('rank=13:') and 'frames-13-part-1.bin' in failure
        if rank == 0:
            assert before == snapshot(root)
            print('PASS', case, '16 rejections', failure, flush=True)
        return
    assert failure is None, failure
    assert report['files_checked'] == len(checked)
    assert report['bytes_checked'] == sum(item[1] for item in checked)
    observations = world.gather((token, ranges, checked, report['bytes_checked']), root=0)
    if rank == 0:
        offset = len(inv.BLOCK_PREFIX)
        seen = set()
        original = [0]*16
        moved = 0
        block_bytes, payload = [], []
        raw = (root/'complete.json').read_bytes()
        for owner, (token, spans, records, volume) in enumerate(observations):
            assert token == digest
            (source, start, length, checksum), = spans
            assert source == owner and start == offset
            offset += length
            assert sha256(raw[start:offset]).digest() == checksum
            block_bytes.append(inv.RANGE_WIDTH + length)
            for name, size, sha in records:
                source_rank, length, digest_ref = files[name]
                assert name not in seen and (length, digest_ref) == (size, sha)
                original[source_rank] += size
                moved += int(source_rank != owner)
                seen.add(name)
            payload.append(volume)
        assert offset == end and seen == set(files) and before == snapshot(root)
        ratio = max(payload)*16/sum(payload)
        assert sum(payload) == sum(original) and max(payload) <= max(original)
        if leaders:
            inodes = len({p.stat().st_ino for p in root.iterdir()})
            assert inodes == 18 + len(leaders)
            return sum(payload), max(payload), inodes
        if case == 'many':
            assert moved and max(payload)*8 < max(original)
        elif case == 'skew' or case.startswith('arm-'):
            assert ratio > 10 and not moved
        elif case == 'packed':
            assert ratio < 2
        else:
            assert ratio < 1.01
        print('PASS', case, 'manifest_B', len(raw), 'slot+block_B', block_bytes,
              'moved', moved, 'max_B', max(original), max(payload),
              'max/mean', round(max(original)*16/sum(original), 3), round(ratio, 3), flush=True)


def compare_widths(base):
    """Scale down the field pack widths without changing production thresholds."""
    from types import SimpleNamespace
    group = SimpleNamespace(name='field', ranks=tuple(range(16)))
    for case, sizes in [('even', [16]*16), ('cluster', [52]*4+[4]*12),
                        ('single', [196]+[4]*15)]:
        raw = bytes([rank+1])*(sizes[rank] << 12)
        previous = None
        for width in (16, 8, 4, 2, 1):
            cuts = cp._automatic_field_ranges(group, width)
            fixed = cuts[group.name] if cuts else [[0, 16, 0]]
            count = len(fixed)
            # Identical synthetic lengths on every rank, no production size exchange.
            weights = [(n << 12) + inv._RECORD.size for n in sizes]
            adaptive = cp._capacity_ranges(weights, count)
            if not rank:
                from itertools import combinations
                def peak_bytes(edges):
                    return max(sum(weights[i:j]) for i, j in zip(edges, edges[1:]))
                optimum = min(peak_bytes((0, *edges, 16))
                              for edges in combinations(range(1, 16), count-1))
                assert max(sum(weights[i:j]) for i, j, _ in adaptive) == optimum
            for mode, rows in [('fixed', fixed), ('adaptive', adaptive)]:
                assert len(list(cp._pack_spans(rows, group.ranks, True))) == count
                root = base/f'{case}-{width}-{mode}'
                if not rank:
                    root.mkdir()
                world.Barrier()
                first, stop, leader = next(row for row in rows if row[0] <= rank < row[1])
                pack = cp._FieldPack(root, group.ranks[first:stop], rank-first, False)
                record = pack.declare('field', rank, raw)
                world.Barrier()
                record.write()
                world.Barrier()
                with (root/cp._field_pack_name(leader)).open('rb') as stream:
                    start, length, digest = inv.read_record_range(stream, rank-first, stop-first, rank)
                    stream.seek(start)
                    assert stream.read(length) == raw
                    assert digest == sha256(f'field-{rank}.bin'.encode()+raw).digest()
                world.Barrier()
                result = check(root, case, None, {row[2] for row in rows})
                if not rank:
                    total, peak, inodes = result
                    assert total == (1 << 20) + 16*inv._RECORD.size + 17*256
                    if mode == 'fixed':
                        assert previous is None or peak < previous
                        previous = peak
                    else:
                        assert peak <= previous
                    print('PASS', case, mode, 'packs', count, 'max_B', peak,
                          'max/mean', round(16*peak/total, 3), 'file_inodes', inodes,
                          'widths', [end-start for start, end, _ in rows], flush=True)


def pipeline(path, stamp):
    """Prototype for one verifier. Only the worker mutates the digest."""
    digest = sha256()
    pending = None
    with path.open('rb', buffering=0) as stream, inv._hash_worker(True) as pool:
        fd = stream.fileno()
        if cp._payload_stamp(os.fstat(fd)) != stamp:
            raise ValueError('changed before hashing')
        while block := os.read(fd, 1 << 20):
            if pending is not None:
                pending.result()
            if pool is None:
                digest.update(block)
            else:
                pending = pool.submit(digest.update, block)
        if pending is not None:
            pending.result()
    if cp._payload_stamp(path.lstat()) != stamp:
        raise ValueError('changed while hashing')
    return digest.hexdigest()


def overlap(base):
    # One dominant file on rank 13. Alternate order on the same cached
    # bytes and trace memory in separate runs so timing excludes tracing.
    root = base/'overlap'
    if not rank:
        root.mkdir()
    world.Barrier()
    path = root/f'field-{rank}.bin'
    block = bytes(range(256))*4096
    for mib in (4, 16, 64):
        target = path.with_suffix(f'.{mib}')
        expected = sha256()
        with target.open('xb') as stream:
            for i in range(mib if rank == 13 else 0):
                data = bytes([i]) + block[1:]
                stream.write(data)
                expected.update(data)
            stream.write(b'partial-tail')
            expected.update(b'partial-tail')
        stamp = cp._payload_stamp(target.stat())
        methods = (lambda: cp._hash_checkpoint_file(target, stamp)[0], lambda: pipeline(target, stamp))
        with patch.object(inv, '_hash_worker', lambda enabled: nullcontext(None)):
            assert pipeline(target, stamp) == expected.hexdigest()
        samples = [[], []]
        peaks = []
        for method in methods:
            tracemalloc.start()
            assert method() == expected.hexdigest()
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        for trial in range(10):
            for index in ((0, 1) if trial % 2 == 0 else (1, 0)):
                start = perf_counter()
                result = methods[index]()
                samples[index].append(1000*(perf_counter()-start))
                assert result == expected.hexdigest()
        if rank == 13:
            print('PASS MiB', mib, 'median_ms serial/pipeline',
                  *[round(median(s), 3) for s in samples], 'peak_B', *peaks, flush=True)
        world.Barrier()


def arm_cases(base, library=None, checksum=None):
    from salmonpy import _checkpoint_sha as arm, _material_handles as handles
    assert all(world.allgather(arm.arm_sha2()))
    api = handles._Library(library, checksum) if library else None
    part = arm._part
    for mib, fault, expected in [(4, 'small', 0), (16, 'ok', 4), (32, 'ok', 8),
                                 (65, 'ok', 16), (16, 'unsupported', 0),
                                 (16, 'absent', 0), (16, 'damage', 4),
                                 (65, 'short', 16), (4, 'damage', 0)]:
        case = f'arm-{mib}-{fault}'
        reads = []

        def observe(path, stamp, start, length):
            reads.append((start, length))
            if fault == 'short' and rank == 1:
                raise OSError('synthetic short read')
            return part(path, stamp, start, length)

        reason = {'damage': 'checksum mismatch', 'short': 'synthetic short read'}.get(fault)
        binding = nullcontext()
        if fault == 'absent' or api is not None:
            binding = patch.object(handles, 'default_kernel_api', return_value=None if fault == 'absent' else api)
        with binding, \
                (patch.object(arm, 'arm_sha2', return_value=False)
                 if fault == 'unsupported' and rank == 1 else nullcontext()), \
                patch.object(arm, '_part', observe):
            check(base/case, case, reason)
        reports = world.gather(reads, root=0)
        if not rank:
            assert sum(bool(r) for r in reports) == expected, reports
            if expected and fault != 'short':
                pos = 0
                for start, length in sorted(pair for row in reports for pair in row):
                    assert start == pos and 0 < length <= arm.CHUNK
                    pos += length
                assert pos == (mib << 20) + 55
            print('readers', case, expected or 1, flush=True)


if __name__ == '__main__':
    if not __debug__ or world.size != 16:
        raise RuntimeError('requires 16 ranks with assertions')
    base = world.bcast(tempfile.mkdtemp(prefix='manifest16-', dir='/tmp') if not rank else None, root=0)
    if not rank:
        print(base, flush=True)
    if sys.argv[1:2] == ['--arm']:
        arm_cases(Path(base), *sys.argv[2:])
        sys.exit(0)
    if '--widths' in sys.argv:
        compare_widths(Path(base))
        sys.exit(0)
    if '--overlap' in sys.argv:
        overlap(Path(base))
        sys.exit(0)
    for case, reason in [('even', None), ('skew', None), ('packed', None),
                         ('many', None), ('dropped', 'inventory mismatch'), ('moved-corrupt', 'checkpoint checksum mismatch'),
                         ('local-block', 'checkpoint block checksum mismatch: rank=7'), ('missing', 'missing checkpoint payload'),
                         ('corrupt', 'checkpoint checksum mismatch'), ('overlap', 'range index mismatch'),
                         ('block', 'range index mismatch'), ('no-manifest', 'complete.json')]:
        check(Path(base)/case, case, reason)

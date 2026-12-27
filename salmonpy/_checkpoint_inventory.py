"""Native-direct rank records and temporary local manifest index."""
from contextlib import contextmanager, nullcontext
import codecs
import hashlib
import json
import os
import re
import struct
import threading
from pathlib import Path


BLOCK_PREFIX = b'{"file_blocks":1,"files":{\n'


# Physical rank records. The fixed directory supports independent positional reads.
RANK_WIDTH = 256
_RECORD = struct.Struct('>QQQ32s')
# Declared packs use the same header budget, with all lengths first.
# A valid legacy rank never sets bit 63. Empty tail slots stay all-zero.
_LENGTH = struct.Struct('>Q')
_DETAIL = struct.Struct('>QQ32s')
_LENGTH_TAG = 1 << 63
_HEADER = _RECORD.size * RANK_WIDTH
# POSIX record locks belong to processes, not threads. Keep close inside this guard.
_rank_guard = threading.Lock()


def rank_pack(rank):
    return f'ranks-{rank - rank % RANK_WIDTH}.pack'


@contextmanager
def reserve_records(path, index, count, rank, lengths, checksum=None):
    """Reserve adjacent directory slots and a single contiguous body extent."""
    import fcntl
    if (not lengths or index < 0 or index + len(lengths) > count
            or any(n <= 0 for n in lengths) or (checksum is not None and len(lengths) != 1)):
        raise ValueError('invalid checkpoint record extent')
    slot = index * _RECORD.size
    header = count * _RECORD.size
    width = len(lengths) * _RECORD.size
    length = sum(lengths)

    def directory(digests):
        if len(digests) != len(lengths):
            raise ValueError('invalid checkpoint digest count')
        pos = start
        data = bytearray()
        for size, digest in zip(lengths, digests):
            data.extend(_RECORD.pack(rank, pos, size, digest))
            pos += size
        if os.pwrite(fd, data, slot) != width:
            raise OSError('short checkpoint rank slot write')

    with _rank_guard:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX)
            end = os.fstat(fd).st_size
            if end and (end < header or os.pread(fd, width, slot) != bytes(width)):
                raise ValueError(f'invalid or duplicate rank record: {rank}')
            start = end or header
            os.ftruncate(fd, start + length)
            directory([checksum or bytes(32)] * len(lengths))
            fcntl.lockf(fd, fcntl.LOCK_UN)
        except BaseException:
            os.close(fd)
            raise
    try:
        yield fd, start, directory
    finally:
        with _rank_guard:
            os.close(fd)


@contextmanager
def reserve_record(path, index, count, rank, length, checksum=None):
    with reserve_records(path, index, count, rank, (length,), checksum) as (fd, start, finish):
        yield fd, start, lambda digest: finish([digest])


class RecordStream:
    """Sized producer. Consume each borrowed block before requesting the next."""

    def blocks(self):
        raise NotImplementedError


class DeclaredRecord:
    """Disjoint slot declaration before the callback vote, body after it.

    The immutable length vector is the only input to prefix readers.
    Each writer publishes its own owner/offset/digest after the body.
    """

    def __init__(self, path, index, count, rank, raw, key=b''):
        if not 0 <= index < count or not raw or not len(raw):
            raise ValueError('invalid checkpoint record extent')
        self.path, self.index, self.count = path, index, count
        self.rank = rank
        if isinstance(raw, RecordStream):
            self.raw = raw
            self.key = key
            self.digest = None
        else:
            self.raw = raw if isinstance(raw, bytes) else bytes(raw)
            digest = hashlib.sha256(key)
            digest.update(self.raw)
            self.digest = digest.digest()
        self.slot = _LENGTH.pack(_LENGTH_TAG | len(self.raw))
        # The validated communicator order assigns exactly one writer per
        # slot. Lock just that slot for duplicate detection, never the file.
        import fcntl
        offset = index * _LENGTH.size
        with _rank_guard:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
            try:
                fcntl.lockf(fd, fcntl.LOCK_EX, _LENGTH.size, offset)
                if any(os.pread(fd, _LENGTH.size, offset)):
                    raise ValueError(f'duplicate checkpoint slot: {index}')
                if os.pwrite(fd, self.slot, offset) != _LENGTH.size:
                    raise OSError('short checkpoint declaration')
            finally:
                os.close(fd)

    def write(self):
        if self.raw is None:
            raise ValueError('checkpoint record already written')
        end = (self.index + 1)*_LENGTH.size
        fd = os.open(self.path, os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0))
        try:
            prefix = os.pread(fd, end, 0)
            if len(prefix) != end or prefix[-_LENGTH.size:] != self.slot:
                raise ValueError('changed checkpoint declaration')
            start = self.count * _RECORD.size
            for (tagged,) in _LENGTH.iter_unpack(memoryview(prefix)[:-_LENGTH.size]):
                if tagged <= _LENGTH_TAG:
                    raise ValueError('missing checkpoint declaration')
                start += tagged - _LENGTH_TAG
            if isinstance(self.raw, RecordStream):
                digest = hashlib.sha256(self.key)
                offset = 0
                for chunk in self.raw.blocks():
                    if offset + len(chunk) > len(self.raw):
                        raise ValueError('oversized checkpoint stream')
                    digest.update(chunk)
                    if os.pwrite(fd, chunk, start+offset) != len(chunk):
                        raise OSError('short checkpoint record body')
                    offset += len(chunk)
                if offset != len(self.raw):
                    raise ValueError('incomplete checkpoint stream')
                self.digest = digest.digest()
            else:
                view = memoryview(self.raw)
                for offset in range(0, len(view), 1 << 20):
                    chunk = view[offset:offset+(1 << 20)]
                    if os.pwrite(fd, chunk, start+offset) != len(chunk):
                        raise OSError('short checkpoint record body')
            offset = self.count*_LENGTH.size + self.index*_DETAIL.size
            detail = _DETAIL.pack(self.rank, start, self.digest)
            if os.pwrite(fd, detail, offset) != _DETAIL.size:
                raise OSError('short checkpoint record detail')
            self.raw = None
        finally:
            with _rank_guard:
                os.close(fd)


def write_rank_record(root, rank, raw):
    path = root / rank_pack(rank)
    with reserve_record(path, rank % RANK_WIDTH, RANK_WIDTH, rank, len(raw),
                        hashlib.sha256(raw).digest()) as (fd, start, _):
        if os.pwrite(fd, raw, start) != len(raw):
            raise OSError('short checkpoint rank record write')


def _record_range(record, rank, size, header=_HEADER):
    owner, start, length, checksum = record
    if owner != rank or start < header or not length or start + length > size:
        raise ValueError(f'invalid checkpoint rank range: {rank}')
    return start, length, checksum


def check_rank_pack(path, first, size):
    """The existing post-close vote ensures all slots are complete."""
    count = min(RANK_WIDTH, size-first)
    return check_records(path, RANK_WIDTH, [(first+i, b'') for i in range(count)])


def _split_record(tagged, detail):
    if tagged <= _LENGTH_TAG:
        raise ValueError('invalid checkpoint rank range length')
    owner, start, checksum = detail
    return owner, start, tagged - _LENGTH_TAG, checksum


def _directory_records(header, slots, count):
    if not 0 < count <= slots or len(header) != slots*_RECORD.size:
        raise ValueError('invalid checkpoint rank directory')
    if _LENGTH.unpack_from(header)[0] & _LENGTH_TAG:
        base = slots*_LENGTH.size
        if any(header[count*_LENGTH.size:base]) or any(header[base+count*_DETAIL.size:]):
            raise ValueError('invalid checkpoint rank directory padding')
        for i in range(count):
            yield _split_record(_LENGTH.unpack_from(header, i*_LENGTH.size)[0],
                                _DETAIL.unpack_from(header, base+i*_DETAIL.size))
    else:
        if any(header[count*_RECORD.size:]):
            raise ValueError('invalid checkpoint rank directory')
        yield from _RECORD.iter_unpack(header[:count*_RECORD.size])


_HASH_BLOCK = 1 << 20


def _parallel_hash(body_bytes, members):
    # Avoid thread setup for small files and per-update dispatch for tiny shards.
    return body_bytes >= max(8*_HASH_BLOCK, members*(64 << 10))


@contextmanager
def _hash_worker(enabled):
    if not enabled:
        yield None
        return
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint-sha') as pool:
        # Prime the worker without submitting any digest mutation. A job with
        # no spare threads can still perform the exact same serial check.
        try:
            pool.submit(lambda: None).result()
        except RuntimeError:
            pool = None
        yield pool


def _record_blocks(stream, start, info, *, limit=None):
    """Read contiguous bodies once. Only filesystem-reported holes imply zeros."""
    import errno
    fd = stream.fileno()
    end = info.st_size if limit is None else limit
    sparse = (hasattr(os, 'SEEK_HOLE') and hasattr(os, 'SEEK_DATA')
              and getattr(info, 'st_blocks', end)*512 < end)
    pos = start
    while pos < end:
        stop = end
        hole = False
        if sparse:
            try:
                boundary = os.lseek(fd, pos, os.SEEK_HOLE)
                if boundary == pos:
                    hole = True
                    try:
                        boundary = os.lseek(fd, pos, os.SEEK_DATA)
                    except OSError as exc:
                        if exc.errno != errno.ENXIO:
                            raise
                        boundary = end
                if not pos < boundary <= info.st_size:
                    raise ValueError('invalid checkpoint extent')
                stop = min(boundary, end)
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.ENXIO):
                    raise
                sparse = hole = False
            # Extent queries move the unbuffered descriptor.
            if not hole:
                stream.seek(pos)
        while pos < stop:
            size = min(_HASH_BLOCK, stop-pos)
            block = bytes(size) if hole else stream.read(size)
            if not block:
                raise ValueError('short checkpoint rank body')
            yield block
            pos += len(block)


_REFERENCE_LIMIT = 8 << 20


def _reuse_pass(leader_bytes, peer_bytes):
    # Both peers derive the same assignment from the sealed directory.
    return (64 << 10) <= peer_bytes <= leader_bytes <= _REFERENCE_LIMIT


def _buffered_blocks(stream, length):
    # The SHA worker can still own the previous block while we read the next.
    buffers = [memoryview(bytearray(_HASH_BLOCK)) for _ in range(2)]
    index = 0
    while length:
        block = buffers[index][:length]
        n = stream.readinto(block)
        if not n:
            raise ValueError('short checkpoint rank body')
        yield block[:n]
        index ^= 1
        length -= n


def _verify_run(stream, info, ranges, start, end, digest=None, originals=None, *, streamed=False):
    """Hash one contiguous physical run without rereading across member boundaries."""
    stream.seek(start)
    blocks = _buffered_blocks(stream, end-start) if streamed else _record_blocks(stream, start, info, limit=end)
    pos = start
    remaining = b''
    pending = None
    with _hash_worker(digest is not None and _parallel_hash(end-start, len(ranges))) as pool:
        for start, n, expected, key in ranges:
            if start != pos:
                raise ValueError('overlapping or missing checkpoint rank range')
            reference = originals.get(key) if originals is not None else None
            if reference is not None:
                raw, checksum = reference
                if checksum != expected or len(raw) != n:
                    raise ValueError('checkpoint rank checksum mismatch')
                source = memoryview(raw)
            member = hashlib.sha256(key) if key is not None and reference is None else None
            while n:
                if not remaining:
                    block = next(blocks, None)
                    if not block:
                        raise ValueError('short checkpoint rank body')
                    if pool is None:
                        if digest is not None:
                            digest.update(block)
                    else:
                        if pending is not None:
                            pending.result()
                        pending = pool.submit(digest.update, block)
                    remaining = block
                if len(remaining) <= n:
                    piece, remaining = remaining, b''
                else:
                    view = memoryview(remaining)
                    piece, remaining = view[:n], view[n:]
                if reference is not None:
                    if source[len(raw)-n:len(raw)-n+len(piece)] != piece:
                        raise ValueError('checkpoint rank checksum mismatch')
                elif member is not None:
                    member.update(piece)
                n -= len(piece)
                pos += len(piece)
            if member is not None and member.digest() != expected:
                raise ValueError('checkpoint rank checksum mismatch')
        if pending is not None:
            pending.result()
    if pos != end:
        raise ValueError('unexpected checkpoint rank data')


def check_local_records(path, slots, rank, first, keys, *, declared, paired=False):
    """Read only this producer's slots, then coalesce adjacent payloads."""
    keys = tuple(keys)
    count = len(keys)
    if not count or first < 0 or first+count > slots:
        raise ValueError('invalid checkpoint rank slot')
    with path.open('rb', buffering=0) as stream:
        info = os.fstat(stream.fileno())

        paired = paired and first == count and slots >= 3*count
        def column(layout, base):
            stream.seek(base + (0 if paired else first)*layout.size)
            length = count*layout.size*(2 if paired else 1)
            raw = stream.read(length)
            if len(raw) != length:
                raise ValueError('short checkpoint rank slot')
            return layout.iter_unpack(raw)

        # The pack publisher checks the actual format tag against the
        # selected writer. Peers never need to read slot zero.
        if declared:
            lengths = column(_LENGTH, 0)
            details = column(_DETAIL, slots*_LENGTH.size)
            records = (_split_record(n, detail) for (n,), detail in zip(lengths, details, strict=True))
        else:
            records = column(_RECORD, 0)
        if paired:
            records = list(records)
            leader_bytes = sum(item[2] for item in records[:count])
            records = records[count:]
            if _reuse_pass(leader_bytes, sum(item[2] for item in records)):
                return
        ranges = [(*_record_range(record, rank, info.st_size, slots*_RECORD.size), key)
                  for record, key in zip(records, keys, strict=True)]
        ranges.sort(key=lambda item: item[0])
        begin = end = 0
        for i, (start, size, _, _) in enumerate(ranges):
            if start < end:
                raise ValueError('overlapping checkpoint rank range')
            if i and start != end:
                _verify_run(stream, info, ranges[begin:i], ranges[begin][0], end)
                begin = i
            end = start+size
        _verify_run(stream, info, ranges[begin:], ranges[begin][0], end)


def check_records(path, slots, owners, *, local_rank=None, declared=None, pair_width=0, originals=None, streamed=False):
    header_size = slots * _RECORD.size
    count = len(owners)
    with path.open('rb', buffering=0) as stream:
        info = os.fstat(stream.fileno())
        length = info.st_size
        header = stream.read(header_size)
        if declared is not None and (len(header) != header_size or
                bool(_LENGTH.unpack_from(header)[0] & _LENGTH_TAG) != declared):
            raise ValueError('checkpoint directory layout mismatch')
        ranges = [(*_record_range(record, rank, length, header_size),
                   key if local_rank is None or rank == local_rank else None)
                  for (rank, key), record in zip(owners, _directory_records(header, slots, count), strict=True)]
        references = None
        if pair_width and count >= 3*pair_width:
            own = ranges[:pair_width]
            peer = ranges[pair_width:2*pair_width]
            if _reuse_pass(sum(r[1] for r in own), sum(r[1] for r in peer)):
                if not streamed and (not originals or any(key not in originals for _, _, _, key in own)):
                    raise ValueError('missing checkpoint verification reference')
                references = None if streamed else originals
                for i in range(pair_width, 2*pair_width):
                    ranges[i] = (*ranges[i][:3], owners[i][1])
        # Always validate every directory entry and hash the full file.
        # Only the distributed publication path assigns nonlocal member
        # digests to their producers. The serial path validates all members.
        digest = hashlib.sha256(header)
        ranges.sort(key=lambda item: item[0])
        _verify_run(stream, info, ranges, header_size, length, digest, references, streamed=streamed)
        if os.fstat(stream.fileno()).st_size != length:
            raise ValueError('unexpected checkpoint rank data')
        return digest.hexdigest()


def read_record_range(stream, index, slots, rank, *, length=None):
    def read_at(layout, offset):
        stream.seek(offset)
        raw = stream.read(layout.size)
        if len(raw) != layout.size:
            raise ValueError('short checkpoint rank slot')
        return layout.unpack(raw)

    if not 0 <= index < slots:
        raise ValueError('invalid checkpoint rank slot')
    first = read_at(_LENGTH, 0)[0]
    if first & _LENGTH_TAG:
        tagged = first if not index else read_at(_LENGTH, index*_LENGTH.size)[0]
        record = _split_record(tagged, read_at(_DETAIL, slots*_LENGTH.size + index*_DETAIL.size))
    else:
        record = read_at(_RECORD, index*_RECORD.size)
    if length is None:
        length = os.fstat(stream.fileno()).st_size
    return _record_range(record, rank, length, slots*_RECORD.size)


def read_rank_record(root, rank, *, length_only=False):
    with (root / rank_pack(rank)).open('rb', buffering=0) as stream:
        start, n, checksum = read_record_range(stream, rank % RANK_WIDTH, RANK_WIDTH, rank)
        if length_only:
            return n
        stream.seek(start)
        raw = stream.read(n)
        if len(raw) != n or hashlib.sha256(raw).digest() != checksum:
            raise ValueError(f'checkpoint rank checksum mismatch: {rank}')
        return raw


def rank_indexes_present(contains, ranks):
    if contains(rank_pack(0)):
        return all(contains(rank_pack(i)) for i in range(0, ranks, RANK_WIDTH))
    return all(contains(f'rank-{i}.json') for i in range(ranks))


def decode_block(line, rank):
    """A block contains the members of one rank, without the enclosing braces."""
    # A tab marks a member whose physical index is listed by the block leader.
    member = line.startswith(b'\t')
    if member:
        if rank % RANK_WIDTH == 0:
            raise ValueError('missing checkpoint rank pack')
        line = line[1:]
        if line == b'\n':
            return []
    if not line.endswith(b'\n') or bool(rank) != line.startswith(b','):
        raise ValueError('invalid checkpoint block delimiter')
    pairs = json.loads(b'{' + line[int(rank != 0):] + b'}', object_pairs_hook=list)
    indexes = [name for name, _ in pairs if name in (f'rank-{rank}.json', rank_pack(rank))]
    if (len(indexes) != int(not member)
            or (rank % RANK_WIDTH and rank_pack(rank) in indexes)):
        raise ValueError(f'missing checkpoint rank index for rank={rank}')
    return pairs


RANGE_PREFIX = b'"file_ranges":"'
RANGE_WIDTH = 96


def _slot(start, length, digest):
    return f'{start:016x}{length:016x}{digest.hex()}'.encode('ascii')


def _entries(line, rank):
    from .checkpointing import _files
    pairs = decode_block(line, rank)
    _files([name for name, _ in pairs])
    for name, sha in pairs:
        if name not in ('frames.json', f'frames-{rank}.bin', f'rank-{rank}.json', f'field-{rank}.bin', f'field-spatial-{rank}.bin',
                        f'electronic-{rank}.zip', f'electronic-{rank}.group', f'field-{rank}.pack', rank_pack(rank)):
            if (not name.startswith((f'worker-{rank}-point-', f'electronic-{rank}-point-'))
                    and not re.fullmatch(rf'frames-{rank}-part-[1-9][0-9]*[.]bin', name)):
                raise ValueError(f'checkpoint block owner differs: rank={rank}')
        if not isinstance(sha, str) or len(sha) != 64 or any(ch not in '0123456789abcdef' for ch in sha):
            raise ValueError('checkpoint checksum mismatch: ' + name)
    return pairs


def verify_extent(path, report, base, *, observe=None):
    """Verify only this closed extent, then populate its fixed-width JSON index slots."""
    from stat import S_ISREG
    _, first, last, start, end, expected = report
    digest = hashlib.sha256()
    slots = bytearray()
    count = frames = 0
    with path.open('rb') as stream:
        stream.seek(start)
        for rank in range(first, last + 1):
            offset = stream.tell()
            line = stream.readline(end - offset)
            digest.update(line)
            for name, _ in _entries(line, rank):
                info = (path.parent / name).lstat()
                if not S_ISREG(info.st_mode):
                    raise ValueError('invalid checkpoint payload: ' + name)
                if observe is not None:
                    observe(name, info)
                count += 1
                frames += name == 'frames.json'
            slots.extend(_slot(offset, len(line), hashlib.sha256(line).digest()))
        offset = stream.tell()
    if offset != end or digest.digest() != expected:
        raise ValueError(f'checkpoint extent checksum mismatch: ranks={first}-{last}')
    with path.open('r+b', buffering=0) as stream:
        stream.seek(base + first * RANGE_WIDTH)
        if stream.write(slots) != len(slots):
            raise OSError('short checkpoint range write')
        stream.seek(base + first * RANGE_WIDTH)
        if stream.read(len(slots)) != slots:
            raise ValueError('checkpoint range index mismatch')
    return count, frames


def _stamp(stream):
    info = os.fstat(stream.fileno())
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def scheduled_manifest_digest(stream, end, ranks):
    """Hash the inventory and reproduce the slots already verified by writers.

    Cache a small inventory, otherwise make two bounded passes over it. Neither
    pass reads the range table or decodes JSON. The caller hashes the tail.
    """
    from io import BytesIO
    if end <= len(BLOCK_PREFIX) or ranks < 1:
        raise ValueError('invalid checkpoint inventory bounds')
    stream.seek(0)
    digest = hashlib.sha256()
    remaining = end
    while remaining:
        data = stream.read(min(remaining, 4 << 20))
        if not data:
            raise ValueError('truncated checkpoint inventory')
        digest.update(data)
        remaining -= len(data)
    digest.update(b'},\n' + RANGE_PREFIX)
    source = BytesIO(data) if len(data) == end else stream
    source.seek(len(BLOCK_PREFIX))
    offset = len(BLOCK_PREFIX)
    empty_suffix = _slot(0, 2, hashlib.sha256(b'\t\n').digest())[16:]
    for _ in range(ranks):
        if offset >= end:
            raise ValueError('short checkpoint inventory')
        line = source.readline(end-offset)
        if not line.endswith(b'\n'):
            raise ValueError('invalid checkpoint inventory line')
        if line == b'\t\n':
            digest.update(b'%016x' % offset + empty_suffix)
        else:
            digest.update(_slot(offset, len(line), hashlib.sha256(line).digest()))
        offset += len(line)
    if offset != end:
        raise ValueError('checkpoint inventory rank count differs')
    digest.update(b'",\n')
    return digest


def _scan_fixed_blocks(stream, index, digest, *, collect=False):
    """Bind every slot to the original bytes without building two per-file SQL tables."""
    if stream.read(len(BLOCK_PREFIX)) != BLOCK_PREFIX:
        raise ValueError('invalid checkpoint block prefix')
    digest.update(BLOCK_PREFIX)
    expected = hashlib.sha256()
    ranks = 0
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line:
            raise ValueError('unterminated checkpoint inventory')
        digest.update(line)
        if line == b'},\n':
            break
        if collect and (line != b'\t\n' or ranks % RANK_WIDTH == 0):
            for name, sha in _entries(line, ranks):
                index.add(name, sha)
        expected.update(_slot(start, len(line), hashlib.sha256(line).digest()))
        ranks += 1
    if stream.read(len(RANGE_PREFIX)) != RANGE_PREFIX:
        # Earlier block manifests have no direct lookup table.
        stream.seek(0)
        return False
    digest.update(RANGE_PREFIX)
    index.range_base = stream.tell()
    actual = hashlib.sha256()
    remaining = ranks * RANGE_WIDTH
    while remaining:
        chunk = stream.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise ValueError('truncated checkpoint range index')
        actual.update(chunk)
        digest.update(chunk)
        remaining -= len(chunk)
    if actual.digest() != expected.digest():
        raise ValueError('checkpoint range index mismatch')
    if stream.read(3) != b'",\n':
        raise ValueError('invalid checkpoint range terminator')
    digest.update(b'",\n')
    index.blocks = ranks
    return True


def inventory_summary(names):
    """Order-independent count and additive SHA-256 fingerprint of exact filenames."""
    count = frames = total = 0
    for name in names:
        count += 1
        frames += name == 'frames.json'
        total += int.from_bytes(hashlib.sha256(name.encode('utf-8')).digest(), 'big')
    return count, frames, total % (1 << 256)


def verify_inventory_summary(expected, summaries):
    count = frames = total = 0
    for n, frame_count, fingerprint in summaries:
        count += n
        frames += frame_count
        total += fingerprint
    if frames != 1 or (count, frames, total % (1 << 256)) != expected:
        raise ValueError('checkpoint file inventory mismatch')


def read_blocks(stream, index, digest):
    """Check the embedded directory against the exact bytes hashed for this manifest."""
    if stream.read(len(BLOCK_PREFIX)) != BLOCK_PREFIX:
        raise ValueError('invalid checkpoint block prefix')
    digest.update(BLOCK_PREFIX)
    index.db.execute('CREATE TABLE blocks(rank INTEGER PRIMARY KEY, start INTEGER, length INTEGER, sha BLOB)')
    index.blocks = 0
    while True:
        offset = stream.tell()
        line = stream.readline()
        digest.update(line)
        if line == b'},\n':
            break
        rank = index.blocks
        for name, sha in _entries(line, rank):
            index.add(name, sha)
        index.db.execute('INSERT INTO blocks VALUES (?,?,?,?)',
                         (rank, offset, len(line), hashlib.sha256(line).digest()))
        index.blocks += 1
    # BufferedReader.peek can return fewer bytes than requested at a buffer boundary.
    boundary = stream.tell()
    if stream.read(len(RANGE_PREFIX)) == RANGE_PREFIX:
        digest.update(RANGE_PREFIX)
        index.range_base = stream.tell()
        for start, length, checksum in index.db.execute('SELECT start,length,sha FROM blocks ORDER BY rank'):
            slot = stream.read(RANGE_WIDTH)
            if slot != _slot(start, length, checksum):
                raise ValueError('checkpoint range index mismatch')
            digest.update(slot)
        tail = stream.read(3)
        if tail != b'",\n':
            raise ValueError('invalid checkpoint range terminator')
        digest.update(tail)
    else:
        stream.seek(boundary)


def _manifest_stream(root):
    # Direct verification shares one open handle for both slot and payload reads.
    return nullcontext(root) if hasattr(root, 'read') else (root / 'complete.json').open('rb')


def local_ranges(root, locator, rank, size, ranks, *, assigned=None):
    base, stamp = locator
    ranges = []
    with _manifest_stream(root) as stream:
        if _stamp(stream) != stamp:
            raise ValueError('checkpoint manifest changed before range lookup')
        for old in (range(rank, ranks, size) if assigned is None else assigned):
            if type(old) is not int or not 0 <= old < ranks:
                raise ValueError('invalid checkpoint range owner')
            stream.seek(base + old * RANGE_WIDTH)
            slot = stream.read(RANGE_WIDTH)
            start, length = int(slot[:16], 16), int(slot[16:32], 16)
            checksum = bytes.fromhex(slot[32:].decode('ascii'))
            if (len(checksum) != 32 or start < len(BLOCK_PREFIX) or length < 1
                    or start + length > base - len(RANGE_PREFIX) - 3):
                raise ValueError('invalid checkpoint range')
            ranges.append((old, start, length, checksum))
        if _stamp(stream) != stamp:
            raise ValueError('checkpoint manifest changed during range lookup')
    return ranges


def load_ranges(root, ranges, stamp=None):
    entries = []
    with _manifest_stream(root) as stream:
        if stamp is not None and _stamp(stream) != stamp:
            raise ValueError('checkpoint manifest changed before block read')
        for rank, start, length, digest in ranges:
            stream.seek(start)
            line = stream.read(length)
            if len(line) != length or hashlib.sha256(line).digest() != digest:
                raise ValueError(f'checkpoint block checksum mismatch: rank={rank}')
            entries.extend(_entries(line, rank))
        if stamp is not None and _stamp(stream) != stamp:
            raise ValueError('checkpoint manifest changed during block read')
    return entries


class FileIndex(dict):
    """JSON writer view over a private temporary B-tree, ordered by filename."""

    def __init__(self, stack):
        import sqlite3
        self.db = sqlite3.connect('')
        stack.callback(self.db.close)
        self.db.execute('CREATE TABLE files(name TEXT PRIMARY KEY, sha BLOB, owner INTEGER) WITHOUT ROWID')
        self.blocks = self.range_base = None
        self.count = 0

    def __len__(self):
        return self.count

    def items(self):
        for name, digest in self.db.execute('SELECT name,sha FROM files ORDER BY name'):
            yield name, digest.hex()

    def add(self, name, checksum, owner=None):
        if (not isinstance(name, str) or not name or Path(name).name != name
                or name in ('.', '..', 'complete.json', 'complete.tmp')):
            raise ValueError('invalid checkpoint filename')
        if (not isinstance(checksum, str) or len(checksum) != 64
                or any(ch not in '0123456789abcdef' for ch in checksum)):
            raise ValueError('checkpoint checksum mismatch: ' + name)
        cursor = self.db.execute('INSERT OR IGNORE INTO files VALUES (?,?,?)',
                                 (name, bytes.fromhex(checksum), owner))
        if not cursor.rowcount:
            raise ValueError('duplicate checkpoint hash: ' + name)
        self.count += 1

    def contains(self, name):
        return self.db.execute('SELECT 1 FROM files WHERE name=?', (name,)).fetchone() is not None

    def _note_pack(self, name):
        if self.pack_names is not None and (
                (name.startswith('field-') and name.endswith('.pack')) or
                (name.startswith('electronic-') and name.endswith('.group'))):
            self.pack_names.add(name)

    pack_names = None

    def distributed_directory(self, root, ranks, repartition):
        if type(ranks) is not int or ranks <= 0 or self.blocks != ranks:
            raise ValueError('checkpoint block count differs')
        packed = legacy = 0
        def observed():
            nonlocal packed, legacy
            with os.scandir(root) as entries:
                for entry in entries:
                    name = entry.name
                    if name == 'complete.json':
                        continue
                    self._note_pack(name)
                    if name.startswith('ranks-') and name.endswith('.pack'):
                        packed += 1
                    if name.startswith('rank-') and name.endswith('.json'):
                        legacy += 1
                    if repartition and name.startswith(('field-', 'worker-', 'electronic-')):
                        self.db.execute('INSERT INTO files(name) VALUES (?)', (name,))
                    yield name
        summary = inventory_summary(observed())
        if summary[1] != 1 or (packed, legacy) not in ((0, ranks), ((ranks+RANK_WIDTH-1)//RANK_WIDTH, 0)):
            raise ValueError('missing rank checkpoint or frames.json')
        return summary

    def check_directory(self, root, ranks, *, reading, pending=False):
        if type(ranks) is not int or ranks < 1:
            raise ValueError('invalid checkpoint rank count')
        if self.blocks is not None and self.blocks != ranks:
            raise ValueError('checkpoint block count differs')
        if not self.contains('frames.json') or not rank_indexes_present(self.contains, ranks):
            raise ValueError('missing rank checkpoint or frames.json')
        seen = 0
        with os.scandir(root) as entries:
            for entry in entries:
                if (reading and entry.name == 'complete.json') or (pending and entry.name == 'complete.tmp'):
                    continue
                self._note_pack(entry.name)
                if not self.contains(entry.name):
                    raise ValueError('checkpoint file inventory mismatch')
                seen += 1
        if seen != self.count:
            raise ValueError('checkpoint file inventory mismatch')

    def assign(self, size):
        if self.blocks is not None:
            self.size = size
            return
        self.db.execute('CREATE INDEX by_owner ON files(owner,name)')
        self.db.execute('CREATE TABLE shards(rank INTEGER, name TEXT, PRIMARY KEY(rank,name)) WITHOUT ROWID')
        self.db.execute('INSERT INTO shards SELECT (row_number() OVER (ORDER BY name)-1) % ?, name FROM files',
                        (size,))

    def packet(self, rank):
        if self.blocks is not None:
            ranges = [self.db.execute('SELECT * FROM blocks WHERE rank=?', (old,)).fetchone()
                      for old in range(rank, self.blocks, self.size)]
            return [dict(ranges=ranges), []]
        shard = list(self.db.execute(
            'SELECT s.name,f.sha FROM shards s CROSS JOIN files f ON f.name=s.name '
            'WHERE s.rank=? ORDER BY s.name', (rank,)))
        names = [name for name, in self.db.execute('SELECT name FROM files WHERE owner=? ORDER BY name', (rank,))]
        return [shard, names]


class _SavedRows(list):
    """Stream saved compatibility rows in JSON order or retrieve a single donor."""
    def __init__(self, db, values):
        from .config import _copy_json
        self.db = db
        db.execute('CREATE TABLE participants(rank INTEGER PRIMARY KEY, value TEXT)')
        self.count = 0
        self.ranks_valid = True
        for value in values:
            if (not isinstance(value, dict) or type(value.get('rank')) is not int
                    or value['rank'] != self.count):
                self.ranks_valid = False
            encoded = json.dumps(_copy_json(value), sort_keys=True, allow_nan=False, separators=(',', ':'))
            db.execute('INSERT INTO participants VALUES (?,?)', (self.count, encoded))
            self.count += 1

    def record_digest(self, record):
        """Hash canonical row text directly, preserving JSON types and array order."""
        encoder = json.JSONEncoder(sort_keys=True, separators=(',', ':'), allow_nan=False)
        digest = hashlib.sha256(b'{')
        for i, key in enumerate(sorted(record)):
            if i:
                digest.update(b',')
            digest.update(encoder.encode(key).encode('ascii') + b':')
            if key == 'participants':
                digest.update(b'[')
                for rank, value in self.db.execute('SELECT rank,value FROM participants ORDER BY rank'):
                    if rank:
                        digest.update(b',')
                    digest.update(value.encode('ascii'))
                digest.update(b']')
            else:
                for chunk in encoder.iterencode(record[key]):
                    digest.update(chunk.encode('ascii'))
        digest.update(b'}')
        return digest.digest()

    def __len__(self):
        return self.count

    def __iter__(self):
        for value, in self.db.execute('SELECT value FROM participants ORDER BY rank'):
            yield json.loads(value)

    def __getitem__(self, rank):
        item = self.db.execute('SELECT value FROM participants WHERE rank=?', (rank,)).fetchone()
        if item is None:
            raise IndexError(rank)
        return json.loads(item[0])


class _Reader:
    """Decode one JSON value at a time, hashing the original UTF-8 bytes once."""
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.decoder = json.JSONDecoder()
        self.utf8 = codecs.getincrementaldecoder('utf-8')()
        self.buffer = ''
        self.pos = 0
        self.eof = False

    def fill(self):
        block = self.stream.read(max(65536, len(self.buffer) - self.pos))
        self.digest.update(block)
        self.eof = not block
        self.buffer = self.buffer[self.pos:] + self.utf8.decode(block, final=self.eof)
        self.pos = 0

    def peek(self):
        while True:
            while self.pos < len(self.buffer):
                char = self.buffer[self.pos]
                if char not in ' \r\n\t':
                    return char
                self.pos += 1
            if self.eof:
                return ''
            self.fill()

    def take(self, char):
        if self.peek() != char:
            raise json.JSONDecodeError('expected ' + char, self.buffer, self.pos)
        self.pos += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
            except json.JSONDecodeError:
                if self.eof:
                    raise
            else:
                # A number may continue across a block boundary.
                if self.eof or (end < len(self.buffer) and self.buffer[end] in ' \r\n\t,}:'):
                    self.pos = end
                    return value
            self.fill()

    def array(self):
        self.take('[')
        if self.peek() != ']':
            while True:
                yield self.value()
                if self.peek() != ',':
                    break
                self.take(',')
        self.take(']')

    def keys(self, opened=False):
        if not opened:
            self.take('{')
        if self.peek() != '}':
            while True:
                if self.peek() != '"':
                    raise json.JSONDecodeError('expected key', self.buffer, self.pos)
                key = self.value()
                self.take(':')
                yield key
                if self.peek() != ',':
                    break
                self.take(',')
        self.take('}')


def read_index(root, index, repartition, *, distributed=False):
    from .checkpointing import _files
    metadata = {}
    found = False
    with (root / 'complete.json').open('rb') as stream:
        stamp = _stamp(stream)
        reader = _Reader(stream)
        if stream.peek(len(BLOCK_PREFIX)).startswith(BLOCK_PREFIX):
            if not distributed or not _scan_fixed_blocks(stream, index, reader.digest):
                reader.digest = hashlib.sha256()
                read_blocks(stream, index, reader.digest)
            metadata['file_blocks'] = 1
            found = True
        for key in reader.keys(opened=found):
            if key in metadata or (key == 'files' and found) or (key == 'file_ranges' and index.range_base is not None):
                raise ValueError('duplicate checkpoint manifest key: ' + key)
            if key == 'compatibility' and reader.peek() == '{':
                from .config import _copy_json
                saved = {}
                for field in reader.keys():
                    if field in saved:
                        raise ValueError('duplicate checkpoint compatibility key: ' + field)
                    if field == 'participants':
                        saved[field] = _SavedRows(index.db, reader.array())
                    elif field == 'group_declarations':
                        saved[field] = [_copy_json(body) for body in reader.array()]
                    else:
                        saved[field] = _copy_json(reader.value())
                metadata[key] = saved
                continue
            if key != 'files':
                metadata[key] = reader.value()
                continue
            found = True
            for name in reader.keys():
                owner = None
                if not repartition:
                    _files([name])
                    kind, _, tail = name.partition('-')
                    number = tail.split('-', 1)[0].partition('.')[0]
                    if kind in ('field', 'worker', 'electronic') and number.isdecimal() and len(number) <= 18:
                        owner = int(number)
                index.add(name, reader.value(), owner)
        if reader.peek():
            raise ValueError('trailing checkpoint manifest data')
        if _stamp(stream) != stamp:
            raise ValueError('checkpoint manifest changed during index read')
        index.stamp = stamp
    if metadata.get('schema') != 'salmonpy.native-direct/4':
        raise ValueError('checkpoint input/library/topology mismatch: expected salmonpy.native-direct/4')
    from .checkpointing import _decode_disk_compatibility
    _decode_disk_compatibility(metadata)
    if not found or (not index and not (distributed and index.range_base is not None)):
        raise ValueError('invalid checkpoint inventory')
    return metadata, reader.digest.hexdigest()

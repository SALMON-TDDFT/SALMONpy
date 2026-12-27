"""mpirun -np 16 python -B -m mpi4py tools/check_checkpoint_hash_chain_mpi.py

Pass --portable to compare capacity-based selection with fixed chains.
Use --scalar /absolute/path/to/audited-library for the independent C99
native/checkpoint_sha256.c transform versus the production single-reader hash.
Use --arm LIB for the same source compiled with -DCHECKPOINT_ARM on SHA2 hardware.
Synthetic benchmark only. Local adapter requires OpenSSL SHA256_CTX as in sha.h.
The raw chain baseline also requires identical ABI on all ranks. Never load a context from disk or an untrusted peer.
"""
import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from struct import Struct
import sys
import tempfile

from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _checkpoint_inventory as inv, _coupled_checkpoint as cp

world = MPI.COMM_WORLD
rank = world.rank
MiB = 1 << 20
# OpenSSL sha.h: h[8], Nl, Nh, data[16], num, md_len.
Context = c.c_uint32 * 28
if sys.argv[1:2] not in (['--scalar'], ['--arm']):
    import _hashlib
    lib = c.CDLL(_hashlib.__file__)
    init, update, final = lib.SHA256_Init, lib.SHA256_Update, lib.SHA256_Final
    init.argtypes = [c.c_void_p]
    update.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
    final.argtypes = [c.c_void_p, c.c_void_p]


# At a 64-byte boundary no buffered bytes need to cross the wire.
# Big-endian processed byte count followed by the eight SHA-256 state words.
STATE = Struct('!Q8I')


def encode(ctx):
    bits = ctx[8] | (ctx[9] << 32)
    if ctx[26] or ctx[27] != 32 or bits % 512:
        raise ValueError('unaligned SHA256 state')
    return STATE.pack(bits // 8, *ctx[:8])


def decode(ctx, packet, offset):
    count, *words = STATE.unpack(packet)
    if count != offset or count % 64 or count >= 1 << 61:
        raise ValueError('invalid SHA256 offset')
    ctx[:8] = words
    ctx[8], ctx[9] = (count << 3) & 0xffffffff, count >> 29


from salmonpy._checkpoint_sha import INITIAL, arm_sha2, block_segment


def select(size):
    # Target at least one MiB per participant, limited to this 16-rank job.
    return max(n for n in (1, 2, 4, 8, 16) if n == 1 or size >= n*MiB)


def conservative(size):
    # Keep two readers from 2 MiB, then require 4 MiB per rank for wider chains.
    return min(select(size), max(2, select(size // 4)))


def fixture(path, payload):
    for owner in range(16):
        block = bytes([owner + 1]) * (payload // 64)
        tail = block[:owner + 1]
        h = sha256(f'worker-{owner}-point-1.bin'.encode())
        with inv.reserve_records(path, owner, 16, owner, [4*len(block) + len(tail)]) as (fd, pos, finish):
            for part in (block, block, block, block, tail):
                if os.pwrite(fd, part, pos) != len(part):
                    raise OSError('short fixture write')
                pos += len(part)
                h.update(part)
            finish([h.digest()])
    return cp._hash_checkpoint_file(path)


def read(path, stamp, start, length):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if cp._payload_stamp(os.fstat(fd)) != stamp:
            raise ValueError('changed pack')
        data = os.pread(fd, length, start)
        if len(data) != length:
            raise ValueError('short read')
        return data
    finally:
        os.close(fd)


def trial(path, expected, size, mode, n, corrupt):
    if mode in ('auto', 'conservative'):
        n = select(size) if mode == 'auto' else conservative(size)
        mode = 'serial' if n == 1 else 'portable'
    width = size // n // 64 * 64
    last = size - (n-1)*width
    length = (last if rank == n-1 else width) if rank < n else 0
    stamp = cp._payload_stamp(path.lstat())
    hashed = sent = 0
    result = error = None
    world.Barrier()
    start = MPI.Wtime()
    if mode == 'serial':
        if not rank:
            result, hashed = cp._hash_checkpoint_file(path, stamp)
    else:
        data = None
        try:
            if length:
                data = read(path, stamp, rank*width, length)
        except (OSError, ValueError) as exc:
            error = str(exc)
        # Drain the scheduled messages even on read failure. Reject at the vote.
        if length and data is None:
            data = bytes(length)
        if mode == 'gather':
            if not rank:
                h = sha256(data)
                del data
                buf = bytearray(last)
                for peer in range(1, n):
                    view = memoryview(buf)[:last if peer == n-1 else width]
                    world.Recv([view, MPI.BYTE], peer, 41)
                    h.update(view)
                result, hashed = h.hexdigest(), size
            elif length:
                world.Send([data, MPI.BYTE], 0, 41)
                sent = length
        elif length and mode in ('scalar', 'arm'):
            packet = bytearray(STATE.pack(0, *INITIAL))
            if rank:
                world.Recv([packet, MPI.BYTE], rank-1, 42)
            try:
                packet = block_segment(blocks, packet, rank*width, data, rank == n-1)
            except ValueError as exc:
                error = str(exc)
                packet = STATE.pack(rank*width + length, *INITIAL)
            hashed = length
            if rank == n-1:
                result = packet[8:].hex()
            else:
                if not rank and corrupt in ('offset', 'word'):
                    packet = bytearray(packet)
                    packet[7 if corrupt == 'offset' else 8] ^= 1
                world.Send([packet, MPI.BYTE], rank+1, 42)
                sent = len(packet)
        elif length:
            ctx = Context()
            wire = [memoryview(ctx).cast('B'), MPI.BYTE]
            if init(ctx) != 1:
                raise RuntimeError('SHA256_Init')
            if rank and mode == 'portable':
                packet = bytearray(STATE.size)
                world.Recv([packet, MPI.BYTE], rank-1, 42)
                try:
                    decode(ctx, packet, rank*width)
                except ValueError as exc:
                    # Propagate a valid-length placeholder and drain all peers.
                    error = str(exc)
                    decode(ctx, STATE.pack(rank*width, *([0]*8)), rank*width)
            elif rank:
                world.Recv(wire, rank-1, 42)
            if ctx[26] or ctx[27] != 32 or (ctx[8] + (ctx[9] << 32)) != rank*width*8:
                raise ValueError('unexpected SHA256 context or offset')
            if update(ctx, data, length) != 1:
                raise RuntimeError('SHA256_Update')
            hashed = length
            if rank < n-1:
                if mode == 'portable':
                    packet = bytearray(encode(ctx))
                    if not rank and corrupt in ('offset', 'word'):
                        packet[7 if corrupt == 'offset' else 8] ^= 1
                    wire = [packet, MPI.BYTE]
                world.Send(wire, rank+1, 42)
                sent = len(wire[0])
            else:
                digest = c.create_string_buffer(32)
                if final(digest, ctx) != 1:
                    raise RuntimeError('SHA256_Final')
                result = digest.raw.hex()
    if result is not None and result != expected:
        error = 'checksum mismatch'
    if stamp != cp._payload_stamp(path.lstat()):
        error = 'changed during hashing'
    failure = None
    try:
        cp._agree_checkpoint(world, world, error, expected)
    except ValueError as exc:
        failure = str(exc)
    elapsed = MPI.Wtime()-start
    rows = world.allgather((elapsed, length, hashed, sent, result, failure))
    assert sum(r[1] for r in rows) == sum(r[2] for r in rows) == size
    assert len({r[5] for r in rows}) == 1
    values = [r[4] for r in rows if r[4] is not None]
    assert len(values) == 1
    if corrupt == 'offset':
        assert failure and 'invalid SHA256 offset' in failure
    elif corrupt:
        assert failure and 'checksum mismatch' in failure and values[0] != expected
    else:
        assert not failure and values == [expected]
    return max(r[0] for r in rows)*1000, max(r[1] for r in rows), max(r[2] for r in rows), sum(r[3] for r in rows)


def main():
    if world.size != 16 or not __debug__:
        raise RuntimeError('requires 16 ranks and assertions')
    if len(sys.argv) == 3 and sys.argv[1] in ('--scalar', '--arm'):
        if sys.argv[1] == '--arm' and not all(world.allgather(arm_sha2())):
            raise RuntimeError('ARM SHA2 unavailable on one or more ranks')
        global blocks
        blocks = c.CDLL(str(Path(sys.argv[2]).resolve(strict=True))).checkpoint_sha_blocks
        blocks.argtypes = [c.POINTER(c.c_uint32), c.c_char_p, c.c_size_t]
        blocks.restype = None
        for length in range(193):
            raw = bytes(range(length))
            split = length//64*64
            packet = block_segment(blocks, STATE.pack(0, *INITIAL), 0, raw[:split], False)
            assert block_segment(blocks, packet, split, raw[split:], True)[8:] == sha256(raw).digest()
        for payload in (MiB//4, 4*MiB, 16*MiB, 64*MiB):
            compare(payload, False, backend=sys.argv[1][2:])
    elif sys.argv[1:] == ['--portable']:
        # Exercise counter carry without allocating a 512 MiB fixture.
        ctx = Context()
        assert init(ctx) == 1
        count = (1 << 29) + 64
        packet = count.to_bytes(8, 'big') + bytes(range(32))
        decode(ctx, packet, count)
        assert ctx[8:10] == [512, 1] and ctx[0] == 0x00010203 and encode(ctx) == packet
        for n in (2, 4, 8, 16):
            assert select(n*MiB-1) == n//2 and select(n*MiB) == n
        for payload in (MiB//4, 2*MiB, 4*MiB, 8*MiB, 16*MiB, 64*MiB):
            compare(payload, True)
    elif len(sys.argv) == 1:
        compare(64*MiB, False)
    else:
        raise ValueError('expected --arm LIB, --scalar LIB, --portable or no arguments')


def compare(payload, portable, *, backend=None):
    root = Path(world.bcast(tempfile.mkdtemp(dir='/tmp', prefix='hashchain-') if not rank else None))
    path = root/cp._group_file(0)
    expected, size = world.bcast(fixture(path, payload) if not rank else None)
    inode = path.stat().st_ino
    modes = [('serial', 1), ('gather', 16), ('chain', 4), ('chain', 16)]
    if portable:
        selected = select(size)
        assert world.allgather(selected) == [selected]*16
        modes = [('serial', 1), ('chain', 16)] + [('portable', n) for n in (2, 4, 8, 16)]
        smaller = conservative(size)
        assert world.allgather(smaller) == [smaller]*16
        modes.extend([('auto', selected), ('conservative', smaller)])
        if not rank:
            print('payload_B', payload, 'selected', selected, flush=True)
    if backend:
        modes = [('serial', 1), (backend, 1), (backend, 4), (backend, 16)]
        if not rank:
            print('payload_B', payload, flush=True)
    timings = {key: [] for key in modes}
    for run in range(10):
        i = run % len(modes)
        for key in modes[i:] + modes[:i]:
            ms, reads, hashes, network = trial(path, expected, size, *key, False)
            if key[0] in ('auto', 'portable', 'conservative', 'scalar', 'arm'):
                assert network == (key[1]-1)*STATE.size
            if run:
                timings[key].append(ms)
            if run == 9 and not rank:
                print(*key, 'median_ms', round(median(timings[key]), 3), 'peak_read_B', reads,
                      'peak_hash_B', hashes, 'extra_payload_B', network, flush=True)
    if portable or backend:
        for fault in ('offset', 'word'):
            trial(path, expected, size, backend or 'portable', 16, fault)
        if not rank:
            print('PASS wire offset and state corruption x 16 rejections')
    # Isolate each fault in the new fixture, including the short tail.
    for offset in (size-1, size//16//64*64, 0):
        if not rank:
            with path.open('r+b') as stream:
                stream.seek(offset)
                byte = stream.read(1)
                stream.seek(offset)
                stream.write(bytes([byte[0] ^ 1]))
        world.Barrier()
        for key in modes:
            trial(path, expected, size, *key, True)
        assert list(root.iterdir()) == [path] and path.stat().st_ino == inode
        if not rank:
            with path.open('r+b') as stream:
                stream.seek(offset)
                stream.write(byte)
            assert cp._hash_checkpoint_file(path) == (expected, size)
            print('PASS offset', offset, len(modes), 'modes x 16 rejections')
        world.Barrier()
    if not rank:
        print('PASS', path, size, expected, 'one pack inode')


if __name__ == '__main__':
    main()

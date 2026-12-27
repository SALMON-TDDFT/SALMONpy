"""Bounded SHA-256 reader teams for large coupled checkpoint payloads."""
import ctypes as c
import os
import sys
from struct import Struct

STATE = Struct('!Q8I')
MIN_BYTES = 16 << 20
CHUNK = 4 << 20
TEAM = 16

INITIAL = (0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
           0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19)


def block_segment(blocks, packet, offset, data, last):
    count, *words = STATE.unpack(packet)
    end = offset + len(data)
    if count != offset or offset % 64 or end >= 1 << 61 or (not last and end % 64):
        raise ValueError('invalid SHA256 offset')
    state = (c.c_uint32 * 8)(*words)
    blocks(state, data, len(data)//64)
    if last:
        tail = data[len(data)//64*64:] + b'\x80' + bytes((55-end) % 64) + (end*8).to_bytes(8, 'big')
        blocks(state, tail, len(tail)//64)
    return STATE.pack(end, *state)


def arm_sha2():
    import platform
    if platform.machine().lower() not in ('arm64', 'aarch64'):
        return False
    libc = c.CDLL(None)
    if sys.platform == 'darwin':
        flag = c.c_int()
        length = c.c_size_t(c.sizeof(flag))
        return (libc.sysctlbyname(b'hw.optional.arm.FEAT_SHA256', c.byref(flag),
                                  c.byref(length), None, 0) == 0 and flag.value == 1)
    if sys.platform == 'linux' and hasattr(libc, 'getauxval'):
        libc.getauxval.restype = c.c_ulong
        return bool(libc.getauxval(16) & (1 << 6))  # AT_HWCAP, AArch64 HWCAP_SHA2
    return False


def _backend():
    from ._material_handles import default_kernel_api
    if not arm_sha2():
        return None
    transform = default_kernel_api().library.checkpoint_sha_blocks
    transform.argtypes = [c.POINTER(c.c_uint32), c.c_char_p, c.c_size_t]
    transform.restype = None
    return transform


def _plan(offers):
    if any(row is None for row in offers.values()):
        return None
    owner = max(offers, key=lambda r: offers[r][0])
    size, name, digest, _ = offers[owner]
    if size < MIN_BYTES or size >= 1 << 61:
        return None
    helpers = sorted((r for r in offers if r != owner and offers[r][3] <= size//4),
                     key=lambda r: offers[r][3])
    for n in (16, 8, 4, 2):
        if len(helpers) >= n-1 and size >= CHUNK*n:
            return (owner, *helpers[:n-1]), name, digest, size
    return None


def _part(path, stamp, start, length):
    from ._coupled_checkpoint import _payload_stamp
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if _payload_stamp(os.fstat(fd)) != stamp:
            raise ValueError('checkpoint changed before segment read')
        data = os.pread(fd, length, start)
        if len(data) != length:
            raise ValueError('short checkpoint segment')
        return data
    finally:
        os.close(fd)


def _chain(comm, root, plan, blocks, stamps):
    from ._coupled_checkpoint import _payload_stamp, _payload_stat, _STAMP
    members, name, digest, size = plan
    index = members.index(comm.rank)
    width = size // len(members) // 64 * 64
    start = index * width
    last = index == len(members)-1
    end = size if last else start + width
    # Even a failed reader must receive its predecessor's state and signal
    # its successor before returning to the existing checkpoint failure vote.
    error = None
    try:
        path = root / name
        stamp = _payload_stamp(_payload_stat(path))
        original = stamps.get(name, stamp)
        if isinstance(original, bytes):
            original = _STAMP.unpack(original)
        if stamp != original or stamp[2] != size:
            raise ValueError('checkpoint changed before hashing')
        data = _part(path, stamp, start, min(end-start, CHUNK))
    except Exception as exc:
        error = f'checkpoint segment rank={comm.rank}: {str(exc) or type(exc).__name__}'
    packet = bytearray(STATE.pack(0, *INITIAL))
    if index:
        # A zero-length message signals a separate diagnostic. Do not
        # replace the original I/O error with a downstream offset error.
        from mpi4py import MPI
        status = MPI.Status()
        comm.Recv(packet, source=members[index-1], tag=27185, status=status)
        if status.Get_count(MPI.BYTE) == 0:
            error = comm.recv(source=members[index-1], tag=27187)
        elif status.Get_count(MPI.BYTE) != STATE.size:
            error = 'short SHA256 state'
    if not error:
        try:
            while start < end:
                stop = start + len(data)
                packet = block_segment(blocks, packet, start, data, stop == size)
                start = stop
                del data
                if start < end:
                    data = _part(path, stamp, start, min(end-start, CHUNK))
            if stamp != _payload_stamp(path.lstat()):
                raise ValueError('checkpoint changed during hashing')
        except Exception as exc:
            error = f'checkpoint segment rank={comm.rank}: {str(exc) or type(exc).__name__}'
    if not last:
        comm.Send(b'' if error else packet, dest=members[index+1], tag=27185)
        if error:
            comm.send(error, dest=members[index+1], tag=27187)
    else:
        comm.send((error, None if error else packet[8:].hex()), dest=members[0], tag=27186)
    if not index:
        error, actual = comm.recv(source=members[-1], tag=27186)
        if actual is None:
            error = error or 'checkpoint segment failed: ' + name
        elif actual != digest:
            error = 'checkpoint checksum mismatch: ' + name
    return (None, error) if error else (stamp, None)


def cooperate(world, root, work, stamps, error):
    """Select at most one dominant file per team. Never exchange world lists."""
    if not hasattr(world, 'Send') or not hasattr(world, 'Recv'):
        return {}, error
    rank = world.rank
    leader = rank // TEAM * TEAM
    peers = range(leader, min(leader+TEAM, world.size))
    if len(peers) < 2:
        return {}, error
    offer = None
    if not error:
        size, name, digest = max(((n, key, sha) for key, sha, n in work), default=(0, '', ''))
        # Do not ship filenames and digests for ineligible files.
        load = sum(n for _, _, n in work)
        offer = (size, name, digest, load) if size >= MIN_BYTES else (0, '', '', load)
    if rank == leader:
        offers = {leader: offer}
        for peer in peers[1:]:
            offers[peer] = world.recv(source=peer, tag=27181)
        plan = _plan(offers)
        for peer in peers[1:]:
            world.send(plan if plan and peer in plan[0] else None, dest=peer, tag=27182)
    else:
        world.send(offer, dest=leader, tag=27181)
        plan = world.recv(source=leader, tag=27182)
    if not plan or rank not in plan[0]:
        return {}, error
    members, name, digest, size = plan
    try:
        blocks = _backend()
    except Exception:
        blocks = None
    owner = members[0]
    if rank == owner:
        ready = blocks is not None
        for peer in members[1:]:
            ready = world.recv(source=peer, tag=27183) and ready
        for peer in members[1:]:
            world.send(ready, dest=peer, tag=27184)
    else:
        world.send(blocks is not None, dest=owner, tag=27183)
        ready = world.recv(source=owner, tag=27184)
    if not ready:
        return {}, error
    stamp, error = _chain(world, root, plan, blocks, stamps)
    return ({name: (stamp, digest, size)} if rank == owner and not error else {}), error

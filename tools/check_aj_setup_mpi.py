"""Run with mpirun -np 16 python -B -m mpi4py tools/check_aj_setup_mpi.py.

Exercise real field votes with synthetic local edge counts. Rank zero also
models 16,384 field ranks and 9,744 groups of 64 material ranks. No solver.
"""
from pathlib import Path
import sys
import tracemalloc
from types import SimpleNamespace as NS
from unittest.mock import patch
from zlib import crc32

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _direct_response as d

FIELDS = 16384
GROUPS = 9744
WORLD = FIELDS + GROUPS*64


def old_bin(host):
    return crc32(str(host).encode()) % 32


def table_for(hosts, dtype):
    words = np.full(32, 65535, dtype=dtype)
    for host in hosts:
        d._mark_busy(words, host)
    assert all(d._node_status(words, host) == 2 for host in hosts)
    return words


class Vote:
    def __init__(self, comm):
        self.comm = comm
        self.rank, self.size = comm.rank, comm.size
        self.inputs = []

    def Allreduce(self, src, dst, op=MPI.SUM):
        self.inputs.append((op, src.nbytes))
        self.comm.Allreduce(src, dst, op=op)


def real_votes():
    for peers in (127, 128, 129):
        comm = Vote(MPI.COMM_WORLD)
        edges = [(16+i, (i,)) for i in range(peers)] if comm.rank in (1, 6) else []
        routes = NS(drives=edges, currents=edges)
        with patch.object(MPI, 'Get_processor_name', return_value=str(comm.rank//4)):
            tracemalloc.start()
            load = d._route_load(comm, routes, relay=True)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        active = peers >= 128
        assert load[16:] == ((1, 6) if active else ())
        assert comm.inputs == [(MPI.SUM, 64), (MPI.MAX, 32), (MPI.MIN, 140 if active else 32)]
        if active and comm.rank in (1, 6):
            assert routes.busy_nodes == tuple(table_for(('0', '1'), np.uint16))
        if comm.rank == 1:
            print('vote messages/input_B/peak_B', peers*2, sum(n for _, n in comm.inputs), peak)


def boundaries():
    assert WORLD == 640000 and d._RELAY_RADIUS == 512 and d._RELAY_MAX_HELPERS == 64
    for size in (512, 513, 514, FIELDS):
        owner = size-2
        choices = list(d._relay_candidates(owner, (owner,), size))
        assert choices == [(owner+i) % size for i in range(1, min(size, 513))]
        if size >= 514:
            assert (owner+512) % size in choices and (owner+513) % size not in choices
        hot = (0, 5, owner)
        sets = [set(d._relay_candidates(p, hot, size)) for p in hot]
        assert len(set.union(*sets)) == sum(map(len, sets))
        for r in range(size):
            assert [p for p, group in zip(hot, sets) if r in group] == [
                p for p in hot if p == d._candidate_owner(r, hot, size)]
        print('ring size/single/multiple', size, len(choices), list(map(len, sets)))
    for length in (63, 64, 65):
        group = d._idle_candidates(0, (0,), FIELDS, (1, length))
        assert group is None if length < 64 else len(group) == 64


class Control:
    """Count serialized probe replies, plans and peer notices at one owner."""
    def __init__(self, messages, node):
        self.messages, self.node = messages, node
        self.calls = self.volume = self.helpers = 0
        self.plans = {}

    def recv(self, source, tag):
        assert tag == d._RELAY_PROBE
        packet = (not self.messages[source], self.node(source))
        self.calls += 1
        self.volume += len(MPI.pickle.dumps(packet))
        return packet

    def send(self, packet, dest, tag):
        assert tag in (d._RELAY_PLAN, d._RELAY_PEER)
        self.calls += 1
        self.volume += len(MPI.pickle.dumps(packet))
        if tag == d._RELAY_PLAN and packet:
            self.plans[dest] = packet
        self.helpers += int(tag == d._RELAY_PLAN and bool(packet))


def model(name, hot, messages, node, peers):
    owners = d._relay_owners(messages)
    assert set(owners) == set(hot)
    volume = [24*n for n in messages]
    # Large direct edge funds small forwarded edges within the byte cap.
    widths = [1]*(peers-1) + [8*peers]
    for owner in owners:
        volume[owner] = 48*sum(widths)
    total = sum(messages)
    head = next(i for i, n in enumerate(messages) if n)
    tail = next(i for i, n in enumerate(reversed(messages)) if n)
    span = FIELDS-tail, head+tail
    samples = d._idle_samples(messages)
    pool = d._idle_pool(FIELDS, owners, span, samples)
    busy = {node(p) for p in owners} if len(owners) > 1 else set()
    bins = table_for(busy, np.uint16)
    old = set(map(old_bin, busy))
    budgets = d._model_budgets(owners, volume)
    _, unit = d._relay_units(FIELDS, max(volume))
    multiple = d._hot(total-max(messages), total, FIELDS)
    words = 6+d._nomination_words(unit)+len(samples)+d._NODE_BINS*multiple
    vote = 96+words*np.dtype(d._nomination_dtype(FIELDS)).itemsize
    seen = set()
    calls = volume_B = peak = lost = valid = 0
    helpers = []
    old_lost = moved = 0
    load = (total, sum(volume), 0, 0, FIELDS-messages.count(0), 0, 0, 0,
            max(messages), 0, 0, 0, owners[0], 0, 0, 0) + owners
    for owner in owners:
        candidates = d._idle_candidates(owner, owners, FIELDS, span, pool)
        if candidates is None:
            candidates = list(d._relay_candidates(owner, owners, FIELDS))
        assert seen.isdisjoint(candidates)
        seen.update(candidates)
        exact = [r for r in candidates if not messages[r] and node(r) not in busy]
        valid += len(exact)
        old_lost += sum(old_bin(node(r)) in old for r in exact)
        lost += sum(d._node_status(bins, node(r)) == 2 for r in exact)
        control = Control(messages, node)
        ctx = NS(group=NS(role='field'), solver_comm=NS(rank=owner), _error_comm=control)
        edges = [(FIELDS+64*i, np.arange(n)) for i, n in enumerate(widths)]
        routes = NS(drives=edges, currents=edges, idle_span=span, idle_pool=pool,
                    relay_node=node(owner), relay_budget=budgets[owner], busy_nodes=bins, relay=None)
        tracemalloc.start()
        d._configure_relay(ctx, routes, load, range(FIELDS))
        peak = max(peak, tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        assert control.calls == 2*len(candidates)+peers
        assert control.helpers <= 64
        calls += control.calls
        volume_B += control.volume
        helpers.append(control.helpers)
        actual = routes.relay
        reference = Control(messages, node)
        ctx._error_comm = reference
        routes.idle_pool, routes.relay = pool, None
        with patch.object(d, '_node_status', lambda _, host: 2 if old_bin(host) in old else 0):
            d._configure_relay(ctx, routes, load, range(FIELDS))
        assert control.calls == reference.calls and control.volume <= reference.volume
        assert control.helpers == reference.helpers
        assert all(node(r) not in busy for r in control.plans)
        assert sorted(control.plans.values()) == sorted(reference.plans.values())
        assert (actual is None) == (routes.relay is None)
        if actual:
            assert [x.tobytes() for _, x in actual.links] == [x.tobytes() for _, x in routes.relay.links]
        moved += len(control.plans.keys() - reference.plans.keys())
    print(name, 'owners candidates exact_idle false_old false_range moved used_min_max vote_B_per_rank vote_B_total control_calls control_B owner_peak_B',
          len(owners), len(seen), valid, old_lost, lost, moved, (min(helpers), max(helpers)),
          vote, vote*FIELDS, calls, volume_B, peak, flush=True)
    return valid, lost, helpers


def sweep():
    rng = np.random.default_rng(918)
    for count in (2, 4, 8, 16, 32):
        old = new = 0
        for trial in range(128):
            hosts = [f'n{trial}-{n:06d}' for n in rng.choice(160000, count+256, replace=False)]
            busy, free = hosts[:count], hosts[count:]
            occupied = set(map(old_bin, busy))
            words = table_for(busy, (np.uint16, np.int32, np.int64)[trial % 3])
            for host in free:
                status = d._node_status(words, host)
                assert bool(status) == (old_bin(host) in occupied)
                old += bool(status)
                new += status == 2
        print('hosts', count, 'false exclusions / 32768 (old range)', old, new)


def scale():
    boundaries()
    sweep()
    node = lambda r: str(r//4)
    messages = [2*GROUPS] + [0]*(FIELDS-1)
    assert model('contiguous', (0,), messages, node, GROUPS)[2] == [64]
    rng = np.random.default_rng(493)
    messages = (2*rng.integers(0, 2, FIELDS)).tolist()
    messages[0] = messages[-1] = 2
    for count in (2, 16, 32):
        hot = tuple(range(16, 16+count))
        m = messages.copy()
        for r in hot:
            m[r] = 512
        model('irregular', hot, m, node, 256)
    hot = (1, 6)
    messages[1] = messages[6] = 512
    # Distinct names on all 4096 field nodes, forced to collide on purpose.
    names = ['0', '1']
    i = 2
    while len(names) < FIELDS//4:
        if old_bin(i) == old_bin(0):
            names.append(str(i))
        i += 1
    valid, lost, helpers = model('collision', hot, messages,
        lambda r: names[r//4], 256)
    assert valid > lost and not any(helpers)


if __name__ == '__main__':
    if not __debug__ or MPI.COMM_WORLD.size != 16:
        raise RuntimeError('requires 16 ranks and assertions')
    real_votes()
    if MPI.COMM_WORLD.rank == 0:
        scale()

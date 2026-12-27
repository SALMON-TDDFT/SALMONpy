"""Packed ACE final-action delivery models. Synthetic complex128 mailboxes only."""
import json
import struct


def _validate(counts, grid):
    if not counts or min(counts) < 0 or grid < 1:
        raise ValueError('invalid target ownership or grid')


def compare(counts, grid, active, support, *, bands=None):
    """active is the per-target union size. support is a common structural bound."""
    _validate(counts, grid)
    p, targets = len(counts), sum(counts)
    if len(active) != targets or not 0 <= support <= grid or any(not 0 <= a <= support for a in active):
        raise ValueError('invalid support')
    levels = (p-1).bit_length()
    edges = (p-1)*(1 if p == 2 else 2)
    depth = levels*(1 if p == 2 else 2)
    mask = (grid+7)//8
    pairs = sum((n+1)//2 for n in counts) if grid <= (2**31-1)//2 else targets

    def cost(words, calls, masks=0, fixed=False):
        control = masks*2*(p-1)*mask
        return dict(payload_bytes=words*16, control_bytes=control, total_bytes=words*16+control,
                    transfers=calls+masks, rounds=(levels if fixed else depth)*calls+2*levels*masks,
                    extra_bytes_per_rank=mask if masks else 0)

    # Two consumed panel columns hold the running sum. Grow the existing
    # one-column partial_action to receive the whole pair contiguously.
    combined = cost((p-1)*grid*targets, pairs, fixed=True)
    if p > 1 and pairs < targets:
        combined['extra_bytes_per_rank'] = grid*16
    combined['messages'] = (p-1)*pairs
    result = {
        'fixed_pairs': combined,
        'current': cost(edges*grid*targets, targets),
        'exact': cost(edges*sum(active), sum(a > 0 for a in active), targets),
        'support': cost(edges*support*targets, targets if support else 0, int(targets > 0)),
        'fixed': cost((p-1)*grid*targets, targets, fixed=True),
        'pairs': cost(edges*grid*targets, pairs),
    }

    if bands is not None:
        if bands < 1:
            raise ValueError('invalid factor count')
        result['reuse_pairs'] = dict(combined, extra_bytes_per_rank=max(
            0, combined['extra_bytes_per_rank']-4*bands*16))
    return result


def structural_pairs(counts, grid, rows, bands, *, applies=1):
    """One structural OR for a known run of identical target layouts."""
    _validate(counts, grid)
    if not 0 <= rows <= grid or bands < 1 or not isinstance(applies, int) or applies < 1:
        raise ValueError('invalid union, factor count or reuse count')
    p, targets = len(counts), sum(counts)
    levels = (p-1).bit_length()
    mask = (grid+7)//8 if targets and p > 1 else 0
    control = 2*(p-1)*mask
    # Charge discovery even when the resulting union is too dense.
    compressed = (p-1)*(grid-rows)*targets*16*applies > control
    used = rows if compressed else grid
    batches = sum((n+1)//2 for n in counts) if grid <= (2**31-1)//2 else targets
    if not used:
        batches = 0
    payload = (p-1)*used*targets*16*applies
    tail = max(0, 2*used-grid-4*bands) if p > 1 and batches < targets else 0
    return dict(compressed=compressed, payload_bytes=payload, control_bytes=control,
                total_bytes=payload+control, transfers=batches*applies+int(bool(mask)),
                rounds=levels*(batches*applies+2*int(bool(mask))),
                extra_bytes_per_rank=mask+16*tail)


class BuildMask:
    """Synthetic per-ACE state. Replacing factors or the communicator needs a fresh token."""
    def __init__(self):
        self.invalidate()

    def invalidate(self):
        self._key = None
        self._bits = None

    def build(self, generation, layout, grid, bands, rank_rows, *, fail=False):
        """Stream one-based packed ACE row indices into a simulated bitwise OR."""
        self.invalidate()
        peers = len(rank_rows)
        if generation is None or layout is None or min(grid, bands, peers) < 1:
            raise ValueError('invalid ACE build')
        bits = bytearray((grid+7)//8) if peers > 1 else bytearray()
        for rows in rank_rows:
            for row in rows:
                if not 1 <= row <= grid:
                    raise ValueError('invalid ACE row')
                if peers > 1:
                    bits[(row-1)//8] |= 1 << ((row-1) % 8)
        if fail and peers > 1:
            raise ConnectionError('mask OR failed')
        self._bits = bits
        self._key = (generation, layout, grid, bands, peers)
        return 2*(peers-1)*len(bits), int(peers > 1), 2*(peers-1).bit_length()

    def indices(self, generation, layout, grid, bands, peers):
        if (self._key is None or generation is not self._key[0] or layout is not self._key[1]
                or self._key[2:] != (grid, bands, peers)):
            raise ValueError('missing or stale ACE mask')
        if peers == 1:
            return range(grid)
        # Python replay representation only. The cost model assumes a bit scan.
        return [i for i in range(grid) if self._bits[i//8] & (1 << (i % 8))]


class PairWorkspace:
    """Mock existing partial_action and four dead band vectors after both actions."""
    def __init__(self, grid, bands, paired, rows=None):
        if bands < 1:
            raise ValueError('invalid factor count')
        self.partial = [None]*grid
        self.band = [[None]*bands for _ in range(4)]
        rows = grid if rows is None else rows
        self.tail = [None]*max(0, 2*rows-grid-4*bands) if paired else []

    def merge(self, panel, incoming, local_left, fail_after=None):
        # The panel becomes the contiguous receive buffer. Only the saved
        # accumulator is segmented. Never touch a published output column.
        if len(incoming) != len(panel):
            raise ConnectionError('panel length mismatch')
        saved = (self.partial, *self.band, self.tail)
        i = 0
        for block in saved:
            for j in range(min(len(block), len(panel)-i)):
                block[j] = panel[i]
                i += 1
        if i != len(panel):
            raise ValueError('insufficient scratch')
        for i, value in enumerate(incoming):
            if i == fail_after:
                raise ConnectionError('incomplete panel receive')
            panel[i] = value
        i = 0
        for block in saved:
            for j in range(min(len(block), len(panel)-i)):
                panel[i] = block[j]+panel[i] if local_left else panel[i]+block[j]
                i += 1


def _fold(buffers, owner, fixed, shift, record=None, work=None):
    """Each subtree sends one vector. Keep the logical left operand first."""
    p = len(buffers)
    ranks = list(range(p))
    if shift:
        ranks = ranks[1:]+ranks[:1]
    words = rounds = 0
    edges = []
    while len(ranks) > 1:
        next_level = []
        for i in range(0, len(ranks)-1, 2):
            left, right = ranks[i:i+2]
            dst = right if (fixed or p == 2) and right == owner else left
            src = left if dst == right else right
            if record is not None:
                record(src, dst, rounds+1)
            edges.append((src, dst))
            words += len(buffers[src])
            if work is None:
                buffers[dst] = [a+b for a, b in zip(buffers[left], buffers[right], strict=True)]
            else:
                work[dst].merge(buffers[dst], buffers[src], dst == left)
            next_level.append(dst)
        if len(ranks) % 2:
            next_level.append(ranks[-1])
        ranks = next_level
        rounds += 1
    if fixed or p == 2:
        assert ranks == [owner]
    else:
        for src, dst in reversed(edges):
            buffers[src] = buffers[dst][:]
        words *= 2
        rounds *= 2
    return buffers[owner], words*16, rounds


def _mask(vectors, grid):
    # Negative zero must survive even when every contribution compares equal to 0.
    mask = bytearray((grid+7)//8)
    for vector in vectors:
        for i, value in enumerate(vector):
            if struct.pack('dd', value.real, value.imag) != bytes(16):
                mask[i//8] |= 1 << (i % 8)
    return mask


def replay(parts, counts, grid, method, *, support=None, shift=False, traces=None, bands=None,
           cache=None, generation=None, layout=None):
    """parts[rank][target][row]. A shifted tree probes count-sensitive rounding."""
    _validate(counts, grid)
    p, targets = len(counts), sum(counts)
    if len(parts) != p or any(len(rank) != targets or any(len(v) != grid for v in rank) for rank in parts):
        raise ValueError('inconsistent partial vectors')
    structural = method == 'structural_pairs'
    cached = method == 'cached_pairs'
    if structural or cached:
        method = 'reuse_pairs'
    if method not in ('current', 'exact', 'support', 'fixed', 'pairs', 'fixed_pairs', 'reuse_pairs'):
        raise ValueError('invalid route')
    if traces is not None and (method not in ('fixed_pairs', 'reuse_pairs') or len(traces) != p):
        raise ValueError('expected one paired delivery trace per rank')
    out = [[] for _ in counts]
    traffic = calls = rounds = start = 0

    def union(masks):
        nonlocal traffic, calls, rounds
        bits = bytearray((grid+7)//8)
        for mask in masks:
            for i, byte in enumerate(mask):
                bits[i] |= byte
        traffic += 2*(p-1)*len(bits)
        calls += 1
        rounds += 2*(p-1).bit_length()
        return [i for i in range(grid) if bits[i//8] & (1 << (i % 8))]

    indices = range(grid)
    if method == 'reuse_pairs' and bands is None:
        raise ValueError('missing factor count')
    if cached:
        if cache is None:
            raise ValueError('missing ACE mask')
        indices = cache.indices(generation, layout, grid, bands, p)
        # Test oracle only: a stale or incomplete union must never hide -0.
        keep = set(indices)
        for rank in parts:
            for vector in rank:
                if any(i not in keep and struct.pack('dd', z.real, z.imag) != bytes(16)
                       for i, z in enumerate(vector)):
                    raise ValueError('cached mask omitted a contribution')
    if (method == 'support' or (structural and p > 1)) and targets:
        if support is None or len(support) != p or any(len(v) != grid for v in support):
            raise ValueError('missing structural masks')
        for rank, bound in zip(parts, support):
            if any(a & ~b for a, b in zip(_mask(rank, grid), _mask([bound], grid))):
                raise ValueError('structural mask omitted a contribution')
        indices = union(_mask([v], grid) for v in support)
        if structural and not structural_pairs(counts, grid, len(indices), bands)['compressed']:
            indices = range(grid)
    width = 2 if method in ('pairs', 'fixed_pairs', 'reuse_pairs') and grid <= (2**31-1)//2 else 1
    work = None
    if method == 'reuse_pairs':
        paired = p > 1 and width == 2 and max(counts) >= 2
        work = [PairWorkspace(grid, bands, paired, len(indices)) for _ in counts]
    for owner, count in enumerate(counts):
        for first in range(start, start+count, width):
            lanes = range(first, min(first+width, start+count))
            if method == 'exact':
                indices = union(_mask([rank[first]], grid) for rank in parts)
            if not indices:
                for k in lanes:
                    out[owner].append([0j]*grid)
                    if traces is not None:
                        traces[owner].append((0, owner, k+1, 0))
                continue
            buffers = [[rank[k][i] for k in lanes for i in indices] for rank in parts]
            fixed = method in ('fixed', 'fixed_pairs', 'reuse_pairs')

            def record(src, dst, level):
                # One rendezvous for the entire panel, identified by its first target.
                traces[src].append((1, dst, first+1, level))
                traces[dst].append((-1, src, first+1, level))

            result, size, steps = _fold(buffers, owner, fixed,
                                        shift and not fixed and len(buffers[0]) != grid,
                                        record if traces is not None else None, work)
            if traces is not None:
                for k in lanes:
                    traces[owner].append((0, owner, k+1, 0))
            traffic += size
            rounds += steps
            calls += 1
            for lane in range(len(lanes)):
                vector = [0j]*grid
                for j, i in enumerate(indices):
                    vector[i] = result[lane*len(indices)+j]
                out[owner].append(vector)
        start += count
    return out, traffic, calls, rounds


if __name__ == '__main__':
    cases = {f'coverage_{percent}': compare([8]*64, 8192, [8192*percent//100]*512, 8192*percent//100)
             for percent in (25, 50, 100)}
    cases['spread'] = compare([8]*64, 8192, [2048]*512, 8192)
    cases['reuse'] = compare([8]*64, 8192, [8192]*512, 8192, bands=512)
    cases['structural_pairs'] = {str(rows): structural_pairs([8]*64, 8192, rows, 512)
                                 for rows in (0, 2048, 4096, 8192)}
    cases['one_build_eight_applies'] = {
        str(rows): structural_pairs([8]*64, 8192, rows, 512, applies=8)
        for rows in (0, 2048, 4096, 8192)}
    print(json.dumps(cases, indent=2))

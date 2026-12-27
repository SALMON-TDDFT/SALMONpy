"""PT-CN layout model. No native code, MPI or simulation data."""
from collections import Counter
import json
from math import isqrt


def layout(counts, rows):
    """Zero-based owner ranks, BLACS row-major order, both sources zero."""
    ranks = len(counts)
    n = sum(counts)
    if not ranks or min(counts) < 0 or not 1 <= n <= rows <= 1000000:
        raise ValueError("invalid PT-CN dimensions")
    nr = isqrt(ranks)
    while ranks % nr:
        nr -= 1
    block = min(32, max(1, n//ranks))
    return nr, ranks//nr, block


def routes(counts, rows):
    """Yield native, cyclic, final rank, global column, first row, length."""
    nr, nc, block = layout(counts, rows)
    j = 0
    for owner, count in enumerate(counts):
        for _ in range(count):
            for i in range(0, rows, block):
                grid = (i//block % nr)*nc+j//block % nc
                yield owner, j % len(counts), grid, j, i, min(block, rows-i)
            j += 1


def compare(counts, rows=8192):
    nr, nc, block = layout(counts, rows)
    ranks = len(counts)
    n = sum(counts)
    # Aggregate repeated row blocks without expanding the matrix.
    row_counts = [rows//(nr*block)*block +
                  min(block, max(0, rows % (nr*block)-q*block)) for q in range(nr)]
    first, second, direct = Counter(), Counter(), Counter()
    j = 0
    for src, count in enumerate(counts):
        for _ in range(count):
            mid = j % ranks
            first[src, mid] += rows
            for q, height in enumerate(row_counts):
                if height:
                    dst = q*nc+j//block % nc
                    second[mid, dst] += height
                    direct[src, dst] += height
            j += 1

    def cost(edges):
        send, receive = Counter(), Counter()
        degree = Counter()
        inter = peers = 0
        for (a, b), size in edges.items():
            if a != b:
                send[a] += size
                receive[b] += size
                peers += 1
                degree['out', a] += 1
                degree['in', b] += 1
                if a//4 != b//4:
                    inter += size
        return dict(remote=16*sum(send.values()), inter=16*inter, pairs=peers,
                    peak_peers=max(degree.values(), default=0),
                    peak_send=16*max(send.values(), default=0),
                    peak_receive=16*max(receive.values(), default=0))

    width = counts[0]
    descriptor = width > 0 and all(c == min(width, max(0, n-r*width))
                                   for r, c in enumerate(counts))
    cyclic = Counter()
    grid = Counter()
    for (mid, dst), size in second.items():
        cyclic[mid] += size
        grid[dst] += size
    # Exclude endpoint matrices, count vectors and library workspaces.
    original = packed = 0
    for r, c in enumerate(counts):
        original = max(original, max(1, rows*c)+max(1, cyclic[r])+max(rows, cyclic[r]))
        packed = max(packed, max(1, rows*c)+max(1, grid[r]))
    a, b, d = map(cost, (first, second, direct))
    return dict(grid=[nr, nc], block=block, descriptor_width=width if descriptor else None,
                skip_first=a['remote'] == 0, skip_second=b['remote'] == 0,
                first=a, second=b, direct=d, legacy_bytes=a['remote']+b['remote'],
                legacy_scratch=16*original, packed_scratch=16*packed,
                alltoallv_count_safe=max(rows*max(counts), max(grid.values())) <= 2**31-1)


def summary():
    cases = dict(single=[1]*64, balanced=[8]*64, uneven=[7, 9]*32,
                 empty=[0, 16]*32, tail=[8]*62+[5, 0], sparse=[1]*32+[0]*32)
    return {name: compare(counts) for name, counts in cases.items()}


if __name__ == '__main__':
    print(json.dumps(summary(), indent=2))

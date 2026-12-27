"""Mock redistribution with opaque 16-byte elements, no MPI or solver."""
from collections import Counter, defaultdict
from itertools import accumulate
import unittest

from tools.model_ptcn_routes import compare, layout, routes


def exchange(messages):
    # Reverse delivery order; every receiver must place by local coordinate.
    received = {}
    for (_, dst), items in reversed(list(messages.items())):
        for i, j, value in items:
            key = dst, i, j
            if key in received:
                raise AssertionError('overlapping destination')
            received[key] = value
    return received


class PTCanonicalRoutes(unittest.TestCase):
    def check_route(self, counts, rows):
        nr, nc, block = layout(counts, rows)
        offsets = list(accumulate(counts, initial=0))
        p = len(counts)
        native = {(rank, i, j): (offsets[rank]+j).to_bytes(8, 'little')+i.to_bytes(8, 'little')
                  for rank, count in enumerate(counts) for j in range(count) for i in range(rows)}
        first, second, direct, back = (defaultdict(list) for _ in range(4))
        for (a, i, local), value in native.items():
            j = offsets[a]+local
            first[a, j % p].append((i, j//p, value))
        cyclic = exchange(first)
        # Independent inverse of ptcn_global for the block-cyclic reference.
        for rank in range(p):
            row, col = divmod(rank, nc)
            for lj, j in enumerate(j for j in range(sum(counts)) if j//block % nc == col):
                for li, i in enumerate(i for i in range(rows) if i//block % nr == row):
                    second[j % p, rank].append((li, lj, cyclic[j % p, i, j//p]))
        reference = exchange(second)
        for a, _, dst, j, start, length in routes(counts, rows):
            lj = j//(block*nc)*block+j % block
            for i in range(start, start+length):
                li = i//(block*nr)*block+i % block
                direct[a, dst].append((li, lj, native[a, i, j-offsets[a]]))
        result = exchange(direct)
        self.assertEqual(result, reference)
        for (dst, li, lj), value in result.items():
            i = (li//block*nr+dst//nc)*block+li % block
            j = (lj//block*nc+dst % nc)*block+lj % block
            a = next(r for r in range(p) if offsets[r+1] > j)
            back[dst, a].append((i, j-offsets[a], value))
        self.assertEqual(exchange(back), native)
        report = compare(counts, rows)
        for key, messages in [('first', first), ('second', second), ('direct', direct)]:
            sizes = Counter({pair: 16*len(items) for pair, items in messages.items()
                             if pair[0] != pair[1]})
            self.assertEqual(report[key]['remote'], sum(sizes.values()))
            self.assertEqual(report[key]['pairs'], len(sizes))
            self.assertEqual(report[key]['inter'], sum(v for (a, b), v in sizes.items() if a//4 != b//4))

    def test_round_trip(self):
        for counts in ([3], [1]*7, [0, 2, 0, 3, 1, 0], [3, 3, 2, 0],
                       [7, 9]*4, [8]*64, [0, 2]*32, [33]*4):
            with self.subTest(counts=counts):
                self.check_route(counts, sum(counts)+3)

    def test_shortcuts(self):
        self.assertTrue(compare([1, 1, 0, 0])['skip_first'])
        self.assertFalse(compare([1, 0, 1, 0])['skip_first'])
        self.assertTrue(compare([1]*7)['skip_second'])
        self.assertFalse(compare([1]*64)['skip_second'])
        self.assertEqual(compare([3, 3, 2, 0])['descriptor_width'], 3)
        self.assertIsNone(compare([3, 2, 3, 0])['descriptor_width'])
        self.assertFalse(compare([3000, 0], 1000000)['alltoallv_count_safe'])

    def test_full_profile(self):
        from tools.model_two_level_mpi import orbital_exchange
        v = compare([8]*64)
        base = orbital_exchange(9744, 6)
        self.assertEqual(v['direct']['remote']*9744*192, base['bytes'])
        self.assertEqual(v['legacy_bytes'], 126 << 20)
        self.assertEqual(v['direct']['remote'], 56 << 20)
        self.assertEqual((v['legacy_scratch'], v['packed_scratch']), (3 << 20, 2 << 20))

"""Synthetic mailbox tests only. Never load MPI or the material solver."""
import struct
import unittest

from tools.model_ace_metric_apply import compare, probe, replay, selected_metric
from tools.model_hse_traffic import orbital_reference


class MetricApply(unittest.TestCase):
    def test_selected_pairs(self):
        for p in (2, 4, 8, 64):
            targets = [512//p]*p
            result = selected_metric(p, 512, targets, [8192])
            self.assertEqual(result['calls'], 512 if p <= 4 else 1024)
            self.assertEqual(result['payload_bytes'], compare(targets)['full']['payload_bytes'])
            self.assertEqual(result['extra_scratch_bytes'], 0)
        for grids, calls in (([16, 17], 6), ([15, 16], 8), ([16, 15], 8)):
            self.assertEqual(selected_metric(4, 8, [3, 1], grids)['calls'], calls)
        self.assertEqual(selected_metric(6, 3, [0, 2, 0], [9, 9])['calls'], 4)
        self.assertEqual(selected_metric(6, 2, [0, 2, 0], [9, 9])['calls'], 2)

    def test_scale(self):
        costs = compare([8]*64)
        self.assertEqual(costs['full']['payload_bytes'],
                         orbital_reference()['packed_apply_distributed_metric_extra_bytes'])
        for key, calls, mib, work in (('full', 1024, 1008, 32768),
                                      ('pairs', 512, 1008, 65536),
                                      ('groups', 1536, 115.5, 34176),
                                      ('direct', 1024, 87.5, 35840)):
            self.assertEqual(costs[key]['calls'], calls)
            self.assertEqual(costs[key]['payload_bytes'], mib*2**20)
            self.assertEqual(costs[key]['scratch_bytes'], work)

    def test_uneven_and_empty_mailboxes(self):
        for counts in ([2, 1], [0, 2, 0, 1, 2], [0, 3, 1, 0, 0, 7],
                       [2]*9, [1, 0, 0, 0], [0, 1, 0, 2, 0, 0, 1, 0]):
            n = sum(counts)
            a = [[complex(i-j, (i+j)%3) for j in range(n)] for i in range(n)]
            for targets in (counts, list(reversed(counts)), [0]*len(counts)):
                costs = compare(counts, targets)
                for method, cost in costs.items():
                    calls = traffic = 0
                    for owner, count in enumerate(targets):
                        if not count:
                            continue
                        x = [[complex(i-owner, k+1) for i in range(n)] for k in range(count)]
                        outputs, steps, payload = replay(a, x, counts, method)
                        calls += steps
                        traffic += payload
                        # Independent dense oracle on exactly representable integers.
                        for vector, output in zip(x, outputs, strict=True):
                            tmp = [sum(v*z.conjugate() for v, z in zip(vector, col))
                                   for col in zip(*a)]
                            self.assertEqual(output, [sum(v*z for v, z in zip(tmp, row)) for row in a])
                    self.assertEqual((calls, traffic), (cost['calls'], cost['payload_bytes']))

    def test_tree_changes(self):
        big = 2.**54
        for terms, before, after in (([big, -big, 1.], 0., 1.), ([1., big, -big], 1., 0.),
                                     ([.1, .2, .3], .6, .6000000000000001)):
            checks = probe(terms)
            self.assertEqual(checks['full']['real'], before)
            self.assertEqual(checks['pairs']['changed'], 0)
            for key in ('groups', 'direct', 'pairs_shifted'):
                self.assertEqual(checks[key]['real'], after)
                self.assertEqual(checks[key]['changed'], 2)

    def test_first_stage_cancellation(self):
        # 3 x 3 grid, column 3 uses ranks 1,4,7. Compressing the gaps
        # changes the first sum, even with only one nonzero matrix column.
        a = [[0j]*9 for _ in range(9)]
        for i in (0, 3, 6):
            a[i][3] = 1+0j
        x = [0j]*9
        x[0], x[3], x[6] = 2.**54, -2.**54, 1.
        for key, expected in (('full', 0.), ('groups', 1.), ('direct', 1.)):
            self.assertEqual(replay(a, [x], [1]*9, key)[0][0][0], expected)

    def test_zero_and_invalid_layout(self):
        z = complex(-0., -0.)
        a = [[z, 0j], [0j, z]]
        for key in ('full', 'pairs', 'groups', 'direct'):
            out = replay(a, [[z, 0j]]*2, [1, 0, 1, 0], key)[0]
            for row in out:
                for v in row:
                    self.assertEqual(struct.pack('dd', v.real, v.imag), bytes(16))
        for bad in ([], [0], [-1, 2]):
            with self.assertRaises(ValueError):
                compare(bad)
        with self.assertRaises(ValueError):
            compare([1, 2], [2])

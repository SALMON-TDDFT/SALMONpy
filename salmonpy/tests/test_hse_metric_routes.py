"""Synthetic complex128 mailboxes only. No MPI or solver imports."""
import struct
import unittest
from collections import defaultdict

from tools.model_hse_traffic import metric_comparison, metric_routes, packed_action_tree


def bits(z):
    return struct.pack('dd', z.real, z.imag)


class MetricRoutes(unittest.TestCase):
    def test_panel_mailboxes(self):
        for counts in ([8]*4, [9, 0, 2, 17], [0, 1, 0, 0, 2], [3, 0, 1, 0, 0, 7]):
            p, n = len(counts), sum(counts)
            owners = [r for r, count in enumerate(counts) for _ in range(count)]
            rows = max(r for r in range(1, p+1) if r*r <= p and p % r == 0)
            cols = p//rows
            block = min(32, max(1, n//cols))
            # Independently enumerate BLACS tiles by rank, including empty tiles.
            tiles = {(i, j): r for r in range(p)
                     for i in range(n) if i//block % rows == r//cols
                     for j in range(n) if j//block % cols == r % cols}
            for grid in (8192, 65537):
                stats = metric_comparison(counts, grid)
                traffic = defaultdict(int)
                seen = defaultdict(list)
                outputs = [defaultdict(complex) for _ in range(3)]
                for phase, panel in metric_routes(counts, grid):
                    mail = defaultdict(list)
                    scatter = [[] for _ in range(p)]
                    reference = {}
                    for k, i, source, dest in panel:
                        pair = ((owners[i], tiles[i, k]) if phase == 'build'
                                else (tiles[k, i], owners[i]))
                        self.assertEqual((source, dest), pair)
                        value = complex((2**54, 1, -2**54, 0.1)[k % 4], i+0.25*k+1)
                        parts = [0j]*p
                        parts[source] = value
                        full, edges = packed_action_tree(parts)
                        reduced, hops = packed_action_tree(parts, dest)
                        reference[k, i] = full[dest]
                        scatter[dest].append(reduced[dest])
                        mail[source, dest].append(value)
                        traffic[phase, 'allreduce'] += 16*edges
                        traffic[phase, 'scatter'] += 16*hops
                        traffic[phase, 'direct'] += 16*(source != dest)
                    # Reassemble in global column order, never sender completion order.
                    for k, i, source, dest in panel:
                        vals = reference[k, i], scatter[dest].pop(0), mail[source, dest].pop(0)
                        self.assertEqual(len(set(map(bits, vals))), 1)
                        seen[phase, i].append(k)
                        if phase == 'rotate':
                            for out, val in zip(outputs, vals):
                                out[i] += complex(1, k*0.125)*val
                    self.assertFalse(any(scatter) or any(mail.values()))
                for phase in stats:
                    for i in range(n):
                        self.assertEqual(seen[phase, i], list(range(n)))
                        self.assertEqual(len({bits(o[i]) for o in outputs}), 1)
                    for method in ('allreduce', 'scatter', 'direct'):
                        self.assertEqual(traffic[phase, method], stats[phase][method])

    def test_precision_limits(self):
        negative = complex(-0.0, -0.0)
        full, _ = packed_action_tree([negative, 0j])
        self.assertEqual(full[0], negative)
        self.assertNotEqual(bits(full[0]), bits(negative))
        self.assertEqual(bits(full[0]), bits(negative + 0j))
        # Multiple spatial contributions: different trees can lose a unit.
        parts = [complex(2**54), complex(-2**54), 1+0j, 0j]
        full, _ = packed_action_tree(parts)
        reduced, _ = packed_action_tree(parts, 1)
        self.assertEqual((full[1], reduced[1]), (1, 0))

    def test_scale(self):
        result = metric_comparison([8]*64)
        for phase, stats in result.items():
            self.assertEqual(stats['calls'], 64)
            self.assertEqual(stats['allreduce'], 504 << 20)
            self.assertEqual(stats['scatter'], 252 << 20)
            self.assertEqual(stats['direct'], 4128768)
            self.assertEqual(stats['allreduce_work'], 131072)
            self.assertEqual(stats['scatter_work'], 73984 if phase == 'build' else 66816)
            self.assertEqual(stats['direct_work'], 10240)
            self.assertEqual(stats['selected_work'], 73 << 10)
            self.assertEqual(stats['selected_bytes'], stats['direct'])
        tiny = metric_comparison([1]+[0]*63)
        self.assertEqual(tiny['build']['selected'], 'allreduce')
        for p in range(1, 65):
            for n in (1, 3, 9, 17, 33):
                counts = [(i+1)*n//p-i*n//p for i in range(p)]
                for cost in metric_comparison(counts).values():
                    self.assertLessEqual(cost['selected_work'], cost['allreduce_work'])
                    self.assertLessEqual(cost['selected_bytes'], cost['allreduce'])
        self.assertGreater(tiny['build']['direct_work'], tiny['build']['allreduce_work'])
        for bad in ([], [0], [-1, 2]):
            with self.assertRaises(ValueError):
                metric_comparison(bad)

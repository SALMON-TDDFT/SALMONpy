"""Run with python3 -B tools/test_ace_transfer_check.py. No native execution."""
import unittest
from dataclasses import replace
from struct import pack

from ace_transfer_check import FACTOR, Sample, Tile, compare, expected


class Transfer(unittest.TestCase):
    def setUp(self):
        self.grid = (2, 1, 1, 2)
        meta = {f"history[1].{key}": bytes(size) for key, size in
                zip("interval n_teach g b coeff count last teachers ready".split(), (4, 4, 32, 16, 16, 4, 4, 4, 4))}
        meta["ace.dv"] = pack("<d", 1.)
        meta["ace.condition"] = pack("<d", 2.)
        self.values = [pack("<dd", i, i + 1) for i in range(12)]
        self.history = "history[1].x"
        self.sample = Sample(47, 47, {FACTOR: b"".join(self.values[:4]), self.history: b"".join(self.values)}, meta)
        self.tiles = []
        for x in (1, 2):
            v = self.values[x-1::2]
            s = replace(self.sample, arrays={FACTOR: b"".join(v[:2]), self.history: b"".join(v)},
                        metadata={**meta, "ace.condition": pack("<d", float(x))})
            self.tiles.append(Tile(x, ((x, x), (1, 1), (1, 1), (1, 2)), s))
        self.ref, self.owners = expected(self.tiles, self.grid, 1, 47)

    def check(self, observation):
        return compare(self.ref, observation, self.owners, self.grid, 1)

    def change(self, key, data):
        return self.check(replace(self.sample, arrays={**self.sample.arrays, key: data}))

    def test_order_and_max_condition(self):
        self.assertEqual(expected(reversed(self.tiles), self.grid, 1, 47)[0], self.sample)
        self.assertTrue(self.check(self.sample)["match"])

    def test_bit_and_signed_zero(self):
        for bit in (1, 1 << 63):
            r = self.change(FACTOR, pack("<Q", bit) + self.sample.arrays[FACTOR][8:])
            self.assertEqual(r["totals"]["different"], 1)
            self.assertFalse(r["match"])

    def test_component_and_orbital(self):
        a = self.sample.arrays[FACTOR]
        self.assertEqual(self.change(FACTOR, a[8:16]+a[:8]+a[16:])["totals"]["different"], 1)
        self.assertEqual(self.change(FACTOR, a[32:]+a[:32])["totals"]["different"], 4)

    def test_history(self):
        h = self.sample.arrays[self.history]
        self.assertEqual(self.change(self.history, h[64:]+h[:64])["totals"]["different"], 12)
        r = self.change(self.history, h[:-16]+bytes(16))
        first = r["arrays"][self.history]["first"]
        self.assertEqual((first["index"], first["donor"]), ([2, 1, 1, 2, 3], 2))

    def test_nonfinite(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            r = self.change(FACTOR, pack("<dd", 0., value)+self.sample.arrays[FACTOR][16:])
            self.assertEqual(r["totals"]["nonfinite"], 1)
            self.assertFalse(r["match"])

    def test_coverage(self):
        for tiles, reason in [(self.tiles[:1], "gap"), (self.tiles+[replace(self.tiles[0], rank=3)], "overlap")]:
            with self.assertRaisesRegex(ValueError, reason):
                expected(tiles, self.grid, 1, 47)

    def test_unchecked(self):
        for sample in (None, replace(self.sample, step=48), replace(self.sample, factor_step=46)):
            self.assertEqual(self.check(sample)["totals"]["unchecked"], 16)
        self.assertEqual(self.change(FACTOR, b"")["totals"]["unchecked"], 4)

    def test_metadata(self):
        key = "history[1].coeff"
        s = replace(self.sample, metadata={**self.sample.metadata, key: bytes(15)+b'x'})
        self.assertEqual(self.check(s)["metadata_changes"], [key])
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            expected([self.tiles[0], replace(self.tiles[1], sample=replace(self.tiles[1].sample, metadata=s.metadata))],
                     self.grid, 1, 47)


if __name__ == "__main__":
    unittest.main()

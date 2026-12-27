"""In-memory buffer tests. No compiler, runtime, or checkpoint access."""
from struct import pack
import unittest

from ace_observer_buffers import decode
from ace_transfer_check import FACTOR
from prepare_ace_observer import instrument


class Observer(unittest.TestCase):
    def setUp(self):
        self.buffers = dict(
            steps=pack("<ii", 47, 46),
            factors=bytearray(131072),
            history=bytearray(393216),
            scalars=pack("<dd", 0.125, 2.0),
            counts=b"".join(pack("<6i", 2, 2, 3, k, 21, 1) for k in range(8)),
            stats=b"".join(pack("<8d", *range(i, i+8)) for i in range(0, 64, 8)),
        )

    def test_component_order_signed_zero_and_ownership(self):
        tail = pack("<dd", -0.0, -2.0)
        self.buffers["factors"][-16:] = tail
        self.buffers["history"][-16:] = tail
        sample = decode(0, **self.buffers)
        self.buffers["factors"][-16:] = bytes(16)
        self.buffers["history"][-16:] = bytes(16)
        self.assertEqual(sample.arrays[FACTOR][-16:], tail)
        self.assertEqual(sample.arrays["history[8].x"][-16:], tail)
        self.assertEqual(sample.arrays["history[7].x"][-16:], bytes(16))
        self.assertEqual((sample.step, sample.factor_step), (47, 46))

    def test_metadata(self):
        m = decode(0, **self.buffers).metadata
        self.assertEqual(len(m), 74)
        self.assertEqual(m["ace.dv"], pack("<d", 0.125))
        self.assertEqual(m["ace.condition"], pack("<d", 2.0))
        self.assertEqual(m["history[8].last"], pack("<i", 7))
        self.assertEqual(m["history[2].g"], pack("<4d", 8, 9, 10, 11))
        self.assertEqual(m["history[3].b"], pack("<2d", 20, 21))
        self.assertEqual(m["history[8].coeff"], pack("<2d", 62, 63))

    def test_reject_failed_or_incomplete(self):
        for status in (1, 2, False):
            with self.assertRaises(ValueError):
                decode(status, **self.buffers)
        for key in self.buffers:
            with self.subTest(key=key), self.assertRaises(ValueError):
                decode(0, **{**self.buffers, key: self.buffers[key][:-1]})

    def test_instrument_once(self):
        source = "module m\n public::rt_repartition_checkpoint\ncontains\nend module\n"
        proc = "subroutine rt_observe_dense_ace()\nend subroutine"
        generated = instrument(source, proc)
        self.assertIn(proc + "\nend module", generated)
        for invalid in (generated, source + source, source.rstrip()[:-1]):
            with self.assertRaises(ValueError):
                instrument(invalid, proc)


if __name__ == "__main__":
    unittest.main()

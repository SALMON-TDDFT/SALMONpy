"""Synthetic scalar recurrence comparison only. No native solver or MPI."""
import math
import unittest
from typing import NamedTuple


class MockGroup:
    """Four contiguous partitions, deterministic binary64 rank-order sums."""
    def __init__(self):
        self.widths = []
        self.pending = None
        self.hidden_ops = 0

    def post(self, *pairs):
        assert self.pending is None
        self.widths.append(len(pairs))
        self.pending = [0.] * len(pairs)
        for rank in range(4):
            for j, (a, b) in enumerate(pairs):
                local = 0.
                for i in range(6*rank, 6*rank+6):
                    local += a[i]*b[i]
                self.pending[j] += local

    def wait(self):
        assert self.pending is not None
        result, self.pending = self.pending, None
        return result

    def reduce(self, *pairs):
        self.post(*pairs)
        return self.wait()


class Report(NamedTuple):
    iterations: int
    restarts: int
    residual: float
    calls: int
    payload: int
    overlappable: int
    state: tuple


def axpy(a, scale, b):
    return [x+scale*y for x, y in zip(a, b)]


def replay(mode, coupling, limit=200, tol=1.e-12):
    # Positive definite 2x2 blocks, scaled diagonals, unit metric.
    group = MockGroup()
    diag = [float(1+i % 5) for i in range(24)]
    b = [((i*17+3) % 31-15)/13. for i in range(24)]
    coeff = [coupling*(1-i/16)*math.sqrt(diag[2*i]*diag[2*i+1]) for i in range(12)]

    def apply(v):
        if group.pending is not None:
            group.hidden_ops += 1
        return [diag[i]*v[i]+coeff[i//2]*v[i ^ 1] for i in range(24)]

    def pre(v):
        return [x/d for x, d in zip(v, diag)]

    def collect(*pairs):
        if mode == 'async':
            group.post(*pairs)
            return group.wait()  # next update immediately consumes the result
        return group.reduce(*pairs)

    x = [0.]*24
    r = b.copy()  # zero initial guess
    u = pre(r)
    classic = mode in ('current', 'async')
    pipe = mode == 'pipeline'
    if classic:
        gamma, bb, rr = collect((r, u), (b, b), (r, r))
        p = u
    else:
        w = apply(u)
        gamma, delta, bb, rr = collect((r, u), (u, w), (b, b), (r, r))
        previous = None
        if pipe:
            m = pre(w)
            n = apply(m)
    threshold = tol*math.sqrt(bb)
    restarts = 0
    for step in range(limit+1):
        if step == limit or math.sqrt(rr) <= threshold:
            r = axpy(b, -1., apply(x))
            true = math.sqrt(collect((r, r))[0])
            if step == limit or true <= threshold:
                return Report(step, restarts, true/math.sqrt(bb), len(group.widths),
                              8*sum(group.widths), group.hidden_ops, tuple(x))
            restarts += 1
            u = pre(r)
            if classic:
                p = u
                gamma, = collect((r, u))
            else:
                previous = None
                w = apply(u)
                gamma, delta = collect((r, u), (u, w))
                if pipe:
                    m = pre(w)
                    n = apply(m)
        if classic:
            s = apply(p)
            den, = collect((p, s))
        elif previous is None:
            p, s, den = u, w, delta
            if pipe:
                q, z = m, n
        else:
            beta = gamma/previous
            den = delta-(beta/alpha)*gamma
            p, s = axpy(u, beta, p), axpy(w, beta, s)
            if pipe:
                q, z = axpy(m, beta, q), axpy(n, beta, z)
        if not (den > 0 and gamma > 0 and math.isfinite(den) and math.isfinite(gamma)):
            raise ArithmeticError((mode, step, den, gamma))
        alpha = gamma/den
        x, r = axpy(x, alpha, p), axpy(r, -alpha, s)
        previous = gamma
        if classic:
            u = pre(r)
            if step+1 == limit:
                gamma, = collect((r, u))
            else:
                gamma, rr = collect((r, u), (r, r))
            p = axpy(u, gamma/previous, p)
        elif step+1 < limit:
            if pipe:
                u, w = axpy(u, -alpha, q), axpy(w, -alpha, z)
            else:
                u = pre(r)
                w = apply(u)
            group.post((r, u), (u, w), (r, r))
            if pipe:
                m = pre(w)
                n = apply(m)
            gamma, delta, rr = group.wait()


class TensorSyncModel(unittest.TestCase):
    def test_schedules(self):
        for coupling in (.1, .9, .99):
            ref = replay('current', coupling)
            self.assertEqual(ref, replay('async', coupling))
            self.assertLessEqual(ref.residual, 1.e-12)
            self.assertEqual(ref.payload, 32+24*ref.iterations+16*ref.restarts)
            self.assertEqual(ref.calls, 2+2*ref.iterations+2*ref.restarts)
            for mode in ('single', 'pipeline'):
                result = replay(mode, coupling)
                self.assertLessEqual(result.residual, 1.e-12)
                self.assertEqual(result.calls, 2+result.iterations+2*result.restarts)
                self.assertEqual(result.payload, 40+24*result.iterations+24*result.restarts)
                self.assertEqual(result.overlappable, result.iterations if mode == 'pipeline' else 0)
                self.assertLess(result.calls, ref.calls)

    def test_strong_coupling(self):
        for coupling in (.9995, .9999):
            ref = replay('current', coupling)
            self.assertLessEqual(ref.residual, 1.e-12)
            self.assertEqual(ref, replay('async', coupling))
            self.assertLessEqual(replay('single', coupling).residual, 1.e-12)
            try:
                result = replay('pipeline', coupling)
            except ArithmeticError as exc:
                mode, step, den, gamma = exc.args[0]
                self.assertEqual(mode, 'pipeline')
                self.assertGreater(step, 0)
                self.assertTrue(math.isfinite(den) and den <= 0.)
                self.assertTrue(math.isfinite(gamma) and gamma > 0.)
            else:
                self.assertLessEqual(result.residual, 1.e-12)
                self.assertEqual(result.calls, 2+result.iterations+2*result.restarts)
                self.assertEqual(result.payload, 40+24*result.iterations+24*result.restarts)

    def test_budget(self):
        for mode in ('current', 'async', 'single', 'pipeline'):
            result = replay(mode, .9, limit=2)
            self.assertEqual(result.iterations, 2)
            self.assertGreater(result.residual, 1.e-12)
            self.assertEqual(result.calls, 6 if mode in ('current', 'async') else 3)
            self.assertEqual(result.payload, 72 if mode in ('current', 'async') else 64)


if __name__ == '__main__':
    for strength in (.1, .9, .99, .9995, .9999):
        for method in ('current', 'async', 'single', 'pipeline'):
            try:
                print(strength, method, *replay(method, strength)[:-1])
            except ArithmeticError as exc:
                print(strength, 'breakdown (mode, step, denominator, gamma)', exc)
    unittest.main()

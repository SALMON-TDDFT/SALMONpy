"""Run with python tools/test_vv10_reference.py. Synthetic data only."""
import unittest
from decimal import Decimal as D, localcontext

import numpy as np

if __package__:
    from .vv10_reference import evaluate, integrate
else:
    from vv10_reference import evaluate, integrate


def decimal_energy(xyz, weights, density, b, c, gradient, sigma=None):
    """Energy only. Independent upper triangle and Fermi velocity form."""
    pi = D("3.141592653589793238462643383279502884197169399375105820974944592307816406")
    size = len(density)
    if sigma is None:
        sigma = [sum(sum(D(float(a)) * n for a, n in zip(row[i], density))**2
                     for row in gradient) for i in range(size)]
    mass = [D(float(w)) * n for w, n in zip(weights, density)]
    plasma = [(4 * pi * n).sqrt() for n in density]
    speed = [(3 * pi**2 * n)**(D(1) / 3) for n in density]
    energy = D(0)
    for i in range(size):
        for j in range(i + 1):
            r2 = sum((D(float(x)) - D(float(y)))**2 for x, y in zip(xyz[i], xyz[j]))
            def g(k):
                freq = (plasma[k]**2 / 3 + c * sigma[k]**2 / density[k]**4).sqrt()
                return freq * r2 + b * speed[k]**2 / plasma[k]
            left, right = g(i), g(j)
            energy -= (3 * mass[i] * mass[j] / (left * right * (left + right))
                       / (4 if i == j else 2))
    return energy, energy + sum(mass) * (3 / b**2)**D("0.75") / 32


class DirectVV10(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[0,0,0],[1,.1,0],[.2,1.2,0],[0,.3,1],[1,1,.8]], float)
        self.w = np.array([.5,1.4,.75,.9,1.1])
        self.n = np.array([.03,.12,.08,.17,.04])
        rng = np.random.default_rng(123)
        self.grad = rng.normal(size=(3,5,5)) * .25
        for matrix in self.grad:
            matrix[np.diag_indices(5)] -= matrix.sum(axis=1)

    def test_high_precision(self):
        for b, c in ((6.3,.0089),(6.,.01)):
            with self.subTest(b=b), localcontext() as ctx:
                ctx.prec = 70
                result, v = evaluate(self.xyz, self.w, self.n, self.grad, b, c)
                n = list(map(D, self.n))
                s = list(map(D, np.sum((self.grad @ self.n)**2, axis=0)))
                def energy(rho, sigma=None):
                    return decimal_energy(self.xyz, self.w, rho, D(b), D(c), self.grad, sigma)
                pair, total = energy(n)
                errors = [abs(result.pair_energy-float(pair)), abs(result.energy-float(total))]
                for values, actual in ((n, v), (n, result.vrho), (s, result.vsigma)):
                    expected = []
                    for i, value in enumerate(values):
                        h = D("1e-22")
                        def shifted(step):
                            trial = values.copy()
                            trial[i] = value + step
                            if actual is v:
                                return energy(trial)[1]
                            if values is n:
                                return energy(trial, s)[1]
                            return energy(n, trial)[1]
                        expected.append(float((shifted(h)-shifted(-h))/(2*h*D(self.w[i]))))
                    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=1e-18)
                    errors.append(max(abs(actual-expected)))
                print("b, pair, total, potential, vrho, vsigma absolute errors", b, *errors)
                self.assertLess(max(errors[:2]), 2e-18)

    def test_directional_convergence(self):
        def run(n):
            return evaluate(self.xyz,self.w,n,self.grad,6.3,.0089)
        direction = np.array([.8,-.3,.65,.5,-.6])
        slope = (self.w * run(self.n)[1]) @ direction
        errors = []
        for h in (.001,.0005,.00025,.000125):
            diff = run(self.n+h*direction)[0].energy-run(self.n-h*direction)[0].energy
            errors.append(abs(diff/(2*h)-slope))
        print("central difference errors", *errors)
        np.testing.assert_allclose(np.array(errors[:-1])/errors[1:],4.,rtol=.02)

    def test_self_and_zero_gradient(self):
        n = .125
        k = 1.5 * 6.3 * np.pi * (n/(9*np.pi))**(1/6)
        result = integrate([[0,0,0]],[2],[n],[0],6.3,.0089)
        self.assertAlmostEqual(result.pair_energy,-3*(2*n)**2/(8*k**3),places=18)
        self.assertEqual(result.vsigma[0],0)
        uniform = integrate(self.xyz,self.w,[n]*5,[0]*5,6.3,.0089)
        np.testing.assert_array_equal(uniform.vsigma,0)

    def test_invalid(self):
        args = [self.xyz,self.w,self.n,np.zeros(5),6.3,.0089]
        for i, value in ((0,self.xyz.T),(1,-self.w),(2,np.zeros(5)),(3,-self.n),
                         (4,0),(5,-.1),(4,np.nan),(5,np.inf),(2,self.n*1j)):
            trial = args.copy()
            trial[i] = value
            with self.assertRaises(ValueError):
                integrate(*trial)


if __name__ == "__main__":
    unittest.main()

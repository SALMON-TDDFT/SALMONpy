"""Finite isolated quadrature for original VV10 (arXiv:1009.1421, eqs. 1-13).

Atomic units. No image sum, FFT interpolation, density cutoff or SCF.
Positive total densities only. Pair work is quadratic with linear scratch.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class VV10:
    pair_energy: float
    energy: float
    vrho: np.ndarray
    vsigma: np.ndarray


def _real(values):
    if np.iscomplexobj(values):
        raise ValueError("real input required")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("finite input required")
    return values


def integrate(points, weights, rho, sigma, b, c):
    """Return pair energy, beta-corrected energy and unweighted partials.

    sigma is |grad rho|^2. Each partial is divided by its point weight.
    The beta term contributes to vrho. Include diagonal pairs exactly once.
    """
    xyz, w, n, s = map(_real, (points, weights, rho, sigma))
    if n.ndim != 1 or not n.size or xyz.shape != (n.size, 3):
        raise ValueError("expected N densities and N Cartesian triples")
    if w.shape != n.shape or s.shape != n.shape or np.any(s < 0):
        raise ValueError("expected N weights and N nonnegative sigma values")
    b, c = map(_real, (b, c))
    if b.ndim or c.ndim or b <= 0 or c <= 0 or np.any(n <= 0) or np.any(w <= 0):
        raise ValueError("positive scalar b and C, densities and weights required")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        beta = (3 / b**2)**0.75 / 32
        mass = w * n
        plasma = (4 * np.pi / 3) * n
        gap = np.sqrt(c) * (s / n / n)
        omega = np.hypot(np.sqrt(plasma), gap)
        kappa = 1.5 * b * np.pi * (n / (9 * np.pi))**(1 / 6)
        # Log-density derivative at fixed sigma and ordinary sigma derivative.
        n_domega = 0.5 * plasma / omega - 2 * (gap / omega) * gap
        domega_ds = np.sqrt(c) * (gap / omega) / n / n
        field = np.empty_like(n)
        vrho = np.empty_like(n)
        vsigma = np.empty_like(n)
        for i, point in enumerate(xyz):
            delta = xyz - point
            r2 = np.einsum("ij,ij->i", delta, delta)
            g = omega[i] * r2 + kappa[i]
            h = omega * r2 + kappa
            pair = -1.5 * mass / g / h / (g + h)
            field[i] = np.sum(pair)
            # Symmetry cancels the energy's 1/2, including for self pairs.
            derivative = -pair * (1 / g + 1 / (g + h))
            moment = derivative @ r2
            vrho[i] = beta + field[i] + kappa[i] / 6 * derivative.sum() + n_domega[i] * moment
            vsigma[i] = n[i] * domega_ds[i] * moment
        pair_energy = 0.5 * (mass @ field)
        energy = pair_energy + beta * mass.sum()
    if not all(np.isfinite(x).all() for x in (pair_energy, energy, vrho, vsigma)):
        raise FloatingPointError("nonfinite VV10 quadrature")
    return VV10(float(pair_energy), float(energy), vrho, vsigma)


def evaluate(points, weights, rho, gradient, b, c):
    """Return VV10 and potential for a small fixed discrete gradient (3,N,N).

    delta E = sum_i weights[i] * potential[i] * delta rho[i].
    Use the weighted adjoint even on nonuniform grids and at open faces.
    """
    n, d, w = map(_real, (rho, gradient, weights))
    if n.ndim != 1 or d.shape != (3, n.size, n.size):
        raise ValueError("expected three square gradient matrices")
    grad = d @ n
    result = integrate(points, w, n, np.sum(grad**2, axis=0), b, c)
    flux = 2 * grad * (w * result.vsigma)
    potential = result.vrho + np.einsum("aij,ai->j", d, flux) / w
    if not np.isfinite(potential).all():
        raise FloatingPointError("nonfinite VV10 potential")
    return result, potential

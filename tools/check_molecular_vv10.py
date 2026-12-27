"""Compare final molecular SOC VV10 increments against isolated quadrature.

Build an observer with build_molecular_soc_probe.py BUILD PROBE CHECKER --vv10.
In separate empty directories baseline/ and work/ run one MPI rank of
check_molecular_soc_scf.py BUILD/build.json baseline --vv10 and the same
command with PROBE/build.json respectively. For wB97X-V use --wb97x-v.
Then run this script with their parent directory and the same flag.
"""
from pathlib import Path
import sys
import numpy as np

if __package__:
    from .vv10_reference import integrate
else:
    from vv10_reference import integrate


def derivative(values, axis, spacing):
    padded = np.pad(values, 4)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 9, axis=axis)
    inner = tuple(slice(None) if j == axis else slice(4, -4) for j in range(3))
    coeff = np.array([3, -32, 168, -672, 0, 672, -168, 32, -3]) / (840 * spacing)
    return windows[inner] @ coeff


def check(folder, option):
    work = folder / "work"
    for key in ("density", "occupations", "orbitals", "eigenvalues"):
        base = np.load(folder / "baseline" / (key + ".npy"))
        seen = np.load(work / (key + ".npy"))
        assert base.shape == seen.shape and base.dtype == seen.dtype
        assert base.tobytes() == seen.tobytes()
    with (work / "vv10.bin").open("rb") as f:
        shape = tuple(np.fromfile(f, "i4", 3))
        assert shape == (12, 12, 12)
        h = np.fromfile(f, "f8", 3)
        dv, b, c = np.fromfile(f, "f8", 3)
        rho = np.fromfile(f, "f8", np.prod(shape)).reshape(shape, order="F")
        before, after = np.fromfile(f, "f8").reshape(2, 3, -1)
    params = {"--vv10": (6.3, .0089), "--wb97x-v": (6., .01)}
    np.testing.assert_allclose([b, c], params[option], rtol=1e-14, atol=0)
    np.testing.assert_allclose(h, 10 / 12, rtol=1e-14, atol=0)
    np.testing.assert_allclose(dv, h.prod(), rtol=1e-14, atol=0)
    grad = np.array([derivative(rho, i, h[i]) for i in range(3)])
    points = np.indices(shape).reshape(3, -1).T * h
    result = integrate(points, np.full(rho.size, dv), rho.ravel(),
                       np.sum(grad**2, axis=0).ravel(), b, c)
    v = result.vrho.reshape(shape).copy()
    for i in range(3):
        v -= derivative(2 * result.vsigma.reshape(shape) * grad[i], i, h[i])
    delta = after - before
    energy = dv * delta[0].sum()
    errors = np.max(abs(delta[1:] - v.ravel(order="F")), axis=1)
    print(option, "VV10 energy", energy, "error", abs(energy-result.energy),
          "spin potential max errors", errors)
    assert abs(energy-result.energy) < 2e-12
    assert np.max(errors) < 2e-12


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])

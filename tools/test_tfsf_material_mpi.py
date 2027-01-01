"""16-rank uniform-grid TF/SF material regression. No electronic calculations."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from salmonpy import LorentzDrude
from salmonpy.fdtd import Boundaries, Dielectric, TFSF, PlaneWave
from salmonpy.fields import AcosPulse
from salmonpy.geometry import Grid, Shape
from test_tfsf_mpi import C, MPI, run

MEDIA = dict(vacuum=(), dielectric=(Dielectric(2.25),),
             ld=(LorentzDrude(plasma_frequency=20., strength=[1.], resonance=[25.], damping=[8.]),))


def film(args, h):
    pulse = AcosPulse(.001, 10., 2., polarization=(0., 0., 1.))
    grid = Grid((int(96/h), 8, 8), (h, 1., 1.))
    margin = int(24/h)
    x = grid.coordinates[0][np.array([16, 32, 64, 80])*int(1/h)]
    points = [(a, .5, .5) for a in x]
    dt, steps = .003*h, int(1800/h)
    w = np.array([6., 10., 14.])
    ft = np.exp(1j*w[:, None]*dt*np.arange(1, steps+1))
    k = 2/h*np.arcsin(np.sin(w*dt/2)*h/(C*dt))
    result = {}
    for name, materials in MEDIA.items():
        options = dict(grid=grid, points=points, dt=dt, steps=steps, materials=materials,
                       shapes=(Shape('box', (20., 8., 8.)),) if materials else (),
                       boundaries=Boundaries(('pml',)*2+('periodic',)*4))
        folder = args.out/f'{name}-{h}'
        data = run(args.exe, folder, TFSF(pulse, 0, margin=margin), **options)
        f = ft @ data[:, :, 2]
        if not materials:
            inc = f[:, 1:3]
            assert np.min(abs(inc)) > .01*np.max(abs(inc)) > 0
            assert np.max(abs(data[:, [0, 3]])) < 1e-12
            continue
        sf = f[:, [0, 3]]*np.exp(-1j*k[:, None]*abs(x[[0, 3]]-x[[1, 2]]))
        error = np.max(abs((sf-f[:, 1:3]+inc)/inc))
        measured = abs(sf/inc+[0, 1])**2
        eps = 2.25 if name == 'dielectric' else 1+400/(625-w*w-8j*w)
        n = np.sqrt(eps+0j)
        q = (1-n)/(1+n)
        u = np.exp(1j*w*n*20/C)
        # Continuous slab in vacuum, exp(+i omega t) Fourier transform.
        # Refer reflection to the entrance and transmission to vacuum.
        r = q*(1-u*u)/(1-q*q*u*u)
        t = (1-q*q)*u/(1-q*q*u*u)*np.exp(-1j*w*20/C)
        exact = abs(np.stack([r, t], axis=1))**2
        scattered = np.stack([r*np.exp(1j*w*(-20-x[0]-x[1])/C),
                              (t-1)*np.exp(1j*w*(x[3]-x[2])/C)], axis=1)
        complex_error = np.max(abs(f[:, [0, 3]]/inc-scattered))
        delta = abs(measured-exact).max(axis=0)
        print(name, h, error, delta, measured[1], exact[1], flush=True)
        result[name] = dict(separation=error, complex_error=complex_error, RT=measured.tolist(), reference=exact.tolist(),
                            max_error=delta.tolist())
    return result


def finite(args):
    # Move the box past fixed probes. Compare SF to total minus vacuum.
    grid = Grid((36,)*3, (2.,)*3)
    a = grid.coordinates[0]
    points = [(a[18],)*3]+[tuple(a[i if j == d else 18] for j in range(3))
                            for d in range(3) for i in (11, 24)]
    pulse = AcosPulse(.001, 16., 1.2, polarization=(0., 0., 1.))
    options = dict(grid=grid, points=points)
    if args.baseline:
        sheet = PlaneWave(pulse, 0, -15.)
        old = run(args.baseline, args.out/'sheet-old', sheet, **options)
        new = run(args.exe, args.out/'sheet-new', sheet, **options)
        assert old.tobytes() == new.tobytes() and np.max(abs(old)) > 0
    result = {}
    for name, materials in MEDIA.items():
        wide, narrow = [run(args.exe, args.out/f'box-{name}-{m}', TFSF(pulse, 0, margin=m),
                            materials=materials, shapes=(Shape('box', (6.,)*3),) if materials else (),
                            **options) for m in (10, 13)]
        if not materials:
            vw, vn = wide, narrow
            assert np.max(abs(vn[:, 1:])) < 1e-12
            continue
        # Cross-filter with the two vacuum drives to cancel the change of
        # source origin including numerical dispersion, without deconvolution.
        def align(field, vacuum):
            return np.apply_along_axis(lambda y: np.convolve(y, vacuum[:, 0, 2])[:len(y)],
                                       0, field[:, 1:])
        ref = align(wide-vw, vn)
        observed = align(narrow, vw)
        assert np.max(abs(ref)) > 1e-10
        error = np.max(abs(observed-ref))/np.max(abs(ref))
        print(name, 'finite', error, flush=True)
        result[name] = error
    return result


def validate(results):
    for medium in ('dielectric', 'ld'):
        coarse, fine = (results[h][medium] for h in ('1.0', '0.5'))
        assert max(coarse['separation'], fine['separation']) < 1e-4
        assert fine['complex_error'] < coarse['complex_error'] < .005
        assert max(coarse['max_error']) < .002
        assert np.all(np.array(fine['max_error']) < .5*np.array(coarse['max_error']))
        assert results['finite'][medium] < 1e-8


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    from salmonpy.local_mpi import check
    check(MPI.ranks, 1, 1, budget=os.getenv('SALMONPY_CPU_BUDGET'))
    args.exe = args.exe.resolve(strict=True)
    if args.baseline:
        args.baseline = args.baseline.resolve(strict=True)
    args.out.mkdir()
    results = {str(h): film(args, h) for h in (1., .5)}
    results['finite'] = finite(args)
    (args.out/'results.json').write_text(json.dumps(results, indent=2), encoding="utf-8")
    validate(results)

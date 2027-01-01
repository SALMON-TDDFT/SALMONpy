"""Explicit vacuum regression. Supply an audited MPI salmon binary and a new directory.

Run from the repository with PYTHONPATH=. and one thread per rank. No TDDFT.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from salmonpy.fdtd import Boundaries, FDTD, FDTDMPI, PlaneWave, TFSF
from salmonpy.fields import AcosPulse
from salmonpy.geometry import Grid, Geometry

DT, STEPS, C = .004, 448, 137.035999084
GRID = Grid((40, 40, 40), (2., 2., 2.))
MARGIN = 10
MPI = FDTDMPI((4, 2, 2))
# Avoid probe interpolation across TF/SF. Include face, edge and corner probes.
TF = list(itertools.product((11, 20, 29), repeat=3))
SF = [p for p in itertools.product((9, 20, 31), repeat=3) if p != (20,)*3]
POINTS = [tuple(a[i] for a, i in zip(GRID.coordinates, p)) for p in TF + SF]


def drive(p, t):
    angle = np.pi*t/p.duration
    phase = p.omega*(t-p.duration/2)+2*np.pi*p.cep
    return p.amplitude*np.where((t >= 0) & (t <= p.duration),
        np.sin(angle)**2*np.cos(phase)+np.pi/(p.duration*p.omega)*np.sin(2*angle)*np.sin(phase), 0.)


def reference(source, t, grid=GRID, points=TF):
    # Independent second-order scalar wave recurrence with a long empty extension.
    p, axis, sign = source.pulse, source.axis, source.direction
    distance = np.array([point[axis] for point in points])
    if sign < 0:
        distance = grid.counts[axis]-1-distance
    distance = distance-MARGIN+2
    r = C*t[0]/grid.spacing[axis]
    e = np.zeros((len(t)+1, len(t)+3))
    e[1:, 0] = drive(p, t-p.start)
    for n in range(1, len(t)):
        e[n+1, 1:-1] = 2*e[n, 1:-1]-e[n-1, 1:-1]+r*r*np.diff(e[n], n=2)
    # Yee H is centered in space and time by the native point output.
    h = np.cumsum(-r*np.diff(e, axis=1), axis=0)
    h = .25*(h[1:, distance]+h[1:, distance-1]+h[:-1, distance]+h[:-1, distance-1])
    k = sign*np.eye(3)[axis]
    return e[1:, distance], h, np.cross(k, p.polarization), distance


def run(exe, folder, source, layout=MPI, *, grid=GRID, points=POINTS, dt=DT, steps=STEPS,
        materials=(), shapes=(), boundaries=Boundaries()):
    folder.mkdir()
    calc = FDTD(Geometry(grid, shapes), materials, dt, steps, boundaries=boundaries, source=source, observations=points)
    text = layout.input_text(calc)
    (folder/'input').write_text(text, encoding='utf-8')
    with (folder/'log').open('wb') as log:
        subprocess.run(layout.command(exe), cwd=folder, input=text.encode(), stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=300)
    if 'end SALMON' not in (folder/'log').read_text(encoding='utf-8', errors='replace'):
        raise RuntimeError(f'incomplete calculation in {folder}')
    data = np.stack([np.loadtxt(folder/f'obs{i+1}_at_point_rt.data') for i in range(len(points))], axis=1)
    assert data.shape == (steps, len(points), 7) and np.isfinite(data).all()
    np.testing.assert_allclose(data[:, :, 0], np.broadcast_to(dt*np.arange(1, steps+1)[:, None],
                               data.shape[:2]), rtol=0, atol=1e-12)
    return data[:, :, 1:]


def measure(source, data, grid=GRID, points=TF, dt=DT):
    t = dt*np.arange(1, len(data)+1)
    p = source.pulse
    e, h, hp, d = reference(source, t, grid, points)
    field = data[:, :len(points)]
    projected = field[:, :, :3] @ p.polarization
    peak = np.max(abs(e), axis=0)
    assert np.min(peak) > .5*p.amplitude
    phasor = np.exp(-1j*p.omega*t)
    def rel(x, y):
        return float(np.max(np.linalg.norm(x-y, axis=0)/np.linalg.norm(y, axis=0)))
    errors = dict(waveform=rel(projected, e),
        electric=float(np.max(abs(field[:, :, :3]-e[:, :, None]*p.polarization))/peak.max()),
        magnetic=float(np.max(abs(field[:, :, 3:]-h[:, :, None]*hp))/peak.max()),
        amplitude=float(np.max(abs(np.max(abs(projected), axis=0)/peak-1))),
        phase_rad=float(np.max(abs(np.angle((phasor@projected)/(phasor@e))))),
        transverse=float(max(np.ptp(projected[:, d == i], axis=1).max() for i in set(d))/peak.max()),
        leakage=float(np.max(abs(data[:, len(points):]))/peak.max()))
    if not all(value < 1.e-8 for value in errors.values()):
        raise AssertionError(errors)
    analytic = drive(p, t[:, None]-p.start-d[None, :]*grid.spacing[source.axis]/C)
    return dict(errors=errors, peak_over_nominal=(np.max(abs(projected), axis=0)/p.amplitude).tolist(),
                continuum_l2=rel(projected, analytic),
                continuum_phase_rad=float(np.max(abs(np.angle((phasor@projected)/(phasor@analytic))))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--refine', action='store_true')
    args = parser.parse_args()
    from salmonpy.local_mpi import check
    check(MPI.ranks, 1, 1, budget=os.getenv('SALMONPY_CPU_BUDGET'))
    args.output.mkdir()
    exe = args.binary.resolve(strict=True)
    result = {}
    for axis, sign in itertools.product(range(3), (1, -1)):
        name = 'xyz'[axis]+('p' if sign > 0 else 'm')
        p = AcosPulse(.001, 16., 1.2, start=.04, polarization=tuple(np.roll([0., .6, .8], axis)))
        source = TFSF(p, axis, sign, MARGIN)
        data = run(exe, args.output/name, source)
        result[name] = measure(source, data)
        print(name, result[name]['errors'], flush=True)
        if name == 'zp':
            serial = run(exe, args.output/'one', source, FDTDMPI((1, 1, 1)))
            np.testing.assert_array_equal(serial, data)
            if args.baseline:
                sheet = PlaneWave(p, axis, -19.)
                old = run(args.baseline.resolve(strict=True), args.output/'old', sheet)
                new = run(exe, args.output/'sheet', sheet)
                assert np.max(abs(old)) > 0
                np.testing.assert_array_equal(old, new)
    if args.refine:
        # Same physical distances to the hard drive as +z. Halve dz and dt.
        grid = Grid((40, 40, 80), (2., 2., 1.))
        inner = [(x, y, 2*z-MARGIN+2) for x, y, z in TF]
        outer = [(x, y, {9:9, 20:40, 31:71}[z]) for x, y, z in SF]
        points = [tuple(a[i] for a, i in zip(grid.coordinates, pt)) for pt in inner+outer]
        source = TFSF(p, 2, 1, MARGIN)
        data = run(exe, args.output/'fine', source, grid=grid, points=points, dt=DT/2, steps=2*STEPS)
        fine = measure(source, data, grid, inner, DT/2)
        for key in ('continuum_l2', 'continuum_phase_rad'):
            assert fine[key] < result['zp'][key]
        result['fine'] = fine
    (args.output/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

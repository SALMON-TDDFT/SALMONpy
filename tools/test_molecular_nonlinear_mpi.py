"""Manual B3LYP strong spatial E/H audit using a prescribed evanescent TM field.

All conditions come from the external JSON. NumPy prepares analytic test inputs
and an independent closed-form oracle; actual grid interpolation, Hamiltonian,
exchange, propagation and direct restart use the existing Fortran library.
Run with one controller plus caller-owned electronic MPI ranks; no GS or build.
"""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from salmonpy.examples._inputs import read_example
from salmonpy.near_field import GridFieldSeries
from test_molecular_timing_mpi import response_audit

C_AU = 137.035999084


class EvanescentField:
    def __init__(self, config, *, counts=None, magnetic=True):
        self.config = config
        self.counts = tuple(config['counts'] if counts is None else counts)
        self.position = np.asarray(config['position_bohr'], dtype=float)
        self.origin = self.position + np.asarray(config['origin_relative_bohr'], dtype=float)
        self.extent = np.asarray(config['extent_bohr'], dtype=float)
        self.spacing = self.extent / (np.asarray(self.counts) - 1)
        self.normal = np.asarray(config['normal'], dtype=float)
        self.tangent = np.asarray(config['tangent'], dtype=float)
        self.magnetic_axis = np.cross(self.tangent, self.normal)
        if (min(self.counts) < 2 or np.any(self.extent <= 0)
                or not np.allclose([self.normal @ self.normal, self.tangent @ self.tangent,
                                    self.normal @ self.tangent], [1, 1, 0], rtol=0, atol=1e-14)):
            raise ValueError('positive grid and orthonormal normal/tangent required')
        self.amplitude = float(config['amplitude_au'])
        self.decay = float(config['decay_per_bohr'])
        self.omega = float(config['frequency_au'])
        self.phase = float(config['phase_radians'])
        if (not np.isfinite([self.amplitude, self.decay, self.omega, self.phase]).all()
                or self.decay <= 0 or self.omega <= 0):
            raise ValueError('finite amplitude/phase and positive decay/frequency required')
        self.k = math.hypot(self.decay, self.omega / C_AU)
        self.magnetic = magnetic
        z, y, x = np.indices(self.counts[::-1])
        self.coordinates = np.stack((x, y, z), axis=-1) * self.spacing + self.origin - self.position
        self.errors = []
        self.observe_orbital = bool(config.get('observe_orbital_magnetization', False))

    def samples(self, positions, times):
        x = positions @ self.normal
        z = positions @ self.tangent
        envelope = self.amplitude * np.exp(-self.decay * x)
        electric = envelope[..., None] * (
            np.cos(self.k * z)[..., None] * self.normal
            + self.decay / self.k * np.sin(self.k * z)[..., None] * self.tangent)
        magnetic = envelope[..., None] * (self.omega / (C_AU * self.k)) * (
            np.sin(self.k * z)[..., None] * self.magnetic_axis)
        E = np.array([electric * np.cos(self.omega * t + self.phase) for t in times])
        H = np.array([magnetic * np.sin(self.omega * t + self.phase) for t in times])
        if not self.magnetic:
            H.fill(0.)
        return E, H

    def history(self, frames, dt, *, start=0):
        E, H = self.samples(self.coordinates, (np.arange(frames) + start) * dt)
        return GridFieldSeries(self.origin, self.spacing, np.arange(frames) * dt,
            E, H, molecule_position=self.position, time_origin=start * dt)

    def window(self, n, dt):
        return self.history(2, dt, start=n)

    @staticmethod
    def moments(argument):
        if abs(argument) < 1e-4:
            return tuple(sum(argument**j / (math.factorial(j) * (j + offset))
                             for j in range(12)) for offset in (1, 2))
        return ((cmath.exp(argument) - 1) / argument,
                ((argument - 1) * cmath.exp(argument) + 1) / argument**2)

    def analytic_potentials(self, points, time):
        potential = []
        vector = []
        angle = self.omega * time + self.phase
        for r in points:
            x = r @ self.normal
            z = r @ self.tangent
            first, second = self.moments(complex(-self.decay * x, self.k * z))
            ei = self.amplitude * math.cos(angle) * (
                first.real * self.normal + self.decay / self.k * first.imag * self.tangent)
            hi = self.amplitude * self.omega / (C_AU * self.k) * math.sin(angle) * (
                second.imag * self.magnetic_axis) if self.magnetic else np.zeros(3)
            potential.append(r @ ei)
            vector.append(-np.cross(r, hi) / C_AU)
        return np.asarray(potential), np.asarray(vector)

    def check(self, window, n, dt):
        points = np.asarray(self.config['probe_positions_bohr'], dtype=float)
        exact_scalar, exact_vector = self.analytic_potentials(points, n * dt)
        scalar, vector = window.potentials(points, step_index=0)
        expected_E, expected_H = self.samples(points, [n * dt])
        E, H = window.fields(points, step_index=0)
        errors = {'step': n}
        for name, actual, expected in (
                ('scalar', scalar, exact_scalar), ('vector', vector, exact_vector),
                ('E', E, expected_E[0]), ('H', H, expected_H[0])):
            error = float(np.max(np.abs(actual - expected)))
            scale = float(np.max(np.abs(expected)))
            errors[name + '_absolute'] = error
            errors[name + '_relative'] = error / scale if scale else None
        self.errors.append(errors)

    def record(self):
        return {'kind': 'evanescent_TM' if self.magnetic else 'E_only_diagnostic_control', 'parameters': self.config, 'counts': self.counts,
                'magnetic_enabled': self.magnetic, 'k_per_bohr': self.k,
                'decay_length_bohr': 1 / self.decay,
                'oracle_errors': self.errors,
                'scalar_unit': 'Hartree', 'vector_unit': 'A/c:au',
                'field_relation': ('k^2=decay^2+(omega/c)^2; H=B in vacuum' if self.magnetic
                                   else 'H intentionally omitted; not a complete Maxwell solution'),
                'input_only_test_arithmetic': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'bundle', 'output', 'input'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--field-counts', type=int, nargs=3)
    parser.add_argument('--decomposition', type=int, nargs=5)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--verify-read-retry', action='store_true')
    parser.add_argument('--no-magnetic', action='store_true', help='E-only diagnostic control, not the full Maxwell field')
    args = parser.parse_args()
    config = read_example('molecular_timing_mpi', args.input)['parameters']
    field = EvanescentField(config, counts=args.field_counts, magnetic=not args.no_magnetic)
    args.mode = 'grid'
    args.magnetic = not args.no_magnetic
    args.electric_gradient = None
    args.bounded = True
    args.field_counts = field.counts
    args.field_origin = field.origin
    args.field_extent = field.extent
    args.position = field.position
    args.dt = float(config['dt_au'])
    args.steps = int(config['steps'])
    if not np.isfinite(args.dt) or args.dt <= 0 or args.steps < 1:
        parser.error('positive dt and steps required')
    from mpi4py import MPI
    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
    world = MPI.COMM_WORLD
    if world.size < 2:
        parser.error('one controller plus electronic ranks required')
    with abort_on_error(world):
        if world.rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
        world.Barrier()
        response_audit(args, world, field_provider=field)
        if world.rank == 0:
            summary_path = args.output / 'summary.json'
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            summary['input_sha256'] = hashlib.sha256(args.input.read_bytes()).hexdigest()
            summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
            print('Nonlinear spatial E/H audit finished:', args.output, flush=True)


if __name__ == '__main__':
    main()

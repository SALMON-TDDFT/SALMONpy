"""Field subgroup fixture for check_gamma_multi_mpi.py --native-eh."""
import os
from hashlib import sha256
from dataclasses import replace

import numpy as np

from check_eh_native_repartition_mpi import HEADER, SPATIAL, listing, oracle, resources
from salmonpy._native_checkpoint import NativeRestoreCandidate
from salmonpy.api import _bind_field_operations
from salmonpy.coupled import NativeEHField
from salmonpy.examples._inputs import read_example
from salmonpy.examples.mpi_mixed_native import _field_models


class NativeFixture:
    def __init__(self, args, context, saving, *, window_ends=None):
        comm = context.solver_comm
        self.rank = comm.rank
        self.root = args.root/args.phase
        final = args.phase.endswith('-final')
        if saving:
            grid = (2, 2, 1)
        elif final:
            grid = (1, 5, 1)
        else:
            grid = (1, 3, 1) if args.resize else (2, 3, 1)
        shape = np.array([42, 46, 40])
        config = read_example('mpi_mixed_native')['parameters']['field']
        capacity = 13 * args.field_steps if args.schedule else 8
        if window_ends is not None:
            capacity = window_ends[-1] * args.field_steps
        calc, _, _ = _field_models(tuple(map(int, shape)), .003, capacity, False, **config)
        points = dict(enumerate([(16, 12, 16), (17, 17, 16), (19, 24, 16),
                                (23, 29, 16), (27, 33, 16)]))
        self.field = f = NativeEHField(context, replace(calc, observation_stride=capacity),
                                      args.record, self.root, points=points, grid=grid,
                                      execution_mode=args.mode)
        if window_ends is None:
            f._pack_ports()  # Otherwise packed by FieldSubcycledStepper.
        all_rows = comm.allgather(f.current_rows.tolist())
        if final:
            assert all_rows == [[], [0, 1], [2, 3], [4], []], all_rows
        elif args.resize and not saving:
            assert all_rows == [[0], [1, 2, 3], [4]], all_rows
        else:
            assert all_rows == ([[0, 1], [], [2], [3, 4]] if saving else
                            [[0], [], [1, 2], [3], [], [4]])
        self.owners = [next(i for i, rows in enumerate(all_rows) if p in rows) for p in points]
        if not self.rank:
            print('native ports', all_rows, flush=True)
        _bind_field_operations(f.lib, (SPATIAL,))
        template = self.write('initial')
        self.initial = template.read_bytes()
        pos = np.unravel_index(self.rank, grid, order='F')
        width = (shape + grid - 1)//grid
        self.expected = oracle(template, np.array([-20, -22, -19])+width*pos,
                               np.minimum(width, shape-width*pos), points=len(points), capacity=capacity)
        if window_ends is not None:
            start = window_ends[2 if final else 0 if saving else 1]
            self.stamp(self.expected, 3, args.field_steps * start)
        elif args.schedule:
            self.stamp(self.expected, 3, args.field_steps * (8 if final else 0 if saving else 4))
        elif final:
            self.stamp(self.expected)
        if saving:
            paths = [self.root/f'seed-{i}' for i in range(comm.size)]
            paths[self.rank].write_bytes(self.expected)
            comm.Barrier()
            candidate = NativeRestoreCandidate(f, SPATIAL, listing(self.root, 'list', paths))
            candidate.stage()
            candidate.publish()
            self.check('seeded', True)

    @staticmethod
    def stamp(data, start=3, stop=5):
        header = list(HEADER.unpack_from(data))
        assert header[2] == header[32] == start
        header[2] = header[32] = stop
        HEADER.pack_into(data, 0, *header)

    def extend(self, stop=5):
        # Freeze the numerical state. Advance only the synthetic epoch on a
        # fresh export of the live tile, never by regenerating donor values.
        comm = self.field.context.solver_comm
        paths = [self.root/f'extension-{stop}-{i}' for i in range(comm.size)]
        data = bytearray(self.write(f'prefix-{stop}').read_bytes())
        start = HEADER.unpack_from(self.expected)[2]
        assert start < stop
        self.stamp(data, start, stop)
        self.stamp(self.expected, start, stop)
        assert data == self.expected
        paths[self.rank].write_bytes(data)
        comm.Barrier()
        item = NativeRestoreCandidate(self.field, SPATIAL, listing(self.root, f'extend-{stop}', paths))
        item.stage()
        item.publish()
        self.check(f'extended-{stop}', True)

    def write(self, name):
        path = self.root/f'{name}-{self.rank}.bin'
        rc = self.field._call(getattr(self.field.lib, SPATIAL), os.fsencode(path), 0)
        assert not rc, rc
        return path

    def check(self, name, accepted):
        assert resources(self.field) == (1, 0, 0)
        assert self.write(name).read_bytes() == (self.expected if accepted else self.initial), name

    def check_saved(self, directory):
        assert (directory/f'field-spatial-{self.rank}.bin').read_bytes() == self.expected

    def digest(self):
        return sha256(self.write('comparison').read_bytes()).hexdigest()

    def close(self):
        self.field.close()
        assert self.field.closed and self.field.native.closed
        assert resources(self.field) == resources(self.field, 'sp_eh_mpi_resources') == (0, 0, 0)

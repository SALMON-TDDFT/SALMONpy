"""Native coordinate tiles for check_gamma_multi_mpi.py --native-eh."""
from contextlib import contextmanager
from hashlib import sha256
import json
import struct
from unittest.mock import patch
from zipfile import ZipFile, Path as ArchivePath

import numpy as np

from check_coordinate_native_repartition_mpi import arrays, calculation, compare_tiles, fill, record
from salmonpy.coordinate_coupling import CoordinateEHField, _CoordinateRetileCandidate
from salmonpy.fdtd import FDTDState


def observation_record(path):
    """Bound temporary allocations while hashing a growing synthetic archive."""
    digest = sha256()
    buffer = memoryview(bytearray(65536))
    size = 0
    with path.open('rb') as source:
        while n := source.readinto(buffer):
            digest.update(buffer[:n])
            size += n
    return dict(sha256=digest.hexdigest(), size=size)


class NativeFixture:
    def __init__(self, args, context, saving, *, window_ends=None):
        self.comm = context.solver_comm
        self.rank = self.comm.rank
        self.root = args.root/args.phase
        final = args.phase.endswith('-final')
        self.source = args.root/('extended' if final else 'published')
        self.cut, self.end = (4, 8) if args.schedule else (3, 5)
        if args.schedule:
            self.source /= f"checkpoint-{self.end if final else self.cut:08d}"
        if window_ends is not None:
            self.cut, self.end = window_ends[1:3]
            self.source = args.root / str(self.end if final else self.cut)
        self.cut *= args.field_steps
        self.end *= args.field_steps
        self.donors = (3 if args.resize else 6) if final else 4
        if saving:
            grid = (4, 1, 1)
        elif final:
            grid = (5, 1, 1)
        else:
            grid = (3, 1, 1) if args.resize else (3, 2, 1)
        points = dict(enumerate([(12, 4, 4), (15, 4, 4), (17, 4, 4),
                                 (32, 4, 4), (34, 4, 4)]))
        calc = calculation()
        if window_ends is not None:
            from dataclasses import replace
            from salmonpy.fdtd import CurrentSource
            steps = window_ends[-1] * args.field_steps
            calc = replace(calc, material_ids=None, steps=steps,
                           source=CurrentSource(calc.source.profile, np.zeros(steps)))
        self.field = f = CoordinateEHField(context, calc, self.root, points=points,
                                           grid=grid, execution_mode=args.mode,
                                           analysis_interval_steps=getattr(args, 'analysis_interval_steps', 1),
                                           plane_indices=getattr(args, 'plane_indices', ()),
                                           plane_interval_steps=getattr(args, 'plane_interval_steps', None))
        if window_ends is None:
            f._pack_ports()  # Otherwise packed by FieldSubcycledStepper.
        rows = self.comm.allgather(f.current_rows.tolist())
        # Include the one-cell halo on both sides of each Cartesian tile.
        counts = np.array(f.calculation.geometry.grid.counts)
        for rank, pos in enumerate(np.ndindex(grid)):
            lo = counts * pos // grid
            hi = counts * (np.array(pos)+1) // grid
            expected = [p for p, xyz in points.items() if np.all(lo-1 <= xyz) and np.all(xyz <= hi)]
            assert rows[rank] == expected, (rank, rows, expected)
        self.owners = [next(i for i, ids in enumerate(rows) if p in ids) for p in points]
        if not self.rank:
            print('coordinate ports', rows, flush=True)
        self.initial = f._local_state
        folder = self.snapshot('initial')
        self.before = record(folder/'state.bin')
        if saving and not args.schedule:
            self.seed(folder)

    def snapshot(self, name):
        folder = self.root/f'{name}-{self.rank}'
        self.field._local_state.save_checkpoint(folder)
        return folder

    def extend(self, stop=5):
        self.seed(self.snapshot(f'prefix-{stop}'), start=self.field._local_state.step_number, stop=stop)

    def seed(self, folder, start=0, stop=3, *, recorded=False):
        f = self.field
        data, values = arrays(folder/'state.bin')
        assert stop > start
        if not start:
            fill(values, self.rank)
        else:
            assert record(folder/'state.bin') == self.accepted
        # V1 header: magic, dims/modes/probe, dt, ready/tensor_active, step.
        assert struct.unpack_from('=i', data, 84)[0] == start
        struct.pack_into('=i', data, 84, stop)
        (folder/'state.bin').write_bytes(data)
        stride = f._analysis_interval
        if stride != 1:
            # Stamp a frozen tile, then drive only the recorder with synthetic rows.
            initial = f._local_state
            if recorded:
                assert initial.step_number == stop == f.step_index
            else:
                for t in range(start, stop):
                    f._prepare_analysis(initial)
                    initial.step_number = t+1
                    f._record_analysis(initial, np.array([self.rank+t/8, -self.rank-t/8]))
            steps = [t for t in range(start+1, stop+1) if stride and not t % stride]
            assert list(f.analysis_steps) == steps
            assert f.work_history == [[self.rank+(t-1)/8, -self.rank-(t-1)/8] for t in steps]
            if stride is None:
                assert f._scratch is None and not hasattr(initial, '_analysis_log')
        with np.load(folder/'observations.npz', allow_pickle=False) as archive:
            histories = {k: np.concatenate((archive[k], np.repeat(archive[k][-1:], stop-start, axis=0))) if stride == 1
                         else archive[k][-1:] for k in archive.files}
        np.savez(folder/'observations.npz', **histories)
        path = folder/'checkpoint.json'
        meta = json.loads(path.read_bytes())
        meta.update(step_number=stop, field_steps=dict(E=stop, H_twice=2*stop+1, material=stop))
        if stride != 1:
            meta['observation_start'] = stop
        meta['files']['state.bin'] = record(folder/'state.bin')
        meta['files']['observations.npz'] = observation_record(folder/'observations.npz')
        path.write_text(json.dumps(meta), encoding='utf-8')
        local = FDTDState._load_checkpoint(folder, allow_mpi=True)
        try:
            f._fdtd._attach(local=local)
        except BaseException:
            local.close()
            raise
        previous = f._local_state
        f._fdtd._local = local
        previous.close()
        assert not previous._handle
        if stride == 1:
            f.work_history.extend([[self.rank+t/8, -self.rank-t/8] for t in range(start, stop)])
        elif hasattr(previous, '_analysis_rows'):
            local._analysis_rows = previous._analysis_rows
        self.accepted = record(folder/'state.bin')
        self.seeded = values

    @contextmanager
    def observe(self, trial, events):
        cls = _CoordinateRetileCandidate
        stage, publish = cls.stage, cls.publish
        handles = []

        def prepare(obj):
            result = stage(obj)
            handles.append(obj.state)
            if trial == 'field' and self.rank == 1:
                raise ValueError('synthetic field failure')
            return result

        def commit(obj):
            events.append('field')
            return publish(obj)

        try:
            with patch.object(cls, 'stage', prepare), patch.object(cls, 'publish', commit):
                yield
        finally:
            if trial != 'valid':
                assert all(not item._handle for item in handles), trial
                assert self.initial._handle and self.field._local_state is self.initial
        if trial == 'valid':
            assert handles == [self.field._local_state] and not self.initial._handle

    def check_saved(self, directory):
        path = directory/f'field-{self.rank}.bin'
        with ZipFile(path) as archive:
            meta = json.loads(archive.read('checkpoint.json'))
            for name, item in meta['files'].items():
                raw = archive.read(name)
                assert item == dict(size=len(raw), sha256=sha256(raw).hexdigest())
            data, values = arrays(ArchivePath(archive, 'state.bin'))
            if directory == self.source:
                for key, value in self.seeded.items():
                    assert values[key].tobytes() == value.tobytes(), key
            else:
                assert sha256(data).hexdigest() == self.accepted['sha256']

    def check(self, trial, accepted):
        path = self.snapshot(trial)/'state.bin'
        if not accepted:
            assert self.field._local_state is self.initial and record(path) == self.before
            return
        if trial == 'resumed':
            assert record(path) == self.accepted
            return
        work = self.field.work_history
        expected = [sum(i+t/8 for i in range(4 if t < self.cut else self.donors))
                    for t in range(self.cut if self.donors == 4 else self.end)]
        local = self.field._local_state
        if hasattr(local, '_observation_start'):
            assert local._observation_start == local.step_number and work == []
            assert all(len(block) == 1 for block in local._histories)
        else:
            assert work == ([[x, -x] for x in expected] if not self.rank else [[0., 0.]]*len(expected))
        self.accepted = record(path)
        records = []
        for i in range(self.donors):
            with ZipFile(self.source/f'field-{i}.bin') as archive:
                records.append(dict(json.loads(archive.read('checkpoint.json'))['mpi_tile'], rank=i))

        def read(i):
            with ZipFile(self.source/f'field-{i}.bin') as archive:
                return arrays(ArchivePath(archive, 'state.bin'))[1]

        compare_tiles(self.field._fdtd, arrays(path)[1], records, read, self.comm)

    def digest(self):
        return record(self.snapshot('comparison')/'state.bin')['sha256']

    def close(self):
        fdtd = self.field._fdtd
        halo = getattr(fdtd, '_tensor_halo', None)
        self.field.close()
        assert self.field.closed and not fdtd._local._handle and fdtd._comm is None
        assert halo is None or not halo.handle

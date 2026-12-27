"""Native Yee sample routing with synthetic buffers, no MPI or solver."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import weakref
from queue import Queue
from threading import Barrier, Event, Lock
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from salmonpy._direct_response import partition_ports
from salmonpy.coupled import CoupledStepper, NativeEHField, _sample_routes, _field_sampling_required
from salmonpy.errors import InputError, RuntimeFailure
from test_direct_response import Domain


class FieldSiteChecks(TestCase):
    def test_grid_map_widths_and_streaming(self):
        from salmonpy._point_timing import _GridMap
        for high, width in ((5, 1), (6, 2), (41, 4), (2000, 8), (2**31-1, 12)):
            raw = np.array([[high, high, high], [0, high, 0]], dtype=np.int32)
            packed = _GridMap(raw)
            self.assertEqual(packed.codes.nbytes, 2 * width)
            np.testing.assert_array_equal(packed.decode(), raw)
        raw = np.arange(4100 * 3, dtype=np.int32).reshape(-1, 3)
        field = object.__new__(NativeEHField)
        field._grid_map = _GridMap(raw)
        field.manifest = {}
        axes = tuple(np.arange(raw.size) * x for x in (1., -2., .5))
        field.calculation = NS(geometry=NS(grid=NS(coordinates=axes)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'field.json'
            field._save_manifest(path)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(field._manifest, {})
        self.assertEqual(data['grid_indices'], raw.tolist())
        self.assertEqual(data['sample_positions_bohr'], (raw * [1., -2., .5]).tolist())
        self.assertEqual(field.manifest, data)


    def test_regular_grid_reuses_layers(self):
        from salmonpy.coupled import _field_indices
        from salmonpy.layers import _LayerCells
        from salmonpy._point_timing import _GridMap
        cells = _LayerCells((38976, 77952), ((10, 20, 30), (60, 21, 50)),
                            ((29*64, 64), (21*64, 64)))
        indices = _field_indices(cells, range(1, 77953))
        dense = _GridMap(indices)
        mapped = _GridMap(indices, layer_cells=cells)
        self.assertEqual(mapped.sha256, dense.sha256)
        self.assertEqual(mapped.shape, dense.shape)
        self.assertIsNone(mapped.codes)
        self.assertIs(mapped._layer_cells, cells)
        self.assertEqual(dense.codes.nbytes, 311808)
        for rows in (slice(None), slice(4097, 4092, -1), [38976, 0, 38975, -1, 0],
                     np.array([], dtype=np.intp), np.arange(len(indices)) % 1024 == 0):
            np.testing.assert_array_equal(mapped.decode(rows), indices[rows])
        self.assertEqual(len(mapped), len(indices))

    def test_compact_indices_and_distributed_duplicates(self):
        from salmonpy.coupled import _field_indices, _site_tiles, _SITE_BLOCK
        keys = tuple(range(_SITE_BLOCK + 1))
        points = {p: (10 + p, 11, 12) for p in keys}
        indices = _field_indices(points, keys)
        self.assertEqual(indices.dtype, np.int32)
        self.assertTrue(indices.flags.c_contiguous)
        np.testing.assert_array_equal(indices, list(points.values()))
        owned = [cell for rank in range(5) for cells in _site_tiles(indices, rank, 5).values()
                 for cell in cells]
        self.assertCountEqual(owned, points.values())
        indices[-1] = indices[0]
        with self.assertRaisesRegex(InputError, 'one macro state'):
            for rank in range(5):
                _site_tiles(indices, rank, 5)
        for bad in ((1 << 32, 11, 12), (-1, 11, 12), (10., 11., 12.), (10, 11)):
            with self.assertRaises(InputError):
                _field_indices({0: bad}, (0,))
        with self.assertRaisesRegex(InputError, 'one field index'):
            _field_indices({1: (10, 11, 12)}, (0,))

    def test_power_of_two_site_spacing(self):
        from salmonpy.coupled import _site_tiles
        sites = (np.indices((16, 16, 16), dtype=np.int32).reshape(3, -1).T + 1) * 16
        loads = [sum(map(len, _site_tiles(sites, rank, 16).values())) for rank in range(16)]
        self.assertEqual(sum(loads), len(sites))
        self.assertGreater(min(loads), 0)
        self.assertLess(max(loads), 2 * len(sites) // 16)

    def test_same_tile_checks_only_site_neighborhoods(self):
        from salmonpy.coupled import _check_field_sites
        grid = NS(counts=(64,)*3, coordinates=(np.arange(64),)*3)
        sites = np.array([(16, 16, 16), (31, 31, 31)], dtype=np.int32)
        cube = np.zeros((18,)*3, dtype=np.int32)
        cube[8, 8, 8] = 1

        def raster(*, axes):
            for axis in axes:
                np.testing.assert_array_equal(axis, np.arange(15, 33))
            return cube

        geom = NS(grid=grid, shapes=(1,), _material_grid=raster)
        _check_field_sites(sites, geom, 2, 0, NS(size=1))
        cube[-1, -1, -1] = 1
        with self.assertRaisesRegex(InputError, 'vacuum'):
            _check_field_sites(sites, geom, 2, 0, NS(size=1))
        with self.assertRaisesRegex(InputError, 'boundaries'):
            _check_field_sites(sites + 23, geom, 2, 0, NS(size=1))

    def test_distributed_vacuum_halo(self):
        from salmonpy.coupled import _check_field_sites, _SITE_TILE
        from salmonpy._direct_response import agree_field_status
        indices = np.array([(15, 15, 15), (16, 33, 17), (49, 17, 30)], dtype=np.int32)
        grid = NS(counts=(64,)*3, coordinates=(np.arange(64),)*3)
        for obstacle, reason in [(None, None), ((16, 16, 16), 'vacuum'), ((15, 32, 16), 'vacuum'),
                                 ((50, 18, 31), 'vacuum'), ((51, 18, 31), None)]:
            domain = Domain(7)
            visits = []

            def raster(*, axes):
                shape = tuple(map(len, axes))
                visits.append(shape)
                out = np.zeros(shape, dtype=np.int32)
                if obstacle and all(x in axis for x, axis in zip(obstacle, axes)):
                    out[tuple(x - axis[0] for x, axis in zip(obstacle, axes))] = 1
                return out

            def worker(rank):
                geom = NS(grid=grid, shapes=(1,), _material_grid=raster)
                comm = domain.endpoint(rank)
                error = None
                try:
                    _check_field_sites(indices, geom, 0, 0, comm)
                except InputError as exc:
                    error = str(exc)
                if reason:
                    with self.assertRaisesRegex(InputError, reason):
                        agree_field_status(comm, error)
                else:
                    agree_field_status(comm, error)

            with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min'))}), ThreadPoolExecutor(7) as pool:
                list(pool.map(worker, range(7)))
            self.assertTrue(all(max(shape) <= _SITE_TILE + 2 for shape in visits))
            if not reason:
                self.assertEqual(len(visits), 3)


class SharedInputVerification(TestCase):
    def check_views(self, paths, expected, mode='performance'):
        from salmonpy.coupled import _verify_field_input
        from salmonpy._direct_response import agree_field_status
        world = Domain(4)
        nodes = [Domain(2), Domain(2)]
        released = []
        reads = []
        original = Path.open

        def tracked(path, *args, **kwargs):
            stream = original(path, *args, **kwargs)
            read = stream.read
            def record(size):
                block = read(size)
                reads.append(len(block))
                return block
            stream.read = record
            return stream

        def participant(rank):
            def split(kind, key):
                self.assertEqual((kind, key), ('shared', rank))
                peer = nodes[rank//2].endpoint(rank%2)
                return NS(rank=rank%2, bcast=peer.bcast, Free=lambda: released.append(rank))
            comm = NS(rank=rank, size=4, Split_type=split, allgather=world.endpoint(rank).allgather)
            error = None
            try:
                _verify_field_input(comm, paths[rank], expected, mode)
            except Exception as exc:
                error = str(exc)
            try:
                agree_field_status(comm, error)
            except InputError as exc:
                return str(exc)

        with patch.dict('sys.modules', mpi4py=NS(MPI=NS(COMM_TYPE_SHARED='shared'))), \
             patch.object(Path, 'open', tracked), ThreadPoolExecutor(4) as pool:
            results = list(pool.map(participant, range(4)))
        self.assertEqual(results, [results[0]]*4)
        self.assertEqual(sorted(released), list(range(4)) if mode == 'performance' else [])
        return results[0], sum(reads)

    def test_local_reuse_and_distinct_views(self):
        import hashlib
        data = b'a'*(1024*1024+17)
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            common = Path(folder)/'inputfile'
            other = Path(folder)/'copy'
            common.write_bytes(data)
            other.write_bytes(data)
            self.assertEqual(self.check_views([common]*4, digest), (None, 2*len(data)))
            self.assertEqual(self.check_views([common]*4, digest, 'checked'), (None, 4*len(data)))
            self.assertEqual(self.check_views([common]*3+[other], digest), (None, 3*len(data)))
            other.write_bytes(data[:-1]+b'b')
            for rank in (2, 3):
                paths = [common]*4
                paths[rank] = other
                self.assertIn('digest differs', self.check_views(paths, digest)[0])
                paths[rank] = Path(folder)/'missing'
                self.assertIn('missing', self.check_views(paths, digest)[0])

    def test_no_file_identity_or_split(self):
        import hashlib
        from salmonpy.coupled import _verify_field_input
        data = b'known content'
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'inputfile'
            path.write_bytes(data)
            with patch('salmonpy.coupled.stat.S_ISREG', return_value=False):
                self.assertEqual(self.check_views([path]*4, digest), (None, 4*len(data)))
            with self.assertRaisesRegex(InputError, 'digest differs'):
                _verify_field_input(NS(size=2), path, 'wrong', 'performance')

    def test_windows_input_view_distinguishes_creation_and_change(self):
        import hashlib
        from salmonpy import coupled
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'inputfile'
            path.write_bytes(b'known')
            digest = hashlib.sha256(b'known').hexdigest()
            info = path.stat()
            def handle(change):
                return NS(st_dev=info.st_dev, st_ino=info.st_ino, st_mode=info.st_mode,
                          st_size=info.st_size, st_mtime_ns=info.st_mtime_ns,
                          st_birthtime_ns=info.st_ctime_ns, st_ctime_ns=change)
            first = handle(info.st_ctime_ns+1)
            second = handle(info.st_ctime_ns+2)
            with patch.object(coupled, 'os', NS(name='nt', fstat=lambda fd: first)):
                stamp = coupled._verify_input_view(path, digest)
                self.assertEqual(stamp, coupled._input_stamp(first))
                with patch.object(coupled.os, 'fstat', side_effect=[first, second]):
                    with self.assertRaisesRegex(InputError, 'changed during verification'):
                        coupled._verify_input_view(path, digest, stamp)
                with patch.object(coupled.os, 'fstat', return_value=second):
                    with self.assertRaisesRegex(InputError, 'digest differs'):
                        coupled._verify_input_view(path, 'wrong', stamp)
                first.st_birthtime_ns += 1
                with self.assertRaisesRegex(InputError, 'changed during verification'):
                    coupled._verify_input_view(path, digest)

    def test_replacement_during_validation(self):
        import hashlib
        from salmonpy.coupled import _verify_input_view
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'inputfile'
            path.write_bytes(b'expected')
            old_stat = Path.stat
            def replace_before_stat(target):
                other = target.with_name('replacement')
                other.write_bytes(b'changed!')
                try:
                    other.replace(target)
                except PermissionError:
                    # Windows may lock an open file against replacement. Model
                    # the changed path metadata without removing the open file.
                    return old_stat(other)
                return old_stat(target)
            with patch.object(Path, 'stat', replace_before_stat):
                with self.assertRaisesRegex(InputError, 'changed during verification'):
                    _verify_input_view(path, hashlib.sha256(b'expected').hexdigest())


class FieldMapAgreement(TestCase):
    def exchange(self, maps, metadata, layers=None):
        from salmonpy._direct_response import agree_field_map
        domain = Domain(len(maps))
        def participant(rank):
            peer = domain.endpoint(rank)
            blocks = []
            def receive(block, root):
                blocks.append((block.shape, block.dtype))
                peer.Bcast(block, root)
            def reduce(flags, totals):
                self.assertEqual((flags.shape, flags.dtype), ((3,), np.dtype(np.int64)))
                totals[:] = np.sum(peer.allgather(flags), axis=0)
            comm = NS(rank=rank, size=len(maps), bcast=peer.bcast, Bcast=receive, Allreduce=reduce)
            try:
                agree_field_map(comm, maps[rank], metadata[rank], 'field configuration differs',
                                layers=None if layers is None else layers[rank])
            except InputError as exc:
                return blocks, str(exc)
            return blocks, None

        with ThreadPoolExecutor(len(maps)) as pool:
            results = list(pool.map(participant, range(len(maps))))
        self.assertEqual(results, [results[0]] * len(maps))
        return results[0]

    def test_layer_native_arguments(self):
        from salmonpy.coupled import _field_indices, _field_init_arguments, _check_field_sites
        from salmonpy.layers import _LayerCells
        from salmonpy._point_timing import _GridMap
        cells = _LayerCells((38976, 77952), ((10, 20, 30), (60, 21, 50)),
                            ((29*64, 64), (21*64, 64)))
        ids = range(1, len(cells)+1)
        dense = _field_indices(cells, ids)
        lib = NS(sp_eh_init=NS(), sp_eh_init_layers=NS())
        with patch('salmonpy.coupled._field_indices', side_effect=AssertionError('dense allocation')):
            view, layers, fn, args = _field_init_arguments(lib, cells, ids)
            self.assertIs(fn, lib.sp_eh_init_layers)
            self.assertEqual(len(fn.argtypes), 4)
            self.assertEqual(args[0], 2)
            self.assertEqual(args[1].nbytes, 48)
            self.assertEqual(args[1].dtype, np.int32)
            self.assertTrue(args[1].flags.c_contiguous)
            self.assertEqual(args[1].tolist(), [[38976,10,20,30,1856,64],[77952,60,21,50,1344,64]])
            self.assertEqual(_GridMap(view, layer_cells=cells).sha256, _GridMap(dense).sha256)
            geometry = NS(grid=NS(counts=(101,80,128)), shapes=())
            _check_field_sites(view, geometry, 0, 40, NS(rank=0, size=4))
            with self.assertRaisesRegex(InputError, 'incident source'):
                _check_field_sites(view, geometry, 0, 88, NS(rank=0, size=4))
            maps = [view, dense, view]
            self.assertEqual(self.exchange(maps, [0]*3, [layers,None,layers]), ([],None))
            blocks, error = self.exchange([dense,view,view], [0]*3)
            self.assertEqual(len(blocks), 20)
            self.assertIsNone(error)
        for points, runtime in ((dict(cells), lib), (cells, NS(sp_eh_init=NS()))):
            raw, _, fn, args = _field_init_arguments(runtime, points, ids)
            self.assertIs(fn, runtime.sp_eh_init)
            self.assertIs(args[0], raw)
            np.testing.assert_array_equal(raw, dense)

    def test_compact_layer_map(self):
        from salmonpy.coupled import _field_indices, _field_layer_map
        from salmonpy.layers import _LayerCells
        cells = _LayerCells((38976, 77952), ((10, 20, 30), (60, 21, 50)),
                            ((29*64, 64), (21*64, 64)))
        ids = range(1, len(cells)+1)
        layers = _field_layer_map(cells, ids)
        self.assertEqual(len(layers), 2)
        self.assertIsNone(_field_layer_map(cells, ids[::-1]))
        self.assertIsNone(_field_layer_map({}, ids))
        data = _field_indices(cells, ids)
        meta = ['performance']*3
        mixed = [layers, None, layers]
        self.assertEqual(self.exchange([data, data.astype('>u8'), data], meta, mixed), ([], None))
        blocks, error = self.exchange([data]*3, meta, [None, layers, layers])
        self.assertEqual(len(blocks), 20)
        self.assertIsNone(error)
        for row in (0, 4095, 4096, 38975, 38976, 77951):
            changed = data.copy()
            changed[row, 1] += 1
            blocks, error = self.exchange([data, changed, data[:-1]], meta, mixed)
            self.assertEqual(blocks, [])
            self.assertIn('row_count=1, indices=1', error)
        self.assertIn('indices=1', self.exchange([data[::-1], data, data], meta, mixed)[1])
        self.assertIn('metadata=1', self.exchange([data]*3, ['a','b','a'], mixed)[1])

    def test_lazy_layer_agreement(self):
        from salmonpy.coupled import _field_input_digest
        from salmonpy.geometry import Grid
        from salmonpy.layers import _LayerCells
        from salmonpy.fdtd import _GridObservations
        grid = Grid((101, 80, 128), (.3, .125, .7))
        cells = _LayerCells((38976, 77952), ((10, 20, 30), (60, 21, 50)),
                            ((29*64, 64), (21*64, 64)))
        axes = grid.coordinates
        def digest(rows):
            return _field_input_digest(('head', rows, 'tail'))
        eager = digest(tuple(tuple(float(a[i]) for a,i in zip(axes,cell))
                             for cell in cells.values()))
        rows = _GridObservations(grid, cells, range(1, 77953))
        maps = [np.zeros((1, 3), dtype=np.int64)] * 3
        lazy = digest(rows)
        self.assertEqual(lazy, eager)
        self.assertIsNone(self.exchange(maps, [lazy, eager, lazy])[1])
        reverse = digest(_GridObservations(grid, cells, range(77952, 0, -1)))
        self.assertIn('field configuration differs', self.exchange(maps, [lazy, reverse, eager])[1])

    def test_observation_input_agreement(self):
        from salmonpy.coupled import _field_input_digest
        points = [(1.,2.,3.)] * 77952
        parts = ('prefix',points,'suffix')
        digest = _field_input_digest(parts)
        self.assertEqual(len(digest), 32)
        maps = [np.zeros((1, 3), dtype=np.int64)] * 3
        self.assertIsNone(self.exchange(maps, [digest] * 3)[1])
        points[-1] = (1.,2.,np.nextafter(3.,4.))
        changed = _field_input_digest(parts)
        self.assertIn('field configuration differs', self.exchange(maps, [digest, changed, digest])[1])

    def test_bounded_blocks_and_exact_integer_comparison(self):
        from salmonpy._direct_response import _MAP_BLOCK_ROWS as n
        data = np.arange(3 * (2*n + 1)).reshape(-1, 3)
        meta = ['performance'] * 3
        blocks, error = self.exchange([data, data.astype(np.uint32), data.astype('>i8')], meta)
        self.assertIsNone(error)
        self.assertEqual(blocks, [((n, 3), np.uint32)] * 2 + [((1, 3), np.uint32)])
        data[0, 0] = 2**60
        other = data.astype(np.uint64)
        other[0, 0] += np.uint64(1)
        blocks, error = self.exchange([data, other, data], meta)
        self.assertIn('indices=1', error)
        self.assertEqual(blocks[0][1], np.uint64)
        blocks, error = self.exchange([data[:0]] * 3, meta)
        self.assertEqual((blocks, error), ([], None))

    def test_drain_on_first_boundary_last_and_order_mismatch(self):
        from salmonpy._direct_response import _MAP_BLOCK_ROWS as n
        data = np.arange(3 * (2*n + 1)).reshape(-1, 3)
        for row in (0, n-1, n, 2*n):
            other = data.copy()
            other[row, 2] += 1
            blocks, error = self.exchange([data, data[:-1], other, data[::-1]], ['checked'] * 4)
            self.assertEqual(len(blocks), 3)
            self.assertIn('row_count=1, indices=2', error)

    def test_coordinate_grid_controls(self):
        maps = [np.array([[2, 3, 4]], dtype=np.int64)]*3
        base = ('performance', (3, 1, 1), True)
        for changed in (('performance', (1, 3, 1), True), ('performance', (3, 1, 1), False)):
            blocks, error = self.exchange(maps, [base, changed, base])
            self.assertEqual(len(blocks), 1)
            self.assertIn('metadata=1', error)

    def test_native_descriptor_and_coordinate_mode(self):
        data = np.array([[1, 2, 3]])
        native = ('input', 'sha', 'directory', 'performance')
        for i in range(len(native)):
            changed = (*native[:i], 'different', *native[i+1:])
            blocks, error = self.exchange([data] * 3, [native, changed, native])
            self.assertEqual(len(blocks), 1)
            self.assertIn('metadata=1', error)
        self.assertIn('metadata=1', self.exchange([data] * 2, ['checked', 'performance'])[1])


class HistoryIntervals(TestCase):
    def writer_comm(self, domain, rank):
        comm = domain.endpoint(rank)

        def reduce(data, result, op, root):
            self.assertEqual((op, root, data.shape, data.dtype), ('min', 0, (1,), np.int64))
            self.assertEqual(result is None, rank != root)
            domain.trace.append(('writer-vote', rank))
            domain.values[rank] = int(data[0])
            domain.sync.wait()
            if rank == root:
                result[0] = min(domain.values)
            domain.sync.wait()

        comm.Reduce = reduce
        return comm

    def run_interval(self, path, fault=None, start=0):
        domain = Domain(4)
        owners = ([3, 1], [1, 0], [], [2, 3])
        sources = ([0], [1, 0], [], [0])
        points = (7, 11, 91, 2**65)
        expected = []

        def worker(rank):
            rows = np.array(owners[rank], dtype=np.intp)
            offsets = list(sources[rank])
            if rank == 0 and fault == 'duplicate':
                offsets.append(1)
            if rank == 3 and fault == 'missing':
                offsets.clear()
            if rank == 1 and fault == 'range':
                offsets.append(2)
            comm = self.writer_comm(domain, rank)
            context = NS(group=NS(role='field'), solver_comm=comm, plan=NS(point_ids=points))
            driver = object.__new__(CoupledStepper)
            driver.field = NS(point_ids=points)
            driver.response = NS(context=context, _owned_rows=rows,
                                 _direct_routes=NS(drives=((9, np.array(offsets, dtype=np.intp)),)))
            frames = []
            for step in range(start, start + 3):
                data = np.arange(12, dtype=float).reshape(4, 3)[rows] + step * 20
                data[data == 0] = -0.
                if rank == 0:
                    data[1] = -999  # Secondary copy must not be used.
                frames.append(dict(field_time=step * .25, J_charge=data, E_at_points=-data))
            if fault == 'metadata' and rank == 2:
                frames[-1]['field_time'] += 1
            if fault == 'empty-root' and not rank:
                frames.clear()
            if fault == 'bad-dtypes' and rank in (1, 3):
                frames[0]['J_charge'] = frames[0]['J_charge'].astype(np.float32)
            if fault == 'increasing' and rank == 2:
                frames.reverse()
            if not fault:
                dense = driver.gather_history(frames)
                if rank == 0:
                    expected.extend(dense)
            broadcast = comm.allgather
            comm.bcast = lambda value, root: broadcast(value)[root]
            comm.gather = comm.allgather = lambda *a, **kw: self.fail('unexpected history gather')
            if fault:
                reason = {'empty-root': 'field rank 0: .*empty history',
                          'disk full': 'field rank 1: .*disk full',
                          'bad-dtypes': 'field rank 1: .*float64'}.get(fault, fault)
                with self.assertRaisesRegex(InputError, reason):
                    driver.save_history_interval(path, frames)
            else:
                driver.save_history_interval(path, frames)

        with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min', MAX='max'))}), ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))
        if fault:
            return
        manifest = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['frames'], [{'field_time': f['field_time']} for f in expected])
        self.assertEqual(manifest['point_count'], len(points))
        actual = {key: np.empty((3, 4, 3)) for key in manifest['columns']}
        seen = []
        self.assertFalse((path/'field-2.npz').exists())
        for shard in path.glob('field-*.npz'):
            with np.load(shard, allow_pickle=False) as block:
                rows = block['rows']
                seen.extend(rows)
                self.assertEqual(list(block['point_ids']), [str(points[i]) for i in rows])
                for key in actual:
                    actual[key][:, rows] = block[key]
        self.assertCountEqual(seen, range(4))
        for key in actual:
            self.assertEqual(actual[key].tobytes(), np.stack([f[key] for f in expected]).tobytes())

    def test_coverage_reuse_and_collective_refresh(self):
        from salmonpy import _direct_response as direct
        domain = Domain(4)
        points = (7, 11, 91, 100)
        exchanges = [[] for _ in points]
        original = direct._exchange

        def exchange(comm, buckets, tag):
            exchanges[comm.rank].append(tag)
            return original(comm, buckets, tag)

        def worker(rank):
            rows = np.array(([3, 1], [1, 0], [], [2, 3])[rank], dtype=np.intp)
            offsets = np.array(([0], [0, 1], [], [0])[rank], dtype=np.intp)
            context = NS(group=NS(role='field'), solver_comm=domain.endpoint(rank),
                         plan=NS(point_ids=points))
            driver = object.__new__(CoupledStepper)
            driver.field = NS(point_ids=points)
            response = driver.response = NS(context=context, _owned_rows=rows,
                                            _direct_routes=NS(drives=((9, offsets),)))

            def save(step, reason=None):
                frames = [dict(field_time=float(step), J_charge=np.repeat(rows[:, None], 3, axis=1).astype(float))]
                target = Path(folder)/str(step)
                if reason:
                    with self.assertRaisesRegex(InputError, reason):
                        driver.save_history_interval(target, frames)
                    self.assertFalse(target.exists())
                else:
                    driver.save_history_interval(target, frames)

            save(1)
            first = response._interval_coverage
            save(2)
            self.assertIs(first, response._interval_coverage)
            if rank == 2:
                del response._interval_coverage
            save(3)
            self.assertNotEqual(first.generation, response._interval_coverage.generation)
            if rank == 1:
                response._interval_coverage = first
            save(4)
            # Only one peer mutates an array in place, preserving its length.
            if rank == 0:
                offsets[0] = 1
            save(5, 'duplicate|missing')
            if rank == 0:
                offsets[0] = 0
            if rank == 1:
                rows[:] = rows[::-1]
            save(6)
            save(7)
            if rank == 1:
                rows[0] = rows[1]
            save(8, 'duplicate local')
            if rank == 1:
                rows[0] = 0
            if rank == 3:
                driver.field.point_ids = points[::-1]
            save(9, 'point order')

        with tempfile.TemporaryDirectory() as folder, patch.object(direct, '_exchange', exchange), \
                patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min'))}), ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))
            self.assertEqual(exchanges, [[27140] * 5] * 4)
            for step in (6, 7):
                with np.load(Path(folder)/str(step)/'field-1.npz', allow_pickle=False) as data:
                    np.testing.assert_array_equal(data['rows'], [0, 1])
                    np.testing.assert_array_equal(data['J_charge'][0, :, 0], [0., 1.])

    def test_marker_readers_and_failed_visibility(self):
        from threading import local
        from salmonpy import _direct_response as direct

        domain = Domain(9)
        points = (1, 2)
        thread = local()
        checks = [[] for _ in range(domain.size)]
        original = direct._check_history_marker

        def check(path, token):
            checks[thread.rank].append(path.name)
            if path.name == 'first' and thread.rank == 7:
                token = 'wrong-root'
            if path.name == 'missing' and thread.rank == 8:
                raise FileNotFoundError('missing marker')
            original(path, token)

        def worker(rank):
            thread.rank = rank
            rows = np.array({1: [0], 8: [1]}.get(rank, []), dtype=np.intp)
            ctx = NS(group=NS(role='field'), solver_comm=domain.endpoint(rank), plan=NS(point_ids=points))
            response = NS(context=ctx, _owned_rows=rows,
                          _direct_routes=NS(drives=((9, np.arange(len(rows))),)))
            frames = [dict(field_time=1., J_charge=np.zeros((len(rows), 3)))]
            for name in ('first', 'retry', 'reuse', 'missing', 'again', 'move', 'last'):
                path = (other if name in ('move', 'last') else root)/name
                if name in ('first', 'missing'):
                    with self.assertRaisesRegex(InputError, 'not shared|missing marker'):
                        direct.save_history_interval(response, path, frames, points)
                    self.assertFalse((path/'manifest.json').exists())
                    self.assertFalse(list(path.glob('*.npz')))
                else:
                    direct.save_history_interval(response, path, frames, points)

        with tempfile.TemporaryDirectory() as folder, patch.object(direct, '_HISTORY_MAX_GROUP', 8), \
                patch.object(direct, '_check_history_marker', check), \
                patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min', MAX='max'))}), \
                ThreadPoolExecutor(domain.size) as pool:
            root = Path(folder)
            other = root/'another-root'
            other.mkdir()
            list(pool.map(worker, range(domain.size)))
        for rank, names in enumerate(checks):
            expected = ['first', 'retry', 'again', 'move']
            if rank in (0, 8):
                expected = ['first', 'retry', 'reuse', 'missing', 'again', 'move', 'last']
            self.assertEqual(names, expected)

    def test_split_marker_readers(self):
        from salmonpy._direct_response import _history_marker_reader
        readers = [r for r in range(16) if _history_marker_reader(r, 16, 8, 0)]
        self.assertEqual(readers, [0, 1, 9])

    def test_capacity_changes_with_interval_and_cached_peak(self):
        from salmonpy import _direct_response as direct
        domain = Domain(11)
        points = tuple(range(15))
        peak_votes = []
        votes = [[] for _ in range(domain.size)]
        broadcasts = [[] for _ in range(domain.size)]
        from threading import local
        thread = local()
        marker_reads = [[] for _ in range(domain.size)]
        original = direct._check_history_marker

        def check(path, token):
            marker_reads[thread.rank].append(int(path.name))
            original(path, token)

        def worker(rank):
            comm = self.writer_comm(domain, rank)
            thread.rank = rank
            broadcast = comm.Bcast
            def notify(value, root):
                broadcast(value, root)
                broadcasts[rank].append((root, value.nbytes, int(value[0])))
            comm.Bcast = notify
            reduce = comm.Allreduce

            def count(data, result, op='sum'):
                votes[rank].append((op, data.nbytes))
                if op == 'max':
                    peak_votes.append(rank)
                reduce(data, result, op)

            comm.Allreduce = count
            rows = np.array([8, 11, 12, 13, 14] if rank == 8 else [rank], dtype=np.intp)
            context = NS(group=NS(role='field'), solver_comm=comm, plan=NS(point_ids=points))
            driver = object.__new__(CoupledStepper)
            driver.field = NS(point_ids=points)
            driver.response = NS(context=context, _owned_rows=rows,
                                 _direct_routes=NS(drives=((12, np.arange(len(rows))),)))
            for steps in (1, 32, 256):
                frames = [dict(field_time=t, J_charge=np.full((len(rows), 3), rank + t, dtype=float))
                          for t in range(steps)]
                driver.save_history_interval(Path(folder)/str(steps), frames)
                self.assertEqual(driver.response._interval_coverage.max_rows, 5)

        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(domain.size) as pool, \
                patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min', MAX='max'))}), \
                patch.object(direct, '_check_history_marker', check), \
                patch.object(direct, '_HISTORY_TARGET_BYTES', 24000):
            list(pool.map(worker, range(domain.size)))
            self.assertCountEqual(peak_votes, range(domain.size))
            for calls in votes:
                self.assertEqual(len(calls), 2*3+3)
                self.assertEqual(calls.count(('min', 120)), 3)
            for rank, roots in enumerate(broadcasts):
                self.assertEqual(domain.trace.count(('writer-vote', rank)), 3)
                self.assertEqual(roots, [(0, 1, 0), (0, 8, 0)]*3)
            for rank, reads in enumerate(marker_reads):
                self.assertEqual(reads, [1, 32, 256] if rank % 4 == 0 else [1, 256])
            for steps, width in ((1, 11), (32, 4), (256, 1)):
                path = Path(folder)/str(steps)
                manifest = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(manifest.get('ranks_per_file', 1), width)
                self.assertEqual(len(list(path.glob('*.npz'))), (domain.size + width - 1) // width)
                for rank in range(domain.size):
                    name = f'group-{rank//width*width}' if width > 1 else f'field-{rank}'
                    prefix = f'field-{rank}/' if width > 1 else ''
                    with np.load(path/(name+'.npz'), allow_pickle=False) as data:
                        self.assertEqual(len(data[prefix+'rows']), 5 if rank == 8 else 1)
                        np.testing.assert_array_equal(data[prefix+'J_charge'][:, 0, 0], np.arange(steps) + rank)

    def test_history_group_limits(self):
        from salmonpy._direct_response import _history_group_size
        self.assertEqual(_history_group_size(640000, 1, 64, 6, 6), 128)
        self.assertEqual(_history_group_size(640000, 10000, 64, 6, 6), 1)
        self.assertEqual(_history_group_size(7, 1, 1, 1, 1), 1)

    def test_grouped_files_and_failure_drain(self):
        from salmonpy import _direct_response as direct
        for active in (7, 10):
            domain = Domain(11)
            endpoints = [domain.endpoint(i) for i in range(domain.size)]
            points = tuple(2**70 + i for i in range(active))
            original_write = direct._append_history
            original_records = direct._history_records
            sizes = []

            def fail_write(archive, prefix, records):
                if prefix == 'field-3/':
                    name = next(records)
                    archive.writestr(prefix + name, next(records))
                    raise OSError('output full')
                return original_write(archive, prefix, records)

            def fail_sender(rows, *args):
                for item in original_records(rows, *args):
                    if len(rows) and rows[0] == 2 and item == 'J_charge.npy':
                        raise ValueError('sender failed')
                    yield item

            def worker(rank):
                comm = endpoints[rank]
                send = comm.send

                def bounded(packet, dest, tag):
                    if packet is not None:
                        sizes.append(sum(map(len, packet)))
                    send(packet, dest=dest, tag=tag)

                comm.ssend = bounded
                rows = np.array([rank-1] if 0 < rank <= active else [], dtype=np.intp)
                offsets = np.arange(len(rows))
                driver = object.__new__(CoupledStepper)
                driver.field = NS(point_ids=points)
                driver.response = NS(context=NS(group=NS(role='field'), solver_comm=comm,
                                                plan=NS(point_ids=points)), _owned_rows=rows,
                                     _direct_routes=NS(drives=((12, offsets),)))
                frames = [dict(field_time=t, J_charge=np.full((len(rows), 3), rank+t, dtype=float))
                          for t in range(4)]
                if fault:
                    with self.assertRaisesRegex(InputError, fault):
                        driver.save_history_interval(path, frames)
                else:
                    driver.save_history_interval(path, frames)

            with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(domain.size) as pool, \
                    patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min', MAX='max'))}), \
                    patch.object(direct, '_HISTORY_MAX_GROUP', 8), \
                    patch.object(direct, '_HISTORY_PACKET', 64):
                for fault in ('output full', 'sender failed', None):
                    path = Path(folder)/str(fault)
                    with patch.object(direct, '_append_history',
                                      fail_write if fault == 'output full' else original_write), \
                            patch.object(direct, '_history_records',
                                         fail_sender if fault == 'sender failed' else original_records):
                        list(pool.map(worker, range(domain.size)))
                    self.assertTrue(all(q.empty() for q in domain.links.values()))
                    self.assertEqual((path/'manifest.json').exists(), not fault)
                self.assertLessEqual(max(sizes), 64)
                manifest = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(manifest['ranks_per_file'], 8)
                self.assertEqual(manifest['schema'], 'salmonpy.field-history/2')
                self.assertEqual(len(list(path.glob('*.npz'))), 1 if active == 7 else 2)
                for rank in range(1, active + 1):
                    with np.load(path/f'group-{rank//8*8}.npz', allow_pickle=False) as data:
                        prefix = f'field-{rank}/'
                        self.assertEqual(data[prefix+'rows'].tolist(), [rank-1])
                        self.assertEqual(data[prefix+'point_ids'].tolist(), [str(points[rank-1])])
                        expected = np.repeat(np.arange(rank, rank+4, dtype=float), 3).reshape(4, 1, 3)
                        self.assertEqual(data[prefix+'J_charge'].tobytes(), expected.tobytes())

    def test_streamed_shard_matches_stacked_arrays(self):
        from salmonpy import _direct_response as direct
        keys = direct._FRAME_ARRAYS
        n = direct._HISTORY_BLOCK_ROWS
        for count in (n - 1, n, n + 1, 2*n + 3):
            points = tuple(range(count - 1)) + (2**80,)
            primary = np.arange(0, 2*count, 2)
            rows = np.roll(np.arange(count), -1)
            data = np.arange(6*count, dtype=float).reshape(3, -1).T
            data[0, 0] = -0.
            frames = [{k: data if i == 0 else data + i for k in keys} for i in range(3)]
            with self.subTest(count=count), tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/'part.npz'
                with path.open('xb') as stream, patch.object(np, 'stack', side_effect=AssertionError):
                    direct._write_history_shard(stream, rows, points, primary, frames, keys)
                with np.load(path, allow_pickle=False) as archive:
                    self.assertEqual(archive.files, ['rows', 'point_ids', *keys])
                    np.testing.assert_array_equal(archive['rows'], rows)
                    ids = np.asarray([str(points[i]) for i in rows])
                    self.assertEqual(archive['point_ids'].dtype, ids.dtype)
                    np.testing.assert_array_equal(archive['point_ids'], ids)
                    for key in keys:
                        expected = np.stack([frame[key][primary] for frame in frames])
                        self.assertEqual(archive[key].shape, expected.shape)
                        self.assertEqual(archive[key].tobytes(), expected.tobytes())

    def test_distributed_intervals(self):
        with tempfile.TemporaryDirectory() as folder:
            for start in (0, 3):
                self.run_interval(Path(folder)/str(start), start=start)
            self.run_interval(Path(folder)/'0', 'FileExistsError')

    def test_single_frame_requires_numeric_time(self):
        points = (7,)
        driver = object.__new__(CoupledStepper)
        driver.field = NS(point_ids=points)
        driver.response = NS(context=NS(group=NS(role='field'), solver_comm=Domain(1).endpoint(0),
                                        plan=NS(point_ids=points)), _owned_rows=np.array([0]),
                             _direct_routes=NS(drives=((9, np.array([0])),)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'bad-time'
            for time in (None, True, '1', np.nan, np.inf, -np.inf):
                with self.subTest(time=time), self.assertRaisesRegex(InputError, 'finite number'):
                    driver.save_history_interval(path, [dict(field_time=time, J_charge=np.zeros((1, 3)))])
                self.assertFalse(path.exists())

    def test_setup_failure_stops_all_writers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'unavailable'
            with patch.object(Path, 'write_text', side_effect=OSError('marker write failed')):
                self.run_interval(path, 'field rank 0: .*marker write failed')
            self.assertFalse(list(path.glob('*.npz')))
            self.assertFalse((path/'manifest.json').exists())

    def test_short_manifest_write_never_publishes(self):
        original = Path.open

        def open_partial(path, *args, **kwargs):
            stream = original(path, *args, **kwargs)
            if path.name == '.manifest' and 'x' in stream.mode:
                write = stream.write
                stream.write = lambda data: write(data[:-1])
            return stream

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'partial'
            with patch.object(Path, 'open', open_partial):
                self.run_interval(path, 'field rank 0: .*short history manifest write')
            self.assertTrue((path/'.manifest').is_file())
            self.assertFalse((path/'manifest.json').exists())

    def test_manifest_publication_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'unpublished'
            with patch('os.link', side_effect=OSError('publication failed')):
                self.run_interval(path, 'publication failed')
            self.assertTrue(list(path.glob('field-*.npz')))
            self.assertFalse((path/'manifest.json').exists())

    def test_incomplete_intervals_never_publish(self):
        with tempfile.TemporaryDirectory() as folder:
            for fault in ('duplicate', 'missing', 'range', 'metadata', 'increasing', 'disk full',
                          'empty-root', 'bad-dtypes'):
                path = Path(folder)/fault
                from salmonpy import _direct_response as direct
                original = direct._write_history_shard
                def write(stream, *args):
                    if fault == 'disk full' and stream.name.endswith('field-1.npz'):
                        stream.write(b'partial')
                        raise OSError('disk full')
                    original(stream, *args)
                with self.subTest(fault=fault), patch.object(direct, '_write_history_shard', write):
                    self.run_interval(path, fault)
                    self.assertFalse((path/'manifest.json').exists())


@patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min', INT32_T='i32', INT64_T='i64'))})
class NativeSamples(TestCase):
    def test_sampling_vote_tracks_changing_remote_observers(self):
        votes = [None] * 4
        sync = Barrier(4, timeout=4)

        def participant(rank):
            def reduce(flag, count):
                self.assertEqual((flag.shape, flag.dtype), ((1,), np.dtype(np.int64)))
                votes[rank] = int(flag[0])
                sync.wait()
                count[0] = sum(votes)
                sync.wait()

            comm = NS(size=4, Allreduce=reduce, allgather=lambda value: self.fail('unexpected gather'))
            return [_field_sampling_required(comm, rank in active, 'performance')
                    for active in ((), (3,), (0, 2), (), (0, 1, 2, 3))]

        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(participant, range(4))),
                             [[False, True, True, False, True]] * 4)

    def test_sampling_vote_singleton_and_checked(self):
        comm = NS(size=1, Allreduce=lambda *args: self.fail('unexpected reduction'),
                  allgather=lambda value: [value, True])
        for flag in (False, True):
            self.assertIs(_field_sampling_required(comm, flag, 'performance'), flag)
        comm.size = 2
        self.assertTrue(_field_sampling_required(comm, False, 'checked'))

    def test_lazy_initial_samples(self):
        field = object.__new__(NativeEHField)
        field.point_ids = range(77952)
        field.current_rows = np.array([3, 7, 77951])
        local = field._owned_initial_samples('A')
        self.assertEqual(local.nbytes, 72)
        self.assertNotIn('A', vars(field))
        self.assertEqual(field.A.shape, (77952, 3))
        field.A[7, 1] = 5.
        np.testing.assert_array_equal(field._owned_initial_samples('A'), field.A[field.current_rows])
        self.assertNotIn('E', vars(field))
        self.assertFalse(field.E.any())
        self.assertIsNot(field.A, field.E)

    def test_checked_keeps_dense_layout(self):
        field = object.__new__(NativeEHField)
        field._execution_mode = 'checked'
        field.A = field.E = np.ones((4, 3))
        field._pack_ports()
        self.assertFalse(hasattr(field, '_port_peers'))
        self.assertEqual(field.A.shape, (4, 3))

    def test_striped_directory_and_writer_only_manifest(self):
        owners = ((), (5, 1, 3), (4, 2, 1), (), (0, 1, 3, 6))
        domain = Domain(len(owners))

        def worker(rank):
            comm = domain.endpoint(rank)
            gather = comm.allgather

            comm.allgather = lambda value: self.fail('unexpected field allgather')
            field = object.__new__(NativeEHField)
            field.current_rows = np.asarray(owners[rank], dtype=np.intp)
            layout = partition_ports(comm, field.current_rows, 7)
            self.assertEqual(set(layout.owners), set(range(rank, 7, len(owners))))
            for row, ranks in layout.owners.items():
                self.assertEqual(ranks, [k for k, part in enumerate(owners) if row in part])
            self.assertEqual(layout.shared, {row: ranks for row, ranks in
                             [(1, (1, 2, 4)), (3, (1, 4))] if row in owners[rank]})
            def counts(send, recv, root):
                self.assertEqual(send.dtype, np.int64)
                parts = gather(int(send[0]))
                if rank == root:
                    recv[:] = parts
                else:
                    self.assertIsNone(recv)

            def collect(send, recv, root):
                self.assertEqual(send.dtype, np.int32)
                parts = gather(send)
                if rank == root:
                    flat, sizes, datatype = recv
                    self.assertEqual(datatype, 'i32')
                    self.assertEqual(list(sizes), list(map(len, owners)))
                    flat[:] = np.concatenate(parts)
                else:
                    self.assertIsNone(recv)

            comm.Gather, comm.Gatherv = counts, collect
            comm.gather = lambda *args, **kwargs: self.fail('object ownership gather')
            field.point_ids = tuple(range(7))
            field._port_layout = layout
            field.manifest = {}
            field._write_manifest = lambda: None
            response = NS(context=NS(solver_comm=comm))
            CoupledStepper._configure_current_routing(NS(response=response, field=field))
            self.assertEqual(hasattr(response, '_field_current_rows_by_rank'), rank == 0)
            if rank == 0:
                packed = response._field_current_rows_by_rank
                key = 'current_rows_by_field_rank'
                self.assertIs(field._manifest[key], packed)
                self.assertEqual(packed.values.nbytes, 4 * sum(map(len, owners)))
                self.assertEqual(packed.offsets.nbytes, 8 * (len(owners) + 1))
                self.assertFalse(packed.values.flags.writeable)
                values = np.arange(21).reshape(7, 3)
                for part, expected in zip(packed, owners):
                    np.testing.assert_array_equal(values[part], values[list(expected)])
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / 'field.json'
                    field._save_manifest(path)
                    self.assertEqual(json.loads(path.read_bytes())[key], list(map(list, owners)))
                    self.assertIs(field._manifest[key], packed)
                self.assertEqual(field.manifest[key], list(map(list, owners)))
                field.manifest[key][1].clear()
                self.assertEqual(list(packed)[1].tolist(), list(owners[1]))
            else:
                self.assertNotIn('current_rows_by_field_rank', field.manifest)

        with ThreadPoolExecutor(len(owners)) as pool:
            list(pool.map(worker, range(len(owners))))

    @patch('salmonpy.coupled._select_response_admission', return_value=True)
    @patch('salmonpy.api._bind_field_operations')
    def test_distributed_grid_lifetime(self, bind, admission):
        from salmonpy.coupled import _setup_current_routing
        from salmonpy.coordinate_coupling import CoordinateEHField
        from salmonpy._point_timing import _GridMap
        from salmonpy.layers import _LayerCells
        cells = _LayerCells((4096, 4101), ((0, 1, 2), (80, 30, 50)), ((256, 16), (5, 5)))
        raw = np.array(list(cells.values()), dtype=np.int32)
        axes = tuple(np.arange(raw.size, dtype=float) for _ in range(3))
        owners = [np.arange(0, len(raw), 2), np.arange(1, len(raw), 2),
                  np.array([2, 7]), np.array([], dtype=np.intp)]
        for cls, layer_cells in ((NativeEHField, None), (NativeEHField, cells), (CoordinateEHField, None)):
            with self.subTest(cls=cls), tempfile.TemporaryDirectory() as folder:
                domain = Domain(len(owners))

                def worker(rank):
                    comm = domain.endpoint(rank)
                    field = object.__new__(cls)
                    field.context = NS(solver_comm=comm, is_leader=rank == 0)
                    field._mpi, field._comm = True, comm
                    field.directory = Path(folder)
                    field.point_ids = tuple(range(len(raw)))
                    field.manifest = {'status': 'started'}
                    field._grid_map = _GridMap(raw, layer_cells=layer_cells)
                    field.current_rows = rows = owners[rank]
                    field._port_layout = partition_ports(comm, rows, len(raw))
                    if cls is NativeEHField:
                        self.assertNotIn('A', vars(field))
                        self.assertNotIn('E', vars(field))
                        field._execution_mode = 'performance'
                        field.calculation = NS(geometry=NS(grid=NS(coordinates=axes)))
                        field.lib = NS(sp_eh_sample_mask=None)
                        def mask(fn, n, values):
                            values.fill(0)
                            if rank < 2:
                                values[rows] = 1
                            return 0
                        field._call = mask
                    else:
                        field.execution_mode = 'performance'
                        field._tiled = False
                        field.indices = raw + 1
                        field.A = field.E = np.zeros(raw.shape)
                        field._local_A = field._local_E = field.A
                        field.volumes = field._grid_volumes = field._local_volumes = np.ones(len(raw))
                    response = NS(context=field.context, _direct_enabled=True, _owned_rows=rows,
                                  agree=self.assertIsNone)
                    _setup_current_routing(NS(response=response, field=field))
                    if cls is NativeEHField:
                        for values in (field.A, field.E):
                            self.assertEqual(values.shape, (len(rows), 3))
                            self.assertTrue(values.flags.owndata)
                            self.assertFalse(values.any())
                        self.assertIsNot(field.A, field.E)
                    field._manifest['status'] = 'completed'
                    field._write_manifest()
                    return field

                with ThreadPoolExecutor(len(owners)) as pool:
                    fields = list(pool.map(worker, range(len(owners))))
                path = fields[0]._owner_path
                self.assertEqual(json.loads(path.read_bytes())['grid_indices'], raw.tolist())
                for rank, field in enumerate(fields):
                    self.assertEqual(field._grid_map.codes is None, rank != 0 or layer_cells is not None)
                    self.assertIs(field._grid_map._layer_cells, layer_cells if rank == 0 else None)
                    self.assertEqual(field._grid_list(), raw.tolist())
                    self.assertNotIn('grid_indices', field._manifest)
                    with patch.object(Path, 'open', side_effect=AssertionError('step read')):
                        if cls is NativeEHField:
                            field.closed = field.failed = False
                            field.step_index = field.dt = 1
                            samples = field.sample_fields()
                            if len(owners[rank]):
                                self.assertTrue(np.array_equal(samples['A'].positions, raw[owners[rank]]))
                            else:
                                self.assertEqual(samples, {})
                        else:
                            self.assertTrue(np.array_equal(field._port_indices, raw[owners[rank]] + 1))
                self.assertEqual(fields[-1].manifest['grid_indices'], raw.tolist())
                data = path.read_bytes()
                changed = data.replace(b'[0,1,2]', b'[9,1,2]', 1)
                self.assertNotEqual(data, changed)
                path.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, 'extent changed'):
                    fields[1]._grid_list()
                path.write_bytes(data[:50])
                with self.assertRaisesRegex(ValueError, 'truncated'):
                    fields[1]._grid_list()

    def test_distributed_owner_file(self):
        from salmonpy.coordinate_coupling import CoordinateEHField
        for cls, name in ((NativeEHField, 'salmonpy-coupled-field.json'), (CoordinateEHField, 'field.json')):
            with self.subTest(field=cls.__name__), tempfile.TemporaryDirectory() as folder:
                owners = ([], [5, 2, 3], [4, 3], [], [0, 1, 2])
                domain = Domain(len(owners))
                path = Path(folder) / name

                def worker(rank):
                    comm = domain.endpoint(rank)
                    def no_gather(*args, **kwargs):
                        self.fail('unexpected ownership collection')
                    comm.Gather = comm.Gatherv = comm.gather = no_gather
                    field = object.__new__(cls)
                    field.context = NS(solver_comm=comm, is_leader=rank == 0)
                    field._mpi, field._comm = True, comm
                    field.directory = Path(folder)
                    field.manifest = {'status': '開始', 'labels': [1, 2]}
                    field.current_rows = np.asarray(owners[rank], dtype=np.intp)
                    field.point_ids = tuple(range(6))
                    field._port_layout = NS()
                    response = NS(context=field.context, _direct_enabled=True)
                    CoupledStepper._configure_current_routing(NS(response=response, field=field))
                    self.assertFalse(hasattr(response, '_field_current_rows_by_rank'))
                    field._manifest['status'] = '終了'
                    field._write_manifest()
                    self.assertNotIn('current_rows_by_field_rank', field._manifest)
                    return field

                with ThreadPoolExecutor(len(owners)) as pool:
                    fields = list(pool.map(worker, range(len(owners))))
                    expected = {'status': '終了', 'labels': [1, 2], 'current_routing': 'spatial-owned',
                                'current_rows_by_field_rank': list(owners)}
                    before = path.read_bytes()
                    self.assertEqual(before, (json.dumps(expected, indent=2) + '\n').encode('utf-8'))
                    self.assertEqual(fields[0].manifest, expected)
                    self.assertNotIn('current_rows_by_field_rank', fields[1].manifest)
                    original = Path.open
                    def fail_one(file, mode='r', *args, **kwargs):
                        if mode == 'r+b' and file.name.endswith('.tmp'):
                            with lock:
                                if not failed:
                                    failed.append(True)
                                    raise OSError('owner write failed')
                        return original(file, mode, *args, **kwargs)
                    def rewrite(field):
                        with self.assertRaisesRegex(InputError, 'owner write failed'):
                            field._write_manifest()
                    lock, failed = Lock(), []
                    with patch.object(Path, 'open', fail_one):
                        list(pool.map(rewrite, fields))
                    self.assertEqual(path.read_bytes(), before)
                    with patch('salmonpy._point_timing._owner_header', side_effect=OSError('owner write failed')):
                        list(pool.map(rewrite, fields))
                    with patch.object(Path, 'replace', side_effect=OSError('owner write failed')):
                        list(pool.map(rewrite, fields))
                    self.assertEqual(path.read_bytes(), before)
                    self.assertEqual(list(path.parent.iterdir()), [path])
                    list(pool.map(lambda f: f._write_manifest(), fields))
                    path.write_bytes(b'{}')
                    with self.assertRaisesRegex(ValueError, 'replaced'):
                        _ = fields[0].manifest

    def test_grouped_owner_writers_and_drain(self):
        from salmonpy import _point_timing as timing
        from threading import local
        thread = local()
        owners = [[], [7], [7, 3], [], [1], [0], [5], [], [], list(range(24000)), [8]]
        opened, sends = [], []
        written = [0] * len(owners)
        original = Path.open
        encode = timing._owner_packets

        def packets(rows, rank, size, offset, length):
            source = encode(rows, rank, size, offset, length)
            if fail == 'producer' and rank == 9:
                yield next(source)
                raise RuntimeError('encoder stopped')
            yield from source

        def tracked(path, mode='r', *args, **kwargs):
            if mode == 'r+b':
                opened.append(thread.rank)
                if fail == 'writer' and thread.rank == 8:
                    raise OSError('second writer unavailable')
            stream = original(path, mode, *args, **kwargs)
            if mode == 'r+b':
                write = stream.write
                def counted(data):
                    written[thread.rank] += len(data)
                    return write(data)
                stream.write = counted
            return stream

        def worker(rank):
            thread.rank = rank
            comm = domain.endpoint(rank)
            send = comm.issend
            def tracked_send(packet, dest, tag):
                sends.append((rank, dest, len(packet[1][1])))
                return send(packet, dest=dest, tag=tag)
            comm.issend = tracked_send
            field = object.__new__(NativeEHField)
            field.current_rows = np.asarray(owners[rank], dtype=np.intp)
            field.manifest = {'status': 'new'}
            if fail:
                reason = ('field rank 9: encoder stopped' if fail == 'producer'
                          else 'field rank 8: second writer unavailable')
                with self.assertRaisesRegex(InputError, reason):
                    field._save_distributed_manifest(path, comm)
            else:
                field._save_distributed_manifest(path, comm)

        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(len(owners)) as pool:
            path = Path(folder) / 'field.json'
            for fail in (None, 'writer', 'producer'):
                domain = Domain(len(owners))
                opened.clear()
                sends.clear()
                path.write_bytes(b'original')
                with patch.object(Path, 'open', tracked), patch.object(timing, '_owner_packets', packets):
                    list(pool.map(worker, range(len(owners))))
                self.assertCountEqual(opened, [0, 8])
                self.assertTrue(all(dest in (0, 8) and 0 < size <= timing._OWNER_BUFFER
                                    for rank, dest, size in sends))
                self.assertTrue(all(q.empty() for q in domain.mail.values()))
                if fail:
                    self.assertEqual(path.read_bytes(), b'original')
                else:
                    self.assertEqual({dest for rank, dest, _ in sends if rank == 9}, {0, 8})
                    self.assertLessEqual(abs(written[0] - written[8]), 1)
                    expected = sum(len(block) for rank, rows in enumerate(owners)
                                   for block in timing._owner_blocks(rows, rank, len(owners)))
                    self.assertEqual(sum(written), expected)
                    self.assertEqual(json.loads(path.read_bytes())['current_rows_by_field_rank'], owners)

    def test_small_extents_repeat_and_recover_after_missing_fragment(self):
        from salmonpy import _point_timing as timing
        domain = Domain(9)
        owners = [[0, 1, 2], [], [4], [], [3], [1], [], [], [7, 6]]
        original = timing._owner_slices

        def drop_fragment(packets, base, total, writers):
            for dest, (position, data) in original(packets, base, total, writers):
                if drop and position == base:
                    continue
                yield dest, (position, data)

        def worker(rank):
            field, comm = participants[rank]
            if drop:
                with self.assertRaisesRegex(InputError, 'incomplete owner extent'):
                    field._save_distributed_manifest(path, comm)
            else:
                field._save_distributed_manifest(path, comm)

        participants = []
        for rank, rows in enumerate(owners):
            field = object.__new__(NativeEHField)
            field.current_rows = np.asarray(rows, dtype=np.intp)
            field.manifest = {'field': 'mock'}
            participants.append((field, domain.endpoint(rank)))
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(domain.size) as pool:
            path = Path(folder) / 'field.json'
            for drop in (False, True, False):
                path.write_bytes(b'old')
                with patch.object(timing, '_owner_slices', drop_fragment):
                    list(pool.map(worker, range(domain.size)))
                if drop:
                    self.assertEqual(path.read_bytes(), b'old')
                else:
                    self.assertEqual(json.loads(path.read_bytes())['current_rows_by_field_rank'], owners)
        self.assertEqual(len(domain.arrivals), 3)
        self.assertTrue(all(q.empty() for q in domain.mail.values()))

    def test_owner_slices_exact_boundaries(self):
        from salmonpy._point_timing import _owner_slices
        for writers in (2, 3, 5, 17):
            for size in (100, 101, 102):
                data = bytes(range(size))
                packets = [(33 + i, data[i:i+7], i+7 >= size) for i in range(0, size, 7)]
                parts = [bytearray() for _ in range(writers)]
                for dest, (offset, fragment) in _owner_slices(packets, 33, size, writers):
                    i = dest // 8
                    self.assertEqual(offset, 33 + i * size // writers + len(parts[i]))
                    parts[i].extend(fragment)
                self.assertEqual(b''.join(parts), data)
                self.assertLessEqual(max(map(len, parts)) - min(map(len, parts)), 1)

    def test_owner_integer_lengths_without_encoding(self):
        from salmonpy import _point_timing as timing
        edges = [0, 2**63 - 1] + [10**i + delta for i in range(1, 19) for delta in (-1, 0, 1)]
        for dtype, values in ((np.int32, [0, 9, 10, 100, 2**31 - 1]), (np.int64, edges[::-1])):
            for count in (0, 1, 31, 32, 4095, 4096, 4097, 8193):
                rows = np.resize(np.asarray(values, dtype=dtype), count)
                for rank, size in ((0, 1), (0, 3), (1, 3), (2, 3)):
                    with self.subTest(dtype=dtype, count=count, rank=rank, size=size):
                        with patch.object(timing, '_owner_blocks', side_effect=AssertionError('encoded twice')), \
                                patch.object(timing.json, 'dumps', side_effect=AssertionError('encoded twice')):
                            length = timing._owner_length(rows, rank, size)
                        expected = (b'    [' if not rank else b',\n    [')
                        if count:
                            expected += b'\n      ' + b',\n      '.join(
                                str(int(n)).encode('ascii') for n in rows) + b'\n    '
                        expected += b']' + (b'\n  ]\n}\n' if rank == size - 1 else b'')
                        self.assertEqual(length, len(expected))
                        blocks = list(timing._owner_blocks(rows, rank, size))
                        self.assertEqual(b''.join(blocks), expected)
                        self.assertLessEqual(max(map(len, blocks)), timing._OWNER_BUFFER)

    def test_one_owner_encoding_per_save(self):
        from salmonpy import _point_timing as timing
        for size in (3, 9):
            domain = Domain(size)
            owners = [np.arange(4097 if rank == 1 else rank, dtype=np.intp) for rank in range(size)]
            original = timing._owner_blocks
            calls = []

            def counted(rows, rank, size):
                calls.append(rank)
                yield from original(rows, rank, size)

            def worker(rank):
                field = object.__new__(NativeEHField)
                field.manifest = {'name': 'test'}
                field.current_rows = owners[rank]
                field._save_distributed_manifest(path, domain.endpoint(rank))

            with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(size) as pool:
                path = Path(folder) / 'field.json'
                with patch.object(timing, '_owner_blocks', counted):
                    list(pool.map(worker, range(size)))
                self.assertCountEqual(calls, range(size))
                self.assertEqual(json.loads(path.read_bytes())['current_rows_by_field_rank'],
                                 [rows.tolist() for rows in owners])

    def test_owner_stream_block_boundaries(self):
        from salmonpy._point_timing import _owner_blocks
        parts = [[], list(range(4096)), [2**31] * 4097, []]
        body = b''.join(block for k, rows in enumerate(parts)
                        for block in _owner_blocks(rows, k, len(parts)))
        self.assertEqual(json.loads(b'{"rows": [\n' + body)['rows'], parts)

    def test_wide_manifest_stream_and_failed_publication(self):
        from salmonpy._direct_response import gather_field_rows
        from salmonpy.coordinate_coupling import CoordinateEHField
        comm = NS(size=1, rank=0)
        key = 'current_rows_by_field_rank'
        for count, dtype in ((2**31, np.int32), (2**31 + 1, np.int64)):
            rows = np.array([count - 1, 0, 7], dtype=np.int64)
            packed = gather_field_rows(comm, rows, count)
            self.assertEqual(packed.values.dtype, dtype)
            self.assertTrue(rows.flags.writeable)
            for cls in (NativeEHField, CoordinateEHField):
                field = object.__new__(cls)
                field.manifest = {key: packed, 'status': 'started'}
                expected = json.dumps({key: [rows.tolist()], 'status': 'started'}, indent=2) + '\n'
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / 'field.json'
                    with patch.object(type(packed), 'expand', side_effect=AssertionError('dense expansion')):
                        field._save_manifest(path)
                        field._manifest['bad'] = object()
                        with self.assertRaises(TypeError):
                            field._save_manifest(path)
                    self.assertEqual(path.read_text(encoding='utf-8'), expected)
                    self.assertEqual(list(path.parent.iterdir()), [path])

    def test_receive_allocation_failure_precedes_payload(self):
        from salmonpy._direct_response import gather_field_rows
        domain = Domain(3)

        def worker(rank):
            comm = domain.endpoint(rank)
            def gather(send, recv, root):
                if rank == root:
                    recv[:] = [2, 0, 1]
            comm.Gather = gather
            comm.Gatherv = lambda *a, **kw: self.fail('payload after failed allocation')
            with self.assertRaisesRegex(InputError, 'field rank 0: allocation failure'):
                gather_field_rows(comm, ([1, 0], [], [2])[rank], 3)

        with patch('salmonpy._direct_response.np.cumsum', side_effect=MemoryError('allocation failure')):
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(worker, range(3)))

    def test_fixed_size_status_and_collective_stop(self):
        from salmonpy._direct_response import agree_field_status, native_init_status
        domain = Domain(5)
        reached = []
        broadcasts = []

        def worker(rank):
            comm = domain.endpoint(rank)
            comm.allgather = lambda value: self.fail('unexpected field allgather')
            def broadcast(value, root):
                broadcasts.append(root)
                domain.values[rank] = value
                domain.sync.wait()
                result = domain.values[root]
                domain.sync.wait()
                return result
            comm.bcast = broadcast
            agree_field_status(comm, None)
            self.assertIsNone(native_init_status(comm, 0))
            self.assertEqual(native_init_status(comm, 1104), (0, 1104, True))
            self.assertEqual(native_init_status(comm, [0, 0, 1118, 0, 1104][rank]),
                             (2, 1118, False))
            try:
                agree_field_status(comm, {1: 'bad mask', 4: 'bad layout'}.get(rank))
                reached.append(rank)
            except InputError as exc:
                return str(exc)

        with ThreadPoolExecutor(domain.size) as pool:
            results = list(pool.map(worker, range(domain.size)))
        self.assertFalse(reached)
        self.assertEqual(results, ['field rank 1: bad mask'] * domain.size)
        self.assertCountEqual(broadcasts, [0, 2, 1] * domain.size)

    def test_partial_native_initialization_requests_abort(self):
        from salmonpy.coupled import _check_native_init
        domain = Domain(4)
        aborted = []

        def worker(rank):
            comm = domain.endpoint(rank)
            context = NS(solver_comm=comm, _error_comm=NS(Abort=lambda code: aborted.append((rank, code))))
            code = [0, 1118, 0, 1104][rank]
            self.assertEqual(_check_native_init(context, 1118 if rank else 1104), (0, 1104, False))
            with self.assertRaisesRegex(RuntimeFailure, 'field rank 1, native status 1118'):
                _check_native_init(context, code)

        with patch('sys.stderr'), ThreadPoolExecutor(domain.size) as pool:
            list(pool.map(worker, range(domain.size)))
        self.assertCountEqual(aborted, [(i, 1) for i in range(domain.size)])

    def test_private_centers_with_empty_peer(self):
        rows = np.arange(65536, dtype=np.intp)
        for centers in (rows, rows[:-1], np.append(rows, rows[-1]), rows + 1):
            domain = Domain(2)

            def check(rank):
                comm = domain.endpoint(rank)
                args = (comm, rows if rank else rows[:0], {}, centers if rank else rows[:0])
                if centers is rows:
                    self.assertEqual(_sample_routes(*args), ())
                else:
                    with self.assertRaises(InputError):
                        _sample_routes(*args)

            with ThreadPoolExecutor(2) as pool:
                list(pool.map(check, range(2)))

    def test_invalid_centers(self):
        for centers in (([0], []), ([0], [0, 1]), ([0, 1], []), ([0, 0], [1])):
            domain = Domain(2)
            def check(rank):
                comm = domain.endpoint(rank)
                rows = ([0], [0, 1])[rank]
                layout = partition_ports(comm, rows, 2)
                with self.assertRaises(InputError):
                    _sample_routes(comm, rows, layout.shared, centers[rank])
            with self.subTest(centers=centers), ThreadPoolExecutor(2) as pool:
                list(pool.map(check, range(2)))

    def test_shared_centers(self):
        # Non-first center, three-way overlap, opposing sends, empty and private tiles.
        owners = tuple(np.array(r, dtype=np.intp) for r in ([0, 1, 2], [0, 1], [0, 2], [], [3]))
        centers = ([1], [0], [2], [], [3])
        comms = Domain(5)
        links, trace = {}, []
        sync = Barrier(5, timeout=4)
        reference = np.arange(12, dtype=float).reshape(4, 3)
        reference[0, 0] = -0.

        class Mask:
            def __init__(self, rank):
                self.rank = rank

            def __call__(self, count, mask):
                mask.fill(0)
                mask[centers[self.rank]] = 1
                return 0

        class Samples:
            def __call__(self, *args):
                raise AssertionError('no native calls')

        def worker(rank):
            comm = comms.endpoint(rank)
            rows = owners[rank]
            field = object.__new__(NativeEHField)
            field.context = NS(solver_comm=comm)
            field._execution_mode = 'performance'
            field.current_rows = rows
            field._port_layout = partition_ports(comm, rows, 4)
            field.point_ids = tuple(range(4))
            field.lib = NS(sp_eh_sample_mask=Mask(rank), sp_eh_local_substeps=Samples())
            field._call = lambda fn, *args: fn(*args)
            field.A = np.zeros((4, 3))
            field.E = field.A.copy()
            field.step_index, field.capacity = 0, 4
            field.failed = field.closed = False

            def exchange(send, *, dest, sendtag, recvbuf, source, recvtag):
                self.assertEqual((source, sendtag, recvtag), (dest, 27109, 27109))
                links.setdefault((rank, dest), Queue()).put(send.copy())
                data = links.setdefault((dest, rank), Queue()).get(timeout=3)
                self.assertEqual(data.shape, recvbuf.shape)
                self.assertEqual(send.shape[1], 6)
                if len(send):
                    trace.append((rank, dest, len(send)))
                recvbuf[:] = data
            comm.Sendrecv = exchange
            from salmonpy._point_timing import _GridMap
            raw = np.array([[3, 1, 2], [2, 1, 3], [0, 0, 0], [1, 3, 1]], dtype=np.int32)
            field._grid_map = _GridMap(raw)
            axes = tuple(np.arange(4) * x for x in (2., 3., 4.))
            field.calculation = NS(geometry=NS(grid=NS(coordinates=axes)))
            field.dt = .125
            comm.Irecv = comm.Isend = None  # Exercise the blocking fallback.
            field._pack_ports()
            sync.wait()
            if rank == 0:
                comms.trace.clear()
            sync.wait()

            def mock(fn, count, local, steps, linear, previous, now, prior, old, A, E):
                self.assertIs(fn, field.lib.sp_eh_local_substeps)
                self.assertEqual((count, local), (4, len(rows)))
                self.assertEqual((steps, linear, previous),
                                 (1, 0, 0) if not field.step_index else (3, 1, 1))
                if field.step_index:
                    self.assertEqual(old.tobytes(), reference[rows].tobytes())
                    np.testing.assert_array_equal(now, reference[rows])
                    np.testing.assert_array_equal(prior, np.zeros_like(prior))
                A.fill(np.nan)
                E.fill(np.nan)
                for i, row in enumerate(rows):
                    if row in centers[rank]:
                        A[i] = reference[row] if steps == 1 else reference[row] + 10
                        E[i] = -A[i]
                return 0
            field._call_performance = mock
            zero = np.zeros_like(field.A)
            first = field.advance_owned(zero)
            second = field.advance_substeps(reference[rows], zero, field_steps=3,
                                            current_policy='linear-extrapolation')
            self.assertEqual(first.tobytes(), reference[rows].tobytes())
            np.testing.assert_array_equal(second, reference[rows] + 10)
            np.testing.assert_array_equal(field.E, -second)
            self.assertEqual(field.step_index, 4)
            expected = raw * [2., 3., 4.]
            np.testing.assert_array_equal(field.sample_positions, expected)
            self.assertEqual(field._owned_positions.shape, (len(rows), 3))
            with patch.object(field._grid_map, 'decode', side_effect=AssertionError):
                samples = field.sample_fields()
                if len(rows):
                    np.testing.assert_array_equal(samples['A'].positions, expected[rows])
                else:
                    self.assertEqual(samples, {})
            self.assertFalse(field.failed)

        with ThreadPoolExecutor(5) as pool:
            list(pool.map(worker, range(5)))
        self.assertEqual(comms.trace, [])
        self.assertCountEqual(trace, [(1, 0, 1), (1, 2, 1), (0, 1, 1), (2, 0, 1)] * 2)
        self.assertTrue(all(link.empty() for link in links.values()))

    def test_sample_tail_waits_once(self):
        from salmonpy.coupled import _exchange_samples
        waits = []
        class Request:
            def __init__(self, buf, tag, source=None, dest=None):
                self.buf = weakref.ref(buf)
                self.source = source

            @staticmethod
            def Waitall(requests):
                waits.append(len(requests))
                for req in reversed(requests):
                    if req.source is not None:
                        req.buf()[:] = req.source

        comm = NS(Irecv=Request, Isend=Request)
        A = np.zeros((9, 3))
        E = A.copy()
        peers = [(i, np.array([0]), np.array([i])) for i in range(1, 9)]
        _exchange_samples(comm, peers, A, E)
        self.assertEqual(waits, [16])
        np.testing.assert_array_equal(A, np.repeat(np.arange(9)[:, None], 3, axis=1))
        np.testing.assert_array_equal(E, A)

    def test_sample_refill_waits_for_both_directions(self):
        from salmonpy.coupled import _exchange_samples, _SAMPLE_WINDOW
        count = 2 * _SAMPLE_WINDOW + 1
        empty = np.empty(0, dtype=np.intp)
        peers = [(i, empty if i % 3 == 1 else np.array([0]),
                  empty if i % 3 == 2 else np.array([i + 1])) for i in range(count)]
        check = self
        for first in ('send', 'receive'):
            pending, posted = {}, set()
            A = np.full((count + 1, 3), np.nan)
            A[0] = [-0., 2., 3.]
            E = -A

            class Request:
                def __init__(self, buf, tag, *, dest=None, source=None):
                    check.assertEqual(tag, 27109)
                    self.peer = dest if source is None else source
                    self.direction = 'send' if source is None else 'receive'
                    self.buf = weakref.ref(buf)
                    pending[self.peer, self.direction] = self.buf
                    posted.add(self.peer)
                    check.assertLessEqual(len({peer for peer, _ in pending}), _SAMPLE_WINDOW)

                @staticmethod
                def Waitany(requests):
                    # Complete one half of peer zero, delay the other until the drain.
                    check.assertTrue(all(ref() is not None for ref in pending.values()))
                    index = next((i for i, req in enumerate(requests)
                                  if req.peer == 0 and req.direction == first), None)
                    if index is None:
                        index = next(i for i, req in enumerate(requests) if req.peer != 0)
                    requests[index].Wait()
                    return index

                def Wait(self):
                    if self.peer == 0 and self.direction != first:
                        check.assertEqual(len(posted), count)
                    buf = pending.pop((self.peer, self.direction))()
                    check.assertIsNotNone(buf)
                    if self.direction == 'send':
                        check.assertEqual(buf.tobytes(), np.concatenate((A[0], E[0])).tobytes())
                    else:
                        buf[0, :3] = self.peer
                        buf[0, 3:] = -self.peer

            _exchange_samples(NS(Isend=Request, Irecv=Request), peers, A, E)
            self.assertFalse(pending)
            for peer, _, receive in peers:
                if len(receive):
                    np.testing.assert_array_equal(A[receive], peer)
                    np.testing.assert_array_equal(E[receive], -peer)

    def test_invalid_sample_completion_does_not_publish(self):
        from salmonpy.coupled import _exchange_samples, _SAMPLE_WINDOW

        class Inactive:
            @staticmethod
            def Waitany(requests):
                return -1

        peers = [(i, np.empty(0, dtype=np.intp), np.array([i])) for i in range(_SAMPLE_WINDOW + 1)]
        A = np.full((len(peers), 3), np.nan)
        E = A.copy()
        comm = NS(Irecv=lambda *args, **kw: Inactive(), Isend=self.fail)
        with self.assertRaisesRegex(RuntimeFailure, 'no active request'):
            _exchange_samples(comm, peers, A, E)
        self.assertTrue(np.isnan(A).all() and np.isnan(E).all())

    def test_sample_window_rendezvous(self):
        from salmonpy.coupled import _exchange_samples, _SAMPLE_WINDOW
        # Rank zero shares its center with every active rank. Other centers
        # have irregular overlaps, including two-way exchanges and private rows.
        count = 10
        owners = [[r for r in range(count) if r in (0, rank) or (r + 2 * rank) % 5 == 1]
                  for rank in range(count)] + [[]]
        domain = Domain(len(owners))
        links = {(i, j): Queue() for i in range(count) for j in range(count) if i != j}
        expected = np.arange(count * 3, dtype=float).reshape(count, 3)
        expected[0, 0] = -0.
        peaks = []

        def worker(rank):
            endpoint = domain.endpoint(rank)
            rows = owners[rank]
            layout = partition_ports(endpoint, rows, count)
            peers = _sample_routes(endpoint, rows, layout.shared, [rank] if rows else [])
            active = set()

            def post(buf, tag, *, dest=None, source=None):
                self.assertEqual(tag, 27109)
                self.assertGreater(len(buf), 0)
                edge = (rank, dest) if dest is not None else (source, rank)
                self.assertNotIn(edge, active)
                active.add(edge)
                peaks.append(len({i if i != rank else j for i, j in active}))
                ref = weakref.ref(buf)
                if dest is not None:
                    done = Event()
                    links[edge].put((ref, done))

                def wait():
                    self.assertIsNotNone(ref())
                    if dest is not None:
                        self.assertTrue(done.wait(4))
                    else:
                        data, ack = links[edge].get(timeout=4)
                        self.assertIsNotNone(data())
                        self.assertEqual(data().shape, ref().shape)
                        ref()[:] = data()
                        ack.set()
                    active.remove(edge)
                return NS(Wait=wait)

            comm = NS(Isend=post, Irecv=post)
            for values in (expected, expected + 100):
                A = np.full((len(rows), 3), np.nan)
                if rows:
                    A[rows.index(rank)] = values[rank]
                E = -A
                _exchange_samples(comm, peers, A, E)
                self.assertFalse(active)
                self.assertEqual(A.tobytes(), values[rows].tobytes())
                self.assertEqual(E.tobytes(), (-values[rows]).tobytes())

        with ThreadPoolExecutor(domain.size) as pool:
            list(pool.map(worker, range(domain.size)))
        self.assertEqual(max(peaks), _SAMPLE_WINDOW)
        self.assertTrue(all(q.empty() for q in links.values()))

    def test_async_abort_without_publishing(self):
        self._check_abort_without_publishing(asynchronous=True)

    def test_abort_without_publishing(self):
        self._check_abort_without_publishing(asynchronous=False)

    def _check_abort_without_publishing(self, asynchronous):
        field = object.__new__(NativeEHField)
        field.current_rows = np.array([0])
        field.point_ids = (1,)
        field.step_index = 4
        field.A = np.zeros((1, 3))
        field.E = field.A.copy()
        field.lib = NS(sp_eh_local_substeps=object())
        field._call_performance = lambda *args: 0
        field._port_peers = ((1, np.array([0]), np.array([], dtype=np.intp)),)
        events = []
        def reject(*args, **kwargs):
            raise RuntimeError('sample transfer failed')
        field.context = NS(solver_comm=NS(rank=2, Sendrecv=reject),
                           _error_comm=NS(Abort=events.append))
        if asynchronous:
            field.context.solver_comm = NS(rank=2, Irecv=reject, Isend=lambda *a, **kw: NS(Wait=reject))
        old = field.A, field.E
        with patch('sys.stderr') as stderr, self.assertRaisesRegex(RuntimeError, 'sample transfer'):
            field._advance_local(field.A, field.A, 1, False, False)
        self.assertIn('field_rank=2 step=5', str(stderr.write.call_args_list))
        self.assertEqual(events, [1])
        self.assertTrue(field.failed)
        self.assertEqual(field.step_index, 4)
        self.assertIs(field.A, old[0])
        self.assertIs(field.E, old[1])

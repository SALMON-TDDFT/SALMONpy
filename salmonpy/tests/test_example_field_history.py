"""Synthetic frame exports only. No MPI initialization or solver."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from salmonpy.coupled import CoupledStepper
from salmonpy.errors import InputError
from salmonpy.examples._field_history import FieldHistory, write_response
if __package__:
    from .test_direct_response import Domain
else:
    from test_direct_response import Domain


def sample(step, rows):
    values = (np.arange(12, dtype=float).reshape(4, 3) + step*20)[rows]
    values[values == 0] = -0.
    return dict(field_time=step*.25, E_time=step*.25, A_over_c=values,
                J_charge=-values, E_at_points=values+1, J_previous=values-1)


class ExampleHistory(unittest.TestCase):
    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min', MAX='max'))})
    @patch('salmonpy._direct_response._HISTORY_TARGET_BYTES', 20000)
    @patch('salmonpy._direct_response._HISTORY_PART_BYTES', 18000)
    def test_multiple_history_owners(self):
        for count in (2, 3, 4):
            with self.subTest(count=count):
                self._check_multiple_owners(count)

    def _check_multiple_owners(self, count):
        from salmonpy import _direct_response as direct
        from salmonpy.examples._field_history import _copy_interval
        domain = Domain(32)
        counts = [1]*32
        # The two secondary peaks collide modulo 16, but not modulo 17.
        counts[2], counts[18] = 140, 124
        if count >= 3:
            counts[0] = 150
        if count == 4:
            counts[19] = 100  # 2 and 19 also collide modulo 17.
        points = tuple(range(sum(counts)))
        rows = np.split(np.random.default_rng(17).permutation(len(points)), np.cumsum(counts)[:-1])
        keys = ('A_over_c', 'J_charge', 'E_at_points', 'J_previous')
        values = np.arange(4*len(points)*3, dtype=float).reshape(4, len(points), 3)
        values[:, ::7, 0] = -0.
        expected = {k: values*(-1)**i*(i+1) for i, k in enumerate(keys)}

        def worker(rank):
            comm = domain.endpoint(rank)
            local = rows[rank]
            ctx = NS(group=NS(role='field'), solver_comm=comm, plan=NS(point_ids=points))
            routes = direct.Routes(((32, np.arange(len(local))),), ((32, np.arange(len(local))),), (), (), row_count=len(local))
            response = NS(context=ctx, _owned_rows=local, _direct_routes=routes,
                          _route_load=direct._route_load(comm, routes))
            for start, stop in ((0, 3), (3, 4)):
                frames = [dict(field_time=float(t), **{k: v[t, local] for k, v in expected.items()})
                          for t in range(start, stop)]
                direct.save_history_interval(response, root/str(stop), frames, points)

        with TemporaryDirectory() as tmp, ThreadPoolExecutor(domain.size) as pool:
            root = Path(tmp)
            list(pool.map(worker, range(domain.size)))
            self.assertTrue(all(link.empty() for link in domain.links.values()))
            actual = {k: np.empty_like(v) for k, v in expected.items()}
            for start, stop in ((0, 3), (3, 4)):
                folder = root/str(stop)
                header = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(header['schema'], 'salmonpy.field-history/5')
                self.assertEqual([f['field_time'] for f in header['frames']], list(range(start, stop)))
                groups = [[2, 3], [18, 2]] if start == 0 else [[2, 1], [18, 1]]
                if count >= 3:
                    groups.insert(0, [0, 3 if start == 0 else 1])
                if count == 4:
                    groups.append([19, 2 if start == 0 else 1])
                self.assertEqual(header['isolated_groups'], groups)
                self.assertLess(len(list(folder.glob('*.npz'))), domain.size)
                _copy_interval(folder, points, actual, start, stop)
            for k in keys:
                self.assertEqual(actual[k].tobytes(), expected[k].tobytes())
            folder = root/'3'
            part = folder/'group-18-part-1.npz'
            part.unlink()
            with self.assertRaisesRegex(InputError, 'incomplete'):
                _copy_interval(folder, points, actual, 0, 3)
            (folder/'group-2-part-0.npz').rename(part)
            with self.assertRaisesRegex(InputError, 'owner differs'):
                _copy_interval(folder, points, actual, 0, 3)
            manifest = folder/'manifest.json'
            header = json.loads(manifest.read_text(encoding='utf-8'))
            header['isolated_groups'] = [[2, 3], [2, 2]]
            manifest.write_text(json.dumps(header), encoding='utf-8')
            with self.assertRaisesRegex(InputError, 'invalid field output layout'):
                _copy_interval(folder, points, actual, 0, 3)

    def test_multiple_peak_fallback(self):
        from salmonpy import _direct_response as direct
        counts = [1]*48
        counts[0], counts[3], counts[19] = 150, 100, 90
        votes = [direct._history_vote(r, 48, sum(counts), n, 0) for r, n in enumerate(counts)]
        self.assertEqual(votes[0].nbytes, 404)
        self.assertEqual(direct._history_peaks(np.maximum.reduce(votes), 48, sum(counts)),
                         (((0, 150), (3, 100), (19, 90)), 1))
        # A pair separated by 16*17 requires the third layout.
        votes = [direct._history_vote(r, 300, 340, n, 0)
                 for r, n in ((0, 150), (3, 100), (275, 90))]
        self.assertEqual(direct._history_peaks(np.maximum.reduce(votes), 300, 340),
                         (((0, 150), (3, 100), (275, 90)), 0))
        votes = [direct._history_vote(r, 4000, 340, n, 0)
                 for r, n in ((0, 150), (3, 100), (3+16*17*13, 90))]
        self.assertEqual(direct._history_peaks(np.maximum.reduce(votes), 4000, 340), ((), 0))
        for points, length in ((2**17-1, 404), (2**17, 432)):
            vote = direct._history_vote(16383, 16384, points, points, 16383)
            self.assertEqual(vote.nbytes, length)
            self.assertEqual(direct._history_peaks(vote, 16384, points), (((16383, points),), 0))
        # The rank sentinel and count must fit even on empty participants.
        for bound, dtype in ((2**31-1, np.int32), (2**31, np.int64)):
            full = direct._history_vote(0, 48, bound, bound, 0)
            empty = direct._history_vote(1, 48, bound, 0, 0)
            self.assertEqual(full.dtype, dtype)
            self.assertEqual(empty.shape, full.shape)
            self.assertEqual(full.nbytes, 432)
            self.assertEqual(direct._history_peaks(np.maximum(full, empty), 48, bound), (((0, bound),), 0))
        # Only one ordinary row. Splitting both peaks would increase file count.
        with patch.object(direct, '_HISTORY_TARGET_BYTES', 20000):
            self.assertEqual(direct._history_layout(48, 241, 140, 0, 100, ((0, 140), (3, 100)),
                                                    1, 3, 4, 3), (1, {}))

    def test_adaptive_shards(self):
        with TemporaryDirectory() as folder:
            self.run_sample(Path(folder), 9, sharded=True, adaptive=True)
            self.assertEqual(len(list(Path(folder).glob('field-history-*/*.npz'))), 2)

    @patch('salmonpy._direct_response._HISTORY_TARGET_BYTES', 6900)
    def test_isolated_writer(self):
        for missing in (False, True):
            with TemporaryDirectory() as tmp:
                self.run_sample(Path(tmp), 9, corrupt=missing, sharded=True, skew=True)
                folder = Path(tmp)/'field-history-00000002'
                header = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(header['schema'], 'salmonpy.field-history/3')
                self.assertEqual(header['isolated_rank'], 4)
                self.assertTrue((folder/'group-5.npz').exists())
                self.assertEqual(header['ranks_per_file'], 2)
                self.assertEqual(len(list(folder.glob('*.npz'))), 2 if missing else 3)

    @patch('salmonpy._direct_response._HISTORY_TARGET_BYTES', 6900)
    @patch('salmonpy._direct_response._HISTORY_PART_BYTES', 240)
    @patch('salmonpy._direct_response._HISTORY_PACKET', 64)
    def test_split_peak(self):
        for problem in (False, 'lost', 'write', 'renamed', 'extra', 'wrong_group', 'schema'):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)/'field-history-00000002'
                self.run_sample(Path(tmp), 9, corrupt=problem, sharded=True, skew=True)
                if problem == 'write':
                    self.assertFalse((folder/'manifest.json').exists())
                    continue
                header = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
                if problem == 'schema':
                    continue
                self.assertEqual(header['schema'], 'salmonpy.field-history/4')
                self.assertEqual(header['isolated_parts'], 3 if problem == 'extra' else 2)
                self.assertTrue((folder/'group-4-part-0.npz').is_file())

    @patch('salmonpy.examples._field_history._EXPORT_BUFFER_BYTES', 3072)
    @patch('salmonpy._direct_response._HISTORY_TARGET_BYTES', 9500)
    @patch('salmonpy._direct_response._HISTORY_PART_BYTES', 1600)
    def test_shorter_peak_interval_with_tail(self):
        with TemporaryDirectory() as tmp:
            self.run_sample(Path(tmp), 9, sharded=True, adaptive=True, skew=True)
            self.assertTrue((Path(tmp)/'field-history-00000016'/'group-4-part-1.npz').exists())

    def test_local_peak_parts(self):
        from salmonpy import _direct_response as direct
        rows = np.array([3, 0, 2, 1])
        frames = [sample(t, rows) for t in range(5)]
        keys = ('J_charge', 'A_over_c')
        with TemporaryDirectory() as tmp:
            direct._write_peak_parts(Path(tmp), 8, 3, rows, tuple(range(4)), np.arange(4), frames, keys)
            for i in range(3):
                span = slice(4*i//3, 4*(i+1)//3)
                with np.load(Path(tmp)/f'group-8-part-{i}.npz') as data:
                    self.assertEqual(data['field-8/rows'].tolist(), rows[span].tolist())
                    for key in keys:
                        values = np.stack([frame[key][span] for frame in frames])
                        self.assertEqual(data['field-8/'+key].tobytes(), values.tobytes())
            with self.assertRaises(FileExistsError):
                direct._write_peak_parts(Path(tmp), 8, 3, rows, tuple(range(4)), np.arange(4), frames, keys)

    def test_export_interval_limits(self):
        from salmonpy.examples._field_history import _export_interval
        for owned, expected in ((8, 512), (16, 256), (22, 128)):
            self.assertEqual(_export_interval(16384, owned, 8, 4, 5), expected)
        with patch('salmonpy._direct_response._HISTORY_TARGET_BYTES', 16*1024**2):
            self.assertEqual(_export_interval(16384, 8, 8, 4, 5), 128)

    @patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MIN='min', MAX='max'))})
    def run_sample(self, folder, size, corrupt=False, sharded=False, adaptive=False, skew=False):
        steps, interval = (515, 512) if adaptive else (5, 2)
        if adaptive and skew:
            steps, interval = 19, 16
        stops = list(range(interval, steps, interval)) + [steps]
        points = (4, 10, 16, 2**66)
        domain = Domain(size)
        owners = ([], [2, 1], [3, 0], [1]) + ([],)*(size-4)
        if skew:
            owners = ([], [1], [], [1], [3, 0], [], [2], [], [])
        def worker(rank):
            comm = domain.endpoint(rank)
            comm.gather = lambda *a, **kw: self.fail('dense gather')
            rows = np.array(owners[rank], dtype=np.intp)
            ctx = NS(is_leader=not rank, group=NS(role='field'), solver_comm=comm,
                     plan=NS(point_ids=points))
            driver = object.__new__(CoupledStepper)
            driver.field = NS(point_ids=points)
            active = np.arange(0 if rank == 3 else len(rows), dtype=np.intp)
            driver.response = NS(context=ctx, _owned_rows=rows, _direct_routes=NS(drives=[(7, active)]))
            if adaptive or skew:
                from salmonpy import _direct_response as direct
                ctx.plan.groups = (NS(ranks=range(size)),)
                ctx.field_group = 0
                routes = driver.response._direct_routes
                routes.currents = [(7, rows)]
                driver.response._route_load = direct._route_load(comm, routes)
            if adaptive:
                output = FieldHistory(driver, folder, steps, sharded=True)
            else:
                output = FieldHistory(driver, folder, steps, interval=2, sharded=sharded)
            self.assertEqual(output.interval, interval)
            for step in range(steps):
                frame = sample(step, rows)
                if rank == 3:
                    frame['J_charge'].fill(999)
                if corrupt == 'write' and step == 1:
                    with self.assertRaisesRegex(InputError, 'synthetic disk failure'):
                        output.append(frame)
                    return
                output.append(frame)
                self.assertLess(len(output.pending), interval)
            if not rank and corrupt in ('renamed', 'extra', 'wrong_group', 'schema'):
                path = folder/'field-history-00000002'
                if corrupt == 'renamed':
                    (path/'group-4-part-1.npz').rename(path/'group-4-part-7.npz')
                elif corrupt == 'wrong_group':
                    (path/'group-5.npz').rename(path/'group-6.npz')
                else:
                    manifest = path/'manifest.json'
                    header = json.loads(manifest.read_text(encoding='utf-8'))
                    if corrupt == 'schema':
                        header['schema'] = 'salmonpy.field-history/2'
                    else:
                        header['isolated_parts'] = 3
                    manifest.write_text(json.dumps(header), encoding='utf-8')
            if corrupt == 'lost' and not rank:
                (folder/'field-history-00000002'/'group-4-part-1.npz').unlink()
            if corrupt is True and not rank:
                missing = 'group-4.npz' if skew else 'field-1.npz'
                (folder/'field-history-00000002'/missing).unlink()
            if corrupt and (sharded or not rank):
                reason = {'member': 'synthetic member failure', 'renamed': 'group differs',
                          'wrong_group': 'group differs', 'schema': 'invalid field output layout'}.get(corrupt, 'incomplete')
                with self.assertRaisesRegex(InputError, reason):
                    output.finish()
                return
            result = output.finish()
            self.assertEqual(output.pending, [])
            if rank:
                self.assertIsNone(result)
                self.assertFalse(output.arrays)
                return
            self.assertEqual(len(list(folder.glob('field-history-*/manifest.json'))), len(stops))
            if sharded:
                self.assertFalse(output.arrays)
                self.assertFalse(output.metadata)
                self.assertEqual(result['samples'], steps)
                self.assertEqual(result['intervals'], [f'field-history-{i:08d}' for i in stops])
                from salmonpy.examples._field_history import _copy_interval
                arrays = {name: np.empty((steps, 4, 3)) for name in result['columns']}
                for i, name in enumerate(result['intervals']):
                    _copy_interval(folder/name, points, arrays, interval*i, stops[i])
                for name, array in arrays.items():
                    expected = np.stack([sample(i, slice(None))[name] for i in range(steps)])
                    self.assertEqual(array.tobytes(), expected.tobytes())
                return
            for name, values in result.items():
                expected = np.stack([sample(i, slice(None))[name] for i in range(steps)])
                self.assertIsInstance(values, np.memmap)
                self.assertEqual(values.tobytes(), expected.tobytes())
            write_response(folder/'response.json', {'scheme': 'test'}, output)
            data = json.loads((folder/'response.json').read_text(encoding='utf-8'))
            self.assertEqual(len(data['history']), 5)
            self.assertEqual(data['history'][4]['A_over_c'], sample(4, slice(None))['A_over_c'].tolist())
        from zipfile import ZipFile
        original = ZipFile.open
        def checked_open(archive, *args, **kwargs):
            if corrupt == 'write' and archive.filename.endswith('group-4-part-1.npz'):
                raise OSError('synthetic disk failure')
            return original(archive, *args, **kwargs)
        with patch.object(ZipFile, 'open', checked_open), ThreadPoolExecutor(size) as pool:
            list(pool.map(worker, range(size)))
        if skew:
            from salmonpy._direct_response import _HISTORY_TAG
            transfers = [event for event in domain.trace if isinstance(event, tuple)
                         and len(event) >= 3 and event[2] == _HISTORY_TAG]
            self.assertFalse(any(event[0] == 4 for event in transfers))

    def test_distributed_output(self):
        with patch('salmonpy.examples._field_history.scratch', side_effect=AssertionError('global mapping')):
            for size, corrupt in ((4, False), (9, False), (4, True)):
                with self.subTest(size=size, corrupt=corrupt), TemporaryDirectory() as tmp:
                    self.run_sample(Path(tmp), size, corrupt=corrupt, sharded=True)

    def test_weighted_validation(self):
        from salmonpy.examples._field_history import _validation_tasks, _validate_batch
        # One large owner, many empty ranks, an irregular remainder and a short tail.
        points = tuple(range(100))
        keys = ('A_over_c', 'J_charge', 'E_at_points', 'J_previous')
        with TemporaryDirectory() as tmp:
            for grouped in (True, False):
                loads = [0]*4
                checked = set()
                for start, stop in ((0, 8), (8, 9)):
                    path = Path(tmp)/f'{grouped}-{stop}'
                    path.mkdir()
                    header = dict(schema='salmonpy.field-history/2' if grouped else 'salmonpy.field-history/1',
                                  field_ranks=8, point_count=100, columns=keys, frames=[{}]*(stop-start))
                    if grouped:
                        header['ranks_per_file'] = 8
                    (path/'manifest.json').write_text(json.dumps(header), encoding='utf-8')
                    data = {}
                    for rank, rows in enumerate((np.arange(97), np.arange(97, 100))):
                        prefix = f'field-{rank}/' if grouped else ''
                        data[prefix+'rows'] = rows
                        data[prefix+'point_ids'] = rows.astype(str)
                        for key in keys:
                            data[prefix+key] = np.zeros((stop-start, len(rows), 3))
                        if not grouped:
                            np.savez(path/f'field-{rank}.npz', **data)
                            data.clear()
                    if grouped:
                        np.savez(path/'group-0.npz', **data)
                    for dest, task in _validation_tasks(path, points, keys, start, stop, 9, 4):
                        _validate_batch(task)
                        file, length, members, _ = task
                        for name, count in members:
                            self.assertNotIn((file, name), checked)
                            checked.add((file, name))
                            loads[dest] += count*length*24
                with self.assertRaisesRegex(InputError, 'changed before validation'):
                    _validate_batch((*task[:3], None))
                self.assertEqual(len(checked), 16)
                self.assertEqual(sum(loads), 100*9*24*4)
                self.assertGreater(min(loads), 0)
                self.assertLess(max(loads), 100*8*24*4//2)

    def test_remote_read_failure_drains(self):
        from salmonpy.examples import _field_history as fh
        original = fh._validate_batch
        def fail_one(task):
            if any(name.endswith('J_charge') for name, _ in task[2]):
                raise OSError('synthetic member failure')
            original(task)
        with TemporaryDirectory() as tmp, patch.object(fh, '_validate_batch', fail_one):
            self.run_sample(Path(tmp), 9, corrupt='member', sharded=True)

    def test_individual_and_grouped_exports(self):
        for size in (4, 9):
            with self.subTest(size=size), TemporaryDirectory() as tmp:
                self.run_sample(Path(tmp), size)

    def test_unavailable_shard(self):
        with TemporaryDirectory() as tmp:
            self.run_sample(Path(tmp), 4, corrupt=True)

    def test_dense_samples_are_detached(self):
        driver = NS(response=NS(context=NS(is_leader=True)), field=NS(point_ids=(1,2,3,4)))
        with TemporaryDirectory() as tmp:
            output = FieldHistory(driver, Path(tmp), 10)
            frame = sample(1, slice(None))
            output.append(frame)
            frame['A_over_c'].fill(0)
            arrays = output.finish()
            self.assertEqual(arrays['A_over_c'].shape, (1,4,3))
            np.testing.assert_array_equal(arrays['A_over_c'][0], sample(1, slice(None))['A_over_c'])
            # Windows keeps a delete-on-close name while mapped views exist.
            del arrays, output
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_dense_batches(self):
        driver = NS(response=NS(context=NS(is_leader=True)), field=NS(point_ids=(1,2,3,4)))
        with TemporaryDirectory() as tmp:
            output = FieldHistory(driver, Path(tmp), 5, dense_batch=3)
            for i in range(5):
                frame = sample(i, slice(None))
                output.append(frame)
                frame['A_over_c'].fill(0)
                self.assertEqual(len(output.pending), (i+1)%3)
            arrays = output.finish()
            for key in arrays:
                np.testing.assert_array_equal(arrays[key], [sample(i, slice(None))[key] for i in range(5)])
            del arrays, output
            self.assertFalse(list(Path(tmp).iterdir()))

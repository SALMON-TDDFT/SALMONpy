"""Run host callback schedules only. No native solver or MPI initialization."""
import ctypes as ct
from io import StringIO
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from salmonpy.coordinate_coupling import CoordinateEHField
from salmonpy.errors import RuntimeFailure
from salmonpy.fdtd import MPIFDTDState


if __package__:
    from .test_direct_response import Domain
else:
    from test_direct_response import Domain


class CoordinatePlaneOutput(unittest.TestCase):
    def test_selection(self):
        from salmonpy._coordinate_planes import plane_selection
        from salmonpy.errors import InputError
        for planes, interval in (([], 1), ([(3, 0)], 1), ([(0, 2)], 1),
                                 ([(0, 0)]*2, 1), ([(0, 0)], True), ([(0, 0)], 0)):
            with self.assertRaises(InputError):
                plane_selection(planes, interval, (2, 3, 4))

    def test_tile_layout_and_short_writes(self):
        from hashlib import sha256
        from struct import pack
        from tempfile import TemporaryFile
        from salmonpy import _coordinate_planes as cp

        for step, data in ((0, np.arange(24, dtype='<u2').reshape(3, 4, 2)),
                           (17, np.array([-0., 1., -3., 1.e-300], dtype='<f8'))):
            payload = data.tobytes()
            expected = sha256(pack('<QQ', step, 37)+payload).digest()+payload
            for method in (None, cp._writev):
                with TemporaryFile(buffering=0) as out, patch.object(cp, '_writev', method):
                    out.write(b'unchanged')
                    cp._write_tile(out, 9, step, 37, data)
                    out.seek(0)
                    self.assertEqual(out.read(), b'unchanged'+expected)
            with TemporaryFile(buffering=0) as out:
                with patch.object(cp, '_writev', return_value=len(expected)-1) as short:
                    with self.assertRaisesRegex(OSError, 'short plane'):
                        cp._write_tile(out, 9, step, 37, data)
                    short.assert_called_once()
            with patch.object(cp, '_writev', None):
                from unittest.mock import Mock
                out = Mock()
                out.write.return_value = len(expected)-1
                with self.assertRaisesRegex(OSError, 'short plane'):
                    cp._write_tile(out, 9, step, 37, data)
                out.write.assert_called_once_with(expected)

    def test_serial_integrity(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from salmonpy._coordinate_planes import PlaneWriter
        from salmonpy.coupled import read_coordinate_planes
        from salmonpy.errors import InputError
        mesh = NS(counts=(2, 3, 4), cell_faces=[range(3), range(4), range(5)])
        with TemporaryDirectory() as tmp:
            field = NS(_comm=NS(rank=0, size=1), _tiled=False, directory=Path(tmp),
                       dt=.25, checkpoint_decomposition=(1, 1, 1),
                       calculation=NS(geometry=NS(grid=mesh)))
            writer = PlaneWriter(field, ((1, 2),), 1)
            raw = np.arange(288.).reshape(12, 4, 3, 2)
            writer.capture(1, raw)
            writer.close()
            path = writer.stream_path
            with self.assertRaises(InputError):
                PlaneWriter(field, ((1, 2),), 1)
            frame, = read_coordinate_planes(path)
            np.testing.assert_array_equal(np.vstack(frame[5:7]), (raw[::2]+raw[1::2])[:, :, 2])
            data = bytearray(path.read_bytes())
            data[-57] ^= 1
            for damaged in (data, data[:-1]):
                path.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    list(read_coordinate_planes(path))


class CoordinateAnalysis(unittest.TestCase):
    def test_analysis_blocks_and_index_identity(self):
        from salmonpy.coordinate_coupling import _AnalysisLog
        blocks = [[np.zeros(width)] for width in (10, 11, 5, 7)]
        log = _AnalysisLog(blocks, [], 3*_AnalysisLog.capacity, None)
        self.addCleanup(log.file.close)
        rng = np.random.default_rng(27)
        for block in range(3):
            if block == 0:
                log.tail.fill(-0.)
            else:
                log.tail.view(np.uint64)[:] = rng.bit_generator.random_raw(log.tail.shape)
            log.count = (block+1)*log.capacity
            log.prepare()
            self.assertEqual(log._load(block).tobytes(), log.tail.tobytes())
        self.assertLess(log.file.seek(0, 2), 3*log.tail.nbytes)
        log.file.seek(log._entry(1))
        other = log.file.read(log.index.size)
        log.file.seek(log._entry(0))
        log.file.write(other)
        with self.assertRaisesRegex(OSError, 'damaged'):
            log._load(0)

    def test_spill_retry_and_endpoint(self):
        from salmonpy.coordinate_coupling import _AnalysisLog
        from salmonpy.fdtd import FDTDState
        field = object.__new__(CoordinateEHField)
        field.capacity = 10
        field.work_history = [[-0., 2.]]
        blocks = [[np.full(width, float(i)) for i in range(2)] for width in (10, 11, 5, 7)]
        local = NS(_histories=blocks, _buffers=[b[-1]+1 for b in blocks], step_number=1)
        with patch.object(_AnalysisLog, 'capacity', 2):
            with patch('tempfile.TemporaryFile', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    field._prepare_analysis(local)
            self.assertIs(local._histories, blocks)
            with patch.object(_AnalysisLog, 'prepare', autospec=True):
                field._prepare_analysis(local)
            log = local._analysis_log
            self.addCleanup(log.file.close)
            with patch.object(log.file, 'write', return_value=1):
                with self.assertRaisesRegex(OSError, 'short'):
                    field._prepare_analysis(local)
            self.assertEqual(log.flushed, 0)
            field._prepare_analysis(local)
            field._record_analysis(local, np.array([3., -0.]))
            local.step_number += 1
            self.assertEqual(np.asarray(field.work_history).tobytes(),
                             np.array([[-0., 2.], [3., -0.]]).tobytes())
            with patch.object(log.file, 'read', side_effect=AssertionError('prefix accessed')):
                for row, buf in zip(FDTDState._checkpoint_rows(local, True), local._buffers):
                    self.assertEqual(row[0].tobytes(), buf.tobytes())
            log.file.truncate(1)
            # The decoded block remains valid. A cold read must reject truncation.
            self.assertEqual(np.asarray(field.work_history[0]).tobytes(), np.array([-0., 2.]).tobytes())
            log.cached.clear()
            with self.assertRaisesRegex(OSError, 'short'):
                field.work_history[0]


class ParallelCoordinateIntegration(unittest.TestCase):
    def test_tensor_dot_batches_use_one_sum_each(self):
        tile = object.__new__(MPIFDTDState)
        tile._coordinate_stop = self.fail
        tile._MPI = NS(IN_PLACE=object(), SUM=object())
        tile.communication = dict(scalar_reductions=0)
        widths = []

        def allreduce(source, values, op):
            self.assertIs(source, tile._MPI.IN_PLACE)
            self.assertIs(op, tile._MPI.SUM)
            self.assertEqual(values.dtype, np.float64)
            widths.append(values.size)
            values += peer

        tile._comm = NS(Allreduce=allreduce)
        for width in (3, 1, 2):
            values = np.array([0.125, 1e-22, 9.5])[:width]
            peer = np.array([0.25, 3e-22, 2.5])[:width]
            expected = np.array([a+b for a, b in zip(values, peer)])
            self.assertEqual(tile._reduce(width, 0, values.ctypes.data), 0)
            self.assertEqual(values.tobytes(), expected.tobytes())
        self.assertEqual(widths, [3, 1, 2])
        self.assertEqual(tile.communication['scalar_reductions'], 3)

    def test_time_history_reduction_ignores_port_count(self):
        # Five time samples, three global points, and at most two local points.
        for rows in ([], [0, 2]):
            field = object.__new__(CoordinateEHField)
            field._mpi = field._tiled = True
            field.current_rows = np.asarray(rows, dtype=np.intp)
            field.point_ids = (10, 20, 30)
            field._port_indices = np.zeros((len(rows), 3))
            blocks = [np.arange(5 * n).reshape(5, n) + 100*i
                      for i, n in enumerate((10, 11, 5, 7))]
            field._fdtd = NS(_local=NS(_histories=blocks))
            def reduce(values, out, root):
                self.assertEqual(values.shape, (5, 4))
                out[:] = values
            field._comm = NS(rank=0, Reduce=reduce)
            with patch('salmonpy.fdtd.coordinate_work_balance', side_effect=lambda t, v: (t, v)):
                times, total = field.gather_energy_balance()
            np.testing.assert_array_equal(times, blocks[0][:, 0])
            np.testing.assert_array_equal(total, np.column_stack((
                blocks[3][:, 0], blocks[1][:, 3], blocks[2][:, 0], blocks[3][:, 4])))

    def test_direction_overlap(self):
        from concurrent.futures import ThreadPoolExecutor
        from queue import Queue

        def components(layout):
            return 12 if layout == 1 else 6 if layout in (3, 5) else 3

        def replay(layout, fast, phases=None, diagnostic=None, old_layout=None, tensor=False, mask=0):
            # Three distinct X peers around a ring, coincident +/- Y and Z peers.
            mail = {(p, tag): Queue() for p in range(12) for tag in range(9)}
            def worker(rank):
                tile = object.__new__(MPIFDTDState)
                tile.rank, tile.grid = rank, (3, 2, 2)
                tile.core = (1, 4 if layout == 5 else 2, 3)
                tile._exchange_workspace = None
                tile.communication = dict(halo_calls=0, halo_bytes_sent=0)
                tile._coordinate_stop = self.fail if fast else None
                sent, waits = [], []

                def shift(d, step):
                    stride = (1, 3, 6)[d]
                    n = tile.grid[d]
                    q = rank//stride % n
                    return tuple(rank+((q+s*step) % n-q)*stride for s in (-1, 1))

                def send(buf, dest, tag):
                    sent.append((dest, tag, buf.tobytes()))
                    mail[dest, tag].put((rank, buf.copy()))

                def receive(buf, source, tag):
                    peer, data = mail[rank, tag].get(timeout=4)
                    self.assertEqual(peer, source)
                    buf[:] = data

                def blocking(buf, dest, sendtag, recvbuf, source, recvtag):
                    waits.append(sendtag)
                    send(buf, dest, sendtag)
                    receive(recvbuf, source, recvtag)

                def waitall(requests):
                    self.assertIn(len(requests), (4, 8) if mask in (3, 5, 6) else (4,))
                    self.assertEqual([r[0] for r in requests], ['R', 'R', 'S', 'S']*(len(requests)//4))
                    waits.append(requests[0][-1])
                    for kind, buf, dest, tag in requests:
                        if kind == 'S':
                            send(buf, dest, tag)
                    for kind, buf, source, tag in reversed(requests):
                        if kind == 'R':
                            receive(buf, source, tag)

                posted = []
                def post_receive(buf, source, tag):
                    posted.append(tag)
                    return ('R', buf, source, tag)

                tile._comm = NS(Shift=shift, Sendrecv=blocking,
                                Irecv=post_receive,
                                Isend=lambda buf, dest, tag: ('S', buf, dest, tag))
                tile._MPI = NS(Request=NS(Waitall=waitall))
                n = components(layout) * (5*6*7 if layout == 1 else 3*4*5)
                count = 1 if layout in (0, 1) else 4 if layout in (3, 5) else 3
                arrays = [np.arange(n, dtype=float)+10000*rank+1000*i for i in range(count)]
                for a in arrays:
                    a[::13] = -0.
                pointers = (ct.c_void_p * count)(*(a.ctypes.data for a in arrays))
                address = arrays[0].ctypes.data if count == 1 else ct.addressof(pointers)
                if phases:
                    fields = arrays[0].reshape(12, 7, 6, 5)
                    self.assertEqual(tile._exchange(3, 4, 5, 12, 1, address), 0)
                    sent.clear()
                    waits.clear()
                    tile.communication.update(halo_calls=0, halo_bytes_sent=0)
                    snapshots = []
                    for step, phase in enumerate(phases):
                        if phase == 9 and old_layout is not None:
                            e = fields[:6, 1:-1, 1:-1, 1:-1]
                            old = np.ascontiguousarray((e[::2]+e[1::2]).transpose(1, 2, 3, 0))
                            expected = old.tobytes()
                            if step == 0:
                                # No valid halo on attachment. Poison all ghost cells.
                                for axis in range(3):
                                    np.swapaxes(old, 0, axis)[[0, -1]] = np.nan
                            first = old_layout if step else 0
                            self.assertEqual(tile._exchange(3, 4, 5, 3, first, old.ctypes.data), 0)
                            self.assertEqual(old.tobytes(), expected)
                            # Intermediate solve exchanges unrelated scratch storage.
                            scratch = np.full_like(old, rank+step)
                            self.assertEqual(tile._exchange(3, 4, 5, 3, 0, scratch.ctypes.data), 0)
                            self.assertEqual(tile._exchange(3, 4, 5, 3, old_layout, old.ctypes.data), 0)
                            self.assertEqual(old.tobytes(), expected)
                            snapshots.extend((old.tobytes(), scratch.tobytes()))
                        start = 6*(step % 2)
                        owned = fields[start:start+6, 2:-2, 2:-2, 2:-2]
                        owned[:] += (step+1)*100
                        owned[0, 0, 0, 0] = -0.
                        before = len(waits), len(posted)
                        self.assertEqual(tile._exchange(3, 4, 5, 12, phase, address), 0)
                        if phase in (9, 10):
                            if fast:
                                self.assertEqual((len(waits), len(posted)), (before[0], before[1]+2))
                            else:
                                self.assertEqual(len(waits), before[0]+6)
                            # E work reads owned cells. H preparation reads all E.
                            work = fields[:6, 2:-2, 2:-2, 2:-2] if phase == 9 else fields[:6]
                            saved = work.tobytes()
                            self.assertEqual(tile._exchange(3, 4, 5, 12, phase+2, address), 0)
                            self.assertEqual(work.tobytes(), saved)
                            self.assertIsNone(tile._pending_field_exchange)
                        snapshots.append(fields.tobytes())
                        if phase == 10 and diagnostic is not None:
                            # Reconstruct all three sums including faces, edges and corners.
                            e = fields[:6, 1:-1, 1:-1, 1:-1]
                            x = np.ascontiguousarray((e[::2]+e[1::2]).transpose(1, 2, 3, 0))
                            before_x = x.tobytes()
                            self.assertEqual(tile._exchange(3, 4, 5, 3, diagnostic, x.ctypes.data), 0)
                            self.assertEqual(x.tobytes(), before_x)
                            snapshots.append(x.tobytes())
                            # The output must still exchange arbitrary rank-local data.
                            x.fill(rank)
                            self.assertEqual(tile._exchange(3, 4, 5, 3, 0, x.ctypes.data), 0)
                            snapshots.append(x.tobytes())
                    calls = len(phases)
                    if old_layout is not None:
                        calls += phases.count(9)*3
                        if fast and old_layout == 13:
                            calls -= phases.count(9)*2-1
                    if diagnostic is not None:
                        calls += phases.count(10)*(1 if fast and diagnostic == 13 else 2)
                    self.assertEqual(tile.communication['halo_calls'], calls)
                    self.assertEqual(tile.communication['halo_bytes_sent'], sum(len(s[2]) for s in sent))
                    self.assertEqual(len(waits), calls*(3 if fast else 6))
                    return [(dest, tag, len(buf)) for dest, tag, buf in sent], snapshots
                if tensor:
                    phase = 16+mask if mask else 14
                    self.assertEqual(tile._exchange(3, 4, 5, 3, phase, address), 0)
                    first = 4 if mask in (5, 6) else 2
                    self.assertEqual((len(posted), len(waits)), (first, 0) if fast else (0, 6))
                    core = arrays[0].reshape(5, 4, 3, 3)[1:-1, 1:-1, 1:-1]
                    diagonal = (1.25*core).tobytes()
                    rc = tile._exchange(3, 4, 5, 3, 15, address)
                    self.assertEqual((1.25*core).tobytes(), diagonal)
                    self.assertIsNone(tile._pending_field_exchange)
                else:
                    rc = tile._exchange(3, 4, 5, components(layout), layout, address)
                self.assertEqual(rc, 0, getattr(tile, '_callback_error', ''))
                self.assertEqual(tile.communication['halo_bytes_sent'], sum(len(s[2]) for s in sent))
                axes = 2 if layout == 5 or (fast and mask in (1, 2, 4)) else 3
                if fast and mask in (3, 5, 6):
                    self.assertEqual(len(waits), 2)
                    self.assertEqual(sorted(posted), list(range(6)))
                    self.assertEqual(tile._exchange_workspace.size, 2*{3:20, 5:17, 6:18}[mask])
                    self.assertEqual(tile.communication['halo_bytes_sent'], 8*{3:38, 5:33, 6:30}[mask])
                else:
                    self.assertEqual(len(waits), axes*(1 if fast else 2) + (3 if layout == 6 else 0))
                return sent, tile.communication, [a.tobytes() for a in arrays]

            with ThreadPoolExecutor(12) as pool:
                result = list(pool.map(worker, range(12)))
            self.assertTrue(all(q.empty() for q in mail.values()))
            return result

        def stencil_inputs(raw, mask):
            v = np.frombuffer(raw).reshape(5, 4, 3, 3)
            yield v[1:-1, 1:-1, 1:-1].tobytes()
            for bit, pair in enumerate(((0, 1), (0, 2), (1, 2))):
                if not mask & (1 << bit):
                    continue
                for a, b in (pair, pair[::-1]):
                    for shift_a in (0, 1):
                        for shift_b in (0, -1):
                            key = [slice(1, -1)]*3 + [b]
                            key[2-a] = slice(1+shift_a, v.shape[2-a]-1+shift_a)
                            key[2-b] = slice(1+shift_b, v.shape[2-b]-1+shift_b)
                            yield v[tuple(key)].tobytes()

        # Exercise mixed self neighbours and blocking fallback on every axis.
        # Each remote peer mirrors the same tile. Poison all unused ghosts.
        for remote in range(8):
            tile = object.__new__(MPIFDTDState)
            tile.rank = 0
            tile._coordinate_stop = self.fail
            tile._exchange_workspace = None
            def transfer(buf, dest, sendtag, recvbuf, source, recvtag):
                self.assertEqual((dest, sendtag), (source, recvtag))
                recvbuf[:] = buf
            tile._comm = NS(Shift=lambda d, step: (1, 1) if remote & (1 << d) else (0, 0),
                            Sendrecv=transfer)
            core = np.arange(18, dtype=float).reshape(3, 2, 1, 3)
            expected = np.pad(core, ((1, 1), (1, 1), (1, 1), (0, 0)), mode='wrap')
            for mask in range(1, 8):
                tile.communication = dict(halo_calls=0, halo_bytes_sent=0)
                v = np.full_like(expected, np.nan)
                v[1:-1, 1:-1, 1:-1] = core
                for phase in (16+mask, 15):
                    self.assertEqual(tile._exchange(3, 4, 5, 3, phase, v.ctypes.data), 0)
                self.assertEqual(list(stencil_inputs(v, mask)), list(stencil_inputs(expected, mask)))
                self.assertTrue(np.isfinite(v).all())
                self.assertEqual(tile.communication['halo_calls'], 1)

        for fast in (False, True):
            reference = replay(0, fast)
            self.assertEqual(replay(0, fast, tensor=True), reference)
            for mask in range(1, 8):
                reduced = replay(0, fast, tensor=True, mask=mask)
                if not fast:
                    self.assertEqual(reduced, reference)
                    continue
                for (sent, counts, data), (_, original, full) in zip(reduced, reference):
                    self.assertEqual(list(stencil_inputs(data[0], mask)), list(stencil_inputs(full[0], mask)))
                    self.assertEqual(len(sent), 4 if mask in (1, 2, 4) else 6)
                    self.assertLess(counts['halo_bytes_sent'], original['halo_bytes_sent'])
                    if mask in (1, 2, 4, 7):
                        self.assertEqual(counts['halo_bytes_sent'], {1:192, 2:160, 4:96, 7:360}[mask])
            baseline = replay(1, fast, (1, 1, 1, 1))
            tagged = replay(1, fast, (7, 8, 7, 8))
            self.assertEqual(replay(1, fast, (9, 10, 9, 10)), tagged)
            previous = replay(1, fast, (9, 10, 9, 10), old_layout=0)
            current = replay(1, fast, (9, 10, 9, 10), old_layout=13)
            for (old, expected), (new, actual) in zip(previous, current):
                self.assertEqual(actual, expected)
                # One saved exchange at attachment, two on the following step.
                self.assertEqual(len(old)-len(new), 18 if fast else 0)
                self.assertEqual(sum(s[2] for s in old)-sum(s[2] for s in new), 3888 if fast else 0)
                if not fast:
                    self.assertEqual(new, old)
            full = replay(1, fast, (9, 10, 9, 10), diagnostic=0)
            reused = replay(1, fast, (9, 10, 9, 10), diagnostic=13)
            for (old, expected), (new, actual) in zip(full, reused):
                self.assertEqual(actual, expected)
                self.assertEqual(len(old)-len(new), 12 if fast else 0)
                saved = sum(s[2] for s in old)-sum(s[2] for s in new)
                self.assertEqual(saved, 2*1296 if fast else 0)
                if not fast:
                    self.assertEqual(new, old)
            for (old, expected), (new, actual) in zip(baseline, tagged):
                self.assertEqual(actual, expected)
                self.assertEqual(new, [(peer, tag, size//(2 if fast else 1))
                                       for peer, tag, size in old])

        for layout in range(7):
            with self.subTest(layout=layout):
                full = replay(layout, False)
                reduced = replay(layout, True)
                for (old, counts, expected), (new, compact, actual) in zip(full, reduced):
                    self.assertEqual(actual, expected)  # Include all edges and corners.
                    self.assertEqual(compact['halo_calls'], counts['halo_calls'])
                    self.assertEqual([p[:2] for p in new], [p[:2] for p in old])
                    # For 3x4x5 cells including ghosts, X sends 2x3 and
                    # Y sends 3x3. Layout 5 skips Y and keeps all four rows.
                    lanes = components(layout) * (1 if layout < 2 else 4 if layout in (3, 5) else 3)
                    saved = 2 * (8 if layout == 5 else 20) * lanes * 8
                    self.assertEqual(counts['halo_bytes_sent'] - compact['halo_bytes_sent'], saved)
                    for (_, tag, before), (_, _, after) in zip(old, new):
                        if tag >= 4:  # Z and the initial CP accumulation stay intact.
                            self.assertEqual(after, before)

    def test_tensor_direction_batches_with_local_axes(self):
        # Mirror a periodic neighbour with the same data on each remote link.
        def replay(grid, mask, asynchronous):
            tile = object.__new__(MPIFDTDState)
            tile.rank, tile.grid = 0, grid
            tile._exchange_workspace = None
            tile.communication = dict(halo_bytes_sent=0)
            data = np.arange(5*4*3*3, dtype=float).reshape(5, 4, 3, 3)
            tags = []

            def blocking(buf, dest, sendtag, recvbuf, source, recvtag):
                tags.append(sendtag)
                recvbuf[:] = buf

            def wait(requests):
                for i in range(0, len(requests), 4):
                    for j in (i, i+1):
                        dst, tag = requests[j]
                        src, sent = requests[j+2]
                        self.assertEqual(tag, sent)
                        tags.append(tag)
                        dst[:] = src

            tile._comm = NS(Shift=lambda d, step: (grid[d]-1,)*2, Sendrecv=blocking,
                            Irecv=lambda buf, source, tag: (buf, tag),
                            Isend=lambda buf, dest, tag: (buf, tag))
            list(tile._tensor_faces(data, mask, wait if asynchronous else None))
            return sorted(tags), tile.communication, data.tobytes()

        for bits in range(8):
            grid = tuple(1+((bits >> d) & 1) for d in range(3))
            for mask in (3, 5, 6):
                with self.subTest(grid=grid, mask=mask):
                    self.assertEqual(replay(grid, mask, True), replay(grid, mask, False))

    def test_tensor_wait_with_scripted_progress(self):
        # Virtual ticks only. A single remote axis, latency 5, diagonal work 3.
        def replay(overlap, progress):
            tile = object.__new__(MPIFDTDState)
            tile.rank = 0
            tile._coordinate_stop = self.fail
            tile._exchange_workspace = None
            tile.communication = dict(halo_calls=0, halo_bytes_sent=0)
            clock = waited = 0

            def post(buf, source, tag):
                return clock, buf

            def wait(requests):
                nonlocal clock, waited
                elapsed = clock-requests[0][0] if progress else 0
                waited += max(0, 5-elapsed)
                clock += waited
                for (_, buf), send in zip(requests[:2], requests[2:]):
                    buf[:] = send

            tile._comm = NS(Shift=lambda d, step: (1, 1) if d == 1 else (0, 0),
                            Irecv=post, Isend=lambda buf, dest, tag: buf)
            tile._MPI = NS(Request=NS(Waitall=wait))
            data = np.arange(3*4*5*3, dtype=float).reshape(5, 4, 3, 3)
            self.assertEqual(tile._exchange(3, 4, 5, 3, 14 if overlap else 0, data.ctypes.data), 0)
            owned = (data[1:-1, 1:-1, 1:-1]*1.25).tobytes()
            clock += 3
            if overlap:
                self.assertEqual(tile._exchange(3, 4, 5, 3, 15, data.ctypes.data), 0)
            return waited, data.tobytes(), owned, tile.communication

        for progress in (False, True):
            baseline, current = replay(False, progress), replay(True, progress)
            self.assertEqual(current[1:], baseline[1:])
            self.assertEqual((baseline[0], current[0]), (5, 2 if progress else 5))

    def test_pending_field_failure_stops_before_workspace_reuse(self):
        for phase, reason in ((12, 'unmatched'), (10, 'still in use'), (11, 'wait failure')):
            tile = object.__new__(MPIFDTDState)
            tile.rank = 0
            tile._exchange_workspace = None
            tile.communication = dict(halo_calls=0, halo_bytes_sent=0)
            errors, posts = [], []
            def stop(message):
                errors.append(message)
                tile._coordinate_stopped = True
            def wait(requests):
                raise RuntimeError('wait failure')
            tile._coordinate_stop = stop
            tile._MPI = NS(Request=NS(Waitall=wait))
            tile._comm = NS(Shift=lambda d, step: (0, 0) if d < 2 else (1, 1),
                            Irecv=lambda buf, source, tag: posts.append(tag),
                            Isend=lambda buf, dest, tag: posts.append(tag))
            data = np.zeros((12, 5, 5, 5))
            def exchange(tag):
                return tile._exchange(3, 3, 3, 12, tag, data.ctypes.data)
            self.assertEqual(exchange(9), 0)
            self.assertEqual(exchange(phase), 6)
            self.assertEqual(exchange(11), 6)
            self.assertEqual(posts, [4, 5, 4, 5])
            self.assertEqual(len(errors), 1)
            self.assertIn(reason, errors[0])
            self.assertEqual(tile.communication['halo_calls'], 0)

    def test_trimmed_faces_mixed_local_axes(self):
        # Each remote neighbour mirrors the same tile. Check against a
        # periodic extension independent of both communication paths.
        for mask in range(8):
            tile = object.__new__(MPIFDTDState)
            tile.rank = 0
            tile._coordinate_stop = self.fail
            tile._exchange_workspace = None
            tile.communication = dict(halo_calls=0, halo_bytes_sent=0)
            def transfer(buf, dest, sendtag, recvbuf, source, recvtag):
                self.assertEqual((dest, sendtag), (source, recvtag))
                recvbuf[:] = buf
            tile._comm = NS(Shift=lambda d, step: (1, 1) if mask & (1 << d) else (0, 0),
                            Sendrecv=transfer)
            data = np.empty((6, 4, 3, 3))
            for repeat in range(2):
                core = np.arange(24, dtype=float).reshape(4, 2, 1, 3) + repeat
                core[0, 0, 0, 0] = -0.
                data.fill(np.nan)
                data[1:-1, 1:-1, 1:-1] = core
                expected = np.pad(core, ((1, 1), (1, 1), (1, 1), (0, 0)), mode='wrap')
                self.assertEqual(tile._exchange(3, 4, 6, 3, 0, data.ctypes.data), 0)
                self.assertEqual(data.tobytes(), expected.tobytes())
            cells = sum(n for d, n in enumerate((8, 12, 12)) if mask & (1 << d))
            self.assertEqual(tile.communication['halo_bytes_sent'], 2*2*3*8*cells)

    def test_cp_aggregated_faces_and_local_periodic_axes(self):
        tile = object.__new__(MPIFDTDState)
        tile.grid = (2, 1, 1)
        tile.rank = 0
        tile._exchange_workspace = None
        tile.communication = dict(halo_calls=0, halo_bytes_sent=0)
        tags = []
        def transfer(buf, dest, sendtag, recvbuf, source, recvtag):
            self.assertEqual((dest, source, recvtag), (1, 1, sendtag))
            tags.append(sendtag)
            if sendtag == 6:
                self.assertEqual(buf.shape, (3, 2, 3))
                np.testing.assert_array_equal(buf, np.ones_like(buf))
                recvbuf.fill(7)
            else:
                recvbuf[:] = buf
        tile._comm = NS(Shift=lambda d, step: (1, 1) if not d else (0, 0), Sendrecv=transfer)
        arrays = [np.ones((4, 5, 6, 3)) for _ in range(3)]
        pointers = (ct.c_void_p * 3)(*(a.ctypes.data for a in arrays))
        self.assertEqual(tile._exchange(6, 5, 4, 3, 6, ct.addressof(pointers)), 0)
        self.assertEqual(tags, [6, 0, 1])
        for a in arrays:
            np.testing.assert_array_equal(a[1:-1, 1:-1, -2, 0], 8.)
            np.testing.assert_array_equal(a[1:-1, -2, 1:-1, 1], 2.)
            np.testing.assert_array_equal(a[-2, 1:-1, 1:-1, 2], 2.)
        self.assertEqual(tile.communication['halo_bytes_sent'], 8 * (3*2*3 + 2*3*4*5*3))

    def test_compact_port_archive_preserves_opaque_cp_state(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from zipfile import ZipFile
        from salmonpy.coordinate_coupling import _check_donor_ports
        from salmonpy._point_timing import _GridMap
        from salmonpy.errors import InputError
        payload = bytes(range(256)) + bytes(128)
        def save(path):
            path.mkdir()
            for name in ('state.bin', 'input.json', 'observations.npz', 'checkpoint.json'):
                (path / name).write_bytes(payload)
            return path
        indices = [[1, 2, 2], [4, 2, 2], [6, 2, 2]]
        full = np.arange(9.).reshape(3, 3)
        for start, owned in ((4, [1, 2]), (8, [])):
            field = object.__new__(CoordinateEHField)
            field._tiled = True
            field._port_peers = ()
            field.execution_mode = 'performance'
            field._fdtd = NS(_local=NS(save_checkpoint=save), offset=(start, 0, 0), core=(4, 4, 4))
            field.calculation = NS(_coordinate_fingerprint=lambda: 'fixture')
            field.checkpoint_decomposition = (3, 1, 1)
            field.current_rows = np.asarray(owned, dtype=np.intp)
            field.indices = np.asarray(indices) + 2 - field._fdtd.offset
            field.manifest = {}
            field._grid_map = _GridMap(np.asarray(indices))
            field._port_indices = field.indices[owned]
            field._indices = None
            field._grid_map.release(Path('absent-manifest'), (0, 0, b'', len(indices)))
            field.work_history = []
            field._local_A, field._local_E = full[owned]+10, full[owned]+20
            with TemporaryDirectory() as folder:
                path = Path(folder) / 'field.bin'
                field.checkpoint(path, full_ports=(full[owned], full[owned]+1), port_rows=owned)
                with ZipFile(path) as archive:
                    self.assertEqual(archive.read('state.bin'), payload)
                    info = json.loads(archive.read('coupling.json'))
            self.assertEqual(info['local_A'], field._local_A.tolist())
            self.assertEqual(info['local_E'], field._local_E.tolist())
            args = (indices, field._fdtd.offset, field._fdtd.core, full.tolist(), (full+1).tolist())
            self.assertNotIn('indices', info)
            self.assertNotIn('global_indices', info)
            self.assertEqual(info['port_indices'], field._port_indices.tolist())
            identity = field._grid_identity()
            _check_donor_ports(info, *args, identity=identity)
            for change in (dict(grid_identity={}), dict(port_indices=[[99, 2, 2]]),
                           dict(global_indices=indices)):
                with self.assertRaisesRegex(InputError, 'point map'):
                    _check_donor_ports(dict(info, **change), *args, identity=identity)
            with self.assertRaisesRegex(InputError, 'ownership'):
                _check_donor_ports(dict(info, port_rows=[0]), *args)
            if owned:
                info['E'][0][0] += 1
                with self.assertRaisesRegex(InputError, 'A/E differs'):
                    _check_donor_ports(info, *args, identity=identity)


class CoordinateCallbacks(unittest.TestCase):
    def field(self, mode='performance', *, count=12, fault=None):
        trace = []
        stderr = StringIO()
        mpi = NS(IN_PLACE=object(), SUM='sum', MAX='max')

        def reduce(send, recv, op=None):
            if op is None:
                trace.append('ports')
                recv[:] = send
                return
            self.assertIs(send, mpi.IN_PLACE)
            trace.append(op)
            if op == 'sum' and fault == 'sum':
                raise RuntimeError('sum failed')
            if op == 'max' and fault == 'remote':
                recv[0] = 2

        def abort(code):
            trace.append(('abort', code, stderr.getvalue()))

        def vote(error):
            trace.append('admission')
            return [None, error]

        comm = NS(rank=1, size=2, Allreduce=reduce, allgather=vote)
        tile = object.__new__(MPIFDTDState)
        tile._comm, tile._MPI = comm, mpi
        tile.communication = {'scalar_reductions': 0}
        tile._local = NS(_handle=None, _buffers=[np.zeros(1) for _ in range(4)],
                         _fields=np.zeros(1), step_number=0, _record=lambda: trace.append('accepted'))
        callback = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_int, ct.c_void_p)(tile._reduce)

        def schedule(handle, n, indices, current, advance, sample, e, volumes, work, *rest):
            if fault == 'return':
                return 2
            for index in range(count):
                word = ct.c_double(4 if fault == index else 0)
                if callback(1, 1, ct.byref(word)) or word.value:
                    return 6
            word = ct.c_double(1)
            if callback(1, 0, ct.byref(word)):
                return 6
            for addr, size in ((e, 3), (volumes, 1), (work, 2)):
                ct.memset(addr, 0, size * ct.sizeof(ct.c_double))
            return 0

        field = object.__new__(CoordinateEHField)
        field._comm = comm
        field.context = NS(_error_comm=NS(rank=7, Abort=abort))
        field._mpi = field._tiled = True
        field._fdtd = tile
        field._fn = schedule
        field._mix = lambda base, *args: base
        field.calculation = NS(source=NS(samples=[0., 0.]))
        field.A = field.E = field._local_A = np.zeros((1, 3))
        field.volumes = np.zeros(1)
        field.indices = np.ones((1, 3), dtype=np.int32)
        field.step_index = field.port_reductions = 0
        field.capacity = 2
        field.dt = 1.
        field.work_history = []
        field.closed = field.failed = False
        field.execution_mode = mode
        return field, trace, stderr

    def test_analysis_selection_off_grid_restart(self):
        from salmonpy.fdtd import FDTDState
        for mode in ('checked', 'performance'):
            for stride in (None, 3):
                field, trace, _ = self.field(mode)
                field._analysis_interval = stride
                local = field._local_state
                local._buffers = [np.zeros(n) for n in (10, 11, 5, 7)]
                local._histories = [[b.copy()] for b in local._buffers]
                field.capacity = 8
                field.calculation.source.samples = [0.]*8
                field.step_index = local.step_number = 4
                for step in range(5, 9):
                    for buf in local._buffers:
                        buf.fill(step)
                    field._port(np.zeros((1, 3)), advance=True, collect=False)
                    for row in FDTDState._checkpoint_rows(local, True):
                        self.assertTrue(np.all(row[0] == step))
                self.assertEqual(list(field.analysis_steps), [] if stride is None else [6])
                self.assertEqual(len(field.work_history), 0 if stride is None else 1)
                self.assertEqual(trace.count('sum'), 4)
                self.assertFalse(hasattr(local, '_analysis_log'))
                if stride:
                    for rows in local._analysis_rows:
                        self.assertEqual([r[0] for r in rows], [0, 6])
                else:
                    self.assertFalse(hasattr(local, '_analysis_rows'))

    def test_invalid_analysis_intervals(self):
        from salmonpy.errors import InputError
        for value in (0, -1, False, True, 2.5, '1'):
            with self.assertRaisesRegex(InputError, 'analysis_interval_steps'):
                CoordinateEHField(NS(solver_comm=NS(size=1)), None, '.', points={},
                                  analysis_interval_steps=value)

    def test_packed_port_buffers_and_empty_tile(self):
        for owned in ([2], []):
            field, trace, _ = self.field()
            field.point_ids = (10, 20, 30)
            field.indices = np.arange(1, 10, dtype=np.int32).reshape(3, 3)
            field.current_rows = np.asarray(owned, dtype=np.intp)
            field.A = field.E = field._local_E = np.zeros((3, 3))
            field._local_A = np.arange(9, dtype=float).reshape(3, 3)
            field.volumes = field._local_volumes = np.ones(3)
            field._port_layout = NS(shared={})
            field._pack_ports()
            original = field._fn
            pointers = []
            def sample(handle, n, indices, current, *rest):
                pointers.append((indices, current))
                self.assertEqual(n, 1)
                self.assertEqual(list((ct.c_int32 * 3).from_address(indices)),
                                 [7, 8, 9] if owned else [0, 0, 0])
                self.assertEqual(list((ct.c_double * 3).from_address(current)),
                                 [4., 5., 6.] if owned else [0., 0., 0.])
                return original(handle, n, indices, current, *rest)
            field._fn = sample
            values = np.array([[4., 5., 6.]])[:len(owned)]
            field.advance_substeps(values, None, field_steps=2, current_policy='hold-last-accepted')
            self.assertEqual(trace, ['sum', 'accepted', 'sum', 'accepted'])
            self.assertEqual(pointers[0], pointers[1])
            self.assertEqual(field._local_A.shape, (len(owned), 3))
            self.assertEqual(field._local_E.shape, (len(owned), 3))
            np.testing.assert_array_equal(field.A, field._local_A)
            self.assertEqual(field.E.shape, (len(owned), 3))
            self.assertEqual(field.port_reductions, 0)

    def test_peer_failure_stops_before_publication(self):
        field, trace, stderr = self.field()
        field.current_rows = np.array([0])
        field._port_layout = NS(shared={0: (0, 1)})
        field._local_E = field.E.copy()
        field._local_volumes = field.volumes.copy()
        field._pack_ports()
        before = field.A, field.E
        def fail(*args, **kwargs):
            raise RuntimeError('shared port send failed')
        field._comm.Sendrecv = fail
        with patch('sys.stderr', stderr), self.assertRaisesRegex(RuntimeError, 'shared port send failed'):
            field.advance_substeps(field.A, None, field_steps=2, current_policy='hold-last-accepted')
        self.assertIs(field.A, before[0])
        self.assertIs(field.E, before[1])
        self.assertTrue(field.failed)
        self.assertEqual(trace[-1][:2], ('abort', 1))
        self.assertIn('shared port send failed', trace[-1][2])
        self.assertNotIn('ports', trace)

    def test_shared_samples_only(self):
        from concurrent.futures import ThreadPoolExecutor
        from queue import Queue
        from threading import Barrier

        owners = [np.array(r, dtype=np.intp) for r in ([0, 2, 3], [1, 2, 3], [2, 4], [], [5])]
        links = {}
        exchanges = []

        def worker(rank):
            f, trace, _ = self.field()
            f._comm.rank = rank
            f._comm.size = len(owners)
            f._fdtd._MPI.SUM = NS(Reduce_local=lambda src, dst: np.add(src, dst, out=dst))
            def transfer(buf, *, dest, sendtag, recvbuf, source, recvtag):
                self.assertEqual((sendtag, recvtag, dest), (27108, 27108, source))
                exchanges.append((rank, dest, buf.shape))
                done = Barrier(2, timeout=3)
                links.setdefault((rank, dest), Queue()).put((buf.copy(), done))
                data, other = links.setdefault((source, rank), Queue()).get(timeout=3)
                recvbuf[:] = data
                # A synchronous send must have been consumed before reuse.
                if rank < dest:
                    done.wait()
                    other.wait()
                else:
                    other.wait()
                    done.wait()
            f._comm.Sendrecv = transfer
            f.point_ids = tuple(range(6))
            from salmonpy._point_timing import _GridMap
            raw = np.arange(1, 19, dtype=np.int32).reshape(6, 3)
            f._fdtd.offset = np.array([rank + 2, 4, 3])
            expected = raw + 2 - f._fdtd.offset
            f.indices = expected.astype(np.int32)
            f._grid_map = _GridMap(raw)
            f._grid_volumes = np.arange(6.)
            f.manifest = {}
            f.A = f.E = np.zeros((6, 3))
            f.volumes = f._local_volumes = np.arange(6.)
            f._port_layout = NS(shared={row: tuple(i for i, part in enumerate(owners) if row in part)
                                        for row in owners[rank] if row in (2, 3)})
            f.current_rows = owners[rank]
            f._local_A = np.arange(18.).reshape(6, 3) + 100 * rank
            f._local_E = -f._local_A
            f._pack_ports()
            self.assertIsNone(f._indices)
            np.testing.assert_array_equal(f._port_indices, expected[f.current_rows])
            np.testing.assert_array_equal(f.indices, expected)
            self.assertEqual(f.indices.dtype, np.int32)
            self.assertEqual(f._grid_list(), raw.tolist())
            self.assertEqual(f._manifest, {})
            self.assertEqual(f.manifest, dict(grid_indices=raw.tolist(),
                point_ids=list(f.point_ids), point_volumes_bohr3=np.arange(6.).tolist()))
            for _ in range(2):
                f._collect_ports()
                for i, row in enumerate(owners[rank]):
                    expected = sum(np.arange(row*3, row*3+3) + 100*k
                                   for k, rows in enumerate(owners) if row in rows)
                    np.testing.assert_array_equal(f.A[i], expected)
                    np.testing.assert_array_equal(f.E[i], -expected)
                np.testing.assert_array_equal(f.volumes, owners[rank])
            self.assertFalse(trace)
            self.assertEqual(f.port_reductions, 0)
            self.assertEqual(f.A.shape, (len(owners[rank]), 3))
        with ThreadPoolExecutor(len(owners)) as pool:
            list(pool.map(worker, range(len(owners))))
        self.assertCountEqual(exchanges, [(a, b, (n, 6)) for i, j, n in
            [(0, 1, 2), (0, 2, 1), (1, 2, 1)] for a, b in ((i, j), (j, i))] * 2)
        self.assertTrue(all(link.empty() for link in links.values()))

    def test_pipelined_shared_ports(self):
        from concurrent.futures import ThreadPoolExecutor
        from queue import Queue
        from threading import Event

        # Ten owners cross the eight-peer window. Include overlapping roots,
        # a pair on a staged edge, a bidirectional pair and an empty rank.
        groups = (tuple(range(10)), (0, 1), (1, 2, 3), (3, 4), (10,))
        links, sent = {}, []
        def contribution(rank, row):
            value = (1.e16, -1.e16, 1.)[rank % 3]
            return np.array([value, rank + row, -0., -value, -rank, row], dtype=float)

        def worker(rank):
            f, _, _ = self.field()
            posts = []
            def send(data, dest, tag):
                posts.append('send')
                sent.append((rank, dest, tag, data.nbytes))
                done = Event()
                links.setdefault((rank, dest, tag), Queue()).put((data, done))
                def wait():
                    posts.append('wait')
                    self.assertTrue(done.wait(4))
                return NS(Wait=wait)
            def recv(buf, source, tag):
                posts.append('recv')
                def wait():
                    posts.append('wait')
                    data, done = links.setdefault((source, rank, tag), Queue()).get(timeout=4)
                    buf[:] = data
                    done.set()
                return NS(Wait=wait)
            f._comm = NS(rank=rank, size=12, Irecv=recv, Isend=send)
            f._fdtd._MPI.SUM = NS(Reduce_local=lambda src, dst: np.add(src, dst, out=dst))
            rows = [i for i, owners in enumerate(groups) if rank in owners][::-1]
            f.current_rows = np.array(rows, dtype=np.intp)
            f._port_layout = NS(shared={i: groups[i] for i in rows if len(groups[i]) > 1})
            f.indices = np.zeros((len(groups), 3), dtype=np.int32)
            values = np.array([contribution(rank, i) for i in range(len(groups))])
            f._local_A = f.A = values[:, :3].copy()
            f._local_E = f.E = values[:, 3:].copy()
            f._local_volumes = f.volumes = np.ones(len(groups))
            f._pack_ports()
            for _ in range(2):
                f._collect_ports()
                for offset, row in enumerate(rows):
                    owners = groups[row]
                    expected = contribution(owners[0], row)
                    for other in owners[1:]:
                        expected = contribution(other, row) + expected
                    self.assertEqual(f.A[offset].tobytes(), expected[:3].tobytes())
                    self.assertEqual(f.E[offset].tobytes(), expected[3:].tobytes())
            if rank == 0:
                self.assertEqual(posts[:9], ['recv'] * 8 + ['wait'])
            if rank >= 10:
                self.assertFalse(posts)

        with ThreadPoolExecutor(12) as pool:
            list(pool.map(worker, range(12)))
        self.assertTrue(all(link.empty() for link in links.values()))
        # Nine root edges, two more for the second root, one direct pair.
        self.assertEqual(len(sent), 2 * 2 * 12)
        self.assertEqual(sum(size for *_, size in sent), 2 * 2 * 13 * 48)
        self.assertEqual(sum(tag == 27109 for _, _, tag, _ in sent), 2 * 11)

    def test_only_physical_collectives_per_block(self):
        for count in (10, 12):
            field, trace, _ = self.field(count=count)
            field.advance_substeps(field.A, None, field_steps=2, current_policy='hold-last-accepted')
            self.assertEqual(trace, ['sum', 'accepted', 'sum', 'accepted', 'ports'])
            self.assertEqual(field._fdtd.communication['scalar_reductions'], 2)
            self.assertIsNone(field._fdtd._coordinate_stop)
            # A subsequent setup probe on the same state still uses status MAX.
            field._port(field.A, advance=False, collect=False)
            self.assertEqual(trace.count('max'), count)

    def test_each_rejection_stops_before_numerical_sum(self):
        for fault in (*range(12), 'return', 'sum'):
            with self.subTest(fault=fault):
                field, trace, stderr = self.field(fault=fault)
                with patch('sys.stderr', stderr), self.assertRaises(RuntimeFailure):
                    field.advance_owned(field.A)
                self.assertEqual(trace[:-1], ['sum'] if fault == 'sum' else [])
                self.assertEqual(trace[-1], ('abort', 1, stderr.getvalue()))
                self.assertIn('rank=7 field_rank=1 field_step=1', stderr.getvalue())
                if isinstance(fault, int):
                    self.assertIn(f'check={fault+1} parallel_status=4', stderr.getvalue())
                self.assertTrue(field.failed)
                self.assertEqual(field.step_index, 0)
                self.assertFalse(field.work_history)
                self.assertIsNone(field._fdtd._coordinate_stop)

    def test_checked_and_protected_keep_votes(self):
        for mode in ('checked', 'performance'):
            field, trace, _ = self.field(mode)
            field._protected_step = mode == 'performance'
            field.advance_owned(field.A)
            self.assertEqual(trace.count('max'), 12)
            self.assertEqual(trace.count('admission'), int(mode == 'checked'))
        field, trace, _ = self.field('checked', fault='remote')
        with self.assertRaises(RuntimeFailure):
            field.advance_owned(field.A)
        self.assertEqual(trace, ['admission', 'max'])

    def test_abort_reaches_waiting_peer_without_a_vote(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        waiting, terminated = Event(), Event()
        field, trace, stderr = self.field(fault=11)

        def peer():
            waiting.set()
            return terminated.wait(timeout=3)

        def abort(code):
            trace.append(('abort', code))
            terminated.set()

        field.context._error_comm.Abort = abort
        with ThreadPoolExecutor(1) as executor, patch('sys.stderr', stderr):
            blocked = executor.submit(peer)
            self.assertTrue(waiting.wait(timeout=3))
            with self.assertRaises(RuntimeFailure):
                field.advance_owned(field.A)
            self.assertTrue(blocked.result(timeout=4))
        self.assertEqual(trace, [('abort', 1)])

    def test_partial_halo_failure_stops_before_next_axis(self):
        for failure in ('send', 'wait'):
            field, trace, stderr = self.field()
            tile = field._fdtd
            tile.rank = 1
            tile._exchange_workspace = None
            calls = []
            def operation(name):
                calls.append(name)
                if name == failure:
                    raise RuntimeError('partial halo failure')
            tile._comm.Shift = lambda d, step: (0, 0)
            tile._comm.Irecv = lambda *args, **kw: operation('recv')
            tile._comm.Isend = lambda *args, **kw: operation('send')
            tile._MPI.Request = NS(Waitall=lambda reqs: operation('wait'))
            def schedule(*args):
                values = np.zeros((3, 3, 3, 1))
                for _ in range(2):
                    self.assertEqual(tile._exchange(3, 3, 3, 1, 0, values.ctypes.data), 6)
                return 0
            field._fn = schedule
            with patch('sys.stderr', stderr), self.assertRaises(RuntimeFailure):
                field.advance_owned(field.A)
            self.assertEqual(calls, ['recv', 'recv', 'send'] + (['send', 'wait'] if failure == 'wait' else []))
            self.assertEqual(trace, [('abort', 1, stderr.getvalue())])
            self.assertIn('partial halo failure', stderr.getvalue())
            self.assertEqual(field.step_index, 0)

    def test_no_communication_after_callback_failure(self):
        field, trace, stderr = self.field()
        tile = field._fdtd
        def schedule(*args):
            # Simulate a failed halo, then a native caller ignoring its code.
            def fail(*args):
                raise RuntimeError('halo unavailable')
            tile._comm.Shift = fail
            values = np.zeros((3, 3, 3, 1))
            self.assertEqual(tile._exchange(3, 3, 3, 1, 0, values.ctypes.data), 6)
            self.assertEqual(tile._reduce(1, 0, values.ctypes.data), 6)
            return 0
        field._fn = schedule
        with patch('sys.stderr', stderr), self.assertRaises(RuntimeFailure):
            field.advance_owned(field.A)
        self.assertEqual(trace, [('abort', 1, stderr.getvalue())])
        self.assertIn('halo unavailable', stderr.getvalue())
        self.assertEqual(field.step_index, 0)


class DistributedTileMetadata(unittest.TestCase):
    def test_endpoint_rebase_cost_independent_of_step(self):
        from salmonpy import coordinate_coupling as cc
        owner = NS(indices=np.ones((1, 3), dtype=np.int32))
        item = NS(step=10**9, A=[[1., -0., 2.]], state=NS(_handle=1), owner=owner, tile_history=None)
        work = np.empty((0, 2))
        with patch.object(cc, 'kernel_function') as get, patch.object(
                np, 'empty_like', wraps=np.empty_like) as copies, patch.object(
                np, 'zeros', side_effect=AssertionError('unexpected prefix')):
            get.return_value.return_value = 0
            cc._CoordinateRetileCandidate._rebase_ports(item, work, compact=True)
        copies.assert_called_once()
        self.assertTrue(np.shares_memory(copies.call_args.args[0], item.local_A))
        self.assertEqual(get.call_args.args[0], 'sp_grid_crystal_endpoint_rebase')
        args = get.return_value.call_args.args
        self.assertEqual((len(args), args[4], item.work), (7, 10**9, []))

    def test_overlap_matches_periodic_brute_force(self):
        from itertools import product
        from salmonpy.coordinate_coupling import _overlapping_tiles
        counts, grid = (17, 9, 11), (5, 3, 4)
        for offset in product((0, 5, 14), (0, 7), (0, 3, 8)):
            core = (3, 2, 3)
            expected = []
            for rank, q in enumerate(product(*(range(n) for n in grid))):
                start = [i*n//p for i, n, p in zip(q, counts, grid)]
                stop = [(i+1)*n//p for i, n, p in zip(q, counts, grid)]
                if all(any(lo <= x % n < hi for x in range(o-1, o+l+1))
                       for lo, hi, n, o, l in zip(start, stop, counts, offset, core)):
                    expected.append(dict(rank=rank, offset=start, core=[b-a for a,b in zip(start,stop)]))
            self.assertEqual(list(_overlapping_tiles(counts, grid, offset, core)), expected)

    def test_local_port_buffers_with_empty_owner(self):
        from salmonpy.coordinate_coupling import _CoordinateRetileCandidate
        for rows in ([], [2, 5]):
            indices = np.array([[i, 1, 2] for i in rows], dtype=np.int32).reshape(-1, 3)
            owner = NS(_port_indices=indices, _comm=NS(rank=1))
            values = indices.astype(float)
            candidate = _CoordinateRetileCandidate(owner, [], 1, values.tolist(), [])
            candidate.tile_history = object()
            candidate.state = NS(_handle=None)
            def stub(handle, n, xyz, A, nt, reporter, work, out_a, out_e, out_w):
                self.assertEqual(n, max(1, len(rows)))
                self.assertEqual(ct.string_at(xyz, 12*n), indices.tobytes() if rows else bytes(12))
                self.assertEqual(ct.string_at(A, 24*n), values.tobytes() if rows else bytes(24))
                ct.memmove(out_a, A, 24*n)
                ct.memset(out_e, 0, 24*n)
                ct.memset(out_w, 0, 16)
                return 0
            with patch('salmonpy.coordinate_coupling.kernel_function', return_value=stub):
                candidate._rebase_ports(np.zeros((1, 2)))
            np.testing.assert_array_equal(candidate.local_A, values)
            self.assertEqual(candidate.local_E.shape, values.shape)

    def test_grouped_history_order_traffic_and_drain(self):
        from concurrent.futures import ThreadPoolExecutor
        from salmonpy import coordinate_coupling as cc
        from salmonpy.errors import InputError
        # Rank order matters: partial sums across group boundaries lose small values.
        count, size = 23, 10
        for nt, fault, budget in ((2, None, 1 << 20), (0, None, 1 << 20),
                                  (2, None, 1), (2, 'read', 1 << 20),
                                  (2, 'grid', 1 << 20), (2, 'add', 1 << 20)):
            domain = Domain(size)
            order = []
            values = [1.e16, 1., -1.e16, 3., -2.] * 5
            def inputs(comm):
                for i in cc._donor_range(count, comm):
                    if fault == 'read' and i == 10:
                        raise ValueError('donor read failed')
                    grid = (1, count, 1) if fault == 'grid' and i == 14 else (count, 1, 1)
                    h = np.full((nt+1, 33), values[i])
                    h[:, 0] = np.arange(nt+1)
                    h[:, 8] = i
                    yield grid, h, np.full((nt, 2), -values[i])
            def stub(_, first, h, w, total, work):
                i = int(h[0, 8])
                order.append((i, first))
                if fault == 'add' and i == 12:
                    raise InputError('stub failed')
                if first:
                    total[:] = h
                    work[:] = w
                else:
                    total[:, 1:] += h[:, 1:]
                    total[:, 8] = i
                    work += w
            def worker(rank):
                comm = domain.endpoint(rank)
                if fault:
                    with self.assertRaises(InputError) as caught:
                        cc._ordered_history(comm, count, inputs(comm), nt)
                    return str(caught.exception)
                return cc._ordered_history(comm, count, inputs(comm), nt)
            with patch.object(cc, '_HISTORY_GROUP_BYTES', budget), \
                 patch.object(cc, '_history_adder', return_value=None), \
                 patch.object(cc, '_add_history', side_effect=stub), \
                 ThreadPoolExecutor(size) as pool:
                results = list(pool.map(worker, range(size)))
            width = 1 if budget == 1 else 3
            hops = [item for item in domain.trace if isinstance(item, tuple) and item[2] == cc._HISTORY_PREFIX]
            self.assertEqual(hops, [(r-width, r, cc._HISTORY_PREFIX) for r in range(width, size, width)])
            self.assertTrue(all(q.empty() for q in domain.links.values()))
            if fault:
                self.assertEqual(len(set(results)), 1)
                self.assertIn({'read':'donor read failed', 'grid':'grid differs', 'add':'stub failed'}[fault],
                              results[0])
                continue
            self.assertEqual(order, [(i, i == 0) for i in range(count)])
            expected = values[0]
            expected_work = -values[0]
            for value in values[1:count]:
                expected += value
                expected_work += -value
            for grid, total, work in results:
                self.assertEqual(grid, (count, 1, 1))
                self.assertEqual(total[:, 1].tobytes(), np.full(nt+1, expected).tobytes())
                self.assertEqual(work.tobytes(), np.full((nt, 2), expected_work).tobytes())
                np.testing.assert_array_equal(total[:, 0], np.arange(nt+1))
                np.testing.assert_array_equal(total[:, 8], count-1)

    def test_ordered_archives_and_failures(self):
        from concurrent.futures import ThreadPoolExecutor
        import io
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from zipfile import ZipFile
        from salmonpy.coordinate_coupling import _distributed_tile_history
        from salmonpy.checkpointing import _metadata_digest
        from salmonpy._point_timing import _GridMap
        from salmonpy.errors import InputError
        raw = np.array([[3, 2, 2], [4, 2, 2], [18, 2, 2]])
        grid_map = _GridMap(raw)
        names = [f'field-{i}.bin' for i in range(5)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checks = {}
            for i, name in enumerate(names):
                offset = [4*i, 0, 0]
                tile = dict(grid=[5,1,1], offset=offset, core=[4,5,5], global_counts=[20,5,5])
                local = raw + 2 - offset
                rows = np.flatnonzero((local[:,0] >= 1) & (local[:,0] <= 6))
                block = raw[rows].astype(float).tolist()
                checks[i] = _metadata_digest([rows.tolist(), block, block])
                info = dict(grid=tile['grid'], offset=offset, core=tile['core'], execution_mode='performance',
                            grid_identity={'count':3, 'xyz_i32le_sha256':grid_map.sha256},
                            port_rows=rows.tolist(), port_indices=local[rows].tolist(),
                            input_fingerprint='fixed', A=block, E=block, local_A=block, local_E=block,
                            work_history=[[i, 0]])
                buf = io.BytesIO()
                np.savez(buf, history=np.full((2,10), float(i)), material_history=np.zeros((2,11)),
                         source_history=np.zeros((2,5)), balance_history=np.zeros((2,7)))
                with ZipFile(root/name, 'w') as z:
                    z.writestr('input.json', '{}')
                    z.writestr('state.bin', b'not a solver state')
                    z.writestr('observations.npz', buf.getvalue())
                    z.writestr('checkpoint.json', json.dumps(dict(step_number=1, mpi_tile=tile)))
                    z.writestr('coupling.json', json.dumps(info))
            for size, fault in ((1,None), (3,None), (7,None), (3,1), (7,3)):
                domain = Domain(size)
                order, reads = [], []
                def add(nt, first, history, work, total, accepted):
                    order.append((int(ct.c_double.from_address(history).value), first))
                    return 0
                def worker(rank):
                    owner = object.__new__(CoordinateEHField)
                    owner._comm = domain.endpoint(rank)
                    owner._tiled = True
                    owner._fdtd = NS(_local=NS(energy_balance_applicable=True))
                    owner._grid_map = grid_map
                    owner.calculation = NS(_coordinate_fingerprint=lambda: 'fixed',
                                           geometry=NS(grid=NS(counts=(20,5,5))))
                    owner.execution_mode = 'performance'
                    expected = dict(checks)
                    if fault is not None:
                        expected[fault] = b'wrong'
                        with self.assertRaisesRegex(InputError, 'A/E differs'):
                            _distributed_tile_history(owner, root, names, 1, expected)
                    else:
                        grid, total, work = _distributed_tile_history(owner, root, names, 1, expected)
                        self.assertEqual(grid, (5,1,1))
                        self.assertEqual((total.shape, work.shape), ((2,33),(1,2)))
                def tracked(path):
                    reads.append(path.name)
                    return ZipFile(path)
                with patch('salmonpy.coordinate_coupling.kernel_function', return_value=add), \
                     patch('salmonpy.coordinate_coupling.zipfile', NS(ZipFile=tracked)), \
                     ThreadPoolExecutor(size) as pool:
                    list(pool.map(worker, range(size)))
                if fault is None:
                    self.assertCountEqual(reads, names)
                    self.assertEqual(order, [(i, int(i == 0)) for i in range(5)])

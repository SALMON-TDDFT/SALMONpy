"""Synthetic owner-local frame I/O without a solver or MPI runtime."""
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from salmonpy import _checkpoint_frames as cf
if __package__:
    from .test_direct_response import Domain
else:
    from test_direct_response import Domain


def _offset_io(fd, offset, operation, data):
    """Emulate explicit offsets on private mock streams, including Windows."""
    position = os.lseek(fd, 0, os.SEEK_CUR)
    try:
        os.lseek(fd, offset, os.SEEK_SET)
        return operation(fd, data)
    finally:
        os.lseek(fd, position, os.SEEK_SET)


def independent_clone(source, destination):
    """Stand in for a successful CoW clone on filesystems without reflinks."""
    import shutil
    shutil.copyfile(source, destination)
    return True


class FrameRanges(TestCase):
    def test_sample_clocks_use_subcycle_policy_and_absolute_steps(self):
        from salmonpy.coupled import FieldSubcycledStepper, _subcycle_clock
        driver = object.__new__(FieldSubcycledStepper)
        driver.response = NS(dt=0.3)
        driver.field_steps = 3
        driver.field_dt = driver.response.dt / 3
        field = NS(dt=0.1)
        for policy, origin in [('hold-last-accepted', driver.field_dt / 2),
                               ('linear-extrapolation', 0.)]:
            driver.current_policy = policy
            driver._timing = _subcycle_clock(0.3, 3, policy)
            for step in (1, 7):
                frame = dict(field_step=3*step, electronic_step=step, field_time=3*step*0.1,
                             electronic_local_time=step*0.3, electronic_field_clock=step*0.3+origin,
                             A_electronic_over_c=[])
                cf.checked_samples([frame], [step], field, coupled=driver)
                for key in ('field_step', 'electronic_step', *cf._CLOCKS):
                    bad = dict(frame)
                    bad[key] = frame[key]+1 if key.endswith('_step') else float(np.nextafter(frame[key], np.inf))
                    with self.assertRaisesRegex(ValueError, 'clock mismatch'):
                        cf.checked_samples([bad], [step], field, coupled=driver)
            driver._timing['electronic_time_origin_au'] = 1.
            with self.assertRaisesRegex(ValueError, 'timing mismatch'):
                cf.checked_samples([frame], [step], field, coupled=driver)


    def test_relay_selection_byte_limit(self):
        totals = np.zeros(8+2*cf._RELAY_BUCKETS, dtype=np.int64)
        totals[4:6] = 32, 800
        # Each pair contains the packet saving and upper bound in bytes.
        totals[8:10] = 9, 101
        self.assertEqual(cf._relay_mask(32, totals), 0)
        totals[9] = 100
        self.assertEqual(cf._relay_mask(32, totals), 1)
        totals[10:14] = 6, 60, 5, 40
        self.assertEqual(cf._relay_mask(32, totals), 0b110)
        totals[5] = 799
        self.assertEqual(cf._relay_mask(32, totals), 0b010)

    def test_short_final_stripe_group_boundary(self):
        size = 40*cf._RELAY_SIZE
        last = size-cf._RELAY_SIZE
        for tail in (last-1, last, last+1, size-1, size):
            count = 4*size+tail
            slots = [cf._bucket(first, size, count) for first in range(0, size, cf._RELAY_SIZE)]
            for start in range(0, len(slots), 8):
                self.assertEqual(sorted(slots[start:start+8]), list(range(8)))
            if tail <= last:
                self.assertNotEqual(slots[:8], slots[8:16])
            else:
                for slot in range(8):
                    stripes = [cf._relay_row(i*cf._RELAY_SIZE, size, count)//size
                               for i, bucket in enumerate(slots) if bucket == slot]
                    self.assertEqual(sorted(stripes), list(range(5)))

    def test_writer_relay_inverse(self):
        for size, count, writers in ((35, 140, 4), (97, 389, 7), (128, 512, 5),
                                     (16384, 77952, 128)):
            received = []
            for rank in range(writers):
                for group in cf._relay_groups(rank, size, count, writers):
                    self.assertEqual(cf._relay_row(group.start, size, count)*writers//count, rank)
                    received.extend(group)
            self.assertEqual(sorted(received), list(range(size)))

    def test_relay_vote_preserves_declaration_checks(self):
        size = 32
        def worker(rank):
            ctx = NS(plan=NS(point_ids=range(size*4)), group=NS(ranks=range(size)),
                     solver_comm=domain.endpoint(rank))
            response = NS(context=ctx, _owned_rows=np.arange(rank, size*4, size),
                          _direct_routes=NS(drives=[(0, np.arange(4))]))
            frame = dict.fromkeys(cf.CheckpointHistory.clocks, 1.)
            frame.update({key: np.zeros((4, 3)) for key in cf.CheckpointHistory.keys})
            if rank == 7:
                if fault == 'clock':
                    frame['field_time'] = 2.
                else:
                    frame['J_charge'][0, 0] = np.nan
            try:
                cf.plan_frames(response, [frame], 1)
            except ValueError as exc:
                return str(exc)

        with ThreadPoolExecutor(size) as pool:
            for fault in ('clock', 'nan'):
                domain = Domain(size)
                errors = list(pool.map(worker, range(size)))
                self.assertIn('declarations differ' if fault == 'clock' else 'invalid checkpoint frame arrays',
                              errors[7])
                if fault == 'nan':
                    self.assertTrue(all(errors))
                self.assertEqual(domain.trace, [('route-load', 'sum', 192)]*size)

    def test_lossless_relay_values(self):
        values = np.zeros((32, 1, 4, 3), dtype='<f8')
        zero = cf._pack_relay_values(values)
        self.assertEqual(len(zero), 8)
        self.assertEqual(cf._unpack_relay_values(zero, 4).tobytes(), values.tobytes())
        for different in (-0., np.nextafter(0., 1.)):
            values[15, 0, 0, 0] = different
            self.assertIs(cf._pack_relay_values(values), values)
            values.fill(0.)
        values[:, 0, 0] = [-0., np.nextafter(0., 1.), np.finfo(float).max]
        large = np.tile(values, (4, 1, 1, 1))
        packed = cf._pack_relay_values(large)
        self.assertEqual(cf._unpack_relay_values(packed, 4).tobytes(), large.tobytes())
        large[63, 0, 0, 0] = 0.
        self.assertIs(cf._pack_relay_values(large), large)
        encoded = cf._pack_relay_values(values)
        self.assertIsInstance(encoded, bytes)
        self.assertEqual(cf._unpack_relay_values(encoded, 4).tobytes(), values.tobytes())
        for bad in (encoded[:-1], encoded+b'x', b'', b'\xff'*4+encoded[4:],
                    bytes([1, 0, 0, 0])+encoded[4:], encoded[:-1]+bytes([encoded[-1]^1])):
            with self.assertRaises(ValueError):
                cf._unpack_relay_values(bad, 4)
        noise = np.random.default_rng(42).standard_normal(values.shape).astype('<f8')
        self.assertIs(cf._pack_relay_values(noise), noise)
        small = values[:1]
        self.assertIs(cf._pack_relay_values(small), small)

    def test_striped_frame_relay(self):
        def worker(rank):
            rows = np.arange(rank, points, size)[::-1].copy()
            if fault == 'irregular':
                rows = shuffled[rank]
            if fault in ('ordered', 'bad_length', 'bad_start', 'append'):
                rows = rows[::-1].copy()
            if fault == 'root_only' and rank:
                rows = np.arange(writers*size).reshape(4, size)[:, 1:].flatten()[4*(rank-1):4*rank]
            if fault == 'empty_root' and rank in (0, 1):
                rows = np.array([], dtype=int) if not rank else np.append(rows, rows-1)
            if fault == 'duplicate' and rank == 2:
                rows[0] -= 1
            if fault in ('missing', 'mixed') and rank == 3:
                rows = rows[1:]
            if fault == 'mixed' and rank == 2:
                rows = np.append(rows, 3*size+3)
            ctx = NS(plan=NS(point_ids=range(points)), group=NS(ranks=range(size)),
                     solver_comm=domain.endpoint(rank))
            send = ctx.solver_comm.issend
            def observe(value, dest, tag):
                if value is not None and tag in (cf._TAG, cf._RELAY_TAG):
                    ids, _, block = value if tag == cf._RELAY_TAG else value[1]
                    wire[rank] += len(block) if isinstance(block, bytes) else block.nbytes
                    wire[rank] += 0 if ids is None else 8 if type(ids) is int else ids.nbytes
                if tag == cf._RELAY_TAG and value is not None:
                    ids, t, block = value
                    if isinstance(block, bytes):
                        decoded = cf._unpack_relay_values(block, 4)
                        compressed[rank] += decoded.nbytes-len(block)
                        if fault == 'damaged_first' and rank == 5:
                            value = ids, t, block[:-1]
                        block = decoded
                    if ids is None:
                        saved[rank] += 8*len(block)
                        if fault == 'bad_length' and rank == 5:
                            value = (None, t, block[:-1])
                if tag == cf._TAG:
                    sender, (ids, t, block) = value
                    decoded = cf._unpack_relay_values(block, 4) if isinstance(block, bytes) else block
                    if isinstance(block, bytes):
                        compressed[rank] += decoded.nbytes-len(block)
                        if fault == 'damaged' and rank == 0:
                            value = sender, (ids, t, block[:-1])
                    if type(ids) is int:
                        saved[rank] += 8*(len(decoded)-1)
                        if fault == 'bad_start' and rank == 0:
                            value = sender, (-1, t, block)
                return send(value, dest=dest, tag=tag)
            ctx.solver_comm.issend = observe
            response = NS(context=ctx, _owned_rows=rows,
                          _direct_routes=NS(drives=[(0, np.arange(len(rows)))]))
            frame = dict.fromkeys(cf.CheckpointHistory.clocks, 1.)
            frame.update({key: data[rows, k] for k, key in enumerate(cf.CheckpointHistory.keys)})
            if fault == 'append':
                from contextlib import closing
                with closing(cf.CheckpointHistory(root)) as history:
                    for step in (1, 2):
                        history.append({k: v if step == 1 else v+1 for k, v in frame.items()})
                        plan = cf.plan_frames(response, history, step)
                        written = cf.FrameFiles()
                        folder = root/str(step)
                        cf.write_frames(folder, response, history, plan, written)
                        for name in written:
                            written.checksum(folder/name)
                        history.published_save(plan, written)
                    self.assertEqual(plan[0]['segment_ends'], [1, 2])
                return
            plan = cf.plan_frames(response, [frame], 1)
            self.assertEqual(bool(plan[2]), fault not in ('direct', 'root_only'))
            if fault == 'changed' and rank == 5:
                frame['J_charge'][0, 0] += 1
            if fault == 'conversion' and rank == 5:
                frame['J_charge'] = np.full_like(frame['J_charge'], np.nan)
            try:
                cf.write_frames(root, response, [frame], plan, [])
            except (ValueError, OSError) as exc:
                return str(exc)

        for fault in ('tail', 'irregular', 'balanced', 'budget', 'changed', 'direct', None, 'append', 'mixed', 'multiple', 'conversion', 'duplicate',
                      'missing', 'writer', 'root_only', 'empty_root', 'ordered', 'bad_length', 'bad_start', 'damaged', 'uniform', 'zero', 'damaged_first'):
            writers = 5 if fault in ('tail', 'irregular') else 4
            size = {'tail': 80, 'irregular': 80, 'balanced': 64}.get(fault, 35)
            points = writers*size - int(fault == 'tail')
            if fault == 'irregular':
                rng = np.random.default_rng(42)
                shuffled = list(np.stack([rng.permutation(size)+i*size for i in range(writers)], axis=1))
                shuffled[11] = np.append(shuffled[11], shuffled[10][0])
                shuffled[10] = shuffled[10][1:]
            data = np.arange(points*4*3, dtype='<f8').reshape(points, 4, 3)
            data[0, 0, 0] = -0.
            if fault in ('changed', 'uniform', 'damaged', 'damaged_first'):
                data[:] = data[0].copy()
            if fault == 'zero':
                data.fill(0.)
            wire = [0]*size
            compressed = [0]*size
            saved = [0]*size
            # With four sources per batch, writer zero must drain two more
            # batches even when the first contains a duplicate.
            group_size = {'tail': 2, 'irregular': 2, 'balanced': 2, 'budget': 4, 'direct': 64, 'multiple': 4, 'duplicate': 4}.get(fault, 32)
            domain = Domain(size, notify_sparse=True)
            with TemporaryDirectory() as tmp, ThreadPoolExecutor(size) as pool, \
                    patch.object(cf, '_fresh_writer_count', return_value=writers), \
                    patch.object(cf, '_RELAY_SIZE', group_size), \
                    patch.object(cf, '_RELAY_DIVISOR', cf._RELAY_DIVISOR if fault in ('tail', 'irregular', 'balanced', 'budget') else 1):
                root = Path(tmp)
                if fault == 'append':
                    (root/'1').mkdir()
                    (root/'2').mkdir()
                if fault == 'writer':
                    (root/'frames-0.bin').touch()
                errors = list(filter(None, pool.map(worker, range(size))))
                self.assertTrue(all(q.empty() for q in domain.mail.values()))
                self.assertTrue(all(q.empty() for q in domain.links.values()))
                self.assertEqual(len(domain.arrivals), 2 if fault == 'append' else 1)
                if fault == 'changed':
                    self.assertTrue(any('estimate changed' in e for e in errors))
                    continue
                if fault in ('conversion', 'duplicate', 'missing', 'writer', 'bad_length', 'bad_start', 'damaged', 'damaged_first'):
                    self.assertTrue(errors)
                    if fault in ('damaged', 'damaged_first'):
                        self.assertTrue(any('representative checkpoint' in e for e in errors))
                    if fault in ('bad_length', 'bad_start'):
                        reason = 'invalid checkpoint relay slice' if fault == 'bad_length' else 'invalid contiguous'
                        self.assertTrue(any(reason in e for e in errors))
                    if fault == 'duplicate':
                        self.assertTrue(any('duplicate checkpoint frame rows in relay' in e for e in errors))
                    continue
                self.assertFalse(errors)
                # 34 remote sources of four rows. Three forwarded runs of
                # 32 rows and three of 3 rows retain one start index each.
                if fault in ('uniform', 'zero'):
                    self.assertEqual(sum(compressed), (136+105)*96 - 40*(104 if fault == 'uniform' else 8))
                if fault in ('ordered', 'append', None):
                    self.assertEqual(sum(compressed), 0)
                    first = 0 if fault is None else 34*4
                    self.assertEqual(sum(saved), 8*(first+3*(31+2))*(2 if fault == 'append' else 1))
                if fault == 'append':
                    for i in range(4):
                        part = data[i*size:(i+1)*size]
                        self.assertEqual((root/'2'/f'frames-{i}.bin').read_bytes(),
                                         part.tobytes()+(part+1).tobytes())
                    continue
                payload = b''.join((root/f'frames-{i}.bin').read_bytes() for i in range(writers))
                self.assertEqual(payload, data.tobytes())
                sends = [item for item in domain.trace if isinstance(item, tuple)
                         and item[2] in (cf._TAG, cf._RELAY_TAG)]
                # Rank 3 signals the relay and sends its three remaining rows directly.
                if fault != 'direct':
                    self.assertEqual(domain.trace.count(('route-load', 'sum', 192)), size)
                    self.assertNotIn('collective', domain.trace)
                if fault == 'root_only':
                    self.assertFalse(any(item[2] == cf._RELAY_TAG for item in sends))
                    continue
                if fault in ('tail', 'irregular'):
                    incoming = [sum(item[1] == i for item in sends) for i in range(writers)]
                    self.assertEqual(sorted(incoming), [74, 75, 75, 75, 75])
                    self.assertLessEqual(sum(wire)*8, (points-writers)*104*9)
                    continue
                if fault == 'balanced':
                    # Four selected pairs formerly all hit one writer.
                    leaders = [dest for _, dest, tag, *_ in sends if tag == cf._RELAY_TAG]
                    self.assertEqual(sorted(leaders), [0, 0, 1, 1, 2, 2, 3, 3])
                    incoming = [sum(item[1] == i for item in sends) for i in range(4)]
                    self.assertEqual(incoming, [60]*4)
                    self.assertLessEqual(sum(wire)*8, 4*(size-1)*104*9)
                    continue
                if fault == 'budget':
                    self.assertGreater(len(sends), 61)
                    self.assertLess(len(sends), 136)
                    self.assertTrue(any(item[2] == cf._RELAY_TAG for item in sends))
                    self.assertLessEqual(sum(wire)*8, 136*104*9)
                    continue
                expected = {'direct': 136, 'mixed': 43, 'multiple': 61}.get(fault, 40)
                self.assertEqual(len(sends), expected)

    def simulate(self, root, fault=None):
        owners = ([], [6, 0, 1], [4, 1, 3], [2, 5], [])
        ranks = (11, 7, 0, 4, 9)
        domain = Domain(len(ranks))
        values = np.arange(21.).reshape(7, 3)
        values[0, 0] = -0.

        def worker(rank):
            comm = domain.endpoint(rank)
            comm.gather = lambda *a, **kw: self.fail('unexpected gather')
            rows = np.array(owners[rank], dtype=np.intp)
            primary = np.arange(len(rows))
            if rank == 2 and fault != 'duplicate':
                primary = np.array([0, 2])
            if rank == 3 and fault == 'missing':
                primary = np.array([0])
            context = NS(plan=NS(point_ids=tuple(range(7))), group=NS(ranks=ranks), solver_comm=comm)
            r = NS(context=context, _owned_rows=rows, _direct_routes=NS(drives=[(8, primary)]))
            frames = []
            for step in range(5):
                values_at_step = values[rows].copy() if not step else values[rows]+step
                if rank == 2:
                    values_at_step[1] = 999
                frames.append(dict(field_time=step, electronic_local_time=step, electronic_field_clock=step,
                                   A_electronic_over_c=values_at_step, A_field_integral_over_c=values_at_step+1,
                                   E_at_points=values_at_step+2, J_previous=values_at_step+3,
                                   J_charge=values_at_step+4))
            if rank == 1 and fault == 'clock':
                frames[2]['field_time'] = 99
            if rank == 2 and fault == 'nan':
                frames[0]['J_charge'][0, 0] = np.nan
            try:
                plan = cf.plan_frames(r, frames, 5)
                if fault in ('clock', 'nan'):
                    return None
                written = []
                cf.write_frames(root, r, frames, plan, written)
                return plan[0], written
            except (ValueError, OSError) as exc:
                if fault is None:
                    raise
                return str(exc)

        if fault == 'writer':
            (root/'frames-11.bin').write_bytes(b'existing')
        with patch.object(cf, '_PACKET', 240), ThreadPoolExecutor(len(ranks)) as pool:
            results = list(pool.map(worker, range(len(ranks))))
        self.assertTrue(all(q.empty() for q in domain.mail.values()))
        if fault:
            errors = [v for v in results if isinstance(v, str)]
            self.assertTrue(errors)
            return
        header = json.loads(json.dumps(results[0][0]))
        self.assertEqual([names for _, names in results], [['frames-11.bin'], ['frames-7.bin'], [], [], []])
        return header, values

    def test_range_selection_and_repartition(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            header, values = self.simulate(root)
            ranks = (11, 7, 0, 4, 9)
            for rows in (np.array([6, 1, 3]), np.array([], dtype=int), None):
                frames = cf.read_frames(root, header, 7, 5, rows, ranks)
                for step, frame in enumerate(frames):
                    expected = values if not step else values+step
                    if rows is not None:
                        expected = expected[rows]
                    self.assertEqual(frame['field_time'], step)
                    self.assertEqual(frame['A_electronic_over_c'].tobytes(), expected.tobytes())
                    np.testing.assert_array_equal(frame['J_charge'], expected+4)
            with self.assertRaisesRegex(ValueError, 'index'):
                cf.read_frames(root, dict(header, writers=[7, 11]), 7, 5, None, ranks)
            # An unselected extent need not be opened by the local frame reader.
            (root/'frames-7.bin').write_bytes(b'x')
            cf.read_frames(root, header, 7, 5, np.array([0, 3]), ranks)
            with self.assertRaisesRegex(ValueError, 'extent'):
                cf.read_frames(root, header, 7, 5, np.array([4]), ranks)
            with self.assertRaisesRegex(ValueError, 'index'):
                cf.read_frames(root, dict(header, writers=[11, 11]), 7, 5, None, ranks)

    def test_compact_index_broadcast_and_irregular_clock(self):
        dt = 0.003
        metadata = [dict(field_time=n*dt, electronic_local_time=n*dt,
                         electronic_field_clock=(n+0.5)*dt, E_time=(n-1)*dt,
                         point_sampling='electronic-endpoint') for n in range(1, 1025)]
        columns = cf._compact_metadata(metadata, [])
        self.assertTrue(all(v[0] != 'literal' for v in columns.values()))
        header = dict(schema=cf._COMPACT, steps=len(metadata), frames=columns)
        self.assertLess(len(json.dumps(header)), len(json.dumps(metadata)) // 100)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'frames.json').write_text(json.dumps(header), encoding='utf-8')
            domain = Domain(4)
            def worker(rank):
                index = cf.frame_header(root, domain.endpoint(rank))
                self.assertEqual(json.dumps(list(cf._metadata(index, 1024))), json.dumps(metadata))
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))
        metadata[0]['E_time'] = -0.
        metadata[7]['field_time'] = np.nextafter(8*dt, 1.).item()
        header['frames'] = cf._compact_metadata(metadata, [])
        for name in ('E_time', 'field_time'):
            self.assertEqual(header['frames'][name][0], 'literal')
        self.assertEqual(json.dumps(list(cf._metadata(header, 1024))), json.dumps(metadata))
        header['frames']['field_time'][1].pop()
        with self.assertRaisesRegex(ValueError, 'metadata'):
            list(cf._metadata(header, 1024))

    def test_coalesced_reads_preserve_local_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            header, values = self.simulate(root)
            self.assertEqual(header['schema'], cf._COMPACT)
            reads = []
            original = Path.open
            def tracked(path, mode):
                stream = original(path, mode)
                read = stream.read
                def measure(size):
                    reads.append(size)
                    return read(size)
                stream.read = measure
                return stream
            stride = 5 * 5 * 24
            for rows, runs in (([6, 2, 0, 4], [3, 3]), ([5, 4, 3, 2, 0, 1, 6], [4, 3]),
                               ([3, 0], [1, 1]), ([], [])):
                reads.clear()
                with patch.object(Path, 'open', tracked):
                    frames = cf.read_frames(root, header, 7, 5, np.array(rows, dtype=int), (11, 7))
                self.assertEqual(reads, [n*stride for n in runs])
                self.assertEqual(frames[0]['A_electronic_over_c'].tobytes(), values[rows].tobytes())
            reads.clear()
            with patch.object(Path, 'open', tracked), patch.object(cf, '_READ_BYTES', 2*stride):
                cf.read_frames(root, header, 7, 5, None, (11, 7))
            self.assertEqual(reads, [2*stride, 2*stride, 2*stride, stride])

    def test_append_across_writer_threshold(self):
        self._scheduled_append(1147, 1)

    def test_no_checkpoint_history(self):
        from contextlib import closing
        from salmonpy.checkpointing import CheckpointSchedule
        domain = Domain(4)

        def worker(rank):
            comm = domain.endpoint(rank)
            response = NS(context=NS(solver_comm=comm))
            with self.assertRaisesRegex(ValueError, 'schedules must match'):
                CheckpointSchedule(comm=comm, interval_steps=2, record_history=rank == 1)
            schedule = CheckpointSchedule(comm=comm, interval_steps=2, record_history=False)
            saves = []
            with closing(cf.CheckpointHistory(root, interval_steps=2, record=schedule.record_history)) as h:
                h.seed_history([object()], 1)
                def save(step):
                    saves.append(step)
                    h.prepare_save(step)
                    self.assertIsNone(cf.plan_frames(response, h, step))
                    if rank == 0:
                        path = root/f'{step}.json'
                        cf.write_index(path, h, None, cf.FrameFiles())
                        self.assertEqual(cf.history_index(json.loads(path.read_text(encoding='utf-8')), step),
                                         ([], []))
                for step in range(2, 6):
                    h.capture(step, object())
                    schedule._after_synchronized_step(step, save)
                self.assertEqual(saves, [2, 4])
                self.assertEqual(len(h), 0)
            with closing(cf.CheckpointHistory(root, on_save=True, record=False)) as h:
                h.capture(1, object())
                h.prepare_save(1)
                self.assertIsNone(h._pending)
                self.assertEqual(h.sample_steps, [])

        with TemporaryDirectory() as tmp, patch.object(cf, 'TemporaryFile') as scratch:
            root = Path(tmp)
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))
            scratch.assert_not_called()
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['2.json', '4.json'])

    def test_sampled_index_checksum_and_corrupt_ending(self):
        import hashlib
        from contextlib import closing
        if __package__:
            from .test_example_field_history import sample
        else:
            from test_example_field_history import sample
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'frames.json'
            for record in (False, True):
                with self.subTest(record=record), closing(cf.CheckpointHistory(tmp, on_save=True, record=record)) as h:
                    h.capture(1, dict(sample(1, [0]), electronic_local_time=.25, electronic_field_clock=.25))
                    h.prepare_save(1)
                    files = cf.FrameFiles()
                    cf.write_index(path, h, None, files)
                    raw = path.read_bytes()
                    self.assertTrue(raw.endswith(b']}\n'))
                    self.assertEqual(files.checksum(path), hashlib.sha256(raw).hexdigest())
                    path.write_bytes(raw[:-2] + b']\n')
                    with self.assertRaisesRegex(ValueError, 'history ending'):
                        files.checksum(path)

    def test_sampled_handoff(self):
        from contextlib import closing
        if __package__:
            from .test_example_field_history import sample
        else:
            from test_example_field_history import sample
        field = NS(dt=.25, electronic_clock_offset='1/2')

        def frame(step, rows):
            return dict(sample(step, rows), electronic_local_time=step*.25,
                        electronic_field_clock=(step+.5)*.25)

        def stage(folder, ranks, owners, start, stop, interval, source=None, record=True):
            folder.mkdir()
            domain = Domain(len(ranks))
            def worker(rank):
                comm = domain.endpoint(rank)
                rows = np.array(owners[rank], dtype=np.intp)
                ctx = NS(plan=NS(point_ids=range(4)), group=NS(ranks=ranks), solver_comm=comm)
                response = NS(context=ctx, _owned_rows=rows,
                              _direct_routes=NS(drives=[(8, np.arange(len(rows)))]))
                with closing(cf.CheckpointHistory(folder, interval_steps=interval, record=record)) as h:
                    if source:
                        old, old_ranks = source
                        raw = cf.frame_header(old, comm)
                        header, steps = cf.history_index(raw, start)
                        prior = cf.read_frames(old, header, 4, len(steps), rows, old_ranks) if steps else []
                        h.seed_history(cf.checked_samples(prior, steps, field), start)
                    for step in range(start+1, stop+1):
                        h.capture(step, frame(step, rows))
                    plan = cf.plan_frames(response, h, stop)
                    if plan is not None:
                        cf.write_frames(folder, response, h, plan, cf.FrameFiles())
                    if rank == 0:
                        cf.write_index(folder/'frames.json', h, plan)
                    return h.sample_steps
            with ThreadPoolExecutor(len(ranks)) as pool:
                results = list(pool.map(worker, range(len(ranks))))
            self.assertTrue(all(result == results[0] for result in results))
            return folder, ranks

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for record in (True, False):
                old = stage(root/f'old-{record}', (6, 2, 1, 9), [[0], [1], [2], [3]],
                            0, 7, 3, record=record)
                new, ranks = stage(root/f'new-{record}', (4, 7, 3), [[3, 0], [], [2, 1]],
                                   7, 12, 2, source=old)
                raw = json.loads((new/'frames.json').read_text(encoding='utf-8'))
                header, steps = cf.history_index(raw, 12)
                self.assertEqual(steps, ([3, 6] if record else []) + [8, 10, 12])
                actual = cf.read_frames(new, header, 4, len(steps), None, ranks)
                checked = cf.checked_samples(actual, steps, field)
                for step, item in zip(steps, checked, strict=True):
                    for key, value in frame(step, slice(None)).items():
                        np.testing.assert_array_equal(item[key], value)
                for key in cf.CheckpointHistory.clocks:
                    wrong = [dict(actual[0], **{key: actual[1][key]}), *actual[1:]]
                    with self.assertRaisesRegex(ValueError, 'clock mismatch.*'+key):
                        cf.checked_samples(wrong, steps, field)
                with self.assertRaisesRegex(ValueError, 'count mismatch'):
                    cf.checked_samples(actual[:-1], steps, field)
                for bad in (steps[1:], steps[:-1] + [steps[-2]], steps[::-1]):
                    with self.assertRaisesRegex(ValueError, 'sample steps'):
                        cf.history_index(dict(raw, sample_steps=bad), 12)
                with closing(cf.CheckpointHistory(root, record=False)) as disabled:
                    disabled.seed_history(checked, 12)
                    disabled.capture(13, None)
                    self.assertEqual((disabled.accepted, len(disabled)), (13, 0))

    def test_sampled_schedule(self):
        from salmonpy.checkpointing import CheckpointSchedule
        if __package__:
            from .test_example_field_history import sample
        else:
            from test_example_field_history import sample
        from contextlib import closing
        domain = Domain(4)
        ranks = (3, 1, 0, 2)

        def worker(rank):
            comm = domain.endpoint(rank)
            ctx = NS(solver_comm=comm, plan=NS(point_ids=range(4)), group=NS(ranks=ranks))
            response = NS(context=ctx, _owned_rows=np.array([rank]),
                          _direct_routes=NS(drives=[(7, np.arange(1))]))
            schedule = CheckpointSchedule(interval_steps=100, comm=comm)
            with closing(cf.CheckpointHistory(root, interval_steps=100)) as history:
                def save(step):
                    folder = root/str(step)
                    plan = cf.plan_frames(response, history, step)
                    written = cf.FrameFiles()
                    cf.write_frames(folder, response, history, plan, written)
                    for name in written:
                        written.checksum(folder/name)
                    if rank == 0:
                        cf.write_index(folder/'frames.json', history, plan)
                    history.published_save(plan, written)
                for step in range(1, 251):
                    frame = None
                    if step % 100 == 0:
                        frame = dict(sample(step, [rank]), electronic_local_time=step*.25,
                                     electronic_field_clock=(step+.5)*.25)
                    history.capture(step, frame)
                    schedule._after_synchronized_step(step, save)
                self.assertEqual(history.sample_steps, [100, 200])
                self.assertEqual(history._file.seek(0, 2), 2*history.stride)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (100, 200):
                (root/str(step)).mkdir()
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))
            folder = root/'200'
            raw = json.loads((folder/'frames.json').read_text(encoding='utf-8'))
            header, steps = cf.history_index(raw, 200)
            self.assertEqual(steps, [100, 200])
            self.assertEqual(header['segment_ends'], [1, 2])
            for i, rank in enumerate(ranks[:2]):
                expected = np.array([sample(t, [row])[key] for t in steps
                                     for row in range(2*i, 2*i+2) for key in cf.CheckpointHistory.keys])
                self.assertEqual((folder/f'frames-{rank}.bin').read_bytes(), expected.astype('<f8').tobytes())
            for bad in ([100,100], [200,100], [100,201], [True,200]):
                with self.assertRaises(ValueError):
                    cf.history_index(dict(raw, sample_steps=bad), 200)

    def test_save_margin(self):
        from salmonpy.checkpointing import CheckpointSchedule
        from salmonpy.examples._field_history import checkpoint_after_step
        from salmonpy.errors import RuntimeFailure
        from io import StringIO
        domain = Domain(4)
        # Start, failed decision, retry, completion, two more save pairs.
        ticks = iter([0., 1., 30., 32.1, 40., 49.2, 51., 52.])
        def worker(rank):
            schedule = CheckpointSchedule(comm=domain.endpoint(rank), interval_steps=2)
            def fail(step):
                if rank == 2:
                    raise OSError('publication failed')
            with self.assertRaises(RuntimeFailure):
                checkpoint_after_step(schedule, 2, fail)
            self.assertIsNone(schedule.max_save_seconds)
            for step in range(2, 7):
                self.assertFalse(checkpoint_after_step(schedule, step, lambda n: None))
            if rank == 0:
                self.assertAlmostEqual(schedule.max_save_seconds, 9.2)
                self.assertAlmostEqual(schedule.last_save_seconds, 1.)
            else:
                self.assertIsNone(schedule.max_save_seconds)
        log = StringIO()
        with patch('salmonpy.checkpointing.time', NS(monotonic=lambda: next(ticks))), \
                patch('salmonpy.examples._field_history.sys', NS(stderr=log)), ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))
        lines = log.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        for line, step, margin in zip(lines, (2, 4, 6), (3, 10, 10)):
            self.assertIn(f'checkpoint step={step} ', line)
            self.assertTrue(line.endswith(f'estimated_save_margin_seconds={margin}'))

    def test_clock_only_history(self):
        from contextlib import closing
        from salmonpy.checkpointing import CheckpointSchedule
        from salmonpy.errors import RuntimeFailure
        if __package__:
            from .test_example_field_history import sample
        else:
            from test_example_field_history import sample
        domain = Domain(4)
        ticks = iter([0., 1., 2., 3., 3., 3.5, 4., 5., 6., 6.5, 7., 7.5])

        def worker(rank):
            comm = domain.endpoint(rank)
            schedule = CheckpointSchedule(comm=comm, started_at=0., interval_seconds=3.,
                                          stop_after_seconds=7.)
            attempts = []
            with TemporaryDirectory() as tmp, closing(cf.CheckpointHistory(tmp, on_save=True)) as h:
                def save(step):
                    h.prepare_save(step)
                    attempts.append(step)
                    if rank == 2 and len(attempts) == 1:
                        raise OSError('synthetic publication failure')
                for step in range(1, 8):
                    frame = dict(sample(step, [rank]), electronic_local_time=step*.25,
                                 electronic_field_clock=(step+.5)*.25)
                    h.capture(step, frame)
                    if step == 3:
                        with self.assertRaisesRegex(RuntimeFailure, 'publication failure'):
                            schedule._after_synchronized_step(step, save)
                    stopped = schedule._after_synchronized_step(step, save)
                    self.assertEqual(stopped, step == 7)
                    self.assertEqual(h._file.seek(0, 2), len(set(attempts))*getattr(h, 'stride', 0))
                self.assertEqual(attempts, [3, 3, 6, 7])
                self.assertEqual(h.sample_steps, [3, 6, 7])
                for i, step in enumerate(h.sample_steps):
                    for key in h.keys:
                        np.testing.assert_array_equal(h[i][key], sample(step, [rank])[key])

        with patch('salmonpy.checkpointing.time', NS(monotonic=lambda: next(ticks))), ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))

    def test_sampled_elapsed(self):
        from salmonpy.checkpointing import CheckpointSchedule
        if __package__:
            from .test_example_field_history import sample
        else:
            from test_example_field_history import sample
        from contextlib import closing
        clock = NS(monotonic=lambda: now)
        now = 17.
        with patch('salmonpy.checkpointing.time', clock), TemporaryDirectory() as tmp:
            schedule = CheckpointSchedule(started_at=10., interval_steps=4, interval_seconds=8.)
            path = Path(tmp)/'index'
            saved = []
            with closing(cf.CheckpointHistory(tmp, interval_steps=4)) as h:
                def save(step):
                    cf.write_index(path, h, None)
                    raw = json.loads(path.read_text(encoding='utf-8'))
                    saved.append((step, cf.history_index(raw, step)[1]))
                for step in range(1, 10):
                    now = 16. + step
                    h.capture(step, dict(sample(step, slice(None)), electronic_local_time=step*.25,
                                         electronic_field_clock=(step+.5)*.25))
                    schedule._after_synchronized_step(step, save)
                self.assertEqual(saved, [(2, []), (6, [4])])
                self.assertEqual(h.sample_steps, [4, 8])

    def test_early_schedule(self):
        from salmonpy.checkpointing import CheckpointSchedule
        domain = Domain(4)
        def worker(rank):
            schedule = CheckpointSchedule(started_at=10. if rank == 0 else 200.,
                                          interval_steps=100, stop_after_seconds=30.,
                                          comm=domain.endpoint(rank))
            with TemporaryDirectory() as tmp:
                h = cf.CheckpointHistory(tmp, interval_steps=100)
                try:
                    h.capture(1, None)
                    path = Path(tmp)/'frames.json'
                    self.assertTrue(schedule._after_synchronized_step(1, lambda step: cf.write_index(path, h, None)))
                    self.assertEqual(cf.history_index(json.loads(path.read_text(encoding='utf-8')), 1), ([], []))
                    self.assertEqual(h._file.tell(), 0)
                finally:
                    h.close()
        with patch('salmonpy.checkpointing.time', NS(monotonic=lambda: 45.)), ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))

    def test_save_every_hundred_steps(self):
        self._scheduled_append(1100, 100)

    def _scheduled_append(self, start, interval):
        from salmonpy.checkpointing import CheckpointSchedule
        # At 1,218 points the real 64 MiB target crosses 2 -> 3 writers on
        # exactly the same step as the 128 -> 129 case at 77,952 points.
        # Wake sparse senders on progress while the writers perform real file I/O.
        domain = Domain(4, notify_sparse=True)
        ranks = (3, 1, 0, 2)
        points = 1218
        self.assertEqual(cf._fresh_writer_count(points, 4, 1147, 4), 2)
        self.assertEqual(cf._fresh_writer_count(points, 4, 1148, 4), 3)

        class Synthetic(cf.CheckpointHistory):
            def __init__(self, rows):
                self.rows, self.count = len(rows), start
                self._regular, self.published = {}, None
                self.reads = []
                self.values = np.repeat(rows[:, None], 3, axis=1).astype('<f8')

            def __getitem__(self, index):
                self.reads.append(index)
                if not self.count-interval <= index < self.count:
                    raise AssertionError('old frame requested')
                return dict.fromkeys(self.keys, self.values + index)

        def worker(rank):
            rows = np.arange(rank, points, 4, dtype=np.intp)
            ctx = NS(solver_comm=domain.endpoint(rank), plan=NS(point_ids=range(points)), group=NS(ranks=ranks))
            response = NS(context=ctx, _owned_rows=rows, _direct_routes=NS(drives=[(7, np.arange(len(rows)))]))
            history = Synthetic(rows)
            prior = cf.plan_frames(response, history, start)
            evidence = cf.FrameFiles()
            name = f'frames-{ranks[rank]}.bin'
            prefix = 609*start*96
            if rank < 2:
                # Synthetic zero prefix, with the normal publication evidence.
                with (old/name).open('wb') as stream:
                    stream.truncate(prefix)
                evidence.seed(old/name, None)
                evidence.checksum(old/name)
            history.published_save(prior, evidence)
            import hashlib
            from contextlib import closing
            from salmonpy._coupled_checkpoint import _hash_batches
            schedule = CheckpointSchedule(interval_steps=interval, initial_step=start, comm=ctx.solver_comm)
            saves = []

            def save(stop):
                saves.append(stop)
                folder = new if stop == start+interval else last
                plan = cf.plan_frames(response, history, stop)
                self.assertEqual(plan[0]['writers'], [3, 1])
                written = cf.FrameFiles()
                cf.write_frames(folder, response, history, plan, written)
                self.assertEqual(history.reads, list(range(start, stop)))
                self.assertEqual(plan[0]['segment_ends'], list(range(start, stop+1, interval)))
                self.assertEqual(plan[0]['schema'], cf._PARTITIONED)
                self.assertEqual(plan[0]['part_bytes'], 64 << 20)
                if rank >= 2:
                    self.assertFalse(written)
                else:
                    self.assertEqual(written, [name, f'frames-{ranks[rank]}-part-1.bin'])
                    self.assertEqual((old/name).stat().st_size, prefix)
                    total = stop*609*96
                    self.assertEqual((folder/name).stat().st_size, cf._TARGET)
                    self.assertEqual((folder/written[1]).stat().st_size, total-cf._TARGET)
                    for error, batch, _ in _hash_batches(folder, written, ranks[rank]):
                        self.assertIsNone(error)
                        self.assertEqual(len(batch), 2)
                        for filename, digest in batch:
                            check = hashlib.sha256()
                            with (folder/filename).open('rb') as stream:
                                for block in iter(lambda: stream.read(1 << 20), b''):
                                    check.update(block)
                            self.assertEqual(digest, check.digest())
                    previous = total-609*interval*96
                    for index, filename in enumerate(written):
                        part = written.parts[folder/filename]
                        size = max(0, min(cf._TARGET, previous-index*cf._TARGET))
                        self.assertEqual(part.reused_bytes, size if cf._REUSE_CLONE_HASH else 0)
                    with closing(cf._PartStream(folder/name, total)) as stream:
                        stream.seek(prefix)
                        suffix = stream.read(total-prefix)
                    ids = np.arange(609*rank, 609*(rank+1))[:, None]
                    expected = b''.join(np.repeat(ids+np.arange(t, t+interval), 12).astype('<f8').tobytes()
                                        for t in range(start, stop, interval))
                    self.assertEqual(suffix, expected)
                history.published_save(plan, written)

            for step in range(start+1, start+2*interval+1):
                history.count = step
                schedule._after_synchronized_step(step, save)
                if (step-start) % interval:
                    self.assertEqual(saves, [start+interval] if step > start+interval else [])
            self.assertEqual(saves, [start+interval, start+2*interval])

        with TemporaryDirectory() as tmp, patch.object(cf, '_copy_private', independent_clone):
            old, new = Path(tmp)/'old', Path(tmp)/'new'
            last = Path(tmp)/'last'
            last.mkdir()
            old.mkdir()
            new.mkdir()
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))
            self.assertTrue(all(q.empty() for q in domain.mail.values()))
            self.assertTrue(all(q.empty() for q in domain.links.values()))

    def test_part_inventory_and_size(self):
        from salmonpy._checkpoint_inventory import _entries
        from salmonpy._coupled_checkpoint import _hash_batches
        def entry(name):
            line = ',' + json.dumps({'rank-7.json': '0'*64, name: 'a'*64})[1:-1] + '\n'
            return _entries(line.encode(), 7)
        self.assertEqual(len(entry('frames-7-part-1.bin')), 2)
        for name in ('frames-8-part-1.bin', 'frames-7-part-0.bin', 'frames-7-part-01.bin'):
            with self.assertRaises(ValueError):
                entry(name)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            written = cf.FrameFiles()
            stream = cf._PartStream(root/'frames-7.bin', cf._PART_BYTES+8, written)
            stream.seek(cf._PART_BYTES-8)
            stream.write(np.array([1., 2.]))
            stream.close()
            (root/written[1]).write_bytes(b'')
            error, _, _ = next(_hash_batches(root, written, 7))
            self.assertIn('invalid checkpoint frame part length', error)
            with self.assertRaisesRegex(ValueError, 'extent'):
                cf._PartStream(root/written[0], cf._PART_BYTES+8)

    def test_missing_prefix_reselects_writers(self):
        # Exercise a 2 -> 3 writer fallback with small records. The companion
        # boundary test uses the actual target and real prefix file sizes.
        domain = Domain(4)
        ranks = (3, 1, 0, 2)
        from contextlib import closing
        if __package__:
            from .test_example_field_history import sample
        else:
            from test_example_field_history import sample

        def worker(rank):
            rows = np.array([rank])
            ctx = NS(solver_comm=domain.endpoint(rank), plan=NS(point_ids=range(4)), group=NS(ranks=ranks))
            response = NS(context=ctx, _owned_rows=rows, _direct_routes=NS(drives=[(7, np.array([0]))]))
            with closing(cf.CheckpointHistory(root)) as history:
                for step in range(1, 5):
                    history.append(dict(sample(step, rows), electronic_local_time=step*.25,
                                        electronic_field_clock=(step+.5)*.25))
                    if step < 3:
                        continue
                    plan = cf.plan_frames(response, history, step)
                    self.assertEqual(plan[0]['writers'], [3, 1])
                    self.assertEqual('segment_ends' in plan[0], step == 4)
                    written = cf.FrameFiles()
                    cf.write_frames(root/str(step), response, history, plan, written)
                    if step == 3:
                        if rank == 0:
                            written.checksum(root/'3'/written[0])
                        # Rank one alone lacks evidence.
                        history.published_save(plan, written)
                    else:
                        self.assertEqual(plan[0]['writers'], [3, 1, 0])
                        self.assertNotIn('segment_ends', plan[0])
                        self.assertEqual(len(written), int(rank < 3))
                        if written:
                            start, end = cf._range(rank, 4, 3)
                            expected = np.stack([np.stack([sample(t, np.arange(start, end))[key]
                                                          for key in history.keys], axis=1)
                                                 for t in range(1, 5)], axis=1)
                            self.assertEqual((root/'4'/written[0]).read_bytes(), expected.astype('<f8').tobytes())

        with TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
            root = Path(tmp)
            (root/'3').mkdir()
            (root/'4').mkdir()
            with patch.object(cf, '_fresh_writer_count', side_effect=lambda n, size, t, cols: t-1):
                list(pool.map(worker, range(4)))

    def test_spooled_history_multiple_saves(self):
        with patch.object(cf, '_copy_private', independent_clone):
            self._multiple_saves(clone=True)

    def test_offloaded_history_multiple_saves(self):
        transfers = []
        def transfer(src, dst, size, start, dest):
            data = _offset_io(src, start, os.read, min(size, 8192))
            copied = _offset_io(dst, dest, os.write, data)
            transfers.append(copied)
            return copied

        with patch.object(cf, '_COPY_PLATFORM', 'portable'), \
             patch.object(os, 'copy_file_range', transfer, create=True), \
             patch.object(cf.shutil, 'copyfileobj', side_effect=AssertionError('unexpected copy loop')):
            self._multiple_saves(clone=False)
        self.assertEqual(sum(transfers), (3+259)*4*4*24)

    def _multiple_saves(self, *, clone):
        import weakref
        from contextlib import closing
        if __package__:
            from .test_example_field_history import sample
        else:
            from test_example_field_history import sample
        from salmonpy._coupled_checkpoint import _hash_batches
        domain = Domain(4)
        stops = (3, 259, 260, 261)
        hashed = {}
        original = cf._hash_extent
        def tracked(stream, digest, remaining):
            before = stream.tell()
            original(stream, digest, remaining)
            hashed.setdefault(Path(stream.name), []).append(stream.tell() - before)
        class Tracked(cf.CheckpointHistory):
            def __getitem__(self, index):
                self.reads.append(index)
                return super().__getitem__(index)
        ranks = (3, 1, 0, 2)
        owners = ([], [2, 1], [3, 0], [1])

        def frame(n, rows):
            return dict(sample(n, rows), electronic_local_time=n*.25,
                        electronic_field_clock=(n+.5)*.25)

        def worker(rank):
            rows = np.array(owners[rank], dtype=np.intp)
            comm = domain.endpoint(rank)
            ctx = NS(solver_comm=comm, plan=NS(point_ids=tuple(range(4))), group=NS(ranks=ranks))
            primary = np.arange(0 if rank == 3 else len(rows))
            response = NS(context=ctx, _owned_rows=rows, _direct_routes=NS(drives=[(7, primary)]))
            with closing(Tracked(root)) as history:
                for stop in stops:
                    begin = len(history)
                    history.reads = []
                    if stop == 261 and rank == 0:
                        # One unavailable writer forces all owners to resend.
                        history.published = (*history.published[:2], None)
                    for n in range(len(history)+1, stop+1):
                        item = frame(n, rows)
                        ref = weakref.ref(item['J_charge'])
                        history.append(item)
                        item['J_charge'].fill(999)
                        del item
                        self.assertIsNone(ref())
                    plan = cf.plan_frames(response, history, stop)
                    self.assertEqual(plan[0]['schema'], cf._COMPACT)
                    written = cf.FrameFiles()
                    cf.write_frames(root/str(stop), response, history, plan, written)
                    self.assertEqual(history.reads, list(range(0 if stop == 261 else begin, stop)))
                    for error, batch, _ in _hash_batches(root/str(stop), written, ranks[rank]):
                        self.assertIsNone(error)
                        for name, digest in batch:
                            import hashlib
                            self.assertEqual(digest, hashlib.sha256((root/str(stop)/name).read_bytes()).digest())
                    if rank == 0:
                        cf.write_index(root/str(stop)/'frames.json', history, plan)
                    domain.sync.wait()
                    history.published_save(plan, written)
            self.assertTrue(history._file.closed)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in stops:
                (root/str(n)).mkdir()
            with patch.object(cf, '_hash_extent', tracked), \
                    ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))
            for stop in stops:
                folder = root/str(stop)
                header = json.loads((folder/'frames.json').read_text(encoding='utf-8'))
                delta = {259: 256, 260: 1}.get(stop, stop)
                spans = [delta] if clone or delta == stop else [stop-delta, delta]
                for writer in header['writers']:
                    path = folder/f'frames-{writer}.bin'
                    expected = spans
                    if os.name == 'nt':
                        expected = [stop-delta, delta] if delta < stop else [stop]
                        with path.open('rb') as stream:
                            if cf.os.fstat(stream.fileno()).st_ino != path.stat().st_ino:
                                expected += [stop]
                    self.assertEqual(hashed[path], [n*2*4*24 for n in expected])
                if stop in (259, 260):
                    self.assertEqual(header['segment_ends'], [n for n in stops if n <= stop])
                    with self.assertRaisesRegex(ValueError, 'segments'):
                        cf.read_frames(folder, dict(header, segment_ends=[stop, stop]), 4, stop, None, ranks)
                else:
                    self.assertNotIn('segment_ends', header)
                actual = cf.read_frames(folder, header, 4, stop, None, ranks)
                for n, item in enumerate(actual, 1):
                    expected = frame(n, np.arange(4))
                    for key, value in expected.items():
                        if isinstance(value, np.ndarray):
                            self.assertEqual(item[key].tobytes(), value.tobytes())
                        else:
                            self.assertEqual(item[key], value)


    def test_scratch_only_for_checkpoint_participants(self):
        for field, rows, leader, expected in (
                (None, None, True, False), (NS(), None, True, True),
                (NS(), None, False, False), (NS(), np.array([], dtype=int), False, True),
                (NS(), np.array([2]), False, True)):
            driver = NS(field=field, current_rows=rows, response=NS(context=NS(is_leader=leader)))
            self.assertEqual(cf.needs_history(driver), expected)

    def test_portable_copy_is_independent(self):
        with TemporaryDirectory() as tmp:
            source, dest = Path(tmp)/'source', Path(tmp)/'dest'
            source.write_bytes(b'first')
            with patch.object(cf, '_COPY_PLATFORM', 'portable'):
                cf._copy_private(source, dest)
            self.assertEqual(dest.read_bytes(), b'first')
            dest.write_bytes(b'second')
            self.assertEqual(source.read_bytes(), b'first')

    def test_windows_descriptor_identity_requires_independent_byte_check(self):
        import hashlib
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'history'
            other = Path(tmp) / 'different'
            path.write_bytes(b'abcdef')
            other.write_bytes(b'abcdeg')
            stamp = cf._frame_stamp(path)
            with path.open('rb') as stream:
                different_id = cf.os.fstat(stream.fileno()).st_ino + 1
            windows_path = (stamp[0], different_id, *stamp[2:])
            written = cf.FrameFiles()
            written.seed(path, None)
            written.suffix = b'ef'
            with patch.object(cf, '_frame_stamp', return_value=windows_path):
                with patch.object(cf, '_WINDOWS', False):
                    with self.assertRaisesRegex(ValueError, 'before hashing'):
                        written.checksum(path)
                with patch.object(cf, '_WINDOWS', True):
                    self.assertEqual(written.checksum(path), hashlib.sha256(b'abcdef').hexdigest())
                    self.assertEqual(written.reused_bytes, 0)
                    first, second = path.open('rb'), other.open('rb')
                    # Simulate a content change invisible to both metadata checks.
                    info = cf.os.fstat(first.fileno())
                    with first, second, patch.object(Path, 'open', side_effect=[first, second]), \
                            patch.object(cf.os, 'fstat', return_value=info):
                        with self.assertRaisesRegex(ValueError, 'path verification'):
                            written.checksum(path)
                    self.assertIsNone(written.verified)
                    with patch.object(cf, '_frame_stamp', return_value=(*stamp[:2], 7, *stamp[3:])):
                        with self.assertRaisesRegex(ValueError, 'before hashing'):
                            written.checksum(path)

    def test_windows_creation_and_change_clocks(self):
        import hashlib
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'history'
            path.write_bytes(b'abcdef')
            stamp = cf._frame_stamp(path)
            written = cf.FrameFiles()
            written.seed(path, None)
            def info(change, birth=stamp[4]):
                return NS(st_dev=stamp[0], st_ino=stamp[1], st_size=stamp[2], st_mtime_ns=stamp[3],
                          st_ctime_ns=change, st_birthtime_ns=birth, st_mode=path.stat().st_mode)
            before = info(stamp[4]+1)
            with patch.object(cf, 'sys', NS(platform='win32')), patch.object(cf, '_WINDOWS', True), \
                    patch.object(cf, '_COPY_PLATFORM', 'portable'):
                with patch.object(cf.os, 'fstat', side_effect=[before, before]):
                    self.assertEqual(written.checksum(path), hashlib.sha256(b'abcdef').hexdigest())
                with patch.object(cf.os, 'fstat', side_effect=[before, info(stamp[4]+2)]):
                    with self.assertRaisesRegex(ValueError, 'while hashing'):
                        written.checksum(path)
                    self.assertIsNone(written.verified)
                with patch.object(cf.os, 'fstat', return_value=info(stamp[4], stamp[4]+3)):
                    with self.assertRaisesRegex(ValueError, 'before hashing'):
                        written.checksum(path)

    def test_windows_metadata_drift_rejected_before_hashing(self):
        with TemporaryDirectory() as tmp, patch.object(cf, '_WINDOWS', True):
            path = Path(tmp) / 'history'
            path.write_bytes(b'abcdef')
            with path.open('rb') as stream:
                descriptor = cf._descriptor_path_stamp(cf.os.fstat(stream.fileno()))
            written = cf.FrameFiles()
            written.seed(path, None)
            for index, field in ((0, 'device'), (2, 'size'), (3, 'mtime_ns'), (4, 'ctime_ns')):
                for change_inode in (False, True):
                    stamp = list(descriptor)
                    stamp[index] += 1
                    stamp[1] += int(change_inode)
                    with self.subTest(field=field, change_inode=change_inode), \
                            patch.object(cf, '_frame_stamp', return_value=tuple(stamp)), \
                            patch.object(cf, '_hash_extent', side_effect=AssertionError('unexpected read')):
                        with self.assertRaisesRegex(ValueError, 'before hashing'):
                            written.checksum(path)
                        self.assertIsNone(written.verified)
                        self.assertEqual(written.reused_bytes, 0)

    def test_clone_io_failure_stops_before_copy(self):
        import ctypes
        import sys
        fcntl = NS(ioctl=None)
        with TemporaryDirectory() as tmp, patch.object(cf, '_copy_history_bytes') as copy:
            source = Path(tmp)/'source'
            source.write_bytes(b'history')
            with patch.object(cf, '_COPY_PLATFORM', 'darwin'), \
                 patch.object(ctypes, 'CDLL', return_value=NS(clonefile=lambda *args: -1)), \
                 patch.object(ctypes, 'get_errno', return_value=errno.EIO):
                with self.assertRaises(OSError) as failure:
                    cf._copy_private(source, Path(tmp)/'apple')
                self.assertEqual(failure.exception.errno, errno.EIO)
            with patch.dict(sys.modules, fcntl=fcntl), patch.object(cf, '_COPY_PLATFORM', 'linux'), \
                 patch.object(fcntl, 'FICLONE', 1, create=True), \
                 patch.object(fcntl, 'ioctl', side_effect=OSError(errno.EIO, 'clone failed')):
                with self.assertRaises(OSError) as failure:
                    cf._copy_private(source, Path(tmp)/'linux')
                self.assertEqual(failure.exception.errno, errno.EIO)
            copy.assert_not_called()

    def test_range_copy_fallback_and_failure(self):
        with TemporaryDirectory() as tmp, patch.object(cf, '_COPY_PLATFORM', 'portable'):
            source = Path(tmp)/'source'
            source.write_bytes(b'0123456789')
            for reason in (0, errno.EXDEV, errno.ENOSYS, errno.EOPNOTSUPP, errno.EIO):
                def transfer(src, dst, size, start, dest):
                    if not start:
                        return _offset_io(dst, dest, os.write, _offset_io(src, start, os.read, 3))
                    if reason:
                        raise OSError(reason, 'range copy failure')
                    return 0
                with self.subTest(reason=reason), patch.object(os, 'copy_file_range', transfer, create=True):
                    target = Path(tmp)/str(reason)
                    if reason == errno.EIO:
                        with self.assertRaises(OSError):
                            cf._copy_private(source, target)
                    else:
                        self.assertFalse(cf._copy_private(source, target))
                        self.assertEqual(target.read_bytes(), source.read_bytes())
                        self.assertFalse(target.samefile(source))

    def test_offload_rejects_corrupt_destination(self):
        def corrupt(src, dst, size, start, dest):
            return _offset_io(dst, dest, os.write, b'!'*size)
        with TemporaryDirectory() as tmp, patch.object(cf, '_COPY_PLATFORM', 'portable'), \
             patch.object(os, 'copy_file_range', corrupt, create=True):
            source, target = Path(tmp)/'old', Path(tmp)/'new'
            prior = cf.FrameFiles()
            prior.seed(source, None)
            source.write_bytes(b'published')
            prior.checksum(source)
            attempt = cf.FrameFiles()
            attempt.seed(target, prior.verified)
            with target.open('ab') as stream:
                attempt.begin_append(stream)
                stream.write(b'new')
                attempt.finish_append(stream)
            with self.assertRaisesRegex(ValueError, 'prefix checksum mismatch'):
                attempt.checksum(target)
            self.assertIsNone(attempt.verified)

    def test_binary_clone_rechecks_pre_append_damage(self):
        with TemporaryDirectory() as tmp:
            source, target = Path(tmp)/'source', Path(tmp)/'next'
            prior = cf.FrameFiles()
            prior.seed(source, None)
            source.write_bytes(b'published')
            prior.checksum(source)
            attempt = cf.FrameFiles()
            with patch.object(cf, '_copy_private', independent_clone):
                attempt.seed(target, prior.verified)
            # A replacement after cloning must not inherit the digest state.
            other = Path(tmp)/'replacement'
            other.write_bytes(b'Published')
            other.replace(target)
            with target.open('ab') as stream:
                attempt.begin_append(stream)
                stream.write(b'new')
                attempt.finish_append(stream)
            with self.assertRaisesRegex(ValueError, 'prefix checksum mismatch'):
                attempt.checksum(target)
            self.assertEqual(attempt.reused_bytes, 0)
            self.assertIsNone(attempt.verified)

    def test_windows_same_stamp_source_damage(self):
        # Windows path ctime may be the creation time. Model a same-size
        # rewrite within one mtime tick even on hosts with finer clocks.
        with TemporaryDirectory() as tmp, patch.object(cf, '_WINDOWS', True):
            source, target = Path(tmp)/'source', Path(tmp)/'target'
            prior = cf.FrameFiles()
            prior.seed(source, None)
            source.write_bytes(b'published')
            prior.checksum(source)
            source.write_bytes(b'Published')
            stamp = cf._frame_stamp

            def coarse(path):
                return prior.verified.stamp if path == source else stamp(path)

            attempt = cf.FrameFiles()
            with patch.object(cf, '_copy_private', independent_clone), patch.object(cf, '_frame_stamp', coarse):
                attempt.seed(target, prior.verified)
            with target.open('ab') as stream:
                attempt.begin_append(stream)
                stream.write(b'new')
                attempt.finish_append(stream)
            with self.assertRaisesRegex(ValueError, 'prefix checksum mismatch'):
                attempt.checksum(target)
            self.assertIsNone(attempt.verified)
            self.assertEqual(attempt.reused_bytes, 0)

    def test_hash_reuse_guards(self):
        import hashlib
        from contextlib import closing
        if __package__:
            from .test_example_field_history import sample
        else:
            from test_example_field_history import sample
        with TemporaryDirectory() as tmp, closing(cf.CheckpointHistory(tmp)) as history:
            def save(name):
                written = cf.FrameFiles()
                path = Path(tmp)/name
                cf.write_index(path, history, None, written)
                return written, path

            def verify(written, path, reused):
                self.assertEqual(written.checksum(path), hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(written.reused_bytes, reused if cf._REUSE_CLONE_HASH else 0)

            history.append(dict(sample(1, np.arange(4)), electronic_local_time=1*.25, electronic_field_clock=1*.25))
            first, source = save('one')
            verify(first, source, 0)
            history.published_save(None, first)
            history.append(dict(sample(2, np.arange(4)), electronic_local_time=2*.25, electronic_field_clock=2*.25))
            with patch.object(cf, '_COPY_PLATFORM', 'portable'):
                verify(*save('portable'), 0)
            with patch.object(cf, '_copy_private', independent_clone):
                verify(*save('clone'), source.stat().st_size - 2)
                changed, dest = save('replaced')
                replacement = Path(tmp)/'other'
                replacement.write_bytes(b'!' + dest.read_bytes()[1:])
                replacement.replace(dest)
                with self.assertRaisesRegex(ValueError, 'prefix checksum mismatch'):
                    changed.checksum(dest)
                self.assertIsNone(changed.verified)
                self.assertEqual(history.published[0], 1)
                with source.open('r+b') as stream:
                    stream.write(b'!')
                real_stamp = cf._frame_stamp
                # Force a same-tick rewrite even on a fine-grained filesystem.
                with patch.object(cf, '_REUSE_CLONE_HASH', False), patch.object(
                        cf, '_frame_stamp', side_effect=lambda p: first.verified.stamp if p == source else real_stamp(p)):
                    bad, dest = save('source-changed')
                with self.assertRaisesRegex(ValueError, 'prefix checksum mismatch'):
                    bad.checksum(dest)
                self.assertEqual(bad.reused_bytes, 0)

    def test_dense_prefix_independent_and_failure_not_promoted(self):
        from contextlib import closing
        if __package__:
            from .test_example_field_history import sample
        else:
            from test_example_field_history import sample
        from salmonpy._coupled_checkpoint import _hash_batches
        with TemporaryDirectory() as tmp, closing(cf.CheckpointHistory(tmp)) as history:
            root = Path(tmp)
            for n in (1, 2, 3):
                history.append(dict(sample(n, np.arange(4)), electronic_local_time=n*.25,
                                    electronic_field_clock=n*.25))
                path = root / str(n)
                written = cf.FrameFiles()
                cf.write_index(path, history, None, written)
                written.append(path.name)
                if n == 2:
                    self.assertFalse(path.samefile(root/'1'))
                    with path.open('r+b') as stream:
                        stream.write(b'!')
                    error, _, _ = next(_hash_batches(root, written, 0))
                    self.assertIn('prefix checksum mismatch', error)
                    self.assertEqual(history.published[0], 1)
                    continue
                self.assertIsNone(next(_hash_batches(root, written, 0))[0])
                history.published_save(None, written)
                reference = root / ('ref%d' % n)
                cf.write_index(reference, history, None)
                self.assertEqual(path.read_bytes(), reference.read_bytes())
            self.assertEqual(len(json.loads((root/'1').read_bytes())), 1)

    def test_dense_spool_and_damage(self):
        from contextlib import closing
        if __package__:
            from .test_example_field_history import sample
        else:
            from test_example_field_history import sample
        with TemporaryDirectory() as tmp, closing(cf.CheckpointHistory(tmp)) as history:
            frames = [dict(sample(i, np.arange(4)), electronic_local_time=i*.25,
                           electronic_field_clock=i*.25) for i in range(4)]
            for item in frames:
                history.append(item)
            root = Path(tmp)
            cf.write_index(root/'dense', history, None)
            cf.write_index(root/'reference', frames, None)
            self.assertEqual(json.loads((root/'dense').read_bytes()), json.loads((root/'reference').read_bytes()))
            self.assertIsNone(history._regular)
            self.assertEqual([m['field_time'] for m in history.metadata()], [0., .25, .5, .75])
            history._file.seek(0)
            history._file.write(b'x')
            with self.assertRaisesRegex(ValueError, 'damaged'):
                history[0]

    def test_header_failure_reaches_all(self):
        with TemporaryDirectory() as tmp:
            domain = Domain(4)
            def worker(rank):
                with self.assertRaisesRegex(ValueError, 'frames.json'):
                    cf.frame_header(Path(tmp), domain.endpoint(rank))
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))

    def test_drain_after_errors(self):
        for fault in ('writer', 'missing', 'duplicate', 'clock', 'nan'):
            with self.subTest(fault=fault), TemporaryDirectory() as tmp:
                self.simulate(Path(tmp), fault)

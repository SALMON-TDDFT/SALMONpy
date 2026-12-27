"""Bounded field output intervals and file-backed arrays for example exports."""
import hashlib
import json
import secrets
import stat
from contextlib import ExitStack
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from salmonpy._direct_response import _FRAME_ARRAYS
from salmonpy.errors import InputError


def checkpoint_schedule(args, comm, started_at, *, replay=False):
    """Agree at startup even when disabled, so peers cannot diverge on save."""
    from salmonpy.checkpointing import CheckpointSchedule
    interval = args.checkpoint_interval_steps
    timed = args.checkpoint_interval_seconds is not None or args.stop_after_seconds is not None
    if (getattr(args, 'quarter_checkpoint', False) and interval is None and not timed and not replay
            and args.save_at is None and getattr(args, 'direct_save_at', None) is None):
        interval = max(1, args.steps // 4)
    reader = None
    saving = timed or interval is not None or args.save_at is not None or getattr(args, 'direct_save_at', None) is not None
    if saving and getattr(args, 'job_script', None):
        from functools import partial
        from salmonpy.examples.checkpoint_preflight import pjm_limit
        reader = partial(pjm_limit, args.job_script)
    return CheckpointSchedule(started_at=started_at, interval_steps=interval,
                              job_limit_reader=reader,
                              checkpoint_save_seconds=getattr(args, 'checkpoint_save_seconds', 0.) if saving else 0.,
                              interval_seconds=args.checkpoint_interval_seconds,
                              stop_after_seconds=args.stop_after_seconds, comm=comm,
                              clock_check_steps=getattr(args, 'checkpoint_clock_steps', 1),
                              final_step=getattr(args, 'direct_save_at', None) or args.save_at or args.steps,
                              job_limit_seconds=getattr(args, 'job_limit_seconds', None) if saving else None,
                              checkpoint_margin_seconds=getattr(args, 'checkpoint_margin_seconds', None) if saving else None,
                              final_save=args.save_at is not None or getattr(args, 'direct_save_at', None) is not None,
                              repartition=getattr(args, 'checkpoint_repartition', False),
                              record_history=not args.no_checkpoint_history)


def periodic_checkpoint(schedule):
    return any(value is not None for value in (
        schedule.interval_steps, schedule.interval_seconds, schedule.stop_after_seconds))


def checkpoint_advice(comm, plan, *, enabled):
    """Rank-zero reference scenario for one direct save, without probing storage."""
    if not enabled or comm.rank != 0:
        return
    from salmonpy.distributed import _plan_groups, _rank_ids, _point_ids
    from salmonpy._checkpoint_inventory import RANK_WIDTH
    from salmonpy._coupled_checkpoint import _FIELD_SAVE_WIDTH

    fields = members = groups = 0
    for group in _plan_groups(plan):
        ranks = len(_rank_ids(group))
        if group.role == 'field':
            fields += ranks
        else:
            groups += 1
            members += ranks * len(_point_ids(group))
    # Equal-size reference records, before adaptive splitting and headers.
    body = (members + fields * 8) * (1 << 20) + comm.size * 4096
    packs = groups + math.ceil(fields / _FIELD_SAVE_WIDTH) + math.ceil(comm.size / RANK_WIDTH)
    advice = 'WARNING: consider disabling checkpoints. ' if comm.size >= 12000 else ''
    print(f'{advice}Direct checkpoint scenario per save ({comm.size} ranks, '
          f'~{math.ceil(comm.size / 4)} nodes at 4 ranks/node): '
          f'write ~{body/1e9:.3f} GB, verification ~{2*body/1e9:.3f} GB, '
          f'~{packs} pack inodes/generation before splitting. '
          'Assumes 1 MiB/material point/rank, 8 MiB/field rank, 4 KiB/rank JSON. '
          'Excludes history, manifests and temporary files. Actual sizes may differ.',
          file=sys.stderr)


@dataclass(frozen=True)
class _VerifiedGeneration:
    """Evidence issued by the writer after checking a standalone scheduled save."""

    run: str
    step: int
    directory_id: tuple
    manifest_sha256: bytes
    files: tuple = ()
    next_ranges: dict | None = None
    cut_history: dict | None = None
    field_pack_bytes: int = 0
    prior_field_widths: tuple = ()
    field_samples: dict | None = None


class _LatestCheckpoint:
    """Root-only policy model. No directory discovery, removal, or storage callbacks."""

    def __init__(self, run):
        if type(run) is not str or not run.strip():
            raise ValueError('missing checkpoint run identity')
        self.run = run
        self.latest = None
        self.retirement = None

    def after_step(self, schedule, step, save):
        self.retirement = None
        candidate = None

        def checked_save(accepted):
            nonlocal candidate
            receipt = save(accepted)
            # A rejected receipt participates in the existing save failure vote.
            if (type(receipt) is not _VerifiedGeneration or receipt.run != self.run
                    or type(receipt.step) is not int or receipt.step != accepted
                    or type(receipt.directory_id) is not tuple or len(receipt.directory_id) != 2
                    or any(type(v) is not int or v < 0 for v in receipt.directory_id)
                    or type(receipt.manifest_sha256) is not bytes or len(receipt.manifest_sha256) != 32):
                raise ValueError('invalid checkpoint publication receipt')
            if self.latest is not None and (accepted <= self.latest.step
                                             or receipt.directory_id == self.latest.directory_id):
                raise ValueError('checkpoint generation did not advance independently')
            candidate = receipt

        stop = schedule._after_synchronized_step(step, checked_save)
        # A remote failure raises above, even when this writer already published.
        if candidate is not None:
            self.retirement, self.latest = self.latest, candidate
        return stop


def _identity(info):
    return info.st_dev, info.st_ino


def _member_stamp(directory, name, *, links=1):
    info = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != links:
        raise ValueError('unsafe checkpoint member: ' + name)
    return (*_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _publication_members(fd, index, captured, *, writer=None):
    """Bind distributed observations to the published inventory by exact name."""
    from salmonpy._coupled_checkpoint import _STAMP
    manifest = _member_stamp(fd, 'complete.json')
    yield 'complete.json', manifest
    names = tuple(captured) if index is None else (name for name, _ in index.items())
    for name in names:
        if captured is None:
            stamp = _member_stamp(fd, name)
        else:
            raw = captured.pop(name, None)
            if raw is None:
                raise ValueError('missing checkpoint member stamp: ' + name)
            stamp = _STAMP.unpack(raw) if isinstance(raw, bytes) else raw
            # Mount device numbers can differ across compute nodes.
            if stamp[0] != manifest[0]:
                local = _member_stamp(fd, name)
                if local[1:] != stamp[1:]:
                    raise ValueError('checkpoint member changed: ' + name)
                stamp = local
        if writer is not None and name.startswith('field-') and name.endswith('.pack'):
            writer.field_pack_bytes += stamp[2]
        yield name, stamp
    if captured:
        raise ValueError('unexpected checkpoint member stamp')


def _open_directory(stack, name, parent=None):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    stack.callback(os.close, fd)
    return fd


def _preflight_old(fd, proof):
    """Check the namespace cheaply. No deletion is authorized by this pass."""
    if _identity(os.fstat(fd)) != proof.directory_id:
        raise ValueError('checkpoint directory replaced')
    expected = dict(proof.files)
    if _member_stamp(fd, 'complete.json') != expected['complete.json']:
        raise ValueError('checkpoint manifest replaced')
    with os.scandir(fd) as entries:
        for entry in entries:
            stamp = expected.pop(entry.name, None)
            if stamp is None:
                raise ValueError('checkpoint inventory changed')
            # Some shared mounts report a different directory-entry inode.
            # Resolve those cases without following a replacement symlink.
            if entry.inode() != stamp[1] and _member_stamp(fd, entry.name) != stamp:
                raise ValueError('checkpoint member replaced: ' + entry.name)
    if expected:
        raise ValueError('checkpoint inventory changed')


def _check_generation(fd, proof, *, verify_manifest=True, shared=()):
    if _identity(os.fstat(fd)) != proof.directory_id:
        raise ValueError('checkpoint directory replaced')
    if set(os.listdir(fd)) != {name for name, _ in proof.files}:
        raise ValueError('checkpoint inventory changed')
    for name, stamp in proof.files:
        if _member_stamp(fd, name, links=2 if name in shared else 1) != stamp:
            raise ValueError('checkpoint member changed: ' + name)
    if not verify_manifest:
        return
    digest = hashlib.sha256()
    with os.fdopen(os.open('complete.json', os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    if digest.digest() != proof.manifest_sha256:
        raise ValueError('checkpoint manifest changed')


class _ScheduledSave(_LatestCheckpoint):
    """One writer session, created only by the two exclusive-output mixed drivers."""

    def __init__(self, world, coupled, output, signature, history, *, repartition=False):
        self.repartition = repartition
        super().__init__(secrets.token_hex(16) if world.rank == 0 else 'participant')
        self.world, self.coupled = world, coupled
        self.output, self.signature, self.history = output, signature, history
        self.parent_id = None
        self.last_cleanup_error = None

    def created(self, path):
        # Called on rank zero immediately after exclusive mkdir, inside the setup vote.
        if path != self.output / self.name:
            raise ValueError('unexpected checkpoint location')
        parent = _identity(self.output.lstat())
        if self.parent_id is not None and parent != self.parent_id:
            raise ValueError('checkpoint output directory replaced')
        self.parent_id = parent
        self.created_id = _identity(path.lstat())

    def bind_history(self, path, shared):
        """Accept exactly two names for an immutable, same-run history part."""
        old = self.latest
        if old is None or old.run != self.run:
            raise ValueError('missing previous checkpoint receipt')
        prior = dict(old.files)
        with ExitStack() as stack:
            parent = _open_directory(stack, self.output)
            src = _open_directory(stack, f'checkpoint-{old.step:08d}', parent)
            dst = _open_directory(stack, path.name, parent)
            if (_identity(os.fstat(src)) != old.directory_id or
                    _identity(os.fstat(dst)) != self.created_id):
                raise ValueError('checkpoint history directory changed')
            for name, observed in shared.items():
                stamp = _member_stamp(src, name, links=2)
                if (name not in prior or stamp[:4] != prior[name][:4]
                        or stamp[1:] != observed[1:] or _member_stamp(dst, name, links=2) != stamp):
                    raise ValueError('checkpoint history link changed: ' + name)
                self.captured[name] = stamp
            self.shared = set(shared)

    def __call__(self, step):
        self.shared = set()
        from salmonpy._coupled_checkpoint import _checkpoint, _scheduled_electronic_ranges, _field_samples
        from salmonpy._checkpoint_inventory import FileIndex, read_index, rank_indexes_present
        self.created_id = self.manifest_proof = self.captured = None
        # Candidate state only. A failed save must not advance the history.
        self.prior_field_widths = ()
        self.field_layout = None
        self.name = f'checkpoint-{step:08d}'
        path = self.output / self.name
        with ExitStack() as stack:
            self.group_owners = None
            stack.callback(setattr, self, 'group_owners', None)
            # pop() consumes entries but retains the table until the next save.
            stack.callback(setattr, self, 'captured', None)
            saved = _checkpoint(self.world, self.coupled, path, self.signature,
                                False, self.history, True, self.repartition, stack, scheduled=self if os.name == 'posix' else None)
            if self.world.rank != 0 or os.name != 'posix':
                return
            if saved != step or self.created_id is None or _identity(path.lstat()) != self.created_id:
                raise ValueError('scheduled checkpoint generation changed')
            fd = _open_directory(stack, path)
            if self.manifest_proof is not None:
                checksum, expected = self.manifest_proof
                if self.captured is None:
                    raise ValueError('missing checkpoint extent observations')
                if ('frames.json' not in self.captured or not rank_indexes_present(
                        self.captured.__contains__, self.world.size)):
                    raise ValueError('missing scheduled checkpoint members')
                if set(os.listdir(fd)) != set(self.captured) | {'complete.json'}:
                    raise ValueError('checkpoint file inventory mismatch')
                # Snapshot keys before consuming the distributed attributes.
                index = None
            else:
                index = FileIndex(stack)
                metadata, digest = read_index(path, index, False)
                if (metadata.get('scheduled_run') != self.run or metadata.get('step') != step
                        or metadata.get('ranks') != self.world.size):
                    raise ValueError('scheduled checkpoint identity mismatch')
                checksum = bytes.fromhex(digest)
                index.check_directory(path, self.world.size, reading=True)
            # Count verified file lengths in the existing inventory pass.
            self.field_pack_bytes = 0
            files = tuple(_publication_members(fd, index, self.captured, writer=self))
            # Atomic rename can change ctime, but not identity, size or mtime.
            if self.manifest_proof is not None and files[0][1][:4] != expected:
                raise ValueError('scheduled checkpoint manifest changed')
            if _identity(os.fstat(fd)) != self.created_id:
                raise ValueError('checkpoint directory changed during publication')
            previous = self.latest.next_ranges if self.latest else {}
            # Only accepted receipts can advance the predictor. Drop groups
            # that were not measured this time, including those below budget.
            observations = {}
            ranges = _scheduled_electronic_ranges(
                self.coupled.response.context.plan, files, previous, fd, owners=self.group_owners,
                history=self.latest.cut_history if self.latest else None, observations=observations)
            return _VerifiedGeneration(self.run, step, self.created_id, checksum, files, ranges, observations,
                                       self.field_pack_bytes, self.prior_field_widths,
                                       _field_samples(self.field_layout, files, fd))

    def after_step(self, schedule, step, save):
        if os.name != 'posix':
            return schedule._after_synchronized_step(step, save)
        stop = super().after_step(schedule, step, save)
        old, self.retirement = self.retirement, None
        if old is not None:
            started = time.perf_counter()
            self.retirement_path = None
            try:
                self._retire(old, self.latest)
            except Exception as exc:
                # Other ranks have already left the success vote. Never retry a
                # partially completed retirement or turn it into another save.
                self.last_cleanup_error = f'checkpoint retirement step={old.step}: {exc}'
                if self.retirement_path is not None:
                    self.last_cleanup_error += f' (retirement path: {self.retirement_path})'
                try:
                    print(self.last_cleanup_error, file=sys.stderr, flush=True)
                except (OSError, ValueError):
                    pass
            finally:
                schedule.last_save_seconds += time.perf_counter() - started
                schedule.max_save_seconds = max(schedule.max_save_seconds, schedule.last_save_seconds)
        return stop

    def _retire(self, old, current):
        import fcntl
        if (old.run != self.run or current.run != self.run or old.step >= current.step
                or old.directory_id == current.directory_id or not old.files or not current.files):
            raise ValueError('invalid checkpoint retirement pair')
        previous = f'checkpoint-{old.step:08d}'
        latest = f'checkpoint-{current.step:08d}'
        with ExitStack() as stack:
            parent = _open_directory(stack, self.output)
            if _identity(os.fstat(parent)) != self.parent_id:
                raise ValueError('checkpoint output replaced')
            new_fd = _open_directory(stack, latest, parent)
            old_fd = _open_directory(stack, previous, parent)
            fcntl.flock(old_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Both manifests are hashed after isolation, before the first unlink.
            shared = getattr(self, 'shared', set())
            if shared:
                # Link creation changed ctime. Only accept the exact pair
                # checked at publication, including its new ctime.
                paired = dict(current.files)
                old = replace(old, files=tuple((n, paired[n] if n in shared else stamp)
                                               for n, stamp in old.files))
            _check_generation(new_fd, current, verify_manifest=False, shared=shared)
            _preflight_old(old_fd, old)
            # Unique private destination. Never replace a pre-existing directory.
            quarantine = f'.retiring-{self.run}-{old.step}'
            os.mkdir(quarantine, mode=0o700, dir_fd=parent)
            target = _open_directory(stack, quarantine, parent)
            os.rename(previous, 'old', src_dir_fd=parent, dst_dir_fd=target)
            self.retirement_path = self.output / quarantine / 'old'
            if (_identity(os.stat('old', dir_fd=target, follow_symlinks=False)) != old.directory_id
                    or _identity(os.stat(latest, dir_fd=parent, follow_symlinks=False)) != current.directory_id):
                raise ValueError('checkpoint changed during retirement')
            _check_generation(old_fd, old, shared=shared)
            _check_generation(new_fd, current, shared=shared)
            if _identity(os.stat(latest, dir_fd=parent, follow_symlinks=False)) != current.directory_id:
                raise ValueError('checkpoint replaced during validation')
            for name, stamp in old.files:
                if _member_stamp(old_fd, name, links=2 if name in shared else 1) != stamp:
                    raise ValueError('checkpoint member replaced during retirement: ' + name)
                os.unlink(name, dir_fd=old_fd)
            if shared:
                for name in shared:
                    remaining = _member_stamp(new_fd, name)
                    if remaining[:4] != paired[name][:4]:
                        raise ValueError('checkpoint history changed after retirement')
                    paired[name] = remaining
                self.latest = replace(current, files=tuple(paired.items()))
            os.rmdir('old', dir_fd=target)
            self.retirement_path = None
            os.rmdir(quarantine, dir_fd=parent)


def checkpoint_after_step(schedule, step, save, *, retention=None):
    """Report the I/O portion of the shutdown margin without another vote."""
    previous_skip = schedule.skipped_save_reason
    if retention is not None and (schedule.comm is None or schedule.comm.rank == 0):
        stop = retention.after_step(schedule, step, save)
    else:
        stop = schedule._after_synchronized_step(step, save)
    if schedule.skipped_save_reason != previous_skip:
        try:
            print('Skipped periodic ' + schedule.skipped_save_reason, file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass
    if schedule.last_saved_step == step and schedule.last_save_seconds is not None:
        try:
            print(f'checkpoint step={step} save_seconds={schedule.last_save_seconds:.3f} '
                  f'max_save_seconds={schedule.max_save_seconds:.3f} '
                  f'estimated_save_margin_seconds={math.ceil(schedule.max_save_seconds)}',
                  file=sys.stderr, flush=True)
        except (OSError, ValueError):
            # A closed diagnostic stream must not strand the other ranks.
            pass
    return stop


def scratch(directory, shape):
    """Keep the mapping alive through the array, without a persistent scratch name."""
    with TemporaryFile(dir=directory) as stream:
        return np.memmap(stream, mode='w+', dtype=np.float64, shape=shape)


def _interval_members(path, points, columns, start, stop):
    header = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    schema = header['schema']
    if (schema not in ('salmonpy.field-history/1', 'salmonpy.field-history/2', 'salmonpy.field-history/3',
                       'salmonpy.field-history/4', 'salmonpy.field-history/5')
            or header['point_count'] != len(points) or len(header['frames']) != stop-start
            or set(header['columns']) != set(columns)):
        raise InputError('field output interval differs')
    isolated = schema.endswith(('/3', '/4'))
    grouped = not schema.endswith('/1')
    split = schema.endswith('/4')
    if isolated != ('isolated_rank' in header) or split != ('isolated_parts' in header):
        raise InputError('invalid field output layout')
    multiple = schema.endswith('/5')
    if multiple != ('isolated_groups' in header):
        raise InputError('invalid field output layout')
    missing = {}
    if grouped:
        from salmonpy._direct_response import _history_group_bounds
        size, width = header.get('field_ranks'), header.get('ranks_per_file')
        owner = header.get('isolated_rank', -1)
        if type(size) is not int or type(width) is not int or not 2 <= width <= size:
            raise InputError('invalid field output layout')
    if isolated:
        parts = header.get('isolated_parts', 1)
        if (type(owner) is not int or not 0 <= owner < size or type(parts) is not int
                or not 1 <= parts <= min(8, size, len(points)) or split != (parts > 1)):
            raise InputError('invalid field output layout')
    groups = header.get('isolated_groups', [[owner, parts]] if isolated else [])
    if multiple and (not isinstance(groups, list) or not 2 <= len(groups) <= size):
        raise InputError('invalid field output layout')
    owners = []
    for pair in groups:
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int for v in pair)
                or not 0 <= pair[0] < size or (owners and pair[0] <= owners[-1])
                or not 1 <= pair[1] <= min(8, size, len(points))):
            raise InputError('invalid field output layout')
        rank, count = pair
        owners.append(rank)
        if count == 1:
            missing[f'group-{rank}.npz'] = rank
        else:
            for i in range(count):
                missing[f'group-{rank}-part-{i}.npz'] = rank
    owners = tuple(owners)
    seen = np.zeros(len(points), dtype=bool)
    for file in path.glob('group-*.npz' if grouped else 'field-*.npz'):
        with np.load(file, allow_pickle=False) as archive:
            stamp = _file_stamp(archive)
            if len(set(archive.files)) != len(archive.files):
                raise InputError('duplicate field output member')
            prefixes = [key[:-4] for key in archive.files if key.endswith('/rows')] if grouped else ['']
            if grouped:
                if file.name in missing:
                    if prefixes != [f'field-{missing.pop(file.name)}/']:
                        raise InputError('field output part owner differs')
                else:
                    if not prefixes:
                        raise InputError('empty field output group')
                    for prefix in prefixes:
                        rank = int(prefix.removeprefix('field-').removesuffix('/'))
                        writer, _ = _history_group_bounds(rank, size, width, owners)
                        if (not 0 <= rank < size or rank in owners or prefix != f'field-{rank}/'
                                or file.name != f'group-{writer}.npz'):
                            raise InputError('field output group differs')
            for prefix in prefixes:
                rows = archive[prefix+'rows']
                if (rows.ndim != 1 or rows.dtype.kind not in 'iu' or np.any(rows < 0)
                        or np.any(rows >= len(points)) or len(np.unique(rows)) != len(rows)
                        or seen[rows].any() or archive[prefix+'point_ids'].tolist() != [str(points[i]) for i in rows]):
                    raise InputError('field output ownership differs')
                seen[rows] = True
                for key in columns:
                    yield file, archive, prefix+key, rows, stamp
    if missing or not seen.all():
        raise InputError('incomplete field output interval')


def _file_stamp(archive):
    info = os.fstat(archive.zip.fp.fileno())
    return info.st_size, info.st_mtime_ns, info.st_ino


def _member(archive, name, steps, count):
    values = archive[name]
    if values.dtype != np.float64 or values.shape != (steps, count, 3):
        raise InputError('invalid field output interval array')
    return values


def _copy_interval(path, points, arrays, start, stop):
    for _, archive, name, rows, _ in _interval_members(path, points, arrays, start, stop):
        key = name.rsplit('/', 1)[-1]
        values = _member(archive, name, stop-start, len(rows))
        if arrays[key] is not None:
            arrays[key][start:stop, rows, :] = values
        del values


def _validation_tasks(path, points, columns, start, stop, steps, size):
    """Assign intact NPZ members by midpoint in the global float64 payload.

    Every interval covers every point once. Its byte offset is therefore
    known locally, even for a short final interval. No global file list.
    """
    width = len(points)*len(columns)*24
    total = steps*width
    cursor = start*width
    previous = None
    batch = []
    for file, _, name, rows, stamp in _interval_members(path, points, columns, start, stop):
        length = (stop-start)*len(rows)*24
        if not length:
            raise InputError("empty field output member")
        dest = (2*cursor+length)*size//(2*total)
        cursor += length
        if batch and (previous != (dest, file, stamp) or len(batch) == 128):
            yield previous[0], (previous[1], stop-start, batch, previous[2])
            batch = []
        previous = (dest, file, stamp)
        batch.append((name, len(rows)))
    if cursor != stop*width:
        raise InputError('incomplete field output payload')
    if batch:
        yield previous[0], (previous[1], stop-start, batch, previous[2])


def _validate_batch(task):
    file, steps, members, stamp = task
    with np.load(file, allow_pickle=False) as archive:
        if _file_stamp(archive) != stamp:
            raise InputError('field output changed before validation')
        for name, count in members:
            _member(archive, name, steps, count)
        if _file_stamp(archive) != stamp:
            raise InputError('field output changed during validation')


_EXPORT_BUFFER_BYTES = 64 * 1024 * 1024


def _export_interval(size, owned_peak, primary_peak, columns, id_width):
    """Use the existing field-wide route maxima. Never shrink a full writer group."""
    from salmonpy._direct_response import _history_group_size
    if not primary_peak or not columns:
        return 128
    # Limit output frequency to at most one flush per 16 samples.
    interval = 128
    while interval > 16 and interval * owned_peak * columns * 24 > _EXPORT_BUFFER_BYTES:
        interval //= 2
    if interval < 128:
        return interval
    width = _history_group_size(size, primary_peak, 128, columns, id_width)
    for frames in (512, 256):
        # Cap the array payload for extended intervals, including shared rows.
        if frames * owned_peak * columns * 24 > 512 * 1024:
            continue
        if _history_group_size(size, primary_peak, frames, columns, id_width) == width:
            return frames
    return 128


class FieldHistory:
    """Field ranks append together. Only the leader exports the original sample formats."""
    def __init__(self, driver, directory, capacity, *, interval=None, dense_batch=None, sharded=False):
        self.driver = driver
        self.directory = Path(directory)
        self.points = driver.field.point_ids
        self.leader = driver.response.context.is_leader
        self.distributed = getattr(driver, 'current_rows', None) is not None
        if sharded and not self.distributed:
            raise InputError('distributed output requires owner-local field rows')
        self.sharded = sharded
        self.columns = ()
        self.capacity = capacity
        self.interval = 128 if interval is None else interval
        if sharded and interval is None:
            # Decide before the first append. Never branch on a local frame's
            # contents: a malformed frame must reach the common rejection vote.
            from salmonpy._checkpoint_frames import CheckpointHistory
            from salmonpy._direct_response import route_diagnostics
            report = route_diagnostics(driver.response)
            if report is not None:
                metrics = report['metrics']
                self.interval = _export_interval(
                    report['field_ranks'], metrics['owned_rows']['peak'], metrics['drive_rows']['peak'],
                    len(CheckpointHistory.keys), len(str(self.points[-1])) if len(self.points) else 1)
        self.dense_batch = min(dense_batch or 1, 128)
        self.pending = []
        self.metadata = []
        self.arrays = {}
        self.steps = 0

    def append(self, frame):
        if self.steps >= self.capacity:
            raise InputError('field output capacity exceeded')
        if self.sharded and not self.steps:
            self.columns = tuple(key for key in _FRAME_ARRAYS if key in frame)
        if self.leader and not self.sharded:
            if not self.steps:
                for key in _FRAME_ARRAYS:
                    if key in frame:
                        self.arrays[key] = scratch(self.directory, (self.capacity, len(self.points), 3))
            self.metadata.append({k: v for k, v in frame.items() if k not in self.arrays})
            if not self.distributed:
                # The final replay still needs every drive. Batch these separately
                # from the sampled checkpoint; callers may reuse frame arrays.
                if self.dense_batch == 1:
                    for key, array in self.arrays.items():
                        array[self.steps] = frame[key]
                else:
                    self.pending.append({key: np.array(frame[key], copy=True) for key in self.arrays})
        self.steps += 1
        if not self.distributed and len(self.pending) == self.dense_batch:
            self._flush()
        if self.distributed:
            self.pending.append(frame)
            if len(self.pending) == self.interval:
                self._flush()

    def _path(self, stop):
        return self.directory / f'field-history-{stop:08d}'

    def _flush(self):
        if self.distributed:
            self.driver.save_history_interval(self._path(self.steps), self.pending)
        else:
            for key, array in self.arrays.items():
                array[self.steps-len(self.pending):self.steps] = [item[key] for item in self.pending]
        self.pending.clear()

    def finish(self):
        if self.pending:
            self._flush()
        if self.sharded:
            return self._finish_shards()
        if not self.leader:
            return None
        if self.distributed:
            for start in range(0, self.steps, self.interval):
                stop = min(start+self.interval, self.steps)
                _copy_interval(self._path(stop), self.points, self.arrays, start, stop)
        return {key: values[:self.steps] for key, values in self.arrays.items()}

    def _finish_shards(self):
        """Scan ownership once per interval and balance array reads by bytes."""
        from salmonpy._direct_response import agree_field_status, _sparse_messages
        comm = self.driver.response.context.solver_comm
        error = None

        def outgoing():
            nonlocal error
            try:
                if not self.steps or not self.columns:
                    raise InputError('empty distributed history')
                for start in range(comm.rank*self.interval, self.steps, comm.size*self.interval):
                    stop = min(start+self.interval, self.steps)
                    yield from _validation_tasks(self._path(stop), self.points, self.columns,
                                                 start, stop, self.steps, comm.size)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'

        # Drain every synchronous send even when a remote member is damaged.
        for _, task in _sparse_messages(comm, outgoing(), 27148):
            if error is None:
                try:
                    _validate_batch(task)
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
        agree_field_status(comm, error)
        if self.leader:
            return dict(schema='salmonpy.distributed-response/1', samples=self.steps,
                        point_count=len(self.points), columns=list(self.columns),
                        intervals=[self._path(min(i+self.interval, self.steps)).name
                                   for i in range(0, self.steps, self.interval)])

    def frames(self):
        for i, metadata in enumerate(self.metadata):
            yield dict(metadata, **{key: values[i] for key, values in self.arrays.items()})


def write_response(path, metadata, history):
    """Stream the small TDDFT example's JSON without a second full history."""
    with path.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(metadata, allow_nan=False)[:-1])
        stream.write(', "history": [')
        for i, frame in enumerate(history.frames()):
            if i:
                stream.write(',')
            json.dump({k: v.tolist() if isinstance(v, np.ndarray) else v for k,v in frame.items()},
                      stream, allow_nan=False)
        stream.write(']}\n')

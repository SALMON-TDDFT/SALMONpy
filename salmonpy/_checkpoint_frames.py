"""Owner-local checkpoint frames, stored point-major for direct range reads."""
from contextlib import closing
from dataclasses import dataclass
from binascii import crc32
import errno
import hashlib
from math import gcd
import json
import struct
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryFile
from stat import S_ISREG

import numpy as np

from ._direct_response import _FRAME_ARRAYS, _history_primary, _sparse_messages

_SCHEMA = 'salmonpy.checkpoint-frames/1'
_COMPACT = 'salmonpy.checkpoint-frames/2'
_SEGMENTED = 'salmonpy.checkpoint-frames/3'
_PARTITIONED = 'salmonpy.checkpoint-frames/4'
_SEALED = 'salmonpy.checkpoint-frames/5'
_READ_BYTES = 1 << 20
_WINDOWS = os.name == 'nt'
_COPY_PLATFORM = sys.platform
_TAG = 27146
_RELAY_TAG = 27147
_RELAY_SIZE = 32
_RELAY_ROWS = 32
_RELAY_BUCKETS = 8
_RELAY_DIVISOR = 8
_TARGET = 64 << 20
_PART_BYTES = 64 << 20  # Fixed on disk for checkpoint-frames/4, independent of writer policy.
_COPY_RANGE_BYTES = 64 << 20
_PACKET = 256 << 10
_CLOCKS = ('field_time', 'electronic_local_time', 'electronic_field_clock')


def _copy_history_bytes(src, dst):
    """Offload the old extent when possible. Always verify the resulting file."""
    transfer = getattr(os, 'copy_file_range', None)
    if transfer is not None:
        size = os.fstat(src.fileno()).st_size
        offset = 0
        while offset < size:
            try:
                copied = transfer(src.fileno(), dst.fileno(), min(size - offset, _COPY_RANGE_BYTES),
                                  offset, offset)
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.EXDEV, errno.EINVAL,
                                     errno.EOPNOTSUPP, errno.ENOTSUP):
                    raise
                break
            if copied == 0:
                break
            offset += copied
        if offset == size:
            return
        # Explicit range offsets leave both stream positions unchanged.
        src.seek(offset)
        dst.seek(offset)
    shutil.copyfileobj(src, dst, length=_READ_BYTES)


def _copy_private(source, destination, *, probe=False):
    """Create an independent copy. Return True only for a filesystem clone."""
    if _COPY_PLATFORM == 'darwin':
        import ctypes
        clone = getattr(ctypes.CDLL(None, use_errno=True), 'clonefile', None)
        if clone is not None:
            if clone(os.fsencode(source), os.fsencode(destination), 0) == 0:
                return True
            if ctypes.get_errno() == errno.EIO:
                raise OSError(errno.EIO, 'checkpoint history clone failed', source)
    with source.open('rb') as src, destination.open('xb') as dst:
        if _COPY_PLATFORM.startswith('linux'):
            import fcntl
            try:
                if hasattr(fcntl, 'FICLONE'):
                    fcntl.ioctl(dst.fileno(), fcntl.FICLONE, src.fileno())
                    return True
            except OSError as exc:
                if exc.errno == errno.EIO:
                    raise
                dst.truncate(0)
                dst.seek(0)
                src.seek(0)
        if not probe:
            _copy_history_bytes(src, dst)
    return False


@dataclass(frozen=True)
class _PublishedPrefix:
    path: Path
    stamp: tuple
    digest: str
    suffix: bytes
    state: object  # In-process SHA-256 state immediately before the JSON terminator.


def _frame_stamp(path):
    from ._coupled_checkpoint import _payload_stamp, _payload_stat
    return _payload_stamp(_payload_stat(path))


def _descriptor_path_stamp(info):
    """Compare like clocks. Windows lstat reports creation time as ctime,
    while CPython 3.12 fstat can report the NT change time. The caller also
    checks the unmodified descriptor stamp for changes across the entire read.
    """
    from ._coupled_checkpoint import _payload_stamp
    stamp = _payload_stamp(info)
    if sys.platform == 'win32' and hasattr(info, 'st_birthtime_ns'):
        return (*stamp[:4], info.st_birthtime_ns)
    return stamp


def _hash_extent(stream, digest, remaining):
    while remaining:
        data = stream.read(min(remaining, _READ_BYTES))
        if not data:
            raise ValueError('truncated checkpoint history prefix')
        digest.update(data)
        remaining -= len(data)


class FrameFiles(list):
    """Per-attempt prefix evidence. Promote only after complete.json publication."""
    expected_size = None
    parts = None
    payload = None
    prefix = None
    verified = None
    scheduled = False
    links = None

    def abandon_links(self):
        # Only the names created by this attempt, never prior-generation
        # names. An installed manifest may already be visible to readers.
        if not self.links:
            return
        from ._coupled_checkpoint import _payload_stamp
        parent = self.links[0][0].parent
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if _payload_stamp(os.fstat(fd))[:2] != self.link_directory:
                return
            try:
                os.stat('complete.json', dir_fd=fd, follow_symlinks=False)
                return
            except FileNotFoundError:
                pass
            for path, source, stamp in self.links:
                info = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
                if info.st_nlink == 2 and _payload_stamp(info) == stamp == _frame_stamp(source):
                    os.unlink(path.name, dir_fd=fd)
        finally:
            os.close(fd)

    def seed(self, path, previous, suffix=b''):
        self.payload = path
        self.suffix = suffix
        self.prefix = self.verified = self._clone = self._sealed = None
        self.reused_bytes = 0
        if previous is None:
            return
        before = _frame_stamp(previous.path)
        cloned = _copy_private(previous.path, path)
        stamp = _frame_stamp(path)
        if stamp[2] != previous.stamp[2] or stamp[2] < len(suffix):
            raise ValueError('checkpoint history copy size differs')
        if stamp[1] and stamp[:2] == before[:2]:
            raise ValueError('checkpoint history must be an independent copy')
        self.prefix = previous
        # Only a filesystem clone of an unchanged, published file qualifies.
        # A normal copy still needs end-to-end verification of the new bytes.
        # Windows path ctime can be creation time: a same-size rewrite
        # within one mtime tick can leave the entire source stamp unchanged.
        # Even a clone provider must verify the prefix bytes on Windows.
        if (cloned and not _WINDOWS and stamp[1] and before[1] and previous.suffix == suffix
                and previous.stamp == before == _frame_stamp(previous.path)):
            self._clone = stamp

    def begin_append(self, stream):
        # The new payload is private to this writer. Only bytes beyond the
        # previous body may be changed until finish_append records its stamp.
        from ._coupled_checkpoint import _payload_stamp
        if self._clone != _payload_stamp(os.fstat(stream.fileno())):
            self._clone = None

    def finish_append(self, stream):
        from ._coupled_checkpoint import _payload_stamp
        if self._clone is not None:
            stream.flush()
            after = _payload_stamp(os.fstat(stream.fileno()))
            if after[:2] == self._clone[:2] and after[2] >= self._clone[2]:
                self._sealed = after

    def checksum(self, path):
        from ._coupled_checkpoint import _payload_stamp
        self.verified = None
        self.reused_bytes = 0
        stamp = _frame_stamp(path)
        if self.expected_size is not None and stamp[2] != self.expected_size:
            raise ValueError("invalid checkpoint frame part length")
        body = stamp[2] - len(self.suffix)
        if body < 0:
            raise ValueError('truncated checkpoint history')
        h = hashlib.sha256()
        with path.open('rb') as stream:
            opened = os.fstat(stream.fileno())
            descriptor = _payload_stamp(opened)
            # Only st_ino may differ on Windows. Device, size and both timestamps must agree.
            # In that case check the complete bytes via an independent open too.
            comparable = _descriptor_path_stamp(opened)
            recheck = comparable != stamp
            if recheck and (not _WINDOWS or not S_ISREG(opened.st_mode)
                            or comparable[0] != stamp[0] or comparable[2:] != stamp[2:]
                            or _frame_stamp(path) != stamp):
                raise ValueError('checkpoint history changed before hashing')
            if self.prefix is not None:
                length = self.prefix.stamp[2] - len(self.suffix)
                if length > body:
                    raise ValueError('truncated checkpoint history prefix')
                if not recheck and descriptor == stamp and path == self.payload and stamp == self._sealed:
                    h = self.prefix.state.copy()
                    stream.seek(length)
                    self.reused_bytes = length
                else:
                    _hash_extent(stream, h, length)
                prior = h.copy()
                prior.update(self.suffix)
                if prior.hexdigest() != self.prefix.digest:
                    raise ValueError('checkpoint history prefix checksum mismatch')
            _hash_extent(stream, h, body - stream.tell())
            if stream.read(len(self.suffix) + 1) != self.suffix:
                raise ValueError('invalid checkpoint history ending')
            if _payload_stamp(os.fstat(stream.fileno())) != descriptor or stamp != _frame_stamp(path):
                raise ValueError('checkpoint history changed while hashing')
        state = h.copy()
        h.update(self.suffix)
        if recheck:
            check = hashlib.sha256()
            with path.open('rb') as verify:
                if _payload_stamp(os.fstat(verify.fileno())) != descriptor:
                    raise ValueError('checkpoint history changed during path verification')
                _hash_extent(verify, check, stamp[2])
                if (verify.read(1) or check.digest() != h.digest()
                        or _payload_stamp(os.fstat(verify.fileno())) != descriptor
                        or _frame_stamp(path) != stamp):
                    raise ValueError('checkpoint history changed during path verification')
        self.verified = _PublishedPrefix(path, stamp, h.hexdigest(), self.suffix, state)
        return self.verified.digest


def _available(previous):
    if previous is None:
        return False
    path, size = previous.path, previous.stamp[2]
    try:
        info = path.lstat()
        return S_ISREG(info.st_mode) and info.st_size == size
    except OSError:
        return False


def needs_history(driver):
    """Match checkpoint(): all distributed field owners, or one dense writer."""
    return driver.field is not None and (
        driver.current_rows is not None or driver.response.context.is_leader)


class CheckpointHistory:
    """Append-only scratch for the two CoupledStepper examples, one local row set."""
    keys = ('A_over_c', 'E_at_points', 'J_previous', 'J_charge')
    clocks = (*_CLOCKS, 'E_time')
    _times = struct.Struct('<4d')

    sample_steps = None

    on_save = False

    def __init__(self, directory, *, interval_steps=None, on_save=False, record=True):
        self.record = record
        if on_save and interval_steps is not None:
            raise ValueError('choose one checkpoint history sampling policy')
        self.on_save = on_save
        self._pending = None
        if interval_steps is not None and (type(interval_steps) is not int or interval_steps < 1):
            raise ValueError('invalid checkpoint history interval')
        self.interval = interval_steps or 1
        self.accepted = 0
        if not record or self.on_save or self.interval > 1:
            self.sample_steps = []
        self._file = TemporaryFile(dir=directory) if record else None
        self.rows = None
        self.count = 0
        self._regular = None
        self.published = None

    def capture(self, step, frame):
        """Filter before touching clocks, arrays or scratch. Called after acceptance."""
        if type(step) is not int or step != self.accepted + 1:
            raise ValueError('nonconsecutive accepted checkpoint step')
        if not self.record:
            self.accepted = step
            return
        if self.on_save:
            # Borrow the current frame only until the synchronous save decision.
            self._pending = frame
        elif step % self.interval == 0:
            self.append(frame)
            if self.sample_steps is not None:
                self.sample_steps.append(step)
        self.accepted = step

    def prepare_save(self, step):
        """Called inside checkpoint admission, before the existing error vote."""
        if not self.record or not self.on_save:
            return
        if step != self.accepted:
            raise ValueError('checkpoint history step mismatch')
        if self.sample_steps and self.sample_steps[-1] == step:
            return  # A retry at the same accepted step already has this sample.
        if self._pending is None:
            raise ValueError('missing current checkpoint frame')
        self.append(self._pending)
        self.sample_steps.append(step)
        self._pending = None

    def seed_history(self, previous, start):
        """Carry forward the recorded ordinals without filling unsampled gaps."""
        if self.count or self.accepted:
            raise ValueError('history already initialized')
        if not self.record:
            self.accepted = start
            return
        steps = getattr(previous, 'sample_steps', None)
        if steps is None:
            if len(previous) != start:
                raise ValueError('checkpoint frame count mismatch')
            steps = range(1, start+1)
        else:
            _check_sample_steps(steps, start, len(previous))
            self.sample_steps = []
        for step, frame in zip(steps, previous, strict=True):
            self.append(frame)
            if self.sample_steps is not None:
                self.sample_steps.append(step)
        self.accepted = start

    def published_save(self, plan, written):
        layout = None if plan is None else {k: v for k, v in plan[0].items() if k != 'frames'}
        evidence = (tuple(part.verified for part in written.parts.values())
                    if written.parts else written.verified)
        self.published = len(self), layout, evidence

    def __len__(self):
        return self.count

    def close(self):
        if self._file is not None:
            self._file.close()

    def append(self, frame):
        if set(frame) != set(self.keys + self.clocks):
            raise ValueError('unexpected coupled checkpoint columns')
        times = self._times.pack(*(frame[k] for k in self.clocks))
        _validate_metadata(list(self.keys), [{k: frame[k] for k in self.clocks}])
        block = np.stack([np.asarray(frame[k], dtype='<f8') for k in self.keys])
        if (block.ndim != 3 or block.shape[2] != 3 or not np.isfinite(block).all()
                or self.rows not in (None, block.shape[1])):
            raise ValueError('invalid coupled checkpoint rows')
        self.rows = block.shape[1]
        self.stride = len(times) + block.nbytes + 32
        digest = hashlib.sha256(times)
        digest.update(block)
        if self._file.tell() != self.count * self.stride:
            self._file.seek(self.count * self.stride)
        for part in (times, block, digest.digest()):
            if self._file.write(part) != memoryview(part).nbytes:
                raise OSError('short checkpoint scratch write')
        # Avoid a scratch reread when routing the most recent frame.
        self._uniform_rows = (4 <= self.rows <= _RELAY_ROWS and
                              np.all(block.view('<u8') == block.view('<u8')[:, :1]))
        self.count += 1
        # Track the common constant-step clocks without rescanning the
        # numerical file at every checkpoint. Compare the actual float bits.
        if self.count == 1:
            dt = float(frame['electronic_local_time'])
            self._regular = {name: ['scaled', offset, dt] for name, offset in zip(
                self.clocks, (1, 1, float(frame['electronic_field_clock']) / dt
                              if dt else 1, 0 if frame['E_time'] == 0 else 1))}
            if self._regular['electronic_field_clock'][1] not in (0, 0.5, 1, 1.5):
                self._regular = None
        if self._regular is not None:
            predicted = self._times.pack(*((self.count - 1 + offset) * scale
                                           for _, offset, scale in self._regular.values()))
            if predicted != times:
                self._regular = None

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self._file.tell() != index * self.stride:
            self._file.seek(index * self.stride)
        raw = self._file.read(self.stride)
        data = memoryview(raw)[:-32]
        if len(raw) != self.stride or hashlib.sha256(data).digest() != raw[-32:]:
            raise ValueError('damaged checkpoint scratch frame')
        frame = dict(zip(self.clocks, self._times.unpack_from(data)))
        values = np.frombuffer(data, dtype='<f8', offset=self._times.size)
        frame.update(zip(self.keys, values.reshape(len(self.keys), self.rows, 3)))
        return frame

    def metadata(self):
        # No array reads during the repeated clock sequence comparisons.
        history = self
        class Clocks:
            def __len__(self):
                return len(history)

            def __getitem__(self, index):
                if not 0 <= index < len(history):
                    raise IndexError(index)
                history._file.seek(index * history.stride)
                times = history._times.unpack(history._file.read(history._times.size))
                return dict(zip(history.clocks, times))
        return Clocks()


class AnalysisHistory(CheckpointHistory):
    '''Append samples outside restart generations. Each job owns a new output directory.'''
    _record = struct.Struct('<Q4d')

    def __init__(self, directory, *, rank, rows, interval_steps=None, on_save=False, record=True):
        super().__init__(directory, interval_steps=interval_steps, on_save=on_save, record=False)
        self.path = Path(directory) / f'analysis-{rank}.bin'
        self._indices = rows
        self._enabled = record
        self._last = None

    def needs_frame(self, step):
        # A wall-clock save is decided only after the step succeeds.
        return self._enabled and (self.on_save or step % self.interval == 0)

    def capture(self, step, frame):
        needed = self.needs_frame(step)
        if needed and frame is None:
            raise ValueError('missing analysis frame')
        super().capture(step, frame)
        if needed:
            self._pending = frame
            if not self.on_save:
                self.prepare_save(step)

    def prepare_save(self, step):
        if not self._enabled or self._last == step:
            return
        if self.accepted != step or (self.on_save and self._pending is None):
            raise ValueError('missing analysis sample')
        if self._pending is None:
            return
        frame = self._pending
        clocks = {k: frame[k] for k in self.clocks}
        _validate_metadata(list(self.keys), [clocks])
        prefix = self._record.pack(step, *clocks.values())
        block = np.stack([np.asarray(frame[k], dtype='<f8') for k in self.keys])
        if block.ndim != 3 or block.shape[2] != 3 or not np.isfinite(block).all():
            raise ValueError('invalid analysis sample')
        if self._file is None:
            ids = np.arange(block.shape[1]) if self._indices is None else np.asarray(self._indices)
            if ids.shape != (block.shape[1],):
                raise ValueError('analysis ownership differs')
            self.rows = len(ids)
            header = json.dumps(dict(schema='salmonpy.analysis/1', rows=ids.tolist())).encode() + b'\n'
            self._file = self.path.open('xb')
            self._header_hash = hashlib.sha256(header)
            if self._file.write(header) != len(header):
                raise OSError('short analysis header')
        if self.rows != block.shape[1]:
            raise ValueError('analysis row count changed')
        digest = self._header_hash.copy()
        digest.update(prefix)
        digest.update(block)
        for part in (prefix, block, digest.digest()):
            if self._file.write(part) != memoryview(part).nbytes:
                raise OSError('short analysis sample')
        self._file.flush()
        self._last = step
        self._pending = None


def analysis_samples(path):
    '''Yield (absolute step, point indices, frame) without reading any checkpoint.'''
    with Path(path).open('rb') as stream:
        header = stream.readline()
        info = json.loads(header)
        if info['schema'] != 'salmonpy.analysis/1':
            raise ValueError('invalid analysis header')
        rows = tuple(info['rows'])
        seed = hashlib.sha256(header)
        last = 0
        size = len(rows) * len(AnalysisHistory.keys) * 24
        while prefix := stream.read(AnalysisHistory._record.size):
            data = stream.read(size)
            digest = seed.copy()
            digest.update(prefix)
            digest.update(data)
            if (len(prefix) != AnalysisHistory._record.size or len(data) != size
                    or stream.read(32) != digest.digest()):
                raise ValueError('damaged analysis sample')
            step, *times = AnalysisHistory._record.unpack(prefix)
            if step <= last:
                raise ValueError('unordered analysis samples')
            last = step
            frame = dict(zip(AnalysisHistory.clocks, times))
            frame.update(zip(AnalysisHistory.keys, np.frombuffer(data, '<f8').reshape(4, len(rows), 3)))
            yield step, rows, frame


class SampledFrames(list):
    def __init__(self, frames, steps):
        super().__init__(frames)
        self.sample_steps = steps


def _check_sample_steps(steps, accepted, count):
    if (not isinstance(steps, list) or type(count) is not int or len(steps) != count
            or count > accepted or any(type(i) is not int or not 0 < i <= accepted for i in steps)
            or any(a >= b for a, b in zip(steps, steps[1:]))):
        raise ValueError('invalid checkpoint sample steps')


def checked_samples(frames, steps, field, *, coupled=None):
    """Check sampled endpoint clocks against absolute electronic steps."""
    from fractions import Fraction
    from .coupled import FieldSubcycledStepper, MultiscaleField, _subcycle_clock
    if len(frames) != len(steps):
        raise ValueError('checkpoint sample count mismatch')
    if steps:
        dt = field.dt
        subcycled = isinstance(coupled, FieldSubcycledStepper)
        if subcycled:
            count = coupled.field_steps
            electronic_dt = coupled.response.dt
            clock = _subcycle_clock(electronic_dt, count, coupled.current_policy)
            if (coupled.field_dt != clock['field_dt']
                    or not np.isclose(dt, clock['field_dt'], rtol=32*np.finfo(float).eps, atol=0)
                    or any(coupled._timing.get(k) != v for k, v in clock.items())):
                raise ValueError('checkpoint subcycle timing mismatch')
            origin = clock['electronic_time_origin_au']
        else:
            offset = float(Fraction(field.electronic_clock_offset))
            lag = int(isinstance(field, MultiscaleField))
        for step, frame in zip(steps, frames, strict=True):
            if subcycled:
                # Match FieldSubcycledStepper.step operation order, including
                # rounding when field.dt differs slightly from response.dt/count.
                local = step * electronic_dt
                field_time = step * count * dt
                expected = (field_time, local, local + origin, field_time)
            else:
                expected = (step*dt, step*dt, (step+offset)*dt, (step-lag)*dt)
            keys = (*_CLOCKS, 'E_time')
            if subcycled and 'A_electronic_over_c' in frame:
                for key, value in (('field_step', step * count), ('electronic_step', step)):
                    if type(frame.get(key)) is not int or frame[key] != value:
                        raise ValueError(f'checkpoint sample clock mismatch at step {step}: {key}')
                if 'E_time' not in frame:
                    keys, expected = _CLOCKS, expected[:3]
            for key, value in zip(keys, expected, strict=True):
                if type(frame.get(key)) not in (int, float) or frame[key] != value:
                    raise ValueError(f'checkpoint sample clock mismatch at step {step}: {key}')
    return SampledFrames(frames, steps)


def history_index(header, accepted):
    """Separate accepted steps from the frame count before allocating arrays."""
    if isinstance(header, dict) and header.get('schema') == 'salmonpy.sampled-history/1':
        steps = header.get('sample_steps')
        if type(header.get('accepted_step')) is not int or header['accepted_step'] != accepted:
            raise ValueError('invalid checkpoint accepted step')
        _check_sample_steps(steps, accepted, header.get('sample_count'))
        history = header['history']
        if (not isinstance(history, (dict, list)) or (not steps and history != [])
                or (isinstance(history, list) and len(history) != len(steps))):
            raise ValueError('invalid sampled history')
        return history, steps
    return header, None


def write_index(path, frames, plan, written=None):
    """Stream dense frames too, without building a list of nested Python arrays."""
    start = 0
    sampled = getattr(frames, 'sample_steps', None)
    if plan is None and isinstance(frames, CheckpointHistory) and isinstance(written, FrameFiles):
        prior = frames.published
        if sampled is None and prior and prior[1] is None and prior[0] and _available(prior[2]):
            start = prior[0]
        # Sampled histories wrap the array in an object even for zero samples.
        suffix = b']}\n' if sampled is not None else b']\n'
        written.seed(path, prior[2] if start else None, suffix)
    with path.open('r+' if start else 'w', encoding='utf-8', newline='\n') as stream:
        if start:
            written.begin_append(stream)
            raw = stream.buffer
            raw.seek(-2, 2)
            if raw.read() != written.suffix:
                raise ValueError('invalid dense checkpoint history ending')
            stream.seek(written.prefix.stamp[2] - len(written.suffix))
            stream.truncate()
        if sampled is not None:
            stream.write('{"schema":"salmonpy.sampled-history/1","sample_steps":')
            json.dump(sampled, stream)
            stream.write(',"sample_count":')
            json.dump(len(frames), stream)
            stream.write(',"accepted_step":')
            json.dump(frames.accepted, stream)
            stream.write(',"history":')
        if plan is not None or frames is None:
            json.dump(plan[0] if plan is not None else None, stream, allow_nan=False)
        else:
            if not start:
                stream.write('[')
            for index in range(start, len(frames)):
                frame = frames[index]
                if index:
                    stream.write(', ')
                json.dump({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in frame.items()},
                          stream, allow_nan=False)
            stream.write(']')
        if sampled is not None:
            stream.write('}')
        stream.write('\n')
        if start:
            written.finish_append(stream)


def _validate_metadata(keys, frames):
    if not isinstance(keys, list) or keys != [k for k in _FRAME_ARRAYS if k in keys]:
        raise ValueError('invalid checkpoint frame columns')
    if not {'E_at_points', 'J_charge', 'J_previous'} <= set(keys):
        raise ValueError('missing checkpoint frame columns')
    if 'A_over_c' not in keys and not {'A_electronic_over_c', 'A_field_integral_over_c'} <= set(keys):
        raise ValueError('missing checkpoint frame potential')
    clocks = (*_CLOCKS, 'E_time') if 'A_over_c' in keys else _CLOCKS
    for frame in frames:
        if not isinstance(frame, dict) or set(frame).intersection(_FRAME_ARRAYS):
            raise ValueError('invalid checkpoint frame metadata')
        for name in clocks:
            value = frame.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError('invalid checkpoint frame clock')


def _compact_metadata(frames, keys):
    """Encode only exactly reproducible sequences, including signed zero."""
    names = [name for name in frames[0] if name not in keys]
    if len(frames) < 3 or any(len(f) != len(names) + len(keys) or
                              any(name not in f for name in names) for f in frames):
        return None
    dt = frames[0]['electronic_local_time']
    columns = {}
    for name in names:
        first = frames[0][name]
        if type(first) not in (str, bool, float, int, type(None)):
            return None
        if all(type(f[name]) is type(first) and repr(f[name]) == repr(first) for f in frames):
            columns[name] = ['constant', first]
            continue
        if type(first) in (float, int):
            for offset, scale in ((1, first), (0, frames[1][name]), (1.5, dt), (0.5, dt)):
                if type(scale) not in (int, float):
                    continue
                if all(type(f[name]) is type(first) and repr(f[name]) == repr((i + offset) * scale)
                       for i, f in enumerate(frames)):
                    columns[name] = ['scaled', offset, scale]
                    break
        if name not in columns:
            columns[name] = ['literal', [f[name] for f in frames]]
    return columns


def _metadata(header, step):
    data = header['frames']
    if header.get('schema') == _SCHEMA and isinstance(data, list) and len(data) == step:
        yield from data
        return
    if (header.get('schema') != _COMPACT or type(header.get('steps')) is not int
            or header['steps'] != step or not isinstance(data, dict)):
        raise ValueError('invalid checkpoint frame index')
    for spec in data.values():
        if isinstance(spec, list):
            if len(spec) == 2 and spec[0] == 'constant' and type(spec[1]) in (str, bool, float, int, type(None)):
                continue
            if len(spec) == 2 and spec[0] == 'literal' and isinstance(spec[1], list) and len(spec[1]) == step:
                continue
            if (len(spec) == 3 and spec[0] == 'scaled' and type(spec[1]) in (int, float)
                    and spec[1] in (0, 0.5, 1, 1.5) and type(spec[2]) in (int, float)):
                continue
        raise ValueError('invalid checkpoint frame metadata')
    for i in range(step):
        yield {name: (spec[1] if spec[0] == 'constant' else spec[1][i] if spec[0] == 'literal'
                      else (i + spec[1]) * spec[2]) for name, spec in data.items()}


def _fresh_writer_count(count, size, steps, columns):
    """The size target applies when starting a new independent layout."""
    payload = count * steps * columns * 24
    return min(count, size, max(2, (size+127)//128, (payload+_TARGET-1)//_TARGET))


def _scattered(rows, primary, writers, count):
    """Small source with at least four different output ranges."""
    return (4 <= len(primary) <= _RELAY_ROWS and writers >= 4
            and len(np.unique(rows[primary].astype(np.int64)*writers//count)) >= 4)


def _relay_vote(rank, size, count, writers, destinations):
    """Bound packet savings without exchanging point lists.

    Count only remote destinations covered by this group's predicted stripes.
    Unpredicted destinations cost at most their original packet count. Charge
    the union of predicted ranges once per group, even for an empty leader.
    """
    if not size <= count <= size*_RELAY_ROWS or writers < 4:
        return 0, 0, 0
    first = rank - rank % _RELAY_SIZE
    eligible = len(destinations) >= 4
    if not eligible and first != rank:
        return 0, 0, 0
    predicted = set()
    for row in range(first, count, size):
        end = min(count, row + min(_RELAY_SIZE, size-first))
        predicted.update(range(row*writers//count, (end-1)*writers//count+1))
    credit = len(predicted.intersection(destinations) - {rank}) if eligible else 0
    return int(eligible), credit, len(predicted) if rank == first else 0


def _uniform_frame(frame, keys, primary):
    for key in keys:
        bits = np.asarray(frame[key])[primary].astype('<f8', copy=False).view('<u8')
        if not np.all(bits == bits[0]):
            return False
    return True


def _bucket(rank, size, count):
    # Fixed slots alias the stripe rotation (e.g. every eighth group
    # hits the same one of four stripes). Rotate within each half-cycle
    # to spread leaders while limiting displacement of selected groups.
    cycle, slot = divmod(rank // _RELAY_SIZE, _RELAY_BUCKETS)
    # _relay_row uses the first source in each group. Even a short
    # last stripe can reach every group start. With a common stripe
    # count and coprime stride, fixed slots already visit every stripe.
    stripes, tail = divmod(count, size)
    last_start = ((size - 1) // _RELAY_SIZE) * _RELAY_SIZE
    if tail > last_start:
        stripes += 1
        tail = 0
    if not tail and gcd(stripes, _RELAY_BUCKETS) == 1:
        return slot
    half = _RELAY_BUCKETS // 2
    return (slot // half)*half + (slot + cycle) % half


def _route_vote(vote, rank, size, count, writers, destinations, stride, implicit, uniform):
    """Charge the first hop and bound the second by uncompressed rows."""
    n = sum(destinations.values())
    eligible, credit, cost = _relay_vote(rank, size, count, writers, destinations if n <= _RELAY_ROWS else ())
    local = destinations.get(rank, 0)
    vote[4] = eligible
    vote[5] = (n-local)*(stride+8)
    first = rank - rank % _RELAY_SIZE
    slot = 8 + 2*_bucket(rank, size, count)
    vote[slot] = credit - cost - 1
    if eligible:
        leader = _relay_row(first, size, count)*writers//count
        if leader != rank:
            first_hop = (stride+8 if uniform else n*stride) + (0 if implicit else 8*n)
            vote[slot+1] = max(0, first_hop + (local-destinations.get(leader, 0))*(stride+8))


def _relay_mask(size, totals):
    """Choose the highest guaranteed packet saving within the byte budget."""
    if 4*int(totals[4]) < 3*size:
        return 0
    budget = int(totals[5])//_RELAY_DIVISOR
    # Eight buckets keep the exact subset search small, independent of job size.
    options = [(0, 0, 0)]
    for i in range(_RELAY_BUCKETS):
        gain, cost = map(int, totals[8+2*i:10+2*i])
        if gain > 0:
            options += [(g+gain, b-cost, mask | (1 << i)) for g,b,mask in options
                        if cost-b <= budget]
    return max(options)[2]


def _via_relay(mask, rank, size, count):
    return bool(mask & (1 << _bucket(rank, size, count)))


def _relay_row(first, size, count):
    """Rotate across stripes so one actual output range retains its own rows."""
    stripe = (first // _RELAY_SIZE) % (1 + (count-1-first)//size)
    return first + stripe*size


def _relay_groups(rank, size, count, writers):
    """Invert the mapping from just this writer's interval, including a short tail."""
    if rank >= writers:
        return
    start, stop = _range(rank, count, writers)
    for base in range(start//size*size, stop, size):
        low = max(0, start-base)
        for first in range((low+_RELAY_SIZE-1)//_RELAY_SIZE*_RELAY_SIZE, min(size, stop-base), _RELAY_SIZE):
            if _relay_row(first, size, count) == base + first:
                yield range(first, min(first+_RELAY_SIZE, size))


def _stripe_ids(source, size, count):
    return np.arange(source, count, size, dtype=np.int64)


def _relay_ids(indices):
    """Consecutive rows need only the start. Payload shape carries the length."""
    if len(indices) > 1 and np.all(np.diff(indices) == 1):
        return int(indices[0])
    return indices


def _pack_relay_values(block):
    """Send one bit-identical row, or just its count for positive zero."""
    if len(block) < 2:
        return block
    row = block[0].tobytes()
    if block[-1].tobytes() != row:
        return block
    # Compare the interior as bits, including the sign of zero.
    if len(block) > 2:
        interior = block[1:-1]
        if block.nbytes <= 4096:
            if interior.tobytes() != row*(len(block)-2):
                return block
        elif not np.all(interior.view('<u8') == block[0].view('<u8')):
            return block
    body = struct.pack('<I', len(block)) + (b'' if row == bytes(len(row)) else row)
    return body + struct.pack('<I', crc32(body))


def _unpack_relay_values(payload, columns):
    width = columns*24
    if len(payload) not in (8, 8+width) or crc32(payload[:-4]) != struct.unpack_from('<I', payload, len(payload)-4)[0]:
        raise ValueError('damaged representative checkpoint row')
    rows, = struct.unpack_from('<I', payload)
    if not 2 <= rows <= _RELAY_SIZE*_RELAY_ROWS or not 0 < rows*width <= _PACKET:
        raise ValueError('invalid representative checkpoint size')
    raw = payload[4:-4] if len(payload) > 8 else bytes(width)
    return np.frombuffer(raw*rows, dtype='<f8').reshape(rows, 1, columns, 3)


def _relay_packets(grouped, begin, columns, count, writers, size, rank):
    if not grouped:
        return
    rows, blocks = [], []
    for source, (ids, t, values) in grouped:
        if ids is None:
            ids = _stripe_ids(source, size, count)
        if isinstance(values, bytes):
            values = _unpack_relay_values(values, columns)
        if t != begin or values.shape != (len(ids), 1, columns, 3):
            raise ValueError('invalid checkpoint relay slice')
        rows.append(ids)
        blocks.append(values)
    indices = np.concatenate(rows)
    block = np.concatenate(blocks)
    if len(np.unique(indices)) != len(indices):
        raise ValueError('duplicate checkpoint frame rows in relay')
    destinations = indices * writers // count
    for dest in np.unique(destinations):
        selected = destinations == dest
        values = block[selected]
        if dest != rank:
            values = _pack_relay_values(values)
        yield int(dest), (_relay_ids(indices[selected]), begin, values)


def plan_frames(response, frames, step):
    """Check the declaration and choose a common route in one collective."""
    comm = response.context.solver_comm
    plan = token = error = None
    voting = comm.size >= _RELAY_SIZE and hasattr(comm, 'Allreduce')
    vote = np.zeros(8+2*_RELAY_BUCKETS, dtype=np.int64) if voting else None
    try:
        header = [] if isinstance(frames, CheckpointHistory) else frames
        sampled = getattr(frames, 'sample_steps', None)
        if sampled is not None:
            if frames.accepted != step or len(sampled) != len(frames):
                raise ValueError('checkpoint sample count mismatch')
            step = len(frames)
        if frames is not None and len(frames) != step:
            raise ValueError('checkpoint frame count mismatch')
        if frames:
            count = len(response.context.plan.point_ids)
            primary = _history_primary(response, count)
            if isinstance(frames, CheckpointHistory):
                if frames.rows != len(response._owned_rows):
                    raise ValueError('invalid checkpoint frame arrays')
                keys = list(frames.keys)
                if frames._regular is not None and step >= 3:
                    metadata = frames._regular
                else:
                    clocks = frames.metadata()
                    _validate_metadata(keys, clocks)
                    metadata = _compact_metadata(clocks, []) or list(clocks)
            else:
                keys = [k for k in _FRAME_ARRAYS if k in frames[0]]

                for frame in frames:
                    if [k for k in _FRAME_ARRAYS if k in frame] != keys:
                        raise ValueError('inconsistent checkpoint frame columns')
                    for key in keys:
                        array = np.asarray(frame[key])
                        if (array.shape != (len(response._owned_rows), 3) or array.dtype.kind not in 'iuf'
                                or not np.isfinite(array).all()):
                            raise ValueError('invalid checkpoint frame arrays')
                _validate_metadata(keys, ({k: v for k, v in f.items() if k not in keys} for f in frames))
                metadata = _compact_metadata(frames, keys)
                if metadata is None:
                    metadata = [{k: v for k, v in f.items() if k not in keys} for f in frames]
            ranks = response.context.group.ranks
            header = dict(schema=_SCHEMA, points=count, columns=keys, frames=metadata)
            if isinstance(metadata, dict):
                header.update(schema=_COMPACT, steps=step)
            if isinstance(frames, CheckpointHistory) and frames.published:
                previous, layout, _ = frames.published
                # Changing the divisor moves every point range. Keep the published
                # ranges while appending, even across multiple size thresholds.
                prior = layout['writers'] if layout else None
                if (prior and 0 < previous < step and layout['points'] == count
                        and layout['columns'] == keys and len(prior) <= min(comm.size, count)
                        and list(ranks[:len(prior)]) == prior):
                    header['writers'] = prior.copy()
                    header['segment_ends'] = layout.get('segment_ends', [previous]) + [step]
            if 'writers' not in header:
                writers = _fresh_writer_count(count, comm.size, step, len(keys))
                header['writers'] = list(ranks[:writers])
            plan = header, primary
            if voting:
                writers = len(header['writers'])
                implicit = uniform = False
                destinations = {}
                if 4 <= len(primary) <= _RELAY_ROWS:
                    ids = response._owned_rows[primary].astype(np.int64, copy=False)
                    targets = ids*writers//count
                    from collections import Counter
                    destinations = Counter(map(int, targets))
                    if len(destinations) >= 4 and comm.size <= count <= comm.size*_RELAY_ROWS:
                        implicit = np.array_equal(ids, _stripe_ids(comm.rank, comm.size, count))
                        if isinstance(frames, CheckpointHistory):
                            uniform = frames._uniform_rows
                        else:
                            uniform = _uniform_frame(frames[-1], keys, primary)
                _route_vote(vote, comm.rank, comm.size, count, writers, destinations,
                            24*len(keys), implicit, uniform)
                if not destinations:
                    # Direct-only sources contribute to the budget in bounded chunks.
                    remote = len(primary)
                    if comm.rank < writers:
                        lo, hi = _range(comm.rank, count, writers)
                        for offset in range(0, len(primary), 4096):
                            rows = response._owned_rows[primary[offset:offset+4096]]
                            remote -= int(np.count_nonzero((rows >= lo) & (rows < hi)))
                    vote[5] = remote*(24*len(keys)+8)
        declaration = header if sampled is None else (sampled, header)
        token = hashlib.sha256(json.dumps(declaration, sort_keys=True, allow_nan=False).encode()).digest()
    except Exception as exc:
        error = exc
    if voting:
        # Only rank zero contributes the digest. SUM preserves all 256 bits
        # and also collects the routing counts, including on local failure.
        if comm.rank == 0 and token is not None:
            vote[:4] = np.frombuffer(token, dtype='<i8')
        vote[7] = int(error is not None)
        total = np.empty_like(vote)
        comm.Allreduce(vote, total)
        reference = total[:4].astype('<i8', copy=False).tobytes()
        relay = _relay_mask(comm.size, total)
        if total[7] and error is None:
            raise ValueError('checkpoint frame declarations differ')
    else:
        reference = comm.bcast(token, root=0)
        relay = False
    if error is not None:
        raise error
    if reference != token:
        raise ValueError('checkpoint frame declarations differ')
    if plan is None:
        return None
    return (*plan, (relay, implicit, uniform) if relay else None)


def _packets(rows, primary, frames, keys, writers, count, begin=0):
    # Bound both the row and time axes, even for a single long trajectory.
    width = max(1, _PACKET // (24 * len(keys)))
    if isinstance(frames, CheckpointHistory):
        # Read each time record once, including on owners with no primary rows.
        span = min(128, max(1, width // max(1, len(rows))))
        for start in range(begin, len(frames), span):
            chunk = [frames[i] for i in range(start, min(start + span, len(frames)))]
            for dest, (indices, t, block) in _packets(rows, primary, chunk, keys, writers, count):
                yield dest, (indices, start + t, block)
        return
    batch = max(1, width // len(frames))
    for start in range(0, len(primary), batch):
        offsets = primary[start:start+batch]
        indices = rows[offsets].astype(np.int64, copy=False)
        destinations = indices * writers // count
        for dest in np.unique(destinations):
            select = destinations == dest
            local = offsets[select]
            span = max(1, width // len(local))
            for t in range(0, len(frames), span):
                block = np.empty((len(local), min(span, len(frames)-t), len(keys), 3), dtype='<f8')
                for j, frame in enumerate(frames[t:t+span]):
                    for k, key in enumerate(keys):
                        block[:, j, k] = np.asarray(frame[key])[local]
                if not np.isfinite(block).all():
                    raise ValueError('nonfinite checkpoint frame conversion')
                yield int(dest), (indices[select], t, block)


def _range(i, count, writers):
    return (i*count + writers-1)//writers, ((i+1)*count + writers-1)//writers


def _part_path(path, index):
    return path if not index else path.with_name(f'{path.stem}-part-{index}.bin')


def _prefixes(evidence):
    return evidence if isinstance(evidence, tuple) else (evidence,)


def _part_sizes(size, cut):
    # Seal the initial segment even if its last part is short. Subsequent
    # checkpoints share all full parts and copy at most one writable tail.
    for length in (cut, size-cut):
        for offset in range(0, length, _PART_BYTES):
            yield min(_PART_BYTES, length-offset)


def _parts_available(evidence, size, name, cut=0):
    parts = _prefixes(evidence)
    sizes = tuple(_part_sizes(size, cut))
    return (len(parts) == len(sizes) and
            all(_available(p) and p.path.name == _part_path(name, i).name
                and p.stamp[2] == sizes[i] for i, p in enumerate(parts)))


def _share_part(state, previous, part, links):
    source = previous.path
    info = source.lstat()
    if not S_ISREG(info.st_mode) or info.st_nlink != 1 or _frame_stamp(source)[:4] != previous.stamp[:4]:
        raise ValueError('changed checkpoint history source')
    try:
        os.link(source, part, follow_symlinks=False)
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.ENOSYS, errno.EMLINK):
            raise
        state.seed(part, previous)
        return
    if part.lstat().st_nlink != 2 or _frame_stamp(part)[:4] != previous.stamp[:4]:
        raise ValueError('invalid shared checkpoint history part')
    links.append((part, source, _frame_stamp(part)))
    # Link creation changes ctime. Rehash the bytes against the saved SHA256.
    state.payload = part
    state.prefix = previous
    state.suffix = b''
    state._clone = state._sealed = None


class _PartStream:
    """A seekable logical shard with one open descriptor, including on random writes."""
    def __init__(self, path, size, written=None, previous=None, *, cut=0):
        if not 0 <= cut <= size:
            raise ValueError('invalid checkpoint history boundary')
        self.cut = cut
        self.cut_parts = (cut+_PART_BYTES-1)//_PART_BYTES
        self.readonly = set()
        self.path, self.size = path, size
        self.position = 0
        self.index = self.stream = None
        self.writing = written is not None
        self.parts = {}
        prior = _prefixes(previous) if previous is not None else ()
        if isinstance(written, FrameFiles):
            written.parts = self.parts
            if cut and written.links is not None:
                parent = path.parent.lstat()
                written.link_directory = (parent.st_dev, parent.st_ino)
        for i, length in enumerate(_part_sizes(size, cut)):
            part = _part_path(path, i)
            if not self.writing:
                info = part.lstat()
                if not S_ISREG(info.st_mode) or info.st_size != length:
                    raise ValueError('invalid checkpoint frame extent')
                continue
            state = FrameFiles()
            state.expected_size = length
            if cut and i < len(prior) and prior[i].stamp[2] == length:
                self.readonly.add(i)
                if written.links is None:
                    # Outside a scheduled session there is no paired receipt.
                    state.seed(part, prior[i])
                else:
                    _share_part(state, prior[i], part, written.links)
            else:
                state.seed(part, prior[i] if i < len(prior) else None)
            if i >= len(prior):
                with part.open('xb'):
                    pass
            # Completed parts are never reopened for writing. Their clone
            # stamps still have to match at checksum time.
            state._sealed = state._clone
            self.parts[part] = state
            written.append(part.name)

    def tell(self):
        return self.position

    def seek(self, position):
        if not 0 <= position <= self.size:
            raise ValueError('invalid checkpoint frame position')
        self.position = position

    def close(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                if self.writing:
                    self.parts[_part_path(self.path, self.index)].finish_append(stream)
            finally:
                stream.close()

    def _chunks(self, length):
        if length < 0 or length > self.size-self.position:
            raise ValueError('invalid checkpoint frame span')
        while length:
            if self.position < self.cut:
                index, offset = divmod(self.position, _PART_BYTES)
                length_limit = self.cut-self.position
            else:
                index, offset = divmod(self.position-self.cut, _PART_BYTES)
                index += self.cut_parts
                length_limit = self.size-self.position
            if index in self.readonly:
                raise ValueError('attempt to modify sealed checkpoint history')
            if self.stream is None or index != self.index:
                self.close()
                part = _part_path(self.path, index)
                self.index = index
                self.stream = part.open('r+b' if self.writing else 'rb')
                if self.writing and self.cut and os.fstat(self.stream.fileno()).st_nlink != 1:
                    self.stream.close()
                    self.stream = None
                    raise ValueError('checkpoint history tail must be private')
                if self.writing:
                    state = self.parts[part]
                    state._clone = state._sealed
                    state._sealed = None
                    state.begin_append(self.stream)
            if self.stream.tell() != offset:
                self.stream.seek(offset)
            n = min(length, _PART_BYTES-offset, length_limit)
            yield n
            self.position += n
            length -= n

    def write(self, values):
        data = memoryview(values).cast('B')
        for n in self._chunks(len(data)):
            if self.stream.write(data[:n]) != n:
                raise OSError('short checkpoint frame write')
            data = data[n:]
        return values.nbytes

    def read(self, length):
        chunks = []
        for n in self._chunks(length):
            chunk = self.stream.read(n)
            if len(chunk) != n:
                raise ValueError('short checkpoint frame read')
            chunks.append(chunk)
        return b''.join(chunks)


def write_frames(root, response, frames, plan, written):
    """Write disjoint ranges. Drain sends on error before the checkpoint vote."""
    header, primary, decision = plan
    relay, implicit, uniform = decision or (0, False, False)
    comm = response.context.solver_comm
    keys, count = header['columns'], header['points']
    writers = len(header['writers'])
    error = stream = None
    begin = 0
    sealed = False
    if 'segment_ends' in header:
        prior_layout = frames.published[1]
        sealed = prior_layout.get('schema') == _SEALED
        from ._direct_response import field_any
        missing = not isinstance(written, FrameFiles)
        if not missing and comm.rank < writers:
            a, b = _range(comm.rank, count, writers)
            prior_size = (b-a)*frames.published[0]*24*len(keys)
            name = root / ('frames-%d.bin' % header['writers'][comm.rank])
            cut = (b-a)*header['segment_ends'][0]*24*len(keys) if sealed else 0
            missing = not _parts_available(frames.published[2], prior_size, name, cut)
        if field_any(comm, missing):
            sealed = False
            del header['segment_ends']
            relay = False  # The vote covered the previous writer ranges.
            writers = _fresh_writer_count(count, comm.size, len(frames), len(keys))
            header['writers'] = list(response.context.group.ranks[:writers])
        else:
            begin = header['segment_ends'][-2]
            header['schema'] = _SEGMENTED
            if written.scheduled and len(header['segment_ends']) == 2:
                # Probe once per layout on the same mount. No old data is
                # copied by the probe. Agree before choosing the disk format.
                unavailable = False
                if comm.rank == 0:
                    from tempfile import TemporaryDirectory
                    try:
                        with TemporaryDirectory(dir=root) as tmp:
                            source = _prefixes(frames.published[2])[0].path
                            unavailable = not _copy_private(source, Path(tmp)/'probe', probe=True)
                    except Exception as exc:
                        error = exc
                sealed = field_any(comm, unavailable)
    start, stop = _range(comm.rank, count, writers)
    stride = 24 * len(keys)
    if sealed:
        header.update(schema=_SEALED, part_bytes=_PART_BYTES)
    elif ((count+writers-1)//writers)*len(frames)*stride > _PART_BYTES:
        header.update(schema=_PARTITIONED, part_bytes=_PART_BYTES)
    try:
        if comm.rank < writers:
            name = 'frames-%d.bin' % header['writers'][comm.rank]
            progress = np.full(stop-start, begin, dtype=np.int64)
            size = (stop-start)*len(frames)*stride
            prior = frames.published[2] if begin else None
            if sealed or size > _PART_BYTES:
                cut = (stop-start)*header['segment_ends'][0]*stride if sealed else 0
                stream = _PartStream(root / name, size, written, prior, cut=cut)
            else:
                if isinstance(written, FrameFiles) and isinstance(frames, CheckpointHistory):
                    written.seed(root / name, prior)
                stream = (root / name).open('r+b' if begin else 'xb')
                if begin:
                    written.begin_append(stream)
                written.append(name)
    except Exception as exc:
        error = exc

    # Only one appended time slice can be combined without reordering times.
    # Bound each relay to 32 sources and at most 32 rows per source.
    if len(frames)-begin != 1 or _RELAY_SIZE*_RELAY_ROWS*stride > _PACKET:
        relay = 0
    request = packet = None
    via = False
    if _via_relay(relay, comm.rank, comm.size, count):
        first = comm.rank - comm.rank % _RELAY_SIZE
        leader = _relay_row(first, comm.size, count)*writers//count
        try:
            via = _scattered(response._owned_rows, primary, writers, count)
            if via:
                (_, packet), = _packets(response._owned_rows, primary, frames, keys, 1, count, begin)
                ids, t, values = packet
                if np.array_equal(ids, _stripe_ids(comm.rank, comm.size, count)):
                    # An empty notice is None, distinct from a packet with implicit ids.
                    ids = None
                if leader != comm.rank:
                    values = _pack_relay_values(values)
                    if (implicit and ids is not None) or (uniform and not isinstance(values, bytes)):
                        raise ValueError('checkpoint relay estimate changed')
                packet = (ids, t, values)
        except Exception as exc:
            packet = None
            error = exc
        # Post before receiving, including a null notice on failure or direct
        # routing. Each writer knows its sources, so no relay barrier is needed.
        if leader != comm.rank:
            request = comm.issend(packet, dest=leader, tag=_RELAY_TAG)

    def outgoing():
        nonlocal error
        if relay:
            for sources in _relay_groups(comm.rank, comm.size, count, writers):
                if not _via_relay(relay, sources.start, comm.size, count):
                    continue
                grouped = []
                for source in sources:
                    item = packet if source == comm.rank else comm.recv(source=source, tag=_RELAY_TAG)
                    if item is not None:
                        grouped.append((source, item))
                try:
                    yield from _relay_packets(grouped, begin, len(keys), count, writers, comm.size, comm.rank)
                except Exception as exc:
                    # Later groups must still be drained on a rejected batch.
                    error = exc
        if not via:
            try:
                yield from _packets(response._owned_rows, primary, frames, keys, writers, count, begin)
            except Exception as exc:
                error = exc

    try:
        messages = (_sparse_messages(comm, outgoing(), _TAG) if comm.size > 1 else outgoing())
        for _, (indices, t, block) in messages:
            if error is not None:
                continue
            try:
                if isinstance(block, bytes):
                    if not relay or t != begin:
                        raise ValueError('unexpected representative checkpoint packet')
                    block = _unpack_relay_values(block, len(keys))
                    if type(indices) is not int and len(indices) != len(block):
                        raise ValueError('representative checkpoint row count differs')
                if type(indices) is int:
                    if (not relay or indices < start or indices + len(block) > stop
                            or block.shape != (len(block), 1, len(keys), 3) or t != begin):
                        raise ValueError('invalid contiguous checkpoint relay range')
                    indices = np.arange(indices, indices + len(block), dtype=np.int64)
                if (stream is None or np.any(indices < start) or np.any(indices >= stop)
                        or np.any(progress[indices-start] != t) or t+block.shape[1] > len(frames)):
                    raise ValueError('duplicate or misrouted checkpoint frame rows')
                for row, values in zip(indices, block):
                    position = ((stop-start)*begin + (int(row)-start)*(len(frames)-begin) + t-begin)*stride
                    if stream.tell() != position:
                        stream.seek(position)
                    if stream.write(values) != values.nbytes:
                        raise OSError('short checkpoint frame write')
                progress[indices-start] += block.shape[1]
            except Exception as exc:
                error = exc
    finally:
        if request is not None:
            request.Wait()
        if stream is not None:
            try:
                if begin and error is None and not isinstance(stream, _PartStream):
                    written.finish_append(stream)
            finally:
                stream.close()
    if error is not None:
        raise error
    if stream is not None and np.any(progress != len(frames)):
        raise ValueError('incomplete checkpoint frame coverage')


def frame_header(root, comm):
    """Only the field leader opens the shared index, including on read failure."""
    packet = None
    if comm.rank == 0:
        try:
            packet = None, json.loads((root/'frames.json').read_text(encoding='utf-8'))
        except Exception as exc:
            packet = str(exc) or type(exc).__name__, None
    reason, history = comm.bcast(packet, root=0)
    if reason:
        raise ValueError(reason)
    return history


def read_frames(root, header, count, step, rows, field_ranks):
    """Read only selected global rows, preserving local order and empty shapes."""
    writers, keys = header['writers'], header['columns']
    if (header['points'] != count or not step
            or not isinstance(writers, list) or not 0 < len(writers) <= count
            or writers != list(field_ranks[:len(writers)])
            or any(type(i) is not int or i < 0 for i in writers) or len(set(writers)) != len(writers)):
        raise ValueError('invalid checkpoint frame index')
    ends = [step]
    sealed = header.get('schema') == _SEALED
    if sealed and 'segment_ends' not in header:
        raise ValueError('missing checkpoint frame segments')
    partitioned = sealed or header.get('schema') == _PARTITIONED
    if partitioned:
        if type(header.get('part_bytes')) is not int or header['part_bytes'] != _PART_BYTES:
            raise ValueError('invalid checkpoint frame part size')
        schema = _SEGMENTED if 'segment_ends' in header else (_COMPACT if isinstance(header['frames'], dict) else _SCHEMA)
        header = dict(header, schema=schema)
    elif 'part_bytes' in header:
        raise ValueError('unexpected checkpoint frame part size')
    if header.get('schema') == _SEGMENTED:
        ends = header.get('segment_ends')
        if (not isinstance(ends, list) or len(ends) < 2 or ends[-1] != step
                or any(type(end) is not int or end <= 0 for end in ends)
                or any(a >= b for a, b in zip(ends, ends[1:]))):
            raise ValueError('invalid checkpoint frame segments')
        header = dict(header, schema=_COMPACT if isinstance(header['frames'], dict) else _SCHEMA)
    elif 'segment_ends' in header:
        raise ValueError('unexpected checkpoint frame segments')
    result = list(_metadata(header, step))
    _validate_metadata(keys, result)
    selected = np.arange(count) if rows is None else np.asarray(rows)
    if (selected.ndim != 1 or selected.dtype.kind not in 'iu'
            or np.any(selected < 0) or np.any(selected >= count)):
        raise ValueError('invalid checkpoint frame selection')
    arrays = np.empty((step, len(keys), len(selected), 3))
    for j, frame in enumerate(result):
        if header['schema'] == _SCHEMA:
            frame = result[j] = frame.copy()
        frame.update({key: arrays[j, k] for k, key in enumerate(keys)})
    order = np.argsort(selected)
    cursor = 0
    while cursor < len(order):
        owner = int(selected[order[cursor]]) * len(writers) // count
        start, stop = _range(owner, count, len(writers))
        limit = cursor + 1
        while limit < len(order) and int(selected[order[limit]]) < stop:
            limit += 1
        path = root / ('frames-%d.bin' % writers[owner])
        size = (stop-start)*step*len(keys)*24
        if sealed or (partitioned and size > _PART_BYTES):
            cut = (stop-start)*ends[0]*len(keys)*24 if sealed else 0
            source = closing(_PartStream(path, size, cut=cut))
        else:
            info = path.lstat()
            if not S_ISREG(info.st_mode) or info.st_size != size:
                raise ValueError('invalid checkpoint frame extent')
            source = path.open('rb')
        with source as stream:
            begin = 0
            for end in ends:
                _read_segment(stream, arrays[begin:end], selected, order[cursor:limit],
                              start, (stop-start)*begin*len(keys)*24)
                begin = end
        cursor = limit
    return result


def _read_segment(stream, arrays, selected, order, start, base):
    steps, columns = arrays.shape[:2]
    stride = steps * columns * 24
    cursor = 0
    while cursor < len(order):
        row = int(selected[order[cursor]])
        # Bound extra reads over gaps to 4 KiB and half the requested payload.
        end = cursor + 1
        last = row
        while end < len(order):
            candidate = int(selected[order[end]])
            span = candidate - row + 1
            extra = span - (end - cursor + 1)
            if (span * stride > _READ_BYTES or extra * stride > 4096
                    or 2 * extra > end - cursor + 1):
                break
            last = candidate
            end += 1
        position = base + (row-start)*stride
        if stream.tell() != position:
            stream.seek(position)
        length = last - row + 1
        block = np.frombuffer(stream.read(length * stride), dtype='<f8').reshape(length, steps, columns, 3)
        for i in order[cursor:end]:
            values = block[int(selected[i]) - row]
            if not np.isfinite(values).all():
                raise ValueError('invalid checkpoint frame arrays')
            arrays[:, :, i, :] = values
        cursor = end

"""Batched accepted A/c and current observations. Publish from the MPI supervisor."""
from contextlib import contextmanager
import argparse
import os
import stat
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile

_FILES = {
    "raw-and-applied-Ac.csv": "step,Ax_raw,Ay_raw,Az_raw,Ax,Ay,Az",
    "raw-and-feedback-J.csv": "step,Jx_raw,Jy_raw,Jz_raw,Jx,Jy,Jz",
}
_ROW = struct.Struct("<Q6d")
_RECEIPT = "observations-job.json"
# Successful notifications are idempotent. No event reopens failed/unknown jobs.
_TRANSITIONS = {
    "pending": {"success": "success", "failure": "failed", "retry": "pending"},
    "success": {"success": "success", "failure": "failed", "retry": "success"},
    "failed":  dict.fromkeys(("success", "failure", "retry"), "failed"),
    "unknown": {"success": "unknown", "failure": "failed", "retry": "unknown"},
}


def _integer(n):
    if type(n) is not int or not 0 < n < 2**64:
        raise ValueError("positive integer step required")
    return n


def _local(path):
    folder = Path(path).resolve()
    for part in folder.parts:
        if part.lower().startswith(("onedrive", "cloudstorage", "icloud drive")):
            raise ValueError("use local scratch outside cloud sync")
    return folder


def _points(ids):
    ids = tuple(ids)
    if any(type(p) is not int for p in ids) or tuple(sorted(set(ids))) != ids:
        raise ValueError("expected unique ascending point IDs")
    return ids


def _header(header, ids):
    return header.replace("step,", "step,point_id,") if ids else header


def _check(folder, record, names=_FILES):
    """One sequential read per owned CSV, covering exact bytes and decoded rows."""
    first, last = record["first"], record["last"]
    ids = record.get("points", ())
    for name in names:
        header = _FILES[name]
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing regular file {name}")
        check = hashlib.sha256()
        with path.open("rb") as stream:
            line = stream.readline()
            digest = hashlib.sha256(line)
            if line != (_header(header, ids) + "\n").encode("ascii"):
                raise ValueError(f"invalid header in {name}")
            for step, point in ((s, p) for s in range(first, last + 1) for p in ids or (None,)):
                line = stream.readline()
                digest.update(line)
                fields = line.split(b",")
                if ids and (len(fields) != 8 or fields.pop(1) != str(point).encode()):
                    raise ValueError(f"missing or unordered point {point} at step {step}")
                if (not line.endswith(b"\n") or len(fields) != 7
                        or fields[0] != str(step).encode("ascii")):
                    raise ValueError(f"{name} missing, duplicated or unordered step {step}")
                values = tuple(map(float, fields[1:]))
                if not all(map(math.isfinite, values)):
                    raise ValueError(f"{name} nonfinite step {step}")
                check.update(_ROW.pack(step, *values))
            if stream.read(1):
                raise ValueError(f"extra rows in {name}")
        if check.hexdigest() != record["binary64"][name]:
            raise ValueError(f"{name} binary64 values differ")
        if digest.hexdigest() != record["sha256"][name]:
            raise ValueError(f"{name} CSV bytes differ")


def _triple(value):
    import numpy as np
    a = np.asarray(value)
    if a.shape != (3,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("expected finite real Cartesian current (3,)")
    return a


def _encode(step, point, raw, used, digest, buffer):
    prefix = str(step) if point is None else f"{step},{point}"
    if len(raw) != 3 or len(used) != 3:
        raise ValueError("Cartesian triples required")
    values = tuple(map(float, (*raw, *used)))
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite observation")
    digest.update(_ROW.pack(step, *values))
    buffer.extend((prefix + "," + ",".join(format(x, ".17g") for x in values) + "\n").encode("ascii"))


def _write(path, buf, new, digest):
    with path.open("xb" if new else "ab") as stream:
        if stream.write(buf) != len(buf):
            raise OSError("short observation write")
    digest.update(buf)
    buf.clear()


class ObservationCSV:
    """Local, bounded buffers. first and last are inclusive absolute step numbers."""

    def __init__(self, scratch, last, *, first=1, interval=128, points=()):
        self.points = _points(points)
        self._index = 0
        self.first = _integer(first)
        self.last = _integer(last)
        self.interval = _integer(interval)
        if first > last:
            raise ValueError("empty observation range")
        self.folder = Path(tempfile.mkdtemp(prefix="aj-", dir=_local(scratch)))
        self._next = first
        self._open = True
        self._buffers = {name: bytearray((_header(header, self.points)+"\n").encode("ascii"))
                         for name, header in _FILES.items()}
        self._values = {name: hashlib.sha256() for name in _FILES}
        self._bytes = {name: hashlib.sha256() for name in _FILES}
        self._new = True

    def append(self, step, raw_A, applied_A, raw_J, feedback_J, *, point=None):
        if not self._open:
            raise ValueError("observation writer closed or failed")
        self._open = False
        if _integer(step) != self._next or step > self.last:
            raise ValueError("missing, duplicated or unordered observation step")
        expected = self.points[self._index] if self.points else None
        if point != expected:
            raise ValueError("missing or unordered point")
        for name, (raw, used) in zip(_FILES, ((raw_A, applied_A), (raw_J, feedback_J))):
            raw, used = _triple(raw), _triple(used)
            _encode(step, point, raw, used, self._values[name], self._buffers[name])
        if self.points:
            self._index = (self._index + 1) % len(self.points)
            if self._index:
                self._open = True
                return
        self._next += 1
        if (self._next - self.first) % self.interval == 0:
            self._flush()
        self._open = True

    def _flush(self):
        for name, buf in self._buffers.items():
            if buf:
                _write(self.folder/name, buf, self._new, self._bytes[name])
        self._new = False

    def finish(self):
        """Seal the local files only after the last accepted step."""
        if not self._open or self._next != self.last + 1:
            raise ValueError("incomplete or closed observation writer")
        self._open = False
        self._flush()
        record = {
            "first": self.first,
            "last": self.last,
            "binary64": {k: h.hexdigest() for k, h in self._values.items()},
            "sha256": {k: h.hexdigest() for k, h in self._bytes.items()},
        }
        if self.points:
            record["points"] = self.points
        _check(self.folder, record)
        _seal(self.folder, record)
        return self.folder


def _store(stream, record, state):
    data = json.dumps(dict(record, state=state), sort_keys=True, allow_nan=False).encode("ascii")
    stream.seek(0)
    stream.truncate()
    if stream.write(data) != len(data):
        raise OSError("short observation state write")
    stream.flush()
    os.fsync(stream.fileno())
    return data


def _seal(folder, record):
    _validate_metadata(record)
    with (folder/_RECEIPT).open("xb") as stream:
        _store(stream, record, "pending")


def _job_info(path):
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise RuntimeError("missing observation job state") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise RuntimeError("invalid observation state file")
    return info


@contextmanager
def _open_job(folder):
    path = folder/_RECEIPT
    info = _job_info(path)
    with path.open("r+b", buffering=0) as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise RuntimeError("observation state replaced on open")
        yield stream


def _same_job(stream):
    if not os.path.samestat(os.fstat(stream.fileno()), _job_info(Path(stream.name))):
        raise RuntimeError("observation state replaced")


@contextmanager
def _job_lock(stream):
    # Keep the descriptor pinned across copying, but allow revocation in between.
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX)
    try:
        _same_job(stream)
        yield
    finally:
        if os.name == "nt":
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _unique_fields(items):
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError("duplicate observation field")
    return fields


def _validate_metadata(record):
    """Shared contract for newly sealed and decoded observation metadata."""
    keys = {"first", "last", "binary64", "sha256"}
    if set(record) - {"points", "state"} != keys or _integer(record["first"]) > _integer(record["last"]):
        raise ValueError("invalid observation range or fields")
    if "points" in record:
        ids = record["points"]
        if not isinstance(ids, (list, tuple)) or not _points(ids):
            raise ValueError("invalid observation point list")
    for key in ("sha256", "binary64"):
        hashes = record[key]
        if not isinstance(hashes, dict) or hashes.keys() != _FILES.keys():
            raise ValueError("invalid observation file set")
        for value in hashes.values():
            if not isinstance(value, str) or len(value) != 64 or bytes.fromhex(value).hex() != value:
                raise ValueError("invalid observation digest")


def _read_job(data):
    try:
        record = json.loads(data, object_pairs_hook=_unique_fields)
        state = record["state"]
        if state not in _TRANSITIONS:
            raise ValueError
        if len(record) != 1 or state not in ("failed", "unknown"):
            _validate_metadata(record)
        return state, record
    except (ValueError, TypeError, KeyError):
        return "unknown", {}


def _job(stream, event, expected=None, commit=None):
    """Transition and authorize under the same lock, including at final rename."""
    with _job_lock(stream):
        data = stream.read()
        state, record = _read_job(data)
        new = _TRANSITIONS[state][event]
        try:
            if new == "success":
                if expected is None:
                    _check(Path(stream.name).parent, record)
                elif data != expected:
                    raise RuntimeError("observation receipt changed during transfer")
            if new != state or not record:
                data = _store(stream, record, new)
        except Exception:
            _store(stream, record, "unknown")
            raise
        if event != "failure" and new != "success":
            raise RuntimeError(f"observation transfer denied: {new}")
        if commit is not None:
            _same_job(stream)
            commit()
        return data, record


def publish(source, destination):
    """Retry a previously authorized copy without reporting another job exit."""
    return _publish(_local(source), destination, "retry")


def _publish(source, destination, event):
    with _open_job(source) as stream:
        return _transfer(source, Path(destination), stream, event)


def _transfer(source, target, job, event):
    receipt, record = _job(job, event)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    # Build a sibling on the destination filesystem. A failed copy leaves
    # the requested name free for retries. Only our private staging tree is cleaned.
    with tempfile.TemporaryDirectory(prefix=".aj-transfer-", dir=target.parent) as temp:
        stage = Path(temp)
        for name in _FILES:
            with (source/name).open("rb") as reader, (stage/name).open("xb") as writer:
                shutil.copyfileobj(reader, writer)
        _check(stage, record)
        if (stage/_RECEIPT).write_bytes(receipt) != len(receipt) or (stage/_RECEIPT).read_bytes() != receipt:
            raise OSError("observation receipt copy failed")
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        # Let a failure notice revoke the grant during a long copy. Serialize
        # only the last check and atomic publication with other supervisors.
        _job(job, "retry", receipt, lambda: stage.rename(target))
    return target


def publish_after_job(scratch, destination, returncode):
    """Supervisor hook for an exclusive job scratch directory and one writer."""
    if type(returncode) is not int:
        raise RuntimeError("no successful job exit, keeping local observations")
    folders = list(_local(scratch).glob("aj-*"))
    if returncode != 0:
        # No candidate from this failed job may become publishable if
        # the scratch directory is subsequently reduced to a single folder.
        failures = []
        for folder in folders:
            if folder.is_symlink() or not folder.is_dir():
                continue
            try:
                with _open_job(folder) as stream:
                    _job(stream, "failure")
            except (OSError, RuntimeError, ValueError) as exc:
                failures.append(str(exc))
        if failures:
            raise RuntimeError(f"could not seal failed observations: {failures}")
        raise RuntimeError("failed MPI job, keeping local observations")
    if len(folders) != 1 or folders[0].is_symlink() or not folders[0].is_dir():
        raise ValueError("one local observation folder per job required")
    return _publish(folders[0], destination, "success")


class CoupledObservations:
    """Collective observer for accepted electronic endpoints on either E/H grid.

    Construct after restore. Call record once after each accepted step on every
    rank. No projection is performed. raw_current, if supplied, reads independent
    pre-projection values on material leaders (response, point, reduced_J).
    """

    def __init__(self, coupled, comm, scratch, last, *, interval=128, raw_current=None, replay_through=0):
        import numpy as np
        self.driver, self.comm = coupled, comm
        self.raw_current = raw_current
        self.count = 0
        self.error = None
        self.closed = False
        r = coupled.response
        c = r.context
        error = None
        spec = None
        try:
            if type(replay_through) is not int or replay_through < 0:
                raise ValueError("invalid replay checkpoint step")
            self.replay_left = max(0, replay_through - coupled.step_index)
            self.first = _integer(coupled.step_index + self.replay_left + 1)
            self.last = _integer(last)
            self.interval = _integer(interval)
            if self.first > last or r.failed or r.step_index != coupled.step_index or getattr(r, '_observe_aj', False):
                raise ValueError("invalid observation start")
            self.points = _points(c.plan.point_ids)
            # Limit the number of global rows buffered per file for large plans.
            self.interval = min(interval, max(1, 65536 // len(self.points)))
            spec = (self.first, last, self.interval, self.replay_left)
            self.material = c.group.role == 'material'
            if self.material:
                self.ids = c.group.point_ids if c.is_leader else ()
            else:
                points = c.plan.point_ids
                rows = coupled.current_rows
                self.ids = (points if c.is_leader else ()) if rows is None else tuple(points[i] for i in rows)
            self.data = np.empty((min(last-self.first+1, self.interval), len(self.ids),
                                  3 if self.material else 1, 3), dtype=np.float64)
        except Exception as exc:
            error = repr(exc)
        specs = comm.allgather((error, spec))
        for failure, other in specs:
            if failure or other != spec:
                raise ValueError(failure or "inconsistent observation range")
        # Use only writers sharing the scratch node. No shared filesystem required.
        from mpi4py import MPI
        node = comm.Split_type(MPI.COMM_TYPE_SHARED, key=comm.rank)
        try:
            local = node.allgather(comm.rank)
        finally:
            node.Free()
        self.writers = (0, comm.bcast(local[-1] if comm.rank == 0 else None, root=0))
        folder = None
        if comm.rank == 0:
            try:
                folder = Path(tempfile.mkdtemp(prefix="aj-", dir=_local(scratch)))
            except Exception as exc:
                error = repr(exc)
        self._agree(error)
        self.folder = comm.bcast(folder, root=0)
        self.digests = {name: (hashlib.sha256(), hashlib.sha256())
                        for name, rank in zip(_FILES, self.writers) if rank == comm.rank}
        r._observe_aj = True

    def _agree(self, error, root=0):
        error = self.comm.bcast(error, root=root)
        if error:
            self.close()
            raise RuntimeError(error)

    def close(self):
        self.closed = True
        r = self.driver.response
        r._observe_aj = False
        r._aj_current = None

    def record(self):
        if self.closed:
            raise ValueError("closed observations")
        r = self.driver.response
        if self.replay_left:
            expected = self.first - self.replay_left
            if r.failed or r.step_index != expected or self.driver.step_index != expected:
                self.error = "invalid replay step"
            self.replay_left -= 1
            return
        try:
            step = self.first + self.count
            if r.failed or r.step_index != step or self.driver.step_index != step or step > self.last:
                raise ValueError("unaccepted or unordered electronic step")
            block = self.data[self.count % self.interval]
            if self.ids and self.material:
                block[:, 0] = r._A
                for i, p in enumerate(self.ids):
                    block[i, 1] = r._adapters[p].A
                    j = r._aj_current[i]
                    block[i, 2] = _triple(j if self.raw_current is None else self.raw_current(r, p, j.copy()))
            elif self.ids:
                block[:, 0] = self.driver.J
        except Exception as exc:
            self.error = self.error or repr(exc)
        self.count += 1
        if self.count % self.interval == 0:
            self._flush(self.interval)

    def _packet(self, index, n):
        if not self.ids or not (self.material or index) or self.error:
            return self.error, None
        rows = self.data[:n]
        if self.material:
            rows = rows[:, :, :2] if index == 0 else rows[:, :, 2:]
        return None, (self.material, self.ids, rows)

    def _flush(self, n):
        # Both gathers precede formatting. Each writer can now proceed
        # independently without calling MPI from a worker thread.
        pending = []
        errors = [None, None]
        for i, root in enumerate(self.writers):
            parts = self.comm.gather(self._packet(i, n), root=root)
            if self.comm.rank == root:
                pending.append((i, parts))
        for i, parts in pending:
            try:
                self._write_batch(tuple(_FILES)[i], i, parts, n)
            except Exception as exc:
                errors[i] = repr(exc)
        for i, root in enumerate(self.writers):
            self._agree(errors[i], root)

    def _write_batch(self, name, index, parts, n):
        matter, field = {}, {}
        for failure, packet in parts:
            if failure:
                raise ValueError(failure)
            if packet is None:
                continue
            material, ids, data = packet
            target = matter if material else field
            for i, point in enumerate(ids):
                values = data[:, i]
                if point in target and (material or target[point].tobytes() != values.tobytes()):
                    raise ValueError(f"conflicting observation at point {point}")
                target[point] = values
        if (index and matter.keys() != field.keys()) or set(self.points) != matter.keys():
            raise ValueError("incomplete observation coverage")
        values, digest = self.digests[name]
        new = self.count == n
        buf = bytearray()
        if new:
            buf.extend((_header(_FILES[name], self.points) + "\n").encode("ascii"))
        for i in range(n):
            step = self.first + self.count - n + i
            for p in self.points:
                used = field[p][i, 0] if index else matter[p][i, 1]
                _encode(step, p, matter[p][i, 0], used, values, buf)
        _write(self.folder/name, buf, new, digest)

    def finish(self, *, stopped_at=None):
        """Allow a coordinated early checkpoint stop at the actual accepted step."""
        if self.closed:
            raise ValueError("closed observations")
        end = self.last if stopped_at is None else stopped_at
        if any(x != (self.count, end) for x in self.comm.allgather((self.count, end))) or not (
                self.first <= end <= self.last and self.first + self.count == end + 1):
            self.close()
            raise ValueError("incomplete observation range")
        if self.count % self.interval:
            self._flush(self.count % self.interval)
        error = folder = None
        record = dict(first=self.first, last=end, points=self.points, binary64={}, sha256={})
        for name, root in zip(_FILES, self.writers):
            pair = None
            if self.comm.rank == root:
                try:
                    pair = tuple(h.hexdigest() for h in self.digests[name])
                    record["binary64"][name], record["sha256"][name] = pair
                    _check(self.folder, record, (name,))
                except Exception as exc:
                    error = repr(exc)
            self._agree(error, root)
            record["binary64"][name], record["sha256"][name] = self.comm.bcast(pair, root=root)
        if self.comm.rank == 0:
            try:
                folder = self.folder
                _seal(folder, record)
            except Exception as exc:
                error = repr(exc)
        self.close()
        self._agree(error)
        return folder


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(publish(args.source, args.destination))


if __name__ == "__main__":
    main()

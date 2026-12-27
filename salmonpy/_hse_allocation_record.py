"""Write-once HSE resource record in a supervisor-owned shared directory."""
import hashlib
import os
from pathlib import Path
import tempfile

from .errors import RuntimeFailure


class AllocationRecord:
    """Reopen by the original resource directory. Only issue() creates a new one."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self._new = False

    @classmethod
    def issue(cls, root):
        record = cls(tempfile.mkdtemp(prefix="hse-", dir=root))
        record._new = True
        return record

    def verify(self, roster):
        path = self.directory / "roster"
        # A complete file becomes visible atomically. Concurrent first writers
        # must all verify the winning record, never replace or truncate it.
        if self._new:
            with tempfile.NamedTemporaryFile(dir=self.directory) as candidate:
                candidate.write(roster + hashlib.sha256(roster).digest())
                candidate.flush()
                os.fsync(candidate.fileno())
                try:
                    os.link(candidate.name, path)
                except FileExistsError:
                    pass
            self._new = False
        try:
            with path.open("rb") as stream:
                data = stream.read(65)
        except FileNotFoundError as exc:
            raise RuntimeFailure("persistent resource record missing") from exc
        if len(data) != 64 or hashlib.sha256(data[:32]).digest() != data[32:]:
            raise RuntimeFailure("persistent resource record corrupt")
        if data[:32] != roster:
            raise RuntimeFailure("persistent resource roster mismatch after restart")


def resource_binding(manager, context):
    """Stable lookup key independent of the caller's proposed record."""
    root = getattr(manager, "work_root", None)
    if root is None:
        return None
    name = getattr(context, "group_name", None)
    if name is None:
        name = getattr(getattr(context, "group", None), "name", None)
    key = hashlib.sha256(repr(name).encode()).hexdigest()
    return Path(root) / (".hse-allocation-" + key)


def _digest(value):
    return hashlib.sha256(os.fsencode(value)).digest()


def _claim(path, payload):
    """Publish a complete, checksummed claim without replacing a racing writer."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as candidate:
        candidate.write(payload + hashlib.sha256(payload).digest())
        candidate.flush()
        os.fsync(candidate.fileno())
        try:
            os.link(candidate.name, path)
        except FileExistsError:
            pass


def _read_claim(path, size):
    if path.is_symlink():
        raise RuntimeFailure(f"corrupt HSE resource binding (symbolic link) {path}")
    try:
        with path.open("rb") as stream:
            data = stream.read(size + 33)
    except FileNotFoundError:
        return None
    if len(data) != size + 32 or hashlib.sha256(data[:size]).digest() != data[size:]:
        raise RuntimeFailure(f"corrupt HSE resource binding {path}")
    return data[:size]


def check_binding(binding, selections, record, resource_dir=None, *, supervised=False):
    """Check the supervisor's stable resource and the work-root slot both ways."""
    # An explicit resource directory stays fixed even if the proposed record
    # is absent or belongs to another resource.
    directory = resource_dir
    if directory is None and record is not None and len(set(selections)) == 1:
        directory = record.directory
    resource = _digest(directory) if directory is not None else None
    reverse = directory / "binding" if directory is not None else None
    location = _digest(binding.parent) + _digest(binding.name)
    # Pin the original supervision requirement in both directions. Do not
    # silently downgrade a managed resource to a caller-selected record.
    mode = b"S" if resource_dir is not None else b"R"
    def read_bound(path, size):
        data = _read_claim(path, size + 1)
        if data is None:
            return None
        if data[:1] == b"S" and resource_dir is None:
            raise RuntimeFailure(f"supervisor resource_dir missing for {path}")
        if data[:1] not in (b"S", b"R"):
            raise RuntimeFailure(f"invalid HSE binding mode for {path}")
        return data[1:]

    expected = read_bound(binding, 32)
    prior = read_bound(reverse, 64) if reverse is not None else None
    if prior is not None and prior != location:
        changes = []
        if prior[:32] != location[:32]:
            changes.append("work root changed")
        if prior[32:] != location[32:]:
            changes.append("solver group changed")
        if expected is not None and expected != resource and resource_dir is None:
            changes.append(f"persistent record mismatch at ranks {list(range(len(selections)))}")
        raise RuntimeFailure(f"HSE resource {directory}: " + "; ".join(changes))

    enrolling = (record is not None and record._new and record.directory == directory
                 and all(path == str(directory) for path in selections))
    if expected is None:
        if directory is None and not any(selections):
            if supervised:
                raise RuntimeFailure(f"supervised HSE allocation identity unavailable: "
                                     f"no resource_dir, record or binding at {binding}")
            return  # Unmanaged, in-memory group.
        if not enrolling or (directory / "roster").exists():
            raise RuntimeFailure(f"missing HSE resource binding {binding}")
        _claim(binding, mode + resource)
        expected = read_bound(binding, 32)
        if expected is None:
            raise RuntimeFailure(f"missing HSE resource binding {binding}")

    missing = [i for i, path in enumerate(selections) if path is None]
    wrong = [i for i, path in enumerate(selections) if path is not None and _digest(path) != expected]
    reasons = []
    if prior is None and resource_dir is not None and not enrolling:
        reasons.append(f"missing HSE resource binding {reverse}")
    if missing:
        reasons.append(f"persistent record unspecified at ranks {missing}")
    if wrong:
        reasons.append(f"persistent record mismatch at ranks {wrong}")
    if reasons:
        raise RuntimeFailure(f"HSE resource {binding}: " + "; ".join(reasons))
    if expected != resource:
        raise RuntimeFailure(f"HSE resource binding belongs to another resource: {binding}")
    if prior is None and enrolling and not (directory / "roster").exists():
        _claim(reverse, mode + location)
        prior = read_bound(reverse, 64)
    if prior is None:
        raise RuntimeFailure(f"missing HSE resource binding {reverse}")
    if prior != location:
        raise RuntimeFailure(f"conflicting HSE resource binding {reverse}")

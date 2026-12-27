"""Independent byte-copy sealing, not checkpoint adoption or launch permission.

The store must be controlled by its caller. This library cannot establish OS
isolation, writer quiescence, checkpoint semantics or power-loss durability.
It never imports a solver, starts a process or registers a restart.
"""
from contextlib import contextmanager
try:
    import fcntl
except ImportError:
    fcntl = None
import hashlib
import json
import os
import re
import stat

from .errors import InputError

_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_SHA = re.compile(r"[0-9a-f]{64}")
_SUPPORTED = fcntl is not None and all(
    hasattr(os, name) for name in ("O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC", "O_NONBLOCK")
)
_DIR = (os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
_READ = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
         | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0))
_CHUNK = 1024 * 1024
_MANIFEST_LIMIT = 4 * 1024 * 1024


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False,
                       sort_keys=True, indent=2) + "\n").encode("utf-8")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError("duplicate sealed metadata key")
        result[key] = value
    return result


def _identifier(value):
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _names(names):
    if not isinstance(names, list) or not 0 < len(names) <= 1024:
        raise InputError("bounded registered artifact list required")
    for name in names:
        if not isinstance(name, str) or not 0 < len(name) <= 1024:
            raise InputError("invalid registered artifact name")
        parts = name.split("/")
        if (any(item in ("", ".", "..") for item in parts)
                or "\\" in name or "\x00" in name or len(parts) > 32
                or name == "manifest.json"):
            raise InputError("unsafe or reserved artifact name")
    if len(set(names)) != len(names):
        raise InputError("duplicate artifact name")
    return sorted(names)


def _open_dir(path):
    if not _SUPPORTED:
        raise InputError("POSIX no-follow sealing adapter unavailable")
    path = os.fspath(path)
    if (not isinstance(path, str) or not path.startswith("/")
            or ".." in path.split("/") or "\x00" in path):
        raise InputError("absolute non-traversing directory required")
    fd = os.open("/", _DIR)
    try:
        for part in path.split("/"):
            if part in ("", "."):
                continue
            child = os.open(part, _DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _child(parent, name, *, create=False):
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=parent)
        except FileExistsError:
            pass
    return os.open(name, _DIR, dir_fd=parent)


def _parent(root, name, *, create=False):
    parts = name.split("/")
    fd = os.dup(root)
    try:
        for part in parts[:-1]:
            child = _child(fd, part, create=create)
            os.close(fd)
            fd = child
        return fd, parts[-1]
    except BaseException:
        os.close(fd)
        raise


def _regular(root, name):
    parent, leaf = _parent(root, name)
    try:
        fd = os.open(leaf, _READ, dir_fd=parent)
    finally:
        os.close(parent)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise InputError("regular unlinked-from-aliases file required")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _signature(fd):
    value = os.fstat(fd)
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns,
            value.st_ctime_ns, value.st_nlink)


def _tree(root, prefix="", counter=None):
    counter = [0] if counter is None else counter
    result = []
    with os.scandir(root) as entries:
        for entry in entries:
            counter[0] += 1
            if counter[0] > 32768 or len(prefix.split("/")) > 32:
                raise InputError("artifact tree capacity exceeded")
            full = prefix + entry.name
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                child = _child(root, entry.name)
                try:
                    result.extend(_tree(child, full + "/", counter))
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                result.append(full)
            else:
                raise InputError("links or special artifacts refused")
    return sorted(result)


def _sync(fd):
    os.fsync(fd)


def _write(root, name, data):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=root)
    try:
        with os.fdopen(fd, "wb", closefd=False) as output:
            output.write(data)
            output.flush()
            _sync(fd)
    finally:
        os.close(fd)


def _read(root, name):
    fd = _regular(root, name)
    try:
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(_MANIFEST_LIMIT + 1)
        if len(raw) > _MANIFEST_LIMIT:
            raise InputError("sealed metadata too large")
        try:
            value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        except (ValueError, UnicodeError, MemoryError, RecursionError) as error:
            raise InputError("invalid sealed metadata") from error
        return raw, value
    finally:
        os.close(fd)


def _sync_tree(root):
    for name in os.listdir(root):
        info = os.stat(name, dir_fd=root, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            child = _child(root, name)
            try:
                _sync_tree(child)
            finally:
                os.close(child)
    _sync(root)


@contextmanager
def _store(path):
    root = _open_dir(path)
    children = []
    lock = None
    try:
        lock_flags = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
        try:
            lock = os.open("seal.lock", lock_flags | os.O_CREAT | os.O_EXCL,
                           0o600, dir_fd=root)
        except FileExistsError:
            lock = os.open("seal.lock", lock_flags, dir_fd=root)
        if not stat.S_ISREG(os.fstat(lock).st_mode) or os.fstat(lock).st_nlink != 1:
            raise InputError("invalid sealing lock")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise InputError("seal store busy; explicit retry required") from error
        for name in ("staging", "sealed", "receipts"):
            children.append(_child(root, name, create=True))
        if any(os.fstat(fd).st_dev != os.fstat(root).st_dev for fd in children):
            raise InputError("one filesystem required for publication")
        _sync(root)
        yield tuple(children)
    finally:
        for fd in children:
            os.close(fd)
        if lock is not None:
            os.close(lock)
        os.close(root)


def _exists(root, name):
    try:
        os.stat(name, dir_fd=root, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _result(receipt):
    return {
        "state": "bytes_sealed",
        "receipt": receipt,
        "restart_registered": False,
        "human_source_verified": False,
        "execution_authorized": False,
        "not_checked": ["protected_store_deployment", "writer_quiescence",
                        "checkpoint_semantics", "physical_power_loss_durability"],
    }


def _verify(sealed, receipts, scope, max_bytes):
    seal_id = scope["seal_id"]
    _, receipt = _read(receipts, seal_id + ".json")
    if (not isinstance(receipt, dict)
            or set(receipt) != {"scope", "manifest_sha256"}
            or receipt["scope"] != scope
            or not isinstance(receipt["manifest_sha256"], str)
            or _SHA.fullmatch(receipt["manifest_sha256"]) is None):
        raise InputError("seal receipt or request differs")
    artifact = _child(sealed, seal_id)
    try:
        raw, manifest = _read(artifact, "manifest.json")
        if hashlib.sha256(raw).hexdigest() != receipt["manifest_sha256"]:
            raise InputError("seal manifest checksum differs")
        if (not isinstance(manifest, dict) or set(manifest) != {"scope", "files"}
                or manifest["scope"] != scope or not isinstance(manifest["files"], list)
                or len(manifest["files"]) != len(scope["names"])):
            raise InputError("seal manifest shape differs")
        if _tree(artifact) != sorted([*scope["names"], "manifest.json"]):
            raise InputError("sealed file inventory differs")
        total = 0
        for expected, entry in zip(scope["names"], manifest["files"]):
            if (not isinstance(entry, dict) or set(entry) != {"name", "size", "sha256"}
                    or entry["name"] != expected or type(entry["size"]) is not int
                    or entry["size"] < 0):
                raise InputError("invalid sealed file entry")
            total += entry["size"]
            if total > max_bytes:
                raise InputError("sealed capacity exceeded")
            fd = _regular(artifact, expected)
            try:
                if os.fstat(fd).st_size != entry["size"]:
                    raise InputError("sealed size differs")
                digest = hashlib.sha256()
                consumed = 0
                signature = _signature(fd)
                with os.fdopen(fd, "rb", closefd=False) as stream:
                    while chunk := stream.read(min(_CHUNK, entry["size"] - consumed + 1)):
                        consumed += len(chunk)
                        if consumed > entry["size"]:
                            raise InputError("sealed size changed during verification")
                        digest.update(chunk)
                if consumed != entry["size"] or _signature(fd) != signature:
                    raise InputError("sealed size changed during verification")
                if digest.hexdigest() != entry["sha256"]:
                    raise InputError("sealed content checksum differs")
                _sync(fd)
            finally:
                os.close(fd)
        _sync_tree(artifact)
        _sync(sealed)
        _sync(receipts)
    finally:
        os.close(artifact)
    return _result(receipt)


def seal_artifacts(source, store, *, attempt_id, seal_id, request_sha256,
                   names, max_bytes):
    """Copy registered regular files and commit their byte identity under a lock.

    Existing successful IDs verify and return their original result, without
    re-copying changed source data. Partial/orphan publications refuse automatic
    recovery. This is not a GS declaration or a semantic checkpoint commit.
    Only explicit calls touch the supplied store; imports never create files.
    """
    names = _names(names)
    if (not _identifier(attempt_id) or not _identifier(seal_id)
            or not isinstance(request_sha256, str)
            or _SHA.fullmatch(request_sha256) is None
            or type(max_bytes) is not int or not 0 <= max_bytes <= 2**63 - 1):
        raise InputError("invalid seal scope or capacity")
    scope = {
        "attempt_id": attempt_id,
        "seal_id": seal_id,
        "request_sha256": request_sha256,
        "names": names,
    }
    with _store(store) as (staging, sealed, receipts):
        if _exists(receipts, seal_id + ".json"):
            return _verify(sealed, receipts, scope, max_bytes)
        if _exists(sealed, seal_id) or _exists(staging, seal_id):
            raise InputError("unfinished seal requires reconciliation")
        source_fd = _open_dir(source)
        stage = None
        try:
            if _tree(source_fd) != names:
                raise InputError("unregistered source artifact")
            signatures = {}
            total = 0
            for name in names:
                fd = _regular(source_fd, name)
                try:
                    signatures[name] = _signature(fd)
                    total += signatures[name][2]
                finally:
                    os.close(fd)
            if total > max_bytes:
                raise InputError("source capacity exceeded")
            os.mkdir(seal_id, 0o700, dir_fd=staging)
            stage = _child(staging, seal_id)
            entries = []
            for name in names:
                fd = _regular(source_fd, name)
                destination = None
                parent = None
                try:
                    if _signature(fd) != signatures[name]:
                        raise InputError("source changed before copy")
                    parent, leaf = _parent(stage, name, create=True)
                    destination = os.open(leaf, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                                          | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                                          dir_fd=parent)
                    digest = hashlib.sha256()
                    size = 0
                    with os.fdopen(fd, "rb", closefd=False) as stream:
                        with os.fdopen(destination, "wb", closefd=False) as output:
                            while chunk := stream.read(_CHUNK):
                                size += len(chunk)
                                if size > signatures[name][2]:
                                    raise InputError("source grew during copy")
                                digest.update(chunk)
                                output.write(chunk)
                            output.flush()
                            _sync(destination)
                    if size != signatures[name][2] or _signature(fd) != signatures[name]:
                        raise InputError("source changed during copy")
                    entries.append({
                        "name": name,
                        "size": size,
                        "sha256": digest.hexdigest(),
                    })
                finally:
                    os.close(fd)
                    if destination is not None:
                        os.close(destination)
                    if parent is not None:
                        os.close(parent)
            if _tree(source_fd) != names:
                raise InputError("source inventory changed")
            for entry in entries:
                name = entry["name"]
                fd = _regular(source_fd, name)
                try:
                    if _signature(fd) != signatures[name]:
                        raise InputError("source changed after copy")
                    # Same-size writes can share both filesystem timestamps.
                    # Bound the recheck even if a concurrent writer grows the file.
                    remaining = entry["size"]
                    check = hashlib.sha256()
                    while remaining:
                        chunk = os.read(fd, min(_CHUNK, remaining))
                        if not chunk:
                            raise InputError("source changed after copy")
                        check.update(chunk)
                        remaining -= len(chunk)
                    if (os.read(fd, 1) or check.hexdigest() != entry["sha256"]
                            or _signature(fd) != signatures[name]):
                        raise InputError("source changed after copy")
                finally:
                    os.close(fd)
            manifest = _encoded({"scope": scope, "files": entries})
            if len(manifest) > _MANIFEST_LIMIT:
                raise InputError("seal manifest too large")
            _write(stage, "manifest.json", manifest)
            _sync_tree(stage)
            if _exists(sealed, seal_id):
                raise InputError("artifact already published")
            os.rename(seal_id, seal_id, src_dir_fd=staging, dst_dir_fd=sealed)
            _sync(staging)
            _sync(sealed)
            receipt = {
                "scope": scope,
                "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            }
            pending = seal_id + ".pending"
            _write(receipts, pending, _encoded(receipt))
            os.rename(pending, seal_id + ".json", src_dir_fd=receipts,
                      dst_dir_fd=receipts)
            _sync(receipts)
            return _result(receipt)
        finally:
            if stage is not None:
                os.close(stage)
            os.close(source_fd)

"""Read-only Darwin ACL and effective access observations."""
import ctypes
import errno
import os
from pathlib import Path
import stat
import sys

from . import research_sealing as storage

# Darwin SDK: sys/acl.h and sys/fcntl.h.
_ACL_FIRST_ENTRY = 0
_AT_EACCESS = 0x0010
_AT_SYMLINK_NOFOLLOW = 0x0020
_O_EVTONLY = 0x00008000


def _darwin_api():
    if sys.platform != "darwin" or not storage._SUPPORTED:
        return None, "platform_unsupported"
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.acl_get_fd.argtypes = [ctypes.c_int]
        libc.acl_get_fd.restype = ctypes.c_void_p
        libc.acl_get_entry.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
        ]
        libc.acl_get_entry.restype = ctypes.c_int
        libc.acl_free.argtypes = [ctypes.c_void_p]
        libc.acl_free.restype = ctypes.c_int
        libc.faccessat.argtypes = [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ]
        libc.faccessat.restype = ctypes.c_int
    except (AttributeError, OSError):
        return None, "darwin_api_unavailable"
    return libc, None


def _acl_status(libc, fd):
    ctypes.set_errno(0)
    acl = libc.acl_get_fd(fd)
    if not acl:
        error = ctypes.get_errno()
        if error == errno.ENOENT:
            return {"status": "absent"}
        return {"status": "unavailable", "reason": "acl_get_fd_failed", "errno": error}
    try:
        entry = ctypes.c_void_p()
        ctypes.set_errno(0)
        if libc.acl_get_entry(acl, _ACL_FIRST_ENTRY, ctypes.byref(entry)) == 0:
            return {"status": "present"}
        error = ctypes.get_errno()
        if error == errno.EINVAL:
            return {"status": "absent"}
        return {"status": "unavailable", "reason": "acl_get_entry_failed", "errno": error}
    finally:
        libc.acl_free(acl)


def _access_status(libc, parent_fd, leaf, mode):
    ctypes.set_errno(0)
    flags = _AT_EACCESS | _AT_SYMLINK_NOFOLLOW
    if libc.faccessat(parent_fd, os.fsencode(leaf), mode, flags) == 0:
        return {"status": "allowed"}
    error = ctypes.get_errno()
    if error in (errno.EACCES, errno.EPERM, errno.EROFS):
        reason = "read_only_filesystem" if error == errno.EROFS else "access_denied"
        return {"status": "denied", "reason": reason, "errno": error}
    return {"status": "unavailable", "reason": "faccessat_failed", "errno": error}


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid,
            info.st_ctime_ns)


def _observe(path, snapshot, libc, unsupported_reason):
    mode = snapshot.st_mode
    if stat.S_ISDIR(mode):
        access = {"requested": "write_and_search"}
        access_mode = os.W_OK | os.X_OK
    elif stat.S_ISREG(mode):
        access = {"requested": "write"}
        access_mode = os.W_OK
    else:
        reason = "symlink_refused" if stat.S_ISLNK(mode) else "unsupported_file_type"
        return _unavailable({}, reason)
    if libc is None:
        return _unavailable(access, unsupported_reason)

    leaf = path.name or "."
    expected = _identity(snapshot)
    step = "parent_open_failed"
    try:
        parent_fd = storage._open_dir(path.parent)
        try:
            step = "initial_metadata_unavailable"
            before = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
            if _identity(before) != expected:
                return _unavailable(access, "path_metadata_changed")
            try:
                flags = _O_EVTONLY | os.O_NOFOLLOW | os.O_CLOEXEC
                if stat.S_ISDIR(mode):
                    flags |= os.O_DIRECTORY
                fd = os.open(leaf, flags, dir_fd=parent_fd)
            except OSError as error:
                acl = {"status": "unavailable", "reason": "acl_open_failed", "errno": error.errno}
            else:
                step = "descriptor_metadata_unavailable"
                try:
                    if _identity(os.fstat(fd)) != expected:
                        return _unavailable(access, "path_metadata_changed")
                    acl = _acl_status(libc, fd)
                    if _identity(os.fstat(fd)) != expected:
                        return _unavailable(access, "path_metadata_changed")
                finally:
                    os.close(fd)
            verdict = _access_status(libc, parent_fd, leaf, access_mode)
            step = "metadata_recheck_failed"
            reopened = storage._open_dir(path.parent)
            try:
                if not os.path.samestat(os.fstat(parent_fd), os.fstat(reopened)):
                    return _unavailable(access, "parent_directory_changed")
                after = os.stat(leaf, dir_fd=reopened, follow_symlinks=False)
                if _identity(after) != expected:
                    return _unavailable(access, "path_metadata_changed")
            finally:
                os.close(reopened)
        finally:
            os.close(parent_fd)
    except OSError as error:
        return _unavailable(access, step, error.errno)
    return {"acl": acl, "effective_access": {**access, **verdict}}


def _unavailable(access, reason, error=None):
    result = {"status": "unavailable", "reason": reason}
    if error is not None:
        result["errno"] = error
    return {"acl": result, "effective_access": {**access, **result}}


def add_permission_observations(components, snapshots):
    """Add observations for the deduplicated inventory paths already inspected."""
    libc, reason = _darwin_api()
    for component in components:
        path = Path(component["path"])
        component.update(_observe(path, snapshots[path], libc, reason))

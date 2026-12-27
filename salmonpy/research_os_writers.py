"""Kernel exit observations for registered direct children, without launching.

This registry must be owned by the supervising parent. It never treats PID
absence, Popen.returncode supplied elsewhere, or a report file as an exit receipt.
It cannot establish completeness for descendants, remote ranks or other writers.
"""
from contextlib import contextmanager
import ctypes
import os
import select
import socket
import subprocess
import sys
import threading
import uuid

from .errors import InputError
from .research_sealing import _identifier


class _BSDInfo(ctypes.Structure):
    # Darwin SDK sys/proc_info.h proc_bsdinfo; MAXCOMLEN=16 (sys/param.h).
    _fields_ = [
        *[(name, ctypes.c_uint32) for name in (
            "flags", "status", "xstatus", "pid", "ppid", "uid", "gid",
            "ruid", "rgid", "svuid", "svgid", "reserved",
        )],
        ("comm", ctypes.c_char * 16),
        ("name", ctypes.c_char * 32),
        *[(name, ctypes.c_uint32) for name in (
            "nfiles", "pgid", "jobc", "ttydev", "ttypgid",
        )],
        ("nice", ctypes.c_int32),
        ("start_sec", ctypes.c_uint64),
        ("start_usec", ctypes.c_uint64),
    ]


def _process_identity(pid):
    if sys.platform != "darwin" or ctypes.sizeof(_BSDInfo) != 136:
        raise InputError("Darwin process identity adapter unavailable")
    try:
        library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        function = library.proc_pidinfo
        function.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                             ctypes.c_void_p, ctypes.c_int]
        function.restype = ctypes.c_int
        value = _BSDInfo()
        size = ctypes.sizeof(value)
        copied = function(pid, 3, 0, ctypes.byref(value), size)
    except (OSError, AttributeError) as error:
        raise InputError("OS process identity unavailable") from error
    if (copied != size or value.pid != pid or value.ppid <= 0
            or value.start_sec <= 0 or value.start_usec >= 1000000):
        raise InputError("OS process identity unavailable or inconsistent")
    return {
        "pid": value.pid,
        "parent_pid": value.ppid,
        "uid": value.uid,
        "start_sec": value.start_sec,
        "start_usec": value.start_usec,
    }


def _has_live_children(pid):
    """Darwin snapshot only. A nonempty result suffices; never enumerate further."""
    try:
        query = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_listchildpids
        query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        query.restype = ctypes.c_int
        children = (ctypes.c_int * 16)()
        ctypes.set_errno(0)
        result = query(pid, children, ctypes.sizeof(children))
        error = ctypes.get_errno()
    except (OSError, AttributeError, ctypes.ArgumentError) as exc:
        raise InputError("writer child snapshot unavailable") from exc
    if result < 0 or error:
        raise InputError(f"writer child snapshot failed (errno {error})")
    return result > 0


class RegisteredChildWriterGuard:
    """Own birth-identity watches and waitpid for registered Popen children.

    Register while the child is held at its startup boundary, before any poll or
    wait by another owner; this supervisor must remain its sole waiter. Creation
    and termination are deliberately outside this API, as is GS work. The live
    guard must be closed explicitly to release its kernel observation queue.
    """
    def __init__(self, *, attempt_id, scope_id):
        if sys.platform != "darwin" or not hasattr(os, "waitpid"):
            raise InputError("Darwin owned-child exit observer unavailable")
        if not _identifier(attempt_id) or not _identifier(scope_id):
            raise InputError("writer attempt and scope IDs required")
        self._attempt = attempt_id
        self._scope = scope_id
        self._owner_pid = os.getpid()
        self._owner_uid = os.geteuid()
        self._host = socket.gethostname()
        self._lock = threading.Lock()
        self._closed = False
        self._generation = 0
        self._writers = {}
        self._queue = select.kqueue()

    @contextmanager
    def _locked(self):
        if os.getpid() != self._owner_pid:
            raise InputError("writer observer belongs to another parent process")
        if not self._lock.acquire(blocking=False):
            raise InputError("OS writer observation barrier busy")
        try:
            yield
        finally:
            self._lock.release()

    def register(self, writer_id, child):
        with self._locked():
            if self._closed:
                raise InputError("writer admission already closed")
            if (not _identifier(writer_id) or writer_id in self._writers
                    or type(child) is not subprocess.Popen
                    or type(child.pid) is not int or child.pid <= 0
                    or child.returncode is not None
                    or any(value["pid"] == child.pid for value in self._writers.values())
                    or len(self._writers) >= 1024):
                raise InputError("unique unreaped child handle required")
            identity = _process_identity(child.pid)
            if identity["parent_pid"] != self._owner_pid or identity["uid"] != self._owner_uid:
                raise InputError("owned direct-child process identity required")
            token = len(self._writers) + 1
            event = select.kevent(
                child.pid, filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT | select.KQ_NOTE_FORK, udata=token,
            )
            try:
                if self._queue is None:
                    raise InputError("OS writer watcher closed")
                self._queue.control([event], 0, 0)
                if _process_identity(child.pid) != identity:
                    raise InputError("writer birth identity changed during watch registration")
            except (OSError, ValueError) as error:
                if self._queue is not None:
                    self._queue.close()
                    self._queue = None
                raise InputError("OS writer watch registration failed") from error
            self._writers[writer_id] = {
                "child": child,
                "pid": child.pid,
                "identity": identity,
                "watch_token": token,
                "exit_watch_observed": False,
                "registration_id": uuid.uuid4().hex,
                "state": "unobserved",
                "wait_status": None,
                "exit_code": None,
            }
            self._generation += 1

    def check_leaf_start(self, writer_id, child):
        """One-shot check while the registered child is blocked on its startup pipe."""
        with self._locked():
            entry = self._writers.get(writer_id)
            if (not self._closed or self._queue is None or entry is None
                    or entry["child"] is not child or entry.get("leaf_checked")
                    or entry["state"] != "running"):
                raise InputError("live registered child awaiting startup required")
            entry["leaf_checked"] = True
            try:
                if _process_identity(entry["pid"]) != entry["identity"]:
                    entry["state"] = "identity_mismatch"
                    raise InputError("writer identity changed before child snapshot")
                if _has_live_children(entry["pid"]):
                    entry["state"] = "untracked_descendant"
                    raise InputError("writer already has an unregistered child at startup")
                if _process_identity(entry["pid"]) != entry["identity"]:
                    entry["state"] = "identity_mismatch"
                    raise InputError("writer identity changed during child snapshot")
                # Drain fork/exit events queued while the snapshot was in flight.
                self._observe()
                if entry["state"] != "running" or entry["exit_watch_observed"]:
                    raise InputError("writer not eligible after child snapshot: " + entry["state"])
            except BaseException:
                if entry["state"] == "running":
                    entry["state"] = "unknown"
                raise

    def close_admission(self):
        with self._locked():
            if not self._closed:
                self._closed = True
                self._generation += 1

    def close(self):
        """Close observation resources only; never signal or terminate children."""
        with self._locked():
            if self._queue is not None:
                self._queue.close()
                self._queue = None

    def _events(self):
        if self._queue is None:
            raise InputError("OS writer watcher closed")
        return self._queue.control(None, max(1, len(self._writers)), 0)

    def _observe(self):
        try:
            events = self._events()
        except (OSError, ValueError):
            for entry in self._writers.values():
                if entry["state"] != "exited":
                    entry["state"] = "unknown"
            events = []
        by_pid = {value["pid"]: value for value in self._writers.values()}
        for event in events:
            entry = by_pid.get(event.ident)
            if entry is None:
                for value in self._writers.values():
                    if value["state"] != "exited":
                        value["state"] = "identity_mismatch"
                continue
            if (event.filter != select.KQ_FILTER_PROC
                    or event.udata != entry["watch_token"]
                    or event.flags & select.KQ_EV_ERROR):
                entry["state"] = "identity_mismatch"
            elif event.fflags & select.KQ_NOTE_FORK:
                entry["state"] = "untracked_descendant"
            elif event.fflags & select.KQ_NOTE_EXIT:
                entry["exit_watch_observed"] = True
            else:
                entry["state"] = "unknown"
        entries = []
        for writer_id, entry in sorted(self._writers.items()):
            child = entry["child"]
            if child.pid != entry["pid"]:
                entry["state"] = "identity_mismatch"
            if entry["state"] in ("unobserved", "running"):
                if not entry["exit_watch_observed"]:
                    entry["state"] = "running"
                else:
                    try:
                        pid, status = os.waitpid(entry["pid"], os.WNOHANG)
                        if pid == 0:
                            entry["state"] = "running"
                        elif (type(pid) is int and pid == entry["pid"]
                              and type(status) is int
                              and (os.WIFEXITED(status) or os.WIFSIGNALED(status))):
                            code = os.waitstatus_to_exitcode(status)
                            entry["state"] = "exited"
                            entry["wait_status"] = status
                            entry["exit_code"] = code
                            child.returncode = code
                        else:
                            entry["state"] = "identity_mismatch"
                    except (OSError, ValueError):
                        entry["state"] = "unknown"
            entries.append({
                "writer_id": writer_id,
                "pid": entry["pid"],
                "registration_id": entry["registration_id"],
                "identity": dict(entry["identity"]),
                "watch_token": entry["watch_token"],
                "exit_watch_observed": entry["exit_watch_observed"],
                "state": entry["state"],
                "wait_status": entry["wait_status"],
                "exit_code": entry["exit_code"],
            })
        return {
            "mode": "os_registered_child_exits",
            "attempt_id": self._attempt,
            "scope_id": self._scope,
            "generation": self._generation,
            "owner_pid": self._owner_pid,
            "owner_uid": self._owner_uid,
            "host": self._host,
            "admission_closed": self._closed,
            "writers": entries,
            "whole_writer_scope_verified": False,
        }

    def observe(self):
        """Query/reap only owned registered children; return detached evidence."""
        with self._locked():
            return self._observe()

    @contextmanager
    def hold(self, attempt_id):
        with self._locked():
            if attempt_id != self._attempt:
                raise InputError("OS writer attempt differs")
            observation = self._observe()
            validate_exit_observation(observation, attempt_id)
            yield observation


def validate_exit_observation(value, attempt_id):
    """Validate historical receipt shape, not new OS identity or scope isolation."""
    fields = {"mode", "attempt_id", "scope_id", "generation", "owner_pid", "owner_uid", "host",
              "admission_closed", "writers", "whole_writer_scope_verified"}
    if (not isinstance(value, dict) or set(value) != fields
            or value["mode"] != "os_registered_child_exits"
            or value["attempt_id"] != attempt_id
            or not _identifier(value["scope_id"])
            or type(value["generation"]) is not int or value["generation"] < 1
            or type(value["owner_pid"]) is not int or value["owner_pid"] <= 0
            or type(value["owner_uid"]) is not int or value["owner_uid"] < 0
            or not isinstance(value["host"], str) or not value["host"]
            or value["admission_closed"] is not True
            or value["whole_writer_scope_verified"] is not False
            or not isinstance(value["writers"], list) or not 0 < len(value["writers"]) <= 1024):
        raise InputError("closed OS writer observations required")
    seen = set()
    pids = set()
    for item in value["writers"]:
        if (not isinstance(item, dict)
                or set(item) != {"writer_id", "pid", "registration_id", "identity", "watch_token",
                                 "exit_watch_observed", "state", "wait_status", "exit_code"}
                or not _identifier(item["writer_id"]) or not _identifier(item["registration_id"])
                or type(item["pid"]) is not int or item["pid"] <= 0
                or type(item["watch_token"]) is not int or item["watch_token"] <= 0
                or item["exit_watch_observed"] is not True
                or item["state"] != "exited" or type(item["wait_status"]) is not int
                or type(item["exit_code"]) is not int):
            raise InputError("OS writer unfinished, unknown or identity mismatch")
        identity = item["identity"]
        if (not isinstance(identity, dict)
                or set(identity) != {"pid", "parent_pid", "uid", "start_sec", "start_usec"}
                or any(type(number) is not int for number in identity.values())
                or identity["pid"] != item["pid"]
                or identity["parent_pid"] != value["owner_pid"]
                or identity["uid"] != value["owner_uid"]
                or identity["start_sec"] <= 0 or not 0 <= identity["start_usec"] < 1000000):
            raise InputError("OS writer birth identity differs")
        try:
            code = os.waitstatus_to_exitcode(item["wait_status"])
        except ValueError as error:
            raise InputError("nonterminal OS writer wait status") from error
        if code != item["exit_code"] or item["writer_id"] in seen or item["pid"] in pids:
            raise InputError("OS writer exit identity or status differs")
        seen.add(item["writer_id"])
        pids.add(item["pid"])

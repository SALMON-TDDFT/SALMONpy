"""Check complete reported checkpoint-I/O release sets, without MPI or execution.

Reports are explicitly unverified declarations, not authenticated rank receipts
or a lease on the checkpoint destination. A matched set never authorizes commit.
"""
from contextlib import contextmanager
import copy
import hashlib
import threading

from .errors import InputError
from . import research_ingress as ingress
from .research_sealing import _encoded

_CONTEXT = {"kind", "attempt_id", "save_id", "generation", "step", "layout_sha256"}
_REPORT = (_CONTEXT - {"kind"}) | {"mode", "owner_id", "state", "open_handles", "artifacts"}


def _layout(owners):
    if not isinstance(owners, dict) or not 0 < len(owners) <= 1024:
        raise InputError("bounded explicit checkpoint writer owners required")
    result = {}
    references = 0
    for owner, files in owners.items():
        if not ingress._field(owner, "id") or not ingress._field(files, "ids"):
            raise InputError("registered owner and artifact identifiers required")
        references += len(files)
        if references > 32768:
            raise InputError("checkpoint owner reference capacity exceeded")
        result[owner] = sorted(files)
    return result


def release_layout_sha256(owners):
    """Checksum an explicit owner map, without attesting its completeness."""
    return hashlib.sha256(_encoded(_layout(owners))).hexdigest()


def check_writer_release_reports(context, owners, reports):
    """Check one save epoch while ranks may remain alive; never infer OS exit.

    The future protected coordinator must supply the actual full layout and
    authenticate reports, then maintain destination exclusivity through sealing.
    This function cannot establish any of those deployment properties.
    """
    owners = _layout(owners)
    if (not isinstance(context, dict) or set(context) != _CONTEXT
            or context["kind"] != "caller-owned-mpi-save"
            or not ingress._field(context["attempt_id"], "id")
            or not ingress._field(context["save_id"], "id")
            or not ingress._field(context["generation"], "integer")
            or not ingress._field(context["step"], "integer")
            or context["layout_sha256"] != release_layout_sha256(owners)):
        raise InputError("exact checkpoint save epoch and layout required")
    if not isinstance(reports, list) or len(reports) != len(owners):
        raise InputError("one checkpoint I/O report per registered owner required")
    seen = set()
    checked = []
    for report in reports:
        if not isinstance(report, dict) or set(report) != _REPORT:
            raise InputError("exact checkpoint I/O report fields required")
        owner = report["owner_id"]
        if (not ingress._field(owner, "id") or owner not in owners or owner in seen
                or report["mode"] != "unverified_backend_report"):
            raise InputError("unknown, duplicate or falsely authenticated checkpoint owner")
        if any(report[key] != context[key] or type(report[key]) is not type(context[key])
               for key in _CONTEXT - {"kind"}):
            raise InputError("checkpoint I/O report belongs to another epoch")
        if (report["state"] != "released" or type(report["open_handles"]) is not int
                or report["open_handles"] != 0
                or not ingress._field(report["artifacts"], "ids")
                or sorted(report["artifacts"]) != owners[owner]):
            raise InputError("checkpoint writer reports unfinished, unknown or different artifacts")
        seen.add(owner)
        checked.append({
            "owner_id": owner,
            "artifacts": list(owners[owner]),
            "state": "released",
            "open_handles": 0,
        })
    if seen != set(owners):
        raise InputError("checkpoint writer reports incomplete")
    return {
        "mode": "unverified_backend_reports",
        "reports_complete": True,
        "all_reported_handles_closed": True,
        "process_exit_required": False,
        "context": dict(context),
        "owners": sorted(checked, key=lambda item: item["owner_id"]),
        "source_verified": False,
        "destination_exclusivity_verified": False,
        "checkpoint_commit_allowed": False,
        "restart_registered": False,
        "human_source_verified": False,
        "execution_authorized": False,
        "not_checked": [
            "actual_registered_group_layout",
            "authenticated_backend_callback_reports",
            "checkpoint_destination_write_lease",
            "native_payload_semantics_and_storage",
        ],
    }


class CooperativeSaveGuard:
    """In-process admission model only; cannot stop arbitrary file writers.

    All cooperating writers must enter writing() for their entire I/O lifetime.
    This is not an OS lease, an authenticated backend, or a commit adapter.
    """

    def __init__(self, context, owners):
        if not isinstance(context, dict):
            raise InputError("checkpoint save context required")
        self._owners = copy.deepcopy(_layout(owners))
        self._context = copy.deepcopy(context)
        # Reuse exact epoch validation, including empty-owner report handling.
        reports = [{
            **{key: value for key, value in context.items() if key != "kind"},
            "mode": "unverified_backend_report",
            "owner_id": owner,
            "state": "released",
            "open_handles": 0,
            "artifacts": list(files),
        } for owner, files in self._owners.items()]
        check_writer_release_reports(context, self._owners, reports)
        self._lock = threading.Lock()
        self._active = set()
        self._closed = False

    @contextmanager
    def writing(self, owner):
        with self._lock:
            if (not ingress._field(owner, "id") or owner not in self._owners
                    or owner in self._active or self._closed):
                raise InputError("writer admission unavailable")
            self._active.add(owner)
        try:
            yield
        finally:
            with self._lock:
                self._active.remove(owner)

    def close_admission(self):
        """Sticky closure: never reopen the same save epoch after failure."""
        with self._lock:
            self._closed = True

    @contextmanager
    def hold_reports(self, reports):
        """Keep model admission closed while caller inspects copied reports."""
        if not self._lock.acquire(blocking=False):
            raise InputError("save admission is busy")
        try:
            if not self._closed or self._active:
                raise InputError("save writers are not quiescent")
            result = check_writer_release_reports(
                self._context, self._owners, copy.deepcopy(reports)
            )
            result["cooperative_admission_closed"] = True
            result["mode"] = "cooperative_model_only"
            yield result
        finally:
            self._lock.release()


class SimulatedSaveCallbacks:
    """Once-only synthetic callbacks; not a native save or durable dispatcher.

    Use only inert test callbacks. This class cannot sandbox a callable and must
    never be used as authorization to invoke an actual solver. Replay protection
    lasts only for this instance, not across processes or reconstructed objects.
    """

    def __init__(self, context, owners):
        self._guard = CooperativeSaveGuard(context, owners)
        self._context = copy.deepcopy(context)
        self._owners = copy.deepcopy(_layout(owners))
        self._lock = threading.Lock()
        self._state = "new"
        self._result = None

    def run(self, context, callback):
        request = copy.deepcopy(context)
        if _encoded(request) != _encoded(self._context) or not callable(callback):
            raise InputError("exact simulated save request and callback required")
        if not self._lock.acquire(blocking=False):
            raise InputError("simulated save callback already active")
        try:
            if self._state == "complete":
                return copy.deepcopy(self._result)
            if self._state != "new":
                raise InputError("failed simulated save cannot invoke callbacks again")
            self._state = "running"
            reports = []
            try:
                for owner, files in self._owners.items():
                    with self._guard.writing(owner):
                        reply = callback(owner)
                        if (not isinstance(reply, dict) or set(reply) != {"status", "step"}
                                or type(reply["status"]) is not int or reply["status"] != 0
                                or type(reply["step"]) is not int
                                or reply["step"] != self._context["step"]):
                            raise InputError("synthetic save failed or returned a stale step")
                    reports.append({
                        **{key: value for key, value in self._context.items() if key != "kind"},
                        "mode": "unverified_backend_report",
                        "owner_id": owner,
                        "state": "released",
                        "open_handles": 0,
                        "artifacts": list(files),
                    })
                self._guard.close_admission()
                with self._guard.hold_reports(reports) as result:
                    self._result = copy.deepcopy(result)
                    self._result["mode"] = "simulation_only_callbacks"
                self._state = "complete"
                return copy.deepcopy(self._result)
            except BaseException:
                self._guard.close_admission()
                self._state = "failed"
                raise
        finally:
            self._lock.release()

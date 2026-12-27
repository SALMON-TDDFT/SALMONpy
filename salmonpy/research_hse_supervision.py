"""Bind a supervised HSE allocation scope to one registered local child.

This is an integration check, not an execution permit or a complete writer census.
The parent passes the ticket only over its private startup pipe.
"""
from contextlib import contextmanager
import os

from .errors import InputError
from .research_os_writers import _process_identity, validate_exit_observation
from .research_sealing import _identifier


def startup_ticket(guard, child, writer_id):
    observation = guard.observe()
    writers = observation["writers"]
    if (not observation["admission_closed"] or len(writers) != 1
            or observation["owner_pid"] != os.getpid()):
        raise InputError("closed single-child admission required")
    entry = writers[0]
    if (entry["writer_id"] != writer_id or entry["pid"] != child.pid
            or entry["state"] != "running" or entry["exit_watch_observed"]
            or entry["identity"]["parent_pid"] != observation["owner_pid"]
            or entry["identity"]["uid"] != observation["owner_uid"]
            or entry["identity"] != _process_identity(child.pid)):
        raise InputError("registered live child required")
    guard.check_leaf_start(writer_id, child)
    return dict(attempt_id=observation["attempt_id"], scope_id=observation["scope_id"],
                generation=observation["generation"], writer_id=writer_id,
                registration_id=entry["registration_id"], identity=entry["identity"])


@contextmanager
def supervised_child(ticket, *, attempt_id, scope_id, writer_id):
    """Check startup attribution before entering the worker's allocation scope."""
    if (not isinstance(ticket, dict)
            or set(ticket) != {"attempt_id", "scope_id", "generation", "writer_id",
                               "registration_id", "identity"}
            or not all(_identifier(v) for v in (attempt_id, scope_id, writer_id, ticket["registration_id"]))
            or (ticket["attempt_id"], ticket["scope_id"], ticket["writer_id"])
            != (attempt_id, scope_id, writer_id)
            or type(ticket["generation"]) is not int or ticket["generation"] != 2
            or ticket["identity"] != _process_identity(os.getpid())
            or ticket["identity"]["parent_pid"] != os.getppid()):
        raise InputError("HSE worker startup identity mismatch")
    from .fast_hse_mpi import supervised_allocations
    with supervised_allocations():
        yield


def verify_completion(ticket, observation, *, history=None, require_whole_scope=False):
    """Check the registered child. Direct-child evidence cannot certify all writers."""
    validate_exit_observation(observation, ticket["attempt_id"])
    writers = observation["writers"]
    if (len(writers) != 1
            or observation["scope_id"] != ticket["scope_id"]
            or observation["generation"] != ticket["generation"]
            or any(writers[0][key] != ticket[key] for key in ("writer_id", "registration_id", "identity"))):
        raise InputError("HSE worker completion differs from registration")
    if writers[0]["exit_code"] != 0:
        raise InputError(f"HSE worker exited with code {writers[0]['exit_code']}")
    coverage = _history_coverage(ticket, history)
    if require_whole_scope:
        raise InputError("whole writer scope unverified: " + ", ".join(coverage["reasons"]))
    return coverage


def _history_coverage(ticket, history):
    """Replay declarations for diagnostics only. Never trust an asserted completeness bit."""
    report = dict(registered_exit_record_consistent=True, whole_writer_scope_verified=False,
                  pre_registration_history_verified=False, descendants=[],
                  reasons=["external_launcher_inventory_unverified", "mpi_rank_inventory_unverified"])
    reasons = report["reasons"]
    if history is None:
        reasons.insert(0, "birth_to_registration_history_missing")
        return report
    if (type(history) is not dict or set(history) != {"mode", "ticket", "events"}
            or history["mode"] != "simulation_only" or history["ticket"] != ticket
            or type(history["events"]) is not list or not 2 <= len(history["events"]) <= 4096):
        raise InputError("matching simulated writer history required")
    reasons.insert(0, "simulated_history_not_os_evidence")
    events = history["events"]
    descendants = {}
    live_pids = set()
    for index, event in enumerate(events):
        if (type(event) is not dict or set(event) != {"sequence", "kind", "identity"}
                or type(event["sequence"]) is not int or event["sequence"] != index):
            raise InputError("writer history sequence incomplete or reordered")
        kind, identity = event["kind"], event["identity"]
        if (type(identity) is not dict or set(identity) != set(ticket["identity"])
                or any(type(v) is not int for v in identity.values())):
            raise InputError("writer history birth identity required")
        if index in (0, len(events) - 1):
            expected = "birth" if index == 0 else "registration"
            if kind != expected or identity != ticket["identity"]:
                raise InputError("writer history boundary mismatch")
            continue
        parent = ticket["identity"]
        pid = identity["pid"]
        born = (identity["start_sec"], identity["start_usec"])
        if (pid <= 0 or pid == parent["pid"] or identity["parent_pid"] != parent["pid"]
                or identity["uid"] < 0 or not 0 <= born[1] < 1000000
                or born < (parent["start_sec"], parent["start_usec"])):
            raise InputError("writer history child identity mismatch")
        key = (pid, *born)
        if kind == "fork" and key not in descendants and pid not in live_pids:
            live_pids.add(pid)
            descendants[key] = dict(identity=dict(identity), state="unresolved")
        elif (kind in ("exited", "detached") and key in descendants
              and descendants[key]["identity"] == identity and descendants[key]["state"] == "unresolved"):
            descendants[key]["state"] = kind
            if kind == "exited":
                live_pids.remove(pid)
        else:
            raise InputError("unmatched or duplicate descendant event")
    report["descendants"] = list(descendants.values())
    for state in sorted({row["state"] for row in descendants.values()}):
        reasons.append("pre_registration_descendant_" + state)
    return report

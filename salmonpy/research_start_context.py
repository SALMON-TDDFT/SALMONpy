"""Bind authenticated ingress predicates to current planning records only.

Permissions here MUST be simulation_only fixtures, never human authorizations.
The existing research lock commits replay records and planning counters together.
No solver callback, listener, permit issuer or execution dispatcher exists here.
"""
import time

from . import research, research_attempts, research_ingress
from .errors import InputError

_EXECUTION = {"adapter_id", "snapshot_id", "execution_sha256"}
_PERMISSION = {
    "mode", "id", "state", "operation", "project_id", "task_id",
    "proposal_id", "proposal_sha256", "packet_sha256", "adapter_id",
    "snapshot_id", "execution_sha256", "case_id", "attempt_id", "kind",
    "issued_at", "expires_at",
}
_LIMIT = 1024


def _clone(value):
    import json
    return json.loads(research._bytes(value))


def _fingerprint(value):
    return research._digest(research._bytes(value))


def _execution(value):
    if not isinstance(value, dict) or set(value) != _EXECUTION:
        raise InputError("registered execution specification required")
    for name in _EXECUTION:
        kind = "sha" if name.endswith("sha256") else "id"
        if not research_ingress._field(value[name], kind):
            raise InputError("invalid registered execution specification")
    return _clone(value)


def _permission(value, packet, execution, body):
    if not isinstance(value, dict) or set(value) != _PERMISSION:
        raise InputError("exact simulation permission fields required")
    if value["mode"] != "simulation_only":
        raise InputError("only simulation permissions are supported")
    if not research_ingress._field(value["id"], "id"):
        raise InputError("simulation permission ID required")
    if value["state"] != "confirmed" or value["operation"] != "execute":
        raise InputError("simulation permission is unconfirmed, revoked or not execution")
    for field in ("issued_at", "expires_at"):
        if not research_ingress._field(value[field], "integer"):
            raise InputError("integer permission times required")
    now = int(time.time())
    if not value["issued_at"] <= now < value["expires_at"]:
        raise InputError("simulation permission expired or not yet valid")
    expected = {key: packet[key] for key in (
        "project_id", "task_id", "proposal_id", "proposal_sha256", "packet_sha256",
    )}
    expected.update(execution)
    expected.update({
        "attempt_id": body["attempt_id"],
        "kind": body["kind"],
    })
    if any(value[key] != wanted for key, wanted in expected.items()):
        raise InputError("permission differs from current proposal, display or execution")
    if value["case_id"] not in packet["plan"]["cases"]:
        raise InputError("permission case is outside current proposal")
    return _clone(value)


def _scope(packet, execution):
    return {
        "project_id": packet["project_id"],
        "proposal_id": packet["proposal_id"],
        "proposal_sha256": packet["proposal_sha256"],
        "packet_sha256": packet["packet_sha256"],
        "execution": execution,
    }


def _checked_store(stored, scope, ledger):
    expected = {
        "mode": "simulation_only",
        "scope": scope,
        "requests": {},
        "intents": {},
        "permissions": {},
        "execution_authorized": False,
    }
    if stored is None:
        return expected
    if not isinstance(stored, dict) or set(stored) != set(expected) | {"sha256"}:
        raise InputError("invalid checked-start record")
    unsigned = {key: value for key, value in stored.items() if key != "sha256"}
    if stored["sha256"] != _fingerprint(unsigned):
        raise InputError("checked-start checksum differs")
    if (unsigned["mode"] != "simulation_only" or unsigned["scope"] != scope
            or unsigned["execution_authorized"] is not False):
        raise InputError("checked-start scope or authority differs")
    for key in ("requests", "intents", "permissions"):
        values = unsigned[key]
        if (not isinstance(values, dict) or len(values) > _LIMIT
                or any(not research_ingress._field(item, "id") for item in values)):
            raise InputError("invalid bounded checked-start index")
    for attempt_id, intent in unsigned["intents"].items():
        attempt = ledger["attempts"].get(attempt_id)
        if (not isinstance(intent, dict)
                or set(intent) != {"body", "permission_id", "permission_sha256", "case_id"}
                or not isinstance(intent["body"], dict)
                or set(intent["body"]) != set(research_ingress._RULES["start"]["start"])
                or attempt is None or intent["body"]["attempt_id"] != attempt_id
                or intent["case_id"] != attempt["case_id"]
                or intent["body"]["kind"] != attempt["kind"]):
            raise InputError("checked intent differs from planning ledger")
        rules = research_ingress._RULES["start"]["start"]
        if (any(not research_ingress._field(intent["body"][key], kind)
                for key, kind in rules.items())
                or any(intent["body"][key] != scope["execution"][key]
                       for key in _EXECUTION)
                or not research_ingress._field(intent["permission_id"], "id")
                or not research_ingress._field(intent["permission_sha256"], "sha")):
            raise InputError("invalid checked intent binding")
        binding = unsigned["permissions"].get(intent["permission_id"])
        if binding != {"sha256": intent["permission_sha256"], "attempt_id": attempt_id}:
            raise InputError("checked permission index differs")
    if len(unsigned["permissions"]) != len(unsigned["intents"]):
        raise InputError("unused checked permission index")
    for value in unsigned["requests"].values():
        if (not isinstance(value, dict) or set(value) != {"sha256", "attempt_id"}
                or not research_ingress._field(value["sha256"], "sha")
                or not research_ingress._field(value["attempt_id"], "id")
                or value["attempt_id"] not in unsigned["intents"]):
            raise InputError("checked request index differs")
    return _clone(unsigned)


def simulate_start_request(directory, connection, raw, *, principals,
                           execution, permission):
    """Atomically simulate an exact start request against the current proposal.

    Ingress checks actual peer credentials (mocked in synthetic role tests).
    Simulation fixtures do not verify a human. No supplied true flag or existing
    manual declaration can enable execution; all returns remain unauthorized.
    Same request/attempt replay never creates another planning reservation.
    """
    checked = research_ingress.check_request(
        connection, raw, endpoint="start", principals=principals,
    )
    request = checked["request"]
    if request["operation"] != "start":
        raise InputError("start-context check requires a start request")
    execution = _execution(execution)
    body = request["body"]
    if any(body[key] != execution[key] for key in _EXECUTION):
        raise InputError("start request execution differs from registered context")
    with research._locked(directory) as (root, project):
        packet = research._packet(root, project)
        if not research._matches_display(project.get("displayed"), packet):
            raise InputError("current proposal packet must be displayed")
        permission = _permission(permission, packet, execution, body)
        record, planned, _ = research_attempts._project_plan(
            root, project, packet["proposal_id"], packet["proposal_sha256"],
        )
        scope = _scope(packet, execution)
        state = _checked_store(record.get("checked_start_simulation"),
                               scope, planned["ledger"])
        request_id = request["request_id"]
        attempt_id = body["attempt_id"]
        request_digest = _fingerprint(request)
        permission_digest = _fingerprint(permission)
        intent = {
            "body": body,
            "permission_id": permission["id"],
            "permission_sha256": permission_digest,
            "case_id": permission["case_id"],
        }
        previous_request = state["requests"].get(request_id)
        request_binding = {"sha256": request_digest, "attempt_id": attempt_id}
        if previous_request is not None and previous_request != request_binding:
            raise InputError("request replay changed its content")
        previous_intent = state["intents"].get(attempt_id)
        if previous_intent is not None and previous_intent != intent:
            raise InputError("attempt replay changed permission or scope")
        permission_binding = {"sha256": permission_digest, "attempt_id": attempt_id}
        previous_permission = state["permissions"].get(permission["id"])
        if previous_permission is not None and previous_permission != permission_binding:
            raise InputError("permission cannot be reused for another attempt")
        new_intent = previous_intent is None
        if new_intent:
            if attempt_id in planned["ledger"]["attempts"]:
                raise InputError("preexisting planning attempt cannot acquire a checked intent")
            if any(len(state[key]) >= _LIMIT for key in ("intents", "permissions")):
                raise InputError("checked-start index capacity exceeded")
            research_attempts._reserve_project(
                project, planned, packet, attempt_id, permission["case_id"], body["kind"])
            state["intents"][attempt_id] = intent
            state["permissions"][permission["id"]] = permission_binding
        if previous_request is None:
            if len(state["requests"]) >= _LIMIT:
                raise InputError("checked request capacity exceeded")
            state["requests"][request_id] = request_binding
        if new_intent or previous_request is None:
            saved_state = _clone(state)
            saved_state["sha256"] = _fingerprint(saved_state)
            record["checked_start_simulation"] = saved_state
            project["generation"] += 1
            research._save(root, project)
        attempt = planned["ledger"]["attempts"][attempt_id]
        return {
            "mode": "simulation_only",
            "scope_matched": True,
            "simulation_new_intent": new_intent,
            "attempt_id": attempt_id,
            "planning_state": attempt["state"],
            "usage": research_attempts._project_usage(project, planned),
            "human_source_verified": False,
            "execution_authorized": False,
            "solver_started": False,
            "not_checked": [
                "protected_configuration_and_store",
                "registered_execution_snapshot_and_runtime",
                "independent_human_confirmation",
                "actual_permit_issuance_and_revocation",
                "actual_process_and_restart_observations",
                "execution_dispatch",
            ],
        }

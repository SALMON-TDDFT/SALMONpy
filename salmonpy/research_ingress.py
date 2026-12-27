"""Local peer and operation checks, without listeners, approval or dispatch.

A caller must supply protected principal configuration. A permitted operation is
only eligible for further context checks, never authority to launch a solver.
"""
import ctypes
import json
import re
import socket
import sys

from .errors import InputError

_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_SHA = re.compile(r"[0-9a-f]{64}")
_BINDING = {
    "research_id": "id",
    "stage_id": "id",
    "case_id": "id",
    "candidate_id": "id",
    "proposal_sha256": "sha",
    "execution_sha256": "sha",
    "snapshot_sha256": "sha",
}
_RULES = {
    "review": {
        "diagnose": {},
        "display": _BINDING,
        "confirm": {
            **_BINDING,
            "display_id": "id",
            "display_sha256": "sha",
            "review_nonce": "id",
            "kind": "decision",
        },
        "cancel": {"decision_id": "id"},
        "query": {"request_id": "id"},
    },
    "start": {
        "diagnose": {},
        "start": {
            "attempt_id": "id",
            "adapter_id": "id",
            "snapshot_id": "id",
            "execution_sha256": "sha",
            "kind": "start_kind",
        },
        "query": {"attempt_id": "id"},
    },
    "result": {
        "diagnose": {},
        "report": {
            "attempt_id": "id",
            "report_number": "integer",
            "status": "status",
            "artifacts": "ids",
        },
        "query": {"attempt_id": "id"},
    },
}


def peer_credentials(connection):
    """Get kernel credentials for a connected Darwin Unix stream; no fallback.

    This authenticates a role UID, not a human or an executable. No socket is
    created, listened on or accepted by this helper.
    """
    if sys.platform != "darwin":
        raise InputError("Darwin peer credential adapter unavailable")
    if connection.family != socket.AF_UNIX or connection.type != socket.SOCK_STREAM:
        raise InputError("connected Unix stream required")
    try:
        connection.getpeername()
        library = ctypes.CDLL(None, use_errno=True)
        function = library.getpeereid
        function.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint),
                             ctypes.POINTER(ctypes.c_uint)]
        function.restype = ctypes.c_int
        uid = ctypes.c_uint()
        gid = ctypes.c_uint()
        if function(connection.fileno(), ctypes.byref(uid), ctypes.byref(gid)) != 0:
            raise OSError(ctypes.get_errno(), "getpeereid failed")
    except (OSError, ValueError, AttributeError) as error:
        raise InputError("peer credentials unavailable") from error
    return uid.value, gid.value


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError("duplicate request key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise InputError("nonfinite request number")


def _field(value, kind):
    if kind in ("id", "sha"):
        pattern = _ID if kind == "id" else _SHA
        return isinstance(value, str) and pattern.fullmatch(value) is not None
    if kind == "integer":
        return type(value) is int and 0 <= value <= 2**63 - 1
    if kind == "ids":
        return (isinstance(value, list) and len(value) <= 1024
                and all(_field(item, "id") for item in value)
                and len(set(value)) == len(value))
    choices = {
        "decision": ("execute", "adopt_gs", "waive_comparison"),
        "start_kind": ("initial", "resume", "retry"),
        "status": ("running", "ended", "failed", "unknown"),
    }
    return isinstance(value, str) and value in choices[kind]


def check_request(connection, raw, *, endpoint, principals):
    """Authenticate peer role and validate a bounded request, without execution.

    No source/display/permit/attempt state is trusted or changed here. The
    protected dispatcher and independent human review remain unimplemented.
    """
    roles = {"human", "ai", "control", "worker"}
    if (not isinstance(principals, dict) or set(principals) != roles
            or any(type(uid) is not int or uid <= 0 for uid in principals.values())
            or len(set(principals.values())) != len(roles)):
        raise InputError("distinct non-root protected principals required")
    if not isinstance(endpoint, str) or endpoint not in _RULES:
        raise InputError("unknown endpoint")
    peer_uid, peer_gid = peer_credentials(connection)
    role = {"review": "human", "start": "control", "result": "worker"}[endpoint]
    if peer_uid != principals[role]:
        raise InputError("peer role denied")
    if type(raw) is not bytes or not 0 < len(raw) <= 65536:
        raise InputError("request length or encoding refused")
    try:
        request = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                             parse_constant=_invalid_constant)
    except (UnicodeError, ValueError, RecursionError, MemoryError) as error:
        raise InputError("invalid request JSON") from error
    if (not isinstance(request, dict)
            or set(request) != {"protocol", "operation", "request_id", "body"}
            or type(request["protocol"]) is not int or request["protocol"] != 1
            or not _field(request["request_id"], "id")):
        raise InputError("invalid request envelope")
    operation = request["operation"]
    if not isinstance(operation, str) or operation not in _RULES[endpoint]:
        raise InputError("operation denied for endpoint")
    rules = _RULES[endpoint][operation]
    body = request["body"]
    if (not isinstance(body, dict) or set(body) != set(rules)
            or any(not _field(body[key], kind) for key, kind in rules.items())):
        raise InputError("invalid operation body")
    return {
        "endpoint": endpoint,
        "peer_uid": peer_uid,
        "peer_gid": peer_gid,
        "operation_allowed": True,
        "request": request,
        "human_source_verified": False,
        "execution_authorized": False,
        "solver_started": False,
        "not_checked": [
            "protected_principal_configuration_and_deployment",
            "listener_identity_and_client_reciprocal_check",
            "independent_human_session_and_display",
            "current_snapshot_and_permit",
            "attempt_reservation_replay_and_budgets",
        ],
    }

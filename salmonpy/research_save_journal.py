"""Durable replay checks for inert synthetic callbacks, never save authority.

The caller owns the store. Same-user tampering and arbitrary callback side
effects are outside this model. No solver, MPI, restore or GS API is imported.
"""
import copy
import errno
import hashlib
import os

from .errors import InputError
from . import research_sealing as storage
from . import research_writer_releases as releases


def _digest(value):
    return hashlib.sha256(storage._encoded(value)).hexdigest()


def _publish(root, name, value):
    pending = name + ".pending"
    storage._write(root, pending, storage._encoded(value))
    storage._sync(root)
    os.rename(pending, name, src_dir_fd=root, dst_dir_fd=root)
    storage._sync(root)


def _read(root, name):
    _, wrapper = storage._read(root, name)
    if (not isinstance(wrapper, dict) or set(wrapper) != {"record", "sha256"}
            or wrapper["sha256"] != _digest(wrapper["record"])):
        raise InputError("simulation save journal checksum mismatch")
    return wrapper["record"]


def _record(value):
    return {"record": value, "sha256": _digest(value)}


def _expected_result(context, owners):
    releases.CooperativeSaveGuard(context, owners)
    reports = [{
        **{key: value for key, value in context.items() if key != "kind"},
        "mode": "unverified_backend_report",
        "owner_id": owner,
        "state": "released",
        "open_handles": 0,
        "artifacts": list(files),
    } for owner, files in owners.items()]
    result = releases.check_writer_release_reports(context, owners, reports)
    result["cooperative_admission_closed"] = True
    result["mode"] = "simulation_only_callbacks"
    return result


def _proposal_binding(value):
    if value is None:
        return None
    keys = {'project_id', 'proposal_id', 'proposal_sha256', 'case_id', 'kind'}
    if (not isinstance(value, dict) or set(value) != keys
            or any(not storage._identifier(value[key]) for key in ('project_id', 'proposal_id'))
            or not isinstance(value['case_id'], str) or not value['case_id'].strip()
            or len(value['case_id']) > 1024
            or not isinstance(value['proposal_sha256'], str)
            or storage._SHA.fullmatch(value['proposal_sha256']) is None
            or value['kind'] not in ('initial', 'resume', 'retry')):
        raise InputError('exact simulation proposal binding required')
    return copy.deepcopy(value)


def _execution_binding(value):
    if value is None:
        return None
    from .research_start_context import _execution
    if not isinstance(value, dict) or set(value) != {
            'adapter_id', 'snapshot_id', 'execution_sha256', 'components'}:
        raise InputError('exact simulation execution binding required')
    _execution({key: value[key] for key in ('adapter_id', 'snapshot_id', 'execution_sha256')})
    components = value['components']
    required = {'input_sha256', 'code_sha256', 'runtime_sha256'}
    if (not isinstance(components, dict) or not required <= components.keys()
            or components.keys() - required - {'runtime_manifest_sha256', 'loader_runtime_bindings'}):
        raise InputError('input, code and runtime component hashes required')
    for key, digest in components.items():
        if key == 'code_sha256' and digest is None:
            continue
        if key == 'loader_runtime_bindings':
            from .research_runtime_files import _validate_loader_runtime_bindings

            _validate_loader_runtime_bindings(digest)
            continue
        if not isinstance(digest, str) or storage._SHA.fullmatch(digest) is None:
            raise InputError('invalid execution component hash')
    if value['execution_sha256'] != _digest(components):
        raise InputError('execution components differ from fixed digest')
    return copy.deepcopy(value)


def simulate_durable_save(store, callback, *, context, owners, max_bytes, callback_id,
                          proposal_binding=None, execution_binding=None):
    """Run only inert callbacks once, or recheck an already committed result.

    Incomplete intent and failure never trigger another callback. A readable
    complete outcome is revalidated and synced before replay. This is not an
    exactly-once execution service, authenticated log or power-loss guarantee.
    """
    context = copy.deepcopy(context)
    owners = copy.deepcopy(owners)
    expected = _expected_result(context, owners)
    if (not callable(callback) or not storage._identifier(callback_id)
            or type(max_bytes) is not int or not 0 <= max_bytes <= 2**63 - 1):
        raise InputError("bounded simulation save scope required")
    scope = {
        "mode": "simulation_only",
        "context": context,
        "owners": {key: sorted(value) for key, value in owners.items()},
        "max_bytes": max_bytes,
        "callback_id": callback_id,
        "proposal_binding": _proposal_binding(proposal_binding),
        "execution_binding": _execution_binding(execution_binding),
    }
    name = context["save_id"]
    intent_name = name + ".intent.json"
    outcome_name = name + ".outcome.json"
    with storage._store(store):
        parent = storage._open_dir(store)
        try:
            root = storage._child(parent, "simulation-save-journal", create=True)
            storage._sync(parent)
        finally:
            os.close(parent)
        try:
            for item in (intent_name, outcome_name):
                if storage._exists(root, item + ".pending"):
                    raise InputError("unfinished simulation save publication")
            if storage._exists(root, intent_name):
                intent = _read(root, intent_name)
                if intent != {"scope": scope, "state": "running"}:
                    raise InputError("simulation save request differs")
                if not storage._exists(root, outcome_name):
                    raise InputError("simulation save incomplete; do not reinvoke callback")
                outcome = _read(root, outcome_name)
                if not isinstance(outcome, dict) or set(outcome) != {"scope_sha256", "state", "result"}:
                    raise InputError("invalid simulation save outcome")
                if outcome["scope_sha256"] != _digest(scope):
                    raise InputError("simulation save outcome scope differs")
                if outcome["state"] == "failed" and outcome["result"] is None:
                    raise InputError("simulation save failed; do not reinvoke callback")
                if outcome["state"] != "complete" or outcome["result"] != expected:
                    raise InputError("invalid simulation save completion")
                storage._sync(root)
                return copy.deepcopy(outcome["result"])
            if storage._exists(root, outcome_name):
                raise InputError("orphan simulation save outcome")
            _publish(root, intent_name, _record({"scope": scope, "state": "running"}))
            try:
                result = releases.SimulatedSaveCallbacks(context, owners).run(context, callback)
            except BaseException:
                # If failure recording also fails, running intent still blocks replay.
                _publish(root, outcome_name, _record({
                    "scope_sha256": _digest(scope),
                    "state": "failed",
                    "result": None,
                }))
                raise
            _publish(root, outcome_name, _record({
                "scope_sha256": _digest(scope),
                "state": "complete",
                "result": result,
            }))
            return copy.deepcopy(result)
        finally:
            os.close(root)


def _inspect_journal(root, save_id):
    intent_name = save_id + ".intent.json"
    outcome_name = save_id + ".outcome.json"
    has_intent = storage._exists(root, intent_name)
    has_outcome = storage._exists(root, outcome_name)
    pending = any(storage._exists(root, name + ".pending")
                  for name in (intent_name, outcome_name))
    if not has_intent:
        if has_outcome:
            raise InputError("orphan simulation save outcome")
        return "execution_unknown", "pending" if pending else "no_record", None
    intent = _read(root, intent_name)
    if (not isinstance(intent, dict) or set(intent) != {"scope", "state"}
            or intent["state"] != "running"):
        raise InputError("invalid simulation save intent")
    scope = intent["scope"]
    if (not isinstance(scope, dict)
            or set(scope) != {"mode", "context", "owners", "max_bytes", "callback_id", "proposal_binding", "execution_binding"}
            or scope["mode"] != "simulation_only"
            or not storage._identifier(scope["callback_id"])
            or type(scope["max_bytes"]) is not int
            or not 0 <= scope["max_bytes"] <= 2**63 - 1):
        raise InputError("invalid simulation save scope")
    _proposal_binding(scope["proposal_binding"])
    _execution_binding(scope["execution_binding"])
    expected = _expected_result(scope["context"], scope["owners"])
    if scope["context"]["save_id"] != save_id:
        raise InputError("simulation save identifier differs")
    if not has_outcome:
        return "execution_unknown", "pending" if pending else "intent_without_outcome", scope
    outcome = _read(root, outcome_name)
    if (not isinstance(outcome, dict) or set(outcome) != {"scope_sha256", "state", "result"}
            or outcome["scope_sha256"] != _digest(scope)):
        raise InputError("invalid simulation save outcome scope")
    if outcome["state"] == "failed" and outcome["result"] is None:
        state = "failed"
    elif (outcome["state"] == "complete"
          and storage._encoded(outcome["result"]) == storage._encoded(expected)):
        state = "success"
    else:
        raise InputError("invalid simulation save result")
    if pending:
        return "execution_unknown", "pending", scope
    return state, "validated_simulation_record", scope


def query_simulated_save(store, save_id):
    """Read a bounded journal snapshot; never create, sync, invoke or repair.

    Success describes a synthetic callback record, not scientific success or
    permission. Missing/busy/inaccessible records cannot prove nonexecution.
    Existing flock is opened read-only; shared acquisition is nonblocking.
    Ordinary filesystem reads may update access times under the OS policy.
    """
    if not storage._identifier(save_id):
        raise InputError("simulation save identifier required")
    base = os.path.abspath(os.fspath(store))
    directory = os.path.join(base, "simulation-save-journal")
    result = {
        "mode": "simulation_only_query",
        "status": "execution_unknown",
        "reason": "unavailable",
        "save_id": save_id,
        "records": {
            "intent": os.path.join(directory, save_id + ".intent.json"),
            "outcome": os.path.join(directory, save_id + ".outcome.json"),
            "intent_pending": os.path.join(directory, save_id + ".intent.json.pending"),
            "outcome_pending": os.path.join(directory, save_id + ".outcome.json.pending"),
        },
        "source_verified": False,
        "checkpoint_commit_allowed": False,
        "restart_registered": False,
        "execution_authorized": False,
    }
    parent = None
    lock = None
    root = None
    try:
        parent = storage._open_dir(base)
        lock = storage._regular(parent, "seal.lock")
        try:
            storage.fcntl.flock(lock, storage.fcntl.LOCK_SH | storage.fcntl.LOCK_NB)
        except BlockingIOError:
            result["reason"] = "busy"
            return result
        root = storage._child(parent, "simulation-save-journal")
        try:
            status, reason, scope = _inspect_journal(root, save_id)
        except OSError as error:
            if error.errno == errno.ELOOP:
                result["status"] = "corrupt"
                result["reason"] = "linked_record_refused"
            else:
                result["reason"] = "record_io_unavailable"
            return result
        except (InputError, ValueError, TypeError, KeyError):
            result["status"] = "corrupt"
            result["reason"] = "invalid_record"
            return result
        result["status"] = status
        result["reason"] = reason
        if scope is not None:
            result["step"] = scope["context"]["step"]
            result["attempt_id"] = scope["context"]["attempt_id"]
            result["proposal_binding"] = copy.deepcopy(scope["proposal_binding"])
            result["execution_binding"] = copy.deepcopy(scope["execution_binding"])
        return result
    except (OSError, InputError):
        return result
    finally:
        for fd in (root, lock, parent):
            if fd is not None:
                os.close(fd)

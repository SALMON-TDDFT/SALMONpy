"""Model writer barriers, optional OS child-exit checks and index preflight.

OS observations cover registered direct children only, never a complete writer
scope. No GS is adopted and no backend is restored.
A simulation candidate is available only after byte sealing, existing index
validation and a separate durable candidate record. No raw byte seal suffices.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
import posixpath
import threading

from . import research_sealing as sealing
from .errors import InputError
from .research_os_writers import RegisteredChildWriterGuard, validate_exit_observation


def _digest(value):
    return hashlib.sha256(sealing._encoded(value)).hexdigest()


def _copy(value):
    import json
    return json.loads(sealing._encoded(value))


def _observation(value, attempt_id):
    fields = {"mode", "attempt_id", "scope_id", "generation", "admission_closed",
              "inventory_complete", "writers"}
    if (not isinstance(value, dict) or set(value) != fields
            or value["mode"] != "simulation_only" or value["attempt_id"] != attempt_id
            or not sealing._identifier(value["scope_id"])
            or type(value["generation"]) is not int or value["generation"] < 0
            or value["admission_closed"] is not True or value["inventory_complete"] is not True
            or not isinstance(value["writers"], list) or not 0 < len(value["writers"]) <= 1024):
        raise InputError("complete closed simulated writer inventory required")
    identifiers = set()
    identities = set()
    for writer in value["writers"]:
        if (not isinstance(writer, dict)
                or set(writer) != {"writer_id", "pid", "start_time_ns", "state", "exit_code"}
                or not sealing._identifier(writer["writer_id"])
                or type(writer["pid"]) is not int or writer["pid"] <= 0
                or type(writer["start_time_ns"]) is not int or writer["start_time_ns"] <= 0
                or writer["state"] != "exited" or type(writer["exit_code"]) is not int):
            raise InputError("all simulated writers must have observed exits")
        identity = (writer["pid"], writer["start_time_ns"])
        if writer["writer_id"] in identifiers or identity in identities:
            raise InputError("duplicate simulated writer identity")
        identifiers.add(writer["writer_id"])
        identities.add(identity)
    return _copy(value)


class SimulatedWriterGuard:
    """Freeze a synthetic inventory while sealing; never inspect or stop a PID.

    This lock protects only model updates. It cannot certify real OS quiescence.
    A real supervisor and protected admission mechanism remain unimplemented.
    """
    def __init__(self, observation):
        self._lock = threading.Lock()
        self._value = _copy(observation)

    def update(self, observation):
        if not self._lock.acquire(blocking=False):
            raise InputError("simulated writer barrier held")
        try:
            self._value = _copy(observation)
        finally:
            self._lock.release()

    @contextmanager
    def hold(self, attempt_id):
        if not self._lock.acquire(blocking=False):
            raise InputError("simulated writer barrier busy")
        try:
            yield _observation(self._value, attempt_id)
        finally:
            self._lock.release()


def _descriptor(value):
    if (not isinstance(value, dict)
            or set(value) != {"kind", "directory", "manifest_sha256", "step", "field_step"}
            or value["kind"] != "coupled-index-serial"
            or not isinstance(value["directory"], str)
            or not isinstance(value["manifest_sha256"], str)
            or sealing._SHA.fullmatch(value["manifest_sha256"]) is None
            or any(type(value[key]) is not int or value[key] < 0
                   for key in ("step", "field_step"))):
        raise InputError("registered serial coupled-index descriptor required")
    sealing._names([value["directory"] + "/index.json"])
    return _copy(value)


def _validate_checkpoint(artifact, descriptor, names):
    """Reuse read_checkpoint_bundle; first forbid payload references outside seal."""
    from . import checkpointing
    root = sealing._open_dir(artifact)
    try:
        index_name = descriptor["directory"] + "/index.json"
        raw, index = sealing._read(root, index_name)
        if hashlib.sha256(raw).hexdigest() != descriptor["manifest_sha256"]:
            raise InputError("checkpoint index differs from expected manifest")
        if (not isinstance(index, dict)
                or index.get("schema") != "salmonpy.coupled-checkpoint-index/1"
                or type(index.get("ranks")) is not int or index["ranks"] != 1
                or not isinstance(index.get("entries"), list) or len(index["entries"]) != 1):
            raise InputError("serial checkpoint index required; no MPI fallback")
        referenced = {index_name}
        for entry in index["entries"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("files"), dict):
                raise InputError("checkpoint file references required")
            for item in entry["files"].values():
                if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                    raise InputError("invalid checkpoint file reference")
                path = item["path"]
                if path.startswith("/") or "\\" in path or "\x00" in path:
                    raise InputError("checkpoint reference outside sealed files")
                relative = posixpath.normpath(posixpath.join(descriptor["directory"], path))
                if relative not in names:
                    raise InputError("checkpoint reference outside sealed files")
                referenced.add(relative)
        if referenced != set(names):
            raise InputError("checkpoint inventory differs from registered files")
        identity = os.fstat(root)
        try:
            result = checkpointing.read_checkpoint_bundle(
                Path(artifact) / descriptor["directory"],
                manifest_sha256=descriptor["manifest_sha256"],
            )
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise InputError("checkpoint index preflight failed: " + str(error)) from error
        after = sealing._open_dir(artifact)
        try:
            now = os.fstat(after)
            if (now.st_dev, now.st_ino) != (identity.st_dev, identity.st_ino):
                raise InputError("checkpoint root changed during validation")
        finally:
            os.close(after)
        if (result["step"] != descriptor["step"]
                or result["field_step"] != descriptor["field_step"]
                or result["state_modified"] is not False):
            raise InputError("checkpoint accepted-step binding differs")
        return {
            "validator": "read_checkpoint_bundle",
            "validator_sha256": hashlib.sha256(Path(checkpointing.__file__).read_bytes()).hexdigest(),
            "manifest_sha256": result["manifest_sha256"],
            "step": result["step"],
            "field_step": result["field_step"],
            "state_modified": False,
        }
    finally:
        os.close(root)


def _scope(attempt_id, seal_id, request_sha256, names, descriptor, max_bytes, *, require_os_exits=False):
    names = sealing._names(names)
    if (not sealing._identifier(attempt_id) or not sealing._identifier(seal_id)
            or not isinstance(request_sha256, str)
            or sealing._SHA.fullmatch(request_sha256) is None
            or type(max_bytes) is not int or not 0 <= max_bytes <= 2**63 - 1):
        raise InputError("invalid checkpoint commit scope")
    return {
        "attempt_id": attempt_id,
        "seal_id": seal_id,
        "request_sha256": request_sha256,
        "names": names,
        "checkpoint": _descriptor(descriptor),
        "max_bytes": max_bytes,
        "require_os_exits": require_os_exits,
    }


def _summary(record, *, new):
    return {
        "mode": "simulation_only",
        "simulation_candidate_available": True,
        "simulation_new_candidate": new,
        "record": _copy(record),
        "registered_os_writer_exits_checked": record["os_writer_exits"] is not None,
        "whole_writer_scope_verified": False,
        "restart_registered": False,
        "human_source_verified": False,
        "execution_authorized": False,
        "solver_started": False,
        "not_checked": ["real_supervisor_and_writer_quiescence", "protected_store_deployment",
                        "native_payload_semantics", "human_adoption_and_restart_permission",
                        "physical_power_loss_durability"],
    }



def _intent(candidates, scope, observation, *, os_exits=None, create=False):
    expected = {
        "mode": "simulation_only",
        "scope": scope,
        "writer_observation_sha256": _digest(observation),
        "os_writer_exits_sha256": _digest(os_exits),
    }
    name = scope["seal_id"] + ".intent.json"
    if sealing._exists(candidates, name):
        _, stored = sealing._read(candidates, name)
        if stored != expected:
            raise InputError("checkpoint save intent differs on replay")
    elif create:
        sealing._write(candidates, name, sealing._encoded(expected))
    else:
        raise InputError("checkpoint save intent is missing")
    sealing._sync(candidates)
    return _digest(expected)


def _read_candidate(sealed, receipts, candidates, store, scope, max_bytes):
    _, wrapper = sealing._read(candidates, scope["seal_id"] + ".json")
    if not isinstance(wrapper, dict) or set(wrapper) != {"record", "sha256"}:
        raise InputError("invalid checkpoint candidate record")
    record = wrapper["record"]
    if (not isinstance(record, dict)
            or set(record) != {"mode", "scope", "writer_observation", "intent_sha256",
                               "os_writer_exits", "byte_receipt_sha256", "validation"}
            or wrapper["sha256"] != _digest(record) or record["scope"] != scope
            or record["mode"] != "simulation_only"):
        raise InputError("checkpoint candidate scope or checksum differs")
    _observation(record["writer_observation"], scope["attempt_id"])
    os_exits = record["os_writer_exits"]
    if scope["require_os_exits"]:
        _bind_os_exits(os_exits, record["writer_observation"], scope["attempt_id"])
    elif os_exits is not None:
        raise InputError("unexpected OS writer exit evidence")
    intent_digest = _intent(candidates, scope, record["writer_observation"], os_exits=os_exits)
    if record["intent_sha256"] != intent_digest:
        raise InputError("checkpoint candidate intent differs")
    byte_scope = {key: scope[key] for key in ("attempt_id", "seal_id", "request_sha256", "names")}
    byte_result = sealing._verify(sealed, receipts, byte_scope, max_bytes)
    if record["byte_receipt_sha256"] != _digest(byte_result["receipt"]):
        raise InputError("checkpoint byte receipt differs")
    validation = _validate_checkpoint(Path(store) / "sealed" / scope["seal_id"],
                                      scope["checkpoint"], scope["names"])
    if record["validation"] != validation:
        raise InputError("checkpoint validation differs")
    sealing._sync(candidates)
    return _summary(record, new=False)


def _read_checkpoint(store, *, attempt_id, seal_id, request_sha256,
                     names, checkpoint, max_bytes, require_os_exits):
    """Return only a committed, rechecked simulation candidate; never restore."""
    scope = _scope(attempt_id, seal_id, request_sha256, names, checkpoint, max_bytes,
                   require_os_exits=require_os_exits)
    with sealing._store(store) as (_, sealed, receipts):
        root = sealing._open_dir(store)
        try:
            candidates = sealing._child(root, "checkpoint-candidates")
        finally:
            os.close(root)
        try:
            return _read_candidate(sealed, receipts, candidates, store, scope, max_bytes)
        finally:
            os.close(candidates)


def _commit_checkpoint(source, store, *, writer_guard, os_writer_guard, attempt_id,
                       seal_id, request_sha256, names, checkpoint, max_bytes):
    """Seal bytes under a simulated writer barrier, validate, then publish candidate.

    Real writer observation receipts/probes are not imported or upgraded. This
    function has no backend restore, GS declaration or calculation path.
    """
    require_os_exits = os_writer_guard is not None
    if require_os_exits and type(os_writer_guard) is not RegisteredChildWriterGuard:
        raise InputError("owned OS writer guard required")
    scope = _scope(attempt_id, seal_id, request_sha256, names, checkpoint, max_bytes,
                   require_os_exits=require_os_exits)
    with sealing._store(store) as (_, sealed, receipts):
        root = sealing._open_dir(store)
        candidates = None
        try:
            candidates = sealing._child(root, "checkpoint-candidates", create=True)
            sealing._sync(root)
        except BaseException:
            if candidates is not None:
                os.close(candidates)
            raise
        finally:
            os.close(root)
        try:
            if sealing._exists(candidates, seal_id + ".json"):
                return _read_candidate(sealed, receipts, candidates, store, scope, max_bytes)
        finally:
            os.close(candidates)
    if type(writer_guard) is not SimulatedWriterGuard:
        raise InputError("explicit simulated writer guard required")
    with ExitStack() as barriers:
        os_exits = (barriers.enter_context(os_writer_guard.hold(attempt_id))
                    if require_os_exits else None)
        observation = barriers.enter_context(writer_guard.hold(attempt_id))
        if require_os_exits:
            _bind_os_exits(os_exits, observation, attempt_id)
        with sealing._store(store) as (_, sealed, receipts):
            root = sealing._open_dir(store)
            try:
                candidates = sealing._child(root, "checkpoint-candidates")
            finally:
                os.close(root)
            try:
                if sealing._exists(candidates, seal_id + ".json"):
                    return _read_candidate(sealed, receipts, candidates, store, scope, max_bytes)
                intent_digest = _intent(candidates, scope, observation, os_exits=os_exits, create=True)
            finally:
                os.close(candidates)
        byte_result = sealing.seal_artifacts(
            source, store, attempt_id=attempt_id, seal_id=seal_id,
            request_sha256=request_sha256, names=names, max_bytes=max_bytes,
        )
        with sealing._store(store) as (_, sealed, receipts):
            root = sealing._open_dir(store)
            try:
                candidates = sealing._child(root, "checkpoint-candidates")
            finally:
                os.close(root)
            try:
                if sealing._exists(candidates, seal_id + ".json"):
                    return _read_candidate(sealed, receipts, candidates, store, scope, max_bytes)
                byte_scope = {key: scope[key] for key in ("attempt_id", "seal_id", "request_sha256", "names")}
                verified = sealing._verify(sealed, receipts, byte_scope, max_bytes)
                if verified["receipt"] != byte_result["receipt"]:
                    raise InputError("byte seal changed before checkpoint validation")
                validation = _validate_checkpoint(Path(store) / "sealed" / seal_id,
                                                  scope["checkpoint"], scope["names"])
                if _intent(candidates, scope, observation, os_exits=os_exits) != intent_digest:
                    raise InputError("checkpoint intent changed before publication")
                record = {
                    "mode": "simulation_only",
                    "scope": scope,
                    "writer_observation": observation,
                    "os_writer_exits": os_exits,
                    "intent_sha256": intent_digest,
                    "byte_receipt_sha256": _digest(verified["receipt"]),
                    "validation": validation,
                }
                wrapper = {"record": record, "sha256": _digest(record)}
                pending = seal_id + ".pending"
                sealing._write(candidates, pending, sealing._encoded(wrapper))
                os.rename(pending, seal_id + ".json", src_dir_fd=candidates, dst_dir_fd=candidates)
                sealing._sync(candidates)
                return _summary(record, new=True)
            finally:
                os.close(candidates)



def _bind_os_exits(os_exits, observation, attempt_id):
    validate_exit_observation(os_exits, attempt_id)
    actual = {(item["writer_id"], item["pid"]) for item in os_exits["writers"]}
    modeled = {(item["writer_id"], item["pid"]) for item in observation["writers"]}
    if os_exits["scope_id"] != observation["scope_id"] or actual != modeled:
        raise InputError("OS writer set differs from modeled checkpoint writer inventory")


def simulate_checkpoint_commit(source, store, *, writer_guard, attempt_id,
                               seal_id, request_sha256, names, checkpoint, max_bytes):
    """Synthetic-only candidate path; never claims OS writer observations."""
    return _commit_checkpoint(
        source, store, writer_guard=writer_guard, os_writer_guard=None,
        attempt_id=attempt_id, seal_id=seal_id, request_sha256=request_sha256,
        names=names, checkpoint=checkpoint, max_bytes=max_bytes,
    )


def commit_observed_checkpoint(source, store, *, writer_guard, os_writer_guard,
                               attempt_id, seal_id, request_sha256, names, checkpoint, max_bytes):
    """Require real registered-child exits in addition to the model barrier.

    Completeness for descendants and other ranks remains unverified; this path
    still does not register a production restart or authenticate human approval.
    """
    if type(os_writer_guard) is not RegisteredChildWriterGuard:
        raise InputError("owned OS writer guard required")
    return _commit_checkpoint(
        source, store, writer_guard=writer_guard, os_writer_guard=os_writer_guard,
        attempt_id=attempt_id, seal_id=seal_id, request_sha256=request_sha256,
        names=names, checkpoint=checkpoint, max_bytes=max_bytes,
    )


def read_simulated_checkpoint(store, *, attempt_id, seal_id, request_sha256,
                              names, checkpoint, max_bytes):
    """Read a synthetic-only candidate, rejecting observed-path scope changes."""
    return _read_checkpoint(
        store, attempt_id=attempt_id, seal_id=seal_id, request_sha256=request_sha256,
        names=names, checkpoint=checkpoint, max_bytes=max_bytes, require_os_exits=False,
    )


def read_observed_checkpoint(store, *, attempt_id, seal_id, request_sha256,
                             names, checkpoint, max_bytes):
    """Read historical registered-child exit evidence and checkpoint preflight.

    Never query a recycled PID as if it were the original child; never restore.
    """
    return _read_checkpoint(
        store, attempt_id=attempt_id, seal_id=seal_id, request_sha256=request_sha256,
        names=names, checkpoint=checkpoint, max_bytes=max_bytes, require_os_exits=True,
    )

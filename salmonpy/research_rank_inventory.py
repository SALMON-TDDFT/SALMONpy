"""Collective registration and offline comparison of reported MPI membership and checkpoint I/O releases."""
from dataclasses import asdict, dataclass
import hashlib
import json
import secrets
from time import monotonic_ns

from .distributed import ParallelPlan
from .errors import InputError, RuntimeFailure
from .research_ingress import _field
from .research_job_authority import JobAuthority
from .research_sealing import _encoded
from .research_writer_releases import check_writer_release_reports, release_layout_sha256


def _token(value):
    return type(value) is str and value.isprintable() and bool(value.strip())


def _index(rows, size, fields):
    if type(rows) is not list or len(rows) != size:
        raise InputError("one record per world rank required, including idle ranks")
    indexed = {}
    for row in rows:
        if type(row) is not dict or set(row) != fields:
            raise InputError("exact rank record fields required")
        rank = row["world_rank"]
        if type(rank) is not int or not 0 <= rank < size or rank in indexed:
            raise InputError("invalid or duplicate world rank")
        indexed[rank] = row
    return [indexed[i] for i in range(size)]


def _prepare(plan, world_size, artifacts_by_rank, job_id, job_step_id, attempt_id):
    if (not isinstance(plan, ParallelPlan) or type(world_size) is not int
            or type(artifacts_by_rank) is not dict or len(artifacts_by_rank) != world_size
            or any(type(i) is not int or not 0 <= i < world_size for i in artifacts_by_rank)):
        raise InputError("explicit artifact lists for all planned ranks required")
    owners = {f"rank-{i}": files
              for i, files in artifacts_by_rank.items()}
    layout = release_layout_sha256(owners)
    owners = {key: sorted(files) for key, files in owners.items()}
    plan.validate(world_size)
    scope = dict(job_id=job_id, job_step_id=job_step_id, attempt_id=attempt_id)
    if not all(map(_token, scope.values())) or not _field(attempt_id, "id"):
        raise InputError("job, job step and attempt required")
    return scope, owners, layout


@dataclass(frozen=True, init=False)
class ReportedRankInventory:
    """Freeze declarations before a save. Process instances must distinguish PID reuse."""

    _snapshot: bytes

    def __init__(self, plan, *, world_size, job_id, job_step_id, attempt_id,
                 artifacts_by_rank, registrations):
        scope, owners, layout = _prepare(plan, world_size, artifacts_by_rank,
                                         job_id, job_step_id, attempt_id)
        rows = _index(registrations, world_size, set(scope) | {
            "world_rank", "group", "group_rank", "node_id", "process_instance"})
        seen = set()
        for group in plan.groups:
            for local, rank in enumerate(group.ranks):
                row = rows[rank]
                for key, value in scope.items():
                    if row[key] != value:
                        raise InputError(f"rank {rank} has a different {key}")
                if (row["group"] != group.name or type(row["group_rank"]) is not int
                        or row["group_rank"] != local):
                    raise InputError(f"rank {rank} differs from planned group or local rank")
                process = row["node_id"], row["process_instance"]
                if not all(map(_token, process)) or process in seen:
                    raise InputError(f"rank {rank} has missing or duplicate process identity")
                seen.add(process)
        snapshot = dict(scope=scope, groups=[asdict(g) for g in plan.groups],
                        registrations=rows, owners=owners, layout_sha256=layout)
        object.__setattr__(self, "_snapshot", _encoded(snapshot))

    @property
    def inventory_sha256(self):
        return hashlib.sha256(self._snapshot).hexdigest()

    @property
    def layout_sha256(self):
        return json.loads(self._snapshot)["layout_sha256"]

    def check_job_releases(self, context, envelopes, read_job_members, *, max_age_ns, authority):
        """Check one live response on the coordinator's monotonic clock.

        read_job_members(request_id) must obtain a new complete MPI-step roster
        (including idle ranks), with its own save_id, generation and step.
        observed_ns marks acquisition on this coordinator, never a remote clock
        or the time an old cached roster was returned. Return the authenticated
        envelope. A successful check consumes the generation for this stream.
        """
        if type(authority) is not JobAuthority:
            raise InputError("pinned job authority required")
        if type(max_age_ns) is not int or max_age_ns <= 0:
            raise InputError("positive integer job membership age limit required")
        result = self.check_releases(context, envelopes)
        scope = result["scope"]
        request_id = secrets.token_hex(32)
        started = monotonic_ns()
        try:
            envelope = read_job_members(request_id)
        except Exception as exc:
            raise RuntimeFailure(f"job membership lookup failed ({type(exc).__name__})") from exc
        received = monotonic_ns()
        job = authority.verify(envelope)
        epoch = ("save_id", "generation", "step")
        fields = set(scope) | set(epoch) | {"request_id", "observed_ns", "complete", "members"}
        if type(job) is not dict or set(job) != fields:
            raise InputError("exact job membership fields required")
        if type(job["request_id"]) is not str or job["request_id"] != request_id:
            raise InputError("job membership request mismatch or replay")
        for key in epoch:
            expected = result["context"][key]
            if type(job[key]) is not type(expected) or job[key] != expected:
                raise InputError(f"job membership differs on {key}")
        observed = job["observed_ns"]
        if type(observed) is not int or not started <= observed <= received:
            raise InputError("job observation outside request interval")
        for key, value in scope.items():
            if not _token(job[key]) or job[key] != value:
                raise InputError(f"job membership differs on {key}")
        if job["complete"] is not True or type(job["members"]) is not list:
            raise InputError("complete job membership required")
        registrations = result["registrations"]
        members = {}
        seen = set()
        for entry in job["members"]:
            if type(entry) is not dict or set(entry) != {"world_rank", "node_id", "process_instance"}:
                raise InputError("job member requires rank, node and process instance")
            rank = entry["world_rank"]
            if type(rank) is not int or rank < 0 or rank in members:
                raise InputError("invalid or duplicate job rank")
            identity = entry["node_id"], entry["process_instance"]
            if not all(map(_token, identity)) or identity in seen:
                raise InputError(f"job rank {rank} has invalid or duplicate process identity")
            seen.add(identity)
            members[rank] = identity
        expected = set(range(len(registrations)))
        missing = sorted(expected - members.keys())
        extra = sorted(members.keys() - expected)
        if missing or extra:
            raise InputError(f"ranks missing from job {missing}, unregistered in MPI {extra}")
        for rank, row in enumerate(registrations):
            node, instance = members[rank]
            if node != row["node_id"] or instance != row["process_instance"]:
                raise InputError(f"job rank {rank} node or process differs from MPI")
        generation = result["context"]["generation"]
        with authority.advance(generation) as previous:
            checked = monotonic_ns()
            if checked < received or checked - started > max_age_ns:
                raise InputError("job membership deadline exceeded or clock regressed")
        finished = monotonic_ns()
        if finished < checked or finished - started > max_age_ns:
            raise RuntimeFailure("membership deadline exceeded after generation committed")
        result.update(job_membership_matched=True, job_membership_authenticated=True,
                      external_generation_anchor_matched=True,
                      monotonic_counter_generation=generation,
                      counter_id=authority.counter_id, counter_epoch=authority.counter_epoch,
                      counter_response_authenticated=True,
                      counter_endpoint=authority.endpoint, counter_endpoint_matched=True,
                      counter_attachment_epoch=authority.attachment_epoch,
                      generation_witness_matched=True,
                      membership_source=authority.source, save_stream=authority.stream,
                      previous_generation=None if previous == -1 else previous,
                      job_membership_window=dict(request_id=request_id, started_ns=started,
                                                 observed_ns=observed, received_ns=received,
                                                 checked_ns=finished, max_age_ns=max_age_ns))
        result["not_checked"].extend(["observer_independence_and_actual_collection_time",
                                      "external_anchor_durability_and_independence",
                                      "counter_hardware_and_rollback_resistance",
                                      "counter_observer_independence_and_physical_binding",
                                      "attachment_event_coverage_and_persistence"])
        return result

    def check_releases(self, context, envelopes):
        """Compare one epoch without authenticating senders or authorizing commit."""
        saved = json.loads(self._snapshot)
        if type(context) is not dict or context.get("attempt_id") != saved["scope"]["attempt_id"]:
            raise InputError("save attempt differs from registered attempt")
        rows = saved["registrations"]
        ordered = _index(envelopes, len(rows), {
            "world_rank", "node_id", "process_instance", "inventory_sha256", "report"})
        digest = self.inventory_sha256
        reports = []
        for rank, (row, envelope) in enumerate(zip(rows, ordered)):
            if envelope["inventory_sha256"] != digest:
                raise InputError(f"rank {rank} reported a different inventory")
            for key in ("node_id", "process_instance"):
                if envelope[key] != row[key]:
                    raise InputError(f"rank {rank} changed {key}")
            report = envelope["report"]
            if type(report) is not dict or report.get("owner_id") != f"rank-{rank}":
                raise InputError(f"rank {rank} reported another owner")
            reports.append(report)
        result = check_writer_release_reports(context, saved["owners"], reports)
        result.update(scope=saved["scope"], inventory_sha256=digest, registrations=rows,
                      whole_writer_scope_verified=False)
        result["not_checked"].append("independent_job_and_process_inventory")
        return result


def collect_rank_inventory(world, parallel, read_identity, *, job_id, job_step_id,
                           attempt_id, artifacts_by_rank):
    """Call on every rank of the live world used to create ParallelContext.

    On the MPI main thread, read_identity() supplies a plain dict containing
    observed job_id, job_step_id, attempt_id, node_id and process_instance.
    The last token must be stable for one process lifetime and change on reuse.
    Expected scope comes separately from the coordinator. No MPI initialization,
    scheduler queries or authentication are performed by this function.
    """
    rank, size = world.rank, world.size
    try:
        if parallel.closed:
            raise InputError("closed parallel context")
        plan = parallel.plan
        scope, owners, layout = _prepare(plan, size, artifacts_by_rank,
                                         job_id, job_step_id, attempt_id)
        contract = dict(scope=scope, layout=layout, groups=[asdict(g) for g in plan.groups])
        digest = hashlib.sha256(_encoded(contract)).hexdigest()
        local = parallel.solver_comm
        if local.size != len(parallel.group.ranks):
            raise InputError("solver communicator size differs from group")
        try:
            identity = read_identity()
        except Exception as exc:
            raise InputError(f"identity provider failed ({type(exc).__name__})") from exc
        if (type(identity) is not dict or set(identity) != set(scope) | {"node_id", "process_instance"}
                or not all(map(_token, identity.values()))):
            raise InputError("invalid job or process identity fields")
        row = dict(identity, world_rank=rank, group=parallel.group.name, group_rank=local.rank)
        packet = (None, digest, row)
    except Exception as exc:
        # Still enter the collective on local failure. Never transmit callback text.
        reason = str(exc) if isinstance(exc, InputError) else type(exc).__name__
        packet = (reason, None, None)

    try:
        packets = world.allgather(packet)
    except Exception as exc:
        raise RuntimeFailure("participant allgather failed") from exc
    if type(packets) is not list or len(packets) != size:
        raise InputError("incomplete participant allgather")
    rows = []
    for sender, item in enumerate(packets):
        if type(item) is not tuple or len(item) != 3:
            raise InputError(f"rank {sender} malformed registration")
        error, fingerprint, record = item
        if error is not None:
            raise InputError(f"rank {sender} registration failed: {error}")
        if fingerprint != packets[0][1]:
            raise InputError(f"rank {sender} disagrees on scope, plan or artifacts")
        if type(record) is not dict or record.get("world_rank") != sender:
            raise InputError(f"rank {sender} registration sender mismatch")
        rows.append(record)
    if packets[rank] != packet:
        raise InputError("local registration missing from collective")
    return ReportedRankInventory(plan, world_size=size, registrations=rows,
                                 artifacts_by_rank={i: owners[f"rank-{i}"] for i in range(size)},
                                 **scope)

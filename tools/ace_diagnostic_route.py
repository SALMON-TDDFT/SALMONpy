"""Single-receiver ACE diagnostics for the generated test-only checkpoint route."""
from contextlib import ExitStack
from copy import deepcopy
import json
from hashlib import sha256

from ace_handle_trial import HandleTrial
from ace_observation_pair import ObservationPair
from ace_reference_binding import verify_reference


class Diagnostic:
    def __init__(self, trial, receiver, point, manifest_sha256, assembly_sha256, *, assembly=None,
                 reference=None, donors=None, record_dir=None):
        self.record_dir = record_dir
        self._archive = None
        self._policy = (trial, receiver, point, manifest_sha256, assembly_sha256)
        self.assembly = assembly
        self.reference = reference
        self.donors = donors
        self.admitted_rank = None
        self.stack = ExitStack()
        self.client = None
        self.used = False
        self.report = dict(policy=self.policy, publication="not_attempted")

    @property
    def policy(self):
        return self._policy

    def admit(self, world, manifest, raw, signature, shards, layouts):
        trial, rank, point, digest, assembly_digest = self.policy
        if self.used or self.admitted_rank is not None or type(trial) is not int or not 0 < trial < 2**63:
            raise ValueError("invalid or reused diagnostic trial")
        if type(rank) is not int or not 0 <= rank < world.size or type(point) is not int:
            raise ValueError("invalid receiver")
        if sha256(raw).hexdigest() != digest or json.loads(raw) != manifest:
            raise ValueError("diagnostic manifest mismatch")
        if (not isinstance(assembly_digest, str) or len(assembly_digest) != 64
                or any(c not in "0123456789abcdef" for c in assembly_digest)):
            raise ValueError("invalid assembly digest")
        participant = signature["participants"][rank]
        if "descriptors" in signature:
            if type(participant) is not int or participant != rank:
                raise ValueError("expected a single full-k HSE receiver")
            participant = signature["descriptors"][str(rank)]
        groups = signature["groups"] if "groups" in signature else participant["groups"]
        group, = [g for g in groups if rank in g["ranks"]]
        backend = participant["states"][str(point)]["backend"]
        if (group["role"] != "material" or group["ranks"] != [rank] or point not in group["point_ids"]
                or backend["decomposition"] != [1]*5 or backend["electronic_repartition"] != "hse-k-orbital/4"):
            raise ValueError("expected a single full-k HSE receiver")
        if world.rank == rank:
            if len(shards[point]) != 4 or layouts[point] != [1, 2, 2, 1, 1]:
                raise ValueError("unexpected ACE donor layout")
            if self.reference.step != manifest["step"] or self.reference.factor_step != manifest["step"]:
                raise ValueError("diagnostic reference step mismatch")

            self._sample = deepcopy(self.reference)
            self._owners = tuple(self.donors)
            self.report["reference"] = verify_reference(
                self.assembly, assembly_digest, manifest, digest, point, shards[point], self._sample, self._owners
            )
        self.admitted_rank = world.rank

    def __enter__(self):
        if self.used or self.admitted_rank is None:
            raise RuntimeError("diagnostic trial not admitted or reused")
        self.used = True
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def bind(self, rank, point, owner, candidate, symbol):
        trial, receiver, selected, _, _ = self.policy
        if not self.used or rank != self.admitted_rank:
            raise ValueError("diagnostic rank mismatch")
        if (rank, point) != (receiver, selected):
            return candidate.stage
        if (self.client is not None or symbol != "sp_fast_hse_repartition_checkpoint"
                or candidate.owner is not owner or candidate.fn is not owner.lib.sp_fast_hse_repartition_checkpoint):
            raise ValueError("wrong diagnostic candidate")
        if self.record_dir is not None:
            self._archive = ObservationPair(self.record_dir, self.policy, candidate.fn.token,
                                            self._sample.step)
            self.report["recording"] = "incomplete"
        self.client = HandleTrial(owner, trial, self._sample, self._owners, archive=self._archive)
        self.report["observation"] = self.client.report

        def stage():
            self.stack.enter_context(self.client)
            result = candidate.stage()
            if result is not candidate:
                raise RuntimeError("candidate changed during staging")
            self.client.staged()
            return result

        return stage

    def require_binding(self, rank):
        if (rank == self.policy[1]) != (self.client is not None):
            raise ValueError("missing or misplaced ACE diagnostic")

    def postcheck(self, world, response):
        self.report["publication"] = "completed"
        error = None
        if world.rank == self.policy[1]:
            try:
                self.client.published()
                if self._archive is not None:
                    self._archive.seal()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        try:
            errors = world.allgather(error)
        except Exception:
            response.failed = True
            raise
        self.report["postcheck_errors"] = errors
        # A malformed collective must never erase a local observation or I/O failure.
        complete = isinstance(errors, (list, tuple)) and len(errors) == world.size
        if error is not None and (not complete or errors[world.rank] != error):
            self.report["local_postcheck_error"] = error
            response.failed = True
            raise RuntimeError(f"ACE diagnostic failed after publication: {error}")
        if not complete or any(item is not None for item in errors):
            response.failed = True
            raise RuntimeError(f"ACE diagnostic failed after publication: {errors}")
        if self._archive is not None:
            self.report.update(recording="verified", pair_sha256=self._archive.receipt)

"""In-memory ACE diagnostic protocol model. No solver, MPI or file operations."""
from copy import deepcopy
from dataclasses import dataclass, field

from ace_transfer_check import Sample, compare


@dataclass(frozen=True)
class Observation:
    trial: str
    rank: int
    phase: str
    sample: Sample
    updates: int = 0


@dataclass
class MockCandidate:
    trial: str
    rank: int
    staged: Observation
    published: Observation
    failures: set = field(default_factory=set)
    state: str = field(default="new", init=False)
    calls: list = field(default_factory=list, init=False)

    def act(self, operation):
        transitions = {
            "stage": ("new", "reserved", "ready"),
            "read_staged": ("ready", "ready", "ready"),
            "discard": ("reserved", "discard_failed", "discarded"),
            "publish": ("ready", "publication_unknown", "published"),
            "read_published": ("published", "published", "published"),
        }
        required, pending, done = transitions[operation]
        if self.state != required and not (operation == "discard" and self.state == "ready"):
            raise ValueError("wrong candidate state")
        self.calls.append(operation)
        self.state = pending
        if operation in self.failures:
            raise RuntimeError("injected " + operation + " failure")
        self.state = done
        if operation.startswith("read_"):
            return deepcopy(getattr(self, operation[5:]))


def simulate(trial, candidates, references, grid, nk):
    """Model a whole-group vote. references maps each receiver rank to (sample, owners)."""
    report = dict(trial=trial, status="rejected", errors=[], comparisons={}, publication="not_attempted")
    errors = report["errors"]

    def error(rank, operation, reason):
        errors.append(dict(rank=rank, operation=operation, reason=str(reason)))

    if not trial or not references or candidates.keys() != references.keys():
        error(None, "preflight", "invalid trial or participant set")
        return report
    for rank, candidate in candidates.items():
        if (candidate.trial, candidate.rank, candidate.state) != (trial, rank, "new"):
            error(rank, "preflight", "foreign or reused candidate")
    if errors:
        return report

    def collective(operation):
        observations = {}
        for rank, candidate in candidates.items():
            try:
                obs = candidate.act(operation)
                if operation.startswith("read_"):
                    if (obs.trial, obs.rank, obs.phase) != (trial, rank, operation[5:]):
                        raise ValueError("trial, rank or phase mismatch")
                    if obs.updates != 0:
                        raise ValueError("intervening updates")
                    observations[rank] = obs.sample
            except (ValueError, RuntimeError, AttributeError) as exc:
                error(rank, operation, exc)
        return observations

    def inspect(phase, samples, staged=None):
        for rank, (ref, owners) in references.items():
            checks = report["comparisons"].setdefault(rank, {})
            pairs = [(f"expected_to_{phase}", ref)]
            if staged is not None:
                pairs.append(("staged_to_published", staged[rank]))
            for name, source in pairs:
                try:
                    result = compare(source, samples.get(rank), owners, grid, nk)
                    checks[name] = result
                    if not result["match"]:
                        error(rank, name, "missing or invalid observation" if rank not in samples else "comparison failed")
                except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
                    error(rank, name, exc)

    collective("stage")
    if not errors:
        staged = collective("read_staged")
        inspect("staged", staged)
    if errors:
        collective("discard")
        report["status"] = "discard_failed" if any(e["operation"] == "discard" for e in errors) else "discarded"
        return report

    collective("publish")
    if errors:
        report.update(status="publication_failed", publication="unknown_or_partial")
        return report
    report["publication"] = "completed"
    inspect("published", collective("read_published"), staged)
    report["status"] = "postcheck_failed" if errors else "verified"
    return report

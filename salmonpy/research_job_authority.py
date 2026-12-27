"""Coordinator-only membership authentication and per-stream generation guard.

Provision once in trusted local storage with SQLite locking. A dedicated secret
is shared by the trusted observer and coordinator only, never broadcast to MPI.
"""
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
import hmac
import json
from pathlib import Path
import secrets
import sqlite3
from typing import Protocol

from .errors import InputError, RuntimeFailure
from .research_ingress import _field
from .research_sealing import _encoded


def _tag(key, domain, source, stream, value):
    if type(key) is not bytes or len(key) < 32:
        raise InputError("dedicated membership key of at least 32 bytes required")
    return hmac.digest(key, _encoded([domain, source, stream, value]), "sha256")


def authenticate_membership(job, *, key, source, stream):
    """Observer side. Bind the complete response to its configured identity."""
    tag = _tag(key, "membership-v1", source, stream, job)
    return {"payload": job, "tag": tag}


class GenerationAnchor(Protocol):
    """Trusted authenticated adapter outside both local restore domains.

    Atomically compare (generation, revision) for the pinned source and stream.
    Only explicit provisioning may create a missing entry (expected=None).
    Otherwise require an exact match and strictly increasing generation.
    Return the new revision only after durable commit, None on conflict.
    Never use a local cache or reset an existing stream on reconnect.
    """

    def compare_exchange(self, source, stream, expected, proposed):
        ...


def counter_proof(key, device_id, epoch, source, stream, nonce, operation, expected, value):
    """Device-side MAC. Epoch must change on a reset independently of the floor."""
    return _tag(key, "counter-proof-v1", source, stream,
                [device_id, epoch, nonce, operation, expected, value])


class MonotonicCounter(Protocol):
    """Pinned, authenticated non-resettable generation floor outside all backups.

    read returns None only for an unallocated stream. compare_raise must durably
    and atomically replace exactly expected with a strictly larger generation.
    Only provisioning may allocate (None -> -1). Return (value, counter_proof) for each nonce.
    A write conflict returns None. No cached reads, wrapping, resets or fallback storage.
    """

    def read(self, source, stream, nonce):
        ...

    def compare_raise(self, source, stream, expected, generation, nonce):
        ...


class CounterObserver(Protocol):
    """Trusted transport observer independent of the device and its credentials.

    Resolve each transaction once to (endpoint, nonce, response MAC, attachment_epoch).
    The trusted controller must advance the epoch on every disconnect/rebind,
    even at the same endpoint. Never derive it from the device or reset it on
    restart. Return no evidence on event gaps, ambiguous or unstable attachments.
    Use an authenticated management channel isolated from device backups.
    """

    def consume(self, nonce):
        ...


@dataclass(frozen=True)
class JobAuthority:
    source: str
    stream: str
    path: Path
    key: bytes = field(repr=False)
    witness_path: Path
    anchor: GenerationAnchor = field(repr=False)
    counter: MonotonicCounter = field(repr=False)
    counter_id: str
    counter_epoch: int
    counter_key: bytes = field(repr=False)
    endpoint: str
    attachment_epoch: int
    observer: CounterObserver = field(repr=False)

    def __post_init__(self):
        if not _field(self.source, "id") or not _field(self.stream, "id"):
            raise InputError("pinned source and stable save stream required")
        for path in (self.path, self.witness_path):
            if not isinstance(path, Path) or not path.is_absolute():
                raise InputError("absolute ledger and witness paths required")
        if self.path.resolve() == self.witness_path.resolve():
            raise InputError("distinct ledger and witness required")
        if not callable(getattr(self.anchor, "compare_exchange", None)):
            raise InputError("external generation anchor required")
        if self.counter is self.anchor or not all(
                callable(getattr(self.counter, method, None)) for method in ("read", "compare_raise")):
            raise InputError("independent monotonic counter required")
        if (not _field(self.counter_id, "id") or not _field(self.counter_epoch, "integer")
                or type(self.counter_key) is not bytes or len(self.counter_key) < 32
                or self.counter_key == self.key):
            raise InputError("pinned counter identity, epoch and dedicated key required")
        if (not _field(self.endpoint, "id") or self.observer is self.counter
                or not callable(getattr(self.observer, "consume", None))):
            raise InputError("pinned endpoint and independent counter observer required")
        if not _field(self.attachment_epoch, "integer"):
            raise InputError("pinned counter attachment epoch required")
        self._seal("ledger", -1, b"")

    def _verify_counter(self, reply, nonce, operation, expected):
        if type(reply) is not tuple or len(reply) != 2:
            raise InputError("authenticated counter response required")
        value, tag = reply
        if value is not None and type(value) is not int:
            raise InputError("invalid counter value")
        proof = counter_proof(self.counter_key, self.counter_id, self.counter_epoch,
                              self.source, self.stream, nonce, operation, expected, value)
        if type(tag) is not bytes or not hmac.compare_digest(tag, proof):
            raise InputError("counter identity, reset epoch or response authentication failed")
        # The device MAC alone is reproducible with copied credentials.
        # Request only by nonce, without supplying the expected peer or tag.
        try:
            observation = self.observer.consume(nonce)
        except Exception as exc:
            raise RuntimeFailure(f"counter endpoint observation unavailable during {operation}") from exc
        if type(observation) is not tuple or len(observation) != 4:
            raise InputError(f"missing or ambiguous counter observation during {operation}")
        endpoint, observed_nonce, observed_tag, attachment = observation
        if (type(observed_nonce) is not str or observed_nonce != nonce
                or type(observed_tag) is not bytes or not hmac.compare_digest(observed_tag, tag)):
            raise InputError(f"counter transaction observation mismatch during {operation}")
        if type(endpoint) is not str or endpoint != self.endpoint:
            raise InputError(f"counter endpoint substitution during {operation}")
        if not _field(attachment, "integer"):
            raise InputError(f"counter attachment history unavailable during {operation}")
        if attachment != self.attachment_epoch:
            raise InputError(f"counter attachment changed during {operation}: "
                             f"expected={self.attachment_epoch}, observed={attachment}")
        return value

    def _check_counter(self, expected):
        nonce = secrets.token_hex(32)
        try:
            reply = self.counter.read(self.source, self.stream, nonce)
        except Exception as exc:
            raise RuntimeFailure("monotonic counter unavailable") from exc
        actual = self._verify_counter(reply, nonce, "read", None)
        if type(actual) is not type(expected) or actual != expected:
            raise InputError(f"monotonic counter mismatch: expected={expected}, observed={actual}")

    def _raise_counter(self, expected, generation):
        nonce = secrets.token_hex(32)
        try:
            reply = self.counter.compare_raise(self.source, self.stream, expected, generation, nonce)
        except Exception as exc:
            raise RuntimeFailure("monotonic counter outcome unknown") from exc
        if reply is None:
            raise RuntimeFailure("monotonic counter conflict")
        receipt = self._verify_counter(reply, nonce, "raise", expected)
        if type(receipt) is not int or receipt != generation:
            raise RuntimeFailure("monotonic counter conflict or invalid receipt")
        self._check_counter(generation)

    def _advance_anchor(self, expected, proposed):
        try:
            receipt = self.anchor.compare_exchange(self.source, self.stream, expected, proposed)
        except Exception as exc:
            raise RuntimeFailure("external generation anchor outcome unknown") from exc
        if receipt is None:
            raise InputError("external generation anchor conflict: rollback or missing record")
        if type(receipt) is not bytes or not hmac.compare_digest(receipt, proposed[1]):
            raise RuntimeFailure("invalid external generation anchor receipt")

    def _seal(self, role, generation, revision):
        binding = _tag(self.counter_key, "counter-binding-v1", self.source, self.stream,
                       [self.counter_id, self.counter_epoch, self.endpoint, self.attachment_epoch])
        return _tag(self.key, "generation-v5", self.source, self.stream,
                    [binding.hex(), role, generation, revision.hex()])

    def provision(self):
        """Bootstrap a new pair only. Pin the witness outside ledger backups."""
        self._check_counter(None)
        revision = secrets.token_bytes(32)
        for role, path in (("ledger", self.path), ("witness", self.witness_path)):
            with path.open("xb"):
                pass
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE watermark (generation INTEGER, revision BLOB, seal BLOB)")
                db.execute("INSERT INTO watermark VALUES (?, ?, ?)",
                           (-1, revision, self._seal(role, -1, revision)))

        self._advance_anchor(None, (-1, revision))
        self._raise_counter(None, -1)

    def verify(self, envelope):
        if type(envelope) is not dict or set(envelope) != {"payload", "tag"}:
            raise InputError("authenticated membership envelope required")
        try:
            job = json.loads(_encoded(envelope["payload"]))
        except (TypeError, ValueError, RecursionError) as exc:
            raise InputError("invalid membership payload") from exc
        tag = envelope["tag"]
        expected = _tag(self.key, "membership-v1", self.source, self.stream, job)
        if type(tag) is not bytes or not hmac.compare_digest(tag, expected):
            raise InputError("membership source authentication failed")
        return job

    @contextmanager
    def _locked(self, role, path):
        try:
            uri = path.as_uri() + "?mode=rw"
            with closing(sqlite3.connect(uri, uri=True)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                rows = db.execute("SELECT generation, revision, seal FROM watermark").fetchmany(2)
                if len(rows) != 1:
                    raise InputError(f"missing or ambiguous {role} record")
                generation, revision, seal = rows[0]
                if (type(generation) is not int or type(seal) is not bytes
                        or type(revision) is not bytes or len(revision) != 32
                        or not hmac.compare_digest(seal, self._seal(role, generation, revision))):
                    raise InputError(f"{role} record authentication failed")
                yield db, (generation, revision)
        except sqlite3.Error as exc:
            raise RuntimeFailure(f"generation {role} unavailable ({type(exc).__name__})") from exc

    @contextmanager
    def advance(self, generation):
        """Commit anchor, counter, witness, then ledger. Never repair divergence implicitly."""
        if not _field(generation, "integer"):
            raise InputError("invalid save generation")
        try:
            if self.path.samefile(self.witness_path):
                raise InputError("distinct ledger and witness required")
        except OSError as exc:
            role = "ledger" if not self.path.exists() else "witness"
            raise RuntimeFailure(f"generation {role} unavailable") from exc
        with self._locked("ledger", self.path) as (ledger, current):
            with self._locked("witness", self.witness_path) as (witness, independent):
                previous = current[0]
                if current != independent:
                    raise InputError(f"generation divergence: ledger={previous}, "
                                     f"witness={independent[0]} (rollback or interrupted update)")
                self._check_counter(previous)
                if generation <= previous:
                    raise InputError(f"generation {generation} already used or behind {previous}")
                revision = secrets.token_bytes(32)
                for role, db in (("ledger", ledger), ("witness", witness)):
                    db.execute("UPDATE watermark SET generation=?, revision=?, seal=?",
                               (generation, revision, self._seal(role, generation, revision)))
                yield previous
                # Both local changes are still tentative. If the remote commit
                # succeeds but a later step fails, the next comparison must fail.
                self._advance_anchor(current, (generation, revision))
                self._raise_counter(previous, generation)

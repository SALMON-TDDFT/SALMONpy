"""Local ACE observation evidence. No solver, restore or MPI entry points."""
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import tempfile

from ace_observer_buffers import decode

_SIZES = (("steps", 8), ("factors", 131072), ("history", 393216),
          ("scalars", 16), ("counts", 192), ("stats", 512))


def _write(path, data):
    # Link only a flushed, complete file. Never overwrite an earlier trial.
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)
    if path.read_bytes() != data:
        raise ValueError("ACE observation readback mismatch")
    return sha256(data).hexdigest()


def _decode(raw):
    fields = {}
    offset = 0
    for name, size in _SIZES:
        fields[name] = raw[offset:offset+size]
        offset += size
    if offset != len(raw):
        raise ValueError("invalid ACE observation length")
    return decode(0, **fields)


def _header(identity, phase):
    return json.dumps(dict(identity, phase=phase), sort_keys=True, allow_nan=False).encode() + b"\n"


class ObservationPair:
    """Reserve a new directory per receiver trial. Partial files are diagnostic only."""

    def __init__(self, directory, policy, token, step):
        self.directory = Path(directory)
        self.directory.mkdir(mode=0o700)
        self.identity = dict(schema="ace-observation-pair/1", policy=list(policy),
                             token=token, step=step, capture_id=secrets.token_hex(16))
        self.hashes = {}
        self.receipt = None

    def capture(self, ticket, phase, buffers):
        expected = (self.identity["token"], self.identity["policy"][0])
        if ticket != expected or (phase, tuple(self.hashes)) not in (
                (2, ()), (4, ("staged",))):
            raise ValueError("foreign trial or out-of-order ACE observation")
        name = "staged" if phase == 2 else "published"
        raw = b"".join(bytes(buffers[key]) for key, _ in _SIZES)
        sample = _decode(raw)
        self.hashes[name] = _write(self.directory / (name + ".bin"),
                                   _header(self.identity, name) + raw)
        return sample

    def seal(self):
        if self.receipt is not None or tuple(self.hashes) != ("staged", "published"):
            raise ValueError("incomplete or reused ACE observation pair")
        record = dict(self.identity, sha256=self.hashes)
        data = json.dumps(record, sort_keys=True, allow_nan=False).encode()
        digest = _write(self.directory / "pair.json", data)
        read_pair(self.directory, digest, self.identity["policy"], self.identity["token"])
        self.receipt = digest
        return digest


def read_pair(directory, digest, policy, token):
    """Require the receipt from the successful diagnostic and the expected binding."""
    directory = Path(directory)
    raw = (directory / "pair.json").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("ACE pair receipt mismatch")
    record = json.loads(raw)
    if (record["schema"] != "ace-observation-pair/1" or record["policy"] != list(policy)
            or record["token"] != token):
        raise ValueError("ACE pair trial or owner mismatch")
    result = {}
    for phase in ("staged", "published"):
        raw = (directory / (phase + ".bin")).read_bytes()
        if sha256(raw).hexdigest() != record["sha256"][phase]:
            raise ValueError(f"{phase} ACE digest mismatch")
        identity = {k: record[k] for k in ("schema", "policy", "token", "step", "capture_id")}
        header = _header(identity, phase)
        if not raw.startswith(header):
            raise ValueError(f"{phase} ACE binding mismatch")
        sample = _decode(raw[len(header):])
        if sample.step != record["step"] or sample.factor_step != record["step"]:
            raise ValueError(f"{phase} ACE step mismatch")
        result[phase] = sample
    return result

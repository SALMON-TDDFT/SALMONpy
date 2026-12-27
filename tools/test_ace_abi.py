"""Manual standalone ABI test. Requires a fresh, audited mock library and its SHA256."""
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import sys
from types import SimpleNamespace

from ace_handle_trial import HandleTrial
from ace_transfer_check import FACTOR, Sample


def reference():
    factors = bytearray()
    arrays = {}
    meta = {"ace.dv": pack("<d", .125), "ace.condition": pack("<d", 2.5)}
    for k in range(1, 9):
        prefix = f"history[{k}]."
        values = [10000*k + 1000*j + i for j in (1, 2) for i in range(1, 513)]
        for n in values:
            factors.extend(pack("<dd", n, -n))
        arrays[prefix + "x"] = b"".join(
            pack("<dd", n + 100000*frame, -n-frame) for frame in (1, 2, 3) for n in values
        )
        for name, v in zip(("interval", "n_teach", "count", "last", "teachers", "ready"),
                           (2, 2, 3, 46, 20+k, 1)):
            meta[prefix + name] = pack("<i", v)
        for name, lo, hi in (("g", 1, 5), ("b", 5, 7), ("coeff", 7, 9)):
            meta[prefix + name] = b"".join(pack("<d", k*10+i) for i in range(lo, hi))
    factors[:16] = pack("<dd", 1., -0.)
    arrays[FACTOR] = bytes(factors)
    return Sample(47, 47, arrays, meta)


def require(value, case):
    if not value:
        raise AssertionError(case)


def run(path, digest):
    path = Path(path).resolve(strict=True)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("fixture digest mismatch")
    lib = c.CDLL(str(path))
    lib.mock_init.argtypes = []
    lib.mock_init.restype = None
    lib.mock_event.argtypes = [c.c_int, c.c_int]
    lib.mock_event.restype = None
    lib.mock_init()
    route = SimpleNamespace(token=3 * 2**31 + 1)
    owner = SimpleNamespace(lib=SimpleNamespace(_lib=lib, sp_fast_hse_repartition_checkpoint=route))
    ref = reference()
    cases = {}
    for index, (name, staged, published, message) in enumerate((
        ("baseline", 0, 0, None),
        ("signed_zero", 1, 0, "staged ACE differs"),
        ("history_tail", 0, 1, "published ACE differs"),
        ("coefficient", 0, 2, "published ACE differs"),
        ("missing_history", 2, 0, "native observation failed: 2"),
        ("after_failure", 0, 0, None),
    )):
        client = HandleTrial(owner, 2**40 + index, ref, [0]*1024)
        try:
            with client:
                lib.mock_event(2, staged)
                client.staged()
                lib.mock_event(3, published)
                client.published()
        except (RuntimeError, ValueError) as exc:
            if str(exc) != message:
                raise
        report = client.report
        cases[name] = report
        checks = report["comparisons"]
        require(report["status"] == ("failed" if message else "verified"), name)
        if not message:
            require(len(checks) == 3 and all(
                x["match"] and x["totals"]["equal"] == 32768 for x in checks.values()), name)
        elif name == "signed_zero":
            diff = checks["expected_to_staged"]
            require(diff["totals"]["different"] == 1 and report["cancellation"] == "cancelled", name)
            require(diff["arrays"][FACTOR]["first"]["index"] == [1]*5, name)
        elif name == "missing_history":
            require(checks["expected_to_staged"]["totals"]["unchecked"] == 32768, name)
            require(report["cancellation"] == "already_inactive" and report["cancellation_code"] == 13, name)
            require(report["error"] == message, name)
            cancel = lib.sp_ace_trial_cancel
            require(cancel(report["token"], report["trial"] - 1) == 12, "previous trial")
            require(cancel(report["token"] - 2**31, report["trial"]) == 12, "old generation")
            require(cancel(report["token"], 0) == 12, "zero trial")
            require(cancel(report["token"], report["trial"]) == 13, "same inactive ticket")
        else:
            for key in ("expected_to_published", "staged_to_published"):
                diff = checks[key]
                if name == "coefficient":
                    require(diff["metadata_changes"] == ["history[4].coeff"] and diff["totals"]["equal"] == 32768, name)
                else:
                    require(diff["totals"]["different"] == 1, name)
                    require(diff["arrays"]["history[8].x"]["first"]["index"] == [8,8,8,2,3], name)
    return dict(scope="synthetic Fortran context only", library_sha256=digest, cases=cases)


if __name__ == "__main__":
    print(json.dumps(run(*sys.argv[1:]), indent=2))

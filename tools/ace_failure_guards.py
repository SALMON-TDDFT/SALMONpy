"""Read-only admission probes for the isolated publication fixture."""
import ast
from functools import lru_cache
from pathlib import Path
from textwrap import dedent
from types import MethodType, SimpleNamespace as NS


@lru_cache(maxsize=1)
def guards(api_error, runtime_error):
    root = Path(__file__).resolve().parents[1] / "salmonpy"
    env = dict(InputError=api_error, RuntimeFailure=runtime_error)

    def extract(file, cls, name):
        text = (root / file).read_text(encoding="utf-8")
        nodes = ast.parse(text).body
        if cls:
            parent, = [n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls]
            nodes = parent.body
        node, = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
        source = dedent("".join(text.splitlines(keepends=True)[node.lineno-1:node.end_lineno]))
        exec(compile(source, file, "exec"), env)
        return env[name]

    env["_quarantine"] = extract("_hse_quarantine.py", None, "_Quarantine")()
    return NS(
        quarantine=env["_quarantine"],
        signature=extract("_coupled_checkpoint.py", None, "subcycled_signature"),
        step=extract("coupled.py", "FieldSubcycledStepper", "step"),
        agree=extract("material_response.py", "ResponseSession", "agree"),
        close_state=extract("fast_hse_mpi.py", "_State", "close"),
        lease=extract("_shared_hse.py", None, "_Lease"),
        model=extract("_shared_hse.py", None, "NativeFastHSEModel"),
        candidate=extract("_native_checkpoint.py", None, "NativeRestoreCandidate"),
    )


class MockOwner:
    """Identity-hashable owner for shared HSE leases."""


def electronic_candidate(api, install):
    """Use the real publication method with an already prepared mock owner."""
    def call(fn, path, mode):
        if mode != 3 or path != b"":
            raise AssertionError("unexpected native operation")
        install()
        return 0

    owner = MockOwner()
    owner._call = call
    cls = guards(api.InputError, api.RuntimeFailure).candidate
    candidate = cls.__new__(cls)
    candidate.owner = owner
    candidate.fn = object()
    candidate.ready = candidate.reserved = True
    candidate.finished = False
    owner._restore_candidate = candidate
    return candidate


class BlockedAtNativeCall(Exception):
    pass


def probe_candidate(candidate, api):
    """Stop before any actual re-publication, even if the Python guard admits it."""
    def stop(fn, path, mode):
        if mode != 3:
            raise AssertionError(mode)
        raise BlockedAtNativeCall

    original = candidate.owner._call
    candidate.owner._call = stop
    try:
        candidate.publish()
    except BlockedAtNativeCall:
        return "reached_mock_native_boundary"
    except api.InputError as exc:
        if str(exc) != "prepared native candidate required":
            raise
        return "blocked"
    finally:
        candidate.owner._call = original
    raise AssertionError("unexpected publication")


def probe_session(api, coupled, world):
    """Exercise only the failed-session gates. No backend or persistence call."""
    methods = guards(api.InputError, api.RuntimeFailure)
    response = coupled.response
    if not response.failed:
        raise AssertionError("probe requires a failed session")
    response.closed = False
    local = NS(allgather=lambda value: [value], bcast=lambda value, root: value)
    response.context = NS(solver_comm=local, leaders=world, is_leader=True)
    response.agree = MethodType(methods.agree, response)
    results = {}
    for name, call, reason in (
        ("checked_step", lambda: methods.step(coupled), "field-substep response is not usable"),
        ("save_admission", lambda: methods.signature(world, coupled, saving=True),
         "usable response required at a checkpoint boundary"),
        ("restore_admission", lambda: methods.signature(world, coupled, saving=False),
         "usable response required at a checkpoint boundary"),
    ):
        try:
            call()
        except api.InputError as exc:
            if reason not in str(exc):
                raise
            results[name] = str(exc)
        else:
            raise AssertionError(name + " accepted a failed session")
    if not response.failed or response.step_index != 46 or coupled.step_index != 46:
        raise AssertionError("failed session changed")
    return results

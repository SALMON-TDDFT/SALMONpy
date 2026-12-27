"""Darwin-only direct-child diagnostic. No solver, checkpoint or MPI runtime."""
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_parent_numpy(init):
    """Load only the parent-selected package in the isolated interpreter."""
    import importlib.util
    init = Path(init).resolve(strict=True)
    if init.name != "__init__.py" or init.parent.name != "numpy":
        raise ValueError("expected NumPy package initializer")
    spec = importlib.util.spec_from_file_location("numpy", init)
    module = importlib.util.module_from_spec(spec)
    sys.modules["numpy"] = module
    spec.loader.exec_module(module)


def worker(attempt, scope, writer, numpy_init):
    line = sys.stdin.buffer.readline(4096)
    if not line:
        return
    ticket = json.loads(line)
    load_parent_numpy(numpy_init)
    print(json.dumps(diagnose(ticket, attempt, scope, writer)))


def diagnose(ticket, attempt, scope, writer):
    from salmonpy.errors import RuntimeFailure
    from salmonpy.research_hse_supervision import supervised_child
    with supervised_child(ticket, attempt_id=attempt, scope_id=scope, writer_id=writer):
        from salmonpy._shared_hse import NativeFastHSEModel
        from salmonpy.fast_hse_mpi import quarantined_resources
        comm = SimpleNamespace(size=1, allgather=lambda v: [v])
        native = SimpleNamespace(context=SimpleNamespace(solver_comm=comm), _live=lambda: None)
        model = NativeFastHSEModel(native, None, Path("."), .01, 8, "hse_taylor4", "mock", ())
        rejections = []
        for _ in range(2):
            try:
                model.new_state()
            except RuntimeFailure as exc:
                if "unmanaged allocation rejected" not in str(exc):
                    raise
                rejections.append(str(exc))
            else:
                raise AssertionError("unmanaged allocation accepted")
        record, = quarantined_resources()
        if model._attempted or record["pool_id"] != id(native):
            raise AssertionError("unexpected native attempt or quarantine owner")
        return dict(ticket=ticket, diagnostic=record, rejections=rejections,
                    native_attempted=model._attempted)


def probe():
    import numpy
    from salmonpy.research_hse_supervision import startup_ticket, verify_completion
    from salmonpy.research_os_writers import RegisteredChildWriterGuard
    attempt, scope, writer = uuid.uuid4().hex, uuid.uuid4().hex, "hse-probe"
    guard = RegisteredChildWriterGuard(attempt_id=attempt, scope_id=scope)
    try:
        with subprocess.Popen([sys.executable, "-I", "-B", "-u", str(Path(__file__).resolve()),
                               "--worker", attempt, scope, writer, str(Path(numpy.__file__).resolve())],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            guard.register(writer, child)
            guard.close_admission()
            ticket = startup_ticket(guard, child, writer)
            child.stdin.write(json.dumps(ticket).encode() + b"\n")
            child.stdin.close()
            deadline = time.monotonic() + 20
            while guard.observe()["writers"][0]["state"] == "running":
                if time.monotonic() >= deadline:
                    raise TimeoutError("HSE probe exit observation timed out")
                time.sleep(.01)
            with guard.hold(attempt) as observation:
                coverage = verify_completion(ticket, observation)
                result = json.loads(child.stdout.read(4096))
                if (result["ticket"] != ticket or result["native_attempted"] is not False
                        or len(result["rejections"]) != 2
                        or any("unmanaged allocation rejected" not in msg for msg in result["rejections"])
                        or result["diagnostic"]["phase"] != "allocation_agreement_unknown"
                        or "unmanaged allocation rejected" not in result["diagnostic"]["reason"]):
                    raise RuntimeError("unexpected HSE worker diagnostic")
                return dict(worker=result, observation=observation, execution_authorized=False,
                            writer_coverage=coverage,
                            startup_check=dict(live_children_seen=False,
                                               pre_registration_history_verified=False,
                                               external_launcher_inventory_verified=False,
                                               mpi_rank_inventory_verified=False))
    finally:
        guard.close()


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--worker":
        worker(*sys.argv[2:])
    elif len(sys.argv) == 1:
        print(json.dumps(probe(), indent=2))
    else:
        raise SystemExit("unexpected arguments")

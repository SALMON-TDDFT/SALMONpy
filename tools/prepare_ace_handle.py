"""Emit test-only fast_hse_mpi.f90 coupled to prepare_ace_observer.py."""
from pathlib import Path
import sys


def instrument_handle(source, procedure):
    def insert(anchor, extra):
        nonlocal source
        if source.count(anchor) != 1:
            raise ValueError("unexpected handle adapter layout: " + anchor)
        source = source.replace(anchor, anchor + extra)

    if "ace_phase" in source or not source.rstrip().endswith("\nend module"):
        raise ValueError("unexpected or instrumented handle adapter")
    insert(" type handle_slot\n", "  integer(c_int64_t)::ace_trial=0\n  integer::ace_phase=0\n")
    insert(" handles(index)%generation=handles(index)%generation+1_c_int64_t\n",
           " handles(index)%ace_phase=0\n handles(index)%ace_trial=0\n")
    assignment = " sp_fast_hse_handle_repartition_checkpoint=sp_fast_hse_repartition_checkpoint(path,mode)\n"
    insert(assignment, " call ace_observe_transition(index,mode,sp_fast_hse_handle_repartition_checkpoint)\n")
    for operation in (
        "sp_fast_hse_handle_step=sp_fast_hse_step(Aold,Anew,J,energy)",
        "status=sp_fast_hse_step_performance(Aold,Anew,J,energy)",
        "sp_fast_hse_handle_transaction=sp_fast_hse_step_transaction(mode)",
        "sp_fast_hse_handle_checkpoint=sp_fast_hse_checkpoint(path,mode)",
    ):
        insert(" " + operation + "\n", " handles(index)%ace_phase=0\n")
    return source.rstrip().removesuffix("end module") + procedure.rstrip() + "\nend module\n"


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    adapter = root / "salmonpy/native_adapters/fast_hse_mpi.f90"
    include = root / "tests/runtime/ace_handle_observe.inc"
    generated = instrument_handle(adapter.read_text(encoding="utf-8"), include.read_text(encoding="utf-8"))
    if sys.argv[1:] == ["--fixture"]:
        fixture = root / "tests/runtime/test_ace_handle_observe.f90.in"
        start = generated.index("subroutine handle_lookup(")
        end = generated.index("end subroutine", start) + len("end subroutine")
        generated = fixture.read_text(encoding="utf-8").replace(
            "! INSERT_LOOKUP_AND_OBSERVER", generated[start:end] + "\n" + include.read_text(encoding="utf-8")
        )
    elif sys.argv[1:]:
        raise SystemExit("expected no arguments or --fixture")
    sys.stdout.buffer.write(generated.encode("utf-8"))

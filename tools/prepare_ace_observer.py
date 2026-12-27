"""Emit a diagnostic-only Fortran source to stdout. No build or runtime changes."""
from pathlib import Path
import sys


def instrument(source, procedure):
    public = " public::rt_repartition_checkpoint\n"
    if source.count(public) != 1 or not source.rstrip().endswith("\nend module"):
        raise ValueError("unexpected tddft_context source layout")
    if "rt_observe_dense_ace" in source.lower():
        raise ValueError("diagnostic already present")
    body = source.replace(public, public + " public::rt_observe_dense_ace\n")
    return body.rstrip().removesuffix("end module") + procedure.rstrip() + "\nend module\n"


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    source = here.parent / "salmonpy/native_adapters/tddft_context.f90"
    include = here.parent / "tests/runtime/ace_observe.inc"
    sys.stdout.buffer.write(instrument(source.read_text(encoding="utf-8"),
                                         include.read_text(encoding="utf-8")).encode("utf-8"))

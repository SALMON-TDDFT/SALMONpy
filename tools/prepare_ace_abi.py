"""Emit the standalone ABI fixture. No build or library loading."""
from pathlib import Path
import sys

from prepare_ace_handle import instrument_handle


def type_module(root, module, name, imports):
    # Include the solver declaration verbatim, without its numerical routines.
    path = root / "runtime/sources/solver/src/xc" / (module + ".f90")
    source = path.read_text(encoding="utf-8")
    start = source.index("type " + name + "\n")
    end = source.index("end type", start) + len("end type")
    return "\n".join((f"module {module}", imports, "implicit none", "private",
                      f"public :: {name}", source[start:end], "end module", ""))


def symmetry_checks():
    """Check each component separately so equal-shaped fields cannot be swapped."""
    scalar = "nfull nrep nsym max_little cached_first cached_count".split()
    fixed = "n h cell inverse_cell".split()
    moved = ("cart_rotation full_k rep_k rotation translation first owner operations "
             "multiplicity grid phase_offset cached_phase").split()
    lines = [" subroutine check_symmetry(actual,expected,source)",
             "  type(s_exx_symmetry_map),intent(in)::actual,expected",
             "  type(s_exx_symmetry_map),optional,intent(in)::source",
             "  if(present(source))then"]
    for key in moved:
        lines.append(f"   if(allocated(source%{key}))error stop 'still owned: {key}'")
    lines.append("  endif")
    for key in scalar:
        lines.append(f"  if(actual%{key}/=expected%{key})error stop 'value: {key}'")
    for key in fixed + moved:
        if key in moved:
            lines.append(f"  if(.not.allocated(actual%{key}))error stop 'missing: {key}'")
            lines.append(f"  if(any(shape(actual%{key})/=shape(expected%{key})))error stop 'shape: {key}'")
        lines.append(f"  if(any(actual%{key}/=expected%{key}))error stop 'values: {key}'")
    return "\n".join(lines + [" end subroutine"])


def generate(root):
    tests = root / "tests/runtime"
    adapter = root / "salmonpy/native_adapters/fast_hse_mpi.f90"
    observer = (tests / "ace_observe.inc").read_text(encoding="utf-8")
    guard = (tests / "ace_handle_observe.inc").read_text(encoding="utf-8")
    source = instrument_handle(adapter.read_text(encoding="utf-8"), guard)
    start = source.index("subroutine handle_lookup(")
    end = source.index("end subroutine", start) + len("end subroutine")
    template = (tests / "test_ace_handle_observe.f90.in").read_text(encoding="utf-8")
    registry = template[template.index("module fixture\n"):template.index("program test_ace_handle_observe")]
    registry = registry.replace(" use iso_c_binding", " use iso_c_binding\n use salmonpy_tddft_context, only: tddft_context")
    registry = registry.replace("integer,pointer::context", "type(tddft_context),pointer::context")
    registry = registry.replace("! INSERT_LOOKUP_AND_OBSERVER", source[start:end] + "\n" + guard)
    fixture = (tests / "ace_abi.f90.in").read_text(encoding="utf-8")
    types = type_module(root, "exx_ace", "s_exx_ace",
                        "use iso_c_binding, only: c_double,c_double_complex")
    types += type_module(root, "exx_factor_history", "s_factor_history",
                         "use iso_fortran_env, only: real64")
    types += type_module(root, "exx_symmetry", "s_exx_symmetry_map", "")
    # Empty types for resources never accessed by the installation routine.
    types += """module inert_resources
 implicit none
 type spatial_exx_state
 end type
 type collinear_fft_plans
 end type
 type s_exx_k_backend
 end type
end module
"""
    types += type_module(root, "exx_k_exchange", "exx_k_kernel",
                         "use inert_resources\nuse iso_c_binding\nuse iso_fortran_env, only: int64")
    state = type_module(root, "exx_rt_state", "s_exx_rt_state",
                        "use inert_resources\nuse exx_k_exchange\nuse exx_symmetry\n"
                        "use exx_ace\nuse exx_factor_history")
    # Select the serial declaration, without changing any build settings.
    mpi = "#ifdef USE_MPI\n  type(isolated_pair_team),allocatable::isolated_team\n#endif"
    if state.count(mpi) != 1:
        raise ValueError("unexpected MPI state declaration")
    types += state.replace(mpi, "")
    checkpoint = adapter.with_name("hse_checkpoint.f90").read_text(encoding="utf-8")

    def extract(marker, terminator):
        if checkpoint.count(marker) != 1:
            raise ValueError(f"ambiguous checkpoint declaration: {marker}")
        first = checkpoint.index(marker)
        last = checkpoint.index(terminator, first) + len(terminator)
        return checkpoint[first:last] + "\n"

    types += """module hse_checkpoint
 use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
 use iso_fortran_env, only: int64
 use exx_rt_state
 use exx_symmetry
 use exx_ace
 use exx_factor_history
 implicit none
 private
 public :: numeric_payload,hse_checkpoint_install,hse_merge_r_payload
"""
    types += extract(" type numeric_payload\n", " end type")
    types += "contains\n"
    for name in ("install_symmetry", "hse_checkpoint_install"):
        types += extract(f" subroutine {name}(", " end subroutine")
    # The spatial merge rejects symmetry before validation. Fail closed if reached.
    types += """logical function valid_symmetry(map)
 type(s_exx_symmetry_map),intent(in)::map
 error stop 'unexpected symmetry validation in dense merge'
end function
"""
    for name in ("valid_payload", "valid_history", "hse_replicated_equal",
                 "hse_replicated_finite", "hse_same_star_map", "hse_transfer_finite3", "hse_dense_ace"):
        types += extract(f"logical function {name}(", "end function")
    for name in ("hse_merge_r_payload", "hse_merge_r_history", "hse_merge_r_array",
                 "hse_merge_r_ace", "hse_k_overlap"):
        types += extract(f"subroutine {name}(", "end subroutine")
    context = adapter.with_name("tddft_context.f90").read_text(encoding="utf-8")
    marker = "  if(stage==4)then\n   if(allocated(ctx%pending))deallocate(ctx%pending)"
    if context.count(marker) != 1:
        raise ValueError("unexpected pending discard branch")
    first = context.index(marker)
    last = context.index("\n  endif", first) + len("\n  endif")
    fixture = fixture.replace("! INSERT_DISCARD", context[first:last])
    fixture = fixture.replace("! INSERT_SYMMETRY_CHECKS", symmetry_checks())
    tile_path = root / "runtime/sources/solver/src/rt/checkpoint_tile_transfer.inc"
    tile_source = tile_path.read_text(encoding="utf-8")
    start = tile_source.index("subroutine checkpoint_cover_tile(")
    complete = tile_source.index("logical function checkpoint_cover_complete(", start)
    stop = tile_source.index("end function", complete) + len("end function")
    coverage = tile_source[start:stop]
    if "integer(8) function checkpoint_tile_volume(" not in coverage:
        raise ValueError("missing tile volume helper")
    types += "end module\nmodule fixture_coverage\n implicit none\ncontains\n"
    fixture = types + coverage + "\nend module\n" + fixture
    return fixture.replace("! INSERT_OBSERVER", observer).replace("! INSERT_REGISTRY", registry)


if __name__ == "__main__":
    sys.stdout.buffer.write(generate(Path(__file__).resolve().parents[1]).encode("utf-8"))

"""Collective admission for the three-group shared HSE comparison only."""
from contextlib import contextmanager
from salmonpy.errors import InputError
from pathlib import Path
from types import SimpleNamespace

from salmonpy.fast_hse_mpi import _agree
from salmonpy.runtime import _hash


def stage(world, name, operation):
    """Every group votes, including ranks where this stage is a no-op."""
    result = error = None
    try:
        result = operation()
    except Exception as exc:
        error = f"{name}: {type(exc).__name__}: {exc}"
    _agree(world, error)
    return result


def require(condition, label):
    if not condition:
        raise AssertionError(f"shared HSE comparison failed: {label}")


def run_rounds(world, group, operations):
    """Vote before each native call, including when other groups are idle."""
    while True:
        error = item = None
        try:
            item = next(operations, None)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        reports = world.allgather((group, item[0] if item else None, error))
        failures = [err for _, _, err in reports if err]
        if failures:
            raise InputError(str(failures))
        phases = {}
        for key, phase, _ in reports:
            require(phases.setdefault(key, phase) == phase, "inconsistent group phase")
        if all(phase is None for phase in phases.values()):
            return
        name, operation = item or ("idle", lambda: None)
        stage(world, name, operation)


class PartialAllocation(InputError):
    """Keep parent detach disabled in the affected groups during unwinding."""
    def __init__(self, message, groups):
        super().__init__(message)
        self.groups = frozenset(groups)


def drain(world, group, resources, label, original=None):
    # A parent may detach collectively even when only one rank has no live
    # children. Propagate the group decision through every enclosing scope.
    blocked = set(getattr(original, "groups", ()))
    sizes = {}
    children = {}
    live = tuple(len(getattr(item, "_states", ())) for item in resources) if label == "model" else ()
    for key, size, counts in world.allgather((group, len(resources), live)):
        sizes.setdefault(key, []).append(size)
        children.setdefault(key, set()).add(counts)
    errors = []
    common = min(sizes[group])
    partial = {key for key, values in sizes.items()
               if min(values) != max(values) or len(children[key]) != 1}
    if group in partial:
        errors.append(f"{label}: partial group allocation, unsafe collective close withheld")
    if group in blocked or (label == "model" and group in partial):
        common = 0
    blocked.update(partial)
    for index in reversed(range(common)):
        try:
            resources[index].close()
        except Exception as exc:
            errors.append(f"{label} {index}: {type(exc).__name__}: {exc}")
    del resources[:common]
    failures = [msg for msg in world.allgather("; ".join(errors)) if msg]
    if failures:
        message = "; ".join(failures)
        if original is not None:
            message = f"{original}; cleanup: {message}"
        if blocked:
            raise PartialAllocation(message, blocked) from original
        raise InputError(message) from original


@contextmanager
def managed(world, group, label, resources):
    try:
        yield
    except Exception as original:
        drain(world, group, resources, label, original)
        raise
    else:
        drain(world, group, resources, label)


def create_states(world, group, specs):
    states = []
    def operations():
        for index, (model, _, mode) in enumerate(specs):
            def create():
                states.append(model.new_state(str(index), execution_mode=mode))
            yield f"state creation {index}", create
    try:
        run_rounds(world, group, operations())
    except Exception as original:
        drain(world, group, states, "state", original)
        raise
    return states


def create_models(world, group, factory, first, second):
    """Complete each model vote before starting another subgroup broadcast."""
    source = second if group == 2 and second is not None else first
    primary = stage(world, "primary model", lambda: factory(
        "first" if group == 0 else "control", *source))
    secondary = stage(world, "secondary model", lambda: factory(
        "second", *second) if group == 0 and second is not None else primary)
    return primary, secondary


def load_verified(world, record_path, loader, configure, *, group):
    from salmonpy.fast_hse_mpi import _verified_build_record
    record = stage(world, "library verification", lambda: _verified_build_record(record_path))
    # The candidate and baseline may differ, never members of the same group.
    hashes = {}
    for key, digest in world.allgather((group, (record["sha256"], record["origin_sha256"]))):
        if hashes.setdefault(key, digest) != digest:
            from salmonpy.errors import InputError
            raise InputError(f"library SHA256 differs within group {key}")
    lib = stage(world, "library loading", lambda: loader(record["library"]))
    stage(world, "library configuration", lambda: configure(lib))
    return record, lib


def attach(world, comm, record, factory):
    context = SimpleNamespace(solver_comm=comm, group=SimpleNamespace(role="material"),
                              closed=False, _dependents=0)
    return stage(world, "native attachment",
                 lambda: factory(context, record["library"], record["sha256"]))


def configure_group(world, lib, configure, group, first, has_second, second):
    # Group 0 runs both models. Groups 1 and 2 are their respective controls.
    use_second = has_second and group in (0, 2)
    use_first = group != 2 or not has_second
    error = None
    try:
        configure(lib, symmetry=(use_first and first) or (use_second and second))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _agree(world, error)


def verify_pseudos(world, prepared, preparation_errors=()):
    error = None
    try:
        if preparation_errors:
            raise ValueError("shared HSE preparation failed: " + "; ".join(preparation_errors))
        for work, manifest in prepared:
            expected = tuple(value for name, value in manifest if name == "pseudo1_rps.dat")
            path = work / "pseudo1_rps.dat"
            if expected != (_hash(path),):
                raise ValueError(f"prepared pseudopotential mismatch: {path}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _agree(world, error)

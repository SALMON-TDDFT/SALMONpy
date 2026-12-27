"""Decode the fixed test-only Fortran observer's caller-owned buffers."""
from struct import unpack
from sys import byteorder

from ace_transfer_check import FACTOR, Sample


def decode(status, *, steps, factors, history, scalars, counts, stats):
    """Copy one completed local observation before the caller reuses its buffers."""
    if type(status) is not int or status != 0:
        raise ValueError(f"native observation failed: {status}")
    if byteorder != "little":
        raise ValueError("unsupported native byte order")

    def freeze(name, data, size):
        view = memoryview(data)
        if not view.f_contiguous or view.nbytes != size:
            raise ValueError(f"invalid {name} buffer")
        return view.tobytes(order="F")

    step, factor_step = unpack("<ii", freeze("steps", steps, 8))
    arrays = {FACTOR: freeze("factors", factors, 512 * 2 * 8 * 16)}
    frame_bytes = 512 * 2 * 3 * 16
    history = freeze("history", history, 8 * frame_bytes)
    scalars = freeze("scalars", scalars, 16)
    counts = freeze("counts", counts, 8 * 24)
    stats = freeze("stats", stats, 8 * 64)
    fields = {"ace.dv": scalars[:8], "ace.condition": scalars[8:]}
    for k in range(8):
        prefix = f"history[{k+1}]."
        arrays[prefix + "x"] = history[k*frame_bytes:(k+1)*frame_bytes]
        for j, key in enumerate(("interval", "n_teach", "count", "last", "teachers", "ready")):
            start = k * 24 + j * 4
            fields[prefix + key] = counts[start:start+4]
        for key, start, end in (("g", 0, 32), ("b", 32, 48), ("coeff", 48, 64)):
            fields[prefix + key] = stats[64*k+start:64*k+end]
    return Sample(step, factor_step, arrays, fields)

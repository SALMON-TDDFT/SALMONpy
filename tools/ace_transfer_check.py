"""Offline full-k dense ACE comparison. No native runtime or checkpoint restore."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import isfinite, prod
from struct import unpack

FACTOR = "ace.factors"


@dataclass(frozen=True)
class Sample:
    step: int
    factor_step: int
    arrays: dict  # complex128 little-endian bytes, Fortran order
    metadata: dict  # exact serialized fields, including history and ACE dv/condition


@dataclass(frozen=True)
class Tile:
    rank: int
    bounds: tuple  # inclusive one-based x, y, z, orbital
    sample: Sample


def shapes(grid, nk):
    return {FACTOR: (*grid, nk), **{f"history[{k}].x": (*grid, 3) for k in range(1, nk + 1)}}


def indices(shape):
    for item in product(*(range(n) for n in reversed(shape))):
        yield item[::-1]


def finite(value):
    return all(isfinite(x) for x in unpack("<dd", value))


def expected(tiles, grid, nk, step):
    """Look up a unique donor for each receiver coordinate, independently of merge order."""
    tiles = list(tiles)
    if len(grid) != 4 or min(*grid, nk) < 1 or not tiles:
        raise ValueError("invalid receiver")
    if len({t.rank for t in tiles}) != len(tiles):
        raise ValueError("duplicate donor rank")
    metadata = dict(tiles[0].sample.metadata)
    widths = dict(interval=4, n_teach=4, g=32, b=16, coeff=16, count=4, last=4, teachers=4, ready=4)
    required = {f"history[{k}].{key}": size for k in range(1, nk + 1) for key, size in widths.items()}
    required.update({"ace.dv": 8, "ace.condition": 8})
    conditions = []
    for t in tiles:
        s = t.sample
        if (s.step, s.factor_step) != (step, step):
            raise ValueError("step mismatch")
        if len(t.bounds) != 4 or any(not 1 <= lo <= hi <= n for (lo, hi), n in zip(t.bounds, grid)):
            raise ValueError("invalid bounds")
        local = shapes(tuple(hi - lo + 1 for lo, hi in t.bounds), nk)
        if local.keys() != s.arrays.keys() or any(len(s.arrays[k]) != prod(v) * 16 for k, v in local.items()):
            raise ValueError("array shape")
        if required.keys() != s.metadata.keys():
            raise ValueError("metadata fields")
        for key, size in required.items():
            value = s.metadata[key]
            if len(value) != size or (key != "ace.condition" and value != metadata[key]):
                raise ValueError("metadata mismatch: " + key)
            if size >= 8 and not all(map(isfinite, unpack("<" + "d" * (size // 8), value))):
                raise ValueError("nonfinite metadata")
        conditions.append(unpack("<d", s.metadata["ace.condition"])[0])
    metadata["ace.condition"] = tiles[conditions.index(max(conditions))].sample.metadata["ace.condition"]
    owners = []
    for coord in indices(grid):
        hits = [t for t in tiles if all(lo <= i + 1 <= hi for i, (lo, hi) in zip(coord, t.bounds))]
        if len(hits) != 1:
            raise ValueError("overlap" if hits else "gap")
        t = hits[0]
        offset = 0
        stride = 1
        for i, (lo, hi) in zip(coord, t.bounds):
            offset += (i + 1 - lo) * stride
            stride *= hi - lo + 1
        owners.append((t, offset, stride))
    result = {}
    for name, shape in shapes(grid, nk).items():
        raw = bytearray()
        for plane in range(shape[-1]):
            for t, offset, stride in owners:
                i = 16 * (offset + stride * plane)
                value = t.sample.arrays[name][i:i + 16]
                if not finite(value):
                    raise ValueError(f"nonfinite donor {t.rank} {name} at byte {i}")
                raw.extend(value)
        result[name] = bytes(raw)
    return Sample(step, step, result, metadata), [t.rank for t, _, _ in owners]


def compare(ref, observed, owners, grid, nk):
    """Compare canonical buffers; never interpret an incomplete observation as equal."""
    rows = {}
    reason = None
    if observed is None:
        reason = "missing observation"
    elif (ref.step, ref.factor_step) != (observed.step, observed.factor_step):
        reason = "step mismatch"
    elif ref.arrays.keys() != observed.arrays.keys():
        reason = "array set mismatch"
    changes = [] if observed is None else sorted(
        k for k in ref.metadata.keys() | observed.metadata.keys()
        if ref.metadata.get(k) != observed.metadata.get(k)
    )
    for name, shape in shapes(grid, nk).items():
        n = prod(shape)
        a = ref.arrays[name]
        row = dict(shape=shape, expected_sha256=sha256(a).hexdigest(), equal=0, different=0, unchecked=0, nonfinite=0)
        rows[name] = row
        if reason or len(observed.arrays[name]) != 16 * n:
            row.update(unchecked=n, reason=reason or "byte length")
            continue
        b = observed.arrays[name]
        row["observed_sha256"] = sha256(b).hexdigest()
        for j in range(n):
            x = a[16*j:16*j+16]
            y = b[16*j:16*j+16]
            ok = finite(y) and finite(x)
            row["nonfinite"] += int(not ok)
            row["equal" if x == y else "different"] += 1
            if (x != y or not ok) and "first" not in row:
                index = []
                q = j
                for size in shape:
                    q, r = divmod(q, size)
                    index.append(r + 1)
                row["first"] = dict(index=index, donor=owners[j % prod(grid)], expected_le=x.hex(), observed_le=y.hex())
    totals = {key: sum(r[key] for r in rows.values()) for key in ("equal", "different", "unchecked", "nonfinite")}
    return dict(arrays=rows, metadata_changes=changes, totals=totals,
                match=not changes and not any(totals[k] for k in ("different", "unchecked", "nonfinite")))

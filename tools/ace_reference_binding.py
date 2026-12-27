"""Bind a full-k ACE reference to an independently pinned assembly report."""
from hashlib import sha256
import json
from math import prod
from pathlib import Path

from ace_transfer_check import indices, shapes

GRID = (8, 8, 8, 2)


def verify_reference(raw, digest, manifest, manifest_hash, point, shards, sample, donors):
    if sha256(raw).hexdigest() != digest:
        raise ValueError("assembly report hash mismatch")
    report = json.loads(raw)
    control = report["assembly_control"]
    if control["match"] is not True or report["reverse_order"] is not True:
        raise ValueError("unverified assembly")
    groups = manifest["compatibility"]["groups"]
    group, = [g for g in groups if g["role"] == "material" and point in g["point_ids"]]
    names = [f"worker-{rank}-point-{point}.bin" for rank in group["ranks"]]
    if len(names) != 4 or len(set(names)) != 4 or names != list(shards):
        raise ValueError("donor order mismatch")
    rows = report["sources"]
    if len(rows) != 4:
        raise ValueError("missing donor evidence")
    bounds = []
    for rank, (row, name) in enumerate(zip(rows, names)):
        if (row["manifest"] != manifest_hash or row["rank"] != rank or Path(row["path"]).name != name
                or row["sha256"] != manifest["files"][name]):
            raise ValueError(f"donor evidence mismatch: {name}")
        box = row["bounds"]
        if (len(box) != 4 or any(not 1 <= lo <= hi <= size for (lo, hi), size in zip(box, GRID))
                or [hi-lo+1 for lo, hi in box] != [4, 8, 8, 1]):
            raise ValueError("unexpected donor bounds")
        bounds.append(box)
    if len(donors) != prod(GRID):
        raise ValueError("donor count mismatch")
    for coord, owner in zip(indices(GRID), donors):
        hits = [rank for rank, box in enumerate(bounds)
                if all(lo <= i+1 <= hi for i, (lo, hi) in zip(coord, box))]
        if type(owner) is not int or hits != [owner]:
            raise ValueError(f"donor coverage mismatch at {coord}")
    schema = shapes(GRID, 8)
    if schema.keys() != sample.arrays.keys() or schema.keys() != control["arrays"].keys():
        raise ValueError("reference array set mismatch")
    for key, shape in schema.items():
        row = control["arrays"][key]
        data = sample.arrays[key]
        if (tuple(row["shape"]) != shape or len(data) != 16 * prod(shape)
                or row["equal"] != prod(shape) or any(row[k] for k in ("different", "unchecked", "nonfinite"))
                or not sha256(data).hexdigest() == row["expected_sha256"] == row["observed_sha256"]):
            raise ValueError("reference array mismatch: " + key)
    hashes = {key: sha256(value).hexdigest() for key, value in sample.metadata.items()}
    fields = ("interval", "n_teach", "g", "b", "coeff", "count", "last", "teachers", "ready")
    required = {f"history[{k}].{name}" for k in range(1, 9) for name in fields}
    if hashes.keys() != required | {"ace.dv", "ace.condition"} or hashes != report["metadata_sha256"]:
        raise ValueError("reference metadata mismatch")
    return dict(assembly_sha256=digest, manifest_sha256=manifest_hash, workers=names,
                arrays=len(schema), metadata=len(hashes), ownership=len(donors))

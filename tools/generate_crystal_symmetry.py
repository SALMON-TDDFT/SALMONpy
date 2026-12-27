"""Rebuild the exchange templates with spglib 2.8.0 (development only)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import spglib

ROOT = Path(__file__).resolve().parents[1] / "salmonpy"
HALL = {
    "identity": 1, "simple-cubic": 517, "fcc": 523, "bcc": 529, "hcp": 488,
    "diamond": 525, "diamond-origin2": 526, "zincblende": 512,
    "rocksalt": 523, "wurtzite": 480, "quartz-p3121": 441, "quartz-p3221": 443,
    "corundum": 460, "rutile": 419, "anatase": 426, "anatase-origin2": 427,
    "lambda-ta2o5": 263, "monoclinic-hfo2": 81, "polar-hfo2": 143,
    "tetragonal-hfo2": 420, "fluorite": 523, "beta-si3n4": 470,
    "bixbyite-in2o3": 502, "linbo3": 452, "cubic-perovskite": 517,
}
CANDIDATES = {
    **{s: ["fcc"] for s in "Au Ag Cu Al Ni Pt".split()},
    "Cr": ["bcc"], "W": ["bcc"], "Ti": ["hcp"], "TiN": ["rocksalt"],
    "Si": ["diamond", "diamond-origin2"], "GaAs": ["zincblende"],
    "SiO2": ["quartz-p3121", "quartz-p3221"], "Al2O3": ["corundum"],
    "TiO2": ["rutile", "anatase", "anatase-origin2"], "Ta2O5": ["lambda-ta2o5"],
    "HfO2": ["monoclinic-hfo2", "polar-hfo2", "tetragonal-hfo2", "fluorite"],
    "SiN": ["beta-si3n4"], "ITO": ["bixbyite-in2o3"],
}


def generate(out):
    if spglib.__version__ != "2.8.0":
        raise RuntimeError("Use spglib 2.8.0 to reproduce these files")
    out.mkdir(exist_ok=True)
    materials = json.loads((ROOT / "optical_data/catalog.json").read_text(encoding="utf8"))["materials"]
    models = {x["id"]: x["symbol"] for x in materials}
    if set(models.values()) != set(CANDIDATES):
        raise ValueError("Review optical material coverage")
    index = dict(spglib=spglib.__version__, models=models, candidates=CANDIDATES,
                 proxy_only=["ITO", "SiN"], templates={})
    for name, hall in HALL.items():
        group = spglib.get_spacegroup_type(hall)
        ops = spglib.get_symmetry_from_database(hall)
        rows = []
        translations = 0
        for r, t in zip(ops["rotations"], ops["translations"]):
            # Intersection with the fast-PR fractional signed permutation group.
            if not np.array_equal(r.T @ r, np.eye(3)):
                continue
            translations += int(np.array_equal(r, np.eye(3)))
            for (a, b, c), x in zip(r, t):
                rows.append(f"{a} {b} {c} {x % 1:.17g}\n")
        data = "".join(rows).encode("ascii")
        (out / (name + ".dat")).write_bytes(data)
        index["templates"][name] = dict(
            hall=hall, number=group.number, symbol=group.international_short,
            choice=group.choice, total=len(ops["rotations"]), retained=len(rows)//3,
            translations=translations, sha256=hashlib.sha256(data).hexdigest())
    (out / "index.json").write_bytes((json.dumps(index, indent=2, sort_keys=True)+"\n").encode())


if __name__ == "__main__":
    generate(ROOT / "symmetry_data")

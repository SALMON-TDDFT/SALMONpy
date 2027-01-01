"""Recover a modified film from the Mac record on a clean Windows installation."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from salmonpy.run_record import read

base = Path(__file__).resolve().parent
ref = base / "reference"
pins = dict(line.split()[::-1] for line in (base / "SHA256SUMS").read_text().splitlines())
for name, digest in pins.items():
    if hashlib.sha256((base / name).read_bytes()).hexdigest() != digest:
        raise ValueError(name)


def run(module, *args, output=None):
    command = [sys.executable, "-I", "-m", "salmonpy." + module, *args]
    if output:
        Path(output).write_bytes(subprocess.check_output(command))
    else:
        subprocess.run(command, check=True)


run("examples.si_intro", "prepare", "intro", "--runtime-artifact", "runtime.zip")
film = "tutorials.thin-film."
run(film + "replay", ref, "intro/runtime", "recovered.json", "--sha256",
    pins["reference/run-input.json"], "--portable", output="replay.json")
run("check", "film", "intro/runtime", "recovered.json", output="preflight.json")
diagnosis = json.loads(Path("preflight.json").read_bytes())
assert diagnosis["decision"] == "allow" and diagnosis["solver_started"] is False
assert diagnosis["execution_authorized"] is False
run(film + "film", "intro/runtime", "recovered.json", "results")
original, actual = read(ref), read("results")
for key in ("input_sha256", "resolved_input", "parallel"):
    assert original[key] == actual[key], key
assert actual["preflight"]["decision"] == "allow"
assert actual["runtime"]["executable_sha256"] != original["runtime"]["executable_sha256"]
metrics = []
for i in range(5):
    name = f"spectrum-{i}.csv"
    a, b = (np.loadtxt(folder / name, delimiter=",", skiprows=1)
            for folder in (ref, Path("results")))
    assert a.shape == b.shape == (118, 7) and np.isfinite(b).all()
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)
    metrics.append(dict(delta=np.max(abs(a-b), axis=0).tolist(),
                        tmm=np.max(abs(b[:,1:4]-b[:,4:]), axis=0).tolist()))
report = dict(wheel_sha256=sys.argv[2], input_sha256=actual["input_sha256"], cases=metrics)
Path("comparison.json").write_text(json.dumps(report, indent=2))
print(report)

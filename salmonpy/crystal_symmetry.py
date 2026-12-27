"""Select exchange symmetry candidates and check geometry before staging sym.dat."""
import argparse
import hashlib
import json
from pathlib import Path

from .errors import InputError

_DATA = Path(__file__).with_name("symmetry_data")


def catalog():
    return json.loads((_DATA / "index.json").read_text(encoding="utf8"))


def candidates(material):
    index = catalog()
    symbol = index["models"].get(material, material)
    if symbol not in index["candidates"]:
        raise InputError("Unknown optical symbol or dataset ID")
    return dict(symbol=symbol, proxy_only=symbol in index["proxy_only"],
                templates={k: index["templates"][k] for k in index["candidates"][symbol]})


def prepare(template, input_path, output, *, mode):
    """Check a proposed subgroup. GS, drive and backend admission remain mandatory."""
    from ._hse_assets import _mesh
    from ._hse_geometry import _string, preflight
    from .bands import _input_groups
    from .fast_hse_mpi import _symmetry_preflight

    if template not in catalog()["templates"] or mode not in ("translations", "retained"):
        raise InputError("Select a known crystal and explicit symmetry mode")
    source = _DATA / (template + ".dat")
    if hashlib.sha256(source.read_bytes()).hexdigest() != catalog()["templates"][template]["sha256"]:
        raise InputError("Crystal template SHA256 mismatch")
    path = Path(input_path)
    groups = _input_groups(path.read_text(encoding="utf8"))
    setting = _string(groups.get("system", ""), "yn_symmetry", "n")
    if "y" not in setting or any(c not in "yn" for c in setting) or len(setting) > 3:
        raise InputError("Set yn_symmetry explicitly in the proposed input")
    ops = _symmetry_preflight(source, "nnn" if mode == "translations" else setting)
    if len(ops) == 1:
        raise InputError("Only identity retained. Leave symmetry disabled.")
    preflight(path.parent, groups, ops)
    _mesh(groups, ops)
    data = "".join(" ".join(format(x, ".17g") for x in row) + "\n"
                   for op in ops for row in op).encode("ascii")
    with Path(output).open("xb") as stream:
        stream.write(data)
    return dict(template=template, mode=mode, operations=len(ops),
                sha256=hashlib.sha256(data).hexdigest())


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list").add_argument("material", nargs="?")
    stage = commands.add_parser("prepare")
    stage.add_argument("template")
    stage.add_argument("input")
    stage.add_argument("output")
    stage.add_argument("--mode", choices=["translations", "retained"], required=True)
    args = parser.parse_args()
    try:
        if args.action == "list":
            result = candidates(args.material) if args.material else catalog()
        else:
            result = prepare(args.template, args.input, args.output, mode=args.mode)
    except (OSError, InputError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

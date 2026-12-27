"""Generate the reviewed schema inventory without importing calculation modules.

AST discovery is an inventory aid, not a proof of semantic validation. Only
explicitly reviewed, named checks and refusal tests earn an enforced claim.
"""
import argparse
import ast
import json
from pathlib import Path
import re

PATTERN = re.compile(r"salmonpy\.[a-z0-9-]+/[0-9]+")
KINDS = {"interface", "archive", "descriptor", "report"}


def _schema(node, constants):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value if PATTERN.fullmatch(node.value) else None
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    return None


def discover(root):
    records = {}
    for path in sorted((root / "salmonpy").rglob("*.py")):
        if any(part in {"tests", "_runtime_source", "__pycache__"}
               for part in path.relative_to(root).parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        constants = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                schema = _schema(node.value, {})
                if schema:
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            constants[target.id] = schema
        relative = path.relative_to(root).as_posix()

        def visit(node, scope=()):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope = scope + (node.name,)
            location = relative + ":" + (".".join(scope) or "<module>")
            schema = _schema(node, {})
            if schema:
                entry = records.setdefault(schema, {"owners": set(), "readers": set()})
                entry["owners"].add(location)
            if isinstance(node, ast.Compare):
                for part in [node.left, *node.comparators]:
                    for child in ast.walk(part):
                        schema = _schema(child, constants)
                        if schema:
                            entry = records.setdefault(schema, {"owners": set(), "readers": set()})
                            entry["readers"].add(location)
            for child in ast.iter_child_nodes(node):
                visit(child, scope)

        visit(tree)
    return {schema: {key: sorted(value) for key, value in item.items()}
            for schema, item in sorted(records.items())}


def _symbol(root, reference):
    relative, name = reference.split(":", 1)
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
        raise ValueError("invalid evidence path: " + reference)
    tree = ast.parse((root / path).read_text(encoding="utf-8"))
    node = tree
    for part in name.split("."):
        node = next((item for item in node.body
                     if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                     and item.name == part), None)
        if node is None:
            raise ValueError("missing evidence symbol: " + reference)
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError("evidence must name a function: " + reference)
    return node


def _unit_advisory(root):
    """Read existing Python conversion constants as metadata, without imports."""
    def item(node, key):
        if not isinstance(node, ast.Dict):
            raise ValueError('unit convention must remain an explicit dictionary')
        for name, value in zip(node.keys, node.values):
            if isinstance(name, ast.Constant) and name.value == key:
                return value
        raise ValueError('missing unit convention: ' + key)

    function = _symbol(root, 'salmonpy/api.py:unit_contract')
    returned = next(node.value for node in function.body if isinstance(node, ast.Return))
    input_value = ast.literal_eval(item(item(returned, 'solver_input'), 'hartree_eV'))
    bands = ast.parse((root / 'salmonpy/bands.py').read_text(encoding='utf-8'))
    assignment = next(node for node in bands.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'HARTREE_EV'
                              for target in node.targets))
    output_value = ast.literal_eval(assignment.value)
    return {
        'scope': 'advisory description of existing conversions; no numeric inspection or automatic conversion',
        'api': 'salmonpy.api.unit_contract',
        'solver_input': {
            'hartree_eV': input_value,
            'source': 'salmonpy/api.py:unit_contract.solver_input',
            'usage': 'matching the SALMON input energy convention; do not substitute this for Python result presentation',
        },
        'python_presentation': {
            'hartree_eV': output_value,
            'source': 'salmonpy/bands.py:HARTREE_EV',
            'usage': 'band/ASE energy display and ASE force conversion; do not substitute this for the solver-input convention',
        },
        'boundary': 'atomic units; callers choose an explicit conversion for the relevant use',
    }


def _has_refusal_assertion(test):
    """Accept exception refusal or an explicit failed-status report assertion."""
    for node in ast.walk(test):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr in {'assertRaises', 'assertRaisesRegex'}:
            return True
        if node.func.attr == 'assertEqual' and len(node.args) >= 2:
            for status, value in ((node.args[0], node.args[1]), (node.args[1], node.args[0])):
                if (isinstance(value, ast.Constant) and value.value == 'failed'
                        and isinstance(status, ast.Subscript)
                        and isinstance(status.slice, ast.Constant) and status.slice.value == 'status'):
                    return True
    return False


def build(root, definitions):
    found = discover(root)
    if set(found) != set(definitions):
        raise ValueError("schema classification differs: missing="
                         + repr(sorted(set(found) - set(definitions)))
                         + " stale=" + repr(sorted(set(definitions) - set(found))))
    contracts = {}
    review = []
    for schema, locations in found.items():
        definition = definitions[schema]
        if definition["kind"] not in KINDS:
            raise ValueError("invalid kind: " + schema)
        evidence = definition.get("evidence", [])
        for item in evidence:
            if not item.get("scope"):
                raise ValueError("evidence needs a limited claim: " + schema)
            check = _symbol(root, item["check"])
            test = _symbol(root, item["test"])
            if not any(isinstance(node, ast.Raise) for node in ast.walk(check)):
                raise ValueError("checking function has no rejection: " + item["check"])
            if not _has_refusal_assertion(test):
                raise ValueError("test has no refusal assertion: " + item["test"])
        entry = {
            "kind": definition["kind"],
            "owner": locations["owners"],
            "readers": locations["readers"],
            "enforcement": "enforced" if evidence else "declared",
            "evidence": evidence,
            "version_compatibility": definition.get("version_compatibility", "not-audited"),
        }
        if schema == 'salmonpy.units/1':
            entry['advisory'] = _unit_advisory(root)
        contracts[schema] = entry
        if entry["kind"] in {"interface", "archive"} and not evidence:
            review.append({"schema": schema,
                           "reason": "no reviewed refusal evidence registered",
                           "reader_candidates": locations["readers"]})
    return {
        "schema": "salmonpy.contract-registry/1",
        "inventory_scope": "Python schema literals; excludes tests and bundled runtime copies",
        "evidence_scope": "Enforced applies only to named evidence.scope claims. Run the named tests; AST existence checks alone are not semantic proof.",
        "discovery_limit": "Owners are literal-reference locations; readers are comparison candidates, not an exhaustive call graph. Declared means not yet audited here, not absence of implementation checks.",
        "contracts": contracts,
        "review_needed": review,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--check", action="store_true", help="fail if committed JSON differs; write nothing")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        definitions = json.loads((root / "tools/contract_definitions.json").read_text(encoding='utf-8'))
        record = build(root, definitions)
        output = root / "salmonpy/contracts.json"
        encoded = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        if args.check:
            if output.read_text(encoding="utf-8") != encoded:
                raise ValueError("contracts.json differs; run tools/build_contract_registry.py")
        else:
            output.write_text(encoded, encoding="utf-8")
    except (ValueError, OSError, SyntaxError) as error:
        parser.exit(2, str(error) + "\n")
    print(f"Contract registry: {len(record['contracts'])} schemas; "
          f"{len(record['review_needed'])} interface/archive records need reviewed evidence")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

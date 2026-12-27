"""Validate packaged task/guide references and contract evidence without writing."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import re


def validate_contract_references(root, data):
    """Verify reviewed source evidence and catalog links before writing JSON."""
    specification = importlib.util.spec_from_file_location(
        'contract_registry_for_manual', root / 'tools/build_contract_registry.py'
    )
    generator = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(generator)
    definitions = json.loads((root / 'tools/contract_definitions.json').read_text(encoding='utf-8'))
    generated = generator.build(root, definitions)
    stored = json.loads((root / 'salmonpy/contracts.json').read_text(encoding='utf-8'))
    if generated != stored:
        raise ValueError('contracts.json is out of sync; regenerate the contract registry first')
    from salmonpy.manual import _validate_catalog
    _validate_catalog(data, stored)
    for task in data['tasks']:
        for bindings in task['contract_bindings'].values():
            for binding in bindings:
                parts = binding['api'].split('.')
                if len(parts) < 3 or parts[0] != 'salmonpy' or any(not part.isidentifier() for part in parts):
                    raise ValueError('invalid API binding: ' + binding['api'])
                path = root / 'salmonpy' / (parts[1] + '.py')
                node = ast.parse(path.read_text(encoding='utf-8'))
                for name in parts[2:]:
                    node = next((child for child in node.body
                                 if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                                 and child.name == name), None)
                    if node is None:
                        raise ValueError('missing API binding: ' + binding['api'])
    return stored


def main():
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from salmonpy.config import _configure_cli_streams
    from salmonpy.manual import load
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    validate_contract_references(root, load())
    print('Manual catalog and contract references PASS (read-only)')


if __name__ == '__main__':
    main()

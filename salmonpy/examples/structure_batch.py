"""Prepare an external-JSON structure batch only. Never start calculations."""
import argparse
import json
from pathlib import Path

from salmonpy.config import _object
from salmonpy.preparation import _read, prepare_structure_batch, verify_structure_batch
from salmonpy.structure import StructureInput
from salmonpy.errors import InputError


def prepare_from_file(config_file, directory):
    config_file = Path(config_file).expanduser().resolve()
    config = _read(config_file)
    _object(config, 'batch configuration', ('structure_format', 'items'))
    if not isinstance(config['items'], dict):
        raise InputError('items must be a mapping')
    items = {}
    for item_id, item in config['items'].items():
        _object(item, item_id, ('material_id', 'structure_file', 'format', 'conditions'), ('index', 'files'))
        structure = StructureInput.from_file(
            config_file.parent / item['structure_file'], format=item['format'], index=item.get('index', 0))
        items[item_id] = {
            'material_id': item['material_id'],
            'structure': structure,
            'conditions': item['conditions'],
            'files': item.get('files', {}),
        }
    return prepare_structure_batch(items, directory,
                                   structure_format=config['structure_format'],
                                   base_directory=config_file.parent)


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-input', type=Path, help='write the editable JSON template and exit')
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--write-input', type=Path)
    request, _ = probe.parse_known_args()
    if request.write_input is not None:
        from importlib.resources import files
        template = files('salmonpy.examples').joinpath('inputs/structure_batch.json').read_bytes()
        with request.write_input.open('xb') as stream:
            stream.write(template)
        print('Input written; no calculation started:', request.write_input)
        parser.exit(0)
    parser.add_argument('config', type=Path)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = prepare_from_file(args.config, args.directory)
    verified = verify_structure_batch(directory)
    print(json.dumps({'directory': str(directory), 'status': 'prepared-not-run',
                      'manifest_sha256': verified['manifest_sha256'],
                      'calculation_started': False}, indent=2))


if __name__ == '__main__':
    main()

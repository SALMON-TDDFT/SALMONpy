"""Collect saved thermal response jobs; never run an electronic calculation."""
import argparse
import json
from importlib.resources import files
from pathlib import Path


def collect_from_file(config_file, directory):
    from salmonpy.preparation import _read
    from salmonpy.config import _object
    from salmonpy.disordered_response import collect_disordered_response
    from salmonpy.errors import InputError
    path = Path(config_file).expanduser().resolve()
    config = _read(path)
    _object(config, 'thermal collection', ('prepared_directory', 'manifest_sha256', 'run_directories'))
    if not isinstance(config['run_directories'], list):
        raise InputError('run_directories must be a list')
    return collect_disordered_response(
        path.parent/config['prepared_directory'],
        [path.parent/name for name in config['run_directories']], directory,
        manifest_sha256=config['manifest_sha256'])


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-input', type=Path)
    parser.add_argument('config', nargs='?', type=Path)
    parser.add_argument('directory', nargs='?', type=Path)
    args = parser.parse_args()
    if args.write_input is not None:
        with args.write_input.open('xb') as stream:
            stream.write(files('salmonpy.examples').joinpath('inputs/thermal_response_collect.json').read_bytes())
        print('Input written; no calculation started:', args.write_input)
        parser.exit(0)
    if args.config is None or args.directory is None:
        parser.error('collection config and a new output directory are required')
    archive = collect_from_file(args.config, args.directory)
    print(json.dumps({'directory': str(archive.directory),
                      'items': {name: row['axes'] for name, row in archive.metadata['items'].items()},
                      'electronic_calculation_started': False}, indent=2))


if __name__ == '__main__':
    main()

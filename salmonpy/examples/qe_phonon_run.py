"""Run a prepared QE phonon plan explicitly in the compute environment."""
import argparse
import json
from importlib.resources import files
from pathlib import Path


def run_from_file(config_file, directory):
    from salmonpy.config import _object
    from salmonpy.preparation import _read
    from salmonpy.qe_phonons import run_qe_phonons
    from salmonpy.errors import InputError
    path = Path(config_file).expanduser().resolve()
    config = _read(path)
    _object(config, 'QE execution', (
        'plan_directory', 'manifest_sha256', 'executables', 'launcher', 'threads', 'timeout'))
    _object(config['executables'], 'QE executables', ('pw', 'ph', 'q2r'))
    programs = {}
    hashes = {}
    for name, record in config['executables'].items():
        _object(record, name, ('path', 'sha256'))
        if not isinstance(record['path'], str) or not record['path']:
            raise InputError('QE executable path must be a nonempty string')
        programs[name] = path.parent/record['path']
        hashes[name] = record['sha256']
    return run_qe_phonons(
        path.parent/config['plan_directory'], **programs,
        executable_sha256=hashes, launcher=config['launcher'],
        threads=config['threads'], timeout=config['timeout'], directory=directory,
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
            stream.write(files('salmonpy.examples').joinpath('inputs/qe_phonon_run.json').read_bytes())
        print('Input written; no calculation started:', args.write_input)
        parser.exit(0)
    if args.config is None or args.directory is None:
        parser.error('QE execution config and a new output directory are required')
    result = run_from_file(args.config, args.directory)
    print(json.dumps({'directory': str(result.directory), 'status': result.report['status'],
                      'frequency_validation': result.report['frequency_validation']}, indent=2))


if __name__ == '__main__':
    main()

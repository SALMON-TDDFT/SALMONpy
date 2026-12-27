"""Prepare pristine/displaced GS and xyz impulse requests from external JSON."""
import argparse
from importlib.resources import files
from pathlib import Path

from salmonpy.errors import InputError
from salmonpy.preparation import _read


def prepare_from_file(config_file, directory):
    from inspect import signature
    from ase.data import atomic_numbers
    from salmonpy.config import _object
    from salmonpy.dft import Pseudopotential, SCFSettings
    from salmonpy.thermal_disorder import (
        PhononModel, harmonic_sample, special_displacement, import_displaced_structure,
    )
    from salmonpy.qe_phonons import _sha
    from salmonpy.runtime import _hash
    from salmonpy.disordered_response import prepare_disordered_response
    path = Path(config_file).expanduser().resolve()
    config = _read(path)
    _object(config, 'thermal response input', (
        'qe_result_directory', 'frequency_tolerance_thz', 'material_id',
        'pseudopotentials', 'dft_settings', 'scf', 'sampling', 'response'))
    if not isinstance(config['sampling'], dict) or not config['sampling']:
        raise InputError('sampling must be a nonempty object')
    methods = {'harmonic': harmonic_sample, 'sdm': special_displacement}
    external_files = {}
    for name, item in config['sampling'].items():
        _object(item, 'sampling', ('method', 'parameters'))
        if item['method'] == 'external':
            parameters = item['parameters']
            _object(parameters, 'external snapshot', ('path', 'sha256', 'source'))
            if not isinstance(parameters['path'], str) or not parameters['path'].strip():
                raise InputError('external snapshot path must be a nonempty string')
            if not _sha(parameters['sha256']):
                raise InputError('external snapshot sha256 must be a lowercase SHA256')
            snapshot_path = path.parent / parameters['path']
            try:
                identity = _hash(snapshot_path)
            except OSError as error:
                raise InputError('cannot read external snapshot: ' + str(snapshot_path)) from error
            if identity != parameters['sha256']:
                raise InputError('external snapshot checksum differs: ' + name)
            external_files[name] = snapshot_path
        elif item['method'] not in ('harmonic', 'sdm'):
            raise InputError('sampling method must be harmonic, sdm or external')
        else:
            parameters = item['parameters']
            if not isinstance(parameters, dict):
                raise InputError('sampling parameters must be an object: ' + name)
            try:
                signature(methods[item['method']]).bind(None, **parameters)
            except TypeError as error:
                raise InputError('sampling parameters for ' + name + ': ' + str(error)) from error
    model = PhononModel.from_qe(path.parent/config['qe_result_directory'],
                                frequency_tolerance_thz=config['frequency_tolerance_thz'])
    potentials = []
    for symbol, value in config['pseudopotentials'].items():
        _object(value, 'potential', ('path', 'sha256', 'local_channel'))
        potential = Pseudopotential.from_file(path.parent/value['path'],
                                              atomic_number=atomic_numbers[symbol],
                                              local_channel=value['local_channel'])
        if potential.sha256 != value['sha256']:
            raise InputError('selected potential checksum differs: ' + symbol)
        potentials.append(potential)
    samples = {}
    for name, item in config['sampling'].items():
        if item['method'] == 'external':
            sample = import_displaced_structure(
                external_files[name], reference=model, source=item['parameters']['source'],
            )
            if sample.report['structure_sha256'] != item['parameters']['sha256']:
                raise InputError('external snapshot changed during preparation: ' + name)
            samples[name] = sample
        else:
            samples[name] = methods[item['method']](model, **item['parameters'])
    _object(config['response'], 'response', ('dt_au', 'response_steps', 'impulse_A_over_c'))
    return prepare_disordered_response(
        model, samples, directory, material_id=config['material_id'],
        pseudopotentials=potentials, dft_settings=config['dft_settings'],
        scf=SCFSettings(**config['scf']), **config['response'])


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-input', type=Path)
    parser.add_argument('config', nargs='?', type=Path)
    parser.add_argument('directory', nargs='?', type=Path)
    args = parser.parse_args()
    if args.write_input is not None:
        with args.write_input.open('xb') as output:
            output.write(files('salmonpy.examples').joinpath('inputs/thermal_response.json').read_bytes())
        print('Input written; no calculation started:', args.write_input)
        parser.exit(0)
    if args.config is None or args.directory is None:
        parser.error('config and a new output directory are required')
    result = prepare_from_file(args.config, args.directory)
    print('Prepared; no GS/TDDFT calculation started:', result)


if __name__ == '__main__':
    main()

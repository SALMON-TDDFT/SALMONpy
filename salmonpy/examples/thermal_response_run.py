"""Explicitly execute a prepared thermal-response batch in the compute environment."""
import argparse
import json
from importlib.resources import files
from pathlib import Path


def _execution_input(config_file):
    """Read one owned settings snapshot for checking, preparation or execution."""
    from salmonpy.config import _object
    from salmonpy.preparation import _read
    from salmonpy.errors import InputError
    path = Path(config_file).expanduser().resolve()
    config = _read(path)
    _object(config, 'thermal response execution', (
        'input_directory', 'manifest_sha256', 'executable', 'threads',
        'scf_timeout', 'response_timeout', 'existing_gs', 'item_ids', 'stage', 'response_axes'))
    _object(config['executable'], 'executable', ('path', 'sha256'))
    if not isinstance(config['existing_gs'], dict):
        raise InputError('existing_gs must map item IDs to saved GS paths')
    paths = [config['input_directory'], config['executable']['path'],
             *config['existing_gs'].values()]
    if any(not isinstance(value, str) for value in paths):
        raise InputError('input, executable and saved GS paths must be JSON strings')
    return path, config


def run_from_file(config_file, output_directory):
    from salmonpy.fdtd import SalmonExecutable
    from salmonpy.disordered_response import run_disordered_response
    path, config = _execution_input(config_file)
    executable = SalmonExecutable(path.parent/config['executable']['path'],
                                  config['executable']['sha256'])
    return run_disordered_response(
        path.parent/config['input_directory'], output_directory,
        executable=executable, threads=config['threads'],
        scf_timeout=config['scf_timeout'], response_timeout=config['response_timeout'],
        manifest_sha256=config['manifest_sha256'], item_ids=config['item_ids'],
        stage=config['stage'], response_axes=config['response_axes'],
        existing_gs={name: path.parent/value for name, value in config['existing_gs'].items()})


def check_from_file(config_file):
    """Submission-time inspection only; never load GS or start a worker."""
    return _check_execution(*_execution_input(config_file))


def _check_execution(path, config):
    from salmonpy.preparation import _read
    from salmonpy.fdtd import SalmonExecutable
    from salmonpy.disordered_response import verify_disordered_response
    from salmonpy.errors import InputError
    executable = SalmonExecutable(path.parent/config['executable']['path'], config['executable']['sha256'])
    inputs = (path.parent/config['input_directory']).resolve()
    checked = verify_disordered_response(inputs, manifest_sha256=config['manifest_sha256'])
    items = {item['id']: item for item in checked['record']['items']}
    selected = list(items) if config['item_ids'] is None else config['item_ids']
    if not isinstance(selected, list) or not selected or any(name not in items for name in selected):
        raise InputError('selected item IDs must belong to the prepared batch')
    if config['stage'] not in ('all', 'gs', 'response'):
        raise InputError('stage must be all, gs or response')
    from salmonpy.qe_phonons import _integer, _positive
    _integer(config['threads'], 'threads')
    _positive(config['scf_timeout'], 'scf_timeout')
    _positive(config['response_timeout'], 'response_timeout')
    if not isinstance(config['existing_gs'], dict) or not set(config['existing_gs']).issubset(set(selected)):
        raise InputError('existing_gs must map selected item IDs to saved GS directories')
    if config['stage'] == 'response' and any(name not in config['existing_gs'] for name in selected):
        raise InputError('response-only requires an explicit saved GS path for every selected ID')
    if config['stage'] != 'gs':
        axes = config['response_axes']
        if (not isinstance(axes, list) or not axes or any(axis not in ('x', 'y', 'z') for axis in axes)
                or len(set(axes)) != len(axes)):
            raise InputError('response_axes must select unique x/y/z directions')
    checks = {}
    for name in selected:
        condition = _read(inputs/items[name]['conditions'])
        xc = condition['dft_settings']['xc']
        if xc not in checks:
            checks[xc] = executable.check_xc(xc)
    return {
        'status': 'passed',
        'scope': 'Prepared input identities and compiled Libxc support; not a complete runnable-job certificate',
        'runtime_XC_checked': True,
        'solver_started': False,
        'job_submitted': False,
        'prepared_manifest_sha256': checked['manifest_sha256'],
        'executable': str(executable.path),
        'executable_sha256': executable.sha256,
        'XC_checks': checks,
        'not_checked': ['Site allocation/environment, MPI, GS availability/compatibility, physical convergence and resource sufficiency'],
    }


def prepare_job_from_file(config_file, directory):
    """Write a new submission example only after input/Libxc checks pass."""
    import hashlib
    import shlex
    import sys
    path, config = _execution_input(config_file)
    check = _check_execution(path, config)
    config['input_directory'] = str((path.parent/config['input_directory']).resolve())
    config['executable']['path'] = str((path.parent/config['executable']['path']).resolve())
    config['existing_gs'] = {name: str((path.parent/value).resolve()) for name, value in config['existing_gs'].items()}
    dest = Path(directory).expanduser().resolve()
    script = files('salmonpy.examples').joinpath('jobs/thermal_response.slurm').read_text(encoding='utf-8')
    script = script.replace('#SBATCH --cpus-per-task=4', '#SBATCH --cpus-per-task='+str(config['threads']))
    exports = '\n'.join([
        'export SALMONPY_PYTHON='+shlex.quote(sys.executable),
        'export RUN_CONFIG='+shlex.quote(str(dest/'execution.json')),
        'export RUN_OUTPUT='+shlex.quote(str(dest/'results')),
    ])
    script = script.replace('set -eu\n', 'set -eu\n'+exports+'\n')
    payload = json.dumps(config, indent=2)+'\n'
    check['execution_config_sha256'] = hashlib.sha256(payload.encode()).hexdigest()
    dest.mkdir(parents=True, exist_ok=False)
    (dest/'execution.json').write_text(payload, encoding='utf-8')
    (dest/'check.json').write_text(json.dumps(check, indent=2)+'\n', encoding='utf-8')
    (dest/'job.slurm').write_text(script, encoding='utf-8')
    return dest


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--write-input', type=Path)
    modes.add_argument('--check', action='store_true', help='Inspect inputs and compiled XC support only; no execution/submission')
    modes.add_argument('--prepare-job', type=Path, help='NEW job directory; check before writing a submission example')
    parser.add_argument('config', nargs='?', type=Path)
    parser.add_argument('directory', nargs='?', type=Path)
    args = parser.parse_args()
    if args.write_input is not None:
        with args.write_input.open('xb') as output:
            output.write(files('salmonpy.examples').joinpath('inputs/thermal_response_run.json').read_bytes())
        print('Input written; no calculation started:', args.write_input)
        parser.exit(0)
    if args.check or args.prepare_job is not None:
        if args.config is None or args.directory is not None:
            parser.error('supply one execution config, without an execution output directory')
        from salmonpy.errors import InputError
        try:
            if args.check:
                print(json.dumps(check_from_file(args.config), indent=2))
            else:
                print('Job example prepared; not submitted:', prepare_job_from_file(args.config, args.prepare_job))
        except (InputError, OSError, ValueError) as error:
            parser.exit(2, str(error)+'\n')
        parser.exit(0)
    if args.config is None or args.directory is None:
        parser.error('execution config and a new output directory are required')
    result = run_from_file(args.config, args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if any(item['outcome'] not in ('completed', 'not-selected') for item in result['items']):
        parser.exit(2)


if __name__ == '__main__':
    main()

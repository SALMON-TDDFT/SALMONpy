"""Prepare molecular GS inputs, or explicitly run/resume SCF from external JSON."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from salmonpy.native_gs import material_context

from salmonpy.dft import DFT, Pseudopotential, SCFSettings
from salmonpy.preparation import prepare_dft
from salmonpy.examples._inputs import example_args


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--run', action='store_true', help='execute SCF; otherwise prepare inputs only')
    parser.add_argument('--build', type=Path, help='matching calculation-library build.json')
    parser.add_argument('--restart', type=Path, help='resume a saved SCF checkpoint')
    args, config = example_args(parser, 'molecular_scf')
    if args.restart is not None and not args.run:
        parser.error('--restart requires --run')
    if args.run and args.build is None:
        parser.error('--run requires --build')
    unknown = set(config) - {'material_id', 'numbers', 'positions_bohr', 'box_bohr',
                             'pseudopotentials', 'electrons', 'states', 'grid',
                             'xc', 'scf', 'steps', 'continue_steps'}
    if unknown:
        parser.error('unknown config fields: ' + ', '.join(sorted(unknown)))
    input_directory = args.input.parent if args.input is not None else Path(__file__).with_name('inputs')
    pseudos = tuple(Pseudopotential.from_file(
        input_directory / item['file'], atomic_number=item['atomic_number'],
        local_channel=item['local_channel'],
    ) for item in config['pseudopotentials'])
    model = DFT.molecule(
        config['numbers'], config['positions_bohr'], config['box_bohr'], pseudos,
        electrons=config['electrons'], states=config['states'],
        grid=config['grid'], xc=config['xc'],
    )
    scf = SCFSettings(**config['scf'])
    if not args.run:
        prepare_dft(model, args.output, scf=scf, save_restart=False)
        print('Inputs prepared; no calculation started:', args.output)
        return
    from mpi4py import MPI
    from salmonpy.native_gs import NativeGSBackend
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'work').mkdir()
    backend = NativeGSBackend(args.build, args.output / 'work')
    context = material_context(MPI.COMM_WORLD)
    with backend.open(context) as session:
        options = {'steps': config['steps']} if args.restart is None else {'restart': args.restart}
        with session.run(model, scf=scf, material_id=config['material_id'], **options) as state:
            if args.restart is not None:
                state.continue_scf(steps=config['continue_steps'])
            checkpoint = args.output / 'checkpoint'
            state.save_scf(checkpoint)
            report = {'material_id': config['material_id'], 'info': asdict(state.info),
                      'scf_status': state.scf_status, 'checkpoint': str(checkpoint)}
            (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            print('SCF state saved:', checkpoint, 'converged:', state.converged)


if __name__ == '__main__':
    main()

"""Prepare saved-GS waveform cases only; calculation and MPI are separate commands."""
import argparse
from pathlib import Path


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-input', type=Path)
    parser.add_argument('config', type=Path, nargs='?')
    parser.add_argument('directory', type=Path, nargs='?')
    args = parser.parse_args()
    if args.write_input is not None:
        from importlib.resources import files
        template = files('salmonpy.examples').joinpath('inputs/prepare_tddft_batch.json')
        with args.write_input.open('xb') as stream:
            stream.write(template.read_bytes())
        print('Input written; no calculation started:', args.write_input)
        parser.exit(0)
    if args.config is None or args.directory is None:
        parser.error('supply a configuration and a new preparation directory')
    from salmonpy.batch_tddft import prepare_from_file
    prepared = prepare_from_file(args.config, args.directory)
    print('Prepared only; no calculation or MPI started:', prepared/'run.json')


if __name__ == '__main__':
    main()

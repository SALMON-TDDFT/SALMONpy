"""Prepare saved molecular-GS uniform-E or grid-E/H cases only; calculation and MPI are separate commands."""
import argparse
from pathlib import Path


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    templates = parser.add_mutually_exclusive_group()
    templates.add_argument('--write-input', type=Path, help='write a uniform-E JSON template only')
    templates.add_argument('--write-grid-input', type=Path, help='write a prepared-grid E/H JSON template only')
    parser.add_argument('config', type=Path, nargs='?')
    parser.add_argument('directory', type=Path, nargs='?')
    args = parser.parse_args()
    output = args.write_input if args.write_input is not None else args.write_grid_input
    if output is not None:
        from importlib.resources import files
        filename = 'prepare_molecular_grid_batch.json' if args.write_grid_input is not None else 'prepare_molecular_batch.json'
        template = files('salmonpy.examples').joinpath('inputs/'+filename)
        with output.open('xb') as stream:
            stream.write(template.read_bytes())
        print('Input written; no calculation started:', output)
        parser.exit(0)
    if args.config is None or args.directory is None:
        parser.error('supply a configuration and a new preparation directory')
    from salmonpy.batch_molecular import prepare_from_file
    prepared = prepare_from_file(args.config, args.directory)
    print('Prepared only; no calculation or MPI started:', prepared/'run.json')


if __name__ == '__main__':
    main()

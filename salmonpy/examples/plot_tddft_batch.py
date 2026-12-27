"""Plot saved TDDFT batch arrays from external JSON; never start a calculation."""
import argparse
from pathlib import Path


def plot_from_file(config_file, directory):
    from salmonpy.preparation import _read
    from salmonpy.config import _object
    from salmonpy.batch_tddft import plot_responses
    path = Path(config_file).expanduser().resolve()
    config = _read(path)
    _object(config, 'saved response figures', (
        'batch_directory', 'manifest_sha256', 'item_ids', 'title', 'dpi', 'observable'))
    return plot_responses(
        path.parent/config['batch_directory'], directory,
        manifest_sha256=config['manifest_sha256'], item_ids=config['item_ids'],
        title=config['title'], dpi=config['dpi'], observable=config['observable'])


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
        template = files('salmonpy.examples').joinpath('inputs/plot_tddft_batch.json')
        with args.write_input.open('xb') as stream:
            stream.write(template.read_bytes())
        print('Input written; no calculation started:', args.write_input)
        parser.exit(0)
    if args.config is None or args.directory is None:
        parser.error('supply a configuration and a new figure directory')
    report = plot_from_file(args.config, args.directory)
    print('Saved figures:', args.directory)
    if report['skipped']:
        print('Unavailable cases:', report['skipped'])


if __name__ == '__main__':
    main()

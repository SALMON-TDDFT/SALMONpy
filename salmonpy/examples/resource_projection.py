"""Advisory resource projections from explicit external reference/scaling JSON."""
import argparse
import json
from pathlib import Path
from salmonpy.examples._inputs import example_args
from salmonpy.memory import project_resources, resource_reference_from_record


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args, config = example_args(parser, 'resource_projection')
    record_path = config.pop('reference_record', None)
    if record_path is not None:
        reference = config['reference']
        if any(reference.get(key) is not None for key in ('elapsed_seconds', 'aggregate_peak_bytes')):
            parser.error('reference_record cannot be combined with inline measured costs')
        base = args.input.resolve().parent if args.input else Path.cwd()
        config['reference'] = resource_reference_from_record(
            base / record_path,
            id=reference['id'],
            profile=reference['profile'],
            ranks=reference['ranks'],
            threads=reference['threads'],
        )
    report = project_resources(**config)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print('Resource report saved; no simulation started:', args.output)


if __name__ == '__main__':
    main()

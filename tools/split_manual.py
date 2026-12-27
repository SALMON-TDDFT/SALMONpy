"""One-time developer conversion of an assembled catalog into task files."""
import argparse
import json
from pathlib import Path
import re


def split(source, destination):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON key: ' + key)
            result[key] = value
        return result
    data = json.loads(Path(source).read_text(encoding='utf-8'), object_pairs_hook=unique)
    tasks = data.pop('tasks')
    names = set(data.pop('documents'))
    files = {}
    for index, task in enumerate(tasks):
        task = dict(task)
        name = task['id']
        if not isinstance(name, str) or re.fullmatch(r'[a-z][a-z0-9_]*', name) is None:
            raise ValueError('invalid task id')
        filename = 'tasks/' + name + '.json'
        if filename in files:
            raise ValueError('duplicate task id: ' + name)
        task.pop('instructions', None)
        if name in ('public_api', 'snapshots'):
            task.pop('examples', None)
        names.difference_update((task.get('guides') or {'guide': task['guide']}).values())
        task['order'] = index * 10
        files[filename] = task
    data['documents'] = sorted(names)
    files['catalog.json'] = data
    encoded = {name: (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
               for name, value in files.items()}
    root = Path(destination)
    if root.exists():
        existing = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}
        if existing != encoded:
            raise ValueError('destination differs; refusing overwrite or extra tasks')
        return
    root.mkdir(parents=True)
    (root / 'tasks').mkdir()
    for name, content in encoded.items():
        (root / name).write_bytes(content)


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('destination')
    args = parser.parse_args()
    split(args.source, args.destination)


if __name__ == '__main__':
    # A source-side developer tool; never imported by the runtime reader.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()

"""Keep a Markdown notebook for SALMON research and development sessions."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
import re
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import quote, unquote
from uuid import uuid4

CATEGORIES = {
    'plan': '計算計画',
    'run': '実行記録',
    'result': '結果',
    'discussion': '議論・判断',
    'idea': 'アイデア',
    'handoff': '引き継ぎ',
    'artifact': '添付資料',
}


def default_directory():
    return Path.home() / '.salmonpy/session-notes'


def _line(value):
    value = ' '.join(value.split())
    if not value:
        raise ValueError('title must not be empty')
    return value


def _time():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def _require_posix():
    if os.name != 'posix':
        raise ValueError('session notebooks currently require a POSIX local filesystem')


def create(directory, title, purpose):
    """Create a new notebook with a unique name."""
    _require_posix()
    title = _line(title)
    if not purpose.strip():
        raise ValueError('purpose must not be empty')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{datetime.now():%Y-%m-%d}-{uuid4().hex}.md'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(f'# {title}\n\n開始 {_time()}\n\n## 目的\n\n{purpose.strip()}\n')
    return path


@contextmanager
def _open_note(path, *, append=False):
    _require_posix()
    import fcntl
    with Path(path).open('r+' if append else 'r', encoding='utf-8') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX if append else fcntl.LOCK_SH)
        yield stream


def read(path):
    with _open_note(path) as stream:
        return stream.read()


def append(path, category, title, body, *, basis=None, idea_id=None, state=None):
    """Append one entry. Repeat an idea ID to keep its decision history."""
    if category not in CATEGORIES or not body.strip():
        raise ValueError('a valid category and nonempty text are required')
    if category == 'idea':
        idea_id = _line(idea_id) if idea_id is not None else uuid4().hex[:12]
        state = state or '検討中'
    elif idea_id is not None or state is not None:
        raise ValueError('idea ID and state apply only to ideas')
    lines = [f'## {CATEGORIES[category]}｜{_line(title)}', '', _time()]
    if basis:
        lines.append(f'根拠の種別　{_line(basis)}')
    if idea_id:
        lines.append(f'案のID　{idea_id}　状態　{_line(state)}')
    lines.extend(('', body.strip('\n')))
    with _open_note(path, append=True) as stream:
        stream.seek(0, 2)
        stream.write('\n\n' + '\n'.join(lines) + '\n')
        stream.flush()
    return idea_id


_IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.gif', '.webp'}


def _fingerprint(source, copy=None):
    digest = hashlib.sha256()
    size = 0
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
            if copy is not None:
                copy.write(block)
    return digest.hexdigest(), size


def artifact_entry(note, source, *, caption, figure=False, expected=None, generated=False):
    """Return Markdown for a fingerprinted reference or a retained image."""
    _require_posix()
    source = Path(source).expanduser().resolve(strict=True)
    note = Path(note).resolve(strict=True)
    if not source.is_file():
        raise ValueError('artifact must be a regular file')
    if generated and not figure:
        raise ValueError('generated attachments must be retained figures')
    relative = None
    if figure:
        suffix = source.suffix.lower()
        if suffix not in _IMAGE_SUFFIXES:
            raise ValueError('supported figures are PNG, JPEG, GIF and WebP')
        directory = note.with_suffix('.assets')
        directory.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=directory) as temporary:
            digest, size = _fingerprint(source, temporary)
            temporary.flush()
            if expected is not None and expected != (digest, size):
                raise ValueError(f'figure differs from recorded SHA256 or size: {source}')
            target = directory / (digest + suffix)
            try:
                os.link(temporary.name, target)
            except FileExistsError:
                if _fingerprint(target) != (digest, size):
                    raise ValueError(f'retained figure differs: {target}')
        relative = quote(target.relative_to(note.parent).as_posix())
    else:
        digest, size = _fingerprint(source)
    if generated:
        source = target
        link = f'[{_line(caption)}]({relative})'
    else:
        link = f'[{source.name}]({source.as_uri()})'
    record = f'{link}  \n元ファイル　{source}  \nサイズ　{size} bytes  \nSHA256　`{digest}`'
    if relative:
        label = _line(caption).replace('[', '(').replace(']', ')')
        record += f'\n\n![{label}]({relative})'
    return record


_ATTACHMENT = re.compile(
    r'^元ファイル　(?P<source>[^\n]+?)  \n'
    r'サイズ　(?P<size>[0-9]+) bytes  \nSHA256　`(?P<sha>[0-9a-f]{64})`'
    r'(?:\n\n!\[[^\n]*\]\((?P<figure>[^\n]+)\))?', re.MULTILINE)


def resume(path):
    """Load the existing note and compare its recorded attachments."""
    note = Path(path).expanduser().resolve(strict=True)
    content = read(note)
    checks = []
    for entry in _ATTACHMENT.finditer(content):
        figure = entry['figure']
        if figure is None:
            target = Path(entry['source'])
        else:
            relative = Path(unquote(figure))
            if (relative.parent != Path(note.stem + '.assets')
                    or relative.stem != entry['sha'] or relative.suffix not in _IMAGE_SUFFIXES):
                checks.append((figure, 'invalid figure reference'))
                continue
            target = note.parent / relative
        try:
            if not target.is_file():
                status = 'missing or not a regular file'
            else:
                expected = (entry['sha'], int(entry['size']))
                status = 'OK' if _fingerprint(target) == expected else 'SHA256 or size mismatch'
        except OSError as exc:
            status = f'unreadable: {exc}'
        checks.append((str(target), status))
    return note, content, checks


def append_report(path, report):
    """Copy retained evidence fields from a research harness report."""
    keys = ('id', 'proposal_id', 'proposal_sha256', 'manifest_sha256',
            'evidence_record', 'recorded_conditions', 'recorded_outcome', 'results')
    if not isinstance(report, dict) or any(key not in report for key in keys):
        raise ValueError('expected a saved SALMON research report')
    optional = ('material', 'convergence', 'cost', 'scientific_assessment', 'figures', 'missing_figures')
    payload = {key: report[key] for key in (*keys, *optional) if key in report}
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    blocks = ['\n'.join('    ' + line for line in raw.splitlines())]
    evidence = Path(report['evidence_record'])
    for figure in report.get('figures', []):
        artifact = figure.get('artifact')
        if artifact is None:
            continue
        source = evidence.parent / artifact['path']
        if source.suffix.lower() in _IMAGE_SUFFIXES:
            blocks.append(artifact_entry(path, source, caption=figure['id'], figure=True,
                                         expected=(artifact['sha256'], artifact['size_bytes'])))
    append(path, 'result', f"研究報告 {report['id']}", '\n\n'.join(blocks),
           basis='保存された研究報告')


_MISSING = object()


def _condition_differences(before, after, pointer='/recorded_conditions'):
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            segment = key.replace('~', '~0').replace('/', '~1')
            yield from _condition_differences(
                before.get(key, _MISSING), after.get(key, _MISSING), f'{pointer}/{segment}')
        return
    before_json = None if before is _MISSING else json.dumps(before, ensure_ascii=False, sort_keys=True)
    after_json = None if after is _MISSING else json.dumps(after, ensure_ascii=False, sort_keys=True)
    if before_json != after_json:
        yield pointer, before_json, after_json


def _read_comparison_json(source, raw):
    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate JSON field {key!r} in {source}')
            result[key] = value
        return result

    report = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_fields)
    # Also reject nonfinite values such as NaN or a floating-point overflow.
    json.dumps(report, allow_nan=False)
    return report


def _comparison_source(path, label):
    source = Path(path).expanduser().resolve(strict=True)
    raw = source.read_bytes()
    report = _read_comparison_json(source, raw)
    if (not isinstance(report, dict) or not isinstance(report.get('id'), str)
            or not report['id'].strip() or not isinstance(report.get('recorded_conditions'), dict)):
        raise ValueError(f'expected a saved SALMON research report with recorded_conditions: {source}')
    digest = hashlib.sha256(raw).hexdigest()
    reference = (f'[{label}]({source.as_uri()})  \n元ファイル　{source}  \n'
                 f'サイズ　{len(raw)} bytes  \nSHA256　`{digest}`')
    return report, reference


def append_comparison(note, before_path, after_path):
    """Compare recorded metadata only and append a citable Markdown entry."""
    before, before_reference = _comparison_source(before_path, 'A  比較元の研究報告')
    after, after_reference = _comparison_source(after_path, 'B  比較先の研究報告')
    differences = list(_condition_differences(before['recorded_conditions'], after['recorded_conditions']))
    lines = ['### 計算条件の差分', '',
             '各項目の位置は、下記の報告A・Bに共通するJSON Pointerです。', '']
    for pointer, old, new in differences:
        # Indentation preserves literal values and JSON keys in Markdown.
        lines.extend((f'    {json.dumps(pointer, ensure_ascii=False)}', f'    A = {old if old is not None else "未記載"}',
                      f'    B = {new if new is not None else "未記載"}', ''))
    if not differences:
        lines.extend(('記録された計算条件に差分なし。', ''))
    lines.extend(('### 比較前の未確認項目', ''))
    for label, report in (('A', before), ('B', after)):
        for field, message in (
            ('conditions_correspondence_verified', '記録した条件と実行時の条件の対応'),
            ('figure_rendering_verified', '図の描画内容'),
        ):
            if report.get(field) is not True:
                lines.append(f'- {label} の{message}（/{field}）')
        for field in ('recorded_outcome', 'results'):
            if not report.get(field):
                lines.append(f'- {label} の {field} が空または未記載（/{field}）')
        if report.get('missing_figures'):
            missing = json.dumps(report['missing_figures'], ensure_ascii=False)
            lines.extend((f'- {label} の未対応の図（/missing_figures）', '', f'      {missing}', ''))
    for pointer, old, new in differences:
        if old is None or new is None:
            label = 'A' if old is None else 'B'
            escaped = json.dumps(pointer, ensure_ascii=False).replace('`', '\\u0060')
            lines.append(f'- {label} で欠落している条件 `{escaped}`')
    lines.extend((
        '- 変更項目が意図した比較変数の範囲内か',
        '- 観測量の定義、単位、軸・成分、時刻原点、解析窓、正規化がそろうか（A・Bの /results）',
        '- 収束の程度と誤差が結論を支えるか（A・Bの /convergence）',
        '', '### 根拠となる参照', '', before_reference, '', after_reference,
    ))
    body = '\n'.join(lines)
    append(note, 'result', '研究報告の条件比較', body, basis='保存済み研究報告の記録値')
    return body


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    start = commands.add_parser('start')
    start.add_argument('--directory', type=Path, default=default_directory())
    start.add_argument('--title', required=True)
    start.add_argument('--purpose', required=True)
    show = commands.add_parser('show')
    show.add_argument('note', type=Path)
    reopen = commands.add_parser('resume', help='Read a prior notebook and verify recorded attachments')
    reopen.add_argument('note', type=Path)
    add = commands.add_parser('add')
    add.add_argument('note', type=Path)
    add.add_argument('category', choices=CATEGORIES)
    add.add_argument('--title', required=True)
    add.add_argument('--basis')
    add.add_argument('--idea-id')
    add.add_argument('--state', choices=('検討中', '採用', '保留', '見送り'))
    attach = commands.add_parser('attach')
    attach.add_argument('note', type=Path)
    attach.add_argument('file', type=Path)
    attach.add_argument('--title', required=True)
    attach.add_argument('--figure', action='store_true')
    report = commands.add_parser('import-report')
    report.add_argument('note', type=Path)
    report.add_argument('report', type=Path)
    compare = commands.add_parser('compare-reports', help='Compare two saved reports and append to a notebook')
    compare.add_argument('note', type=Path)
    compare.add_argument('before', type=Path)
    compare.add_argument('after', type=Path)
    series = commands.add_parser('compare-series', help='Compare saved currents and spectra and retain plots')
    series.add_argument('note', type=Path)
    series.add_argument('before', type=Path)
    series.add_argument('after', type=Path)
    failure = commands.add_parser('record-failure', help='Append a failed trial from saved evidence')
    failure.add_argument('note', type=Path)
    failure.add_argument('--title', required=True)
    failure.add_argument('--job-id')
    failure.add_argument('--accounting', type=Path)
    failure.add_argument('--log', type=Path, action='append', default=[])
    failure.add_argument('--checkpoint', type=Path, action='append', default=[])
    args = parser.parse_args(argv)
    try:
        _require_posix()
        if args.command == 'start':
            print(create(args.directory, args.title, args.purpose))
        elif args.command == 'show':
            print(read(args.note), end='')
        elif args.command == 'resume':
            note, content, checks = resume(args.note)
            print(content, end='')
            print(f'追記先　{note}', file=sys.stderr)
            if not checks:
                print('照合対象の添付なし', file=sys.stderr)
            for target, status in checks:
                print(f'{status}　{target}', file=sys.stderr)
            return int(any(status != 'OK' for _, status in checks))
        elif args.command == 'add':
            idea_id = append(args.note, args.category, args.title, sys.stdin.read(),
                             basis=args.basis, idea_id=args.idea_id, state=args.state)
            if idea_id is not None:
                print(idea_id)
        elif args.command == 'attach':
            entry = artifact_entry(args.note, args.file, caption=args.title, figure=args.figure)
            append(args.note, 'artifact', args.title, entry)
        elif args.command == 'record-failure':
            from .session_failure import append_failure
            print(append_failure(args.note, args.title, job_id=args.job_id, accounting=args.accounting,
                                 logs=args.log, checkpoints=args.checkpoint))
        elif args.command == 'compare-series':
            from .session_series import append_series_comparison
            body, count = append_series_comparison(args.note, args.before, args.after)
            print(body)
            return int(count != 2)
        elif args.command == 'compare-reports':
            print(append_comparison(args.note, args.before, args.after))
        else:
            append_report(args.note, json.loads(args.report.read_text(encoding='utf-8')))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    sys.exit(main())

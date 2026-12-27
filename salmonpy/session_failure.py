"""Record a failed trial from operator-selected, saved evidence."""

from collections import deque
import hashlib
import os
from pathlib import Path
import re

from . import session_notes as notes
from .checkpointing import inspect_native_checkpoint_bundle


_FAILURE = re.compile(
    r'\b(?:error|fatal|failed|traceback|sigsegv|segmentation fault|time[ _]limit|out of memory|oom)\b',
    re.IGNORECASE,
)
_ACCEPTED = re.compile(r'\s*last_accepted_step[=:]\s*([0-9]{1,20})\s*')


def _reference(label, source, digest, size):
    return (f'[{label}]({source.as_uri()})  \n元ファイル　{source}  \n'
            f'サイズ　{size} bytes  \nSHA256　`{digest}`')


def _saved_file(path):
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f'expected a regular file: {source}')
    return source


def _accounting(path, job_id):
    source = _saved_file(path)
    raw = source.read_bytes()
    reference = _reference('保存済みSlurm会計出力', source, hashlib.sha256(raw).hexdigest(), len(raw))
    rows = []
    try:
        text = raw.decode('utf-8')
    except UnicodeError:
        return '不明（会計出力がUTF-8ではない）', reference
    for number, line in enumerate(text.splitlines(), 1):
        fields = [field.strip() for field in line.split('|')]
        if len(fields) == 4 and not fields[-1]:
            fields.pop()
        if fields[0] == job_id:
            rows.append((number, fields))
    if len(rows) != 1:
        reason = '対象ジョブの行がない' if not rows else '対象ジョブの行が複数ある'
        return f'不明（{reason}）', reference
    number, fields = rows[0]
    if len(fields) != 3 or not re.fullmatch(r'[0-9]+:[0-9]+', fields[2]):
        return f'不明（会計出力 L{number} の終了コード形式が不正）', reference
    state = fields[1].split()[0].rstrip('+') if fields[1] else ''
    if state not in {'FAILED', 'NODE_FAIL', 'OUT_OF_MEMORY', 'TIMEOUT',
                     'PREEMPTED', 'CANCELLED', 'BOOT_FAIL', 'DEADLINE'}:
        return f'不明（会計出力 L{number} に失敗の終端状態がない）', reference
    status, signal = fields[2].split(':')
    return f'{status}（シグナル {signal}、Slurm状態 {state}、会計出力 L{number}）', reference


def _scan_log(path):
    source = _saved_file(path)
    digest = hashlib.sha256()
    size = 0
    matches = deque(maxlen=12)
    last = None
    inconsistent = False
    with source.open('rb') as stream:
        before = os.fstat(stream.fileno())
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            size += len(raw)
            line = raw.decode('utf-8', errors='replace').strip()
            match = _ACCEPTED.fullmatch(line)
            if match:
                step = int(match[1])
                inconsistent |= last is not None and step < last[1]
                last = number, step
            if _FAILURE.search(line):
                excerpt = line[:500] + ('…' if len(line) > 500 else '')
                matches.append(f'    L{number} {excerpt}')
        after = os.fstat(stream.fileno())
        if ((before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_size, after.st_mtime_ns, after.st_ctime_ns) or size != after.st_size):
            raise ValueError(f'log changed during inspection: {source}')
    return (_reference('保存済みログ', source, digest.hexdigest(), size),
            list(matches), last, inconsistent)


def _checkpoint(path):
    manifest = Path(path).expanduser() / 'complete.json'
    if manifest.is_symlink():
        raise ValueError('complete.json is a symbolic link')
    source = _saved_file(manifest)
    from ._checkpoint_inventory import BLOCK_PREFIX
    with source.open('rb') as stream:
        indexed = stream.read(len(BLOCK_PREFIX)) == BLOCK_PREFIX
    digest, size = notes._fingerprint(source)
    reference = _reference('checkpoint完了記録', source, digest, size)
    if indexed:
        return '未確認（分散索引形式。完了記録のSHA256のみ採取）', reference
    try:
        result = inspect_native_checkpoint_bundle(source.parent, manifest_sha256=digest)
    except (OSError, ValueError) as exc:
        return f'未確認（{notes._line(str(exc))}）', reference
    return (f"保存候補 step {result['step']}（{result['files_checked']}ファイルのSHA256照合済み。"
            '今回の試行への帰属と復元可否は要確認）', reference)


def append_failure(note, title, *, job_id=None, accounting=None, logs=(), checkpoints=()):
    """Record saved observations, keeping checkpoint and accepted steps distinct."""
    sections = ['### 終了コード']
    if accounting is not None:
        if not isinstance(job_id, str) or not re.fullmatch(r'[0-9]+', job_id):
            raise ValueError('saved Slurm accounting requires a numeric --job-id')
        sections.append(f'Slurm JobID {job_id}')
        try:
            sections.extend(_accounting(accounting, job_id))
        except (OSError, ValueError) as exc:
            sections.append(f'不明（会計出力を読み取れない {exc}）')
    else:
        sections.append('不明（保存済み会計出力の指定なし）')
    sections.append('### ログの該当箇所')
    observations = []
    unreliable = False
    if not logs:
        sections.append('未確認（ログの指定なし）')
    for index, path in enumerate(logs, 1):
        sections.append(f'#### ログ {index}')
        try:
            reference, matches, last, inconsistent = _scan_log(path)
        except (OSError, ValueError) as exc:
            sections.append(f'未確認（{exc}）')
            unreliable = True
            continue
        sections.append(reference)
        sections.append('\n'.join(matches) if matches else '未確認（既知の異常マーカーなし）')
        if last:
            line, step = last
            sections.append(f'最後の受理マーカー　step {step}（L{line}）')
            observations.append((index, line, step))
        unreliable |= inconsistent
        if inconsistent:
            sections.append('受理stepが逆行しているため、このログから最終stepを確定できない。')
    sections.append('### 最後の受理step')
    if unreliable:
        sections.append('不明（ログの欠損、読取失敗、または受理stepの逆行）')
    elif not observations:
        sections.append('不明（明示的な last_accepted_step マーカーなし）')
    elif len({item[2] for item in observations}) != 1:
        sections.append('不明（ログ間で最後の受理マーカーが一致しない）')
    else:
        refs = '、'.join(f'ログ {index} L{line}' for index, line, _ in observations)
        sections.append(f'step {observations[0][2]}（{refs} の記録値）')
    sections.append('### 保存状態')
    if not checkpoints:
        sections.append('未確認（checkpointディレクトリの指定なし）')
    for path in checkpoints:
        sections.append(f'候補　{path}')
        try:
            sections.extend(_checkpoint(path))
        except (OSError, ValueError) as exc:
            sections.append(f'未確認（{exc}）')
    body = '\n\n'.join(sections)
    notes.append(note, 'handoff', title, body, basis='指定された保存済みファイル')
    return body

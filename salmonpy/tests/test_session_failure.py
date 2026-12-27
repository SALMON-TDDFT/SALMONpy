"""Failure handoff from mock accounting, log and checkpoint files."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from salmonpy import session_failure, session_notes


def _checkpoint_fixture(root):
    root.mkdir()
    (root / 'rank-0.json').write_text('{"step": 2, "states": {}}', encoding='utf-8')
    (root / 'rank-1.json').write_text('{"step": 2, "states": {"7": {}}}', encoding='utf-8')
    (root / 'frames.json').write_text('[]', encoding='utf-8')
    payload = root / 'worker-1-point-7.bin'
    payload.write_bytes(b'mock bytes')
    manifest = {
        'schema': 'salmonpy.native-direct/4', 'ranks': 2, 'step': 2,
        'signature': {'steps': 10},
        'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()},
        'compatibility': {
            'schema': 'salmonpy.direct-compatibility/1',
            'groups': [
                {'name': 'field', 'role': 'field', 'ranks': [0]},
                {'name': 'matter', 'role': 'material', 'ranks': [1], 'point_ids': [7]},
            ],
            'participants': [{'rank': 0, 'group': 'field'}, {'rank': 1, 'group': 'matter'}],
        },
    }
    (root / 'complete.json').write_text(json.dumps(manifest), encoding='utf-8')
    return payload


@skipUnless(os.name == 'posix', 'Session notebooks require POSIX file locking')
class SessionFailure(TestCase):
    def test_append_verified_handoff_and_detect_later_changes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            note = session_notes.create(root, '研究', '模擬失敗を記録')
            accounting = root / 'sacct.txt'
            accounting.write_text('42.batch|FAILED|9:0\n42|FAILED|1:11\n', encoding='utf-8')
            log = root / 'run.log'
            log.write_text('last_accepted_step=3\nstep=4 tentative\nFATAL: test\n', encoding='utf-8')
            checkpoint = root / 'checkpoint'
            _checkpoint_fixture(checkpoint)
            with (patch('subprocess.Popen', side_effect=AssertionError('cannot launch')),
                  patch('salmonpy._coupled_checkpoint.checkpoint',
                        side_effect=AssertionError('cannot restore'))):
                body = session_failure.append_failure(note, '失敗試行', job_id='42',
                    accounting=accounting, logs=[log], checkpoints=[checkpoint])
            for item in ('1（シグナル 11', '会計出力 L2', 'L3 FATAL: test', 'step 3（ログ 1 L1',
                         '保存候補 step 2', '4ファイルのSHA256照合済み'):
                self.assertIn(item, body)
            _, content, checks = session_notes.resume(note)
            self.assertIn(body, content)
            self.assertEqual([status for _, status in checks], ['OK'] * 3)
            log.write_text('changed', encoding='utf-8')
            self.assertIn((str(log.resolve()), 'SHA256 or size mismatch'), session_notes.resume(note)[2])

    def test_ambiguous_missing_and_corrupt_evidence(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            note = session_notes.create(root, '研究', '不確かな観測')
            accounting = root / 'sacct.txt'
            accounting.write_text('42|FAILED|2:0\n42|FAILED|3:0\n', encoding='utf-8')
            logs = [root / 'run-a.log', root / 'run-b.log']
            for step, log in enumerate(logs, 2):
                log.write_text(f'last_accepted_step={step}\n', encoding='utf-8')
            checkpoint = root / 'checkpoint'
            _checkpoint_fixture(checkpoint).write_bytes(b'corrupt')
            indexed = root / 'indexed'
            indexed.mkdir()
            (indexed / 'complete.json').write_bytes(b'{"file_blocks":1,"files":{\n')
            body = session_failure.append_failure(note, '失敗試行', job_id='42',
                accounting=accounting, logs=logs, checkpoints=[checkpoint, root / 'absent', indexed])
            for item in ('行が複数', 'マーカーが一致しない', 'checksum mismatch', 'No such file',
                         '分散索引形式'):
                self.assertIn(item, body)
            self.assertNotIn('保存候補 step', body)
            self.assertIn('指定なし', session_failure.append_failure(note, '資料なし'))

    def test_cli_records_invalid_accounting_and_regressed_step(self):
        from contextlib import redirect_stdout
        from io import StringIO

        with TemporaryDirectory() as folder:
            root = Path(folder)
            note = session_notes.create(root, '研究', '異常資料の確認')
            log = root / 'run.log'
            log.write_text('last_accepted_step=8\nlast_accepted_step=2\n', encoding='utf-8')
            with redirect_stdout(StringIO()) as output:
                session_notes.main(['record-failure', str(note), '--title', '失敗試行',
                                    '--job-id', '42', '--accounting', str(root), '--log', str(log)])
            content = session_notes.read(note)
            self.assertIn('会計出力を読み取れない', content)
            self.assertIn('受理stepの逆行', content)
            self.assertIn(output.getvalue().strip(), content)

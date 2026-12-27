"""Exercise notebook persistence without starting a solver."""

import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from salmonpy import session_notes as notes


class SessionNotebookPlatform(TestCase):
    def test_unsupported_platform_leaves_notebooks_untouched(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            destination = root / 'missing'
            note = root / 'note.md'
            note.write_text('# Existing note\n', encoding='utf-8')
            with patch.object(notes.os, 'name', 'nt'):
                with self.assertRaisesRegex(ValueError, 'POSIX'):
                    notes.create(destination, 'Title', 'Purpose')
                with self.assertRaisesRegex(ValueError, 'POSIX'):
                    notes.append(note, 'result', 'Title', 'Text')
                with self.assertRaisesRegex(ValueError, 'POSIX'):
                    notes.read(note)
            self.assertFalse(destination.exists())
            self.assertEqual(note.read_text(encoding='utf-8'), '# Existing note\n')


@skipUnless(os.name == 'posix', 'Session notebooks require POSIX file locking')
class SessionNotes(TestCase):
    def test_resume_and_update_idea(self):
        with TemporaryDirectory() as folder:
            note = notes.create(folder, '並列通信', '模擬配置を記録')
            idea = notes.append(note, 'idea', '中継', '通信量を比較')
            notes.append(note, 'idea', '中継', '実機評価待ち', idea_id=idea, state='保留')
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(lambda i: notes.append(note, 'discussion', str(i), '模擬'), range(12)))
            content = notes.read(note)
            self.assertEqual(content.count(idea), 2)
            self.assertIn('保留', content)
            self.assertEqual(content.count('## 議論・判断'), 12)

    def test_report_figure_and_sha256(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            note = notes.create(base, '検証', '図を保存')
            image = base / 'figure 1.png'
            raw = b'synthetic figure bytes'
            image.write_bytes(raw)
            digest = sha256(raw).hexdigest()
            report = dict.fromkeys(('id', 'proposal_id', 'proposal_sha256', 'manifest_sha256',
                                    'recorded_conditions', 'recorded_outcome', 'results'), 'mock')
            report['evidence_record'] = str(base / 'evidence.json')
            report['figures'] = [{'id': 'accuracy/0', 'artifact': {
                'path': image.name, 'sha256': digest, 'size_bytes': len(raw),
            }}]
            notes.append_report(note, report)
            content = notes.read(note)
            self.assertIn('![accuracy/0](', content)
            self.assertIn(digest, content)
            self.assertEqual((note.with_suffix('.assets') / (digest + '.png')).read_bytes(), raw)
            image.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA256 or size'):
                notes.append_report(note, report)
            self.assertEqual(notes.read(note), content)

    def test_resume_in_separate_process_and_append_to_same_note(self):
        import subprocess
        import sys
        with TemporaryDirectory() as folder:
            root = Path(folder)
            note = notes.create(root, '前回の作業', '条件と結果を引き継ぐ')
            source = root / 'input.dat'
            source.write_bytes(b'synthetic input')
            figure = root / 'figure.png'
            figure.write_bytes(b'synthetic figure')
            for category, title in [('run', '実行条件'), ('result', '模擬結果'),
                                    ('discussion', '採用理由'), ('idea', '中継を評価')]:
                notes.append(note, category, title, '前セッション')
            for artifact, image in [(source, False), (figure, True)]:
                entry = notes.artifact_entry(note, artifact, caption=artifact.name, figure=image)
                notes.append(note, 'artifact', artifact.name, entry)
            command = [sys.executable, '-B', '-m', 'salmonpy.session_notes']
            result = subprocess.run([*command, 'resume', str(note)], check=True,
                                    capture_output=True, encoding='utf-8')
            for item in ('実行条件', '模擬結果', '採用理由', '中継を評価', 'SHA256', '![figure.png]'):
                self.assertIn(item, result.stdout)
            self.assertEqual(result.stderr.count('OK　'), 2)
            self.assertIn(str(note.resolve()), result.stderr)
            subprocess.run([*command, 'add', str(note), 'discussion', '--title', '再開後'],
                           input='追記した本文', check=True, encoding='utf-8')
            self.assertTrue(notes.read(note).startswith(result.stdout))
            self.assertIn('追記した本文', notes.read(note))
            self.assertEqual(list(root.glob('*.md')), [note])
            source.write_bytes(b'changed')
            retained = next(note.with_suffix('.assets').iterdir())
            retained.rename(retained.with_suffix('.missing'))
            result = subprocess.run([*command, 'resume', str(note)], capture_output=True, encoding='utf-8')
            self.assertEqual(result.returncode, 1)
            self.assertIn('SHA256 or size mismatch', result.stderr)
            self.assertIn('missing or not a regular file', result.stderr)
            self.assertIn('追記した本文', result.stdout)

    def test_compare_reports_cli_preserves_sources_and_missing_fields(self):
        import json
        import subprocess
        import sys

        with TemporaryDirectory() as folder:
            root = Path(folder)
            note = notes.create(root, '比較', '条件差分を追記する')
            before = root / 'before.json'
            after = root / 'after.json'
            before.write_text(json.dumps({
                'id': 'before',
                'recorded_conditions': {'grid/N': [16, 16, 16], 'added': None, 'same': 1},
                'conditions_correspondence_verified': False,
                'missing_figures': ['accuracy/0'],
            }), encoding='utf-8')
            after.write_text(json.dumps({
                'id': 'after',
                'recorded_conditions': {'grid/N': [20, 20, 20], 'same': 1},
                'conditions_correspondence_verified': True,
                'figure_rendering_verified': True,
                'recorded_outcome': 'completed',
                'results': {'current': 'mock'},
            }), encoding='utf-8')

            command = [sys.executable, '-B', '-m', 'salmonpy.session_notes', 'compare-reports',
                       str(note), str(before), str(after)]
            original = notes.read(note)
            result = subprocess.run(command, check=True, capture_output=True, encoding='utf-8')
            updated = notes.read(note)
            self.assertTrue(updated.startswith(original))
            self.assertIn(result.stdout.strip(), updated)
            for field in ('/recorded_conditions/grid~1N', 'A = [16, 16, 16]', 'B = [20, 20, 20]',
                          'A = null', 'B = 未記載', '/conditions_correspondence_verified', 'accuracy/0'):
                self.assertIn(field, updated)
            self.assertNotIn('/recorded_conditions/same', updated)
            self.assertNotIn('B の図の描画内容', updated)
            _, _, checks = notes.resume(note)
            self.assertEqual(checks, [(str(before.resolve()), 'OK'), (str(after.resolve()), 'OK')])
            for source in (before, after):
                self.assertIn(sha256(source.read_bytes()).hexdigest(), updated)
            after.write_text('{}', encoding='utf-8')
            result = subprocess.run(command, capture_output=True, encoding='utf-8')
            self.assertEqual(result.returncode, 1)
            self.assertEqual(notes.read(note), updated)
            self.assertEqual(notes.resume(note)[2][-1][1], 'SHA256 or size mismatch')

            for invalid in (
                '{"id":"mock","recorded_conditions":{"dt":1,"dt":2}}',
                '{"id":"mock","recorded_conditions":{"dt":1e999}}',
            ):
                after.write_text(invalid, encoding='utf-8')
                result = subprocess.run(command, capture_output=True, encoding='utf-8')
                self.assertEqual(result.returncode, 1)
                self.assertEqual(notes.read(note), updated)

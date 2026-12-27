"""Synthetic series comparison without a solver or scheduler."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from salmonpy import session_notes, session_series
from salmonpy.outputs import save_research_record


@skipUnless(os.name == 'posix', 'Session notebooks require POSIX file locking')
class SessionSeries(TestCase):
    def fixture(self, root, label, *, values=(1., 2., 3.), axis=(0., 1., 2.), change=None, tamper=False):
        data = root / f'{label}.npz'
        np.savez(data, t=axis, j=values, f=(1., 2., 3.), s=values)
        common = {
            'axis_reference': 'pulse onset', 'component': 'x',
            'analysis_window': {'start': 0, 'end': 2, 'unit': 'fs', 'reference': 'pulse onset'},
        }
        current = dict(common, axis='t', value='j', axis_quantity='time', quantity='current')
        spectrum = dict(common, axis='f', value='s', axis_quantity='frequency', quantity='amplitude',
                        processing={'transform': 'FFT', 'window_function': 'Hann', 'normalization': 'unitary'})
        arrays = {name: {'artifact': 'vectors', 'array': name, 'unit': unit}
                  for name, unit in [('t', 'fs'), ('j', 'A'), ('f', 'THz'), ('s', 'A')]}
        if change is not None:
            change(current, arrays)
        conditions = {'session_series': {'current': current, 'spectrum': spectrum}}
        results = {'arrays': arrays}
        evidence = root / f'{label}-evidence.json'
        save_research_record(evidence, material={'id': 'synthetic'}, conditions=conditions,
                             results=results, convergence={}, cost={}, outcome='completed',
                             artifacts={'vectors': data})
        report = root / f'{label}-report.json'
        report.write_text(json.dumps({
            'id': label, 'recorded_conditions': conditions, 'results': results,
            'evidence_record': evidence.name, 'manifest_sha256': sha256(evidence.read_bytes()).hexdigest(),
        }), encoding='utf-8')
        if tamper:
            data.write_bytes(b'changed')
        return report, data

    @skipUnless(find_spec('matplotlib'), 'Matplotlib optional plotting dependency')
    def test_plots_and_provenance_round_trip(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            a, data_a = self.fixture(root, 'a')
            b, data_b = self.fixture(root, 'b', values=(3., 1., 3.))
            note = session_notes.create(root, '比較', '合成配列')
            with (patch.object(session_series, '_plot', wraps=session_series._plot) as plot,
                  redirect_stdout(StringIO())):
                self.assertEqual(session_notes.main(['compare-series', str(note), str(a), str(b)]), 0)
            for call in plot.call_args_list:
                np.testing.assert_array_equal(call.args[5], [2., -1., 0.])
            _, body, checks = session_notes.resume(note)
            self.assertEqual(body.count('!['), 4)
            self.assertIn('[current overlay](', body)
            self.assertNotIn('current-overlay.png', body)
            self.assertEqual(len(list(note.with_suffix('.assets').glob('*.png'))), 4)
            self.assertTrue(all(status == 'OK' for _, status in checks))
            for source in (a, b, data_a, data_b):
                self.assertIn(sha256(source.read_bytes()).hexdigest(), body)
            self.assertIn('analysis_window', body)

    def test_incompatible_metadata_axes_and_modified_source(self):
        cases = [
            {'change': lambda spec, arrays: arrays['j'].update(unit='mA')},
            {'change': lambda spec, arrays: spec.update(component='y')},
            {'change': lambda spec, arrays: spec.update(analysis_window={
                'start': 1, 'end': 2, 'unit': 'fs', 'reference': 'pulse onset'})},
            {'change': lambda spec, arrays: spec.pop('axis_reference')},
            {'axis': (0., 1., 2.1)},
            {'tamper': True},
        ]
        reasons = ('value_unit', 'component', 'analysis_window', 'axis_reference', '軸の標本点', 'SHA256')
        for index, kwargs in enumerate(cases):
            with self.subTest(index=index), TemporaryDirectory() as folder:
                root = Path(folder)
                a, _ = self.fixture(root, 'a')
                b, _ = self.fixture(root, 'b', **kwargs)
                note = session_notes.create(root, '比較', '合成配列')
                with patch.object(session_series, '_plot', return_value=()) as plot:
                    body, count = session_series.append_series_comparison(note, a, b)
                self.assertIn(reasons[index], body)
                self.assertIn('比較不可', session_notes.read(note))
                self.assertEqual(count, 0 if kwargs.get('tamper') else 1)
                self.assertTrue(all(call.args[1] == 'spectrum' for call in plot.call_args_list))

    def test_report_and_evidence_metadata_must_match(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            a, _ = self.fixture(root, 'a')
            b, _ = self.fixture(root, 'b')
            report = json.loads(b.read_text(encoding='utf-8'))
            report['recorded_conditions']['session_series']['current']['component'] = 'y'
            b.write_text(json.dumps(report), encoding='utf-8')
            note = session_notes.create(root, '比較', '合成配列')
            with patch.object(session_series, '_plot') as plot:
                body, count = session_series.append_series_comparison(note, a, b)
            self.assertEqual(count, 0)
            plot.assert_not_called()
            self.assertIn('report series metadata differs from evidence record', body)
            self.assertIn('比較不可（B）', session_notes.read(note))

"""K-point reports retain full current spectra without adopting a mesh."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from copy import deepcopy

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'optional plotting dependency')
class KSpectrumFiguresTests(unittest.TestCase):
    def report(self, *, samples=64):
        time = np.arange(samples)*.1
        signal = np.sin(2*np.pi*3*np.arange(samples)/samples)
        trials = []
        for index, scale in enumerate((1., 2.)):
            trials.append({'index': index, 'kmesh': [2+2*index]*3, 'status': 'complete',
                           'selected_dt_au': .1,
                           'current': np.stack((scale*signal, .5*scale*signal, np.zeros(samples)), axis=1).tolist(),
                           'comparison': None})
        return {'schema': 'salmonpy.current-k-report/1', 'material_id': 'synthetic-signal',
                'selected_kmesh': [2, 2, 2], 'rtol': .05, 'trials': trials}

    def test_default_k_report_contains_linear_log_spectra_and_arrays(self):
        from salmonpy.convergence import write_convergence_report
        report = self.report()
        original = deepcopy(report)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'figures'
            write_convergence_report(report, target)
            self.assertTrue((target/'current-spectra.png').is_file(), 'spectrum figure missing')
            with np.load(target/'current-spectra.npz', allow_pickle=False) as data:
                self.assertEqual(data['spectra'].shape[0], 2)
                np.testing.assert_allclose(data['spectra'][1], 2*data['spectra'][0])
                peak = int(np.argmax(np.abs(data['spectra'][0, :, 0])))
                self.assertAlmostEqual(data['omega_au'][peak], 2*np.pi*3/(64*.1))
            summary = json.loads((target/'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['spectrum']['status'], 'saved')
            self.assertFalse(summary['physical_accuracy_certified'])
        self.assertEqual(report, original)

    def test_explicit_common_window_and_frequency_range_are_recorded(self):
        from salmonpy.convergence import write_convergence_report
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'figures'
            write_convergence_report(self.report(), target, spectrum_window='none',
                                     spectrum_time_range_au=(.5, 5.),
                                     spectrum_frequency_range_au=(0., 10.))
            settings = json.loads((target/'summary.json').read_text(encoding='utf-8'))['spectrum']
            self.assertEqual(settings['window'], 'none')
            self.assertEqual(settings['requested_time_range_au'], [.5, 5.])
            self.assertEqual(settings['requested_frequency_range_au'], [0., 10.])

    def test_incompatible_time_grids_do_not_silently_resample(self):
        from salmonpy.convergence import write_convergence_report
        report = self.report()
        report['trials'][1]['selected_dt_au'] = .2
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'figures'
            write_convergence_report(report, target)
            summary = json.loads((target/'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['spectrum']['status'], 'unavailable')
            self.assertFalse((target/'current-spectra.png').exists())
            self.assertTrue((target/'currents.png').is_file())
            self.assertEqual(json.loads((target/'report.json').read_text(encoding='utf-8')), report)

    def test_bad_options_are_refused_before_creating_output(self):
        from salmonpy.convergence import write_convergence_report
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'figures'
            with self.assertRaises(ValueError):
                write_convergence_report(self.report(), target, spectrum_window='invented')
            self.assertFalse(target.exists())


class SpectrumConfigurationTests(unittest.TestCase):
    def test_bad_sample_spectrum_options_are_rejected_during_preparation(self):
        from salmonpy.examples._inputs import read_example
        from salmonpy.examples.tddft_convergence import _conditions
        config = read_example('tddft_convergence')['parameters']
        config['spectrum_options'] = {'window': 'invented'}
        with self.assertRaises(ValueError):
            _conditions(config, None)

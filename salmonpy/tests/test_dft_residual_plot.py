"""Installed full suite checks the actual optional renderer with synthetic data."""
import importlib.util
import json
import unittest
from unittest.mock import patch

from test_research_dft_result import DFTResultFixture


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'requires the plot extra')
class ResidualPlotTests(DFTResultFixture):
    def test_residual_png_and_csv(self):
        # Font discovery may use platform helpers. Finish it outside launch guards.
        import matplotlib.backends.backend_agg
        from matplotlib.image import imread

        result = self.run_gs_entry()
        with patch('subprocess.run') as run, patch('subprocess.Popen') as start:
            outcome = self.finish(result)
        run.assert_not_called()
        start.assert_not_called()
        self.assertNotIn('residual_plot', outcome['missing_diagnostics'])
        self.assertNotIn('residuals', outcome['missing_diagnostics'])
        report = self.root / 'final-diagnostics' / 'residuals'
        data = json.loads((report / 'report.json').read_text(encoding='utf-8'))
        self.assertEqual(data['plot_status'], 'saved')
        self.assertEqual((report / 'residuals.csv').read_text(encoding='utf-8').splitlines(),
                         ['iteration,residual,threshold', '1,0.1,1e-09'])
        image = imread(report / 'residuals.png')
        self.assertGreater(image[:, :, :3].max(), image[:, :, :3].min())

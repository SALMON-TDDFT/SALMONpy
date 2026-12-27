import unittest
from salmonpy.examples.mpi_mixed_native import _field_layout


class FieldShapeTests(unittest.TestCase):
    def test_default_and_expanded_centered_points(self):
        grid,points=_field_layout((40,40,40))
        self.assertEqual(grid.counts,(40,40,40))
        self.assertEqual(points,{10:(19,20,20),20:(20,20,20)})
        large,points=_field_layout((96,80,64))
        self.assertEqual(large.counts,(96,80,64))
        self.assertEqual(points,{10:(47,40,32),20:(48,40,32)})
        for p in points.values():
            self.assertEqual(tuple(large.coordinates[d][p[d]] for d in range(3)),(-1.,1.,1.) if p[0]==47 else (1.,1.,1.))

    def test_reject_invalid_fixture_shapes(self):
        for value in ((39,40,40),(41,40,40),(40,40),(40,40,True),(40.,40,40)):
            with self.subTest(value=value),self.assertRaises(ValueError):_field_layout(value)

    def test_clock_failure_is_diagnostic_only(self):
        from unittest.mock import patch
        from salmonpy.examples.mpi_mixed_native import _clock
        with patch('salmonpy.examples.mpi_mixed_native.time.perf_counter',side_effect=OSError('clock')):
            self.assertIsNone(_clock())
        with patch('salmonpy.examples.mpi_mixed_native.time.perf_counter',return_value=float('nan')):
            self.assertIsNone(_clock())


class MixedInputTests(unittest.TestCase):
    def test_export_ends_before_solver_or_mpi(self):
        import contextlib
        import io
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from salmonpy.examples.mpi_mixed_native import main
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'conditions.json'
            with patch('sys.argv', ['example', '--write-input', str(target)]), \
                    patch('ctypes.CDLL', side_effect=AssertionError('loaded library')), \
                    patch('subprocess.Popen', side_effect=AssertionError('launched process')), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as done:
                    main()
            self.assertEqual(done.exception.code, 0)
            record = json.loads(target.read_text(encoding='utf-8'))
            self.assertEqual(record['example'], 'mpi_mixed_native')
            self.assertEqual(record['parameters']['field']['source']['pulse']['omega'], 20.)

    def test_changed_models_propagate_and_reject_typographical_errors(self):
        import copy
        import numpy as np
        from salmonpy.examples._inputs import read_example
        from salmonpy.examples.mpi_mixed_native import _sample_models
        cfg = read_example('mpi_mixed_native')['parameters']
        original = copy.deepcopy(cfg)
        cfg['field']['spacing'] = [2.1, 2., 2.]
        cfg['field']['ld_materials'][0]['parameters']['damping'] = [3.]
        cfg['field']['source']['pulse']['polarization'] = [1., 0., 0.]
        cfg['field']['source']['axis'] = 2
        cfg['field']['source']['pulse']['amplitude'] = .002
        cfg['sbe']['momentum_real'][0][1][2][0] = .4
        cfg['sbe']['momentum_real'][1][0][2][0] = .4
        cfg['sbe']['correction_order'] = 1
        before = copy.deepcopy(cfg)
        calculation, points, materials, sbe = _sample_models(cfg, (40, 40, 40), .003, 128)
        self.assertEqual(calculation.geometry.grid.spacing, (2.1, 2., 2.))
        self.assertEqual(calculation.source.pulse.amplitude, .002)
        self.assertEqual(calculation.source.pulse.polarization, (1., 0., 0.))
        np.testing.assert_array_equal(materials['drude'].config.damping, [3.])
        self.assertEqual(sbe.momentum[0, 1, 2, 0], .4)
        self.assertEqual(sbe.correction_order, 1)
        self.assertEqual(cfg, before)
        bad = copy.deepcopy(original)
        bad['field']['ld_materials'][0]['parameters']['dampng'] = [2.]
        with self.assertRaises(TypeError):
            _sample_models(bad, (40, 40, 40), .003, 128)
        bad = copy.deepcopy(original)
        bad['sbe']['correction_orde'] = 1
        with self.assertRaises(TypeError):
            _sample_models(bad, (40, 40, 40), .003, 128)
        bad = copy.deepcopy(original)
        bad['field']['ld_materials'][1]['id'] = 'drude'
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            _sample_models(bad, (40, 40, 40), .003, 128)

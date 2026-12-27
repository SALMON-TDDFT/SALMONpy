"""One GS-free Fortran contract covers charge, work, ownership and rejection."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest


class SelfCoulombTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gfortran'), 'explicit Fortran check requires gfortran')
    def test_synthetic_polarization_contract(self):
        import salmonpy
        package = Path(salmonpy.__file__).resolve().parent
        root = package.parent
        if not (root/'tools/test_self_coulomb.py').is_file():
            root = package/'_runtime_source'
        script = root/'tools/test_self_coulomb.py'
        spec = importlib.util.spec_from_file_location('self_coulomb_validation', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/'validation'
            module.run(output)
            self.assertIn('SELF_COULOMB PASS', (output/'validation.log').read_text(encoding='utf-8'))
            report = json.loads((output/'validation.json').read_text(encoding='utf-8'))
            cases = report['source_resolution']
            self.assertEqual(len(cases), 15)
            exact = [c for c in cases if c['coarse_to_fine_spacing'] == .5]
            self.assertTrue(all(c['dipole_relative_error'] < 1e-12 for c in exact))
            unresolved = [c for c in cases if c['coarse_to_fine_spacing'] == 8.]
            self.assertTrue(all(c['dipole_relative_error'] < 1e-12 for c in unresolved))
            self.assertTrue(all(c['dipole_relative_error'] < 1e-12 for c in cases))
            self.assertTrue(all(c['uniform_field_absolute_error'] < 1e-12 for c in cases))
            self.assertTrue(all(c['power_adjoint_error'] < 1e-12 for c in cases))
            self.assertTrue(all(c['charge_moment_identity_error'] < 1e-12 for c in cases))
            self.assertTrue(all(c['total_charge_error'] < 1e-12 for c in cases))
            for name in ('charge_continuity_error', 'uniform_H_absolute_error', 'magnetic_curl_error'):
                self.assertTrue(all(c[name] < 1e-12 for c in cases), name)

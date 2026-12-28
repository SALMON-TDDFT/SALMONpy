"""No solver or MPI launch required."""
import io
import sys
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from salmonpy.check import diagnose, main
from salmonpy.preparation import prepare_inputs
from salmonpy.builtin_materials import builtin_material_registry


class Diagnostics(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, decision):
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(list(map(str, args))), int(decision == 'reject'))
        report = json.loads(stream.getvalue())
        self.assertEqual(report['decision'], decision, report)
        self.assertFalse(report['execution_authorized'] or report['solver_started'])
        if decision == 'reject':
            self.assertTrue(report['hint'] and report['errors'])
        return report

    def test_job_and_resources(self):
        job = self.root/'test.py'
        job.write_text('raise AssertionError()', encoding='utf-8')
        self.cli('job', job, decision='allow')
        job.write_text('def bad():\n    hashlib.sha256()\n    import hashlib\n', encoding='utf-8')
        self.cli('job', job, decision='reject')
        with patch('salmonpy.local_mpi.inside_mpi', return_value=False):
            self.cli('mpi', 2, '--cores', 1, decision='reject')
            self.cli('mpi', 1, '--cores', 1, '--cmd', sys.executable, '-m', 'foo', decision='warn')
        self.cli('runtime', self.root, decision='reject')

    def test_film(self):
        path = self.root/'film.json'
        data = dict(grids_nm=[20,10,5], dt_fs=.008, duration_fs=36, pulse_fs=8,
                    wavelength_nm=600, thickness_nm=120, material='a',
                    models={'a':dict(plasma_eV=5,resonance_eV=4,damping_eV=.45)})
        with patch('salmonpy._preflight.load_runtime') as load:
            load.return_value.sha256 = 'a'*64
            for edits in [dict(dt_fs=.1), dict(material='b'), dict(thickness_nm=121),dict(typo=True)]:
                path.write_text(json.dumps(data | edits), encoding='utf-8')
                self.cli('film', self.root, path, decision='reject')
            path.write_text('{"dt_fs":1,'+json.dumps(data)[1:], encoding='utf-8')
            self.cli('film', self.root, path, decision='reject')
            load.assert_not_called()
            path.write_text(json.dumps(data), encoding='utf-8')
            self.cli('film', self.root, path, decision='allow')

    def test_pinned_bundle(self):
        import hashlib
        recipe = {'schema':'salmonpy.materials/1','materials':{'layer':dict(
            backend='salmonpy.ld',model='ld',parameters=dict(units='atomic_gaussian',
            plasma_frequency=1.,strength=[1.],resonance=[2.],damping=[.1]))}}
        bundle = self.root/'bundle'
        prepare_inputs(recipe, bundle, registry=builtin_material_registry(),
                       base_directory=self.root, files={})
        path = bundle/'materials.json'
        self.cli('materials', path, decision='allow')
        pin = hashlib.sha256((bundle/'manifest.json').read_bytes()).hexdigest()
        args = ('bundle', bundle, '--manifest-sha256', pin)
        self.cli(*args, decision='allow')
        path.write_text('{}', encoding='utf-8')
        self.cli(*args, decision='reject')
        self.assertFalse(diagnose('checkpoint', directory=bundle)['execution_authorized'])

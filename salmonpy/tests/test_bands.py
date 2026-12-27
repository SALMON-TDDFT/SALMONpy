import tempfile
import unittest
import importlib.util
from pathlib import Path
import numpy as np
from salmonpy.bands import BandStructure

class BandsTest(unittest.TestCase):
    def test_blocks_and_spins(self):
        text = ('Number_of_Bands: 2\nNumber_of_kpt_in_each_block: 1\nNumber_of_blocks: 2\n'
                '1 9 9 9 0 0 0\n1 1 -1 -2\n1 2 3 4\n'
                '2 9 9 9 .3 .4 0\n1 1 -3 -4\n1 2 5 6\n')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'band.dat';p.write_text(text, encoding='utf-8')
            b=BandStructure.from_salmon(p)
            np.testing.assert_allclose(b.distance,[0,.5])
            self.assertEqual(b.energies.shape,(2,2,2))
            self.assertEqual(b.energies[1,0,1],-4)
            with self.assertRaises(ValueError): b.energies.setflags(write=True)
            p.write_text(text.rsplit('\n',2)[0], encoding='utf-8')
            with self.assertRaises(ValueError): BandStructure.from_salmon(p)
    def test_invalid_data(self):
        with self.assertRaises(ValueError): BandStructure([[0,0,0],[1,0,0]], [[[float('nan')]],[[1]]])
    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "optional plot dependency")
    def test_plot(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        b=BandStructure([[0,0,0],[1,0,0]], [[[1]],[[2]]])
        ax=b.plot(reference_ev=1,ticks=[(0,'Γ'),(1,'X')])
        self.assertAlmostEqual(ax.lines[0].get_ydata()[0],26.211386245988)
        plt.close(ax.figure)
        with self.assertRaises(ValueError): b.plot(reference_ev=0,ticks=[(2,'X')])

class BandResearchTests(unittest.TestCase):
    def test_saved_band_run_exports_without_energy_reference_changes(self):
        import json
        from salmonpy.bands import BandRun, BandPath
        from salmonpy.outputs import save_arrays
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bands = BandStructure([[0,0,0],[.5,0,0]], [[[-1.]],[[2.]]])
            path = BandPath([[0,0,0],[.5,0,0]], [1], ['G','X'])
            import hashlib
            from unittest.mock import patch
            raw_directory = root/'native'
            raw_directory.mkdir()
            input_file = raw_directory/'band-input.inp'
            input_file.write_text('synthetic saved band input', encoding='utf-8')
            input_bytes = input_file.read_bytes()
            (raw_directory/'stdout.log').write_text('synthetic log', encoding='utf-8')
            record = {'input_sha256': hashlib.sha256(input_bytes).hexdigest(),
                      'schema':'salmonpy.band-run/1','status':'complete',
                      'fractional_kpoints':[[0,0,0],[.5,0,0]],'tolerance_Ha':1e-5,'bands':1}
            (root/'band-run.json').write_text(json.dumps(record), encoding='utf-8')
            archive = save_arrays(root/'result', {'energies':bands.energies,'k_cartesian':bands.k_cartesian},
                                 metadata={**record,'units':{'energies':'Hartree','k_cartesian':'bohr^-1'}})
            before = (archive.directory/'arrays.npz').read_bytes()
            data = BandRun(root,bands,path).research_record_data()
            self.assertEqual(data['results']['arrays']['energies']['unit'], 'Hartree')
            self.assertEqual(data['convergence']['status'], 'not-assessed')
            self.assertIn('band_run_manifest', data['artifacts'])
            np.testing.assert_array_equal(archive.array('energies'), bands.energies)
            self.assertEqual(before,(archive.directory/'arrays.npz').read_bytes())
            manifest = root/'band-run.json'
            original_manifest = manifest.read_text(encoding='utf-8')
            with patch('subprocess.Popen', side_effect=AssertionError('export must not run a solver')):
                for key, value in (('schema', 'unknown'), ('status', 'started'),
                                   ('status', 'failed'), ('bands', 2),
                                   ('fractional_kpoints', [[0., 0., 0.]])):
                    changed = dict(record)
                    changed[key] = value
                    manifest.write_text(json.dumps(changed), encoding='utf-8')
                    with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                        BandRun(root,bands,path).research_record_data()
                    self.assertEqual(before, (archive.directory/'arrays.npz').read_bytes())
                manifest.write_text(original_manifest, encoding='utf-8')
                input_file.write_text('changed input', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    BandRun(root,bands,path).research_record_data()
                input_file.write_bytes(input_bytes)
                payload = archive.directory/'arrays.npz'
                payload.write_bytes(b'broken')
                with self.assertRaises(ValueError):
                    BandRun(root,bands,path).research_record_data()
                payload.write_bytes(before)
                (raw_directory/'stdout.log').unlink()
                repaired = BandRun(root,bands,path).research_record_data()
                self.assertNotIn('band:stdout.log', repaired['artifacts'])
                self.assertIn('band:band-input.inp', repaired['artifacts'])
                self.assertEqual(repaired['results']['arrays']['energies']['unit'], 'Hartree')
                self.assertEqual(repaired['convergence']['status'], 'not-assessed')
                np.testing.assert_array_equal(archive.array('energies'), bands.energies)
                self.assertEqual(before, payload.read_bytes())

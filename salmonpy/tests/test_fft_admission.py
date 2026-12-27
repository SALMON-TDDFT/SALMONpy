"""Synthetic preflight only. Never load a solver or initialize MPI."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from salmonpy import research
from salmonpy._exchange_estimate import decision
from salmonpy._hybrid_preflight import audit
from salmonpy.dft import DFT, Pseudopotential, SymmetryOperations
from salmonpy.errors import InputError
from salmonpy import _exchange_estimate


def sample(algo='auto', mode='off', sym='n'):
    return f"""&calculation theory='tddft_response' /
&system nstate=16,nelec=32,yn_periodic='y',al=10,10,10,yn_symmetry='{sym}' /
&functional xc='hse06',exx_k_algorithm='{algo}',exx_factor_mode='{mode}' /
&propagation propagator='hse_taylor4' /
&kgrid num_kgrid=4,4,4 /
&parallel nproc_k=8,nproc_ob=1,nproc_rgrid=1,1,1 /
"""


def case(method='auto', mode='off'):
    return sample(algo=method, mode=mode, sym='n') + '&rgrid num_rgrid=8,8,8 /\n'


class FFTAdmission(unittest.TestCase):
    def test_representative_rows_only(self):
        row = _exchange_estimate.layout(16, 4, 16, 'z', 12)
        legacy = _exchange_estimate.layout(16, 4, 16, 'z', 12, column_groups=3)
        self.assertEqual((row['column_groups'], row['stars'], row['group']), (1, 12, 32))
        self.assertEqual(row['kfft_fft'], 164 * 4096)
        self.assertEqual(row['kfft_traffic_MiB'], 1207.5)
        self.assertEqual(legacy['kfft_traffic_MiB'], 1211.424560546875)
        # Both layouts have a calibration at this mesh.
        for groups, extrapolated in ((1, False), (3, False)):
            sample16 = _exchange_estimate.layout(16, 4, 16, 'z', 16, column_groups=groups)
            report = _exchange_estimate.estimate(sample16, _exchange_estimate.PROFILE)
            self.assertEqual(report['extrapolated'], extrapolated)
        self.assertEqual(_exchange_estimate.layout(16, 4, 16, 'z', 1)['kfft_traffic_MiB'], 0)
        with self.assertRaises(ValueError):
            _exchange_estimate.layout(16, 4, 16, 'z', 12, column_groups=0)

    def test_default_row_profile(self):
        for name,expected in [('cubic','pair'),('z','kfft')]:
            row = _exchange_estimate.layout(12,4,16,name,16)
            report = _exchange_estimate.estimate(row, _exchange_estimate.PROFILE)
            self.assertEqual(report['method'],expected)
            self.assertIn('groups=1',report['scope'])
            self.assertFalse(report['extrapolated'])
        row = _exchange_estimate.layout(12,4,32,'cubic',16)
        self.assertEqual(_exchange_estimate.estimate(row,_exchange_estimate.PROFILE)['decision'],'ask_user')
        self.assertEqual(_exchange_estimate.estimate(row,_exchange_estimate.PROFILE,'kfft')['decision'],'explicit')
        for n,b,p in [(16,32,16),(12,16,12),(12,64,16)]:
            row = _exchange_estimate.layout(n,4,b,'z',p)
            self.assertTrue(_exchange_estimate.estimate(row,_exchange_estimate.PROFILE)['extrapolated'])

    def test_inclusive_threshold(self):
        for k,p in [(10,11),(11,10),(1,1)]:
            self.assertEqual(decision(k,p), (None,'ask_user'))
        self.assertEqual(decision(10,11.001), ('kfft','recommended'))
        self.assertEqual(decision(11.001,10), ('pair','recommended'))
        self.assertEqual(decision(1,10,'pair'), ('pair','explicit'))

    def test_effective_input_only(self):
        self.assertEqual(audit(case()), 'hse06')
        with self.assertRaisesRegex(InputError, 'Ask the user'):
            audit(case(), layout=(8,1,1,1,1))
        for algo in ('reference','pair'):
            report = {}
            audit(case(algo), final=True, report=report)
            self.assertEqual(report['exchange_estimate']['method'], algo)
        report = {}
        audit(case(mode='learned'), final=True, report=report)
        self.assertEqual(report['exchange_estimate']['decision'], 'ace_requires_auto')
        with self.assertRaises(InputError):
            audit(case('orbits'), final=True)

    @unittest.skipUnless(os.name == 'posix', 'Research writes require POSIX locking')
    def test_real_snapshot_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'study'
            research.prepare(root, task_id='research_crystal_workflow', purpose='Synthetic FFT review')
            file = Path(tmp)/'inputfile'
            for method,status in [('auto','failed'),('pair','passed')]:
                file.write_text(case(method), encoding='utf-8')
                research.propose(root, {'cases':['mock']}, files=[file])
                result = research.inspect(root)
                self.assertEqual(result['status'],status)
                row = result['checks']['snapshot_files'][0]['exchange_estimate']
                self.assertEqual(row['decision'],'ask_user' if method=='auto' else 'explicit')
                self.assertGreater(row['kfft_peak_MiB'],0)
                self.assertGreater(row['pair_traffic_MiB'],0)

    def test_static_snapshot_without_ledger(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/'proposals'/'mock'/'files'
            folder.mkdir(parents=True)
            (folder/'gs.inp').write_text(case(), encoding='utf-8')
            item = {'name': 'files/gs.inp'}
            report = {'checks': {'snapshot_files': [item]}, 'errors': [], 'status': 'passed'}
            research._inspect_hybrid_snapshots(root, {'id': 'mock'}, report)
            self.assertEqual(report['status'], 'failed')
            self.assertEqual(item['exchange_estimate']['decision'], 'ask_user')

    def test_retained_subgroup(self):
        ops = (Path(_exchange_estimate.__file__).parent/'symmetry_data/diamond.dat').read_bytes()
        text = sample(mode='off',sym='yyn') + '&rgrid num_rgrid=12,12,12 /\n'
        with self.assertRaisesRegex(InputError,'sym.dat'):
            audit(text,final=True)
        report = {}
        audit(text,final=True,operations=ops,report=report)
        self.assertEqual(report['exchange_estimate']['group'],32)
        with self.assertRaises(InputError):
            audit(text.replace("'auto'","'pair'"),final=True,operations=ops)

    def test_crystal_pair(self):
        ops = (Path(_exchange_estimate.__file__).parent/'symmetry_data/diamond.dat').read_bytes()
        text = sample('crystal_pair', sym='yyn') + '&rgrid num_rgrid=12,12,12 /\n'
        report = {}
        audit(text, final=True, operations=ops, report=report)
        self.assertEqual(report['exchange_estimate']['method'], 'pair')
        self.assertEqual(report['exchange_estimate']['decision'], 'explicit')
        for old, new in [('yyn','n'), ('hse06','pbe0'), ('hse06','lda'), ('4,4,4','4,4,2'), ("'off'","'strict'")]:
            with self.subTest(new=new), self.assertRaises(InputError):
                audit(text.replace(old,new), final=True, operations=ops)

    def test_crystal_pair_k8(self):
        ops = (Path(_exchange_estimate.__file__).parent/'symmetry_data/diamond.dat').read_bytes()
        text = sample('crystal_pair', 'learned', 'yyn') + '&rgrid num_rgrid=12,12,12 /\n'
        for theory in ('tddft_response', 'tddft_pulse'):
            report = {}
            audit(text.replace('tddft_response', theory), final=True, operations=ops, report=report)
            self.assertEqual(report['exchange_estimate']['method'], 'pair')
        for old, new in [('tddft_response','dft'), ('hse_taylor4','hse_ptcn'), ('crystal_pair','orbits'),
                         ("'learned'", "'learned',exx_factor_exact_interval=4"),
                         ("'learned'", "'learned',hse_sr_tolerance=1e-5"),
                         ("'learned'", "'learned',exx_pair_screening='on'")]:
            with self.subTest(new=new), self.assertRaises(InputError):
                audit(text.replace(old,new), final=True, operations=ops)

    def test_generated_gs_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'Si_rps.dat'
            path.write_bytes(b'mock')
            pseudo = Pseudopotential.from_file(path,atomic_number=14,local_channel=2)
            model = DFT([14],np.eye(3)*10,np.zeros((1,3)),[pseudo],32,16,
                        (8,)*3,(4,)*3,xc='hse06',exx_k_algorithm='pair')
            text = model.input_text()
            self.assertIn("exx_k_algorithm='pair'",text)
            audit(text,final=True)
            from dataclasses import replace
            ops = np.loadtxt(Path(_exchange_estimate.__file__).parent/'symmetry_data/diamond.dat')
            sym = SymmetryOperations(ops.reshape(-1,3,4), directions='yyn')
            model = replace(model, symmetry=sym, exx_k_algorithm='crystal_pair')
            self.assertIn("exx_k_algorithm='crystal_pair'", model.input_text())
            audit(model.input_text(), final=True, operations=sym.data)

    def test_cli_and_override(self):
        import json
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/'inputfile'
            for method,code in [('auto',2),('pair',0)]:
                file.write_text(case(method), encoding='utf-8')
                run = subprocess.run([sys.executable,'-m','salmonpy._hybrid_preflight',str(file)],
                                     capture_output=True, encoding='utf-8')
                self.assertEqual(run.returncode,code,run.stderr)
                estimate = json.loads(run.stdout)['exchange_estimate']
                self.assertEqual(estimate['method'], None if code else 'pair')
                self.assertLessEqual(estimate['gap_percent'],10)
                self.assertEqual(file.read_text(encoding='utf-8'),case(method))

    def test_estimate_after_layout_and_grid_checks(self):
        report = {}
        text = case().replace('8,8,8','8,8,12')
        audit(text,final=True,report=report)
        self.assertEqual(report['exchange_estimate']['decision'],'outside_profile')
        with self.assertRaisesRegex(InputError,'decomposition'):
            audit(case('pair'),layout=(4,1,1,1,1))
        report = {}
        audit(case().replace('8,8,8','12,12,12'),final=True,report=report)
        self.assertEqual(report['exchange_estimate']['decision'],'recommended')

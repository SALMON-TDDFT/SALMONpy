"""Synthetic namelists. No native execution or research data."""
import os
import tempfile
from pathlib import Path
import unittest

from salmonpy._hybrid_preflight import audit
from salmonpy.errors import InputError


def sample(xc='hse06', algo='auto', mode='learned', sym='yyy', extra='', prop='hse_taylor4'):
    return f"""&calculation theory='tddft_response' /
&system nstate=16,nelec=32,yn_symmetry='{sym}' /
&functional xc='{xc}',exx_k_algorithm='{algo}',exx_factor_mode='{mode}'{extra} /
&propagation propagator='{prop}',yn_predictor_corrector='y' /
&kgrid num_kgrid=4,4,4 /
&parallel nproc_k=8,nproc_ob=1,nproc_rgrid=1,1,1 /
"""


class HybridTests(unittest.TestCase):
    def test_effective_options(self):
        for xc in ('hse06', 'pbe0', 'b3lyp', 'b3lyp3', 'b3lyp5', 'hyb_gga_xc_cam_b3lyp'):
            with self.subTest(xc=xc):
                self.assertEqual(audit(sample(xc, mode='off'), final=True), xc)
                with self.assertRaises(InputError):
                    audit(sample(xc, 'orbits'))
        self.assertEqual(audit(sample(), layout=(8, 1, 1, 1, 1)), 'hse06')
        audit(sample('pbe0', extra=",pbe0_rsh_file='range.dat'"))
        cn = sample(prop='hse_ptcn', extra=',exx_factor_exact_interval=1')
        audit(cn.replace("yn_predictor_corrector='y'", "yn_predictor_corrector='n'"))
        audit(cn.replace(",yn_predictor_corrector='y'", ""))
        with self.assertRaises(InputError):
            audit(cn)
        audit(sample().replace("propagator='hse_taylor4',", ""))
        audit(sample(mode='off', sym='n', algo='pair'))
        audit(sample(mode='off', algo='orbits'))
        with self.assertRaises(InputError):
            audit(sample(extra=",exx_k_algorithm='ORBITS'"))
        with self.assertRaises(InputError):
            audit(sample(), layout=(4, 2, 1, 1, 1))

    def test_conflicts(self):
        for text in [sample(sym='yes'),
                     sample(mode='off', algo='orbits').replace('tddft_response', 'dft_md'),
                     sample('pbe0', mode='off', algo='pair', sym='n').replace(
                         'yn_symmetry=', "yn_spinorbit='y',yn_symmetry="),
                     sample('pbe0'), sample(prop='hse_ptcn'), sample(algo='unknown'),
                     sample(mode='strict', algo='pair'), sample(mode='off', algo='pair'),
                     sample(mode='off', algo='orbits', sym='n'),
                     sample(mode='off', algo='orbits', extra=',hse_q_reduction=1,2,1'),
                     sample().replace('nproc_ob=1', 'nproc_ob=2'),
                     sample().replace('nproc_k=8', 'nproc_k=65'),
                     sample().replace("yn_symmetry=", "yn_spinorbit='y',yn_symmetry=")]:
            with self.subTest(text=text), self.assertRaises(InputError):
                audit(text, final=True)

    def test_snapshot_checks_without_ledger_writes(self):
        from salmonpy import research
        with tempfile.TemporaryDirectory() as tmp:
            name = 'files/inputfile'
            file = Path(tmp) / 'proposals' / 'mock' / name
            file.parent.mkdir(parents=True)
            for algo, status in [('auto', 'passed'), ('orbits', 'failed')]:
                file.write_text(sample(algo=algo), encoding='utf-8')
                item = {'name': name}
                report = {'checks': {'snapshot_files': [item]}, 'errors': [], 'status': 'passed'}
                research._inspect_hybrid_snapshots(Path(tmp), {'id': 'mock'}, report)
                self.assertEqual(report['status'], status)
                if status == 'passed':
                    self.assertTrue(item['final_layout'])
                    self.assertEqual(item['xc'], 'hse06')
                else:
                    self.assertEqual(report['errors'][0]['phase'], 'hybrid')

    @unittest.skipUnless(os.name == 'posix', 'Research writes require POSIX locking')
    def test_snapshot_refuses_after_override(self):
        from salmonpy import research
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'study'
            research.prepare(root, task_id='research_crystal_workflow', purpose='Synthetic admission')
            file = Path(tmp) / 'inputfile'
            for algo, status in [('auto', 'passed'), ('orbits', 'failed')]:
                file.write_text(sample(algo=algo), encoding='utf-8')
                research.propose(root, {'cases': ['mock']}, files=[file])
                result = research.inspect(root)
                self.assertEqual(result['status'], status, result.get('errors'))

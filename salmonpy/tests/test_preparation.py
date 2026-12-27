"""Offline input collection and transferred-file integrity contracts."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from salmonpy.config import MaterialRegistry
from salmonpy.errors import InputError


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('salmonpy.preparation'),
                             'offline input preparation is missing')
        from salmonpy import preparation
        self.api = preparation
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/'source.dat').write_text('synthetic input\n', encoding='utf-8')
        self.registry = MaterialRegistry()
        def resolve(model, parameters, *, base_directory):
            if set(parameters) != {'input'}:
                raise InputError('expected input')
            if not (base_directory/parameters['input']).is_file():
                raise InputError('missing material input')
            return parameters
        self.registry.register('local', version='1', models=['test'], resolve_parameters=resolve)
        self.recipe = {'schema': 'salmonpy.materials/1', 'materials': {
            'layer-A': {'backend': 'local', 'model': 'test',
                        'parameters': {'input': 'assets/input.dat'}}}}
        self.assets = {'assets/input.dat': 'source.dat'}

    def prepare(self, **kwargs):
        return self.api.prepare_inputs(self.recipe, self.root/'bundle',
            registry=self.registry, base_directory=self.root,
            files=kwargs.pop('files', self.assets), **kwargs)

    def test_local_binding_order(self):
        job = self.root / 'driver.py'
        for tail in ('import hashlib as h', 'from hashlib import sha256 as h', 'h = None'):
            job.write_text(f'import hashlib as h\nasync def f():\n    print(h)\n    {tail}\n', encoding='utf-8')
            self.assertEqual(self.api.check_job(job, None)['status'], 'failed')
        job.write_text("""import hashlib
def outer():
    hashlib.sha256()
    def nested():
        import hashlib
        return hashlib.sha256()
    return nested
def valid(hashlib, *args, **kwargs):
    print(hashlib, args, kwargs)
    import hashlib
def loop():
    for i in range(4):
        if i:
            print(previous)
        previous = i
def explicit():
    global hashlib
    print(hashlib)
    import hashlib
""", encoding='utf-8')
        self.assertEqual(self.api.check_job(job, None)['status'], 'passed')

    def test_local_read_control_flow(self):
        job = self.root / 'driver.py'
        for body, line in (
            ('for i in range(2):\n    print(hashlib)\nimport hashlib', 4),
            ('if rank == 0: import hashlib\nprint(hashlib)', 4),
            ('r = comm.Get_rank()\nif r == 0: import hashlib\nprint(hashlib)', 5),
            ('import hashlib\ndel hashlib\nprint(hashlib)', 5),
            ('xs = [hashlib for hashlib in range(2)]\nprint(hashlib)\nimport hashlib', 4),
        ):
            with self.subTest(body=body):
                job.write_text('import hashlib\ndef main(rank):\n    ' +
                               body.replace('\n', '\n    '), encoding='utf-8')
                report = self.api.check_job(job, None)
                self.assertFalse(report['code_executed'])
                self.assertEqual([(e['type'], e['line']) for e in report['errors']],
                                 [('UnboundLocalError', line)])
        job.write_text("""def closure():
    def init():
        nonlocal x
        x = 3
    init()
    print(x)
    x = 4
def caught():
    try:
        return x
    except UnboundLocalError:
        x = 4
    return x
def branches(rank):
    if rank == 0:
        import hashlib
    else:
        import hashlib
    print(hashlib)
def rank_data(rank):
    if rank == 0:
        rows = []
    if rank == 0:
        print(rows)
def guarded(rank):
    if rank:
        return
    else:
        import hashlib
    print(hashlib)
""", encoding='utf-8')
        self.assertEqual(self.api.check_job(job, None)['status'], 'passed')

    def test_local_read_advisories_and_dead_code(self):
        job = self.root / 'driver.py'
        for body, status, warnings in (
            ('if rank == 0: import hashlib\nif rank != 0: return\nprint(hashlib)', 'passed', 1),
            ('if rank == 0: import hashlib\nprint(hashlib if rank == 0 else None)', 'passed', 1),
            ('if rank == 0: import hashlib\nif rank == 0 and hashlib: pass', 'passed', 1),
            ('if rank == 0: import hashlib\nprint(rank != 0 or hashlib)', 'passed', 1),
            ('if rank == 0: import hashlib\nprint(rank == 0 or hashlib)', 'failed', 0),
            ('if rank == 0: import hashlib\nprint(None if rank == 0 else hashlib)', 'failed', 0),
            ('if rank == 0: import hashlib\nif rank == 0: return\nprint(hashlib)', 'failed', 0),
            ('x = False and hashlib\nimport hashlib', 'passed', 0),
            ('x = [(last := i) for i in (1,)]\nprint(last)', 'passed', 1),
            ('try: return x\nexcept Exception: x = 0\nreturn x', 'passed', 1),
            ('try: return x\nexcept Exception: raise\nx = 0', 'failed', 0),
            ('try: print(hashlib)\nexcept Exception: pass\nimport hashlib', 'failed', 0),
            ('if rank == 0: import hashlib\nif rank == 0: print(hashlib)', 'passed', 1),
            ('if rank == 0: import hashlib\nif rank != 0: print(hashlib)', 'failed', 0),
            ('if rank == 0: import hashlib\nif rank == 0: print(hashlib)\nprint(hashlib)', 'failed', 1),
            ('if rank == 0:\n    for i in range(1): import hashlib\nprint(hashlib)', 'failed', 0),
            ('while False: import hashlib\nprint(hashlib)', 'failed', 0),
            ('for i in (): import hashlib\nprint(hashlib)', 'failed', 0),
            ('for i in range(1): import hashlib\nprint(hashlib)', 'passed', 1),
            ('match rank:\n    case int(n): print(n)', 'passed', 0),
            ('if False: print(hashlib)\nimport hashlib', 'passed', 0),
        ):
            with self.subTest(body=body):
                job.write_text('def main(rank):\n    ' + body.replace('\n', '\n    '), encoding='utf-8')
                report = self.api.check_job(job, None)
                self.assertEqual(report['status'], status, report)
                self.assertEqual(len(report.get('warnings', [])), warnings)

    def test_local_read_decisions(self):
        job = self.root / 'driver.py'
        cases = {
            'reject': (
                'rank == 0 and (x := 1)\nreturn x',
                'rank != 0 or (x := 1)\nreturn x',
                'del x\nx = 1',
                'match rank:\n    case 0: import hashlib\nprint(hashlib)',
                'try: print(hashlib)\nexcept NameError: raise\nimport hashlib',
                'try: pass\nexcept Exception: import hashlib\nprint(hashlib)',
                'if rank == 0: n = 1\nn += 1',
                'is_root = rank == 0\nif is_root: import hashlib\nis_root = rank != 0\nif is_root: print(hashlib)',
                'if rank == 0: import hashlib\nif rank == 0 or enabled: print(hashlib)',
                'if rank == 0 and enabled: import hashlib\nif rank == 0: print(hashlib)',
            ),
            'warn': (
                'rank == 0 and (x := 1)\nif rank == 0: return x',
                'if rank == 0: import hashlib\nif rank == 0 and enabled: print(hashlib)',
                'if rank == 0: import hashlib\nif enabled and rank == 0: print(hashlib)',
                'if rank == 0: n = 1\nif rank == 0: n += 1',
            ),
            'allow': (
                'x = 0\nrank == 0 and (x := 1)\nreturn x',
                'x = 1\ndel x',
                'rank == 0 and (x := 1) and print(x)',
                'match rank:\n    case 0: import hashlib\n    case _: import hashlib\nprint(hashlib)',
                'try: import hashlib\nexcept ImportError: return\nprint(hashlib)',
                'try: print(hashlib)\nexcept NameError: import hashlib\nprint(hashlib)',
                'n = 0\nif rank == 0: n = 1\nn += 1',
            ),
        }
        for expected, bodies in cases.items():
            for body in bodies:
                with self.subTest(body=body):
                    job.write_text('import hashlib\ndef main(rank, enabled):\n    ' +
                                   body.replace('\n', '\n    '), encoding='utf-8')
                    report = self.api.check_job(job, None)
                    self.assertFalse(report['code_executed'])
                    self.assertEqual(report['status'], 'failed' if expected == 'reject' else 'passed', report)
                    self.assertEqual(report['decision'], expected)
                    self.assertEqual(bool(report.get('warnings')), expected == 'warn')
                    if expected == 'reject':
                        self.assertEqual(report['errors'][0]['type'], 'UnboundLocalError')

    def test_joint_decisions(self):
        job = self.root / 'mpi.py'
        for decision, body in (
            ('allow', 'if False: rank and comm.Barrier()'),
            ('allow', 'False and rank and comm.Barrier()'),
            ('allow', 'if comm.bcast(rank, root=0) == 1: comm.Barrier()'),
            ('allow', 'r = rank\nr = comm.allreduce(r)\nif r: comm.Barrier()'),
            ('reject', 'r: int = comm.Get_rank()\nif r: comm.Barrier()'),
            ('reject', 'r: int = comm.Get_rank()\nif r: import hashlib\nprint(hashlib)'),
            ('reject', 'while rank: comm.Barrier()'),
            ('reject', 'for i in range(2):\n    if rank: continue\n    comm.Barrier()'),
            ('reject', 'for i in range(2):\n    if rank: break\n    comm.Barrier()'),
            ('reject', 'for i in items:\n    if rank: continue\n    for j in items: comm.Barrier()'),
            ('reject', 'while active:\n    comm.Barrier()\n    if rank: break'),
            ('reject', 'for i in items:\n    if rank: break\nelse: comm.Barrier()'),
            ('allow', 'for i in items:\n    comm.Barrier()\n    if rank: continue\ncomm.Barrier()'),
            ('allow', 'for i in items:\n    for j in items:\n        if rank: break\n    comm.Barrier()'),
            ('warn', 'if rank == 0: import hashlib\nif 0 == rank: print(hashlib)'),
            ('reject', 'if rank == 0: import hashlib\nif 0 != rank: print(hashlib)'),
            ('reject', 'r = rank\nif enabled: r = 0\nif r: comm.Barrier()'),
            ('allow', 'r = rank\nif enabled: r = 0\nelse: r = 1\nif r: comm.Barrier()'),
            ('reject', 'if rank: flag=True\nelse: flag=False\nif flag: import hashlib\nprint(hashlib)'),
            ('reject', 'if rank: import hashlib\nif rank: print(hashlib)\nrank and comm.Barrier()'),
        ):
            with self.subTest(body=body):
                job.write_text('def f(rank):\n    ' + body.replace('\n', '\n    '), encoding='utf-8')
                report = self.api.check_job(job, None)
                self.assertEqual(report['decision'], decision, report)
                self.assertEqual(report['status'] == 'failed', decision == 'reject')
        self.assertTrue(report['warnings'])
        self.assertEqual(report['errors'][0]['type'], 'MPIContract')

    def test_mpi_branch_contracts(self):
        job = Path(self.tmp.name) / 'mpi.py'
        factory = ('def make(group):\n    return SimpleNamespace(solver_comm=comm, closed=False, '
                   '_dependents=0, group=group)\nbackend.open(make(%s))')
        for code in (
            'if rank: backend.open(ctx)',
            'if rank: backend.run_archive(comm, model, path)',
            'if rank:\n    for i in range(2): comm.Barrier()\nelse: comm.Barrier()',
            'if rank: flag=True\nelse: flag=False\nif flag: comm.Barrier()',
            'if rank: r=0\nelse: r=1\ncomm.bcast(x,root=r)',
            'if rank: r=0\nelse: r=1\ncomm.bcast(x,r)',
            factory % 'None', factory % 'group=None',
            'if rank: comm.bcast(None,root=1)\nelse: comm.bcast(x,root=0)',
        ):
            with self.subTest(code=code):
                job.write_text(code, encoding='utf-8')
                self.assertEqual(self.api.check_job(job, None)['status'], 'failed')
        for code in (
            'if rank: comm.bcast(None,root=0)\nelse: comm.bcast(data,root=0)',
            'if rank: x=None\nelse: x=data\ncomm.bcast(x,root=0)',
            'error=None\nif comm.rank==0: error=check()\nerror=comm.bcast(error,root=0)\n'
            'if error: raise ValueError(error)\ncomm.Barrier()',
            'if rank: r=0\nelse: r=0\ncomm.bcast(x,root=r)',
            factory % 'SolverGroup("Si", ranks, (0,))',
        ):
            with self.subTest(code=code):
                job.write_text(code, encoding='utf-8')
                self.assertEqual(self.api.check_job(job, None)['status'], 'passed')

    def test_mpi_participation_and_factories(self):
        job = Path(self.tmp.name) / 'job.py'
        factory = """def material_context(comm):
    return SimpleNamespace(solver_comm=comm, closed=False, _dependents=0%s)
ctx = material_context(comm)
backend.open(ctx)
"""
        for expected, programs in {
            'failed': [
                'def f(state):\n    if comm.rank: return\n    print(state.info)',
                'if comm.rank: comm.Iallreduce(x, y)',
                'if rank: session.run(model)',
                'if not rank: comm.Ibcast(buf)',
                'if rank: comm.Ialltoallv(x, y)',
                'def f(comm):\n    if comm.rank: raise ValueError()\n    comm.Barrier()',
                'def make():\n    g=SimpleNamespace()\n    return SimpleNamespace(group=g, '
                'solver_comm=comm, closed=False, _dependents=0)\nbackend.open(make())',
                'with backend.open(ctx) as s:\n    if rank: s.run(model)',
                factory % '', factory % ', group=SimpleNamespace(role=None)',
                'if rank: comm.Barrier()\nelse: other_comm.Barrier()',
                'if rank: comm.Barrier(); comm.bcast(x)\nelse: comm.bcast(x); comm.Barrier()',
                'if rank: comm.bcast(x, root=0)\nelse: comm.bcast(x, root=1)',
                'if rank: comm.Barrier(); comm.Barrier()\nelse: comm.Barrier()',
            ],
            'passed': [
                'if rank: print(1); comm.Barrier()\nelse: comm.Barrier()',
                'if comm.size != 16: raise ValueError()\ninfo = state.info\n'
                'if not info.converged: raise RuntimeError()\nstate.export_archive(path)',
                'def f(comm):\n    if comm.size < 2: return\n    comm.Barrier()',
                'if rank: print(state.info)\nelse: info = state.info',
                'def f():\n    if rank: return\n    print(1)\ncomm.Barrier()',
                factory % ', group=SolverGroup("Si8", ranks, (0,), role="material")',
            ],
        }.items():
            for code in programs:
                with self.subTest(code=code):
                    job.write_text(code, encoding='utf-8')
                    self.assertEqual(self.api.check_job(job, None)['status'], expected)

    def test_mpi_guards_and_context(self):
        job = Path(self.tmp.name) / 'job.py'
        for code in (
            'if comm.rank: pass\nelse: print(state.info)',
            'root = comm.Get_rank() == 0\nroot and state.export_archive(path)',
            'print(gs.converged if rank == 0 else None)',
            'if rank: comm.Allreduce(x, y)',
            'backend.open(SimpleNamespace(solver_comm=c, closed=False, _dependents=0, group=None))',
            'with session.run(m) as result:\n    if rank: result.array("density")',
        ):
            with self.subTest(code=code):
                job.write_text(code, encoding='utf-8')
                report = self.api.check_job(job, None)
                self.assertEqual(report['errors'][0]['type'], 'MPIContract')
        job.write_text("""ctx = SimpleNamespace(solver_comm=comm, closed=False, _dependents=0, group=group)
with backend.open(ctx) as session:
    with session.run(model) as state:
        info = state.info
        if comm.rank == 0: print(info.converged, text.split())
        state.export_archive(path)
""", encoding='utf-8')
        self.assertEqual(self.api.check_job(job, None)['status'], 'passed')

    def test_relocation_and_hash_anchor(self):
        dest = self.prepare(provenance={'assets/input.dat': {'source': 'synthetic', 'license': 'CC0'}})
        anchor = hashlib.sha256((dest/'manifest.json').read_bytes()).hexdigest()
        moved = self.root/'transferred'
        shutil.move(dest, moved)
        (self.root/'source.dat').unlink()
        result = self.api.verify_inputs(moved, manifest_sha256=anchor)
        self.assertEqual(result['schema'], 'salmonpy.input-bundle/1')
        self.assertEqual(result['files']['assets/input.dat']['provenance']['source'], 'synthetic')
        resolved = json.loads((moved/'resolved.json').read_text(encoding='utf-8'))
        self.assertIn('layer-A', resolved['materials'])
        self.assertEqual(resolved['materials']['layer-A']['parameters']['input'], 'assets/input.dat')
        with self.assertRaises(InputError): self.api.verify_inputs(moved, manifest_sha256='0'*64)

        # Native-host fixture preparation is an explicit, nonexecuting reference operation.
        package=Path(self.api.__file__).resolve().parent
        sdk=package/'_runtime_source' if (package/'_runtime_source').is_dir() else package.parent
        spec=importlib.util.spec_from_file_location('pz_fixture_tool',sdk/'tools/prepare_pz_state_fixture.py')
        tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)
        gs=self.root/'existing-gs';gs.mkdir()
        for name in ('info.bin','occupation.bin','wfn.bin'):(gs/name).write_bytes(b'unit-test sentinel')
        pseudo=self.root/'Si.dat';pseudo.write_text('unit-test pseudo sentinel', encoding='utf-8')
        inp=self.root/'gs.inp'
        inp.write_text("&calculation theory='dft' /\n&system yn_periodic='y', nelem=1, nstate=2 /\n"
                       "&functional xc='pz' /\n&pseudo file_pseudo(1)='Si.dat', izatom(1)=14 /\n"
                       "&parallel nproc_ob=99 /\n&atomic_red_coor\n Si 0 0 0 1\n/\n", encoding='utf-8')
        fixture=self.root/'pz-host'
        tool.prepare(inp,gs,pseudo,fixture)
        text=(fixture/'rt.inp').read_text(encoding='utf-8')
        self.assertIn("theory='tddft_pulse'",text)
        self.assertNotIn('&parallel',text)
        self.assertEqual((fixture/'data_for_restart').resolve(),gs.resolve())
        self.assertEqual((fixture/'pseudo1_rps.dat').resolve(),pseudo.resolve())
        self.assertEqual((gs/'wfn.bin').read_bytes(),b'unit-test sentinel')
        with self.assertRaises(FileExistsError):tool.prepare(inp,gs,pseudo,fixture)

    def test_missing_files_reported_without_output(self):
        with self.assertRaisesRegex(InputError, 'missing.one.*missing.two'):
            self.prepare(files={'a': 'missing.one', 'b': 'missing.two'})
        self.assertFalse((self.root/'bundle').exists())

    def test_no_overwrite(self):
        dest = self.prepare()
        before = (dest/'manifest.json').read_bytes()
        with self.assertRaises(FileExistsError): self.prepare()
        self.assertEqual((dest/'manifest.json').read_bytes(), before)

    def test_resolver_failure_cleans_staging(self):
        self.recipe['materials']['layer-A']['parameters']['input'] = 'not-staged.dat'
        with self.assertRaises(InputError): self.prepare()
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ['source.dat'])

    def test_unsafe_and_colliding_names(self):
        for name in ('../escape', '/absolute', 'a/../b', 'a\\b', 'a//b', 'manifest.json',
                     'resolved.json', 'materials.json', 'CON', 'a:', 'a.'):
            with self.subTest(name=name), self.assertRaises(InputError):
                self.prepare(files={name: 'source.dat'})
        for files in ({'a': 'source.dat', 'A': 'source.dat'},
                      {'a': 'source.dat', 'a/b': 'source.dat'},
                      {'Dir/a': 'source.dat', 'dir/b': 'source.dat'}):
            with self.assertRaises(InputError): self.prepare(files=files)

    def test_symlinks_and_directories_are_not_assets(self):
        (self.root/'link').symlink_to(self.root/'source.dat')
        for path in ('link', '.'):
            with self.assertRaises(InputError): self.prepare(files={'asset': path})

    def test_corruption_missing_and_extra_files(self):
        dest = self.prepare()
        asset = dest/'assets/input.dat'
        original = asset.read_bytes()
        asset.write_bytes(b'corrupt')
        with self.assertRaises(InputError): self.api.verify_inputs(dest)
        asset.unlink()
        with self.assertRaises(InputError): self.api.verify_inputs(dest)
        asset.write_bytes(original)
        (dest/'unexpected').write_text('extra', encoding='utf-8')
        with self.assertRaises(InputError): self.api.verify_inputs(dest)
        (dest/'unexpected').unlink()
        asset.unlink()
        asset.symlink_to(self.root/'source.dat')
        with self.assertRaises(InputError): self.api.verify_inputs(dest)

    def test_manifest_does_not_enable_path_escape(self):
        dest = self.prepare()
        p = dest/'manifest.json'
        original = json.loads(p.read_text(encoding='utf-8'))
        for schema in ('salmonpy.input-bundle/999', 'salmonpy.materials/1'):
            data = {**original, 'schema': schema}
            p.write_text(json.dumps(data), encoding='utf-8')
            with self.subTest(schema=schema), self.assertRaises(InputError):
                self.api.verify_inputs(dest)
        for name in ('../source.dat', '/etc/passwd'):
            data = json.loads(json.dumps(original))
            data['files'][name] = data['files'].pop('assets/input.dat')
            p.write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaises(InputError): self.api.verify_inputs(dest)
        p.write_text('{"schema":"a","schema":"b"}', encoding='utf-8')
        with self.assertRaises(InputError): self.api.verify_inputs(dest)

    def test_unknown_provenance_and_nonfinite_are_rejected(self):
        for provenance in ({'missing': {}}, {'assets/input.dat': {'number': float('nan')}}):
            with self.assertRaises(InputError): self.prepare(provenance=provenance)

    def test_unicode_aliases_rejected_before_resolver(self):
        calls = []
        registry = MaterialRegistry()
        registry.register('local', version='1', models=['test'],
                          resolve_parameters=lambda *a, **k: calls.append(True) or {})
        try:
            self.api.prepare_inputs(self.recipe, self.root/'bundle', registry=registry,
                base_directory=self.root, files={'café/a': 'source.dat', 'cafe\u0301/b': 'source.dat'})
        except InputError:
            pass
        else:
            self.fail('canonically equivalent directory names accepted')
        self.assertEqual(calls, [], 'collision must be rejected before user code runs')

    def test_manifest_case_alias_on_case_sensitive_filesystem(self):
        dest = self.prepare()
        alias = dest/'MANIFEST.JSON'
        if alias.exists():
            self.skipTest('requires case-sensitive filesystem')
        alias.write_text('extra asset', encoding='utf-8')
        p = dest/'manifest.json'
        data = json.loads(p.read_text(encoding='utf-8'))
        data['files']['MANIFEST.JSON'] = {
            'sha256': hashlib.sha256(alias.read_bytes()).hexdigest(),
            'size': alias.stat().st_size, 'provenance': {}}
        p.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(InputError): self.api.verify_inputs(dest)


    def test_fdtd_preparation_is_input_only_and_keeps_native_bytes(self):
        import os
        from unittest.mock import patch
        from salmonpy.fdtd import FDTD,FDTDMPI,SalmonExecutable
        from salmonpy.geometry import Grid,Geometry,Shape
        from salmonpy.ld import LorentzDrude
        calculation=FDTD(Geometry(Grid((32,32,32),(2.,2.,2.)),(Shape('box',(4.,4.,4.)),)),
            (LorentzDrude(plasma_frequency=.2,strength=[1.],resonance=[0.],damping=[.01]),),
            dt=.003,steps=8,observations=((0.,0.,0.),))
        mpi=FDTDMPI((2,1,1))
        destination=self.root/'fdtd'
        with patch.dict(os.environ,{'SLURM_PROCID':'0'}), \
             patch('subprocess.run',side_effect=AssertionError('unexpected launch')), \
             patch('subprocess.Popen',side_effect=AssertionError('unexpected process')), \
             patch.object(SalmonExecutable,'run',side_effect=AssertionError('unexpected solver')):
            prepared=self.api.prepare_fdtd(calculation,destination,mpi=mpi)
        self.assertEqual(prepared,destination.absolute())
        self.assertEqual((prepared/'inputfile').read_bytes(),mpi.input_text(calculation).encode())
        for name,text in calculation.input_assets().items():self.assertEqual((prepared/name).read_bytes(),text.encode())
        record=json.loads((prepared/'salmonpy-prepared-fdtd.json').read_text(encoding='utf-8'))
        self.assertEqual(record['status'],'prepared-not-run')
        self.assertEqual(record['mpi_grid'],[2,1,1]);self.assertEqual(record['ranks'],2)
        self.assertNotIn('command',record)
        for name,item in record['files'].items():
            self.assertEqual(hashlib.sha256((prepared/name).read_bytes()).hexdigest(),item['sha256'])
        self.assertFalse((prepared/'stdout.log').exists())
        with self.assertRaises(FileExistsError):self.api.prepare_fdtd(calculation,prepared,mpi=mpi)


    def test_dft_preparation_only_matches_existing_renderer(self):
        import os
        import numpy as np
        from unittest.mock import patch
        from salmonpy.dft import DFT,Pseudopotential,SCFSettings
        pseudo_file=self.root/'Si_rps.dat';pseudo_file.write_bytes(b'synthetic PP bytes')
        pseudo=Pseudopotential.from_file(pseudo_file,atomic_number=14,local_channel=2)
        model=DFT([14],np.eye(3)*10.26,[[0.,0.,0.]],[pseudo],electrons=4,states=4,grid=(12,12,12),kmesh=(1,1,1))
        scf=SCFSettings(max_iterations=7,tolerance=1e-6)
        with patch.dict(os.environ,{'SLURM_PROCID':'0'}), \
             patch('subprocess.run',side_effect=AssertionError('unexpected solver')), \
             patch('subprocess.Popen',side_effect=AssertionError('unexpected worker')):
            folder=self.api.prepare_dft(model,self.root/'dft-input',scf=scf,save_restart=False)
        expected=model.input_text(scf).replace("write_gs_restart_data='all'","write_gs_restart_data='no'")
        self.assertEqual((folder/'gs.inp').read_bytes(),expected.encode())
        for name,data in model.input_assets:self.assertEqual((folder/name).read_bytes(),data)
        record=json.loads((folder/'salmonpy-prepared-dft.json').read_text(encoding='utf-8'))
        self.assertEqual(record['status'],'prepared-not-run');self.assertFalse(record['save_restart'])
        self.assertFalse((folder/'stdout.log').exists())
        self.assertFalse((folder/'data_for_restart').exists())
        with self.assertRaises(FileExistsError):self.api.prepare_dft(model,folder)

    def test_tddft_preparation_preserves_input_and_copies_only_explicit_files(self):
        import os
        from unittest.mock import patch
        from salmonpy.tddft import TDDFTInitialState
        source=self.root/'rt.inp'
        data=b"&calculation\n theory='tddft_pulse'\n/\n&control\n directory_read_data='/compute/existing-gs/'\n/\n"
        source.write_bytes(data)
        (self.root/'do-not-discover.bin').write_bytes(b'unselected')
        with patch.dict(os.environ,{'OMPI_COMM_WORLD_RANK':'0'}), \
             patch('subprocess.run',side_effect=AssertionError('unexpected solver')), \
             patch('subprocess.Popen',side_effect=AssertionError('unexpected worker')), \
             patch.object(TDDFTInitialState,'from_salmon',side_effect=AssertionError('unexpected GS loader')):
            folder=self.api.prepare_tddft(source,self.root/'rt-input',files={'pseudo/Si.dat':self.root/'source.dat'})
        self.assertEqual((folder/'rt.inp').read_bytes(),data)
        self.assertEqual((folder/'pseudo/Si.dat').read_bytes(),(self.root/'source.dat').read_bytes())
        self.assertFalse((folder/'do-not-discover.bin').exists())
        self.assertFalse((folder/'data_for_restart').exists())
        record=json.loads((folder/'salmonpy-prepared-tddft.json').read_text(encoding='utf-8'))
        self.assertEqual(record['status'],'prepared-not-run')
        self.assertEqual(set(record['files']),{'rt.inp','pseudo/Si.dat'})
        self.assertEqual(record['restart_policy'],'external-user-managed')
        with self.assertRaises(FileExistsError):self.api.prepare_tddft(source,folder)


class JobPreflightTests(unittest.TestCase):
    setUp = PreparationTests.setUp
    prepare = PreparationTests.prepare
    def test_report_distinguishes_scope_and_failures(self):
        dest = self.prepare()
        result = self.api.preflight_inputs(dest, registry=self.registry)
        self.assertTrue(result['verified'])
        self.assertFalse(result['solver_started'])
        self.assertEqual(result['errors'], [])
        (dest/'assets/input.dat').write_text('corrupt', encoding='utf-8')
        result = self.api.preflight_inputs(dest, registry=self.registry)
        self.assertFalse(result['verified'])
        self.assertEqual(result['errors'][0]['phase'], 'integrity')

    def test_changed_resolver_rejected_without_modifying_inputs(self):
        dest = self.prepare()
        before = {str(p): p.read_bytes() for p in dest.rglob('*') if p.is_file()}
        registry = MaterialRegistry()
        registry.register('local', version='2', models=['test'],
                          resolve_parameters=lambda model, parameters, **kw: parameters)
        result = self.api.preflight_inputs(dest, registry=registry)
        self.assertFalse(result['verified'])
        self.assertEqual(result['errors'][0]['phase'], 'materials')
        self.assertEqual(before, {str(p): p.read_bytes() for p in dest.rglob('*') if p.is_file()})


class StaticJobCheckTests(unittest.TestCase):
    def test_cli_checks_json_without_python_source(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from salmonpy.preparation import _main
        with tempfile.TemporaryDirectory() as tmp:
            inputs = Path(tmp) / 'input.json'
            for payload, expected in [(' {"steps": 3}', 0),
                                      ('{"steps": NaN}', 2),
                                      ('{"steps": 1, "steps": 2}', 2)]:
                inputs.write_text(payload, encoding='utf-8')
                output = StringIO()
                with patch('sys.argv', ['preparation', str(inputs)]), redirect_stdout(output):
                    with self.assertRaises(SystemExit) as stopped:
                        _main()
                self.assertEqual(stopped.exception.code, expected)
                report = json.loads(output.getvalue())
                self.assertFalse(report['solver_started'])
                self.assertFalse(report['code_executed'])
                if expected == 0:
                    self.assertIn('JSON syntax', report['checks']['inputs']['scope'])
                    self.assertIn('Python source was not supplied.', report['not_checked'])

    def test_code_is_never_executed_and_errors_are_independent(self):
        from salmonpy.preparation import check_job
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, inputs, sentinel = root/'run.py', root/'input.json', root/'executed'
            code.write_text("from pathlib import Path\nPath("+repr(str(sentinel))+").write_text('BAD')\nraise RuntimeError('must not run')\n", encoding='utf-8')
            inputs.write_text('{"steps": 3}', encoding='utf-8')
            self.assertEqual(check_job(code, inputs)['status'], 'passed')
            self.assertFalse(sentinel.exists())
            inputs.write_text('{"backend":"lab.custom","parameters":{"user_knob":17}}', encoding='utf-8')
            self.assertEqual(check_job(code, inputs)['status'], 'passed')
            code.write_text('return 1\n', encoding='utf-8')
            inputs.write_text('{broken', encoding='utf-8')
            report = check_job(code, inputs)
            self.assertEqual(report['status'], 'failed')
            self.assertEqual({e['phase'] for e in report['errors']}, {'python', 'inputs'})
            self.assertFalse(sentinel.exists())

    @unittest.skipUnless(importlib.util.find_spec('ase'), 'optional ASE')
    def test_explicit_files_and_structure_checked_without_executing_user_code(self):
        from salmonpy.preparation import check_job
        from unittest.mock import patch
        from ase import Atoms
        from ase.io import write
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = root/'user.py'
            code.write_text('raise RuntimeError("must never execute")\n', encoding='utf-8')
            inputs = root/'input.json'
            inputs.write_text('{"backend":"lab.custom","parameters":{"anything":17}}', encoding='utf-8')
            potential = root/'potential.dat'
            potential.write_bytes(b'selected input bytes')
            structure = root/'atoms.xyz'
            write(structure, Atoms('Si2', positions=[[0, 0, 0], [1, 1, 1]], cell=[5, 5, 5], pbc=True), format='extxyz')
            files = {'potential.dat': hashlib.sha256(potential.read_bytes()).hexdigest()}
            structures = [{'path': 'atoms.xyz', 'format': 'extxyz', 'expected_atoms': 2}]
            with patch('subprocess.run') as process, patch('subprocess.Popen') as worker:
                good = check_job(code, inputs, files=files, structures=structures)
                self.assertEqual(good['status'], 'passed')
                self.assertEqual(good['checks']['structures'][0]['atoms'], 2)
                self.assertTrue(good['checks']['files'][0]['hash_matches'])
                process.assert_not_called()
                worker.assert_not_called()
            for bad_files, bad_structures, phase in (
                ({'missing.dat': None}, structures, 'files'),
                ({'potential.dat': '0'*64}, structures, 'files'),
                (files, [{'path':'atoms.xyz', 'format':'extxyz', 'expected_atoms':3}], 'structures'),
            ):
                with self.subTest(phase=phase):
                    failed = check_job(None, inputs, files=bad_files, structures=bad_structures)
                    self.assertEqual(failed['status'], 'failed')
                    self.assertTrue(any(error['phase'] == phase for error in failed['errors']))
            with patch('salmonpy.preparation._hash', wraps=__import__('salmonpy.preparation', fromlist=['_hash'])._hash) as fingerprint:
                present = check_job(None, inputs, files={'potential.dat': None})
                self.assertEqual(present['status'], 'passed')
                self.assertFalse(any(Path(call.args[0]).name == 'potential.dat' for call in fingerprint.call_args_list))
            write(structure, Atoms('Si2', positions=[[float('nan'), 0, 0], [1, 1, 1]], cell=[5]*3, pbc=True), format='extxyz')
            self.assertEqual(check_job(None, inputs, structures=structures)['status'], 'failed')
            write(structure, Atoms('Si2', positions=[[0, 0, 0], [1, 1, 1]], pbc=True), format='extxyz')
            self.assertEqual(check_job(None, inputs, structures=structures)['status'], 'failed')
            structure.write_text('not a valid structure', encoding='utf-8')
            self.assertEqual(check_job(None, inputs, structures=structures)['status'], 'failed')
            unknown = check_job(None, inputs, structures=[{'path':'atoms.xyz', 'format':'lab-custom'}])
            self.assertEqual(unknown['status'], 'passed')
            self.assertEqual(unknown['checks']['structures'][0]['status'], 'not-checked')
            self.assertFalse(unknown['code_executed'])
            self.assertFalse(unknown['solver_started'])


@unittest.skipUnless(importlib.util.find_spec('ase'), 'optional ASE')
class MaterialSourcePreparationTests(unittest.TestCase):
    def test_candidates_and_local_bundle_never_download_or_execute(self):
        from unittest.mock import patch
        from ase import Atoms
        from salmonpy.structure import StructureInput
        from salmonpy.preparation import prepare_material_sources, verify_material_sources
        from salmonpy.pseudopotentials import candidates_for_elements
        structure=StructureInput.from_atoms(Atoms('Si2',positions=[[0,0,0],[1,1,1]],cell=[5]*3,pbc=True))
        report=candidates_for_elements(['Si','Si','Xe'],xc='PBE',relativity='scalar-relativistic')
        self.assertTrue(report['elements']['Si'])
        self.assertEqual(report['missing'],['Xe'])
        identifier=report['elements']['Si'][0]['catalog_id']
        with tempfile.TemporaryDirectory() as tmp, patch('salmonpy.pseudopotentials.download',side_effect=AssertionError('download called')):
            dest=Path(tmp)/'prepared'
            prepare_material_sources(structure,dest,material_id='sample',xc='PBE',
                                     relativity='scalar-relativistic',selections={'Si':identifier})
            manifest=json.loads((dest/'material-sources.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['status'],'prepared-not-run')
            self.assertFalse(manifest['calculation_started'])
            self.assertEqual(manifest['pending_downloads'],['Si'])
            self.assertTrue((dest/'structure.extxyz').is_file())
            self.assertTrue((dest/'candidates.json').is_file())
            verified=verify_material_sources(dest)
            self.assertFalse(verified['calculation_started'])
            original_manifest = (dest / 'material-sources.json').read_bytes()
            import copy
            for mutation in ('schema', 'reference', 'required', 'checksum', 'size'):
                invalid = copy.deepcopy(manifest)
                if mutation == 'schema':
                    invalid['schema'] = 'salmonpy.material-sources/999'
                elif mutation == 'reference':
                    invalid['structure'] = 'not-inventory.extxyz'
                elif mutation == 'required':
                    del invalid['files']['structure.extxyz']
                elif mutation == 'checksum':
                    invalid['files']['structure.extxyz']['sha256'] = '0' * 64
                else:
                    invalid['files']['structure.extxyz']['size'] = -1
                (dest / 'material-sources.json').write_text(json.dumps(invalid), encoding='utf-8')
                with self.subTest(mutation=mutation), self.assertRaises(InputError):
                    verify_material_sources(dest)
            (dest / 'material-sources.json').write_bytes(original_manifest)
            with self.assertRaises(InputError):
                verify_material_sources(dest, manifest_sha256='0' * 64)
            self.assertEqual(verify_material_sources(dest)['verified_files'], verified['verified_files'])
            original=(dest/'structure.extxyz').read_bytes()
            (dest/'structure.extxyz').write_bytes(original+b'changed')
            with self.assertRaises(InputError):verify_material_sources(dest)
            (dest/'structure.extxyz').write_bytes(original)
            with self.assertRaises(FileExistsError):
                prepare_material_sources(structure,dest,material_id='sample',xc='PBE',relativity='scalar-relativistic')
            with self.assertRaises(InputError):
                prepare_material_sources(structure,Path(tmp)/'wrong',material_id='sample',xc='PBE',
                                         relativity='scalar-relativistic',selections={'W':identifier},allow_download=True)
            self.assertFalse((Path(tmp)/'wrong').exists())


@unittest.skipUnless(importlib.util.find_spec('ase'), 'optional ASE')
class StructureBatchTests(unittest.TestCase):
    def setUp(self):
        from ase import Atoms
        from salmonpy.structure import StructureInput
        self.structure = StructureInput.from_atoms(Atoms('He', positions=[[1, 2, 3]], cell=[8, 8, 8]))
        self.items = {
            'first': {'material_id': 'same-material', 'structure': self.structure,
                      'conditions': {'custom': {'value': 1}}},
            'bad': {'material_id': 'same-material', 'structure': self.structure,
                    'conditions': {'custom': {'value': 2}}},
            'last': {'material_id': 'another-material', 'structure': self.structure,
                     'conditions': {'custom': {'value': 3}}},
        }

    def test_mpi_plan_audits_inputs_without_importing_mpi_or_running(self):
        from salmonpy.preparation import prepare_structure_batch, run_structure_batch
        from salmonpy.mpi_batch import plan_structure_batch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare_structure_batch(self.items, root/'input')
            with patch.dict('sys.modules', {'mpi4py': None}):
                report = plan_structure_batch(root/'input', group_sizes=[2, 2])
            self.assertFalse(report['calculation_started'])
            self.assertEqual(report['groups'][0]['item_ids'], ['first', 'last'])
            self.assertEqual(report['groups'][1]['item_ids'], ['bad'])
            self.assertEqual(report['input_checks']['structures'][0]['status'], 'passed')
            self.assertFalse((root/'output').exists())
            with self.assertRaises(InputError):
                plan_structure_batch(root/'input', group_sizes=[2], item_ids=['missing'])
            with self.assertRaises(InputError):
                run_structure_batch(root/'input', root/'output', runner=lambda *a, **k: {}, group_sizes=[2])
            manifest = root/'input'/'items'/'000000'/'conditions.json'
            manifest.write_text('{}', encoding='utf-8')
            with self.assertRaises(InputError):
                plan_structure_batch(root/'input', group_sizes=[2])

    def test_mpi_ld_example_returns_readable_arrays_with_explicit_units(self):
        from types import SimpleNamespace
        from salmonpy.examples.structure_batch_mpi import ld_response
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'field.dat').write_text('0 0 0\n0.001 0 0\n0 0 0\n', encoding='utf-8')
            conditions = {
                'ld': {'plasma_frequency': 1., 'strength': [.1], 'resonance': [.2], 'damping': [.01]},
                'dt': .02, 'field_file': 'field.dat',
            }
            result = ld_response(self.structure, conditions, comm=SimpleNamespace(rank=0),
                                 item_id='first', material_id='material',
                                 input_directory=root, output_directory=root/'out')
            self.assertEqual(result['results']['arrays']['current']['shape'], [3, 3])
            self.assertEqual(result['results']['arrays']['current']['unit'], 'atomic charge current density')

    def test_dft_group_uses_one_session_and_closes_each_independent_state(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from salmonpy.examples.structure_batch_mpi import dft_group
        import numpy as np
        comm = SimpleNamespace(rank=0, size=2, allgather=lambda value: [value, value],
                               bcast=lambda value, root=0: value)
        session = MagicMock()
        state = MagicMock()
        state.info = SimpleNamespace(energy_hartree=-.5, residual=1e-7, converged=True, iterations=2)
        session.run.return_value = state
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            from importlib.resources import files
            pseudo = files('salmonpy.examples').joinpath('si_intro_data/Si_rps.dat')
            (root/'Si_rps.dat').write_bytes(pseudo.read_bytes())
            from ase import Atoms
            from salmonpy.structure import StructureInput
            structure = StructureInput.from_atoms(Atoms('Si', scaled_positions=[[.2, .3, .4]],
                                                       cell=[5, 5, 5], pbc=True))
            conditions = {
                'pseudopotentials': [{'path': 'Si_rps.dat', 'atomic_number': 14, 'local_channel': 2,
                                      'sha256': hashlib.sha256(pseudo.read_bytes()).hexdigest()}],
                'dft_settings': {'states': 4, 'grid': [8, 8, 8], 'kmesh': [2, 2, 2], 'xc': 'pz'},
                'scf': {'max_iterations': 2}, 'save_restart': False,
            }
            def save_checkpoint(directory):
                directory.mkdir()
                (directory/'manifest.json').write_text('{}', encoding='utf-8')
            state.save_scf.side_effect = save_checkpoint
            with patch('salmonpy.native_gs.NativeGSBackend') as backend, \
                    patch('salmonpy.fdtd.SalmonExecutable') as capability:
                backend.return_value.open.return_value.__enter__.return_value = session
                with dft_group(comm=comm, work_directory=root, build_record=root/'build.json',
                               decomposition='orbital') as runner:
                    for index in range(2):
                        output = root/str(index)
                        output.mkdir()
                        selected = dict(conditions, save_restart=bool(index))
                        result = runner(structure, selected, comm=comm, item_id=str(index),
                                        material_id='Si', input_directory=root, output_directory=output)
                        self.assertEqual(result['results']['energy_hartree'], -.5)
                    from salmonpy.errors import SCFReviewRequired
                    state.info.converged = False
                    session.run.side_effect = SCFReviewRequired(state, None)
                    (root/'review').mkdir()
                    with self.assertWarns(RuntimeWarning):
                        result = runner(structure, conditions, comm=comm, item_id='review',
                                        material_id='Si', input_directory=root, output_directory=root/'review')
                    self.assertEqual(result['outcome'], 'interrupted')
                    self.assertEqual(result['results']['energy_hartree'], -.5)
                self.assertEqual(backend.call_count, 1)
                self.assertEqual(backend.return_value.open.call_count, 1)
                self.assertEqual(capability.return_value.check_xc.call_count, 1)
                self.assertEqual(session.run.call_count, 3)
                self.assertFalse(session.run.call_args.kwargs['save_restart'])
                self.assertEqual(state.save_scf.call_count, 1)
                self.assertTrue((root/'1'/'checkpoint'/'manifest.json').is_file())
                self.assertEqual(state.close.call_count, 3)
                self.assertEqual(backend.call_args.kwargs['decomposition'], (1, 2, 1, 1, 1))
                with self.assertRaises(InputError):
                    with dft_group(comm=comm, work_directory=root, build_record=root/'build.json',
                                   decomposition=[1, 1, 1, 1, 1]):
                        pass

    def test_dft_pre_submit_check_rejects_disabled_libxc_without_loading_library(self):
        from salmonpy.examples.structure_batch_mpi import check_dft_cases
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = root/'solver.dylib'
            library.write_bytes(b'Libxc: [disabled]')
            build = root/'build.json'
            build.write_text(json.dumps({'schema': 'salmonpy.embedded-tddft/1',
                                         'library': str(library),
                                         'sha256': hashlib.sha256(library.read_bytes()).hexdigest()}), encoding='utf-8')
            config = {'input_directory': str(root), 'group_sizes': [2], 'item_ids': None,
                      'manifest_sha256': None,
                      'runner_options': {'build_record': str(build), 'decomposition': 'orbital'}}
            item = {'id': 'first', 'structure': 'structure.extxyz', 'format': 'extxyz',
                    'conditions': 'conditions.json'}
            (root/'conditions.json').write_text('{}', encoding='utf-8')
            from types import SimpleNamespace
            checked = {'record': {'items': [item]}}
            with patch('ctypes.CDLL', side_effect=AssertionError('audit loaded library')), \
                    patch('salmonpy.preparation.verify_structure_batch', return_value=checked), \
                    patch('salmonpy.structure.StructureInput.from_file', return_value=self.structure), \
                    patch('salmonpy.examples.structure_batch_mpi._dft_arguments',
                          return_value=(SimpleNamespace(xc='libxc_pbe', states=4), None, False)):
                with self.assertRaisesRegex(InputError, 'Libxc'):
                    check_dft_cases(config)

    def test_saved_gs_tddft_inputs_reject_bad_clock_geometry_and_identity(self):
        from salmonpy.batch_tddft import read_case
        from types import SimpleNamespace
        import numpy as np
        from ase import Atoms
        from salmonpy.structure import StructureInput
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gs = root/'gs'
            (gs/'native').mkdir(parents=True)
            record = {'boundary': 'periodic', 'xc': 'pz', 'numbers': [14],
                      'cell_bohr': (np.eye(3)*10).tolist(), 'fractional_positions': [[.2, .3, .4]],
                      'states': 4, 'electrons': 4, 'kmesh': [2, 2, 2]}
            (gs/'ground-state.json').write_text(json.dumps(record), encoding='utf-8')
            digest = hashlib.sha256((gs/'ground-state.json').read_bytes()).hexdigest()
            from salmonpy.ase import BOHR_ANGSTROM
            structure = StructureInput.from_atoms(Atoms('Si', cell=np.eye(3)*10*BOHR_ANGSTROM,
                                                       scaled_positions=[[.2, .3, .4]], pbc=True))
            (root/'A.dat').write_text('0 0 0 0\n0.02 0.001 0 0\n0.04 0 0 0\n', encoding='utf-8')
            conditions = {'gs': {'directory': 'gs', 'manifest_sha256': digest},
                          'drive_file': 'A.dat', 'dt': .02, 'execution_mode': 'checked',
                          'measure_electron_number': True, 'allow_unconverged_gs': False}
            source = SimpleNamespace(restart_saved=True, converged=True)
            with patch('salmonpy.dft.GroundStateResult.open', return_value=source), \
                    patch('ctypes.CDLL', side_effect=AssertionError('input audit loaded native code')):
                parsed = read_case(structure, conditions, root, {})
                self.assertEqual(len(parsed['drive'].time), 3)
                for bad in ('clock', 'initial_A', 'geometry', 'identity', 'restart'):
                    with self.subTest(bad=bad):
                        changed = json.loads(json.dumps(conditions))
                        if bad == 'clock':
                            changed['dt'] = .01
                        elif bad == 'initial_A':
                            (root/'A.dat').write_text('0 1 0 0\n0.02 0 0 0\n', encoding='utf-8')
                        elif bad == 'geometry':
                            altered = structure.atoms
                            altered.positions[0, 0] += .1
                            wrong = StructureInput.from_atoms(altered)
                        elif bad == 'identity':
                            changed['gs']['manifest_sha256'] = '0'*64
                        else:
                            source.restart_saved = False
                        with self.assertRaises(InputError):
                            read_case(wrong if bad == 'geometry' else structure, changed, root, {})
                        source.restart_saved = True
                        (root/'A.dat').write_text('0 0 0 0\n0.02 0.001 0 0\n0.04 0 0 0\n', encoding='utf-8')
                from salmonpy.batch_tddft import prepare_from_file
                library = root/'library.dylib'
                library.write_bytes(b'Libxc: [enabled]')
                (root/'build.json').write_text(json.dumps({
                    'library': str(library), 'sha256': hashlib.sha256(library.read_bytes()).hexdigest()}), encoding='utf-8')
                config = {
                    'material_id': 'Si', 'gs': conditions['gs'],
                    'runner_options': {'build_record': 'build.json', 'decomposition': 'orbital'},
                    'group_sizes': [1, 1], 'execution_mode': 'checked',
                    'measure_electron_number': True, 'allow_unconverged_gs': False,
                    'cases': {'x': {'drive_file': 'A.dat', 'dt': .02}},
                }
                (root/'prepare.json').write_text(json.dumps(config), encoding='utf-8')
                prepared = prepare_from_file(root/'prepare.json', root/'prepared')
                self.assertTrue((prepared/'run.json').is_file())
                self.assertFalse(any(prepared.rglob('wfn.bin')))

    def test_saved_gs_tddft_batch_reuses_model_and_spawns_fresh_states(self):
        from salmonpy.batch_tddft import saved_gs_group
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from salmonpy.fields import FieldSamples
        import numpy as np
        comm = SimpleNamespace(rank=0, size=2, allgather=lambda value: [value, value],
                               bcast=lambda value, root=0: value)
        session = MagicMock()
        gs = session.load.return_value
        model = gs.tddft_model.return_value
        states = []
        def new_state(*args, **kwargs):
            state = MagicMock()
            state.current = np.zeros(3)
            state.step.side_effect = lambda A: np.array(A, copy=True)
            state.electron_number = 4.
            state.time = .04
            states.append(state)
            return state
        model.new_state.side_effect = new_state
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packet = {'source': str(root/'gs'), 'manifest_sha256': 'a'*64,
                      'xc': 'pz', 'dt': .02, 'execution_mode': 'checked',
                      'measure_electron_number': True,
                      'drive': FieldSamples([0, .02, .04], [[0, 0, 0], [.1, 0, 0], [0, 0, 0]], 'A')}
            with patch('salmonpy.native_gs.NativeGSBackend') as backend, \
                    patch('salmonpy.fdtd.SalmonExecutable'), \
                    patch('salmonpy.batch_tddft.read_case', return_value=packet):
                backend.return_value.open.return_value.__enter__.return_value = session
                with saved_gs_group(comm=comm, work_directory=root, build_record=root/'build.json',
                                    decomposition='orbital') as runner:
                    for i in range(3):
                        output = root/str(i)
                        output.mkdir()
                        result = runner(self.structure, {}, comm=comm, item_id=str(i),
                                        material_id='Si', input_directory=root, output_directory=output)
                        self.assertEqual(result['results']['arrays']['current']['shape'], [3, 3])
                session.run.assert_not_called()
                self.assertEqual(session.load.call_count, 1)
                self.assertEqual(gs.tddft_model.call_count, 1)
                self.assertEqual(gs.close.call_count, 1)
                self.assertEqual(model.new_state.call_count, 3)
                self.assertEqual(model.close.call_count, 1)
                for state in states:
                    state.close.assert_called_once()

    def test_saved_tddft_batch_figures_use_saved_arrays_without_solver(self):
        from salmonpy.batch_tddft import plot_responses
        from salmonpy.preparation import prepare_structure_batch, run_structure_batch
        from salmonpy.outputs import save_arrays
        import numpy as np
        try:
            import matplotlib
        except ImportError:
            self.skipTest('optional matplotlib')
        matplotlib.use('Agg')
        # Font discovery may invoke fontconfig on first Matplotlib import; the
        # guards below concern the already initialized plotting operation.
        import matplotlib.pyplot
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def runner(structure, conditions, **options):
                if options['item_id'] == 'bad':
                    raise ValueError('intentional unavailable response')
                archive = save_arrays(options['output_directory']/'response', {
                    'time': np.array([0., .02, .04]),
                    'A_over_c': np.zeros((3, 3)),
                    'current': np.zeros((3, 3)),
                    'dipole': np.zeros((3, 3)),
                    'electron_number': np.full(3, 4.),
                }, metadata={'units': {'time': 'atomic time', 'current': ('different unit' if options['item_id'] == 'last'
                                                                       else 'charge-current density, a.u.'),
                                       'electron_number': 'electrons', 'dipole': 'atomic charge dipole'}})
                return archive.research_record_data()
            prepare_structure_batch(self.items, root/'inputs')
            run_structure_batch(root/'inputs', root/'results', runner=runner)
            import shutil
            shutil.rmtree(root/'inputs')
            import builtins
            original_import = builtins.__import__
            def checked_import(name, *args, **kwargs):
                if name == 'mpi4py' or name.startswith('mpi4py.'):
                    raise AssertionError('plot imported MPI')
                return original_import(name, *args, **kwargs)
            with patch('ctypes.CDLL', side_effect=AssertionError('plot loaded solver')), \
                    patch('subprocess.Popen', side_effect=AssertionError('plot started process')), \
                    patch('builtins.__import__', side_effect=checked_import):
                report = plot_responses(root/'results', root/'figures',
                                        item_ids=['first', 'bad'], title='saved response', dpi=90)
            self.assertFalse(report['calculation_started'])
            self.assertEqual(report['plotted'], ['first'])
            self.assertEqual(report['skipped'][0]['id'], 'bad')
            self.assertTrue((root/'figures'/'responses.png').is_file())
            self.assertTrue((root/'figures'/'report.json').is_file())
            dipoles = plot_responses(root/'results', root/'dipoles', item_ids=['first'], observable='dipole')
            self.assertEqual(dipoles['observable'], 'dipole')
            with self.assertRaises(FileExistsError):
                plot_responses(root/'results', root/'figures')
            with self.assertRaises(InputError):
                plot_responses(root/'results', root/'unknown', item_ids=['absent'])
            self.assertFalse((root/'unknown').exists())
            with self.assertRaisesRegex(InputError, 'units differ'):
                plot_responses(root/'results', root/'bad-units', item_ids=['first', 'last'])
            self.assertFalse((root/'bad-units').exists())
            manifest = root/'results'/'runs'/'000000'/'response'/'arrays.npz'
            manifest.write_bytes(b'corrupt payload')
            with self.assertRaises(InputError):
                plot_responses(root/'results', root/'corrupt', item_ids=['first'])
            self.assertFalse((root/'corrupt').exists())

    def test_molecular_batch_checks_source_geometry_and_field_clock_without_solver(self):
        if importlib.util.find_spec('f90nml') is None:
            self.skipTest('optional f90nml for molecular input geometry')
        from salmonpy.batch_molecular import describe_gs, read_case
        from salmonpy.structure import StructureInput
        from ase.parallel import world, DummyMPI
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'gs'
            (source/'data_for_restart').mkdir(parents=True)
            for name in ('info.bin', 'occupation.bin', 'wfn.bin'):
                (source/'data_for_restart'/name).write_bytes(b'fixture')
            (source/'input.inp').write_text("""&system
 yn_periodic='n', spin='unpolarized', al=12,12,12, natom=2, nstate=2, nelec=2
/
&functional xc='b3lyp' /
&pseudo izatom(1)=1 /
&atomic_coor
'H' 0 0 -.7 1
'H' 0 0 .7 1
/
""", encoding='utf-8')
            (root/'E.dat').write_text('0 0 0 0\n.003 .001 0 0\n.006 0 0 0\n', encoding='utf-8')
            with patch('ctypes.CDLL', side_effect=AssertionError('input check loaded solver')), \
                    patch.dict('sys.modules', {'mpi4py': None}), \
                    patch.object(world, 'comm', DummyMPI()):
                info = describe_gs(source, 'input.inp')
                structure = StructureInput.from_atoms(info['atoms'])
                self.assertFalse(structure.atoms.pbc.any())
                conditions = {'gs': {'directory': 'gs', 'input_file': 'input.inp',
                                     'inventory_sha256': info['inventory_sha256']},
                              'drive_file': 'E.dat', 'dt': .003}
                packet = read_case(structure, conditions, root, {})
                self.assertEqual(packet['xc'], 'b3lyp')
                for bad in ('clock', 'identity', 'geometry', 'initial_E', 'initial_time', 'nonfinite'):
                    changed = __import__('copy').deepcopy(conditions)
                    atoms = structure.atoms
                    if bad == 'clock':
                        changed['dt'] = .002
                    elif bad == 'identity':
                        changed['gs']['inventory_sha256'] = '0'*64
                    elif bad == 'geometry':
                        atoms.positions[0, 0] += .1
                    elif bad == 'initial_E':
                        (root/'E.dat').write_text('0 1 0 0\n.003 0 0 0\n', encoding='utf-8')
                    elif bad == 'initial_time':
                        (root/'E.dat').write_text('1 0 0 0\n1.003 0 0 0\n', encoding='utf-8')
                    else:
                        (root/'E.dat').write_text('0 0 0 0\n.003 inf 0 0\n', encoding='utf-8')
                    with self.subTest(bad=bad), self.assertRaises(InputError):
                        read_case(StructureInput.from_atoms(atoms), changed, root, {})
                    (root/'E.dat').write_text('0 0 0 0\n.003 .001 0 0\n.006 0 0 0\n', encoding='utf-8')
                text = (source/'input.inp').read_text(encoding='utf-8')
                (source/'input.inp').write_text(text.replace('b3lyp', 'pz'), encoding='utf-8')
                self.assertEqual(describe_gs(source, 'input.inp')['xc'], 'pz')
                from salmonpy.batch_molecular import _check_library
                library = root/'library.dylib'
                library.write_bytes(b'Libxc: [disabled]')
                build = {'library': str(library),
                         'sha256': hashlib.sha256(library.read_bytes()).hexdigest()}
                for capability in (None, 0, True):
                    build['gs_abi'] = {'molecular_pz_rt': capability}
                    with self.subTest(capability=capability), self.assertRaisesRegex(InputError, 'PZ'):
                        _check_library(build, 'pz')
                build['gs_abi']['molecular_pz_rt'] = 1
                self.assertFalse(_check_library(build, 'pz')['libxc_required'])
                (source/'input.inp').write_text(text.replace('b3lyp', 'libxc_pbe'), encoding='utf-8')
                with self.assertRaisesRegex(InputError, 'B3LYP'):
                    describe_gs(source, 'input.inp')
                # Layout counts electronic ranks, while group_sizes also counts
                # the dedicated controller: orbital2*spatial2 requires group5.
                (source/'input.inp').write_text(text, encoding='utf-8')
                library.write_bytes(b'Libxc: [enabled]')
                build['sha256'] = hashlib.sha256(library.read_bytes()).hexdigest()
                (root/'build.json').write_text(json.dumps(build), encoding='utf-8')
                config = {
                    'material_id': 'H2', 'gs': {'directory': 'gs', 'input_file': 'input.inp'},
                    'runner_options': {'build_record': 'build.json', 'decomposition': [1, 2, 2, 1, 1]},
                    'group_sizes': [5], 'cases': {'x': {'drive_file': 'E.dat', 'dt': .003}},
                }
                from salmonpy.batch_molecular import prepare_from_file, check_cases
                from salmonpy.examples.structure_batch_mpi import _config
                (root/'prepare.json').write_text(json.dumps(config), encoding='utf-8')
                prepared = prepare_from_file(root/'prepare.json', root/'mixed')
                checked = check_cases(_config(prepared/'run.json'))
                self.assertEqual(checked['cases'][0]['electronic_ranks'], 4)
                self.assertFalse(any('finite-difference halo' in item for item in checked['not_checked']))
                self.assertFalse(checked['calculation_started'])
                config['group_sizes'] = [4]
                (root/'bad-layout.json').write_text(json.dumps(config), encoding='utf-8')
                with self.assertRaises(InputError):
                    prepare_from_file(root/'bad-layout.json', root/'bad-layout')
                self.assertFalse((root/'bad-layout').exists())
                from salmonpy.near_field import GridFieldSeries
                import numpy as np
                E = np.zeros((4, 2, 2, 2, 3))
                E[1:, ..., 0] = .001
                grid = GridFieldSeries((-20.,)*3, (40.,)*3, np.arange(4)*.003,
                                       E, E*.2, molecule_position=(.17, -.23, .31))
                grid.write(root/'grid.dat')
                grid_conditions = {'gs': conditions['gs'], 'grid_file': 'grid.dat', 'dt': .003}
                parsed = read_case(structure, grid_conditions, root, {})
                self.assertEqual(parsed['steps'], 2)
                np.testing.assert_array_equal(parsed['grid'].E, E)
                self.assertEqual(parsed['field_mode'], 'grid_eh')
                # A bad component origin can exclude the integration center
                # even when the other five component grids contain it.
                for which, component, axis in ((0, 1, 0), (1, 2, 1)):
                    origins = np.array(grid.origin, copy=True)
                    origins[which, component, axis] = 100.
                    bad = GridFieldSeries(origins, grid.spacing, grid.times,
                                          grid.E, grid.H, grid.molecule_position)
                    bad_path = root/f'outside-center-{which}.dat'
                    bad.write(bad_path)
                    changed = dict(grid_conditions, grid_file=bad_path.name)
                    with self.subTest(field=which), self.assertRaisesRegex(InputError, 'integration center'):
                        read_case(structure, changed, root, {})
                # Use the same boundary tolerance as Fortran; do not turn
                # harmless representation roundoff into an input failure.
                boundary = GridFieldSeries(grid.origin, grid.spacing, grid.times,
                    grid.E, grid.H, molecule_position=(20.+1e-13, 0., 0.))
                boundary.write(root/'boundary-center.dat')
                read_case(structure, dict(grid_conditions, grid_file='boundary-center.dat'), root, {})
                # Large histories must be read sequentially, without a second
                # full-file text copy on top of the field arrays.
                from io import StringIO
                from salmonpy.batch_molecular import _grid_history
                class SequentialInput(StringIO):
                    def read(self, *args, **kwargs):
                        raise AssertionError('whole-file grid text read')
                stream = SequentialInput((root/'grid.dat').read_text(encoding='utf-8'))
                with patch.object(Path, 'open', return_value=stream):
                    streamed = _grid_history(root/'grid.dat')
                np.testing.assert_array_equal(streamed.E, parsed['grid'].E)
                np.testing.assert_array_equal(streamed.H, parsed['grid'].H)
                from salmonpy.batch_molecular import _response
                parsed['decomposition'] = (1, 2, 1, 1, 1)
                with patch('salmonpy.isolated_tddft.MolecularMPIController') as controller_type:
                    controller = controller_type.return_value
                    observed = _response(None, parsed, root)
                    self.assertEqual(len(observed), 3)
                    self.assertEqual(controller.step_grid_field.call_count, 2)
                    controller.step.assert_not_called()
                    for n, call in enumerate(controller.step_grid_field.call_args_list, 1):
                        self.assertEqual(call.kwargs['step_index'], n)
                        np.testing.assert_array_equal(call.args[0].E, E[n:n+2])
                        self.assertAlmostEqual(call.args[0].time_origin, n*.003)
                    controller.close.assert_called_once()
                config['group_sizes'] = [5]
                config['cases'] = {'grid': {'grid_file': 'grid.dat', 'dt': .003}}
                (root/'grid-prepare.json').write_text(json.dumps(config), encoding='utf-8')
                prepared = prepare_from_file(root/'grid-prepare.json', root/'grid-campaign')
                grid_check = check_cases(_config(prepared/'run.json'))
                self.assertEqual(grid_check['cases'][0]['steps'], 2)
                self.assertTrue(any('finite-difference halo' in item for item in grid_check['not_checked']))
                self.assertEqual((prepared/'inputs/items/000000/grid-eh.dat').read_bytes(),
                                 (root/'grid.dat').read_bytes())
                for invalid in ('dt', 'both', 'nonfinite', 'units', 'count', 'origin'):
                    changed = dict(grid_conditions)
                    if invalid == 'dt':
                        changed['dt'] = .002
                    elif invalid == 'both':
                        changed['drive_file'] = 'E.dat'
                    else:
                        data = (root/'grid.dat').read_text(encoding='utf-8')
                        if invalid == 'nonfinite':
                            data = data.replace('1.00000000000000002e-03', 'nan', 1)
                        elif invalid == 'units':
                            data = data.replace('E:au H:au', 'E:SI H:SI')
                        elif invalid == 'count':
                            data = data.replace('2 2 2 4', '2 2 2 5', 1)
                        else:
                            data = data.replace('#source_time_origin_au=0.00000000000000000e+00',
                                                '#source_time_origin_au=1.0')
                        (root/'bad-grid.dat').write_text(data, encoding='utf-8')
                        changed['grid_file'] = 'bad-grid.dat'
                    with self.subTest(grid=invalid), self.assertRaises(InputError):
                        read_case(structure, changed, root, {})

    def test_prepare_run_fail_and_retry_are_separate(self):
        from salmonpy.preparation import prepare_structure_batch, run_structure_batch, verify_structure_batch
        from salmonpy.outputs import read_research_record
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'parameter.dat').write_text('local asset', encoding='utf-8')
            self.items['first']['files'] = {'custom.dat': root / 'parameter.dat'}
            bundle = prepare_structure_batch(self.items, root / 'inputs')
            self.items['first']['conditions']['custom']['value'] = 99
            verified = verify_structure_batch(bundle)
            self.assertFalse(verified['calculation_started'])
            before = {p.relative_to(bundle).as_posix(): p.read_bytes() for p in bundle.rglob('*') if p.is_file()}
            calls = []
            def runner(structure, conditions, *, item_id, material_id, input_directory, output_directory):
                self.assertEqual(structure.atoms.positions[0].tolist(), [1, 2, 3])
                if item_id == 'first':
                    self.assertEqual((input_directory / 'custom.dat').read_text(encoding='utf-8'), 'local asset')
                calls.append((item_id, material_id, conditions['custom']['value']))
                conditions['custom']['value'] = -1
                atoms = structure.atoms
                atoms.positions[:] = 0
                if item_id == 'bad':
                    raise RuntimeError('deliberate item failure')
                result = output_directory / 'answer.json'
                result.write_text('{"test_only": true}', encoding='utf-8')
                return {'results': {'test_only': True}, 'artifacts': {'answer': result}}
            report = run_structure_batch(bundle, root / 'run', runner=runner)
            self.assertEqual([x['outcome'] for x in report['items']], ['completed', 'failed', 'completed'])
            self.assertEqual([x[2] for x in calls], [1, 2, 3])
            first = read_research_record(root / 'run' / report['items'][0]['record'])
            self.assertEqual(first['material']['id'], 'same-material')
            self.assertEqual(first['conditions']['custom']['value'], 1)
            self.assertIsNone(first['cost']['peak_rss_bytes'])
            self.assertEqual(first['results'], {'test_only': True})
            self.assertEqual(before, {p.relative_to(bundle).as_posix(): p.read_bytes() for p in bundle.rglob('*') if p.is_file()})
            retry = run_structure_batch(bundle, root / 'retry', runner=lambda *a, **kw: {'results': {'retried': True}}, item_ids=['bad'])
            self.assertEqual([x['outcome'] for x in retry['items']], ['not-selected', 'completed', 'not-selected'])
            self.assertEqual(report['items'][1]['outcome'], 'failed')
            from salmonpy.preparation import read_structure_batch_results
            selected = read_structure_batch_results(root/'retry', verify=False)
            self.assertEqual(selected['counts']['not-selected'],2)
            self.assertIsNone(selected['records']['first'])
            with self.assertRaises(FileExistsError):
                run_structure_batch(bundle, root / 'run', runner=runner)
            with self.assertRaises(FileExistsError):
                prepare_structure_batch(self.items, bundle)

    def test_corruption_and_invalid_selection_start_nothing(self):
        from salmonpy.preparation import prepare_structure_batch, run_structure_batch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            from salmonpy.examples.structure_batch import prepare_from_file
            structure_file = self.structure.write(root / 'structure.extxyz', format='extxyz')
            config = {'structure_format': 'extxyz', 'items': {
                key: {'material_id': item['material_id'], 'structure_file': structure_file.name,
                      'format': 'extxyz', 'conditions': item['conditions']}
                for key, item in self.items.items()}}
            (root / 'batch.json').write_text(json.dumps(config), encoding='utf-8')
            bundle = prepare_from_file(root / 'batch.json', root / 'inputs')
            called = []
            def runner(*args, **kwargs):
                called.append(True)
            with self.assertRaises(InputError):
                run_structure_batch(bundle, root / 'bad-selection', runner=runner, item_ids=['absent'])
            manifest = json.loads((bundle / 'structure-batch.json').read_text(encoding='utf-8'))
            manifest_file = bundle / 'structure-batch.json'
            for case in ('schema', 'duplicate', 'reference', 'format', 'digest'):
                invalid = json.loads(json.dumps(manifest))
                if case == 'schema':
                    invalid['schema'] = 'unknown'
                elif case == 'duplicate':
                    invalid['items'][1]['id'] = invalid['items'][0]['id']
                elif case == 'reference':
                    invalid['items'][0]['conditions'] = 'not-listed.json'
                elif case == 'format':
                    invalid['items'][0]['format'] = 'unknown'
                else:
                    name = invalid['items'][0]['structure']
                    invalid['files'][name]['sha256'] = '0' * 64
                manifest_file.write_text(json.dumps(invalid), encoding='utf-8')
                with self.subTest(case=case), self.assertRaises(InputError):
                    run_structure_batch(bundle, root / 'rejected', runner=runner)
                self.assertFalse((root / 'rejected').exists())
                self.assertFalse(called)
            manifest_file.write_text(json.dumps(manifest), encoding='utf-8')
            (bundle / manifest['items'][0]['conditions']).write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(InputError, 'checksum'):
                run_structure_batch(bundle, root / 'corrupt', runner=runner)
            self.assertFalse((root / 'corrupt').exists())
            self.assertFalse(called)

    def test_interrupt_is_recorded_and_propagated(self):
        from salmonpy.preparation import prepare_structure_batch, run_structure_batch
        from salmonpy.outputs import read_research_record
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = prepare_structure_batch(self.items, root / 'inputs')
            def runner(*args, **kwargs):
                raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                run_structure_batch(bundle, root / 'run', runner=runner)
            report = json.loads((root / 'run' / 'batch-results.json').read_text(encoding='utf-8'))
            self.assertEqual(report['status'], 'interrupted')
            self.assertEqual([x['outcome'] for x in report['items']], ['interrupted', 'not-run', 'not-run'])
            item = read_research_record(root / 'run' / report['items'][0]['record'])
            self.assertEqual(item['outcome'], 'interrupted')


    def test_scf_review_remains_a_review_not_automatic_continuation(self):
        from salmonpy.preparation import prepare_structure_batch, run_structure_batch
        from salmonpy.outputs import read_research_record
        from salmonpy.errors import SCFReviewRequired
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = prepare_structure_batch(self.items, root / 'inputs')
            def runner(*args, **kwargs):
                report = kwargs['output_directory'] / 'scf-report'
                report.mkdir()
                (report / 'residuals.csv').write_text('iteration,residual,threshold\n1,0.1,0.001\n', encoding='utf-8')
                (report / 'report.json').write_text('{"converged": false}', encoding='utf-8')
                raise SCFReviewRequired(None, report)
            report = run_structure_batch(bundle, root / 'run', runner=runner, item_ids=['first'])
            record = read_research_record(root / 'run' / report['items'][0]['record'])
            self.assertEqual(record['outcome'], 'interrupted')
            self.assertEqual(record['convergence']['status'], 'review-required')
            self.assertIn('residuals.csv', record['artifacts'])
            self.assertEqual(report['items'][1]['outcome'], 'not-selected')

    def test_result_objects_export_actual_conditions_without_replacing_requested(self):
        from salmonpy.preparation import prepare_structure_batch, run_structure_batch
        from salmonpy.outputs import read_research_record
        from salmonpy.errors import SCFReviewRequired
        class SavedResult:
            directory = Path('synthetic-saved-result')

            def research_record_data(self, *, report_directory=None):
                artifacts = {}
                if report_directory is not None:
                    report_directory.mkdir(parents=True)
                    evidence = report_directory / 'report.json'
                    evidence.write_text('{"recorded": true}', encoding='utf-8')
                    artifacts['report'] = evidence
                return {'conditions': {'grid': [12, 12, 12]},
                        'results': {'energy': {'value': -1.25, 'unit': 'hartree'}},
                        'convergence': {'status': 'scf-converged'},
                        'cost': {'elapsed_seconds': None}, 'artifacts': artifacts}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = prepare_structure_batch(self.items, root / 'inputs')
            report = run_structure_batch(bundle, root / 'run',
                                         runner=lambda *args, **kwargs: SavedResult(), item_ids=['first'])
            record = read_research_record(root / 'run' / report['items'][0]['record'])
            self.assertEqual(record['outcome'], 'completed')
            self.assertEqual(record['conditions']['requested'], self.items['first']['conditions'])
            self.assertEqual(record['conditions']['recorded']['grid'], [12, 12, 12])
            self.assertIsNone(record['cost']['elapsed_seconds'])
            self.assertGreaterEqual(record['cost']['adapter_elapsed_seconds'], 0)
            def paused(*args, **kwargs):
                raise SCFReviewRequired(SavedResult(), None)
            report = run_structure_batch(bundle, root / 'review', runner=paused, item_ids=['first'])
            record = read_research_record(root / 'review' / report['items'][0]['record'])
            self.assertEqual(record['outcome'], 'interrupted')
            self.assertEqual(record['results']['energy']['value'], -1.25)
            self.assertEqual(record['convergence']['status'], 'review-required')
            self.assertEqual(record['conditions']['recorded']['grid'], [12, 12, 12])
            class InvalidSavedResult(SavedResult):
                def research_record_data(self, *, report_directory=None):
                    return {'results': {'invalid_optional_value': float('nan')}}
            def invalid_collection(*args, **kwargs):
                raise SCFReviewRequired(InvalidSavedResult(), None)
            report = run_structure_batch(bundle, root / 'invalid-collection', runner=invalid_collection)
            self.assertTrue(all(item['outcome'] == 'interrupted' for item in report['items']))
            record = read_research_record(root / 'invalid-collection' / report['items'][0]['record'])
            self.assertEqual(record['results']['error']['type'], 'SCFReviewRequired')
            self.assertIn('collection_error', record['results'])

    def test_saved_batch_reader_binds_records_without_running_or_requiring_inputs(self):
        from salmonpy.preparation import prepare_structure_batch, run_structure_batch, read_structure_batch_results
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = prepare_structure_batch(self.items, root/'inputs')
            def runner(*args, item_id, output_directory, **kwargs):
                if item_id == 'bad':
                    raise RuntimeError('deliberate failure')
                evidence = output_directory/'value.txt'
                evidence.write_text(item_id, encoding='utf-8')
                return {'results':{'item':item_id},'artifacts':{'value':evidence}}
            run_structure_batch(bundle, root/'run', runner=runner)
            shutil.rmtree(bundle)
            with patch('subprocess.Popen',side_effect=AssertionError('reader started a process')):
                loaded = read_structure_batch_results(root/'run')
            self.assertEqual(loaded['counts']['completed'],2)
            self.assertEqual(loaded['counts']['failed'],1)
            self.assertEqual(loaded['records']['first']['results']['item'],'first')
            manifest = root/'run'/'batch-results.json'
            expected = hashlib.sha256(manifest.read_bytes()).hexdigest()
            read_structure_batch_results(root/'run',manifest_sha256=expected)
            with self.assertRaisesRegex(InputError,'checksum'):
                read_structure_batch_results(root/'run',manifest_sha256='0'*64)
            (root/'run'/'runs'/'000000'/'value.txt').unlink()
            with self.assertRaisesRegex(InputError,'missing research artifact'):
                read_structure_batch_results(root/'run')
            self.assertEqual(read_structure_batch_results(root/'run',verify=False)['counts']['completed'],2)
            original = manifest.read_text(encoding='utf-8')
            for case in ('schema', 'duplicate', 'outcome', 'unexecuted'):
                invalid = json.loads(original)
                if case == 'schema':
                    invalid['schema'] = 'unknown'
                elif case == 'duplicate':
                    invalid['items'][1]['id'] = invalid['items'][0]['id']
                elif case == 'outcome':
                    invalid['items'][0]['outcome'] = 'unknown'
                else:
                    invalid['items'][0]['outcome'] = 'not-run'
                manifest.write_text(json.dumps(invalid), encoding='utf-8')
                with self.subTest(case=case), self.assertRaises(InputError):
                    read_structure_batch_results(root/'run', verify=False)
            manifest.write_text(original, encoding='utf-8')
            self.assertEqual(read_structure_batch_results(root/'run', verify=False)['counts']['completed'], 2)
            summary = json.loads(manifest.read_text(encoding='utf-8'))
            record = root/'run'/summary['items'][0]['record']
            record.write_text(record.read_text(encoding='utf-8')+' ', encoding='utf-8')
            with self.assertRaisesRegex(InputError,'checksum'):
                read_structure_batch_results(root/'run',verify=False)
            summary['items'][0]['record_sha256'] = hashlib.sha256(record.read_bytes()).hexdigest()
            summary['items'][0]['material_id'] = 'different-material'
            manifest.write_text(json.dumps(summary), encoding='utf-8')
            with self.assertRaisesRegex(InputError,'identity'):
                read_structure_batch_results(root/'run',verify=False)
            summary['items'][0]['material_id'] = 'same-material'
            summary['items'][0]['record'] = '../outside.json'
            manifest.write_text(json.dumps(summary), encoding='utf-8')
            with self.assertRaisesRegex(InputError,'relative'):
                read_structure_batch_results(root/'run',verify=False)


class MPIBatchLayoutTests(unittest.TestCase):
    def test_layout_rejects_bad_sizes_before_execution(self):
        from salmonpy.mpi_batch import _layout
        for sizes in ([], [0, 4], [True, 3], [2, 1], [2.0, 2], '4'):
            with self.subTest(sizes=sizes), self.assertRaises(InputError):
                _layout(sizes, 4)
        self.assertEqual(_layout([1, 3], 4), ((0,), (1, 2, 3)))


class MPIStructureBatchTests(unittest.TestCase):
    def test_group_execution_matches_serial_and_survives_item_errors(self):
        try:
            from mpi4py import MPI
        except ImportError:
            self.skipTest('optional mpi4py')
        world = MPI.COMM_WORLD
        if world.size != 4:
            self.skipTest('explicit four-rank integration test')
        from salmonpy.preparation import (
            prepare_structure_batch, run_structure_batch, read_structure_batch_results)
        from salmonpy.structure import StructureInput
        from ase import Atoms
        from salmonpy.ld import LorentzDrude
        from pathlib import Path
        import tempfile
        import numpy as np

        temporary = tempfile.TemporaryDirectory() if world.rank == 0 else None
        root = Path(world.bcast(temporary.name if temporary else None, root=0))
        try:
            if world.rank == 0:
                items = {}
                for i in range(6):
                    items['case-'+str(i)] = {
                        'structure': StructureInput.from_atoms(Atoms('Si', positions=[[i, 0, 0]])),
                        'material_id': 'material-'+str(i % 2),
                        'conditions': {'index': i, 'strength': .01*(i+1)},
                    }
                prepare_structure_batch(items, root/'input')
            world.bcast(True, root=0)

            def runner(structure, conditions, *, comm=None, **kwargs):
                index = conditions['index']
                if index == 1 and (comm is None or comm.rank == 1):
                    raise ValueError('deliberate rank-local item failure')
                model = LorentzDrude(plasma_frequency=1., strength=[conditions['strength']],
                                     resonance=[.2], damping=[.01])
                state = model.new_state(dt=.02)
                values = []
                for step in range(4):
                    values.append(state.step([.001*(step+1), 0, 0])[1].tolist())
                state.close()
                # Successful callbacks exercise only their private communicator.
                if index != 1 and comm is not None:
                    self.assertEqual(comm.allreduce(1), comm.size)
                return {'results': {'current': values, 'atoms': len(structure.atoms)},
                        'cost': {'runner_ranks': 1 if comm is None else comm.size}}

            for sizes in ([2, 1], [1, 3] if world.rank == 0 else [2, 2]):
                with self.assertRaises(InputError):
                    run_structure_batch(root/'input', root/'rejected', runner=runner,
                                        comm=world, group_sizes=sizes)
            with self.assertRaises(InputError):
                run_structure_batch(root/'input', root/'input'/'inside', runner=runner,
                                    comm=world, group_sizes=[2, 2])
            from salmonpy import preparation
            with patch.object(preparation, 'verify_structure_batch', wraps=preparation.verify_structure_batch) as audit:
                result = run_structure_batch(root/'input', root/'mpi', runner=runner,
                                             comm=world, group_sizes=[2, 2])
            counts = world.allgather(audit.call_count)
            self.assertEqual(counts, [1, 0, 0, 0])
            if world.rank == 0:
                serial = run_structure_batch(root/'input', root/'serial', runner=runner)
                saved = read_structure_batch_results(root/'mpi')
                controls = read_structure_batch_results(root/'serial')
                self.assertEqual(result['status'], 'finished')
                self.assertEqual(saved['counts']['failed'], 1)
                self.assertEqual(saved['counts']['completed'], 5)
                for key, record in saved['records'].items():
                    if key != 'case-1':
                        np.testing.assert_array_equal(record['results']['current'],
                                                      controls['records'][key]['results']['current'])
                self.assertEqual([x['outcome'] for x in result['items']],
                                 [x['outcome'] for x in serial['items']])
            uneven = run_structure_batch(
                root/'input', root/'uneven', runner=runner, comm=world,
                group_sizes=[1, 3], item_ids=['case-0', 'case-2', 'case-4'])
            if world.rank == 0:
                saved = read_structure_batch_results(root/'uneven')
                self.assertEqual(saved['counts']['completed'], 3)
                self.assertEqual(saved['counts']['not-selected'], 3)
            from contextlib import contextmanager
            @contextmanager
            def factory(*, comm, work_directory):
                calls = []
                def persistent_runner(*args, **kwargs):
                    calls.append(kwargs['item_id'])
                    return runner(*args, **kwargs)
                try:
                    yield persistent_runner
                finally:
                    if comm.rank == 0:
                        (work_directory/'closed.json').write_text(json.dumps(calls), encoding='utf-8')
            grouped = run_structure_batch(
                root/'input', root/'persistent', runner_factory=factory, comm=world,
                group_sizes=[2, 2])
            if world.rank == 0:
                for index in range(2):
                    calls = json.loads((root/'persistent'/'workers'/f'{index:06d}'/'closed.json').read_text(encoding='utf-8'))
                    self.assertEqual(len(calls), 3)
                saved = read_structure_batch_results(root/'persistent')
                self.assertEqual(saved['counts']['completed'], 5)
                self.assertEqual(saved['counts']['failed'], 1)
            @contextmanager
            def bad_factory(**kwargs):
                yield None
            rejected = run_structure_batch(
                root/'input', root/'bad-factory', runner_factory=bad_factory,
                comm=world, group_sizes=[2, 2])
            if world.rank == 0:
                self.assertEqual(rejected['status'], 'interrupted')
                self.assertEqual(len(rejected['group_errors']), 2)
                saved = read_structure_batch_results(root/'bad-factory')
                self.assertEqual(saved['counts']['not-run'], 6)
            self.assertEqual(world.allreduce(1), 4)
        finally:
            world.Barrier()
            if temporary is not None:
                temporary.cleanup()

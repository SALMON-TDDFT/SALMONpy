import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from salmonpy import local_mpi as m
from salmonpy.errors import InputError


class HostBudgetTests(unittest.TestCase):
    def setUp(self):
        self.host = dict(physical_cores=18, logical_cpus=36, quota_cores=None, affinity_cores=None)
        self.enterContext(patch.object(m, 'machine', return_value=self.host))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        if 'mpi4py.MPI' in sys.modules:
            self.addCleanup(sys.modules.__setitem__, 'mpi4py.MPI', sys.modules.pop('mpi4py.MPI'))

    def test_no_child_on_overflow(self):
        for ranks, threads, blas in [(12,4,1),(12,18,1),(12,1,2),(17,1,1),(1,4,5)]:
            argv=['launch','-n',str(ranks),'--threads',str(threads),'--blas',str(blas),'--cores','16','--','worker']
            with patch.object(sys,'argv',argv), patch.object(m.subprocess,'run') as run, \
                    patch('argparse.ArgumentParser.error',side_effect=InputError):
                with self.assertRaises(InputError):
                    m.main()
                run.assert_not_called()

    def test_driver_dependency_checked_before_mpiexec(self):
        from pathlib import Path
        import tempfile
        import salmonpy.preparation as preparation
        import salmonpy.config  # load before isolating the driver's module path
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, 'path', ['placeholder', tmp]), \
                patch.object(m.subprocess, 'run') as run, \
                patch('argparse.ArgumentParser.error', side_effect=InputError):
            job = Path(tmp) / 'driver.py'
            job.write_text('from mpi4py import MPI\nraise AssertionError', encoding='utf-8')
            argv = ['launch', '-n', '2', '--cores', '2']
            cmd = ['--', sys.executable, '-u', str(job)]
            for opt in ([], ['--check-only']):
                with patch.object(sys, 'argv', argv + opt + cmd), self.assertRaises(InputError):
                    m.main()
            (Path(tmp) / 'mpi4py.py').write_text('raise AssertionError', encoding='utf-8')
            with self.assertRaisesRegex(InputError, 'shadowed'):
                m._check_python(cmd[1:])
            pkg = Path(tmp) / 'mpi4py'
            pkg.mkdir()
            (pkg / '__init__.py').write_text('raise AssertionError', encoding='utf-8')
            for flags in ([], ['-W', 'ignore'], ['-X', 'utf8'], ['-Wignore', '-Xutf8'], ['-Bu']):
                with self.subTest(flags=flags), self.assertRaisesRegex(InputError, 'mpi4py.MPI'):
                    m._check_python([sys.executable, *flags, str(job)])
            with self.assertWarnsRegex(RuntimeWarning, 'driver Python'):
                preparation._mpi_location(job, {}, 'native-solver')
            with self.assertRaisesRegex(InputError, 'Cannot verify mpi4py'):
                preparation._mpi_location(job, {}, Path(tmp) / 'python3')
            report = preparation.check_job(job, None)
            self.assertEqual(report['status'], 'passed')
            self.assertIn('mpi4py.MPI', report['warnings'][0]['message'])
            (pkg / 'MPI.py').write_text('raise AssertionError', encoding='utf-8')
            with patch.object(sys, 'argv', argv + ['--check-only'] + cmd):
                self.assertEqual(m.main(), 0)
            run.assert_not_called()
            job.write_text('try: import mpi4py\nexcept ImportError: pass', encoding='utf-8')
            self.assertIsNone(m._check_python(cmd[1:]))

    def test_one_probe_per_launch_and_no_stale_success(self):
        with patch.object(m, 'machine', return_value=self.host) as probe, \
                patch.object(m, '_check_python', return_value=None) as deps:
            report = m.preflight_launch(4, 'auto', 1, 16, ['worker'])
            self.assertEqual((report['decision'], report['omp']), ('allow', 4))
            probe.assert_called_once_with()
            deps.assert_called_once_with(['worker'])
            with patch.dict(self.host, quota_cores=3):
                failed = m.preflight_launch(4, 'auto', 1, 16, ['worker'])
            self.assertEqual(failed['decision'], 'reject')
            self.assertEqual(failed['errors'][0]['phase'], 'resources')
            self.assertEqual(probe.call_count, 2)
            self.assertEqual(deps.call_count, 1)

    def test_launch_decisions_and_child_consistency(self):
        from salmonpy.fdtd import _worker_environment
        cmd = [sys.executable, '-m', 'some_driver']
        with patch.dict(os.environ, SLURM_CPUS_PER_TASK='2', OMP_NESTED='true'):
            report = m.preflight_launch(4, 'auto', 1, 16, cmd)
            self.assertEqual((report['decision'], report['omp']), ('warn', 2))
            self.assertEqual(m.worker_environment(report), _worker_environment(2, local_ranks=4))
            with self.assertRaisesRegex(InputError, 'Slurm'):
                _worker_environment(3, local_ranks=4)
            self.assertEqual(os.environ['OMP_NESTED'], 'true')
        with patch.dict(os.environ, MPI_LOCALRANKID='0'):
            self.assertEqual(m.preflight_launch(1, 1, 1, 1)['decision'], 'reject')

    def test_initialized_mpi_stops_before_probing(self):
        mpi = SimpleNamespace(Is_initialized=lambda: True, Is_finalized=lambda: False)
        with patch.dict(sys.modules, {'mpi4py.MPI': mpi}), patch.object(m, 'machine') as probe:
            result = m.preflight_launch(2, 1, 1, 2)
            self.assertEqual(result['decision'], 'reject')
            probe.assert_not_called()

    def test_virtualenv_aliases(self):
        from salmonpy.preparation import _same_python
        from pathlib import Path
        current = Path(sys.executable)
        with patch.object(sys, 'prefix', '/mock-env'), patch.object(Path, 'resolve', autospec=True,
                side_effect=lambda path: path if path == current.parent or path.name == 'other' else current):
            self.assertTrue(_same_python(current.with_name('python-alias')))
            self.assertFalse(_same_python(current.parent / 'other' / 'python'))

    def test_child_only(self):
        with patch.object(sys,'argv',['launch','-n','12','--cores','16','--','worker']), \
                patch.object(m.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(m.main(),0)
            env=run.call_args.kwargs['env']
            self.assertEqual(run.call_args.args[0],['mpiexec','-n','12','worker'])
            self.assertTrue(all(env[k]=='1' for k in (*m._BLAS,'OMP_NUM_THREADS')))
            self.assertNotIn('OMP_NUM_THREADS',os.environ)

    def test_caps(self):
        for field in ('physical_cores','quota_cores','affinity_cores'):
            with patch.dict(self.host,{field:8}):
                with self.assertRaises(InputError):
                    m.check(12,1,1,budget=32)
        for bad in (0,False,'1,2','auto',-1):
            with self.assertRaises(InputError):
                m.check(12,bad,1)

    def test_rank_binding_and_subgroup(self):
        os.environ.update(dict.fromkeys(m._BLAS,'1'),OMPI_COMM_WORLD_LOCAL_SIZE='12',
                          OMPI_COMM_WORLD_SIZE='120',OMP_NUM_THREADS='1',SALMONPY_CPU_BUDGET='16')
        group=SimpleNamespace(size=2)
        self.host['affinity_cores']=1
        m.check_native(group)
        self.host['affinity_cores']=18
        for key in (*m._BLAS,'OMP_NUM_THREADS'):
            with patch.dict(os.environ,{key:'2'}), self.assertRaises(InputError):
                m.check_native(group)
        del os.environ['OMP_NUM_THREADS']
        with self.assertRaises(InputError):
            m.check_native(group)

    def test_scheduled_world_is_not_one_host(self):
        os.environ.update(dict.fromkeys(m._BLAS,'1'), PMI_SIZE='640000', OMP_NUM_THREADS='4')
        group = SimpleNamespace(size=640000)
        for key in ('PJM_NODE','SLURM_JOB_NUM_NODES','PBS_NUM_NODES','LSB_DJOB_NUMHOSTS'):
            with self.subTest(key=key), patch.dict(os.environ, {key:'160000'}):
                self.assertIsNone(m.check_native(group)['local_ranks'])
                with patch.dict(os.environ,MPI_LOCALNRANKS='4'):
                    self.assertEqual(m.check_native(group)['required'],16)
                with patch.dict(os.environ,MPI_LOCALNRANKS='5'), self.assertRaises(InputError):
                    m.check_native(group)
                with patch.dict(os.environ,SLURM_CPUS_PER_TASK='2'), self.assertRaises(InputError):
                    m.check_native(group)
        with patch.dict(os.environ,SLURM_JOB_NUM_NODES='1'), self.assertRaises(InputError):
            m.check_native(group)

    def test_slurm_local_size(self):
        os.environ.update(dict.fromkeys(m._BLAS,'1'),SLURM_TASKS_PER_NODE='12(x3),4',
                          SLURM_NODEID='3',OMP_NUM_THREADS='2',SLURM_CPUS_PER_TASK='2')
        group=SimpleNamespace(size=40)
        m.check_native(group)
        with patch.dict(os.environ,SLURM_NODEID='2'),self.assertRaises(InputError):
            m.check_native(group)
        with patch.dict(os.environ,SLURM_CPUS_PER_TASK='1'),self.assertRaises(InputError):
            m.check_native(group)

    def test_missing_blas_and_conflicting_layout(self):
        os.environ.update(OMP_NUM_THREADS='1',OMPI_COMM_WORLD_LOCAL_SIZE='12')
        with self.assertRaises(InputError):
            m.check_native(SimpleNamespace(size=12))
        os.environ.update(dict.fromkeys(m._BLAS,'1'),MPI_LOCALNRANKS='3')
        with self.assertRaises(InputError):
            m.check_native(SimpleNamespace(size=12))

    def test_molecular_group_rejects_overflow_before_library_load(self):
        from salmonpy.isolated_tddft import run_molecular_mpi
        mpi = SimpleNamespace(Is_initialized=lambda: True, Is_finalized=lambda: False)
        solver = SimpleNamespace(size=2, allgather=lambda item: [item, item])
        control = SimpleNamespace(size=3, rank=1)
        os.environ.update(dict.fromkeys(m._BLAS, '1'), OMPI_COMM_WORLD_LOCAL_SIZE='3',
                          OMP_NUM_THREADS='2', SALMONPY_CPU_BUDGET='5')
        with patch('salmonpy.isolated_tddft._caller_mpi', return_value=mpi), patch('ctypes.CDLL') as load:
            with self.assertRaisesRegex(InputError, 'CPU limit'):
                run_molecular_mpi(None, solver, control, controller_rank=0,
                                  work_directory='.', decomposition=(1,2,1,1,1))
            load.assert_not_called()

    def test_auto_budget_and_nested_rejection(self):
        self.assertEqual(m.launch_team(4,'auto',1,16)['omp'],4)
        self.assertEqual(m.launch_team(4,'auto',2,16)['omp'],1)
        with patch.dict(os.environ, SLURM_CPUS_PER_TASK='2'):
            self.assertEqual(m.launch_team(4,'auto',1,16)['omp'],2)
        with self.assertRaisesRegex(InputError, 'nested'):
            m.launch_team(2,2,2,16)

    def test_outer_first_child(self):
        argv=['launch','-n','4','--cores','8','--','worker']
        with patch.object(sys,'argv',argv), patch.dict(os.environ, OMP_NESTED='TRUE'), \
                patch.object(m.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(m.main(),0)
            env=run.call_args.kwargs['env']
            self.assertEqual(env['OMP_NUM_THREADS'],'2')
            self.assertEqual(env['OMP_MAX_ACTIVE_LEVELS'],'1')
            self.assertNotIn('OMP_NESTED',env)
            self.assertTrue(all(env[k]=='1' for k in m._BLAS))
            self.assertEqual(os.environ['OMP_NESTED'],'TRUE')

    def test_runtime_conflict(self):
        with patch.object(sys,'platform','linux'), patch.object(m.Path,'read_text',
                return_value='a b c d e /lib/libomp.so.5\na b c d e /lib/libgomp.so.1'):
            with self.assertRaisesRegex(InputError,'mixed OpenMP'):
                m.check_runtime()

    def test_login_is_diagnostic_only(self):
        from salmonpy.check import diagnose
        for access in (dict(SSH_CONNECTION='example'), dict(OOD_SESSION_ID='portal')):
            with self.subTest(access=access), patch.dict(os.environ, access, SALMONPY_CPU_BUDGET='2'):
                self.assertEqual(diagnose('mpi', ranks=4800, cores=4800)['decision'], 'reject')
                with patch.object(m, 'machine', side_effect=AssertionError), patch.object(m.subprocess, 'run') as run:
                    result = diagnose('mpi', context='login', ranks=4800, threads=2)
                    self.assertEqual(result['decision'], 'allow')
                    self.assertEqual(result['details']['required'], 9600)
                    self.assertFalse(result['details']['allocation_checked'])
                    self.assertFalse(result['execution_authorized'])
                    for changes in (dict(cores=9599), dict(blas=2), dict(context='allocated')):
                        args = dict(context='login', ranks=4800, threads=2)
                        args.update(changes)
                        self.assertEqual(diagnose('mpi', **args)['decision'],
                                         'reject' if 'context' in changes else 'warn')
                    run.assert_not_called()

    def test_allocation_and_rank_binding(self):
        from salmonpy.check import diagnose
        env = dict(SLURM_JOB_ID='421', SLURM_JOB_CPUS_PER_NODE='16(x3),6', SLURM_JOB_NUM_NODES='4',
                   SLURM_CPUS_PER_TASK='4', SLURM_MEM_PER_NODE='2048')
        for access in (dict(SSH_TTY='/dev/pts/1'), dict(OOD_SESSION_ID='portal')):
            with self.subTest(access=access), patch.dict(os.environ, env | access):
                def audit(ranks=13, threads=4):
                    return diagnose('mpi', context='allocated', ranks=ranks, threads=threads)
                self.assertEqual(audit()['details']['rank_capacity'], 13)
                self.assertEqual(audit(14)['decision'], 'warn')
                self.assertEqual(audit(1, 5)['decision'], 'warn')
                for changes in (dict(SLURM_JOB_CPUS_PER_NODE='16(x0)'), dict(SLURM_JOB_NUM_NODES='2'),
                                dict(PBS_JOBID='42.server'), dict(SLURM_CPUS_PER_TASK='0')):
                    with patch.dict(os.environ, changes):
                        self.assertEqual(audit()['decision'], 'reject')
                with patch.dict(os.environ, {'PBS_JOBID':'42.server'}, clear=True):
                    self.assertEqual(audit()['decision'], 'warn')
                os.environ.update(dict.fromkeys(m._BLAS,'1'), SLURM_NODEID='3', OMP_NUM_THREADS='4',
                                  SLURM_STEP_TASKS_PER_NODE='4(x3),1', SLURM_TASKS_PER_NODE='4(x4)')
                comm = SimpleNamespace(size=13)
                report = m.check_native(comm)
                self.assertEqual((report['local_ranks'], report['limit'], report['memory_bytes']), (1, 6, 2**31))
                with patch.dict(os.environ, MPI_LOCALNRANKS='2'):
                    self.assertTrue(m.check_native(comm)['warnings'])
                with patch.dict(os.environ, SLURM_CPUS_ON_NODE='3'):
                    self.assertTrue(m.check_native(comm)['warnings'])

    def test_request_and_handoff(self):
        plan = dict(resources=dict(mpi_ranks=16, threads=2), slurm={})
        self.assertEqual(m.plan_resources(plan)['context'], 'login')
        with self.assertRaises(InputError):
            m.plan_resources(plan, handoff=True)
        with patch.dict(os.environ, SLURM_JOB_ID='421', SLURM_JOB_CPUS_PER_NODE='16(x2)'):
            self.assertTrue(m.plan_resources(plan, handoff=True, batch=True)['allocation_checked'])
            with patch.dict(os.environ, SLURM_JOB_CPUS_PER_NODE='16'):
                self.assertTrue(m.plan_resources(plan, handoff=True, batch=True)['warnings'])
            direct = dict(resources=dict(plan['resources'], context='allocated'))
            self.assertTrue(m.plan_resources(direct, handoff=True)['allocation_checked'])
            with patch.dict(os.environ, {'SLURM_JOB_ID':'421'}, clear=True):
                self.assertTrue(m.plan_resources(direct, handoff=True)['warnings'])

    def test_scheduler_warnings_do_not_relax_local_or_invalid_inputs(self):
        plan = dict(resources=dict(context='login', mpi_ranks=4, threads=2, blas_threads=2,
                                   estimated_memory_mib_per_node=512, limit_memory_mib_per_node=256,
                                   estimated_walltime_seconds=90, limit_walltime_seconds=60))
        self.assertEqual(len(m.plan_resources(plan)['warnings']), 3)
        os.environ.update(dict.fromkeys(m._BLAS,'2'), OMP_NUM_THREADS='2',
                          MPI_LOCALNRANKS='6', PBS_JOBID='123.site')
        comm = SimpleNamespace(size=6, rank=1)
        self.assertEqual(len(m.check_native(comm)['warnings']), 2)
        from salmonpy.fdtd import _worker_environment
        record = {}
        _worker_environment(4, local_ranks=6, capture=record)
        self.assertTrue(record['warnings'])
        with self.assertRaises(InputError):
            m.check(6, 2, 2)
        for bad in (dict(SLURM_JOB_ID='2'), dict(OMP_NUM_THREADS='0'), dict(MPI_LOCALNRANKS='-2')):
            with patch.dict(os.environ, bad), self.assertRaises(InputError):
                m.check_native(comm)

"""Run extracted HSE/PT-CN control flow with mock MPI only."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'runtime/sources/solver/src'
ADAPTER = ROOT / 'salmonpy/native_adapters'
CHECK = ROOT / 'tools/check_forbidden_eigensolvers.py'


def probe():
    comm = (SRC / 'parallel/communication.f90').read_text(encoding='utf-8')
    start = comm.index('  subroutine comm_hse_begin(')
    helpers = comm[start:comm.index('  end subroutine', comm.index('  subroutine comm_hse_sum(', start))]
    ptcn = (SRC / 'rt/ptcn_native.f90').read_text(encoding='utf-8')
    consensus = re.search(r'(?ms)^ subroutine consensus\(code\).*?^ end subroutine', ptcn).group()
    return f"""
module mpi
 implicit none
 integer,parameter::MPI_COMM_WORLD=99
 integer::queries=0
contains
 subroutine MPI_Comm_rank(group,rank,ierr)
 integer::group,rank,ierr
 if(group/=99)error stop
 queries=queries+1
 rank=7
 ierr=0
 end subroutine
 subroutine MPI_Abort(group,code,ierr)
 use iso_fortran_env,only:error_unit
 integer::group,code,ierr
 if(group/=99.or.code/=1.or.queries/=1)error stop
 write(error_unit,'(a)') 'MOCK_ABORT'
 flush(error_unit)
 ierr=0
 end subroutine
end module
module communication
 implicit none
 integer,private,save::hse_attempt=0
 integer::votes=0
contains
{helpers}  end subroutine
 subroutine comm_summation(code,total,group)
 integer,intent(in)::code,group
 integer,intent(out)::total
 if(group/=42.or.votes/=0)error stop
 votes=1
 total=code+5
 end subroutine
 subroutine comm_get_max(code,group)
 integer::code,group
 if(group/=42.or.votes/=1)error stop
 votes=2
 code=max(code,9)
 end subroutine
end module
program test
 use mpi
 use communication
 implicit none
 type state
 integer::icomm_rko=42,step_error=0
 end type
 type(state)::info,exx_owner
 logical::hybrid=.true.
 integer::callback_status=0,code,total
 character(16)::mode
 call get_command_argument(1,mode)
 call checked()
 call comm_hse_begin(48)
 code=0
 call comm_hse_sum(0,total,42,'exchange')
 call consensus(code)
 if(total/=0.or.code/=0.or.votes/=2.or.queries/=0)error stop
 select case(mode)
 case('sum')
 call comm_hse_sum(-7,total,42,'exchange')
 case('callback')
 callback_status=32
 call consensus(code)
 case('owner')
 exx_owner%step_error=17
 call consensus(code)
 end select
 call comm_hse_end()
 call checked()
 print *, 'completed'
contains
 subroutine checked()
 votes=0
 code=0
 call comm_hse_sum(1,total,42,'exchange')
 call consensus(code)
 if(total/=6.or.code/=9.or.votes/=2.or.queries/=0)error stop
 end subroutine
{consensus}
end program
"""


class Votes(unittest.TestCase):
    def test_scope_and_numerical_collectives(self):
        adapter = (ADAPTER / 'fast_hse_mpi.f90').read_text(encoding='utf-8')
        self.assertRegex(adapter, r'call comm_hse_begin.*\n +call rt_step\(.*checked=.false.\)\n +call comm_hse_end')
        self.assertEqual(adapter.count('call comm_hse_begin'), 1)
        native = (SRC / 'rt/ptcn_native.f90').read_text(encoding='utf-8')
        for call in ('comm_summation(local_number,number,', 'comm_get_max([gr],gmax,',
                     'comm_summation(matrix,total,', 'comm_summation(local,total,'):
            self.assertIn('\n call ' + call, native)
        exx = (SRC / 'xc/exx_native.f90').read_text(encoding='utf-8')
        self.assertIn('call comm_summation(ierr,total_error,info%icomm_k)\n    if(total_error==0)return', exx)
        self.assertIn("call comm_hse_sum(ierr,total_error,info%icomm_k,'exchange')", exx)

    def test_ace_checked_scope(self):
        adapter = (ADAPTER / 'fast_hse_mpi.f90').read_text(encoding='utf-8')
        checked = adapter.split('function sp_fast_hse_step(', 1)[1].split('end function', 1)[0]
        self.assertIn('ace_checked_step=.true.\n call rt_step(state,Anew,J,energy,status)\n '
                      'ace_checked_step=.false.', checked)
        self.assertEqual(adapter.count('ace_checked_step='), 2)
        performance = adapter.split('function sp_fast_hse_step_performance(', 1)[1].split('end function', 1)[0]
        self.assertNotIn('ace_checked_step', performance)
        self.assertNotIn('ace_spectrum_', performance)
        self.assertLess(checked.index('call ace_spectrum_reset()'), checked.index('ace_checked_step=.true.'))
        end = checked.index('ace_checked_step=.false.')
        report = checked.index('call ace_spectrum_report(attempt,rank,status)')
        self.assertLess(end, report)
        self.assertLess(report, checked.index('call agree(status)', end))

    def test_mock_mpi(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, obj = root / 'src', root / 'obj'
            src.mkdir()
            obj.mkdir()
            (src / 'probe.f90').write_text(probe(), encoding='utf-8')

            def run(*args):
                subprocess.run(args, cwd=root, check=True, timeout=60)

            for tree in (SRC, ADAPTER, src):
                run(sys.executable, '-B', CHECK, '--source-root', tree)
            run('gfortran', '-cpp', '-DUSE_HSE', '-c', 'src/probe.f90', '-o', 'obj/probe.o')
            audit = (sys.executable, '-B', CHECK, '--object-tree', obj)
            run(*audit)
            run('gfortran', 'obj/probe.o', '-o', 'probe')
            run(*audit, '--built-executable', root / 'probe')
            for mode, expected in [('normal', None), ('sum', 'exchange status=-7'),
                                   ('callback', 'PTCN iteration status=32'),
                                   ('owner', 'PTCN iteration status=17')]:
                with self.subTest(mode=mode):
                    result = subprocess.run([root / 'probe', mode], capture_output=True,
                                            text=True, timeout=5)
                    if expected is None:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn('completed', result.stdout)
                        self.assertEqual(result.stderr, '')
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertNotIn('completed', result.stdout)
                        self.assertEqual(result.stderr.splitlines()[:2], [
                            'SALMONpy fatal HSE rank=7 step=48 stage=' + expected, 'MOCK_ABORT'])
                        self.assertIn('HSE MPI_Abort returned', result.stderr)


if __name__ == '__main__':
    unittest.main()

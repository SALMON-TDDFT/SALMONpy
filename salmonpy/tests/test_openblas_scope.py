"""Exercise the production BLAS scope without linking a vendor BLAS or running a solver."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class OpenBLASScopeTests(unittest.TestCase):
    def test_only_pthreads_can_set_and_restore_threads(self):
        root = Path(__file__).resolve().parents[2]
        checker = root / 'tools/check_forbidden_eigensolvers.py'
        source = root / 'runtime/sources/solver/src/xc/exx_blas_threads.f90'
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            shutil.copyfile(source, work / source.name)
            (work / 'config.h').write_text('#define HAVE_EXX_OPENBLAS_THREADS 1\n', encoding='ascii')
            (work / 'probe.f90').write_text(PROBE, encoding='ascii')

            def run(*args):
                subprocess.run(args, cwd=work, check=True, timeout=30)

            run(sys.executable, checker, '--source-root', work)
            run('gfortran', '-cpp', '-fcheck=all', '-c', source.name, 'probe.f90')
            run(sys.executable, checker, '--object-tree', work)
            exe = work / ('probe.exe' if sys.platform == 'win32' else 'probe')
            run('gfortran', 'exx_blas_threads.o', 'probe.o', '-o', exe)
            run(exe)


PROBE = """
module fake_blas
 use iso_c_binding
 implicit none
 integer(c_int) :: mode, threads, changes
contains
 function get_parallel() bind(C,name='openblas_get_parallel') result(value)
  integer(c_int) :: value
  value=mode
 end function
 function get_threads() bind(C,name='openblas_get_num_threads') result(value)
  integer(c_int) :: value
  value=threads
 end function
 subroutine set_threads(value) bind(C,name='openblas_set_num_threads')
  integer(c_int),value :: value
  threads=value
  changes=changes+1
 end subroutine
end module

program probe
 use fake_blas
 use exx_blas_threads
 implicit none
 integer :: state(3),probe_state(3)
 do mode=0,3
  threads=4
  changes=0
  state=-1
  call exx_blas_thread_control(1,state)
  if(mode==1)then
   if(any(state/=[1,4,0]).or.threads/=1.or.changes/=1)error stop 1
  else
   if(any(state/=0).or.threads/=4.or.changes/=0)error stop 2
  endif
  call exx_blas_thread_control(0,state)
  call exx_blas_thread_control(0,state)
  if(any(state/=0).or.threads/=4.or.changes/=merge(2,0,mode==1))error stop 3
  changes=0
  call exx_blas_thread_control(-1,state)
  select case(mode)
  case(1)
   if(any(state/=[1,4,-2]).or.threads/=1)error stop 4
   call exx_blas_thread_control(-2,probe_state)
   if(probe_state(1)/=1.or.changes/=1)error stop 5
  case(2)
   if(any(state/=[1,4,-3]).or.threads/=1)error stop 6
  case default
   if(any(state/=0).or.changes/=0)error stop 7
  end select
  call exx_blas_thread_control(0,state)
  if(threads/=4)error stop 8
 enddo
end program
"""

"""Exercise refresh_kspace ownership and datatype placement with a mock communicator."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class OrbitalGather(unittest.TestCase):
    def test_gather(self):
        source = (ROOT / 'runtime/sources/solver/src/xc/exx_native.f90').read_text(encoding='utf-8')
        body = source.split('  subroutine refresh_kspace(')[1].split('  ! Crystal reuse')[0]
        routines = body[body.index('  contains'):]
        release = body.split('    call gather(owner%midpoint_ace%factors)')[1].split('    call exx_refresh')[0]
        self.assertEqual(body.count('call gather('), 9)
        self.assertEqual(body.count('call scatter('), 8)
        self.assertLess(body.index('call scatter(owner%midpoint_ace'), body.index('if(total/=0)'))
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True, timeout=30)

            mock = STUB + DRIVER.replace('! RELEASE', release) + routines + 'end module\nprogram test\n use test_cases\n call run_tests()\nend program\n'
            Path(tmp, 'gather.f90').write_text(mock, encoding='utf-8')
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-cpp', '-DUSE_MPI', '-fcheck=all', '-c', 'gather.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'gather.o', '-o', 'gather')
            run(str(Path(tmp, 'gather').resolve()))
            for mode, reason in [('gap', 'Noncontiguous'), ('overlap', 'Noncontiguous'),
                                 ('missing', 'Incomplete'), ('wrong_owner', 'inconsistent'),
                                 ('shape', 'gather shape'), ('mpi_error', 'gather failed')]:
                result = subprocess.run([str(Path(tmp, 'gather').resolve()), mode], cwd=tmp, capture_output=True,
                                        encoding='utf-8', timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)


STUB = """
module mpi
 implicit none
 integer,parameter::MPI_ADDRESS_KIND=8,MPI_DOUBLE_COMPLEX=3,MPI_SUCCESS=0,MPI_IN_PLACE=-1
 integer::blocks,width,stride,extent_elements,live,commits,exchanges,me,version
 character(24)::mode
contains
 subroutine MPI_Type_get_extent(t,lb,extent,code)
  integer::t,code
  integer(8)::lb,extent
  if(t/=3)error stop 1
  lb=0;extent=16;code=0
 end subroutine
 subroutine MPI_Type_vector(n,b,s,t,v,code)
  integer::n,b,s,t,v,code
  blocks=n;width=b;stride=s;v=4;code=0;live=live+1
 end subroutine
 subroutine MPI_Type_create_resized(v,lb,extent,t,code)
  integer::v,t,code
  integer(8)::lb,extent
  if(v/=4.or.lb/=0.or.mod(extent,16_8)/=0)error stop 2
  extent_elements=int(extent/16);t=5;code=0;live=live+1
 end subroutine
 subroutine MPI_Type_free(t,code)
  integer::t,code
  if(t/=4.and.t/=5)error stop 3
  live=live-1;t=-1;code=0
 end subroutine
 subroutine MPI_Type_commit(t,code)
  integer::t,code
  if(t/=5.or.live/=1)error stop 4
  commits=commits+1;code=0
 end subroutine
 complex(8) function marker(i,j,k)
  integer::i,j,k
  marker=cmplx(version*1000+i,-100*j-k,8)
 end function
 subroutine MPI_Allgatherv(src,n,t,out,counts,offsets,rt,comm,code)
  integer::src,n,t,counts(0:),offsets(0:),rt,comm,code
  complex(8)::out(*)
  integer::p,i,j,k,pos
  if(src/=-1.or.n/=0.or.rt/=5.or.comm/=19.or.live/=1)error stop 5
  exchanges=exchanges+1
  code=merge(1,0,mode=='mpi_error')
  do p=0,size(counts)-1
   do j=offsets(p)+1,offsets(p)+counts(p)
    do k=1,blocks
     do i=1,width
      pos=(j-1)*extent_elements+(k-1)*stride+i
      if(p==me)then
       if(out(pos)/=marker(i,j,k))error stop 6
      else
       out(pos)=marker(i,j,k)
      endif
     enddo
    enddo
   enddo
  enddo
 end subroutine
 subroutine comm_summation(a,b,n,c)
  complex(8)::a(:,:,:),b(:,:,:)
  integer::n,c
  error stop 'unexpected SUM'
 end subroutine
end module
"""

DRIVER = """
module test_cases
 use mpi
 implicit none
 type layout
  integer::numk,numo,id_o,isize_o,io_s,io_e,icomm_o=19,icomm_ro=29
  integer,allocatable::numo_all(:),io_s_all(:),io_e_all(:)
 end type
 type grid
  integer::is(3)=1,ie(3)=[2,3,2],num(3)=[2,3,2]
 end type
 type dimensions
  integer::no
 end type
 type(layout)::info
 type(grid)::mg
 type(dimensions)::system
 integer::num_rgrid(3)=[2,3,2]
contains
 subroutine run_tests()
 call get_command_argument(1,mode)
 call check([2,1,3],4)
 call check([0,2,0,3],1)
 call check([1,1,1,1],3)
 call check([(8,me=1,8)],8)
 end subroutine
 subroutine check(counts,nk)
  integer::counts(0:),nk,p,i,j,k,ng,x,y,z,g,f,orbital_type,mpi_status_code
  integer,allocatable::offsets(:)
  complex(8),allocatable::data(:,:,:)
  info%isize_o=size(counts);info%numk=nk;system%no=sum(counts);ng=product(num_rgrid)
  if(allocated(info%numo_all))deallocate(info%numo_all,info%io_s_all,info%io_e_all)
  allocate(info%numo_all(0:size(counts)-1),info%io_s_all(0:size(counts)-1),info%io_e_all(0:size(counts)-1))
  info%numo_all=counts
  do p=0,size(counts)-1
   info%io_s_all(p)=1+sum(counts(:p-1));info%io_e_all(p)=sum(counts(:p))
  enddo
  if(mode=='gap')info%io_s_all(1)=info%io_s_all(1)+1
  if(mode=='overlap')info%io_s_all(1)=info%io_s_all(1)-1
  if(mode=='missing')system%no=system%no+1
  do me=0,size(counts)-1
   info%id_o=me;info%io_s=info%io_s_all(me);info%io_e=info%io_e_all(me);info%numo=counts(me)
   if(mode=='wrong_owner')info%io_s=info%io_s+1
   live=0;commits=0;exchanges=0
   call prepare_orbital_gather()
   call gather(data)
   do version=1,9
    allocate(data(ng,counts(me),nk+merge(1,0,mode=='shape')))
    do k=1,nk;do j=1,counts(me);do i=1,ng
     data(i,j,k)=marker(i,info%io_s+j-1,k)
    enddo;enddo;enddo
    call gather(data)
    if(any(shape(data)/=[ng,system%no,nk]))error stop 7
    do k=1,nk;do j=1,system%no;do i=1,ng
     if(data(i,j,k)/=marker(i,j,k))error stop 8
    enddo;enddo;enddo
    call scatter(data)
    if(any(shape(data)/=[ng,counts(me),nk]))error stop 9
    do k=1,nk;do j=1,counts(me);do i=1,ng
     if(data(i,j,k)/=marker(i,info%io_s+j-1,k))error stop 10
    enddo;enddo;enddo
    deallocate(data)
   enddo
   ! RELEASE
   if(live/=0.or.commits/=1.or.exchanges/=9)error stop 11
  enddo
"""

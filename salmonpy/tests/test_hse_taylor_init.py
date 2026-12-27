"""Verify shared Taylor ownership with mocked kernel construction and votes."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class SharedInit(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_init(self):
        src = (ROOT / 'runtime/sources/solver/src/xc/exx_native.f90').read_text(encoding='utf-8')
        body = src[src.index('  subroutine taylor_init_shared('):
                   src.index('  end subroutine taylor_shared_view')]
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True, timeout=60)

            Path(tmp, 'init.f90').write_text(MOCK + body + DRIVER, encoding='utf-8')
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-fcheck=all', '-c', 'init.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'init.o', '-o', 'init')
            run(str(Path(tmp, 'init').resolve()))
            for mode in ('empty', 'order', 'range', 'busy', 'peer', 'local', 'fft', 'fatal'):
                p = subprocess.run([str(Path(tmp, 'init').resolve()), mode], cwd=tmp, capture_output=True,
                                   text=True, timeout=10)
                self.assertNotEqual(p.returncode, 0)
                if mode in ('local', 'peer', 'fft'):
                    self.assertIn('released', p.stderr)
                    self.assertIn('kernel initialization failed', p.stderr)
                elif mode == 'fatal':
                    self.assertIn('performance abort', p.stderr)
                else:
                    self.assertIn('Invalid Taylor shared layout', p.stderr)


MOCK = """
module exx_k_exchange
 use iso_fortran_env,only:error_unit
 implicit none
 type exx_k_kernel
  integer::first,count,block
 end type
 character(16)::mode
 integer::votes,syncs,builds=0,releases=0
contains
 subroutine exx_k_kernel_destroy(op)
  type(exx_k_kernel)::op
  releases=releases+1
  if(mode=='local'.or.mode=='peer'.or.mode=='fft')write(error_unit,*)'released'
 end subroutine
 subroutine exx_k_kernel_init(op,n,mesh,h,k,omega,block,ierr,first,count,block_rows,fft_layout, &
    coulomb_radius,cell,reciprocal,q_reduction,fft_layout_sync,rsh_alpha,rsh_mu)
  type(exx_k_kernel)::op
  integer::n(3),mesh(3),block,ierr,first,count,block_rows,q_reduction(3)
  real(8)::h(3),k(:,:),omega,coulomb_radius,cell(3,3),reciprocal(3,3),rsh_alpha,rsh_mu,times(2)
  character(*)::fft_layout
  logical::contiguous
  external fft_layout_sync
  if(votes/=1.or.any(n/=[3,4,5]).or.product(mesh)/=size(k,2))error stop 1
  if(omega/=1d0.or.coulomb_radius/=2d0.or.rsh_alpha/=3d0.or.rsh_mu/=4d0)error stop 2
  if(any(q_reduction/=1).or.fft_layout/='auto'.or.block_rows/=7)error stop 3
  builds=builds+1
  op=exx_k_kernel(first,count,block)
  ierr=merge(1,0,mode=='local'.or.mode=='fatal')
  times=0;contiguous=.false.
  call fft_layout_sync(times,contiguous,ierr,.true.)
 end subroutine
end module
module exx_fft_consensus
 use exx_k_exchange
 implicit none
contains
 subroutine agree_fft_layout(times,contiguous,status,comm,automatic)
  real(8)::times(2)
  logical::contiguous,automatic
  integer::status,comm
  if(comm/=53.or..not.automatic)error stop 4
  syncs=syncs+1
  if(mode=='fft')status=1
 end subroutine
end module
module adapter
 use iso_fortran_env,only:int64
 use exx_k_exchange
 implicit none
 type s_exx_ace
  logical::packed=.false.,metric_distributed=.false.
  complex(8),allocatable::factors(:,:,:)
  real(8)::dv,condition
 end type
 type s_exx_rt_state
  type(s_exx_ace)::ace
  complex(8),allocatable::cached_source(:,:,:)
  real(8)::exx_exchange_energy
  logical::scf_operator_damped,factor_prediction_installed
  type(exx_k_kernel),allocatable::native_kernel
  logical::recover_errors=.false.,exx_force_full_action=.false.
  integer::step_error=0
  integer::cache_marker=457
 end type
 type point
  logical::use_symmetry=.false.
 end type
 type s_dft_system
  type(point)::kpoint_input
  integer::nk,no,nspin=1,kmesh(3)
  real(8)::hvol=2d0
  real(8),allocatable::rocc(:,:,:),wtk(:)
  real(8)::hgs(3),primitive_a(3,3),primitive_b(3,3)
  real(8),allocatable::vec_k(:,:)
 end type
 type s_rgrid
  integer::num(3)=[3,4,5],is(3)=1,ie(3)=[3,4,5]
 end type
 type s_parallel_info
  integer,allocatable::numo_all(:),io_s_all(:),io_e_all(:)
  integer::isize_k,isize_o,id_k,id_o,isize_r=1,numm=1,isize_ko,id_ko,ik_s,ik_e,numk,io_s,io_e,numo
  integer::icomm_o=19,icomm_rko=71,icomm_ko=53,icomm_k=17,id_r
  logical::if_divide_orbit,if_divide_rspace
 end type
 character(16)::exx_kpoint_backend='cpu',yn_spinorbit='n',propagator='hse_taylor4',hse_fft_layout='auto'
 character(20)::theory='tddft_response',exx_factor_mode='off'
 integer::num_rgrid(3)=[3,4,5]
 integer::hse_q_reduction(3)=1,hse_block_rows=7
contains
 subroutine comm_hse_sum(code,total,comm,stage)
  integer,intent(in)::code,comm
  integer::total
  character(*)::stage
  votes=votes+1
  if(votes==1.and.stage=='Taylor exchange workspace')then
   if(syncs/=0.or.comm/=71)error stop 15
   votes=3
  else if(votes<=2)then
   if(comm/=71.or.syncs/=votes-1)error stop 5
  else if(votes==3)then
   if(comm/=71.or.stage/='Taylor exchange workspace')error stop 12
  else if(votes==4)then
   if(comm/=53.or.stage/='exchange')error stop 13
  else
   if(comm/=53.or.stage/='ACE metric'.or.votes/=5)error stop 14
   if(mode=='acefatal'.and.code/=0)error stop 'ACE performance abort'
  endif
  if(mode=='fatal'.and.code/=0)error stop 'performance abort'
  total=code
  if(mode=='peer'.and.votes==2)total=1
  if(mode=='remote'.and.votes==4)total=1
  if(mode=='acepeer'.and.votes==5)total=1
 end subroutine
 real(8) function system_exchange_screening(s)
  type(s_dft_system)::s
  system_exchange_screening=1d0
 end function
 real(8) function system_coulomb_radius(s)
  type(s_dft_system)::s
  system_coulomb_radius=2d0
 end function
 real(8) function system_rsh_alpha(s)
  type(s_dft_system)::s
  system_rsh_alpha=3d0
 end function
 real(8) function system_rsh_mu(s)
  type(s_dft_system)::s
  system_rsh_mu=4d0
 end function
"""

DRIVER = """
 end subroutine
end module
program test
 use adapter
 implicit none
 call get_command_argument(1,mode)
 call check(3,4,17,11)
 call check(8,8,64,64)
 call check(1,2,5,3)
contains
 subroutine check(p,o,nk,no)
  integer::p,o,nk,no,k,r,next
  type(s_parallel_info)::a,b
  type(s_rgrid)::mg
  type(s_dft_system)::s
  type(exx_k_kernel),allocatable::op
  s%nk=merge(p*o-1,nk,mode=='empty');s%no=no;s%kmesh=[s%nk,1,1]
  allocate(s%vec_k(3,s%nk))
  a%isize_k=p;a%isize_o=o;a%isize_ko=p*o
  next=1
  do k=0,p-1
   a%id_k=k;a%ik_s=k*s%nk/p+1;a%ik_e=(k+1)*s%nk/p;a%numk=a%ik_e-a%ik_s+1
   do r=0,o-1
    a%id_ko=k*o+r;a%id_o=r
    a%io_s=r*no/o+1;a%io_e=(r+1)*no/o;a%numo=a%io_e-a%io_s+1
    if(mode=='order')a%id_ko=1
    if(mode=='range')a%ik_s=2
    if(mode=='busy')allocate(op)
    votes=0;syncs=0
    call taylor_init_shared(s,mg,a,b,op)
    if(votes/=2.or.syncs/=1.or.b%icomm_k/=53.or.a%icomm_k/=17)error stop 6
    if(b%id_k/=k*o+r.or.b%isize_k/=p*o.or.b%numo/=no.or.b%isize_o/=1)error stop 7
    if(op%first/=next.or.op%count<1.or.op%block/=min(16,64/(p*o)))error stop 8
    if(b%ik_s/=next.or.b%numk/=op%count.or.b%ik_e/=next+op%count-1)error stop 9
    next=next+op%count
    deallocate(op)
   enddo
   if(next/=a%ik_e+1)error stop 10
  enddo
  if(next/=nk+1)error stop 11
 end subroutine
end program
"""

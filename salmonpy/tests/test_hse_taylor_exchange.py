"""Run the extracted Taylor exchange bridge against synthetic k actions."""
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class TaylorExchange(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_bridge(self):
        here = Path(__file__).parent
        mpi = runpy.run_path(str(here / 'test_hse_taylor_transfer.py'))['MOCK']
        init = runpy.run_path(str(here / 'test_hse_taylor_init.py'))['MOCK']
        src = (ROOT / 'runtime/sources/solver/src/xc/exx_native.f90').read_text(encoding='utf-8')
        refresh = src.split('  subroutine refresh_kspace(')[1].split('  contains')[0]
        gate = 'if(taylor_try_shared(system,mg,info,local,owner))return'
        self.assertLess(refresh.index('call exx_pack('), refresh.index(gate))
        self.assertLess(refresh.index(gate), refresh.index('call prepare_orbital_gather()'))
        body = src[src.index('  logical function taylor_try_shared('):
                   src.index('  subroutine transpose_orbit_tiles(')]
        state = (ROOT / 'runtime/sources/solver/src/xc/exx_rt_state.f90').read_text(encoding='utf-8')
        plan = state[state.index(' type taylor_plan'):state.index(' public::taylor_plan_clear')]
        clear = state[state.index(' subroutine taylor_plan_clear('):state.index(' subroutine rt_state_clear(')]
        init = init.replace(' type s_exx_rt_state\n', plan + ' type s_exx_rt_state\n'
                            '  type(taylor_plan),allocatable::shared_plan\n')
        copy = state[state.index(' subroutine rt_values_copy('):state.index(' subroutine rt_taylor_stage(')]
        init = init.replace(' type s_exx_rt_state\n', ' type isolated_pair_team\n end type\n'
                            ' type s_exx_rt_state\n  type(isolated_pair_team),allocatable::isolated_team\n')
        code = mpi.split('module redistribution')[0] + COMM + init + clear + copy + STUB + body + DRIVER
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True, timeout=60)

            Path(tmp, 'bridge.f90').write_text(code, encoding='utf-8')
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-cpp', '-DUSE_MPI', '-fcheck=all', '-c', 'bridge.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'bridge.o', '-o', 'bridge')
            for mode in ('ok', 'recover', 'remote', 'prior', 'ace', 'acelocal', 'acepeer',
                         'acepeerchange', 'acedamped', 'acepredicted', 'acechanged'):
                run(str(Path(tmp, 'bridge').resolve()), mode)
            for mode, message in [('failed', 'Taylor shared exchange failed'),
                                  ('acefatal', 'ACE performance abort'),
                                  ('acechecked', 'Taylor shared ACE metric failed'),
                                  ('bad', 'input shape failed')]:
                p = subprocess.run([str(Path(tmp, 'bridge').resolve()), mode], cwd=tmp, capture_output=True,
                                   text=True, timeout=10)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(message, p.stderr)


COMM = """
module communication
 use mpi,only:me
 implicit none
 real(8),allocatable::terms(:)
 real(8)::expected
 integer::gathers,reductions
contains
 subroutine comm_allgatherv(packet,received,counts,offsets,comm)
  real(8)::packet(:),received(:)
  integer::counts(:),offsets(:),comm,i,p,n,l,h
  if(comm/=19)error stop 41
  gathers=gathers+1
  p=size(counts);n=size(terms)
  do i=1,p
   l=(i-1)*n/p;h=i*n/p
   if(counts(i)/=h-l+1.or.offsets(i)/=l+i-1)error stop 42
   received(l+i)=10d0+i
   received(l+i+1:h+i)=terms(l+1:h)
   if(i==me.and.size(packet)/=h-l+1)error stop 43
   if(i==me)then
    if(any(packet/=received(l+i:h+i)))error stop 44
   endif
  enddo
 end subroutine
 subroutine comm_summation(ex,energy,comm)
  integer::comm
  real(8)::ex,energy
  if(comm/=17.or.ex/=expected.or.gathers/=1)error stop 45
  reductions=reductions+1
  energy=ex+123d0
 end subroutine
end module
"""

STUB = """
 logical function native_integer_occupation(s)
  type(s_dft_system)::s
  native_integer_occupation=.true.
 end function
 subroutine comm_summation(flags,total,n,comm)
  integer::flags(3),total(3),n,comm
  if(n/=3.or.comm/=71)error stop 60
  total=flags
  if(mode=='acepeerchange'.and.votes==0)total(2)=1
  if(mode=='fallback')total(1)=1
  if(mode=='peerplan')total(3)=1
 end subroutine
 real(8) function system_exchange_fraction(s)
  type(s_dft_system)::s
  system_exchange_fraction=0.5d0
 end function
 subroutine exx_ace_clear(ace)
  type(s_exx_ace)::ace
  if(allocated(ace%factors))deallocate(ace%factors)
 end subroutine
 subroutine exx_blas_thread_control()
 end subroutine
 subroutine exx_ace_build(ace,shared,action,dv,ierr,thread_control)
  use mpi,only:mail,me
  type(s_exx_ace)::ace
  complex(8)::shared(:,:,:),action(:,:,:)
  real(8)::dv
  integer::ierr
  external thread_control
  if(votes/=4.or.any(action/=conjg(shared)).or.dv/=2d0)error stop 46
  ierr=merge(1,0,mode=='acelocal'.or.mode=='acefatal'.or.mode=='acechecked')
  if(ierr/=0)return
  ace%factors=-action
  ace%dv=dv
  ace%condition=10d0+me
  mail=-mail
 end subroutine
 subroutine check_k_algorithm(trial,s)
  type(s_exx_rt_state)::trial
  type(s_dft_system)::s
  if(.not.allocated(trial%native_kernel))error stop 20
 end subroutine
 subroutine recovery_agree(a,stage,failed,status)
  type(s_parallel_info)::a
  integer::stage,status
  logical::failed
  if(stage/=30.or.a%icomm_rko/=71)error stop 21
  if(failed)status=stage
 end subroutine
 subroutine apply_distributed(source,target,action,ki,ierr,trial,s)
  use mpi,only:mail,lengths,calls
  type(s_parallel_info)::ki
  type(s_exx_rt_state)::trial
  type(s_dft_system)::s
  complex(8),intent(in)::source(:,:,:),target(:,:,:)
  complex(8),intent(out)::action(:,:,:)
  integer::ierr,i,j,k
  if(ki%icomm_k/=53.or.calls/=1.or.votes/=3)error stop 22
  if(trial%native_kernel%first/=ki%ik_s.or.trial%native_kernel%count/=ki%numk)error stop 23
  if(any(shape(source)/=[60,s%no,ki%numk]).or.any(source/=target))error stop 24
  do k=1,ki%numk
   do j=1,s%no
    do i=1,60
     if(source(i,j,k)/=cmplx(100*(ki%ik_s+k-1)+j,-i,8))error stop 25
    enddo
   enddo
  enddo
  action=conjg(source)
  ! Independent expected reply packets from all peers, including self.
  lengths=transpose(lengths)
  do i=1,size(mail,1)
   mail(i,:,:)=conjg(transpose(mail(i,:,:)))
  enddo
  ierr=merge(1,0,mode=='failed'.or.mode=='recover')
 end subroutine
"""

DRIVER = """
end module
program test
 use adapter
 use communication
 use mpi,only:mail,lengths,me,calls
 implicit none
 call get_command_argument(1,mode)
 call check(2,2,8,4)
 call check(3,4,17,11)
contains
 subroutine check_peer_fallback(s,mg,a,local,owner)
  type(s_dft_system)::s
  type(s_rgrid)::mg
  type(s_parallel_info)::a
  type(s_exx_rt_state)::owner
  complex(8)::local(:,:,:)
  character(16)::saved
  saved=mode;mode='fallback'
  if(taylor_try_shared(s,mg,a,local,owner))error stop 68
  mode=saved
 end subroutine
 subroutine check(p,o,nk,no)
  integer::p,o,nk,no,k,r,i,j,l,x,y,h,t,u
  type(s_parallel_info)::a
  type(s_rgrid)::mg
  type(s_dft_system)::s
  type(s_exx_rt_state)::owner,snapshot
  complex(8),allocatable::ref(:,:,:),result(:,:,:)
  s%nk=nk;s%no=no;s%kmesh=[nk,1,1]
  allocate(s%vec_k(3,nk),ref(60,no,nk),owner%native_kernel,s%rocc(no,nk,1),s%wtk(nk))
  s%rocc=1d0;s%wtk=1d0/nk
  owner%recover_errors=mode/='acechecked'
  s%vec_k=0;s%hgs=1;s%primitive_a=0;s%primitive_b=0
  owner%native_kernel%first=-77
  owner%recover_errors=owner%recover_errors.and.mode/='failed'
  owner%cache_marker=551
  do k=1,nk
   do j=1,no
    do i=1,60
     ref(i,j,k)=cmplx(100*k+j,-i,8)
    enddo
   enddo
  enddo
  a%isize_k=p;a%isize_o=o;a%isize_ko=p*o
  allocate(a%numo_all(0:o-1),a%io_s_all(0:o-1),a%io_e_all(0:o-1))
  do i=0,o-1
   a%io_s_all(i)=i*no/o+1;a%io_e_all(i)=(i+1)*no/o
   a%numo_all(i)=a%io_e_all(i)-a%io_s_all(i)+1
  enddo
  do k=0,p-1
   a%id_k=k;a%ik_s=k*nk/p+1;a%ik_e=(k+1)*nk/p;a%numk=a%ik_e-a%ik_s+1
   allocate(terms(a%numk))
   expected=0d0
   do j=1,a%numk
    i=a%ik_s+j-1
    ! Keep uniform weights and stress rounding in the mock energy fold.
    s%rocc(:,i,1)=merge(2d0**54,1d0,j==1)
    terms(j)=0.25d0*sum(sum(real(conjg(ref(:,:,i))*conjg(ref(:,:,i)),8),dim=1)*s%rocc(:,i,1))*2d0*s%wtk(i)
    expected=expected+terms(j)
   enddo
   do r=0,o-1
    me=r+1;a%id_ko=k*o+r;a%id_o=r
    a%io_s=r*no/o+1;a%io_e=(r+1)*no/o;a%numo=a%io_e-a%io_s+1
    allocate(mail(60*no*a%numk,o,o),lengths(o,o))
    mail=0
    do i=1,o
     x=(i-1)*no/o+1;y=i*no/o
     do j=1,o
      t=a%ik_s+(j-1)*a%numk/o;u=a%ik_s-1+j*a%numk/o
      h=size(ref(:,x:y,t:u));lengths(i,j)=h
      mail(:h,i,j)=reshape(ref(:,x:y,t:u),[h])
     enddo
    enddo
    votes=0;syncs=0;calls=0;builds=0;releases=0
    owner%step_error=merge(20,0,mode=='prior')
    allocate(result(1,1,1));result=-7
    x=a%io_s;y=a%io_e;t=a%ik_s;u=a%ik_e
    l=merge(59,60,mode=='bad')
    if(index(mode,'ace')==1)then
     gathers=0;reductions=0
     owner%ace%factors=result;owner%cached_source=result
     owner%ace%condition=-9;owner%exx_exchange_energy=-11
     owner%scf_operator_damped=.true.;owner%factor_prediction_installed=.true.
     if(mode=='acepeerchange'.or.mode=='acedamped'.or.mode=='acepredicted'.or.mode=='acechanged')then
      owner%cached_source=ref(:,x:y,t:u);owner%ace%factors=owner%cached_source
      owner%ace%dv=s%hvol
      owner%scf_operator_damped=mode=='acedamped'
      owner%factor_prediction_installed=mode=='acepredicted'
      if(mode=='acechanged')owner%cached_source(1,1,1)=0
     endif
     if(.not.taylor_try_shared(s,mg,a,ref(:l,x:y,t:u),owner))error stop 61
    else
     call taylor_shared_exchange(s,mg,a,ref(:l,x:y,t:u),result,owner)
    endif
    if(owner%native_kernel%first/=-77.or.owner%cache_marker/=551)error stop 30
    if(index(mode,'ace')==1.and.mode/='acelocal'.and.mode/='acepeer')then
     if(calls/=2.or.votes/=5.or.reductions/=1.or.owner%step_error/=0)error stop 47
     if(any(owner%ace%factors/=-conjg(ref(:,x:y,t:u))))error stop 48
     if(any(owner%cached_source/=ref(:,x:y,t:u)))error stop 49
     if(owner%ace%condition/=10d0+o.or.owner%ace%dv/=2d0)error stop 50
     if(owner%exx_exchange_energy/=expected+123d0)error stop 51
     if(owner%scf_operator_damped.or.owner%factor_prediction_installed)error stop 52
     call rt_values_copy(owner,snapshot,.false.)
     if(allocated(snapshot%shared_plan).or.allocated(snapshot%native_kernel))error stop 78
     if(.not.allocated(owner%shared_plan))error stop 79
     if(.not.allocated(owner%shared_plan%kernel).or..not.allocated(owner%native_kernel))error stop 80
     if(any(snapshot%ace%factors/=owner%ace%factors))error stop 81
     ! Hot hit must leave the communication and kernel counters unchanged.
     if(.not.taylor_try_shared(s,mg,a,ref(:,x:y,t:u),owner))error stop 62
     if(calls/=2.or.votes/=5.or.reductions/=1.or.gathers/=1)error stop 63
     a%isize_r=2
     if(taylor_try_shared(s,mg,a,ref(:,x:y,t:u),owner))error stop 64
     a%isize_r=1
     s%nk=p*o-1
     if(taylor_try_shared(s,mg,a,ref(:,x:y,t:u),owner))error stop 65
     s%nk=nk
     theory='dft'
     if(taylor_try_shared(s,mg,a,ref(:,x:y,t:u),owner))error stop 66
     theory='tddft_response'
     a%id_ko=-1
     if(taylor_try_shared(s,mg,a,ref(:,x:y,t:u),owner))error stop 67
     a%id_ko=k*o+r
     call check_peer_fallback(s,mg,a,ref(:,x:y,t:u),owner)
     if(mode=='ace')then
      do i=1,5
       ! Reset synthetic peer replies after the previous factor return.
       lengths=transpose(lengths)
       do j=1,size(mail,1)
        mail(j,:,:)=-conjg(transpose(mail(j,:,:)))
       enddo
       votes=0;syncs=0;calls=0;gathers=0;reductions=0
       select case(i)
       case(1)
        owner%cached_source(1,1,1)=0
       case(2)
        s%hgs(1)=s%hgs(1)+1
       case(3)
        s%vec_k(1,nk)=s%vec_k(1,nk)+1
       case(4)
        mode='peerplan'
       case(5)
        mode='acelocal';owner%scf_operator_damped=.true.
       end select
       if(.not.taylor_try_shared(s,mg,a,ref(:,x:y,t:u),owner))error stop 70
       if(builds/=min(i,4).or.releases/=merge(4,i-1,i==5))error stop 71
       if(syncs/=merge(0,1,i==1.or.i==5))error stop 72
       if(any(owner%ace%factors/=-conjg(ref(:,x:y,t:u))))error stop 73
       if(owner%exx_exchange_energy/=expected+123d0)error stop 74
       if(i==5)then
        if(owner%step_error/=30.or.allocated(owner%shared_plan).or.calls/=1)error stop 75
       else
        if(calls/=2.or.reductions/=1.or.gathers/=1)error stop 76
       endif
       mode='ace'
      enddo
     endif
    else if(index(mode,'ace')==1)then
     if(calls/=1.or.gathers/=0.or.reductions/=0.or.owner%step_error/=30)error stop 53
     if(any(owner%ace%factors/=-7).or.any(owner%cached_source/=-7))error stop 54
     if(owner%ace%condition/=-9.or.owner%exx_exchange_energy/=-11)error stop 55
     if(.not.owner%scf_operator_damped.or..not.owner%factor_prediction_installed)error stop 56
    else if(mode=='ok')then
     if(calls/=2.or.votes/=4.or.owner%step_error/=0)error stop 31
     if(any(shape(result)/=[60,a%numo,a%numk]))error stop 32
     if(any(result/=conjg(ref(:,x:y,t:u))))error stop 33
    else
     if(size(result)/=1.or.any(result/=-7))error stop 34
     if(calls/=merge(0,1,mode=='prior'))error stop 35
     if(owner%step_error/=merge(20,30,mode=='prior'))error stop 36
    endif
    call taylor_plan_clear(owner)
    call taylor_plan_clear(owner)
    if(builds/=releases)error stop 77
    deallocate(mail,lengths,result)
   enddo
   deallocate(terms)
  enddo
 end subroutine
end program
"""

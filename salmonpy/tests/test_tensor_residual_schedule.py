"""Replay tensor convergence control with scripted MPI results and no field kernel."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class TensorResidualSchedule(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_confirmed_and_budget_exits(self):
        src = (ROOT / 'native/nonuniform_tensor.f90').read_text(encoding='utf-8')
        def routine(name):
            start = src.index(f' subroutine {name}(')
            return src[start:src.index(' end subroutine', start)] + ' end subroutine\n'
        start = src.index(' real(8) function local_dot(')
        local = src[start:src.index(' end function', start)] + ' end function\n'
        solve = routine('tensor_solve')
        site = 'do i=1,size(r,2)'
        self.assertEqual(solve.count(site), 2)
        for counter in ('initial_sites', 'update_sites'):
            solve = solve.replace(site + '\n', f'{site};{counter}={counter}+1\n', 1)
        # Check each local batch before MPI replaces it with scripted global values.
        for width, reduction in enumerate(('next_rho=parallel_sum(', 'call parallel_sums(t%grid%parallel,dots(1:2),',
                                           'call parallel_sums(t%grid%parallel,dots,'), 1):
            self.assertEqual(solve.count(reduction), 1)
            solve = solve.replace(reduction, f'call check_dots(t,dots(:{width}))\n    ' + reduction)
        control = (local.replace('local_dot(', 'weighted_input(') + routine('tensor_apply')
                   + routine('solver_apply') + solve)
        self.run_mock(MOCK.replace('!CONTROL', control))

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_tensor_interior_before_wait(self):
        src = (ROOT / 'native/nonuniform_tensor.f90').read_text(encoding='utf-8')
        control = src[src.index(' subroutine gather('):src.index(' real(8) function dot_weighted(')]
        # Observe scheduling in the extracted code, without any production counters.
        marker = '     call tensor_model_gather(grid,v,[i,j,k],model,mean,variance)'
        self.assertEqual(control.count(marker), 1)
        control = control.replace(marker, '     gathers=gathers+1\n     if(pending)early_calls=early_calls+1\n'+marker)
        control += src[src.index(' subroutine solver_apply('):src.index(' subroutine tensor_solve(')]
        allocation = '     allocate(face(a*b+b*c+c*a),stat=status)'
        self.assertEqual(control.count(allocation), 1)
        control = control.replace(allocation, '     attempts=attempts+1\n     if(fail_alloc)then\n'
                                  '      status=1\n     else\n' + allocation + '\n     endif')
        self.run_mock(INTERIOR.replace('!CONTROL', control))

    def run_mock(self, source):
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*cmd):
                subprocess.run(cmd, check=True, cwd=tmp)
            Path(tmp, 'mock.f90').write_text(source, encoding='utf-8')
            shutil.copyfile(ROOT / 'native/nonuniform_parallel.f90', Path(tmp, 'transport.f90'))
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-fcheck=all', '-c', 'transport.f90', 'mock.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'transport.o', 'mock.o', '-o', 'mock')
            run(str(Path(tmp, 'mock').resolve()))


INTERIOR = """
program interior
 use ieee_arithmetic
 implicit none
 type partition
  logical::overlap_tensor=.true.
 end type
 type s_tensor_metric
  type(partition)::parallel
  integer::dims(3)
  logical::diagonal_only=.false.
  integer,allocatable::owner(:,:,:,:)
  real(8),allocatable::weight(:,:,:,:),volume(:,:,:),model_matrix(:,:,:),diag(:,:,:,:),coefficient(:,:,:,:,:)
 end type
 logical::pending
 integer::early_calls,posts,waits,rank,gathers,attempts
 logical::fail_alloc,fail_wait
 real(8),allocatable::received(:,:,:,:)
 do rank=0,1
  call check([7,6,8])
  call check([4,4,4])
  call check([4,8,7])
  call check([3,6,5])
  call check([5,3,6])
  call check([6,5,3])
 enddo
contains
 subroutine check(n)
  integer::n(3),i,j,k,d,s,status
  type(s_tensor_metric)::g
  real(8),allocatable::v(:,:,:,:),ref(:,:,:,:),out(:,:,:,:),workspace(:)
  g%dims=n
  allocate(v(3,n(1),n(2),n(3)))
  allocate(ref,out,received,g%diag,g%weight,mold=v)
  allocate(g%volume(n(1),n(2),n(3)),g%owner(3,n(1),n(2),n(3)),g%model_matrix(3,3,0:2))
  g%volume=1d0;g%model_matrix=0d0
  g%model_matrix(1,2,1)=.125d0;g%model_matrix(2,1,1)=.125d0
  g%model_matrix(3,2,2)=-.2d0;g%model_matrix(2,3,2)=-.2d0
  do k=1,n(3)
  do j=1,n(2)
  do i=1,n(1)
  do d=1,3
   s=i+3*j+7*k+d+rank
   g%owner(d,i,j,k)=1+mod(s/3,2)
   g%weight(d,i,j,k)=1d0+.05d0*mod(s,5)
   g%diag(d,i,j,k)=1.1d0+.1d0*d
   received(d,i,j,k)=(-1d0)**s*scale(real(s,8),mod(s,13)-6)
  enddo
  enddo
  enddo
  enddo
  pending=.false.;early_calls=0;posts=0;waits=0;gathers=0;attempts=0
  fail_alloc=.false.;fail_wait=.false.
  v=received
  call tensor_apply(g,v,ref,exchange_status=status,owned_output=.true.)
  if(status/=0.or.posts/=1.or.waits/=1.or.early_calls/=0)error stop 31
  if(gathers/=2*product(n))error stop 38
  gathers=0
  v=ieee_value(0d0,ieee_quiet_nan)
  v(:,2:n(1)-1,2:n(2)-1,2:n(3)-1)=received(:,2:n(1)-1,2:n(2)-1,2:n(3)-1)
  call tensor_apply(g,v,out,exchange_status=status,owned_output=.true.,tensor_mask=5)
  if(status/=0.or.pending.or.posts/=2.or.waits/=2)error stop 32
  if(early_calls/=2*product(n-3))error stop 33
  if(gathers/=2*product(n))error stop 39
  if(minval(n)>=4)then
   if(attempts/=1)error stop 40
  else
   if(attempts/=0)error stop 41
  endif
  if(any(transfer(out,[0_8])/=transfer(ref,[0_8])))error stop 34
  if(minval(n)>=4)then
   attempts=0
   do s=1,5
    ! Fail once, retry, reuse twice, then fail while waiting.
    fail_alloc=s==1;fail_wait=s==5
    if(allocated(workspace))workspace=ieee_value(0d0,ieee_quiet_nan)
    received=-received;ref=-ref
    v=received
    call solver_apply(g,v,out,.true.,.false.,5,status,workspace)
    if(pending.or.posts/=2+s.or.waits/=2+s.or.attempts/=min(s,2))error stop 44
    if(fail_wait)then
     if(status/=6.or.allocated(workspace))error stop 45
    else
     if(status/=0.or.any(transfer(out,[0_8])/=transfer(ref,[0_8])))error stop 46
     if(allocated(workspace).eqv.fail_alloc)error stop 47
     if(allocated(workspace))then
      if(size(workspace)/=sum((n-3)*cshift(n-3,1)))error stop 48
     endif
    endif
   enddo
  endif
  deallocate(received)
 end subroutine
 subroutine parallel_exchange(part,v,status,from_synced_e,tensor_phase)
  type(partition)::part
  real(8)::v(:,:,:,:)
  integer::status
  logical,optional::from_synced_e
  integer,optional::tensor_phase
  status=0
  if(.not.present(tensor_phase))error stop 35
  if(tensor_phase==15)then
   if(.not.pending)error stop 36
   waits=waits+1;pending=.false.;v=received
   if(fail_wait)status=6
  else
   if(pending)error stop 37
   posts=posts+1;pending=.true.
  endif
 end subroutine
!CONTROL
end program
"""


MOCK = """
module mock_collectives
 use iso_c_binding
 implicit none
 integer::calls,widths(16),sums,fail_width=0
 real(8)::script(16),reference(16)
 logical::recording,pending=.false.,fail_finish=.false.
contains
 integer(c_int) function mock_sum(n,op,ptr) bind(C)
  integer(c_int),value::n,op
  type(c_ptr),value::ptr
  real(c_double),pointer::values(:)
  integer::i
  if(op/=0.or.n<1.or.n>3)error stop 13
  call c_f_pointer(ptr,values,[n])
  calls=calls+1;widths(calls)=n
  do i=1,n
   if(.not.recording)then
    if(transfer(values(i),0_8)/=transfer(reference(sums-n+i),0_8))error stop 14
   endif
  enddo
  values=script(sums-n+1:sums)
  mock_sum=merge(6,0,n==fail_width)
 end function
end module
program mock
 use ieee_arithmetic
 use mock_collectives
 use salmonpy_nonuniform_parallel,only:partition=>s_grid_parallel,parallel_sum,parallel_sums,parallel_owned
 implicit none
 type s_tensor_metric
  type(partition)::parallel
  real(8),allocatable::model_matrix(:,:,:)
  integer::dims(3)=[3,4,5]
  real(8)::diag(3,3,4,5)=1d0,weight(3,3,4,5)=1d0
 end type
 type s_tensor_grid
  type(s_tensor_metric)::grid
  real(8),dimension(3,3,4,5)::x=0,b=1,r=0,z=0,p=0,ap=0
  real(8)::rtol=.125d0,max_residual=0
  integer::iterations=0,maxiter=2,budget_hits=0
 end type
 type(s_tensor_grid)::checked,fast
 integer::rank,halos,applies,fail_at=0,scenario
 integer::initial_sites=0,update_sites=0
 integer(8)::inputs(18,16),dots_a(18,16),dots_b(18,16)
 real(8)::nan
 nan=ieee_value(0d0,ieee_quiet_nan)
 do rank=0,1
  do scenario=0,3
  ! Each rank receives the same scripted global dots, with distinct local fields.
  ! Exact tolerance after one update, then convergence before the first update.
  call replay([1d0,4d0,1d0,1d0,1d0,0d0,.0625d0,.0625d0],2,1,1,0,0)
  call replay([1d0,4d0,0d0,.04d0,.04d0],2,1,0,0,0)
  ! Two search directions and a final true residual.
  call replay([1d0,4d0,1d0,2d0,.5d0,1d0,2d0,.5d0,.04d0],2,0,2,0,0)
  ! Budget exhausted, including a rejected apparent convergence.
  call replay([1d0,4d0,1d0,1d0,1d0,1d0],1,0,1,1,0)
  call replay([1d0,4d0,0d0,1d0,1d0,1d0,1d0,1d0],1,0,1,1,0)
  ! Rejected first check, followed by a successful check after a restart.
  call replay([1d0,4d0,0d0,1d0,1d0,1d0,1d0,0d0,.01d0,.01d0],2,1,1,0,0)
  call replay([1d0,4d0,0d0,nan],2,0,0,0,4)
  call replay([1d0,4d0,0d0,ieee_value(0d0,ieee_positive_inf)],2,0,0,0,4)
  ! At the limit even a small final residual must be evaluated, not skipped.
  call replay([1d0,4d0,1d0,1d0,1d0,.0625d0],1,0,1,0,0)
  call replay([0d0,0d0],2,0,0,0,0)
  enddo
  scenario=0
  call failed_input()
  call failed_batch()
 enddo
contains
 subroutine setup(t)
  type(s_tensor_grid),intent(out)::t
  t=s_tensor_grid();t%b=rank+1
  t%grid%parallel%active=.true.;t%grid%parallel%core=[1,2,3]
  t%grid%parallel%overlap_tensor=.true.
  t%grid%parallel%compact_tensor=.true.
  t%grid%diag(2,:,:,:)=1.25d0
  if(scenario/=0)then
   ! Same complete model table, different local owners. Model 2 is absent on rank 0.
   allocate(t%grid%model_matrix(3,3,0:2))
   t%grid%model_matrix=0d0
   t%grid%model_matrix(2,2,1)=1.25d0
   t%grid%model_matrix(2,2,2)=2.5d0
   if(rank==1)t%grid%diag(2,:,:,3)=2.5d0
   if(scenario>=2)then
    t%grid%model_matrix(1,3,2)=tiny(1d0)
    t%grid%model_matrix(3,1,2)=tiny(1d0)
    if(scenario==3)then
     t%grid%model_matrix(1,2,1)=.125d0
     t%grid%model_matrix(2,1,1)=.125d0
    endif
   endif
  endif
  t%grid%weight(2,:,:,:)=.3d0
  t%grid%weight(:,:,:,3)=.7d0
  t%grid%parallel%reduce=c_funloc(mock_sum)
  calls=0
 end subroutine
 subroutine failed_batch()
  integer::status
  script=1d0;recording=.true.
  do fail_width=2,3
   call setup(fast)
   halos=0;sums=0;applies=0
   call tensor_solve(fast,status,.true.)
   if(status==0.or.calls/=merge(1,3,fail_width==3))error stop 15
  enddo
  fail_width=0
 end subroutine
 subroutine failed_input()
  integer::status
  integer,parameter::prior_sums(3)=[0,3,5]
  ! Initial x, first search direction, then final x at the iteration limit.
  script=1d0;recording=.true.
  do fail_at=1,3
   call setup(fast);fast%maxiter=1
   halos=0;sums=0;applies=0
   call tensor_solve(fast,status,.true.)
   if(status==0.or.halos/=fail_at.or.applies/=fail_at-1)error stop 10
   if(sums/=prior_sums(fail_at))error stop 11
  enddo
  fail_at=0
  call setup(fast)
  halos=0;sums=0;applies=0;fail_finish=.true.
  call tensor_solve(fast,status,.true.)
  if(status==0.or.halos/=1.or.applies/=0.or.sums/=0.or.pending)error stop 20
  fail_finish=.false.
 end subroutine
 subroutine replay(dots,limit,saved,it,hits,expected)
  real(8),intent(in)::dots(:)
  integer,intent(in)::limit,saved,it,hits,expected
  logical::owned_solution
  integer::status,baseline
  call setup(checked);checked%maxiter=limit;fast=checked
  script=0d0;script(:size(dots))=dots
  halos=0;sums=0;applies=0
  recording=.true.
  initial_sites=0;update_sites=0
  call tensor_solve(checked,status,owned_solution=owned_solution)
  if(initial_sites/=0.or.update_sites/=0)error stop 49
  if(owned_solution)error stop 25
  if(status/=expected.or.sums/=size(dots))error stop 1
  if(halos/=2*applies)error stop 6
  if(calls/=sums.or.any(widths(:calls)/=1))error stop 16
  recording=.false.;calls=0
  baseline=applies;halos=0;sums=0;applies=0
  if(scenario==1)then
   fast%x=nan
   fast%x(:,2,2:3,2:4)=0d0
   fast%p=nan
  endif
  call tensor_solve(fast,status,.true.,owned_solution)
  if(initial_sites/=product(fast%grid%parallel%core).or.update_sites/=it*initial_sites)error stop 50
  if(status/=expected.or.sums/=max(3,size(dots)-saved))error stop 2
  if(owned_solution.neqv.(scenario/=0))error stop 26
  if(scenario==1)then
   if(halos/=0.or.applies/=0)error stop 27
  else
   if(applies/=baseline-saved.or.halos/=applies)error stop 28
  endif
  if(widths(1)/=3.or.count(widths(:calls)==2)/=min(it,limit-1))error stop 17
  if(calls/=sums-2-min(it,limit-1))error stop 18
  if(fast%iterations/=it.or.fast%budget_hits/=hits)error stop 3
  if(checked%iterations/=it.or.checked%budget_hits/=hits)error stop 4
  if(owned_solution)then
   call compare_owned(fast%x,checked%x)
  else
   if(any(transfer(fast%x,[0_8])/=transfer(checked%x,[0_8])))error stop 5
  endif
  if(transfer(fast%max_residual,0_8)/=transfer(checked%max_residual,0_8))error stop 7
  call compare_owned(fast%ap,checked%ap)
  call compare_owned(fast%p,checked%p)
  call compare_owned(fast%r,checked%r)
  call compare_owned(fast%z,checked%z)
 end subroutine
 subroutine compare_owned(a,b)
  real(8)::a(:,:,:,:),b(:,:,:,:)
  if(any(transfer(a(:,2,2:3,2:4),[0_8])/=transfer(b(:,2,2:3,2:4),[0_8])))error stop 8
 end subroutine
 subroutine parallel_exchange(part,v,status,from_synced_e,tensor_phase)
  integer,optional::tensor_phase
  type(partition)::part
  real(8)::v(:,:,:,:)
  integer::status
  logical,optional::from_synced_e
  logical::ghost(3,3,4,5)
  ghost=.true.;ghost(:,2,2:3,2:4)=.false.
  status=0
  if(present(tensor_phase))then
   if(tensor_phase==15)then
    if(.not.pending)error stop 21
    pending=.false.
    if(fail_finish)status=6
    where(ghost)v=77d0-rank
    return
   endif
   if(scenario==0.and.tensor_phase/=14)error stop 22
   if(scenario==2.and.tensor_phase/=18)error stop 29
   if(scenario==3.and.tensor_phase/=19)error stop 30
  endif
  if(pending)error stop 23
  halos=halos+1
  if(halos==fail_at)then
   status=6
   return
  endif
  if(present(tensor_phase))then
   pending=.true.
   where(ghost)v=nan
  else
   where(ghost)v=77d0-rank
  endif
 end subroutine
 subroutine tensor_add_coupling(grid,v,out,pass,face)
  real(8),allocatable::face(:)
  integer::pass
  type(s_tensor_metric)::grid
  real(8)::v(:,:,:,:),out(:,:,:,:)
  logical::ghost(3,3,4,5)
  ghost=.true.;ghost(:,2,2:3,2:4)=.false.
  if(pass/=0.or.any(ghost.and.v/=77d0-rank))error stop 9
  applies=applies+1
  call trace_owned(v,inputs(:,applies))
  ! Poison unused output ghosts. The mock stencil needs both X neighbours.
  if(pending.or.any(transfer(out,[0_8])/=transfer(grid%diag*v,[0_8])))error stop 24
  if(scenario==0.or.scenario==3.or.(scenario==2.and.rank==1)) &
   out(:,2,:,:)=out(:,2,:,:)+.125d0*(v(:,1,:,:)+v(:,3,:,:))
  where(ghost)out=nan
 end subroutine
 subroutine trace_owned(v,bits)
  real(8)::v(:,:,:,:)
  integer(8)::bits(:)
  if(recording)then
   bits=transfer(v(:,2,2:3,2:4),[0_8])
  else
   if(any(bits/=transfer(v(:,2,2:3,2:4),[0_8])))error stop 12
  endif
 end subroutine
 real(8) function dot_weighted(grid,a,b)
  type(s_tensor_metric)::grid
  real(8)::a(:,:,:,:),b(:,:,:,:)
  dot_weighted=parallel_sum(grid%parallel,local_dot(grid,a,b))
 end function
 ! Compare every fused batch against the original scalar reductions, including
 ! the zero-RHS residual that the checked solver does not normally request.
 subroutine check_dots(t,dots)
  type(s_tensor_grid),intent(in)::t
  real(8),intent(in)::dots(:)
  real(8)::expected(3)
  integer::n
  n=size(dots)
  expected(1)=local_dot(t%grid,t%r,t%z)
  if(n==3)expected(2)=local_dot(t%grid,t%b,t%b)
  if(n>1)expected(n)=local_dot(t%grid,t%r,t%r)
  if(any(transfer(dots,[0_8])/=transfer(expected(:n),[0_8])))error stop 43
 end subroutine
 real(8) function local_dot(grid,a,b)
  type(s_tensor_metric)::grid
  real(8)::a(:,:,:,:),b(:,:,:,:)
  sums=sums+1
  local_dot=weighted_input(grid,a,b)
  if(.not.ieee_is_finite(local_dot))error stop 19
  if(recording)reference(sums)=local_dot
  ! Zero RHS returns before the checked path requests the initial residual.
  if(sums==3.and.script(2)==0d0)then
   reference(sums)=local_dot
   return
  endif
  call trace_owned(a,dots_a(:,sums))
  call trace_owned(b,dots_b(:,sums))
 end function
!CONTROL
end program
"""

"""Emit a synthetic lifecycle probe using production Taylor control and FFTW.
Compile with -cpp -DUSE_MPI and the XC kernel, FFT and consensus modules.
Synthetic action only. Compile exx_ace.f90 before adapter and link LAPACK.
Split generated source before "module adapter": compile communication
first, then exx_fft_consensus, then adapter and driver. Link FFTW3 and BLAS.
Audit the solver sources, generated sources and all application objects.
"""
from pathlib import Path
import runpy

root = Path(__file__).resolve().parents[1]
xc = root / 'runtime/sources/solver/src/xc'
src = (xc/'exx_native.f90').read_text(encoding='utf-8')
state = (xc/'exx_rt_state.f90').read_text(encoding='utf-8')
mock = runpy.run_path(str(root/'salmonpy/tests/test_hse_taylor_init.py'))['MOCK']


def part(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


print("""
module communication
 use mpi
 implicit none
 real(8)::last_fold
 integer::folds=0
 interface comm_summation
  module procedure sum_code,sum_energy
 end interface
contains
 subroutine comm_allgatherv(packet,received,counts,offsets,comm)
  real(8),intent(in)::packet(:)
  real(8),intent(out)::received(:)
  integer,intent(in)::counts(:),offsets(:),comm
  integer::ierr
  call MPI_Allgatherv(packet,size(packet),MPI_DOUBLE_PRECISION,received,counts,offsets,MPI_DOUBLE_PRECISION,comm,ierr)
  if(ierr/=MPI_SUCCESS)error stop 51
 end subroutine
 subroutine sum_energy(a,b,comm)
  real(8)::a,b
  integer::comm,ierr
  last_fold=a
  folds=folds+1
  call MPI_Allreduce(a,b,1,MPI_DOUBLE_PRECISION,MPI_SUM,comm,ierr)
  if(ierr/=MPI_SUCCESS)error stop 52
 end subroutine
 subroutine sum_code(a,b,comm)
  integer::a,b,comm,ierr
  call MPI_Allreduce(a,b,1,MPI_INTEGER,MPI_SUM,comm,ierr)
 end subroutine
 subroutine comm_get_max(a,b,n,comm)
  integer::n,comm,ierr
  real(8)::a(n),b(n)
  call MPI_Allreduce(a,b,n,MPI_DOUBLE_PRECISION,MPI_MAX,comm,ierr)
 end subroutine
 subroutine comm_get_groupinfo(comm,r,n)
  integer::comm,r,n,ierr
  call MPI_Comm_rank(comm,r,ierr)
  call MPI_Comm_size(comm,n,ierr)
 end subroutine
end module
""")
types = part(mock, 'module adapter', 'contains\n subroutine comm_hse_sum')
types = types.replace(part(types, ' type s_exx_ace', ' type s_exx_rt_state'), '')
types = types.replace(' use exx_k_exchange', ''' use iso_c_binding
 use mpi
 use exx_ace,only:s_exx_ace,exx_ace_build,exx_ace_clear,ace_checked_step
 use exx_k_exchange, destroy=>exx_k_kernel_destroy''')
plan = part(state, ' type taylor_plan', ' public::taylor_plan_clear')
print(types.replace(' type s_exx_rt_state\n', plan + ''' type s_exx_rt_state
  type(taylor_plan),allocatable::shared_plan
'''))
print("""
 integer::made=0,freed=0,actions=0,me
 logical::inject=.false.,bad_metric=.false.
 real(8)::factor_error=0d0
 real(8)::worst=0d0
contains
 subroutine exx_k_kernel_destroy(op)
  type(exx_k_kernel)::op
  if(.not.c_associated(op%forward).or..not.c_associated(op%backward))error stop 11
  call destroy(op)
  if(c_associated(op%forward).or.c_associated(op%backward).or.allocated(op%work).or. &
     allocated(op%omp_fft%forward).or.allocated(op%omp_fft%backward).or.allocated(op%kernel))error stop 12
  freed=freed+1
 end subroutine
 subroutine comm_hse_sum(code,total,comm,stage)
  integer,intent(in)::code,comm
  integer::total,ierr
  character(*)::stage
  call MPI_Allreduce(code,total,1,MPI_INTEGER,MPI_SUM,comm,ierr)
  if(stage=='Taylor shared kernel'.and.total==0)made=made+1
 end subroutine
 subroutine comm_summation(a,b,n,comm)
  integer::n,comm,ierr,a(n),b(n)
  call MPI_Allreduce(a,b,n,MPI_INTEGER,MPI_SUM,comm,ierr)
 end subroutine
 logical function native_integer_occupation(s)
  type(s_dft_system)::s
  native_integer_occupation=all(s%rocc==2d0)
 end function
 real(8) function system_exchange_fraction(s)
  type(s_dft_system)::s
  system_exchange_fraction=.25d0
 end function
 subroutine exx_blas_thread_control(requested,state)
  integer,intent(in)::requested
  integer,intent(inout)::state(3)
 end subroutine
 pure real(8) function scale_for(b,k)
  integer,intent(in)::b,k
  scale_for=b+k/64d0
 end function
 subroutine check_k_algorithm(trial,s)
  type(s_exx_rt_state)::trial
  type(s_dft_system)::s
  if(any(trial%native_kernel%n/=num_rgrid).or.any(trial%native_kernel%mesh/=s%kmesh))error stop 13
 end subroutine
 subroutine recovery_agree(info,stage,failed,status)
  type(s_parallel_info)::info
  integer::stage,status
  logical::failed
  if(failed)status=stage
 end subroutine
 subroutine apply_distributed(source,target,action,ki,ierr,trial,s)
  complex(8),intent(in)::source(:,:,:),target(:,:,:)
  complex(8),intent(out)::action(:,:,:)
  type(s_parallel_info)::ki
  integer::ierr,j,b,k
  type(s_exx_rt_state)::trial
  type(s_dft_system)::s
  complex(8),allocatable::seed(:,:,:)
  real(8)::err
  actions=actions+1
  associate(op=>trial%native_kernel)
   if(op%phase_start/=ki%ik_s.or.size(op%phase,2)/=ki%numk)error stop 14
   if(op%nk/=s%nk.or.size(source,3)/=ki%numk)error stop 15
   do j=1,s%nk
    if(op%order(1+modulo(nint(s%vec_k(1,j)*s%primitive_a(1,1)*s%nk/(2*acos(-1d0))),s%nk))/=j)error stop 16
   enddo
   op%work=reshape([(cmplx(mod(j,13),mod(j,7),8),j=1,size(op%work))],shape(op%work))
   seed=op%work
   call execute_kernel_fft(op,op%forward)
   call execute_kernel_fft(op,op%backward)
   err=maxval(abs(op%work/op%nk-seed))
   if(.not.(err<1d-12))error stop 17
   worst=max(worst,err)
  end associate
  do j=1,ki%numk
   k=ki%ik_s+j-1
   do b=1,s%no
    if(count(source(:,b,j)/=0)/=1.or.abs(source(b,b,j))/=1d0)error stop 53
    action(:,b,j)=-scale_for(b,k)*source(:,b,j)
   enddo
  enddo
  if(bad_metric.and.me==15)action(:,1,:)=0
  ierr=merge(1,0,inject.and.me==15)
 end subroutine
""")
print(mock[mock.index(' real(8) function system_exchange_screening'):].replace(
    'system_rsh_alpha=3d0', 'system_rsh_alpha=.25d0').replace('system_rsh_mu=4d0', 'system_rsh_mu=0d0'))
print(part(state, ' subroutine taylor_plan_clear(', ' subroutine rt_state_clear('))
for begin, end in [('  logical function taylor_try_shared(', '  subroutine transpose_orbit_tiles(')]:
    print(part(src, begin, end).replace('    use exx_k_exchange,only:exx_k_kernel_destroy', ''))
print("""
end module
program lifecycle
 use adapter
 use communication,only:last_fold,folds
 implicit none
 type(s_dft_system)::s
 type(s_exx_rt_state)::owner
 type(s_parallel_info)::a
 type(s_rgrid)::mg
 complex(8),allocatable::local(:,:,:),previous(:,:,:)
 type(c_ptr)::forward,backward,worker_f,worker_b
 integer::ierr,n,j
 real(8)::peak,previous_energy,previous_condition,max_factor
 complex(8),allocatable::previous_factors(:,:,:)
 integer::sensitive=0,total_sensitive
 call MPI_Init(ierr)
 call MPI_Comm_size(MPI_COMM_WORLD,n,ierr)
 if(n/=16)call MPI_Abort(MPI_COMM_WORLD,1,ierr)
 call MPI_Comm_rank(MPI_COMM_WORLD,me,ierr)
 a%icomm_rko=MPI_COMM_WORLD
 a%icomm_ko=MPI_COMM_WORLD
 a%isize_ko=16
 a%id_ko=me
 owner%recover_errors=.true.
 owner%scf_operator_damped=.false.
 owner%factor_prediction_installed=.false.
 call setup(19,4,3)
 call check(1,1,0)
 call check(1,1,0)
 if(me==15)local=-local
 call check(1,2,0)
 call setup(19,4,4)
 call check(2,3,1)
 call check(2,3,1)
 s%vec_k(:,2:3)=s%vec_k(:,3:2:-1)
 call check(3,4,2)
 call setup(23,2,4)
 call check(4,5,3)
 hse_fft_layout='contiguous'
 call check(5,6,4)
 call check(5,6,4)
 if(me==7)owner%shared_plan%weights(1)=0
 call check(6,7,5)
 previous=owner%cached_source
 previous_factors=owner%ace%factors
 previous_energy=owner%exx_exchange_energy
 previous_condition=owner%ace%condition
 local=local*cmplx(0d0,1d0,8)
 inject=.true.
 call check(6,8,6)
 call verify_failure()
 call taylor_plan_clear(owner)
 owner%step_error=0
 inject=.false.
 bad_metric=.true.
 call check(7,9,7)
 call verify_failure()
 bad_metric=.false.
 owner%step_error=0
 call check(8,10,7)
 call check(8,10,7)
 call setup(16,4,3)
 call check(9,11,8)
 call check(9,11,8)
 call taylor_plan_clear(owner)
 call taylor_plan_clear(owner)
 if(allocated(owner%shared_plan).or.made/=freed)error stop 22
 call MPI_Allreduce(worst,peak,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,ierr)
 call MPI_Allreduce(factor_error,max_factor,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,ierr)
 call MPI_Allreduce(sensitive,total_sensitive,1,MPI_INTEGER,MPI_SUM,MPI_COMM_WORLD,ierr)
 if(total_sensitive==0.or.folds/=9)error stop 54
 if(me==0)print *,'PASS folds,order-sensitive checks,max factor error',folds,total_sensitive,max_factor
 if(me==0)print *,'PASS init,action,release,max_fft_error',made,actions,freed,peak
 call MPI_Comm_free(a%icomm_k,ierr)
 call MPI_Comm_free(a%icomm_o,ierr)
 call MPI_Finalize(ierr)
contains
 subroutine verify_failure()
  if(owner%step_error/=30.or.allocated(owner%shared_plan))error stop 20
  if(any(owner%cached_source/=previous).or.any(owner%ace%factors/=previous_factors))error stop 21
  if(owner%exx_exchange_energy/=previous_energy.or.owner%ace%condition/=previous_condition)error stop 55
 end subroutine
 subroutine verify_cache()
  integer::i,b,k,q,r,lo,hi
  real(8)::ex,energy,condition,grouped,partial,err
  ! The wire packet rounds each k term to binary64 before the ordered fold.
  ! A fused multiply-add in the reference would skip that rounding.
  real(8),volatile::term
  complex(8),allocatable::expected(:,:,:)
  if(any(owner%cached_source/=local).or.owner%ace%dv/=s%hvol)error stop 56
  if(any(shape(owner%ace%factors)/=shape(local)))error stop 57
  expected=0d0*local
  do q=1,a%numk
   k=a%ik_s+q-1
   do i=1,a%numo
    b=a%io_s+i-1
    expected(b,i,q)=-local(b,i,q)*sqrt(scale_for(b,k)/s%hvol)
   enddo
  enddo
  err=maxval(abs(expected-owner%ace%factors))
  if(.not.(err<1d-14))error stop 58
  factor_error=max(factor_error,err)
  ex=0d0
  grouped=0d0
  condition=0d0
  do r=0,a%isize_o-1
   lo=a%ik_s+r*a%numk/a%isize_o
   hi=a%ik_s-1+(r+1)*a%numk/a%isize_o
   partial=0d0
   do k=lo,hi
    ! Closed-form trace for five unit columns, occupations 2 and dv=2.
    term=-.5d0*(15d0+5d0*k/64d0)*s%wtk(k)
    ex=ex+term
    partial=partial+term
    condition=max(condition,(5d0+k/64d0)/(1d0+k/64d0))
   enddo
   grouped=grouped+partial
  enddo
  if(grouped/=ex)sensitive=sensitive+1
  if(ex/=last_fold.or.condition/=owner%ace%condition)then
   write(0,'(3i5,4z18.16)')me,actions,s%nk,ex,last_fold,condition,owner%ace%condition
   error stop 59
  endif
  call MPI_Allreduce(ex,energy,1,MPI_DOUBLE_PRECISION,MPI_SUM,a%icomm_k,ierr)
  if(energy/=owner%exx_exchange_energy)error stop 60
 end subroutine
 subroutine setup(nk,o,nx)
  integer::nk,o,nx,k,r,p
  logical::split
  split=.true.
  if(allocated(local))then
   split=o/=a%isize_o
   if(split)then
    call MPI_Comm_free(a%icomm_k,ierr)
    call MPI_Comm_free(a%icomm_o,ierr)
   endif
   deallocate(local,s%vec_k,s%wtk,s%rocc,a%numo_all,a%io_s_all,a%io_e_all)
  endif
  p=16/o
  k=me/o
  r=mod(me,o)
  if(split)call MPI_Comm_split(MPI_COMM_WORLD,k,r,a%icomm_o,ierr)
  if(split)call MPI_Comm_split(MPI_COMM_WORLD,r,k,a%icomm_k,ierr)
  a%isize_k=p
  a%isize_o=o
  a%id_k=k
  a%id_o=r
  s%no=5
  s%nk=nk
  s%kmesh=[nk,1,1]
  num_rgrid=[nx,4,5]
  mg%num=num_rgrid
  mg%ie=num_rgrid
  s%hgs=1d0
  s%primitive_a=0
  s%primitive_b=0
  do j=1,3
   s%primitive_a(j,j)=num_rgrid(j)
   s%primitive_b(j,j)=2*acos(-1d0)/num_rgrid(j)
  enddo
  allocate(s%vec_k(3,nk),s%wtk(nk),s%rocc(5,nk,1))
  s%vec_k=0
  do j=1,nk
   s%vec_k(1,j)=s%primitive_b(1,1)*(j-1)/nk
  enddo
  s%wtk=1d0/nk
  s%rocc=2d0
  allocate(a%numo_all(0:o-1),a%io_s_all(0:o-1),a%io_e_all(0:o-1))
  do j=0,o-1
   a%io_s_all(j)=j*5/o+1
   a%io_e_all(j)=(j+1)*5/o
  enddo
  a%numo_all=a%io_e_all-a%io_s_all+1
  a%io_s=a%io_s_all(r)
  a%io_e=a%io_e_all(r)
  a%numo=a%numo_all(r)
  a%ik_s=k*nk/p+1
  a%ik_e=(k+1)*nk/p
  a%numk=a%ik_e-a%ik_s+1
  allocate(local(product(num_rgrid),a%numo,a%numk))
  local=0
  do j=1,a%numk
   do r=1,a%numo
    local(a%io_s+r-1,r,j)=cmplx(0d0,1d0,8)**mod(j+a%ik_s+r,4)
   enddo
  enddo
 end subroutine
 subroutine check(m,x,f)
  integer::m,x,f,old
  logical::handled
  ace_checked_step=mod(x,2)==1
  old=made
  handled=taylor_try_shared(s,mg,a,local,owner)
  if(.not.handled.or.made/=m.or.actions/=x.or.freed/=f)error stop 23
  if(.not.inject.and..not.bad_metric)then
   call verify_cache()
   if(owner%step_error/=0)error stop 24
   associate(op=>owner%shared_plan%kernel)
    if(made==old)then
     if(.not.c_associated(forward,op%forward).or..not.c_associated(backward,op%backward))error stop 25
     if(.not.c_associated(worker_f,op%omp_fft%forward(1)).or. &
        .not.c_associated(worker_b,op%omp_fft%backward(1)))error stop 26
    endif
    worker_f=op%omp_fft%forward(1)
    worker_b=op%omp_fft%backward(1)
    forward=op%forward
    backward=op%backward
   end associate
  endif
  if(me==0)print *,'PASS counters',m,x,f
 end subroutine
end program
""")

! Isolated Coulomb exchange; scalar channel or packed two-component spinors, occupations in [0,1].
! Caller owns an isolated real Poisson solver and its dedicated work resources.
module exx_isolated
 use iso_c_binding,only:c_double,c_double_complex
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use iso_fortran_env,only:int64
!$ use omp_lib,only:omp_get_thread_num,omp_get_num_threads
 use exx_ace,only:s_exx_ace,exx_ace_build
 implicit none
 private
 public::isolated_exchange_action,isolated_exchange_refresh,isolated_exchange_occupied,isolated_exchange_compress
 public::s_isolated_lda_report,isolated_hybrid_start
 type s_isolated_lda_report
  integer::iterations=0
  logical::threshold_reached=.false.
  real(c_double),allocatable::residuals(:)
 end type
 abstract interface
  subroutine isolated_lda_iteration(functional,iteration,orbitals,occupations,residual,status)
   import c_double,c_double_complex
   character(*),intent(in)::functional
   integer,intent(in)::iteration
   complex(c_double_complex),intent(inout)::orbitals(:,:)
   real(c_double),intent(inout)::occupations(:)
   real(c_double),intent(out)::residual
   integer,intent(out)::status
  end subroutine
  subroutine complex_poisson(density,potential,status)
   import c_double_complex
   complex(c_double_complex),intent(in)::density(:)
   complex(c_double_complex),intent(out)::potential(:)
   integer,intent(out)::status
  end subroutine
  subroutine isolated_poisson(density,potential,status)
   import c_double
   real(c_double),intent(in)::density(:)
   real(c_double),intent(out)::potential(:)
   integer,intent(out)::status
  end subroutine
 end interface
contains
 ! Serial orchestration of the caller's PZ-LDA SCF step and first target ACE.
 ! No target exchange is evaluated until preparation ends. A preparation budget
 ! is a usable initial estimate, not a converged hybrid GS. Publication is staged.
 subroutine isolated_hybrid_start(source,occupation,dv,fraction,ace,energy,report,status,lda_step,solve, &
                                  threshold,max_iterations,required_steps,spin_components)
  complex(c_double_complex),intent(inout)::source(:,:)
  real(c_double),intent(inout)::occupation(:)
  real(c_double),intent(in)::dv,fraction
  type(s_exx_ace),intent(inout)::ace
  real(c_double),intent(inout)::energy
  type(s_isolated_lda_report),intent(inout)::report
  integer,intent(out)::status
  procedure(isolated_lda_iteration)::lda_step
  procedure(isolated_poisson)::solve
  real(c_double),optional,intent(in)::threshold
  integer,optional,intent(in)::max_iterations,required_steps,spin_components
  complex(c_double_complex),allocatable::waves(:,:)
  real(c_double),allocatable::weights(:),history(:)
  real(c_double)::target,residual,candidate_energy
  integer::budget,required,stable,iteration,error,j,nc
  type(s_exx_ace)::candidate
  type(s_isolated_lda_report)::candidate_report
  status=1;target=1d-4;budget=100;required=2;nc=1
  if(present(spin_components))nc=spin_components
  if(nc/=1.and.nc/=2)return
  if(present(threshold))target=threshold
  if(present(max_iterations))budget=max_iterations
  if(present(required_steps))required=required_steps
  if(.not.ieee_is_finite(target).or..not.ieee_is_finite(dv).or..not.ieee_is_finite(fraction))return
  if(target<=0d0.or.budget<1.or.required<1.or.dv<=0d0.or.fraction<0d0.or.fraction>1d0)return
  if(minval(shape(source))<1.or.size(occupation)/=size(source,2))return
  if(mod(size(source,1),nc)/=0)return
  if(.not.finite_complex(source))return
  do j=1,size(occupation)
   if(.not.ieee_is_finite(occupation(j)))return
   if(occupation(j)<0d0.or.occupation(j)>1d0)return
  enddo
  allocate(waves(size(source,1),size(source,2)),weights(size(occupation)),history(budget),stat=error)
  if(error/=0)return
  waves=source;weights=occupation;stable=0
  do iteration=1,budget
   call lda_step('pz',iteration,waves,weights,residual,error)
   if(error/=0)return
   if(.not.ieee_is_finite(residual))return
   if(residual<0d0.or..not.finite_complex(waves))return
   do j=1,size(weights)
    if(.not.ieee_is_finite(weights(j)))return
    if(weights(j)<0d0.or.weights(j)>1d0)return
   enddo
   history(iteration)=residual
   candidate_report%iterations=iteration
   if(residual<=target)then
    stable=stable+1
   else
    stable=0
   endif
   if(stable>=required)exit
  enddo
  candidate_report%threshold_reached=stable>=required
  candidate_report%residuals=history(:candidate_report%iterations)
  candidate_energy=0d0
  call isolated_exchange_refresh(waves,weights,dv,fraction,candidate,candidate_energy,error,solve,spin_components=nc)
  if(error/=0)return
  source=waves;occupation=weights;ace=candidate;energy=candidate_energy;report=candidate_report
  status=0
 end subroutine
 subroutine isolated_exchange_action(source,occupation,target,dv,fraction,action,status,solve,spin_components)
  complex(c_double_complex),intent(in)::source(:,:),target(:,:)
  real(c_double),intent(in)::occupation(:),dv,fraction
  complex(c_double_complex),intent(inout)::action(:,:)
  integer,intent(out)::status
  procedure(isolated_poisson)::solve
  complex(c_double_complex),allocatable::candidate(:,:),pair(:),potential(:)
  real(c_double),allocatable::rho(:),phi(:)
  integer,optional,intent(in)::spin_components
  integer::ng,j,k,i,err,nc,np,c,lo,hi
  status=1;ng=size(source,1);nc=1
  if(present(spin_components))nc=spin_components
  if(nc/=1.and.nc/=2)return
  if(mod(ng,nc)/=0)return
  np=ng/nc
  if(ng<1.or.size(source,2)<1.or.size(target,2)<1)return
  if(size(target,1)/=ng.or.any(shape(action)/=shape(target)))return
  if(size(occupation)/=size(source,2))return
  if(.not.ieee_is_finite(dv).or..not.ieee_is_finite(fraction))return
  if(dv<=0d0.or.fraction<0d0.or.fraction>1d0)return
  do j=1,size(occupation)
   if(.not.ieee_is_finite(occupation(j)))return
   if(occupation(j)<0d0.or.occupation(j)>1d0)return
  enddo
  if(.not.finite_complex(source).or..not.finite_complex(target))return
  allocate(candidate(ng,size(target,2)),pair(np),potential(np),rho(np),phi(np))
  candidate=0d0
  if(fraction>0d0)then
   do j=1,size(target,2)
    do k=1,size(source,2)
     if(occupation(k)==0d0)cycle
     pair=conjg(source(:np,k))*target(:np,j)
     do c=2,nc
      lo=(c-1)*np+1;hi=c*np
      pair=pair+conjg(source(lo:hi,k))*target(lo:hi,j)
     enddo
     rho=real(pair,c_double)
     call solve(rho,phi,err)
     if(err/=0)return
     do i=1,np
      if(.not.ieee_is_finite(phi(i)))return
     enddo
     potential=cmplx(phi,0d0,c_double)
     rho=aimag(pair)
     call solve(rho,phi,err)
     if(err/=0)return
     do i=1,np
      if(.not.ieee_is_finite(phi(i)))return
     enddo
     potential=potential+cmplx(0d0,phi,c_double)
     do c=1,nc
      lo=(c-1)*np+1;hi=c*np
      candidate(lo:hi,j)=candidate(lo:hi,j)-fraction*occupation(k)*source(lo:hi,k)*potential
     enddo
    enddo
   enddo
  endif
  if(.not.finite_complex(candidate))return
  action=candidate;status=0
 end subroutine
 ! Each rank owns cyclic triangular pair indices; each OMP worker owns a
 ! private action array. The caller combines rank-local actions outside OMP.
 subroutine isolated_exchange_occupied(source,occupation,dv,fraction,action,status,solve,rank,rank_count,threads, &
                                       spin_components,solve_complex)
  complex(c_double_complex),intent(in)::source(:,:)
  real(c_double),intent(in)::occupation(:),dv,fraction
  complex(c_double_complex),intent(inout)::action(:,:)
  integer,intent(out)::status
  procedure(isolated_poisson)::solve
  procedure(complex_poisson),optional::solve_complex
  integer,optional,intent(in)::rank,rank_count,threads,spin_components
  complex(c_double_complex),allocatable::candidate(:,:),worker_action(:,:,:)
  integer,allocatable::worker_status(:)
  integer::ng,no,j,part,parts,nt,tid,team,err,nc,np
  logical::has_openmp
  integer(int64)::npairs
  status=1;ng=size(source,1);no=size(source,2)
  nc=1
  if(present(spin_components))nc=spin_components
  if(nc/=1.and.nc/=2)return
  if(mod(ng,nc)/=0)return
  np=ng/nc
  part=0;parts=1;nt=1
  if(present(rank))part=rank
  if(present(rank_count))parts=rank_count
  if(present(threads))nt=threads
  if(parts<1.or.part<0.or.part>=parts.or.nt<1)return
  has_openmp=.false.
!$ has_openmp=.true.
  if(nt>1.and..not.has_openmp)return
  if(ng<1.or.no<1.or.size(occupation)/=no)return
  if(any(shape(action)/=shape(source)))return
  if(.not.ieee_is_finite(dv).or..not.ieee_is_finite(fraction))return
  if(dv<=0d0.or.fraction<0d0.or.fraction>1d0)return
  do j=1,no
   if(.not.ieee_is_finite(occupation(j)))return
   if(occupation(j)<0d0.or.occupation(j)>1d0)return
  enddo
  if(.not.finite_complex(source))return
  allocate(candidate(ng,no),worker_action(ng,no,nt),worker_status(nt),stat=err)
  if(err/=0)return
  worker_action=0d0;worker_status=0;candidate=0d0
  npairs=int(no,int64)*(int(no,int64)+1_int64)/2_int64
  if(fraction>0d0)then
!$omp parallel num_threads(nt) private(tid,team)
   tid=1;team=1
!$ tid=omp_get_thread_num()+1
!$ team=omp_get_num_threads()
   call worker(tid,team,worker_action(:,:,tid),worker_status(tid))
!$omp end parallel
  endif
  if(any(worker_status/=0))return
  do tid=1,nt
   candidate=candidate+worker_action(:,:,tid)
  enddo
  if(.not.finite_complex(candidate))return
  action=candidate;status=0
 contains
  recursive subroutine worker(id,count,result,error)
   integer,intent(in)::id,count
   complex(c_double_complex),intent(inout)::result(:,:)
   integer,intent(out)::error
   complex(c_double_complex),allocatable::pair(:),potential(:)
   real(c_double),allocatable::rho(:),phi(:)
   integer::i,j,k,lo,hi,mid,ios,c,first_row,last_row
   logical::combine
   integer(int64)::index,start,first,stride
   error=1
   allocate(pair(np),potential(np),rho(np),phi(np),stat=ios)
   if(ios/=0)return
   first=int(part,int64)+int(id-1,int64)*int(parts,int64)
   stride=int(parts,int64)*int(count,int64)
   do index=first,npairs-1_int64,stride
    lo=1;hi=no
    do while(lo<hi)
     mid=lo+(hi-lo+1)/2
     start=int(mid-1,int64)*(2_int64*int(no,int64)-int(mid,int64)+2_int64)/2_int64
     if(start<=index)then
      lo=mid
     else
      hi=mid-1
     endif
    enddo
    j=lo
    start=int(j-1,int64)*(2_int64*int(no,int64)-int(j,int64)+2_int64)/2_int64
    k=j+int(index-start)
    if(occupation(j)==0d0.and.occupation(k)==0d0)cycle
    pair=conjg(source(:np,k))*source(:np,j)
    do c=2,nc
     first_row=(c-1)*np+1;last_row=c*np
     pair=pair+conjg(source(first_row:last_row,k))*source(first_row:last_row,j)
    enddo
    do i=1,np
     if(.not.ieee_is_finite(real(pair(i),c_double)))return
     if(.not.ieee_is_finite(aimag(pair(i))))return
    enddo
    combine=.false.
    if(nc==2.and.k/=j.and.present(solve_complex))combine=any(aimag(pair)/=0d0)
    if(combine)then
     call solve_complex(pair,potential,ios)
     if(ios/=0)return
    else
     rho=real(pair,c_double)
     call solve(rho,phi,ios)
     if(ios/=0)return
     potential=cmplx(phi,0d0,c_double)
     if(k/=j)then
      rho=aimag(pair)
      if(any(rho/=0d0))then
       call solve(rho,phi,ios)
       if(ios/=0)return
       potential=potential+cmplx(0d0,phi,c_double)
      endif
     endif
    endif
    do i=1,np
     if(.not.ieee_is_finite(real(potential(i),c_double)))return
     if(.not.ieee_is_finite(aimag(potential(i))))return
    enddo
    do c=1,nc
     first_row=(c-1)*np+1;last_row=c*np
     if(occupation(k)>0d0)result(first_row:last_row,j)=result(first_row:last_row,j)- &
       fraction*occupation(k)*source(first_row:last_row,k)*potential
     if(k/=j.and.occupation(j)>0d0)result(first_row:last_row,k)=result(first_row:last_row,k)- &
       fraction*occupation(j)*source(first_row:last_row,j)*conjg(potential)
    enddo
   enddo
   error=0
  end subroutine
 end subroutine
 subroutine isolated_exchange_refresh(source,occupation,dv,fraction,ace,energy_per_spin,status,solve,spin_components)
  complex(c_double_complex),intent(in)::source(:,:)
  real(c_double),intent(in)::occupation(:),dv,fraction
  type(s_exx_ace),intent(inout)::ace
  real(c_double),intent(inout)::energy_per_spin
  integer,intent(out)::status
  procedure(isolated_poisson)::solve
  integer,optional,intent(in)::spin_components
  complex(c_double_complex),allocatable::w(:,:)
  allocate(w(size(source,1),size(source,2)));w=0d0
  call isolated_exchange_occupied(source,occupation,dv,fraction,w,status,solve,spin_components=spin_components)
  if(status/=0)return
  call isolated_exchange_compress(source,occupation,dv,w,ace,energy_per_spin,status)
 end subroutine
 subroutine isolated_exchange_compress(source,occupation,dv,w,ace,energy_per_spin,status)
  complex(c_double_complex),intent(in)::source(:,:),w(:,:)
  real(c_double),intent(in)::occupation(:),dv
  type(s_exx_ace),intent(inout)::ace
  real(c_double),intent(inout)::energy_per_spin
  integer,intent(out)::status
  complex(c_double_complex),allocatable::u3(:,:,:),w3(:,:,:)
  type(s_exx_ace)::candidate
  real(c_double)::energy
  integer::j
  status=1
  if(size(occupation)/=size(source,2).or.any(shape(source)/=shape(w)))return
  if(.not.ieee_is_finite(dv).or.dv<=0d0)return
  do j=1,size(occupation)
   if(.not.ieee_is_finite(occupation(j)).or.occupation(j)<0d0.or.occupation(j)>1d0)return
  enddo
  energy=0d0
  do j=1,size(source,2)
   energy=energy+.5d0*occupation(j)*real(sum(conjg(source(:,j))*w(:,j)),c_double)*dv
  enddo
  status=1
  if(.not.ieee_is_finite(energy))return
  allocate(u3(size(source,1),size(source,2),1),w3(size(source,1),size(source,2),1))
  u3(:,:,1)=source;w3(:,:,1)=w
  call exx_ace_build(candidate,u3,w3,dv,status)
  if(status/=0)return
  ace=candidate;energy_per_spin=energy
 end subroutine
 logical function finite_complex(values) result(ok)
  complex(c_double_complex),intent(in)::values(:,:)
  integer::i,j
  ok=.false.
  do j=1,size(values,2)
   do i=1,size(values,1)
    if(.not.ieee_is_finite(real(values(i,j),c_double)))return
    if(.not.ieee_is_finite(aimag(values(i,j))))return
   enddo
  enddo
  ok=.true.
 end function
end module

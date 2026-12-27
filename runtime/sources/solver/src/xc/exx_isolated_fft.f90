#include "config.h"
! Owned pair FFTs: no dependency on the Hartree input/output adapter.
module exx_isolated_fft
 use iso_c_binding
 use iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
!$ use omp_lib,only:omp_get_thread_num,omp_in_parallel
 use exx_ace,only:s_exx_ace
 implicit none
 private
#ifdef USE_MPI
 public::isolated_pair_team,isolated_pair_team_clear,isolated_pair_plan_builds,exx_isolated_parallel_refresh
 public::isolated_cam_kernel
 public::isolated_slab_prepare,isolated_slab_solve,isolated_slab_bytes
 type slab_transfer
  integer,allocatable::sc(:),rc(:),sd(:),rd(:),order(:),index(:)
  complex(c_double_complex),allocatable::send(:),receive(:)
 end type
 type pair_fft_work
  complex(c_double_complex),allocatable::values(:,:,:)
  type(c_ptr)::forward=c_null_ptr,backward=c_null_ptr
 end type
 ! Owning FFT resources: pass by reference; do not copy this resource owner.
 type isolated_pair_team
  private
  type(pair_fft_work),allocatable::worker(:)
  integer::n(3)=0
  integer(int64)::builds=0_int64
  integer::slab_n(3)=0,slab_comm=0,slab_rank=0,slab_ranks=0
  complex(c_double_complex),allocatable::slab_a(:,:,:),slab_b(:,:,:)
  real(c_double),allocatable::slab_coefficient(:,:,:)
  type(slab_transfer)::transfer
 end type
 interface
  function pair_fft_plan(nz,ny,nx,input,output,sign,flags) bind(C,name='fftw_plan_dft_3d') result(plan)
   import c_int,c_ptr,c_double_complex
   integer(c_int),value::nz,ny,nx,sign,flags
   complex(c_double_complex)::input(*),output(*)
   type(c_ptr)::plan
  end function
  subroutine pair_fft_execute(plan,input,output) bind(C,name='fftw_execute_dft')
   import c_ptr,c_double_complex
   type(c_ptr),value::plan
   complex(c_double_complex)::input(*),output(*)
  end subroutine
  subroutine pair_fft_destroy(plan) bind(C,name='fftw_destroy_plan')
   import c_ptr
   type(c_ptr),value::plan
  end subroutine
 end interface
#endif
contains
#ifdef USE_MPI
 ! On the doubled free-space grid add the smooth erf(mu*r)/r term to
 ! the original short-fraction Coulomb operator. Never modify Hartree.
 subroutine isolated_cam_kernel(coef,h,cam,status,yukawa)
  logical,intent(in)::yukawa
  real(c_double),intent(inout)::coef(:,:,:)
  real(c_double),intent(in)::h(3),cam(3)
  integer,intent(out)::status
  complex(c_double_complex),allocatable::work(:,:,:)
  integer::n(3),i,j,k,d(3),err
  real(c_double)::r,v
  type(c_ptr)::plan
  status=1;n=shape(coef)
  allocate(work(n(1),n(2),n(3)),stat=err)
  if(err/=0)return
  plan=pair_fft_plan(n(3),n(2),n(1),work,work,-1,64)
  if(.not.c_associated(plan))return
  do k=0,n(3)-1
   do j=0,n(2)-1
    do i=0,n(1)-1
     d=[i,j,k];d=min(d,n-d)
     r=sqrt(sum((h*d)**2))
     if(yukawa)then
      ! (1-exp(-omega*r))/r, including its finite self term.
      v=cam(1)
      if(cam(1)*r<1d-5)then
       v=v*(1d0-cam(1)*r*(0.5d0-cam(1)*r/6d0))
      else
       v=(1d0-exp(-cam(1)*r))/r
      endif
     else if(r==0d0)then
      v=2d0*cam(1)/sqrt(acos(-1d0))
     else
      v=erf(cam(1)*r)/r
     endif
     work(i+1,j+1,k+1)=v*product(h)
    enddo
   enddo
  enddo
  call pair_fft_execute(plan,work,work)
  call pair_fft_destroy(plan)
  coef=cam(2)*coef+(cam(3)-cam(2))*real(work,c_double)
  status=0
 end subroutine

 subroutine isolated_pair_team_clear(team)
  type(isolated_pair_team),intent(inout)::team
  integer::i
  if(allocated(team%worker))then
   do i=1,size(team%worker)
    if(c_associated(team%worker(i)%forward))call pair_fft_destroy(team%worker(i)%forward)
    if(c_associated(team%worker(i)%backward))call pair_fft_destroy(team%worker(i)%backward)
   enddo
   deallocate(team%worker)
  endif
  if(allocated(team%slab_a))deallocate(team%slab_a,team%slab_b,team%slab_coefficient)
  block
   type(slab_transfer)::empty
   team%transfer=empty
  end block
  team%n=0;team%slab_n=0;team%slab_ranks=0
 end subroutine
 integer(int64) function isolated_pair_plan_builds(team) result(count)
  type(isolated_pair_team),intent(in)::team
  count=team%builds
 end function
 subroutine prepare_pair_team(team,n,threads,status)
  type(isolated_pair_team),intent(inout)::team
  integer,intent(in)::n(3),threads
  integer,intent(out)::status
  type(isolated_pair_team)::candidate
  integer::i,error
  status=0
  if(allocated(team%worker))then
   if(all(team%n==n).and.size(team%worker)==threads)return
  endif
  status=1
  allocate(candidate%worker(threads),stat=error)
  if(error/=0)return
  candidate%n=n
  do i=1,threads
   allocate(candidate%worker(i)%values(2*n(1),2*n(2),2*n(3)),stat=error)
   if(error/=0)exit
   candidate%worker(i)%values=0d0
   candidate%worker(i)%forward=pair_fft_plan(2*n(3),2*n(2),2*n(1), &
     candidate%worker(i)%values,candidate%worker(i)%values,-1_c_int,66_c_int)
   candidate%worker(i)%backward=pair_fft_plan(2*n(3),2*n(2),2*n(1), &
     candidate%worker(i)%values,candidate%worker(i)%values,1_c_int,66_c_int)
   if(.not.c_associated(candidate%worker(i)%forward).or..not.c_associated(candidate%worker(i)%backward))exit
  enddo
  if(i<=threads)then
   call isolated_pair_team_clear(candidate);return
  endif
  call isolated_pair_team_clear(team)
  call move_alloc(candidate%worker,team%worker)
  team%n=n;team%builds=team%builds+2_int64*int(threads,int64);status=0
 end subroutine
 subroutine exx_isolated_parallel_refresh(source,occupation,n,coefficient,dv,fraction,comm,threads, &
                                         team,ace,energy_per_spin,status,spin_components)
  use mpi
  use exx_isolated,only:isolated_exchange_occupied,isolated_exchange_compress
  complex(c_double_complex),intent(in)::source(:,:)
  real(c_double),intent(in)::occupation(:),coefficient(:,:,:),dv,fraction
  integer,intent(in)::n(3),comm,threads
  integer,optional,intent(in)::spin_components
  type(isolated_pair_team),intent(inout)::team
  type(s_exx_ace),intent(inout)::ace
  real(c_double),intent(inout)::energy_per_spin
  integer,intent(out)::status
  type(s_exx_ace)::candidate
  complex(c_double_complex),pointer::local_action(:,:)
  complex(c_double_complex),allocatable,target::send(:)
  real(c_double)::candidate_energy
  integer::rank,ranks,i,j,k,ng,no,error,local_error,global_error,provided,count,nc,meta(13),agreed(13)
  integer(int64)::volume
  logical::initialized,has_openmp,in_parallel,main_thread
  status=1;has_openmp=.false.;in_parallel=.false.
!$ has_openmp=.true.
!$ in_parallel=omp_in_parallel()
  if(in_parallel)return
  call MPI_Initialized(initialized,error)
  if(.not.initialized.or.error/=MPI_SUCCESS)return
  call MPI_Is_thread_main(main_thread,error)
  if(.not.main_thread.or.error/=MPI_SUCCESS)return
  call MPI_Comm_rank(comm,rank,error)
  if(error/=MPI_SUCCESS)return
  call MPI_Comm_size(comm,ranks,error)
  if(error/=MPI_SUCCESS)return
  call MPI_Query_thread(provided,error)
  ng=size(source,1);no=size(source,2);local_error=0;nc=1
  if(present(spin_components))nc=spin_components
  if(nc/=1.and.nc/=2)local_error=1
  if(threads<1.or.(threads>1.and..not.has_openmp))local_error=1
  if(threads>1.and.provided<MPI_THREAD_FUNNELED)local_error=1
  if(ng<1.or.no<1.or.size(occupation)/=no)local_error=1
  if(int(ng,int64)*int(no,int64)>=int(huge(0),int64))local_error=1
  if(any(n<1).or.any(n>huge(0)/2))local_error=1
  volume=1_int64
  if(local_error==0)then
   do i=1,3
    if(volume>int(huge(0),int64)/int(n(i),int64))then
     local_error=1;exit
    endif
    volume=volume*int(n(i),int64)
   enddo
   if(volume*int(nc,int64)/=int(ng,int64))local_error=1
   if(any(shape(coefficient)/=2*n))local_error=1
  endif
  if(local_error==0)then
   do k=1,size(coefficient,3)
    do j=1,size(coefficient,2)
     do i=1,size(coefficient,1)
      if(.not.ieee_is_finite(coefficient(i,j,k)))local_error=1
     enddo
    enddo
   enddo
  endif
  if(local_error==0)then
   allocate(send(ng*no+1),stat=error)
   if(error/=0)local_error=1
  endif
  ! Admission also agrees on buffer allocation before the large action vote.
  meta=[n,ng,no,nc,-n,-ng,-no,-nc,local_error]
  call MPI_Allreduce(meta,agreed,13,MPI_INTEGER,MPI_MAX,comm,error)
  if(error/=MPI_SUCCESS)return
  if(agreed(13)/=0.or.any(agreed(1:6)/=-agreed(7:12)))return
  local_action(1:ng,1:no)=>send(:ng*no)
  send=0d0
  if(local_error==0)call prepare_pair_team(team,n,threads,local_error)
  if(local_error==0)call isolated_exchange_occupied(source,occupation,dv,fraction,local_action, &
                        local_error,pair_solve,rank=rank,rank_count=ranks,threads=threads, &
                        spin_components=nc,solve_complex=pair_complex)
  if(local_error/=0)local_action=0d0
  send(ng*no+1)=cmplx(real(local_error,c_double),0d0,c_double)
  ! One action reduction includes local failure; no collective is inside a pair.
  call MPI_Allreduce(MPI_IN_PLACE,send,ng*no+1,MPI_DOUBLE_COMPLEX,MPI_SUM,comm,error)
  if(error/=MPI_SUCCESS.or.real(send(ng*no+1),c_double)/=0d0)return
  candidate_energy=0d0
  call isolated_exchange_compress(source,occupation,dv,local_action,candidate,candidate_energy,local_error)
  ! Publish only after every rank has built a complete candidate ACE.
  call MPI_Allreduce(local_error,global_error,1,MPI_INTEGER,MPI_MAX,comm,error)
  if(error/=MPI_SUCCESS.or.global_error/=0)return
  ace=candidate;energy_per_spin=candidate_energy;status=0
 contains
  recursive subroutine pair_complex(density,potential,solve_status)
   complex(c_double_complex),intent(in)::density(:)
   complex(c_double_complex),intent(out)::potential(:)
   integer,intent(out)::solve_status
   integer::id,ix,iy,iz,jx,jy,jz,offset
   real(c_double)::scale
   id=1
!$ id=omp_get_thread_num()+1
   associate(a=>team%worker(id)%values)
    a=0d0;offset=0
    do iz=1,n(3)
     do iy=1,n(2)
      a(:n(1),iy,iz)=density(offset+1:offset+n(1))
      offset=offset+n(1)
     enddo
    enddo
    call pair_fft_execute(team%worker(id)%forward,a,a)
    ! The real-only solves project onto the even part of the real multiplier.
    ! Use the same projection so odd roundoff cannot mix the two channels.
    scale=real(size(a,kind=int64),c_double)
    do iz=1,size(a,3)
     jz=merge(1,size(a,3)+2-iz,iz==1)
     do iy=1,size(a,2)
      jy=merge(1,size(a,2)+2-iy,iy==1)
      do ix=1,size(a,1)
       jx=merge(1,size(a,1)+2-ix,ix==1)
       a(ix,iy,iz)=a(ix,iy,iz)*(0.5d0*coefficient(ix,iy,iz)+0.5d0*coefficient(jx,jy,jz))/scale
      enddo
     enddo
    enddo
    call pair_fft_execute(team%worker(id)%backward,a,a)
    offset=0
    do iz=1,n(3)
     do iy=1,n(2)
      potential(offset+1:offset+n(1))=a(:n(1),iy,iz)
      offset=offset+n(1)
     enddo
    enddo
   end associate
   solve_status=0
  end subroutine

  recursive subroutine pair_solve(density,potential,solve_status)
   real(c_double),intent(in)::density(:)
   real(c_double),intent(out)::potential(:)
   integer,intent(out)::solve_status
   integer::id,ix,iy,iz,index
   id=1
!$ id=omp_get_thread_num()+1
   team%worker(id)%values=0d0;index=0
   do iz=1,n(3)
    do iy=1,n(2)
     do ix=1,n(1)
      index=index+1;team%worker(id)%values(ix,iy,iz)=cmplx(density(index),0d0,c_double)
     enddo
    enddo
   enddo
   call pair_fft_execute(team%worker(id)%forward,team%worker(id)%values,team%worker(id)%values)
   team%worker(id)%values=team%worker(id)%values*coefficient/ &
                         real(size(team%worker(id)%values,kind=int64),c_double)
   call pair_fft_execute(team%worker(id)%backward,team%worker(id)%values,team%worker(id)%values)
   index=0
   do iz=1,n(3)
    do iy=1,n(2)
     do ix=1,n(1)
      index=index+1;potential(index)=real(team%worker(id)%values(ix,iy,iz),c_double)
     enddo
    enddo
   enddo
   solve_status=0
  end subroutine
 end subroutine
#include "exx_isolated_spatial.inc"
#endif
end module

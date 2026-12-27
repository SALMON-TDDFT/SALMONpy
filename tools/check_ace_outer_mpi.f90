! Build with -cpp and the same EXX_SEQUENTIAL_BLAS definition as the solver.
module ace_probe_callbacks
 use mpi
 use omp_lib
 use exx_blas_threads
 implicit none
 integer::seen,calls
 character(16)::mode
#ifndef EXX_SEQUENTIAL_BLAS
 interface
  integer function threads() bind(C,name='openblas_get_num_threads')
  end function
 end interface
#endif
contains
#ifdef EXX_SEQUENTIAL_BLAS
 ! No vendor thread API. Worker authorization is checked separately.
 recursive integer function threads()
  threads=1
 end function
#endif
 recursive subroutine scope(request,state)
  integer,intent(in)::request
  integer,intent(inout)::state(3)
  call exx_blas_thread_control(request,state)
  if(request==-1.and.state(3)==-2)then
   if(threads()/=1)error stop 13
   if(mode=='serial')state(3)=-3
  endif
  if(request==-2)then
   if(threads()/=1)error stop 10
   !$omp critical
   seen=max(seen,omp_get_num_threads())
   !$omp end critical
  endif
 end subroutine
 subroutine reduce_grid(x)
  complex(8),intent(inout)::x(:,:)
  integer::rc
  if(omp_in_parallel().or.omp_get_thread_num()/=0)error stop 12
  calls=calls+1
  call MPI_Allreduce(MPI_IN_PLACE,x,size(x),MPI_DOUBLE_COMPLEX,MPI_SUM,MPI_COMM_WORLD,rc)
 end subroutine
end module

! Synthetic dense ACE stress test. No solver initialization or physical input.
program ace_outer
 use mpi
 use omp_lib
 use exx_ace
 use ace_probe_callbacks
 use ieee_arithmetic
 implicit none
 integer,parameter::ng=512,n=16,nk=13
 complex(8),allocatable::u(:,:,:),w(:,:,:),v(:,:,:)
 type(s_exx_ace)::ace
 integer::rank,np,i,j,k,rep,err,rc,level,prior,loops
 real(8)::t,elapsed(2),worst(2),delta,peak
 call MPI_Init_thread(MPI_THREAD_FUNNELED,level,rc)
 if(level<MPI_THREAD_FUNNELED)error stop 1
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,rc)
 call MPI_Comm_size(MPI_COMM_WORLD,np,rc)
 call get_command_argument(1,mode)
 prior=threads()
 allocate(u(ng,n,nk),w(ng,n,nk),v(ng,n,nk))
 do k=1,nk
  do j=1,n
   do i=1,ng
    u(i,j,k)=exp(cmplx(0d0,2*acos(-1d0)*i*j/ng+.012d0*(rank+k),8))/sqrt(real(ng,8))
   enddo
   w(:,j,k)=-(1d0+.1d0*j+.01d0*k)*u(:,j,k)
  enddo
 enddo
 loops=40;elapsed=0;delta=0;seen=0
 do rep=0,loops
  t=MPI_Wtime()
  call exx_ace_build(ace,u,w,1d0,err,thread_control=scope)
  if(err/=0.or.threads()/=prior)error stop 2
  if(rep>0)elapsed(1)=elapsed(1)+MPI_Wtime()-t
  t=MPI_Wtime()
  call exx_ace_apply(ace,u,v,err,thread_control=scope)
  if(err/=0.or.threads()/=prior)error stop 3
  if(rep>0)elapsed(2)=elapsed(2)+MPI_Wtime()-t
  call verify()
 enddo
 ace_checked_step=.true.
 call exx_ace_build(ace,u,w,1d0,err,thread_control=scope)
 if(err/=0)error stop 4
 call exx_ace_apply(ace,u,v,err,thread_control=scope)
 if(err/=0)error stop 5
 call verify()
 ace_checked_step=.false.
 calls=0
 call exx_ace_build(ace,u,w,1d0/np,err,reduce_grid,scope)
 if(err/=0.or.calls/=1+2*nk)error stop 6
 call exx_ace_apply(ace,u,v,err,reduce_grid,scope)
 if(err/=0.or.calls/=3+3*nk)error stop 7
 call verify()
 w(:,:,2)=0
 w(:,1,3)=0
 call exx_ace_build(ace,u,w,1d0,err,thread_control=scope)
 if(err==0.or.allocated(ace%factors).or.threads()/=prior)error stop 8
 w(1,1,1)=ieee_value(0d0,ieee_quiet_nan)
 call exx_ace_build(ace,u,w,1d0,err,thread_control=scope)
 if(err==0)error stop 9
 if(mode=='outer'.and.seen/=min(nk,omp_get_max_threads()))error stop 14
 if(mode=='serial'.and.seen/=0)error stop 15
 call MPI_Reduce(elapsed,worst,2,MPI_DOUBLE_PRECISION,MPI_MAX,0,MPI_COMM_WORLD,rc)
 call MPI_Reduce(delta,peak,1,MPI_DOUBLE_PRECISION,MPI_MAX,0,MPI_COMM_WORLD,rc)
 if(rank==0)print *,np,omp_get_max_threads(),seen,peak,worst*1000/loops
 call MPI_Finalize(rc)
contains
 subroutine verify()
  real(8)::d
  do k=1,nk
   do j=1,n
    do i=1,ng
     d=abs(v(i,j,k)-w(i,j,k))
     if(.not.ieee_is_finite(d).or.d>1d-12)error stop 11
     delta=max(delta,d)
    enddo
   enddo
  enddo
 end subroutine
end program

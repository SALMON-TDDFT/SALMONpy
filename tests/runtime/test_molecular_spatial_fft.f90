program test_molecular_spatial_fft
 use mpi
 use iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 use exx_isolated_fft,only:isolated_pair_team,isolated_pair_team_clear, &
   isolated_slab_prepare,isolated_slab_solve,isolated_slab_bytes
 implicit none
 type(isolated_pair_team)::team
 integer::rank,ranks,error,provided,axis,n(3),lo(3),local(3),i,j,k,t,status,bad_case,bad_n(3),bad_local(3),bad_lo(3)
 real(8),allocatable::coefficient(:,:,:)
 complex(8),allocatable::density(:),potential(:),expected(:)
 real(8)::pi,kx,kz,residual,total
 integer(int64)::bytes
 call MPI_Init_thread(MPI_THREAD_FUNNELED,provided,error)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,error)
 call MPI_Comm_size(MPI_COMM_WORLD,ranks,error)
 n=8;pi=acos(-1d0)
 do axis=1,3
  local=n;local(axis)=n(axis)/ranks;lo=1;lo(axis)=rank*local(axis)+1
  allocate(coefficient(2*local(1),2*local(2),2*local(3)))
  do k=1,size(coefficient,3);do j=1,size(coefficient,2);do i=1,size(coefficient,1)
   kx=2*pi*(2*(lo(1)-1)+i-1)/real(2*n(1),8)
   kz=2*pi*(2*(lo(3)-1)+k-1)/real(2*n(3),8)
   coefficient(i,j,k)=1d0+cos(kx)+cos(kz)
  enddo;enddo;enddo
  call isolated_slab_prepare(team,n,lo,local,coefficient,MPI_COMM_WORLD,status)
  if(status/=0)error stop 'slab preparation failed'
  allocate(density(product(local)),potential(product(local)),expected(product(local)))
  t=0
  do k=lo(3),lo(3)+local(3)-1;do j=lo(2),lo(2)+local(2)-1;do i=lo(1),lo(1)+local(1)-1
   t=t+1;density(t)=rho(i,j,k)
   expected(t)=rho(i,j,k)+.5d0*(rho(i-1,j,k)+rho(i+1,j,k)+rho(i,j,k-1)+rho(i,j,k+1))
  enddo;enddo;enddo
  call isolated_slab_solve(team,density,potential,status)
  if(status/=0)error stop 'slab solve failed'
  residual=maxval(abs(potential-expected))
  call MPI_Allreduce(residual,total,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,error)
  if(total>2d-12)error stop 'slab FFT or grid transfer differs from exact convolution'
  bytes=isolated_slab_bytes(team)
  if(bytes/=40_int64*product(int(2*n,int64))/ranks)error stop 'FFT arrays not distributed'
  do bad_case=1,2
   coefficient=1d0
   if(rank==0)then
    if(bad_case==1)coefficient(1,1,1)=ieee_value(0d0,ieee_quiet_nan)
    if(bad_case==2)coefficient(1,1,1)=ieee_value(0d0,ieee_positive_inf)
   endif
   call isolated_slab_prepare(team,n,lo,local,coefficient,MPI_COMM_WORLD,status)
   if(status==0)error stop 'nonfinite coefficient accepted'
  enddo
  block
   real(8),allocatable::bad_coefficient(:,:,:)
   bad_n=[14,8,8];bad_local=bad_n;bad_local(3)=bad_n(3)/ranks
   bad_lo=[1,1,rank*bad_local(3)+1]
   allocate(bad_coefficient(2*bad_local(1),2*bad_local(2),2*bad_local(3)))
   bad_coefficient=1d0
   call isolated_slab_prepare(team,bad_n,bad_lo,bad_local,bad_coefficient,MPI_COMM_WORLD,status)
   if(status==0)error stop 'unsupported FFTE length accepted'
  end block
  bad_n=n;bad_n(1)=4096
  coefficient=1d0
  call isolated_slab_prepare(team,bad_n,lo,local,coefficient,MPI_COMM_WORLD,status)
  if(status==0)error stop 'FFTE twiddle-table overflow accepted'
  call isolated_slab_solve(team,density,potential,status)
  if(status/=0.or.maxval(abs(potential-expected))>2d-12)error stop 'rejected preparation changed owner'
  if(rank==0)write(*,*)'MOLECULAR_SPATIAL_FFT_PASS',ranks,axis,total,bytes
  deallocate(coefficient,density,potential,expected)
 enddo
 call isolated_pair_team_clear(team)
 call MPI_Finalize(error)
contains
 complex(8) function rho(x,y,z)
  integer,intent(in)::x,y,z
  rho=0d0
  if(x<1.or.x>8.or.y<1.or.y>8.or.z<1.or.z>8)return
  rho=cmplx(.3d0*x+.1d0*y+.2d0*z,.02d0*(x*y-z),8)
 end function
end program

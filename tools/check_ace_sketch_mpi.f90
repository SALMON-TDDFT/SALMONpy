! Synthetic factors only. Count complex matrix SUMs in the test copy of communication.
program check_ace
 use mpi
 use ieee_arithmetic
 use communication,only:probe_calls,comm_hse_begin,comm_hse_end
 use exx_sparse_orbitals,only:s_sparse_orbitals,sparse_pack
 use exx_ace
 use exx_orbitals,only:orbital_ace_build,packed_sketch
 implicit none
 character(16) arg
 integer rank,np,e,r,o,cr,co,k,j,status,base,phase,nlocal
 type(s_exx_ace) a,saved
 type(s_sparse_orbitals) sparse
 complex(8) metric(16,16),allw(32,16),allu(32,16),f(32,16),p(16,2),g(16,2),diff(32,2)
 integer i
 real(8) err,score
 complex(8) u(8,4,1),w(8,4,1),ref(8,4,1)
 call MPI_Init(e)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,e)
 call MPI_Comm_size(MPI_COMM_WORLD,np,e)
 if(np/=16)error stop 'requires 16'
 r=rank/4;o=mod(rank,4)
 call MPI_Comm_split(MPI_COMM_WORLD,o,r,cr,e)
 call MPI_Comm_split(MPI_COMM_WORLD,r,o,co,e)
 u=0
 if(r==o)then
  do j=1,4
   u(j,j,1)=1
  enddo
 endif
 call get_command_argument(1,arg)
 if(arg=='reject')then
  w=-u
  if(rank==0)w(1,1,1)=-1d-12
  call comm_hse_begin(1)
  call orbital_ace_build(a,u,w,1d0,cr,co,status,comm_matrix=MPI_COMM_WORLD)
  error stop 'expected spectrum abort'
 endif
 if(arg=='frequency')then
  call frequency()
  call MPI_Comm_free(cr,e)
  call MPI_Comm_free(co,e)
  call MPI_Finalize(e)
  stop
 endif
 w=-u
 if(r==0)w(5,:,1)=(0d0,1d0)
 do k=1,2
  do phase=0,2
   probe_calls=0
   ace_checked_step=phase==1
   if(phase/=1)call comm_hse_begin(1)
   if(k==1)then
    call orbital_ace_build(a,u,w,1d0,cr,co,status)
   else
    call orbital_ace_build(a,u,w,1d0,cr,co,status,comm_matrix=MPI_COMM_WORLD)
   endif
   if(phase/=1)call comm_hse_end()
   ace_checked_step=.false.
   if(status/=0)error stop 'build'
   if(phase==0)then
    ref=a%factors
    base=probe_calls
    if(base/=merge(2,0,k==1))error stop 'performance matrix SUM count'
   endif
   if(any(transfer(a%factors,[0_8])/=transfer(ref,[0_8])))error stop 'factor changed'
   if(probe_calls/=base+merge(4,0,phase==1))error stop 'diagnostic SUM count'
   if(rank==0)print *,k,phase,probe_calls
  enddo
 enddo
 ! Non-identity metric and complex W. Only the test oracle constructs F.
 do j=1,4
  if(r==o)w(j,j,1)=-real(17-4*o-j,8)
 enddo
 call sparse_pack(sparse,u(:,:,1))
 do k=1,2
  do phase=0,2
   probe_calls=0
   ace_checked_step=phase==1
   if(phase/=1)call comm_hse_begin(1)
   if(k==1)then
    call orbital_ace_build(a,u,w,0.5d0,cr,co,status,packed=.true.)
   else
    call orbital_ace_build(a,w,w,0.5d0,cr,co,status,.true.,MPI_COMM_WORLD,sparse)
   endif
   if(phase/=1)call comm_hse_end()
   ace_checked_step=.false.
   if(status/=0.or..not.a%packed.or.allocated(a%factors))error stop 'packed build'
   if(phase==0)saved=a
   if(any(transfer(a%values,[0_8])/=transfer(saved%values,[0_8])))error stop 'packed values'
   if(any(transfer(a%metric_factor,[0_8])/=transfer(saved%metric_factor,[0_8])))error stop 'packed metric'
   base=merge(2,0,k==1)
   if(probe_calls/=base+merge(merge(5,7,k==1),0,phase==1))error stop 'packed SUM count'
   if(rank==0)print *,'packed',k,phase,probe_calls
   if(phase/=1)cycle
   metric=0
   if(k==1)then
    metric=a%metric_factor
   else
    do j=1,size(a%metric_cols)
     do i=1,size(a%metric_rows)
      metric(a%metric_rows(i),a%metric_cols(j))=a%metric_factor(i,j)
     enddo
    enddo
    call MPI_Allreduce(MPI_IN_PLACE,metric,256,MPI_DOUBLE_COMPLEX,MPI_SUM,MPI_COMM_WORLD,e)
   endif
   allw=0;allu=0
   allw(8*r+1:8*r+8,4*o+1:4*o+4)=w(:,:,1)
   allu(8*r+1:8*r+8,4*o+1:4*o+4)=u(:,:,1)
   call MPI_Allreduce(MPI_IN_PLACE,allw,512,MPI_DOUBLE_COMPLEX,MPI_SUM,MPI_COMM_WORLD,e)
   call MPI_Allreduce(MPI_IN_PLACE,allu,512,MPI_DOUBLE_COMPLEX,MPI_SUM,MPI_COMM_WORLD,e)
   call ace_probes(p,1)
   f=matmul(allw,metric)
   g=matmul(conjg(transpose(f)),matmul(f,p))
   score=sum(abs(g)**2)
   do i=1,16
    g(i,:)=g(i,:)-p(i,:)*dot_product(p(i,:),g(i,:))/sum(abs(p(i,:))**2)
   enddo
   diff=matmul(0.5d0*matmul(f,matmul(conjg(transpose(f)),allu))+allw,p)
   err=sqrt(sum(abs(diff)**2)/sum(abs(matmul(allw,p))**2))
   if(rank==0)print *,'oracle',sqrt(sum(abs(g)**2)/score),err
  enddo
 enddo
 ! Change one test-only packed value on one rank. Keep the W reference intact.
 if(rank==0)a%values(1)=a%values(1)*(1d0,0.25d0)
 ace_checked_step=.true.
 call packed_sketch(a,u(:,:,1),w(:,:,1),cr,co,first=4*o+1)
 ace_checked_step=.false.
 w=-u
 if(r==0)w(5,:,1)=(0d0,1d0)
 ! Uneven layout: the fourth orbital peer owns no columns.
 nlocal=merge(1,0,o<3)
 ace_checked_step=.true.
 probe_calls=0
 call orbital_ace_build(a,u(:,:nlocal,:),w(:,:nlocal,:),1d0,cr,co,status)
 if(status/=0.or.probe_calls/=merge(6,5,o<3))error stop 'empty owner'
 probe_calls=0
 call orbital_ace_build(a,u(:,:nlocal,:),w(:,:nlocal,:),1d0,cr,co,status,.true.)
 if(status/=0.or.probe_calls/=7.or.allocated(a%factors))error stop 'empty packed'
 ace_checked_step=.false.
 if(rank==0)then
  u=0
  do j=1,4
   u(j,j,1)=1
  enddo
  w=-u
  call ace_sketch(w(:,:,1),u(:,:,1),w(:,:,1),1d0,1,.true.)
  ref=w
  ref(5,1,1)=(0d0,1d0);ref(5,3,1)=(0d0,-1d0)
  call ace_sketch(ref(:,:,1),u(:,:,1),w(:,:,1),1d0,1,.true.)
  ace_checked_step=.true.
  w(:,4,1)=0
  call exx_ace_build(a,u,w,1d0,status)
  if(status==0)error stop 'singular accepted'
  w=-u
  call exx_ace_build(a,u,w,1d0,status)
  if(status/=0)error stop 'dense'
  ace_checked_step=.false.
 endif
 call MPI_Comm_free(cr,e)
 call MPI_Comm_free(co,e)
 call MPI_Finalize(e)
contains
 subroutine frequency()
  real(8),parameter::cut=1d-12
  real(8),parameter::ratios(*)=[1d0,0d0,cut*.99d0,cut*.999d0,nearest(cut,-1d0),cut,nearest(cut,1d0),cut*1.001d0,cut*1.01d0]
  integer path,t,pass,initial(size(ratios)),stat,sums(size(ratios))
  complex(8) basis(4,4,1),rhs(4,4,1),multi(4,4,3),action(4,4,3)
  basis=0
  do j=1,4
   basis(j,j,1)=1
  enddo
  do path=1,3
   do pass=0,2
    call ace_spectrum_reset()
    ace_checked_step=pass==1
    if(pass/=1)call comm_hse_begin(1)
    do t=1,size(ratios)
     if(pass/=1.and.ratios(t)<=cut)cycle
     w=-u
     if(rank==0)w(1,1,1)=-ratios(t)
     probe_calls=0
     select case(path)
     case(1)
      rhs=-basis
      rhs(1,1,1)=-ratios(t)
      call exx_ace_build(a,basis,rhs,1d0,stat,spectrum_owner=rank==0)
     case(2)
      call orbital_ace_build(a,u,w,1d0,cr,co,stat,packed=.true.)
     case(3)
      call orbital_ace_build(a,u,w,1d0,cr,co,stat,comm_matrix=MPI_COMM_WORLD)
     end select
     if((stat==0).neqv.(ratios(t)>cut))error stop 'changed gate'
     if(pass==0)then
      initial(t)=stat
      sums(t)=probe_calls
      if(sums(t)/=merge(2,0,path==2))error stop 'performance baseline SUM count'
     endif
     if(ratios(t)<=cut)cycle
     if(stat/=initial(t))error stop 'changed verdict'
     if(pass/=1.and.probe_calls/=sums(t))error stop 'extra performance SUM'
    enddo
    if(pass/=1)call comm_hse_end()
    ace_checked_step=.false.
    call ace_spectrum_report(10*path+pass,rank,stat)
    call ace_spectrum_report(99,rank,stat)
   enddo
  enddo
  if(rank==0)then
   call ace_spectrum_reset()
   call ace_spectrum_note(ieee_value(1d0,ieee_quiet_nan),1d0)
   call ace_spectrum_note(0d0,ieee_value(1d0,ieee_positive_inf))
   call ace_spectrum_note(0d0,0d0)
   call ace_spectrum_note(2d-12,2d0)
   call ace_spectrum_report(41,rank,1)
   ! Discard a stale observation. Count only two actual solves among three k points.
   call ace_spectrum_note(1d0,1d0)
   call ace_spectrum_reset()
   ace_checked_step=.true.
   multi=spread(basis(:,:,1),3,3)
   action=-multi
   action(:,:,2)=0
   action(1,1,3)=-cut
   call exx_ace_build(a,multi,action,1d0,stat)
   ace_checked_step=.false.
   if(stat==0)error stop 'multi-k equality accepted'
   call ace_spectrum_report(42,rank,stat)
  endif
 end subroutine
end program

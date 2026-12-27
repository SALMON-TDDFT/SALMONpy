! Synthetic CPU test. Link the production exchange and ACE modules, no solver startup.
program soc_ace_mpi
 use mpi
 use exx_spinor
 use exx_k_exchange
 use exx_ace
 use ieee_arithmetic, only: ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 integer,parameter :: n(3)=[5,3,2],g=product(n),nk=19,nb=3,np=16
 real(8),parameter :: pi=acos(-1d0),mu=.11d0,h(3)=[.8d0,1.1d0,1.2d0],dv=product(h),alpha=.25d0
 complex(8),parameter :: ii=(0d0,1d0)
 type(exx_k_kernel) :: op
 type(s_exx_ace) :: ace
 integer :: rank,p,i,j,b,k,first,m,rc,err,starts(np),counts(np),mode,t,s,lo,hi
 real(8) :: kv(3,nk),xyz(3,g),energy,eref,edges(3),stats(10),peak(10),local_e(2),total(2)
 complex(8) :: allu(2*g,nb,nk),probe(2,2,1),testw(2,2,1)
 complex(8),allocatable :: u(:,:,:),target(:,:,:),w(:,:,:),ref(:,:,:),act(:,:,:),saved(:,:,:)
 real(8)::occ(nb,nk),bad(nb,nk),base_energy,invalid(4)
 integer::profile,global_err,route,calls,traffic,totals(2),baseline(2)
 character(10)::layout
 complex(8),allocatable::weighted(:,:,:)
 stats=0
 call MPI_Init(rc)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,rc)
 call MPI_Comm_size(MPI_COMM_WORLD,p,rc)
 call require(p==np,'requires 16 ranks')
 do i=1,np
  starts(i)=1+(i-1)*nk/np
  counts(i)=i*nk/np-(i-1)*nk/np
 enddo
 first=starts(rank+1)
 m=counts(rank+1)
 allocate(u(2*g,nb,m),target(2*g,nb,m),w(2*g,nb,m),ref(2*g,nb,m),act(2*g,nb,m),saved(2*g,nb,m))
 do i=1,g
  xyz(:,i)=h*[mod(i-1,n(1)),mod((i-1)/n(1),n(2)),(i-1)/(n(1)*n(2))]
 enddo
 do k=1,nk
  kv(:,k)=[2*pi*(k-1)/(nk*n(1)*h(1)),0d0,0d0]
  do b=1,nb
   do i=1,2*g
    allu(i,b,k)=cmplx(sin(.31d0*i*b+.27d0*k),cos(.17d0*i*k+.53d0*b),8)
   enddo
   do j=1,b-1
    allu(:,b,k)=allu(:,b,k)-allu(:,j,k)*(dv*dot_product(allu(:,j,k),allu(:,b,k)))
   enddo
   allu(:,b,k)=allu(:,b,k)/sqrt(dv*sum(abs(allu(:,b,k))**2))
  enddo
 enddo
 u=allu(:,:,first:first+m-1)
 do route=0,3
 layout='strided'
 if(route>=2)layout='contiguous'
 call exx_k_kernel_init(op,n,[nk,1,1],h,kv,mu,merge(1,2,route==0),err,first,m,fft_layout=layout)
 call require(err==0,'kernel')
 if(.not.allocated(weighted))allocate(weighted,source=u)
 invalid=[-1d-5,1.00001d0,ieee_value(0d0,ieee_quiet_nan),ieee_value(0d0,ieee_positive_inf)]
 do i=1,size(invalid)
  bad=1d0
  if(rank==7)bad(nb,first+m-1)=invalid(i)
  call exx_spinor_weight_sources(u,bad(:,first:first+m-1),weighted,err)
  call require((err/=0).eqv.(rank==7),'invalid occupation status')
  call MPI_Allreduce(err,global_err,1,MPI_INTEGER,MPI_MAX,MPI_COMM_WORLD,rc)
  call require(global_err/=0,'invalid occupation missed')
 enddo
 do profile=0,1
 occ=1d0
 if(profile==1)then
  ! Two electrons per k, with occupied, partial and empty spinors.
  do k=1,nk
   occ(3,k)=dble(mod(k,9))/16d0
   occ(2,k)=1d0-occ(3,k)
  enddo
 endif
 call exx_spinor_weight_sources(u,occ(:,first:first+m-1),weighted,err)
 call require(err==0,'occupation weighting')
 do mode=0,1
  stats=0
  ace_checked_step=mode==1
  ! Select one input spin at a time to isolate all four exchange blocks.
  do t=1,3
   target=u
   if(t==1)target(g+1:,:,:)=0
   if(t==2)target(:g,:,:)=0
   call direct(target,ref,eref)
   call exchange(weighted,target,w)
   do s=1,2
    lo=(s-1)*g+1
    hi=s*g
    call require(maxval(abs(ref(lo:hi,:,:)))>1d-6,'unexcited block')
    i=2*(t-1)+s
    stats(i)=max(stats(i),maxval(abs(w(lo:hi,:,:)-ref(lo:hi,:,:)))/maxval(abs(ref(lo:hi,:,:))))
   enddo
  enddo
  energy=0d0
  do j=1,m
   energy=energy+.5d0*alpha*sum(sum(real(conjg(u(:,:,j))*w(:,:,j),8),dim=1)*occ(:,first+j-1))*dv*(1d0/nk)
  enddo
  local_e=[energy,eref]
  call MPI_Allreduce(local_e,total,2,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,rc)
  call require(total(2)<0,'reference energy')
  if(profile==0)base_energy=total(1)
  if(profile==1)call require(abs(total(1)-base_energy)>1d-6,'insensitive energy')
  stats(7)=abs(total(1)-total(2))/abs(total(2))
  call exx_ace_build(ace,u,w,dv,err)
  call require(err==0,'ACE build')
  call exx_ace_apply(ace,u,act,err)
  call require(err==0,'ACE apply')
  call check_values(act)
  stats(8)=maxval(abs(act-w))/maxval(abs(w))
  stats(9)=maxval(abs(act-ref))/maxval(abs(ref))
  if(mode==0)saved=act
  call require(all(act==saved),'mode mismatch')
  stats(10)=maxval(abs(saved-act))
  do i=1,size(stats)
   call require(ieee_is_finite(stats(i)).and.stats(i)<1d-11,'error bound')
  enddo
  call MPI_Allreduce(stats,peak,size(stats),MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,rc)
  if(rank==0)then
   print *, 'occupation profile',profile
   print *, 'checked, action energy, direct energy',ace_checked_step,total
   print *, 'relative max uu du ud dd full_up full_down',peak(:6)
   print *, 'energy ACE_vs_W ACE_vs_ref mode_abs',peak(7:)
  endif
  target=u
  target(:,2,:)=target(:,1,:)
  call exchange(target,target,w)
  call exx_ace_build(ace,target,w,dv,err)
  call require(err/=0.and..not.allocated(ace%factors),'duplicate columns accepted')
  edges=[.5d-12,1d-12,2d-12]
  probe=0
  probe(1,1,1)=1
  probe(2,2,1)=1
  do i=1,3
   testw=-probe
   testw(2,2,1)=-edges(i)
   call exx_ace_build(ace,probe,testw,1d0,err)
   call require((err==0).eqv.(i==3),'metric cutoff')
   call require(allocated(ace%factors).eqv.(i==3),'invalid factors')
  enddo
  call exx_ace_clear(ace)
 enddo
 enddo
 call exx_k_kernel_destroy(op,err)
 call require(err==0,'release')
 enddo
 call MPI_Barrier(MPI_COMM_WORLD,rc)
 if(rank==0)print *, 'PASS 16 ranks, 19 k, duplicate rejected, cutoff reject/reject/accept'
 call MPI_Finalize(rc)
contains
 subroutine direct(x,y,e)
  ! Explicit reciprocal sum of rank-one projectors. No FFT, kernel tables or ACE.
  complex(8),intent(in)::x(:,:,:)
  complex(8),intent(out)::y(:,:,:)
  real(8),intent(out)::e
  complex(8)::v(2*g),z,phase(g)
  real(8)::q(3),q2,c
  integer::a,d,r,f,idx(3),src,col
  y=0
  e=0
  do a=1,m
   do d=1,nk
    do r=0,g-1
     idx=[mod(r,n(1)),mod(r/n(1),n(2)),r/(n(1)*n(2))]
     q=2*pi*idx/(n*h)+kv(:,first+a-1)-kv(:,d)
     q=q-2*pi/h*anint(q*h/(2*pi))
     q2=sum(q*q)
     if(q2<1d-24)then
      c=pi/mu**2
     else
      c=4*pi*(1-exp(-q2/(4*mu**2)))/q2
     endif
     c=c/(g*nk)
     do f=1,g
      ! Periodic parts use G only. The screened weight uses folded G+k_target-k_source.
      phase(f)=exp(ii*dot_product(2*pi*idx/(n*h),xyz(:,f)))
     enddo
     do src=1,nb
      v=allu(:,src,d)*[phase,phase]
      do col=1,nb
       z=dot_product(v,x(:,col,a))
       y(:,col,a)=y(:,col,a)-c*occ(src,d)*v*z
       e=e-.5d0*alpha*dv*c*abs(z)**2*occ(src,d)*occ(col,first+a-1)/nk
      enddo
     enddo
    enddo
   enddo
  enddo
 end subroutine
 subroutine exchange(source,x,y)
  complex(8),intent(in)::source(:,:,:),x(:,:,:)
  complex(8),intent(out)::y(:,:,:)
  integer::status
  calls=0
  traffic=0
  if(route==0)then
   call exx_spinor_apply_distributed(op,source,x,y,starts,counts,rank,MPI_COMM_WORLD,transpose_tiles,status)
  else
   call exx_spinor_apply_distributed(op,source,x,y,starts,counts,rank,MPI_COMM_WORLD,transpose_tiles,status, &
                                     pair_tiles=route==3,variable_tiles=variable)
  endif
  call require(status==0,'exchange')
  call MPI_Allreduce([calls,traffic],totals,2,MPI_INTEGER,MPI_SUM,MPI_COMM_WORLD,status)
  call require(status==MPI_SUCCESS,'counter sum')
  if(route==0)then
   baseline=totals
  else
   call require(totals(2)==8*g*g*nk,'omitted or padded tile data')
   call require(all(totals<baseline),'batch count or volume')
  endif
  if(rank==0.and.profile==0.and.mode==0.and.t==1)print *, 'route, tile calls/rank, elements',route,calls,totals(2)
  call check_values(y)
 end subroutine
 subroutine transpose_tiles(send,recv,count,comm)
  complex(8),intent(in)::send(:)
  complex(8),intent(out)::recv(:)
  integer,intent(in)::count,comm
  integer::status
  if(count>1)then
   calls=calls+1
   traffic=traffic+count*np
  endif
  call MPI_Alltoall(send,count,MPI_DOUBLE_COMPLEX,recv,count,MPI_DOUBLE_COMPLEX,comm,status)
  call require(status==MPI_SUCCESS,'transpose')
 end subroutine
 subroutine variable(send,recv,sc,rcount,disp,comm)
  complex(8),intent(in)::send(:)
  complex(8),intent(out)::recv(:)
  integer,intent(in)::sc(:),rcount(:),disp(:),comm
  integer::status
  traffic=traffic+sum(sc)
  calls=calls+1
  call MPI_Alltoallv(send,sc,disp,MPI_DOUBLE_COMPLEX,recv,rcount,disp,MPI_DOUBLE_COMPLEX,comm,status)
  call require(status==MPI_SUCCESS,'variable transpose')
 end subroutine
 subroutine check_values(y)
  complex(8),intent(in)::y(:,:,:)
  integer::a,d,r
  do a=1,size(y,3)
   do d=1,size(y,2)
    do r=1,size(y,1)
     call require(ieee_is_finite(real(y(r,d,a),8)).and.ieee_is_finite(aimag(y(r,d,a))),'nonfinite')
    enddo
   enddo
  enddo
 end subroutine
 subroutine require(ok,reason)
  logical,intent(in)::ok
  character(*),intent(in)::reason
  integer::status
  if(ok)return
  print *,rank,reason,stats
  call MPI_Abort(MPI_COMM_WORLD,1,status)
 end subroutine
end program

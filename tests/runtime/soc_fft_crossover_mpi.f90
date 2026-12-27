! Synthetic CPU test. Link the production exchange and ACE modules, no solver startup.
program soc_fft_crossover_mpi
 use mpi
 use exx_spinor
 use exx_k_exchange
 use exx_ace
 use ieee_arithmetic, only: ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 integer,parameter :: n(3)=12,g=product(n),mesh(3)=4,nk=product(mesh),np=16
 real(8),parameter :: pi=acos(-1d0),mu=.11d0,lat=10.26d0,h(3)=lat/sqrt(2d0)/12,dv=lat**3/(4*g)
 complex(8),parameter :: ii=(0d0,1d0)
 type(exx_k_kernel)::op
 type(s_exx_ace)::ace
 integer::rank,p,i,j,b,k,first,m,rc,err,starts(np),counts(np),route,calls,nb,rep,ctrl,traffic
 integer::kgrid(3,nk),idx(3),q(3),sgn,a,d
 integer(8)::totals(2),rss,maxrss
 real(8)::cell(3,3),recip(3,3),kv(3,nk),stats(3),peak(3),t,worst,q2,c,energy(2),total(2)
 complex(8),allocatable::u(:,:,:),w(:,:,:),ref(:,:,:),spin(:,:,:)
 complex(8)::coef(2),wave
 character(10)::layout
 character(64)::report
 integer::out
 type(spinor_grid_kernel)::grid
 interface
  function peak_bytes() bind(c)
   use iso_c_binding
   integer(c_int64_t)::peak_bytes
  end function
 end interface
 stats=0
 call get_command_argument(1,layout)
 read(layout,*)route
 call get_command_argument(2,layout)
 read(layout,*)nb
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
 call require(nb>=1.and.nb<=g,'band count')
 allocate(u(2*g,nb,m),w(2*g,nb,m),ref(2*g,nb,m),spin(2,nb,nk))
 cell=lat/2
 recip=2*pi/lat
 do i=1,3
  cell(i,i)=0
  recip(i,i)=-2*pi/lat
 enddo
 do k=1,nk
  kgrid(:,k)=[mod(k-1,4),mod((k-1)/4,4),(k-1)/16]-mesh/2
  kv(:,k)=matmul(recip,real(kgrid(:,k),8)/mesh)
  do b=1,nb
   spin(:,b,k)=[cmplx(cos(.31d0*b+.27d0*k),0d0,8),exp(ii*(.17d0*k+.53d0*b))*sin(.31d0*b+.27d0*k)]
  enddo
 enddo
 ! A single Fourier mode per spinor makes the independent projector sum exact.
 do j=1,m
  k=first+j-1
  do a=1,nb
   coef=0
   do d=1,nk
    do b=1,nb
     c=0
     do sgn=-1,1,2
      q=sgn*((freq(a)-freq(b))*mesh+kgrid(:,k)-kgrid(:,d))
      q=modulo(q+n*mesh/2,n*mesh)-n*mesh/2
      q2=sum(matmul(recip,real(q,8)/mesh)**2)
      if(q2<1d-24)then
       c=c+pi/mu**2
      else
       c=c+4*pi*(1-exp(-q2/(4*mu**2)))/q2
      endif
     enddo
     coef=coef-spin(:,b,d)*dot_product(spin(:,b,d),spin(:,a,k))*c/(2*g*dv*nk)
    enddo
   enddo
   do i=1,g
    idx=[mod(i-1,12),mod((i-1)/12,12),(i-1)/144]
    wave=exp(ii*2*pi*mod(dot_product(freq(a),idx),12)/12)/sqrt(g*dv)
    u(i:i+g:g,a,j)=wave*spin(:,a,k)
    ref(i:i+g:g,a,j)=wave*coef
   enddo
  enddo
 enddo
 if(route==0)then
  call exx_k_kernel_init(op,n,mesh,h,kv,mu,2,err,first,m,fft_layout='contiguous',cell=cell,reciprocal=recip)
 else
  call exx_k_kernel_init(op,n,mesh,h,kv,mu,2,err,first,m,cell=cell,reciprocal=recip,grid_pairs=grid)
 endif
 call require(err==0,'kernel')
 if(rank==0)then
  write(report,'(a,i0,a,i0,a)')'results-',route,'-',nb,'.txt'
  open(newunit=out,file=report,status='new',action='write')
 endif
 do rep=0,3
  call MPI_Barrier(MPI_COMM_WORLD,rc)
  t=MPI_Wtime()
  call exchange(u,u,w)
  t=MPI_Wtime()-t
  call MPI_Allreduce(t,worst,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,rc)
  rss=peak_bytes()
  call MPI_Allreduce(rss,maxrss,1,MPI_INTEGER8,MPI_MAX,MPI_COMM_WORLD,rc)
  call MPI_Allreduce([int(traffic,8),int(ctrl,8)],totals,2,MPI_INTEGER8,MPI_SUM,MPI_COMM_WORLD,rc)
  if(rank==0)then
   write(out,*) 'sample',route,nb,rep,worst,calls,totals*16,maxrss
   flush(out)
  endif
  call check_values(w)
  stats(1)=maxval(abs(w-ref))/maxval(abs(ref))
  call require(stats(1)<1d-10,'action')
 enddo
 energy=[real(sum(conjg(u)*w),8),real(sum(conjg(u)*ref),8)]*dv*.125d0/nk
 call MPI_Allreduce(energy,total,2,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,rc)
 stats(2)=abs(total(1)/total(2)-1)
 call exx_ace_build(ace,u,w,dv,err)
 call require(err==0,'build')
 call exx_ace_apply(ace,u,w,err)
 call require(err==0,'apply')
 call check_values(w)
 stats(3)=maxval(abs(w-ref))/maxval(abs(ref))
 call require(all(stats<1d-10),'precision')
 call MPI_Allreduce(stats,peak,3,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,rc)
 if(rank==0)then
  write(out,*) 'PASS',peak,total
  close(out)
 endif
 call exx_ace_clear(ace)
 call exx_k_kernel_destroy(op)
 call MPI_Finalize(rc)
contains
 function freq(col) result(v)
  integer,intent(in)::col
  integer::v(3),l
  l=mod((col-1)*137,g)
  v=[mod(l,12),mod(l/12,12),l/144]-6
 end function
 subroutine exchange(source,x,y)
  complex(8),intent(in)::source(:,:,:),x(:,:,:)
  complex(8),intent(out)::y(:,:,:)
  integer::status
  complex(8),allocatable::full(:,:,:)
  calls=0
  ctrl=0
  traffic=0
  if(route==0)then
   call exx_spinor_apply_distributed(op,source,x,y,starts,counts,rank,MPI_COMM_WORLD,transpose_tiles,status, &
                                     pair_tiles=.true.,variable_tiles=variable)
  else
   allocate(full(2*g,nb,nk),stat=status)
   call require(status==0,'source allocation')
   call MPI_Allgatherv(source,size(source),MPI_DOUBLE_COMPLEX,full,counts*2*g*nb,(starts-1)*2*g*nb, &
                       MPI_DOUBLE_COMPLEX,MPI_COMM_WORLD,status)
   call require(status==MPI_SUCCESS,'gather')
   calls=1
   traffic=size(source)*(np-1)
   call spinor_grid_apply(grid,full,x,first,y,status)
  endif
  call require(status==0,'exchange')
 end subroutine
 subroutine transpose_tiles(send,recv,count,comm)
  complex(8),intent(in)::send(:)
  complex(8),intent(out)::recv(:)
  integer,intent(in)::count,comm
  integer::status
  calls=calls+1
  if(count>1)then
   traffic=traffic+count*(np-1)
  else
   ctrl=ctrl+np-1
  endif
  call MPI_Alltoall(send,count,MPI_DOUBLE_COMPLEX,recv,count,MPI_DOUBLE_COMPLEX,comm,status)
  call require(status==MPI_SUCCESS,'transpose')
 end subroutine
 subroutine variable(send,recv,sc,rcount,disp,comm)
  complex(8),intent(in)::send(:)
  complex(8),intent(out)::recv(:)
  integer,intent(in)::sc(:),rcount(:),disp(:),comm
  integer::status
  traffic=traffic+sum(sc)-sc(rank+1)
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

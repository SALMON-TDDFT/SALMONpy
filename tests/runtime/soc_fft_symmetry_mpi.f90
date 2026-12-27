! Synthetic CPU test. Link the production exchange and ACE modules, no solver startup.
program soc_fft_symmetry_mpi
 use mpi
 use exx_symmetry
 use exx_k_orbits
 use exx_spinor
 use exx_k_exchange
 use exx_ace
 use ieee_arithmetic, only: ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 integer,parameter :: n(3)=12,g=product(n),mesh(3)=4,nk=product(mesh),np=16
 real(8),parameter :: pi=acos(-1d0),mu=.11d0,lat=10.26d0,h(3)=lat/12,dv=product(h)
 complex(8),parameter :: ii=(0d0,1d0)
 type(exx_k_kernel)::op
 type(s_exx_ace)::ace
 integer::rank,p,i,j,b,k,first,m,rc,err,starts(np),counts(np),route,calls,nb,rep,ctrl,traffic
 integer,parameter::nr=10,ns=192
 integer::outid,nt,l,slot,kk,r0,z,unit,bands(8),xyz(3,8),nfirst,owner(g),v(3)
 integer(8)::pairs,allpairs
 real(8)::sym(3,4,ns),weights(nr),kr(3,nr),atoms(3,8),diff
 complex(8),allocatable::expanded(:,:,:),src(:,:,:),target(:,:,:),act(:,:,:),test(:,:),base(:,:),mix(:,:),firstw(:,:,:)
 type(s_exx_symmetry_map)::map
 ! Routes 6 then 5 compare a collinear doublet reference with scalar orbits.
 complex(8),allocatable::scalar_target(:,:,:),scalar_action(:,:,:)
 character(20)::energy_file
 integer(8)::totals(2),rss,maxrss
 real(8)::cell(3,3),recip(3,3),kv(3,nk),stats(3),peak(3),t,worst,q2,c,energy(2),total(2)
 complex(8),allocatable::u(:,:,:),w(:,:,:),ref(:,:,:),spin(:,:,:)
 complex(8)::coef(2),wave
 character(10)::layout,fixture,method
 logical::reuse,used_full
 integer(8)::budget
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
 call get_command_argument(3,fixture)
 call get_command_argument(4,method)
 reuse=method=='tiles'.or.method=='full'.or.method=='short'
 budget=0
 if(method=='full'.or.method=='short')then
  budget=16_8*g*g*merge(4,1,route==4)
  if(method=='short')budget=budget-1
 endif
 nb=16
 call MPI_Init(rc)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,rc)
 call MPI_Comm_size(MPI_COMM_WORLD,p,rc)
 call require(p==np,'requires 16 ranks')
 call require(route>=0.and.route<=6,'route')
 cell=0
 do i=1,3
  cell(i,i)=lat
 enddo
 call diamond()
 call symmetry_init(map,n,h,kr,weights,sym,sym,mesh,err,cell)
 call require(err==0,'symmetry init')
 bands=1
 atoms=xyz*lat/12
 call symmetry_validate_atoms(map,atoms,bands,err)
 call require(err==0,'diamond')
 kv=map%full_k
 owner=0
 nfirst=0
 do i=1,g
  if(owner(i)/=0)cycle
  nfirst=nfirst+1
  owner(map%grid(i,:))=nfirst
 enddo
 do i=1,np
  starts(i)=1+(i-1)*nk/np
  counts(i)=nk/np
  if(route>=2.and.route<=5)then
   starts(i)=map%first(min(i,nr+1))
   counts(i)=map%first(min(i+1,nr+1))-starts(i)
  endif
 enddo
 first=starts(rank+1)
 m=counts(rank+1)
 r0=min(rank+1,nr+1)
 nt=merge(min(m,1),m,route>=2.and.route<=5)
 allocate(u(2*g,nb,m),target(2*g,nb,nt),w(2*g,nb,nt),ref(2*g,nb,nt),act(2*g,nb,nt))
 allocate(test(2*g,nb),base(2*g,nb),mix(nb,nb))
 diff=0
 do j=1,m
  k=first+j-1
  call orbitals(k,u(:,:,j))
  call orbitals(map%first(map%owner(k)),base)
  ! All little group images must span the same occupied subspace.
  do slot=1,map%multiplicity(k)
   call symmetry_transform(map,k,slot,base,test,err)
   call require(err==0,'spin transform')
   mix=matmul(conjg(transpose(u(:,:,j))),test)*dv
   diff=max(diff,maxval(abs(matmul(u(:,:,j),mix)-test)))
  enddo
 enddo
 call require(diff<1d-12,'projector covariance')
 target=u(:,:,:nt)
 energy_file='energy.txt'
 if(route>=5)energy_file='scalar-energy.txt'
 if(route==5)then
  allocate(scalar_target(g,8,nt),scalar_action(g,8,nt))
  scalar_target=target(:g,1:16:2,:)
 endif
 deallocate(test,base,mix)
 if(route/=1)then
  call exx_k_kernel_init(op,n,mesh,h,kv,mu,2,err,first,m,fft_layout='contiguous',cell=cell, &
                         reciprocal=identity()*2*pi/lat,defer_fft=.true.)
 else
  call exx_k_kernel_init(op,n,mesh,h,kv,mu,2,err,first,m,cell=cell,reciprocal=identity()*2*pi/lat,grid_pairs=grid)
 endif
 call require(err==0,'kernel')
 if(route==2)then
  allocate(src(2*g,nb,m))
  do j=1,m;do b=1,nb
   src(:g,b,j)=u(:g,b,j)*op%phase(:,j)
   src(g+1:,b,j)=u(g+1:,b,j)*op%phase(:,j)
  enddo;enddo
 endif
 if(rank==0)then
  write(report,'(a,i0,a)')'sym-',route,'.txt'
  open(newunit=out,file=report,status='new',action='write')
  write(out,*)'first points',nfirst
 endif
 do rep=0,3
  call MPI_Barrier(MPI_COMM_WORLD,rc)
  t=MPI_Wtime()
  if(route==5)then
   calls=0;traffic=0;ctrl=0
   call apply_k_orbits(op,map,scalar_target,scalar_target,scalar_action,starts,counts,r0,rank, &
                       MPI_COMM_WORLD,variable,err,reuse_rows=reuse, &
                       full_bytes=budget,full_used=used_full)
   call require(err==0,'scalar orbits')
  else if(route>=2.and.route<=4)then
   traffic=0;calls=0;ctrl=0
   if(route==3)then
    call symmetry_expand(map,r0,target,target,src,expanded,err)
    call require(err==0,'expand')
    do j=1,m;do b=1,size(src,2)
     src(:g,b,j)=src(:g,b,j)*op%phase(:,j)
     src(g+1:,b,j)=src(g+1:,b,j)*op%phase(:,j)
    enddo;enddo
   endif
   if(route==4)then
    call apply_spinor_k_orbits(op,map,target,target,w,starts,counts,r0,rank,MPI_COMM_WORLD,variable,err, &
                               representatives=.true.,reuse_rows=reuse, &
                       full_bytes=budget,full_used=used_full)
   else
    call apply_spinor_k_orbits(op,map,src,target,w,starts,counts,r0,rank,MPI_COMM_WORLD,variable,err)
   endif
   call require(err==0,'orbit action')
  else
   call exchange(u,u,w)
  endif
  if(route==3)deallocate(src,expanded)
  t=MPI_Wtime()-t
  if((route==4.or.route==5).and.fixture=='extended')then
   call require(used_full.eqv.(method=='full'.and.nt>0),'full density selection')
   if(rank==0.and.rep==0)write(out,*)'density method ',method,budget,used_full
  endif
  if(route==5)then
   w=0
   w(:g,1:16:2,:)=scalar_action
   w(g+1:,2:16:2,:)=scalar_action
  endif
  pairs=op%pair_fft_pairs
  if(route==0.or.route==6)pairs=4_8*g*g/np
  if(route==1)pairs=int(m,8)*nk*nb*nb
  call MPI_Allreduce(pairs,allpairs,1,MPI_INTEGER8,MPI_SUM,MPI_COMM_WORLD,rc)
  if(route>=2.and.route<=4)call require(allpairs==4_8*g*nfirst,'lanes')
  call MPI_Allreduce(t,worst,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,rc)
  rss=peak_bytes()
  call MPI_Allreduce(rss,maxrss,1,MPI_INTEGER8,MPI_MAX,MPI_COMM_WORLD,rc)
  call MPI_Allreduce([int(traffic,8),int(ctrl,8)],totals,2,MPI_INTEGER8,MPI_SUM,MPI_COMM_WORLD,rc)
  if(rank==0)then
   write(out,*) 'sample',route,nb,rep,worst,calls,totals*16,maxrss
   flush(out)
  endif
  call check_values(w)
  if(rep==0)allocate(firstw,source=w)
  call require(all(firstw==w),'repeatability')
 enddo
 stats=0
 energy=0
 do j=1,nt
  k=first+j-1
  write(report,'(a,i0,a)')'full-',k,'.bin'
  if(route>=5)report='scalar-'//trim(report)
  if(route==0.or.route==6)then
   open(newunit=unit,file=report,status='new',access='stream',form='unformatted')
   write(unit)w(:,:,j)
   ref(:,:,j)=w(:,:,j)
  else
   open(newunit=unit,file=report,status='old',action='read',access='stream',form='unformatted')
   read(unit)ref(:,:,j)
  endif
  close(unit)
  stats(1)=max(stats(1),maxval(abs(w(:,:,j)-ref(:,:,j)))/maxval(abs(ref(:,:,j))))
  energy=energy+[real(sum(conjg(target(:,:,j))*w(:,:,j)),8),real(sum(conjg(target(:,:,j))*ref(:,:,j)),8)] &
         *dv*.125d0*merge(m,1,route>=2.and.route<=5)/nk
 enddo
 call MPI_Allreduce(energy,total,2,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,rc)
 if(rank==0)then
  if(route==0.or.route==6)then
   open(newunit=unit,file=energy_file,status='new')
   write(unit,*)total(1)
  else
   open(newunit=unit,file=energy_file,status='old',action='read')
   read(unit,*)total(2)
  endif
  close(unit)
  stats(2)=abs(total(1)/total(2)-1)
 endif
 if(nt>0)then
  call exx_ace_build(ace,target,w,dv,err)
  call require(err==0,'build')
  call exx_ace_apply(ace,target,act,err)
  call require(err==0,'apply')
  call check_values(act)
  stats(3)=maxval(abs(act-ref))/maxval(abs(ref))
 endif
 call MPI_Allreduce(stats,peak,3,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,rc)
 if(rank==0)then
  write(out,*)'errors',peak,total,allpairs
 endif
 if(route==3.or.route==4)then
  ! Deliberately break the little-group invariance of the input projector.
  ! The averaged exchange must still agree with the expanded reference.
  act=target
  act(:,1,:)=.4d0*act(:,1,:)
  if(route==3)then
   call symmetry_expand(map,r0,act,target,src,expanded,err)
   call require(err==0,'weighted expand')
   do j=1,m;do b=1,size(src,2)
    src(:g,b,j)=src(:g,b,j)*op%phase(:,j)
    src(g+1:,b,j)=src(g+1:,b,j)*op%phase(:,j)
   enddo;enddo
   call apply_spinor_k_orbits(op,map,src,target,w,starts,counts,r0,rank,MPI_COMM_WORLD,variable,err)
  else
   call apply_spinor_k_orbits(op,map,act,target,w,starts,counts,r0,rank,MPI_COMM_WORLD,variable,err, &
                              representatives=.true.,reuse_rows=reuse, &
                       full_bytes=budget,full_used=used_full)
  endif
  call require(err==0,'weighted')
  call check_values(w)
  diff=0
  if(nt>0)then
   call require(maxval(abs(w-firstw))>1d-10,'weight ignored')
   write(report,'(a,i0,a)')'weighted-',rank,'.bin'
   if(route==3)then
    open(newunit=unit,file=report,status='new',access='stream',form='unformatted')
    write(unit)w
   else
    open(newunit=unit,file=report,status='old',action='read',access='stream',form='unformatted')
    read(unit)ref
    diff=maxval(abs(w-ref))/maxval(abs(ref))
   endif
   close(unit)
  endif
  call MPI_Allreduce(diff,worst,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,rc)
  call require(worst<1d-10,'weighted reference')
  if(rank==0)write(out,*)'weighted',worst
 endif
 if(route==4)then
  do i=1,2
   if(rank==0)act(1,1,1)=ieee_value(0d0,merge(ieee_quiet_nan,ieee_positive_inf,i==1))
   calls=0
   call apply_spinor_k_orbits(op,map,act,target,w,starts,counts,r0,rank,MPI_COMM_WORLD,variable,err, &
                              representatives=.true.,reuse_rows=reuse, &
                       full_bytes=budget,full_used=used_full)
   call require(err/=0.and.calls==0,'nonfinite rejected before data exchange')
  enddo
  if(rank==0)write(out,*)'nonfinite rejected'
  ! With 22 representatives and 16 ranks this forces a second partial
  ! batch. No destination from the previous batch may be updated twice.
  call exx_k_kernel_destroy(op)
  call exx_k_kernel_init(op,n,mesh,h,kv,mu,1,err,first,m,fft_layout='contiguous',cell=cell, &
                         reciprocal=identity()*2*pi/lat,defer_fft=.true.)
  call require(err==0,'tail kernel')
  calls=0;traffic=0;ctrl=0
  call apply_spinor_k_orbits(op,map,target,target,w,starts,counts,r0,rank,MPI_COMM_WORLD,variable,err, &
                             representatives=.true.,reuse_rows=reuse, &
                       full_bytes=budget,full_used=used_full)
  call require(err==0,'tail contraction')
  if(fixture=='extended')call require(used_full.eqv.(method=='full'.and.nt>0),'tail density selection')
  call check_values(w)
  diff=0
  if(nt>0)diff=maxval(abs(w-firstw))/maxval(abs(firstw))
  call MPI_Allreduce(diff,worst,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,rc)
  call require(worst<1d-10,'tail batch mismatch')
  if(rank==0)write(out,*)'tail',worst
 endif
 ! Even tiny nonzero tails must take the dense path. Compare against
 ! the compact support result outside the timed samples.
 if(route==4.or.route==5)then
  if(route==4)then
   act=target+cmplx(1d-60,-1d-60,8)
   call apply_spinor_k_orbits(op,map,act,target,w,starts,counts,r0,rank,MPI_COMM_WORLD,variable,err, &
                              representatives=.true.,reuse_rows=reuse, &
                       full_bytes=budget,full_used=used_full)
  else
   call apply_k_orbits(op,map,scalar_target+cmplx(1d-60,-1d-60,8),scalar_target,scalar_action, &
                       starts,counts,r0,rank,MPI_COMM_WORLD,variable,err,reuse_rows=reuse, &
                       full_bytes=budget,full_used=used_full)
   w=0
   w(:g,1:16:2,:)=scalar_action
   w(g+1:,2:16:2,:)=scalar_action
  endif
  call require(err==0,'dense tails')
  call check_values(w)
  diff=0
  if(nt>0)diff=maxval(abs(w-firstw))/maxval(abs(firstw))
  call MPI_Allreduce(diff,worst,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,rc)
  call require(worst<1d-10,'dense comparison')
  if(rank==0)write(out,*)'dense',worst
 endif
 if(rank==0)close(out)
 call require(all(peak<1d-10),'precision')
 call exx_ace_clear(ace)
 call exx_k_kernel_destroy(op)
 call MPI_Barrier(MPI_COMM_WORLD,rc)
 call MPI_Finalize(rc)
contains
 function identity() result(mat)
  real(8)::mat(3,3)
  integer::a
  mat=0
  do a=1,3
   mat(a,a)=1
  enddo
 end function
 subroutine diamond()
  integer::a,b,c,d,e,f,l,q(3),perm(3),sg(3),hits(0:3,0:3,0:3)
  xyz(:,1)=0
  do a=1,3
   xyz(:,1+a)=6
   xyz(a,1+a)=0
  enddo
  xyz(:,5:8)=xyz(:,:4)+3
  sym=0
  l=0
  do a=1,3;do b=1,3
   if(a==b)cycle
   perm=[a,b,6-a-b]
   do c=0,7
    sg=merge(-1,1,btest(c,[0,1,2]))
    do d=1,4
     l=l+1
     do e=1,3
      sym(e,perm(e),l)=sg(e)
     enddo
     sym(:,4,l)=xyz(:,d+merge(4,0,product(sg)<0))/12d0
    enddo
   enddo
  enddo;enddo
  call require(l==ns,'operations')
  l=0
  do a=0,2;do b=0,a;do c=0,b
   l=l+1
   kr(:,l)=-[a,b,c]*2*pi/(4*lat)
   hits=0
   do d=1,ns
    q=modulo(nint(matmul(sym(:,:3,d),real([a,b,c],8))),4)
    hits(q(1),q(2),q(3))=1
   enddo
   weights(l)=sum(hits)/real(nk,8)
  enddo;enddo;enddo
 end subroutine
 subroutine orbitals(ik,y)
  integer,intent(in)::ik
  complex(8),intent(out)::y(:,:)
  integer::a,b,c,d,i,x(3),r(3),axis(3),j
  complex(8)::mat(2,2),phase
  ! Disjoint site doublets. The axial vector is r cross grad(x*y*z),
  ! with opposite tetrahedral orientation on the two diamond sublattices.
  y=0
  do a=1,8
   do b=-1,1;do c=-1,1;do d=-1,1
    x=[b,c,d]
    if(sum(x*x)/=2.and.any(x/=0))cycle
    axis=merge(1,-1,a<=4)*[b*(c*c-d*d),c*(d*d-b*b),d*(b*b-c*c)]
    mat(1,1)=1+ii*axis(3)
    mat(2,2)=conjg(mat(1,1))
    mat(1,2)=axis(2)+ii*axis(1)
    mat(2,1)=-conjg(mat(1,2))
    if(route>=5)then
     mat=0
     mat(1,1)=sqrt(37d0/13)
     mat(2,2)=mat(1,1)
    endif
    r=modulo(xyz(:,a)+x,12)
    i=1+r(1)+12*r(2)+144*r(3)
    phase=exp(-ii*dot_product(kv(:,ik),h*x))/sqrt(37*dv)
    y(i:i+g:g,2*a-1:2*a)=mat*phase
   enddo;enddo;enddo
  enddo
  if(fixture=='extended')then
   call spread_sites(ik,y)
   call require(all(sum(abs(y(:g,:))**2+abs(y(g+1:,:))**2,dim=2)>0d0),'dense support')
  endif
 end subroutine
 ! Unitary separable convolution. Its Fourier multiplier depends only
 ! on the cubic invariant sum cos((G+k)*h), including reciprocal folds.
 subroutine spread_sites(ik,y)
  integer,intent(in)::ik
  complex(8),intent(inout)::y(:,:)
  complex(8)::kernel(0:11),line(0:11)
  integer::axis,stride,idx,f,d,a,b,j
  do axis=1,3
   stride=12**(axis-1)
   kernel=0
   do d=0,11;do f=0,11
    kernel(d)=kernel(d)+exp(ii*(2*pi*f*d/12+3.1d0*cos(2*pi*f/12+kv(axis,ik)*h(axis))))/12
   enddo;enddo
   do j=1,size(y,2)
    do idx=1,2*g
     if(mod((idx-1)/stride,12)/=0)cycle
     line=y(idx:idx+11*stride:stride,j)
     do a=0,11
      y(idx+a*stride,j)=sum([(kernel(modulo(a-b,12))*line(b),b=0,11)])
     enddo
    enddo
   enddo
  enddo
 end subroutine
 subroutine exchange(source,x,y)
  complex(8),intent(in)::source(:,:,:),x(:,:,:)
  complex(8),intent(out)::y(:,:,:)
  integer::status
  complex(8),allocatable::full(:,:,:)
  calls=0
  ctrl=0
  traffic=0
  if(route==0.or.route==6)then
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

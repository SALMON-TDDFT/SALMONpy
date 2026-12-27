! Positive oscillator factorization for reciprocal tensor LD on a periodic Yee grid.
module salmonpy_nonuniform_tensor_ld
 use iso_c_binding,only:c_int64_t
 use salmonpy_nonuniform_parallel,only:parallel_owned,parallel_aux,parallel_ports,parallel_exchange,parallel_status
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use lorentz_drude_tensor,only:positive_matrix
 use salmonpy_critical_point,only:cp_validate
 use salmonpy_nonuniform_tensor,only:s_tensor_grid,tensor_input,tensor_prepare,tensor_apply, &
  tensor_ld_predict,tensor_model_gather,tensor_model_return
 implicit none
 private
 public::classify_ld_operator
 public::s_tensor_ld,tensor_ld_input,tensor_ld_prepare,tensor_ld_matrix,tensor_ld_advance
 public::tensor_cp_input,cp_plus_shift,cp_padding,symmetric_min_eigenvalue
 public::cell_slot,expand_ld,cp_axis_index,cp_value_p,cp_value_j,cp_value_ps,cp_value_js
 integer,parameter::cp_value_p=1,cp_value_j=2,cp_value_ps=3,cp_value_js=4
 type s_cp_cells
  integer,allocatable::indices(:,:)
  real(8),allocatable::values(:,:,:,:) ! component, cell slot, pole, channel
 end type
 type s_tensor_ld
  type(s_tensor_grid)::solve
  logical::diagonal_operator=.false.
  integer::nm=0,np=0
  real(8)::dt=0d0,energy=0d0,heat=0d0,work=0d0,work_error=0d0,factor_error=0d0
  real(8),allocatable::background(:,:,:),plus(:,:,:),minus(:,:,:),factor(:,:,:,:),rootdiag(:,:,:)
  real(8),allocatable::omega(:,:),gamma(:,:),a(:,:),b(:,:),c(:,:)
  real(8),allocatable::u(:,:,:,:,:,:),v(:,:,:,:,:,:),us(:,:,:,:,:,:),vs(:,:,:,:,:,:)
  real(8),allocatable::polarization(:,:,:,:),current(:,:,:,:),oldcurrent(:,:,:,:),predictor(:,:,:,:)
  real(8),allocatable::diag_bg(:,:,:,:),diag_plus(:,:,:,:),diag_minus(:,:,:,:)
  ! Unfactored critical-point (CP) block; ncp=0 leaves every LD path unchanged.
  ! Parameters and coefficients are (ncp,nm); only active cells store states.
  ! Each cell has mean and variance channels for polarization and current.
  ! A term with a=b=omega=gamma=0 is padding: all its coefficients are zero.
  ! cp_alpha is the plan's A (Fortran names are case-insensitive, cp_a is the strength).
  integer::ncp=0
  type(s_cp_cells),allocatable::cp_cells(:)
  type(s_cp_cells),allocatable::ld_cells(:)
  real(8),allocatable::ld_buffer(:,:)
  logical::cp_periodic_local(3)=.false.
  real(8),allocatable::cp_a(:,:),cp_b(:,:),cp_omega(:,:),cp_gamma(:,:)
  real(8),allocatable::cp_alpha(:,:),cp_c2(:,:),cp_d(:,:),cp_c3(:,:)
  ! Padded checkpoint / redistribution staging, released after packing.
  real(8),allocatable::cp_p(:,:,:,:,:,:),cp_j(:,:,:,:,:,:),cp_ps(:,:,:,:,:,:),cp_js(:,:,:,:,:,:)
 end type
contains
 subroutine factor_psd(matrix,factor,error,status)
  real(8),intent(in)::matrix(3,3)
  real(8),intent(out)::factor(3,3),error
  integer,intent(out)::status
  real(8)::r(3,3),vectors(3,3),scale,largest,tau,rotation,co,si,x,y,app,aqq,apq,residual(3,3)
  integer::i,j,p,q,iteration
  status=1;factor=0d0;error=0d0
  if(.not.positive_matrix(matrix,.false.))return
  scale=maxval(abs(matrix))
  if(scale==0d0)then
   status=0;return
  endif
  r=(.5d0*matrix+.5d0*transpose(matrix))/scale;vectors=0d0
  do i=1,3
   vectors(i,i)=1d0
  enddo
  do iteration=1,60
   largest=0d0;p=1;q=2
   do j=2,3
   do i=1,j-1
    if(abs(r(i,j))>largest)then
     largest=abs(r(i,j));p=i;q=j
    endif
   enddo
   enddo
   if(largest<=4d0*epsilon(1d0)*maxval(abs(r)))exit
   app=r(p,p);aqq=r(q,q);apq=r(p,q)
   tau=(aqq-app)/(2d0*apq)
   rotation=sign(1d0,tau)/(abs(tau)+sqrt(1d0+tau*tau))
   co=1d0/sqrt(1d0+rotation*rotation);si=rotation*co
   do i=1,3
    if(i/=p.and.i/=q)then
     x=r(i,p);y=r(i,q)
     r(i,p)=co*x-si*y;r(p,i)=r(i,p)
     r(i,q)=si*x+co*y;r(q,i)=r(i,q)
    endif
    x=vectors(i,p);y=vectors(i,q)
    vectors(i,p)=co*x-si*y;vectors(i,q)=si*x+co*y
   enddo
   r(p,p)=app-rotation*apq;r(q,q)=aqq+rotation*apq;r(p,q)=0d0;r(q,p)=0d0
  enddo
  if(iteration>60)return
  do j=1,3
   if(r(j,j)<-128d0*epsilon(1d0))return
   factor(:,j)=vectors(:,j)*sqrt(max(r(j,j),0d0))*sqrt(scale)
  enddo
  residual=matmul(factor,transpose(factor))/scale-matrix/scale
  error=maxval(abs(residual));status=4
  do j=1,3
  do i=1,3
   if(.not.ieee_is_finite(factor(i,j)))return
  enddo
  enddo
  if(.not.ieee_is_finite(error))return
  status=0
 end subroutine
 subroutine tensor_ld_input(t,dims,nm,np,nids,ids,wp,strength,omega,gamma,eps,dt,rtol,maxiter,status)
  type(s_tensor_ld),intent(out)::t
  integer,intent(in)::dims(3),nm,np,maxiter
  integer(c_int64_t),intent(in)::nids,ids(*)
  real(8),intent(in)::wp(nm),strength(np,3,3,nm),omega(np,nm),gamma(np,nm),eps(3,3,nm),dt,rtol
  integer,intent(out)::status
  type(s_tensor_grid)::small
  real(8)::identity(3,3),gain(3,3),root(3,3),error,den,pi,lower(0:nm)
  integer::i,j,k,d,m,p,ios,a,b
  integer(c_int64_t)::count,index
  status=1
  if(nm<1.or.np<1.or.nm==huge(nm))return
  if(.not.ieee_is_finite(dt).or.dt<=0d0)return
  identity=0d0
  do d=1,3
   identity(d,d)=1d0
  enddo
  call tensor_input(t%solve,dims,9_c_int64_t,identity,rtol,maxiter,status)
  if(status/=0)return
  count=int(dims(1),c_int64_t)*dims(2)*dims(3)
  status=1
  if(nids/=1.and.nids/=3.and.nids/=3*count)return
  do index=1,nids
   if(ids(index)<0.or.ids(index)>nm)return
  enddo
  status=2
  allocate(t%background(3,3,0:nm),t%plus(3,3,0:nm),t%minus(3,3,0:nm), &
   t%factor(3,3,np,nm),t%rootdiag(3,np,nm),t%omega(np,nm),t%gamma(np,nm), &
   t%a(np,nm),t%b(np,nm),t%c(np,nm),t%solve%grid%owner(3,dims(1),dims(2),dims(3)), &
   t%solve%grid%model_matrix(3,3,0:nm),stat=ios)
  if(ios/=0)return
  t%nm=nm;t%np=np;t%dt=dt;t%background(:,:,0)=identity;lower(0)=1d0
  t%omega=omega;t%gamma=gamma;pi=acos(-1d0)
  do m=1,nm
   call tensor_input(small,[2,2,2],9_c_int64_t,eps(:,:,m),rtol,maxiter,status)
   if(status/=0)return
   t%background(:,:,m)=small%grid%coefficient(:,:,1,1,1);lower(m)=small%lower_bound
   status=1
   if(.not.ieee_is_finite(wp(m)).or.wp(m)<0d0)return
   do p=1,np
    if(.not.ieee_is_finite(omega(p,m)).or..not.ieee_is_finite(gamma(p,m)))return
    if(omega(p,m)<0d0.or.gamma(p,m)<0d0)return
    do b=1,3
    do a=1,3
     gain(a,b)=strength(p,a,b,m)*wp(m)**2/(4d0*pi)
     if(.not.ieee_is_finite(gain(a,b)))then
      status=4;return
     endif
    enddo
    enddo
    call factor_psd(gain,root,error,status)
    if(status/=0)return
    t%factor(:,:,p,m)=root;t%factor_error=max(t%factor_error,error)
    do d=1,3
     t%rootdiag(d,p,m)=sqrt(sum(root(d,:)**2))
    enddo
    den=1d0+gamma(p,m)*dt/2d0+(omega(p,m)*dt)**2/4d0
    t%a(p,m)=(1d0-gamma(p,m)*dt/2d0-(omega(p,m)*dt)**2/4d0)/den
    t%b(p,m)=dt/(2d0*den);t%c(p,m)=omega(p,m)**2*dt/den
    status=4
    if(.not.ieee_is_finite(t%a(p,m)).or..not.ieee_is_finite(t%b(p,m)))return
    if(.not.ieee_is_finite(t%c(p,m)))return
   enddo
  enddo
  do k=1,dims(3)
  do j=1,dims(2)
  do i=1,dims(1)
  do d=1,3
   index=1
   if(nids==3)index=d
   if(nids>3)index=i+int(dims(1),c_int64_t)*(j-1+int(dims(2),c_int64_t)*(k-1+int(dims(3),c_int64_t)*(d-1)))
   t%solve%grid%owner(d,i,j,k)=int(ids(index))
  enddo
  enddo
  enddo
  enddo
  t%solve%lower_bound=huge(1d0)
  do m=0,nm
   if(any(t%solve%grid%owner==m))t%solve%lower_bound=min(t%solve%lower_bound,lower(m))
  enddo
  t%plus=t%background;t%minus=t%background
  do m=1,nm
  do p=1,np
   gain=matmul(t%factor(:,:,p,m),transpose(t%factor(:,:,p,m)))
   t%plus(:,:,m)=t%plus(:,:,m)+2d0*pi*dt*t%b(p,m)*gain
   t%minus(:,:,m)=t%minus(:,:,m)-2d0*pi*dt*t%b(p,m)*gain
  enddo
  enddo
  call classify_ld_operator(t)
  t%solve%grid%diagonal_only=.false.;status=0
 end subroutine
 ! Classify the replicated table once, independent of local material IDs.
 ! Subsequent CP shifts change only the diagonal. Recompute on checkpoint load.
 subroutine classify_ld_operator(t)
  type(s_tensor_ld),intent(inout)::t
  integer::a,b
  t%diagonal_operator=.false.
  if(.not.allocated(t%plus).or..not.allocated(t%minus))return
  if(any(shape(t%plus)/=[3,3,t%nm+1]).or.any(shape(t%minus)/=shape(t%plus)))return
  do a=1,3
  do b=1,3
   if(a==b)cycle
   if(any(t%minus(a,b,:)/=0d0).or.any(t%plus(a,b,:)/=0d0))return
  enddo
  enddo
  t%diagonal_operator=.true.
 end subroutine
 ! Convert padded field indices to CP state indices. Periodic copies along
 ! unpartitioned axes refer to the owned cell at the opposite end.
 elemental integer function cp_axis_index(index,n,local) result(cell)
  integer,intent(in)::index,n
  logical,intent(in)::local
  cell=index
  if(local)then
   cell=index-1
   if(index==1)cell=n-2
   if(index==n)cell=1
  endif
 end function
 ! Match the z, y, x order of prepare_cells. Used by redistribution
 ! when reading from a live packed tile.
 integer function cell_slot(indices,index) result(slot)
  integer,intent(in)::indices(:,:),index(3)
  integer::low,high,mid,d
  slot=0
  low=1;high=size(indices,2)
  do while(low<=high)
   mid=low+(high-low)/2
   do d=3,1,-1
    if(indices(d,mid)/=index(d))exit
   enddo
   if(d==0)then
    slot=mid;return
   endif
   if(indices(d,mid)<index(d))then
    low=mid+1
   else
    high=mid-1
   endif
  enddo
 end function
 subroutine tensor_ld_prepare(t,h,dual,status)
  type(s_tensor_ld),intent(inout)::t
  real(8),intent(in)::h(0:,:),dual(0:,:)
  integer,intent(out)::status
  integer::nx,ny,nz,i,j,k,d,m,ios
  nx=t%solve%grid%dims(1);ny=t%solve%grid%dims(2);nz=t%solve%grid%dims(3)
  call tensor_prepare(t%solve,h,dual,status)
  if(status/=0)return
  status=2
  allocate(t%polarization(3,nx,ny,nz),t%current(3,nx,ny,nz),t%oldcurrent(3,nx,ny,nz),t%predictor(3,nx,ny,nz), &
   t%diag_bg(3,nx,ny,nz),t%diag_plus(3,nx,ny,nz),t%diag_minus(3,nx,ny,nz),stat=ios)
  if(ios/=0)return
  t%polarization=0d0;t%current=0d0;t%oldcurrent=0d0;t%predictor=0d0
  do k=1,nz
  do j=1,ny
  do i=1,nx
  do d=1,3
   m=t%solve%grid%owner(d,i,j,k)
   t%diag_bg(d,i,j,k)=t%background(d,d,m)
   t%diag_plus(d,i,j,k)=t%plus(d,d,m);t%diag_minus(d,i,j,k)=t%minus(d,d,m)
  enddo
  enddo
  enddo
  enddo
  call tensor_ld_matrix(t,0)
  call prepare_cells(t,status,.true.)
 end subroutine
 subroutine tensor_ld_matrix(t,kind)
  type(s_tensor_ld),intent(inout)::t
  integer,intent(in)::kind
  select case(kind)
  case(0)
   t%solve%grid%model_matrix=t%background;t%solve%grid%diag=t%diag_bg
  case(1)
   t%solve%grid%model_matrix=t%plus;t%solve%grid%diag=t%diag_plus
  case(-1)
   t%solve%grid%model_matrix=t%minus;t%solve%grid%diag=t%diag_minus
  end select
 end subroutine
 ! Both gather and return touch the edge at the cell and the preceding
 ! edge in each direction. Either edge can activate a material at an interface.
 subroutine prepare_cells(t,status,ld)
  type(s_tensor_ld),intent(inout)::t
  integer,intent(out)::status
  logical,intent(in)::ld
  logical::driven,dense
  integer::low(3),high(3),dims(3),index(3),previous(3),i,j,k,d,m,n,pass,ios
  type(s_cp_cells),allocatable::cells(:)
  status=2
  ! Only checkpoint reads and retiled states supply dense oscillators.
  dense=ld.and.allocated(t%u)
  allocate(cells(t%nm),stat=ios)
  if(ios/=0)return
  dims=t%solve%grid%dims
  low=1;high=dims
  ! LD projection also reads synchronized halo oscillators.
  if(.not.ld.and.t%solve%grid%parallel%active)then
   low=2;high=t%solve%grid%parallel%core+1
  endif
  associate(owner=>t%solve%grid%owner)
  do m=1,t%nm
   driven=.true.
   if(ld)driven=any(t%factor(:,:,:,m)/=0d0).or.any(t%rootdiag(:,:,m)/=0d0)
   do pass=1,2
    n=0
    do k=low(3),high(3)
    do j=low(2),high(2)
    do i=low(1),high(1)
     index=[i,j,k]
     do d=1,3
      previous=index;previous(d)=modulo(index(d)-2,dims(d))+1
      if(owner(d,i,j,k)==m.or.owner(d,previous(1),previous(2),previous(3))==m)exit
     enddo
     if(d>3.or..not.driven)then
      if(.not.dense)cycle
      ! Keep any pre-existing oscillator (including invalid data) on restart.
      if(all(t%u(:,i,j,k,:,m)==0d0).and.all(t%v(:,i,j,k,:,m)==0d0).and. &
         all(t%us(:,i,j,k,:,m)==0d0).and.all(t%vs(:,i,j,k,:,m)==0d0))cycle
     endif
     n=n+1
     if(pass==1)cycle
     cells(m)%indices(:,n)=index
     if(dense)then
      cells(m)%values(:,n,:,1)=t%u(:,i,j,k,:,m)
      cells(m)%values(:,n,:,2)=t%v(:,i,j,k,:,m)
      cells(m)%values(:,n,:,3)=t%us(:,i,j,k,:,m)
      cells(m)%values(:,n,:,4)=t%vs(:,i,j,k,:,m)
     endif
    enddo
    enddo
    enddo
    if(pass==1)then
     allocate(cells(m)%indices(3,n),cells(m)%values(3,n,merge(t%np,t%ncp,ld),4),stat=ios)
     if(ios/=0)return
     cells(m)%values=0d0
    endif
   enddo
  enddo
  end associate
  if(ld)then
   if(dense)deallocate(t%u,t%v,t%us,t%vs)
   call move_alloc(cells,t%ld_cells)
   status=0
   return
  endif
  if(allocated(t%cp_p))then
   do m=1,t%nm
    do n=1,size(cells(m)%indices,2)
     index=cells(m)%indices(:,n)
     i=index(1);j=index(2);k=index(3)
     cells(m)%values(:,n,:,cp_value_p)=t%cp_p(:,i,j,k,:,m)
     cells(m)%values(:,n,:,cp_value_j)=t%cp_j(:,i,j,k,:,m)
     cells(m)%values(:,n,:,cp_value_ps)=t%cp_ps(:,i,j,k,:,m)
     cells(m)%values(:,n,:,cp_value_js)=t%cp_js(:,i,j,k,:,m)
    enddo
   enddo
   deallocate(t%cp_p,t%cp_j,t%cp_ps,t%cp_js)
  endif
  call move_alloc(cells,t%cp_cells)
  status=0
 end subroutine
 ! Only legacy dense transformations (crop and retile) need expanded state.
 subroutine expand_ld(t,dims,copy,status)
  type(s_tensor_ld),intent(inout)::t
  integer,intent(in)::dims(3)
  logical,intent(in)::copy
  integer,intent(out)::status
  integer::i,j,k,m,n,index(3)
  status=0
  if(.not.allocated(t%ld_cells))return
  allocate(t%u(3,dims(1),dims(2),dims(3),t%np,t%nm),stat=status)
  if(status/=0)return
  allocate(t%v,t%us,t%vs,mold=t%u,stat=status)
  if(status/=0)return
  t%u=0d0;t%v=0d0;t%us=0d0;t%vs=0d0
  if(copy)then
   do m=1,t%nm
    do n=1,size(t%ld_cells(m)%indices,2)
     index=t%ld_cells(m)%indices(:,n)
     i=index(1);j=index(2);k=index(3)
     t%u(:,i,j,k,:,m)=t%ld_cells(m)%values(:,n,:,1)
     t%v(:,i,j,k,:,m)=t%ld_cells(m)%values(:,n,:,2)
     t%us(:,i,j,k,:,m)=t%ld_cells(m)%values(:,n,:,3)
     t%vs(:,i,j,k,:,m)=t%ld_cells(m)%values(:,n,:,4)
    enddo
   enddo
  endif
  deallocate(t%ld_cells)
  if(allocated(t%ld_buffer))deallocate(t%ld_buffer)
 end subroutine

 subroutine allocate_faces(t,status)
  type(s_tensor_ld),intent(inout)::t
  integer,intent(out)::status
  integer(8)::dims(3),length
  integer::ios
  status=2
  dims=t%solve%grid%dims
  length=maxval(dims*cshift(dims,1))
  if(length>huge(0)/(12_8*t%np+3)/t%nm)return
  allocate(t%ld_buffer(length*(12_8*t%np+3),2),stat=ios)
  if(ios==0)status=0
 end subroutine

 ! Forward corners in axis order. Send cell coordinates because at a low
 ! ghost the preceding Yee edge can lie outside the tile.
 subroutine exchange_ld(t,status)
  type(s_tensor_ld),intent(inout)::t
  integer,intent(out)::status
  integer::d,a,b,side,src,dst,m,n,q,index(3),dims(3),width,sent,received
  dims=t%solve%grid%dims
  width=12*t%np
  associate(buf=>t%ld_buffer)
  do d=1,3
   a=mod(d,3)+1;b=mod(a,3)+1
   do side=0,1
    src=merge(2,dims(d)-1,side==0)
    dst=merge(dims(d),1,side==0)
    sent=0
    do m=1,t%nm
     associate(c=>t%ld_cells(m))
     do n=1,size(c%indices,2)
      index=c%indices(:,n)
      if(index(d)==dst)c%values(:,n,:,:)=0d0
      if(index(d)/=src)cycle
      if(any(index(d+1:)<=1.or.index(d+1:)>=dims(d+1:)))cycle
      buf(sent+1:sent+3,1)=[m,index(a),index(b)]
      buf(sent+4:sent+3+width,1)=reshape(c%values(:,n,:,:),[width])
      sent=sent+3+width
     enddo
     end associate
    enddo
    call parallel_aux(t%solve%grid%parallel,buf,d,side,sent,received,status)
    if(status/=0)return
    status=4
    if(mod(received,width+3)/=0)return
    do q=1,received,width+3
     m=int(buf(q,2));index(d)=dst;index(a)=int(buf(q+1,2));index(b)=int(buf(q+2,2))
     if(m<1.or.m>t%nm)return
     associate(c=>t%ld_cells(m))
     n=cell_slot(c%indices,index)
     if(n/=0)c%values(:,n,:,:)=reshape(buf(q+3:q+2+width,2),[3,t%np,4])
     end associate
    enddo
   enddo
  enddo
  end associate
  status=0
 end subroutine
 subroutine project(t)
  type(s_tensor_ld),intent(inout)::t
  real(8)::mean(3),variance(3),pred(3),preds(3)
  integer::m,p,i,j,k,n,index(3)
  t%polarization=0d0;t%current=0d0;t%predictor=0d0
  do m=1,t%nm
  do p=1,t%np
  associate(val=>t%ld_cells(m)%values)
  do n=1,size(t%ld_cells(m)%indices,2)
   index=t%ld_cells(m)%indices(:,n)
   i=index(1);j=index(2);k=index(3)
   mean=matmul(t%factor(:,:,p,m),val(:,n,p,1));variance=t%rootdiag(:,p,m)*val(:,n,p,3)
   call tensor_model_return(t%solve%grid,mean,variance,[i,j,k],m,t%polarization)
   mean=matmul(t%factor(:,:,p,m),val(:,n,p,2));variance=t%rootdiag(:,p,m)*val(:,n,p,4)
   call tensor_model_return(t%solve%grid,mean,variance,[i,j,k],m,t%current)
   call tensor_ld_predict(t%a(p,m),t%c(p,m),val(:,n,p,1),val(:,n,p,2),pred)
   call tensor_ld_predict(t%a(p,m),t%c(p,m),val(:,n,p,3),val(:,n,p,4),preds)
   mean=matmul(t%factor(:,:,p,m),pred);variance=t%rootdiag(:,p,m)*preds
   call tensor_model_return(t%solve%grid,mean,variance,[i,j,k],m,t%predictor)
  enddo
  end associate
  enddo
  enddo
  if(t%ncp==0)return
  if(t%solve%grid%parallel%active)then
   ! The normal component on the low ghost face collects the CP contribution
   ! to the neighbor's last owned edge. Port exchange will refill the ghosts.
   t%polarization(1,1,:,:)=0d0;t%polarization(2,:,1,:)=0d0;t%polarization(3,:,:,1)=0d0
   t%current(1,1,:,:)=0d0;t%current(2,:,1,:)=0d0;t%current(3,:,:,1)=0d0
   t%predictor(1,1,:,:)=0d0;t%predictor(2,:,1,:)=0d0;t%predictor(3,:,:,1)=0d0
  endif
  do m=1,t%nm
  do p=1,t%ncp
  do n=1,size(t%cp_cells(m)%indices,2)
   index=t%cp_cells(m)%indices(:,n)
   call tensor_model_return(t%solve%grid,t%cp_cells(m)%values(:,n,p,cp_value_p), &
    t%cp_cells(m)%values(:,n,p,cp_value_ps),index,m,t%polarization)
   call tensor_model_return(t%solve%grid,t%cp_cells(m)%values(:,n,p,cp_value_j), &
    t%cp_cells(m)%values(:,n,p,cp_value_js),index,m,t%current)
   pred=.5d0*((1d0+t%cp_alpha(p,m))*t%cp_cells(m)%values(:,n,p,cp_value_j) &
    -t%cp_c3(p,m)*t%cp_cells(m)%values(:,n,p,cp_value_p))
   preds=.5d0*((1d0+t%cp_alpha(p,m))*t%cp_cells(m)%values(:,n,p,cp_value_js) &
    -t%cp_c3(p,m)*t%cp_cells(m)%values(:,n,p,cp_value_ps))
   call tensor_model_return(t%solve%grid,pred,preds,index,m,t%predictor)
  enddo
  enddo
  enddo
 end subroutine
 subroutine tensor_ld_advance(t,status,old_synced)
  logical,optional,intent(in)::old_synced
  type(s_tensor_ld),intent(inout)::t
  integer,intent(out)::status
  real(8)::mean(3),variance(3),oldmean(3),oldvariance(3),drive(3),drives(3)
  real(8)::oldv(3),oldvs(3),mid(3),mids(3),volume
  integer::m,p,i,j,k,n,d,index(3)
  status=4;t%energy=0d0
  call parallel_exchange(t%solve%grid%parallel,t%solve%old,status,from_synced_e=old_synced)
  if(status/=0)return
  call parallel_exchange(t%solve%grid%parallel,t%solve%x,status)
  if(status/=0)return
  if(t%np>0.and..not.allocated(t%ld_cells))then
   call prepare_cells(t,status,.true.)
   if(status/=0)goto 90
  endif
  if(t%np>0.and.t%solve%grid%parallel%active.and..not.allocated(t%ld_buffer))then
   call allocate_faces(t,status)
   if(status/=0)goto 90
  endif
  status=4
  do m=1,t%nm
  do p=1,t%np
  associate(val=>t%ld_cells(m)%values)
  do n=1,size(t%ld_cells(m)%indices,2)
   index=t%ld_cells(m)%indices(:,n)
   i=index(1);j=index(2);k=index(3)
   if(.not.parallel_owned(t%solve%grid%parallel,[i,j,k]))cycle
   ! project clears both arrays before their next use. Reuse their slots
   ! within this material only, keeping the pole-major energy/heat sums.
   if(p==1)then
    call tensor_model_gather(t%solve%grid,t%solve%x,index,m,mean,variance)
    call tensor_model_gather(t%solve%grid,t%solve%old,index,m,oldmean,oldvariance)
    mean=mean+oldmean
    variance=variance+oldvariance
    if(t%np>1)then
     t%polarization(:,i,j,k)=mean
     t%predictor(:,i,j,k)=variance
    endif
   else
    mean=t%polarization(:,i,j,k)
    variance=t%predictor(:,i,j,k)
   endif
   drive=matmul(transpose(t%factor(:,:,p,m)),mean)
   drives=t%rootdiag(:,p,m)*variance
   oldv=val(:,n,p,2);oldvs=val(:,n,p,4)
   val(:,n,p,2)=t%a(p,m)*oldv+t%b(p,m)*drive-t%c(p,m)*val(:,n,p,1)
   val(:,n,p,4)=t%a(p,m)*oldvs+t%b(p,m)*drives-t%c(p,m)*val(:,n,p,3)
   mid=.5d0*(oldv+val(:,n,p,2));mids=.5d0*(oldvs+val(:,n,p,4))
   val(:,n,p,1)=val(:,n,p,1)+t%dt*mid
   val(:,n,p,3)=val(:,n,p,3)+t%dt*mids
   volume=t%solve%grid%volume(i,j,k)
   do d=1,3
    if(.not.ieee_is_finite(val(d,n,p,1)).or..not.ieee_is_finite(val(d,n,p,2)))goto 90
    if(.not.ieee_is_finite(val(d,n,p,3)).or..not.ieee_is_finite(val(d,n,p,4)))goto 90
    t%energy=t%energy+.5d0*volume*(val(d,n,p,2)**2+val(d,n,p,4)**2+ &
     t%omega(p,m)**2*(val(d,n,p,1)**2+val(d,n,p,3)**2))
    t%heat=t%heat+t%dt*volume*t%gamma(p,m)*(mid(d)**2+mids(d)**2)
   enddo
  enddo
  end associate
  enddo
  enddo
  ! CP terms: J and P are stored directly; no energy or heat contribution.
  if(t%ncp>0)then
  if(.not.allocated(t%cp_cells))then
   call prepare_cells(t,status,.false.)
   if(status/=0)goto 90
   status=4
  endif
  do m=1,t%nm
  do p=1,t%ncp
  do n=1,size(t%cp_cells(m)%indices,2)
   index=t%cp_cells(m)%indices(:,n)
   call tensor_model_gather(t%solve%grid,t%solve%x,index,m,mean,variance)
   call tensor_model_gather(t%solve%grid,t%solve%old,index,m,oldmean,oldvariance)
   oldv=t%cp_cells(m)%values(:,n,p,cp_value_j)
   oldvs=t%cp_cells(m)%values(:,n,p,cp_value_js)
   t%cp_cells(m)%values(:,n,p,cp_value_j)=t%cp_alpha(p,m)*oldv &
    +t%cp_c2(p,m)*(mean+oldmean)+t%cp_d(p,m)*(mean-oldmean) &
    -t%cp_c3(p,m)*t%cp_cells(m)%values(:,n,p,cp_value_p)
   t%cp_cells(m)%values(:,n,p,cp_value_js)=t%cp_alpha(p,m)*oldvs &
    +t%cp_c2(p,m)*(variance+oldvariance) &
    +t%cp_d(p,m)*(variance-oldvariance)-t%cp_c3(p,m)*t%cp_cells(m)%values(:,n,p,cp_value_ps)
   t%cp_cells(m)%values(:,n,p,cp_value_p)=t%cp_cells(m)%values(:,n,p,cp_value_p) &
    +.5d0*t%dt*(t%cp_cells(m)%values(:,n,p,cp_value_j)+oldv)
   t%cp_cells(m)%values(:,n,p,cp_value_ps)=t%cp_cells(m)%values(:,n,p,cp_value_ps) &
    +.5d0*t%dt*(t%cp_cells(m)%values(:,n,p,cp_value_js)+oldvs)
   do d=1,3
    if(.not.ieee_is_finite(t%cp_cells(m)%values(d,n,p,cp_value_p)) &
     .or..not.ieee_is_finite(t%cp_cells(m)%values(d,n,p,cp_value_j)))goto 90
    if(.not.ieee_is_finite(t%cp_cells(m)%values(d,n,p,cp_value_ps)) &
     .or..not.ieee_is_finite(t%cp_cells(m)%values(d,n,p,cp_value_js)))goto 90
   enddo
  enddo
  enddo
  enddo
  endif
  status=0
90 call parallel_status(t%solve%grid%parallel,status)
  if(status/=0)return
  if(t%np>0.and.t%solve%grid%parallel%active)call exchange_ld(t,status)
  if(status/=0)return
  call project(t)
  call parallel_ports(t%solve%grid%parallel,t%polarization,t%current,t%predictor,status,t%ncp>0)
  if(status/=0)return
  status=4
  do k=1,t%solve%grid%dims(3)
  do j=1,t%solve%grid%dims(2)
  do i=1,t%solve%grid%dims(1)
  if(.not.parallel_owned(t%solve%grid%parallel,[i,j,k]))cycle
  do d=1,3
   if(.not.ieee_is_finite(t%current(d,i,j,k)).or..not.ieee_is_finite(t%polarization(d,i,j,k)))return
   t%work=t%work+t%dt*t%solve%grid%weight(d,i,j,k)* &
    (.5d0*(t%oldcurrent(d,i,j,k)+t%current(d,i,j,k)))*(.5d0*(t%solve%old(d,i,j,k)+t%solve%x(d,i,j,k)))
  enddo
  enddo
  enddo
  enddo
  if(.not.ieee_is_finite(t%energy).or..not.ieee_is_finite(t%heat).or..not.ieee_is_finite(t%work))return
  ! CP terms carry no stored energy here, so the LD work identity is not applicable.
  if(.not.t%solve%grid%parallel%active.and.t%ncp==0)t%work_error=max(t%work_error,abs(t%work-t%energy-t%heat))
  status=0
 end subroutine

 ! Scalar plus-matrix shift 2*pi*dt*sum(c2+d) of one material's CP terms (padding skipped).
 real(8) function cp_plus_shift(ncp,a,b,omega,gamma,dt,minus) result(value)
  integer,intent(in)::ncp
  real(8),intent(in)::a(ncp),b(ncp),omega(ncp),gamma(ncp),dt
  logical,intent(in)::minus
  real(8)::c0,c2,d,pi
  integer::q
  value=0d0;pi=acos(-1d0)
  do q=1,ncp
   if(cp_padding(a(q),b(q),omega(q),gamma(q)))cycle
   c0=1d0+gamma(q)*dt/2d0+(omega(q)*dt)**2/4d0
   c2=a(q)*dt/(8d0*pi*c0);d=b(q)/(4d0*pi*c0)
   if(minus)then
    value=value-2d0*pi*dt*(c2-d)
   else
    value=value+2d0*pi*dt*(c2+d)
   endif
  enddo
 end function
 logical function cp_padding(a,b,omega,gamma) result(padding)
  real(8),intent(in)::a,b,omega,gamma
  padding=a==0d0.and.b==0d0.and.omega==0d0.and.gamma==0d0
 end function
 ! Smallest eigenvalue of the symmetric part of a 3x3 matrix by cyclic Jacobi rotations.
 real(8) function symmetric_min_eigenvalue(matrix) result(value)
  real(8),intent(in)::matrix(3,3)
  real(8)::r(3,3),tau,rotation,co,si,x,y,app,aqq,apq,scale
  integer::i,p,q,sweep
  r=.5d0*matrix+.5d0*transpose(matrix);scale=maxval(abs(r))
  if(scale==0d0)then
   value=0d0;return
  endif
  do sweep=1,60
   if(max(abs(r(1,2)),abs(r(1,3)),abs(r(2,3)))<=4d0*epsilon(1d0)*scale)exit
   do q=2,3
   do p=1,q-1
    apq=r(p,q)
    if(apq==0d0)cycle
    app=r(p,p);aqq=r(q,q)
    tau=(aqq-app)/(2d0*apq)
    rotation=sign(1d0,tau)/(abs(tau)+sqrt(1d0+tau*tau))
    co=1d0/sqrt(1d0+rotation*rotation);si=rotation*co
    do i=1,3
     if(i/=p.and.i/=q)then
      x=r(i,p);y=r(i,q)
      r(i,p)=co*x-si*y;r(p,i)=r(i,p)
      r(i,q)=si*x+co*y;r(q,i)=r(i,q)
     endif
    enddo
    r(p,p)=app-rotation*apq;r(q,q)=aqq+rotation*apq;r(p,q)=0d0;r(q,p)=0d0
   enddo
   enddo
  enddo
  value=min(r(1,1),r(2,2),r(3,3))
 end function
 ! Call after tensor_ld_input and before tensor_ld_prepare. Arrays are (ncp,nm).
 ! Status: 0 OK, 1 out of range (cp_validate), 4 nonfinite, 5 plus matrix not positive definite.
 subroutine tensor_cp_input(t,ncp,a,b,omega,gamma,status)
  type(s_tensor_ld),intent(inout)::t
  integer,intent(in)::ncp
  real(8),intent(in)::a(ncp,t%nm),b(ncp,t%nm),omega(ncp,t%nm),gamma(ncp,t%nm)
  integer,intent(out)::status
  real(8)::c0,pi,shift,lower,value
  integer::m,q,d,ios
  logical::active
  status=1
  if(ncp<1.or.t%nm<1.or..not.allocated(t%plus))return
  status=2
  allocate(t%cp_a(ncp,t%nm),t%cp_b(ncp,t%nm),t%cp_omega(ncp,t%nm),t%cp_gamma(ncp,t%nm), &
   t%cp_alpha(ncp,t%nm),t%cp_c2(ncp,t%nm),t%cp_d(ncp,t%nm),t%cp_c3(ncp,t%nm),stat=ios)
  if(ios/=0)return
  pi=acos(-1d0)
  t%cp_a=0d0;t%cp_b=0d0;t%cp_omega=0d0;t%cp_gamma=0d0
  t%cp_alpha=0d0;t%cp_c2=0d0;t%cp_d=0d0;t%cp_c3=0d0
  do m=1,t%nm
   do q=1,ncp
    status=4
    if(.not.ieee_is_finite(a(q,m)).or..not.ieee_is_finite(b(q,m)))return
    if(.not.ieee_is_finite(omega(q,m)).or..not.ieee_is_finite(gamma(q,m)))return
    if(cp_padding(a(q,m),b(q,m),omega(q,m),gamma(q,m)))cycle
    call cp_validate(1,a(q:q,m),b(q:q,m),omega(q:q,m),gamma(q:q,m),1d0,status)
    if(status/=0)return
    t%cp_a(q,m)=a(q,m);t%cp_b(q,m)=b(q,m);t%cp_omega(q,m)=omega(q,m);t%cp_gamma(q,m)=gamma(q,m)
    c0=1d0+gamma(q,m)*t%dt/2d0+(omega(q,m)*t%dt)**2/4d0
    t%cp_alpha(q,m)=(1d0-gamma(q,m)*t%dt/2d0-(omega(q,m)*t%dt)**2/4d0)/c0
    t%cp_c2(q,m)=a(q,m)*t%dt/(8d0*pi*c0);t%cp_d(q,m)=b(q,m)/(4d0*pi*c0)
    t%cp_c3(q,m)=omega(q,m)**2*t%dt/c0
    status=4
    if(.not.ieee_is_finite(t%cp_alpha(q,m)).or..not.ieee_is_finite(t%cp_c2(q,m)))return
    if(.not.ieee_is_finite(t%cp_d(q,m)).or..not.ieee_is_finite(t%cp_c3(q,m)))return
   enddo
  enddo
  do m=1,t%nm
   active=.false.
   do q=1,ncp
    if(.not.cp_padding(a(q,m),b(q,m),omega(q,m),gamma(q,m)))active=.true.
   enddo
   if(.not.active)cycle
   shift=cp_plus_shift(ncp,a(:,m),b(:,m),omega(:,m),gamma(:,m),t%dt,.false.)
   lower=cp_plus_shift(ncp,a(:,m),b(:,m),omega(:,m),gamma(:,m),t%dt,.true.)
   status=4
   if(.not.ieee_is_finite(shift).or..not.ieee_is_finite(lower))return
   do d=1,3
    t%plus(d,d,m)=t%plus(d,d,m)+shift;t%minus(d,d,m)=t%minus(d,d,m)+lower
   enddo
   value=symmetric_min_eigenvalue(t%plus(:,:,m))
   status=5
   if(.not.ieee_is_finite(value).or.value<=0d0)return
  enddo
  t%ncp=ncp;status=0
 end subroutine
end module

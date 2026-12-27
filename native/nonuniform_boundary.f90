! Vacuum split-field PML at physical Yee positions; owned by one grid call.
module salmonpy_nonuniform_boundary
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use salmonpy_nonuniform_parallel,only:s_grid_parallel,parallel_owned
 implicit none
 private
 public::s_grid_pml,pml_prepare,pml_contains,pml_halo
 public::s_pml_ledger,ledger_prepare,ledger_begin,ledger_electric,ledger_magnetic
 type s_grid_pml
  type(s_grid_parallel)::parallel
  real(8)::thickness(2,3)=0d0,order=4d0,reflection=1d-7,lower(3)=0d0,upper(3)=0d0
  logical::wall(3)=.false.,active=.false.
  real(8),allocatable::factor(:,:,:),decay(:,:,:),rate(:,:,:)
  real(8)::stats(3)=0d0
 end type
 type s_pml_ledger
  real(8)::work=0d0
  real(8),allocatable::electric(:,:,:,:),magnetic(:,:,:,:),previous(:,:,:,:)
 end type
contains
 subroutine pml_prepare(p,dims,coord,h,dual,dt,speed,status,global_domain)
  type(s_grid_pml),intent(inout)::p
  integer,intent(in)::dims(3)
  real(8),intent(in)::coord(:,:),h(0:,:),dt,speed
  real(8),intent(inout)::dual(0:,:)
  integer,intent(out)::status
  real(8),optional,intent(in)::global_domain(2,3)
  integer::d,i,part,side,ios,maximum
  real(8)::length,position,penetration,rate,delta,den
  status=1
  if(.not.ieee_is_finite(p%order).or..not.ieee_is_finite(p%reflection))return
  if(p%order<0d0.or.p%reflection<=0d0.or.p%reflection>=1d0)return
  do d=1,3
   do side=1,2
    if(.not.ieee_is_finite(p%thickness(side,d)))return
    if(p%thickness(side,d)<0d0)return
   enddo
   p%lower(d)=coord(1,d);p%upper(d)=coord(dims(d)+1,d)
   if(present(global_domain))then
    p%lower(d)=global_domain(1,d);p%upper(d)=global_domain(2,d)
   endif
   length=p%upper(d)-p%lower(d)
   if(p%thickness(1,d)+p%thickness(2,d)>=length)return
   p%wall(d)=p%thickness(1,d)>0d0.or.p%thickness(2,d)>0d0
   if(p%wall(d).and..not.present(global_domain))dual(1,d)=.5d0*h(1,d)
  enddo
  p%active=any(p%wall);p%stats=0d0
  maximum=maxval(dims)
  allocate(p%factor(0:maximum+1,3,2),p%decay(0:maximum+1,3,2),p%rate(0:maximum+1,3,2),stat=ios)
  status=2
  if(ios/=0)return
  p%factor=1d0;p%decay=1d0;p%rate=0d0;status=1
  do d=1,3
   if(p%wall(d))p%stats(3)=p%stats(3)+1d0
   do part=1,2
   do i=1,dims(d)
    position=coord(i,d)
    if(part==2)position=position+.5d0*h(i,d)
    rate=0d0
    do side=1,2
     length=p%thickness(side,d)
     if(length==0d0)cycle
     if(side==1)then
      penetration=max(0d0,(p%lower(d)+length-position)/length)
     else
      penetration=max(0d0,(position-p%upper(d)+length)/length)
     endif
     if(penetration>0d0)rate=rate-(p%order+1d0)*speed*log(p%reflection)/(2d0*length)*penetration**p%order
    enddo
    if(.not.ieee_is_finite(rate))return
    delta=.5d0*dt*rate;den=1d0+delta
    if(.not.ieee_is_finite(den))return
    p%rate(i,d,part)=rate
    p%factor(i,d,part)=1d0/den;p%decay(i,d,part)=(1d0-delta)/den
    p%stats(1)=max(p%stats(1),dt*rate)
   enddo
   enddo
  enddo
  status=0
 end subroutine
 subroutine ledger_prepare(l,dims,status)
  type(s_pml_ledger),intent(out)::l
  integer,intent(in)::dims(3)
  integer,intent(out)::status
  integer::ios
  allocate(l%electric(3,dims(1),dims(2),dims(3)),l%magnetic(3,dims(1),dims(2),dims(3)), &
   l%previous(3,dims(1),dims(2),dims(3)),stat=ios)
  status=2
  if(ios/=0)return
  l%electric=0d0;l%magnetic=0d0;l%previous=0d0;l%work=0d0;status=0
 end subroutine
 subroutine ledger_begin(p,l,dims,f)
  type(s_grid_pml),intent(in)::p
  type(s_pml_ledger),intent(inout)::l
  integer,intent(in)::dims(3)
  real(8),intent(in)::f(0:,0:,0:,:)
  integer,parameter::direction(6)=[2,3,3,1,1,2]
  integer::i,j,k,q,d,t(3),a
  l%electric=0d0;l%magnetic=0d0
  do k=1,dims(3)
  do j=1,dims(2)
  do i=1,dims(1)
   t=[i,j,k]
   do q=1,6
    d=(q+1)/2;a=direction(q)
    l%electric(d,i,j,k)=l%electric(d,i,j,k)+.5d0*p%rate(t(a),a,1)*f(i,j,k,q)
    l%magnetic(d,i,j,k)=l%magnetic(d,i,j,k)+.5d0*p%rate(t(a),a,2)*f(i,j,k,q+6)
   enddo
  enddo
  enddo
  enddo
 end subroutine
 subroutine ledger_electric(p,l,dims,f,old,h,dual,dt,status)
  type(s_grid_pml),intent(in)::p
  type(s_pml_ledger),intent(inout)::l
  integer,intent(in)::dims(3)
  real(8),intent(in)::f(0:,0:,0:,:),old(:,:,:,:),h(0:,:),dual(0:,:),dt
  integer,intent(out)::status
  integer,parameter::direction(6)=[2,3,3,1,1,2]
  integer::i,j,k,q,d,t(3),a
  real(8)::volume,emid
  do k=1,dims(3)
  do j=1,dims(2)
  do i=1,dims(1)
   t=[i,j,k]
   do q=1,6
    d=(q+1)/2;a=direction(q)
    l%electric(d,i,j,k)=l%electric(d,i,j,k)+.5d0*p%rate(t(a),a,1)*f(i,j,k,q)
   enddo
   do d=1,3
    volume=h(t(d),d)
    do a=1,3
     if(a/=d)volume=volume*dual(t(a),a)
    enddo
    emid=.5d0*(old(d,i,j,k)+f(i,j,k,2*d-1)+f(i,j,k,2*d))
    if(parallel_owned(p%parallel,t))l%work=l%work+dt*volume*emid*l%electric(d,i,j,k)/(4d0*acos(-1d0))
   enddo
  enddo
  enddo
  enddo
  status=4
  if(.not.ieee_is_finite(l%work))return
  status=0
 end subroutine
 subroutine ledger_magnetic(p,l,dims,f,old,h,dual,dt,status)
  type(s_grid_pml),intent(in)::p
  type(s_pml_ledger),intent(inout)::l
  integer,intent(in)::dims(3)
  real(8),intent(in)::f(0:,0:,0:,:),old(0:,0:,0:,:),h(0:,:),dual(0:,:),dt
  integer,intent(out)::status
  integer,parameter::direction(6)=[2,3,3,1,1,2]
  integer::i,j,k,q,d,t(3),a
  real(8)::volume
  do k=1,dims(3)
  do j=1,dims(2)
  do i=1,dims(1)
   t=[i,j,k]
   do q=1,6
    d=(q+1)/2;a=direction(q)
    l%magnetic(d,i,j,k)=l%magnetic(d,i,j,k)+.5d0*p%rate(t(a),a,2)*f(i,j,k,q+6)
   enddo
   do d=1,3
    volume=dual(t(d),d)
    do a=1,3
     if(a/=d)volume=volume*h(t(a),a)
    enddo
    if(parallel_owned(p%parallel,t))l%work=l%work+dt*volume*old(i,j,k,d)*(l%previous(d,i,j,k)+l%magnetic(d,i,j,k))/(8d0*acos(-1d0))
   enddo
  enddo
  enddo
  enddo
  l%previous=l%magnetic;status=4
  if(.not.ieee_is_finite(l%work))return
  status=0
 end subroutine
 logical function pml_contains(p,position) result(inside)
  type(s_grid_pml),intent(in)::p
  real(8),intent(in)::position(3)
  integer::d
  inside=.false.
  do d=1,3
   if(.not.p%wall(d))cycle
   if(position(d)<=p%lower(d)+p%thickness(1,d).or. &
      position(d)>=p%upper(d)-p%thickness(2,d))inside=.true.
  enddo
 end function
 subroutine pml_halo(p,dims,a)
  type(s_grid_pml),intent(in)::p
  integer,intent(in)::dims(3)
  real(8),intent(inout)::a(0:,0:,0:,:)
  integer::d,q,component
  if(size(a,4)/=12)return
  do d=1,3
   if(.not.p%wall(d))cycle
   do q=1,12
    if(q<=6)then
     component=(q+1)/2
     if(component/=d)then
      call plane(d,1,q,1,0d0);call plane(d,0,q,2,-1d0)
      call plane(d,dims(d)+1,q,dims(d),0d0)
     else
      call plane(d,0,q,1,1d0);call plane(d,dims(d)+1,q,dims(d),1d0)
     endif
    else
     component=(q-5)/2
     if(component==d)then
      call plane(d,1,q,1,0d0);call plane(d,0,q,2,-1d0)
      call plane(d,dims(d)+1,q,dims(d),0d0)
     else
      call plane(d,0,q,1,1d0);call plane(d,dims(d)+1,q,dims(d),1d0)
     endif
    endif
   enddo
  enddo
 contains
  subroutine plane(axis,destination,q,source,scale)
   integer,intent(in)::axis,destination,q,source
   real(8),intent(in)::scale
   select case(axis)
   case(1)
    a(destination,:,:,q)=scale*a(source,:,:,q)
   case(2)
    a(:,destination,:,q)=scale*a(:,source,:,q)
   case(3)
    a(:,:,destination,q)=scale*a(:,:,source,q)
   end select
  end subroutine
 end subroutine
end module

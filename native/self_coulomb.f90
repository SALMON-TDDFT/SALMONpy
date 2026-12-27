! Open-boundary vacuum self Coulomb field for compact polarization changes.
! Gaussian atomic units. Reference direct convolution; not a production MPI solver.
module salmonpy_self_coulomb
 use iso_fortran_env,only:real64
 implicit none
 private
 public::self_coulomb_plan,polarization_step,initialize_self_coulomb,polarization_self_step
 public::molecular_driving_field,coarsen_polarization,polarization_coupling_energy
 type self_coulomb_plan
  private
  integer::n(3)=0
  real(real64)::h(3)=0d0
  real(real64),allocatable,public::kernel(:,:,:)
  real(real64),public::kernel_equation_error=0d0
 end type
 type polarization_step
  real(real64),allocatable::charge(:,:,:,:),potential(:,:,:,:),field(:,:,:,:,:),current(:,:,:,:)
  real(real64)::time_step=0d0,cell_volume=0d0
  real(real64)::continuity_error=0d0,gauss_error=0d0,work=0d0,energy_change=0d0,work_error=0d0
 end type
contains
 subroutine quadrature(n,x,w)
  integer,intent(in)::n
  real(real64),intent(out)::x(n),w(n)
  real(real64)::z,old,p1,p2,p3,dp,pi
  integer::i,j,it
  pi=acos(-1d0)
  do i=1,(n+1)/2
   z=cos(pi*(i-.25d0)/(n+.5d0))
   do it=1,100
    p1=1d0;p2=0d0
    do j=1,n
     p3=p2;p2=p1;p1=((2*j-1)*z*p2-(j-1)*p3)/j
    enddo
    dp=n*(z*p1-p2)/(z*z-1d0);old=z;z=old-p1/dp
    if(abs(z-old)<4d0*epsilon(z))exit
   enddo
   x(i)=.5d0*(1d0-z);x(n+1-i)=.5d0*(1d0+z)
   w(i)=1d0/((1d0-z*z)*dp*dp);w(n+1-i)=w(i)
  enddo
 end subroutine

 subroutine initialize_self_coulomb(plan,n,h,order,status)
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  type(self_coulomb_plan),intent(inout)::plan
  integer,intent(in)::n(3),order
  real(real64),intent(in)::h(3)
  integer,intent(out)::status
  type(self_coulomb_plan)::candidate
  real(real64),allocatable::x(:),w(:)
  real(real64)::pi,u,v,kx,ky,a,gamma,f,weight,residual
  integer::i,j,k,q,r,triangle,ios,d
  status=1
  if(any(n<2).or.order<8.or.order>256)return
  do d=1,3
   if(.not.ieee_is_finite(h(d)))return
   if(h(d)<=0d0)return
  enddo
  allocate(x(order),w(order),candidate%kernel(0:n(1)+1,0:n(2)+1,0:n(3)+1),stat=ios)
  status=2
  if(ios/=0)return
  status=3
  call quadrature(order,x,w);pi=acos(-1d0)
  candidate%kernel=0d0
  ! Infinite-lattice inverse of -D G. Integrate kz analytically.
  ! Split the kx/ky square into two triangles with Jacobian u:
  ! kx=pi*u, ky=pi*u*v (and exchanged). This removes the integrable
  ! corner singularity without periodic images or a zero-mode convention.
  do q=1,order
  do r=1,order
   u=x(q);v=x(r);weight=w(q)*w(r)*u
   do triangle=1,2
    kx=pi*u;ky=pi*u*v
    if(triangle==2)then
     kx=pi*u*v;ky=pi*u
    endif
    a=4d0*(sin(.5d0*kx)**2/h(1)**2+sin(.5d0*ky)**2/h(2)**2)
    gamma=2d0*asinh(.5d0*h(3)*sqrt(a))
    f=weight/sqrt(a*(a+4d0/h(3)**2))
    do k=0,n(3)+1
    do j=0,n(2)+1
    do i=0,n(1)+1
     candidate%kernel(i,j,k)=candidate%kernel(i,j,k)+ &
      f*cos(i*kx)*cos(j*ky)*exp(-k*gamma)
    enddo
    enddo
    enddo
   enddo
  enddo
  enddo
  do k=0,n(3)+1
  do j=0,n(2)+1
  do i=0,n(1)+1
   if(.not.ieee_is_finite(candidate%kernel(i,j,k)))return
  enddo
  enddo
  enddo
  ! Dimensionless residual of (-D G)K=delta over all available interior
  ! offsets. Report insufficient quadrature; do not silently stop a valid run.
  candidate%kernel_equation_error=0d0
  do k=0,n(3)
  do j=0,n(2)
  do i=0,n(1)
   residual=(2d0*candidate%kernel(i,j,k)-candidate%kernel(abs(i-1),j,k) &
    -candidate%kernel(i+1,j,k))/h(1)**2 &
    +(2d0*candidate%kernel(i,j,k)-candidate%kernel(i,abs(j-1),k) &
    -candidate%kernel(i,j+1,k))/h(2)**2 &
    +(2d0*candidate%kernel(i,j,k)-candidate%kernel(i,j,abs(k-1)) &
    -candidate%kernel(i,j,k+1))/h(3)**2
   if(i==0.and.j==0.and.k==0)residual=residual-1d0
   if(.not.ieee_is_finite(residual))return
   candidate%kernel_equation_error=max(candidate%kernel_equation_error,abs(residual))
  enddo
  enddo
  enddo
  candidate%n=n;candidate%h=h
  call move_alloc(candidate%kernel,plan%kernel);plan%n=n;plan%h=h
  plan%kernel_equation_error=candidate%kernel_equation_error;status=0
 end subroutine

 ! Nested aligned grids only. Fine values are face-area averaged normal
 ! polarization densities, not point samples. Charge is volume-averaged from
 ! the fine divergence independently, so callers can audit the commuting map.
 subroutine coarsen_polarization(fine,ratio,h,coarse,charge,status)
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  real(real64),intent(in)::fine(:,0:,0:,0:),h(3)
  integer,intent(in)::ratio(3)
  real(real64),allocatable,intent(inout)::coarse(:,:,:,:),charge(:,:,:)
  integer,intent(out)::status
  real(real64),allocatable::p(:,:,:,:),rho(:,:,:)
  real(real64)::v,volume_count,face_count(3),hc
  integer::n(3),nc(3),i,j,k,a,b,c,d,ios
  status=1
  n=[size(fine,2),size(fine,3),size(fine,4)]-1
  if(size(fine,1)/=3.or.any(n<1).or.any(ratio<1))return
  if(any(mod(n,ratio)/=0))return
  nc=n/ratio
  if(any(nc<1))return
  do d=1,3
   if(.not.ieee_is_finite(h(d)))return
   if(h(d)<=0d0)return
   hc=h(d)*ratio(d)
   if(.not.ieee_is_finite(hc))return
  enddo
  do k=0,n(3)
  do j=0,n(2)
  do i=0,n(1)
  do d=1,3
   if(.not.ieee_is_finite(fine(d,i,j,k)))return
  enddo
  enddo
  enddo
  enddo
  allocate(p(3,0:nc(1),0:nc(2),0:nc(3)),rho(nc(1),nc(2),nc(3)),stat=ios)
  status=2
  if(ios/=0)return
  status=3;p=0d0;rho=0d0
  face_count=[real(ratio(2),real64)*ratio(3),real(ratio(1),real64)*ratio(3), &
   real(ratio(1),real64)*ratio(2)]
  volume_count=real(ratio(1),real64)*ratio(2)*ratio(3)
  ! Divide before summing to avoid gratuitous overflow of constant fluxes.
  do k=1,nc(3)
  do j=1,nc(2)
  do i=0,nc(1)
   do c=(k-1)*ratio(3)+1,k*ratio(3)
   do b=(j-1)*ratio(2)+1,j*ratio(2)
    p(1,i,j,k)=p(1,i,j,k)+fine(1,i*ratio(1),b,c)/face_count(1)
   enddo
   enddo
  enddo
  enddo
  enddo
  do k=1,nc(3)
  do j=0,nc(2)
  do i=1,nc(1)
   do c=(k-1)*ratio(3)+1,k*ratio(3)
   do a=(i-1)*ratio(1)+1,i*ratio(1)
    p(2,i,j,k)=p(2,i,j,k)+fine(2,a,j*ratio(2),c)/face_count(2)
   enddo
   enddo
  enddo
  enddo
  enddo
  do k=0,nc(3)
  do j=1,nc(2)
  do i=1,nc(1)
   do b=(j-1)*ratio(2)+1,j*ratio(2)
   do a=(i-1)*ratio(1)+1,i*ratio(1)
    p(3,i,j,k)=p(3,i,j,k)+fine(3,a,b,k*ratio(3))/face_count(3)
   enddo
   enddo
  enddo
  enddo
  enddo
  do k=1,nc(3)
  do j=1,nc(2)
  do i=1,nc(1)
   do c=(k-1)*ratio(3)+1,k*ratio(3)
   do b=(j-1)*ratio(2)+1,j*ratio(2)
   do a=(i-1)*ratio(1)+1,i*ratio(1)
    v=-(fine(1,a,b,c)-fine(1,a-1,b,c))/h(1) &
      -(fine(2,a,b,c)-fine(2,a,b-1,c))/h(2) &
      -(fine(3,a,b,c)-fine(3,a,b,c-1))/h(3)
    rho(i,j,k)=rho(i,j,k)+v/volume_count
   enddo
   enddo
   enddo
   if(.not.ieee_is_finite(rho(i,j,k)))return
  enddo
  enddo
  enddo
  do k=0,nc(3)
  do j=0,nc(2)
  do i=0,nc(1)
  do d=1,3
   if(.not.ieee_is_finite(p(d,i,j,k)))return
  enddo
  enddo
  enddo
  enddo
  call move_alloc(p,coarse);call move_alloc(rho,charge)
  status=0
 end subroutine

 ! The matter Hartree term is retained. The field-side duplicate longitudinal
 ! self energy is subtracted once from the coupling functional. Varying the
 ! polarization at fixed total field gives -Vcell*(E_total-E_self).
 subroutine polarization_coupling_energy(plan,polarization,total,energy,drive,status)
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  type(self_coulomb_plan),intent(in)::plan
  real(real64),intent(in)::polarization(:,0:,0:,0:),total(:,0:,0:,0:)
  real(real64),intent(inout)::energy,drive(:,0:,0:,0:)
  integer,intent(out)::status
  type(polarization_step)::s
  real(real64),allocatable::zero(:,:,:,:),candidate(:,:,:,:)
  real(real64)::value
  integer::n(3),i,j,k,d,ios
  status=1
  if(.not.allocated(plan%kernel))return
  n=plan%n
  if(any(shape(polarization)/=[3,n+1]).or.any(shape(total)/=[3,n+1]))return
  if(any(shape(drive)/=[3,n+1]))return
  do k=0,n(3)
  do j=0,n(2)
  do i=0,n(1)
  do d=1,3
   if(.not.ieee_is_finite(total(d,i,j,k)))return
  enddo
  enddo
  enddo
  enddo
  allocate(zero(3,0:n(1),0:n(2),0:n(3)),candidate(3,0:n(1),0:n(2),0:n(3)),stat=ios)
  status=2
  if(ios/=0)return
  zero=0d0
  call polarization_self_step(plan,zero,polarization,1d0,s,status)
  if(status/=0)return
  status=3
  candidate=total-s%field(2,:,:,:,:)
  value=-s%cell_volume*sum(polarization*total)-s%energy_change
  if(.not.ieee_is_finite(value))return
  do k=0,n(3)
  do j=0,n(2)
  do i=0,n(1)
  do d=1,3
   if(.not.ieee_is_finite(candidate(d,i,j,k)))return
  enddo
  enddo
  enddo
  enddo
  drive=candidate;energy=value;status=0
 end subroutine

 subroutine potential_from_charge(plan,rho,phi)
  type(self_coulomb_plan),intent(in)::plan
  real(real64),intent(in)::rho(:,:,:)
  real(real64),intent(out)::phi(0:,0:,0:)
  integer::i,j,k,a,b,c
  real(real64)::total
  do k=0,plan%n(3)+1
  do j=0,plan%n(2)+1
  do i=0,plan%n(1)+1
   total=0d0
   do c=1,plan%n(3)
   do b=1,plan%n(2)
   do a=1,plan%n(1)
    total=total+rho(a,b,c)*plan%kernel(abs(i-a),abs(j-b),abs(k-c))
   enddo
   enddo
   enddo
   phi(i,j,k)=4d0*acos(-1d0)*total
  enddo
  enddo
  enddo
 end subroutine

 subroutine polarization_self_step(plan,p0,p1,dt,result,status)
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  type(self_coulomb_plan),intent(in)::plan
  real(real64),intent(in)::p0(:,0:,0:,0:),p1(:,0:,0:,0:),dt
  type(polarization_step),intent(inout)::result
  integer,intent(out)::status
  type(polarization_step)::s
  integer::n(3),i,j,k,d,t,ios
  real(real64)::h(3),rho0,rho1,divj,dive,avg,vol,u0,u1
  status=1
  if(.not.allocated(plan%kernel))return
  n=plan%n;h=plan%h
  if(any(shape(p0)/=[3,n+1]).or.any(shape(p1)/=[3,n+1]))return
  if(.not.ieee_is_finite(dt))return
  if(dt<=0d0)return
  do k=0,n(3)
  do j=0,n(2)
  do i=0,n(1)
  do d=1,3
   if(.not.ieee_is_finite(p0(d,i,j,k)).or..not.ieee_is_finite(p1(d,i,j,k)))return
  enddo
  enddo
  enddo
  enddo
  ! Normal polarization must vanish on the source box boundary. Then there
  ! is no boundary current work; potentials themselves have open boundaries.
  if(any(abs(p0(1,0,:,:))>0d0).or.any(abs(p1(1,0,:,:))>0d0))return
  if(any(abs(p0(1,n(1),:,:))>0d0).or.any(abs(p1(1,n(1),:,:))>0d0))return
  if(any(abs(p0(2,:,0,:))>0d0).or.any(abs(p1(2,:,0,:))>0d0))return
  if(any(abs(p0(2,:,n(2),:))>0d0).or.any(abs(p1(2,:,n(2),:))>0d0))return
  if(any(abs(p0(3,:,:,0))>0d0).or.any(abs(p1(3,:,:,0))>0d0))return
  if(any(abs(p0(3,:,:,n(3)))>0d0).or.any(abs(p1(3,:,:,n(3)))>0d0))return
  allocate(s%charge(2,n(1),n(2),n(3)),s%potential(2,0:n(1)+1,0:n(2)+1,0:n(3)+1), &
   s%field(2,3,0:n(1),0:n(2),0:n(3)),s%current(3,0:n(1),0:n(2),0:n(3)),stat=ios)
  status=2
  if(ios/=0)return
  status=3
  s%field=0d0;s%current=(p1-p0)/dt
  do k=1,n(3)
  do j=1,n(2)
  do i=1,n(1)
   rho0=-(p0(1,i,j,k)-p0(1,i-1,j,k))/h(1) &
        -(p0(2,i,j,k)-p0(2,i,j-1,k))/h(2)-(p0(3,i,j,k)-p0(3,i,j,k-1))/h(3)
   rho1=-(p1(1,i,j,k)-p1(1,i-1,j,k))/h(1) &
        -(p1(2,i,j,k)-p1(2,i,j-1,k))/h(2)-(p1(3,i,j,k)-p1(3,i,j,k-1))/h(3)
   s%charge(:,i,j,k)=[rho0,rho1]
   divj=(s%current(1,i,j,k)-s%current(1,i-1,j,k))/h(1) &
       +(s%current(2,i,j,k)-s%current(2,i,j-1,k))/h(2) &
       +(s%current(3,i,j,k)-s%current(3,i,j,k-1))/h(3)
   s%continuity_error=max(s%continuity_error,abs((rho1-rho0)/dt+divj))
  enddo
  enddo
  enddo
  do t=1,2
   call potential_from_charge(plan,s%charge(t,:,:,:),s%potential(t,:,:,:))
   do k=1,n(3)
   do j=1,n(2)
   do i=0,n(1)
    s%field(t,1,i,j,k)=-(s%potential(t,i+1,j,k)-s%potential(t,i,j,k))/h(1)
   enddo
   enddo
   enddo
   do k=1,n(3)
   do j=0,n(2)
   do i=1,n(1)
    s%field(t,2,i,j,k)=-(s%potential(t,i,j+1,k)-s%potential(t,i,j,k))/h(2)
   enddo
   enddo
   enddo
   do k=0,n(3)
   do j=1,n(2)
   do i=1,n(1)
    s%field(t,3,i,j,k)=-(s%potential(t,i,j,k+1)-s%potential(t,i,j,k))/h(3)
   enddo
   enddo
   enddo
   do k=1,n(3)
   do j=1,n(2)
   do i=1,n(1)
    dive=(s%field(t,1,i,j,k)-s%field(t,1,i-1,j,k))/h(1) &
        +(s%field(t,2,i,j,k)-s%field(t,2,i,j-1,k))/h(2) &
        +(s%field(t,3,i,j,k)-s%field(t,3,i,j,k-1))/h(3)
    s%gauss_error=max(s%gauss_error,abs(dive-4d0*acos(-1d0)*s%charge(t,i,j,k)))
   enddo
   enddo
   enddo
  enddo
  vol=product(h)
  do k=0,n(3)
  do j=0,n(2)
  do i=0,n(1)
  do d=1,3
   avg=.5d0*(s%field(1,d,i,j,k)+s%field(2,d,i,j,k))
   s%work=s%work+dt*vol*s%current(d,i,j,k)*avg
   if(.not.ieee_is_finite(s%current(d,i,j,k)))return
   do t=1,2
    if(.not.ieee_is_finite(s%field(t,d,i,j,k)))return
   enddo
  enddo
  enddo
  enddo
  enddo
  u0=.5d0*vol*sum(s%charge(1,:,:,:)*s%potential(1,1:n(1),1:n(2),1:n(3)))
  u1=.5d0*vol*sum(s%charge(2,:,:,:)*s%potential(2,1:n(1),1:n(2),1:n(3)))
  s%energy_change=u1-u0;s%work_error=s%energy_change+s%work
  if(.not.ieee_is_finite(s%work_error))return
  do t=1,2
   do k=0,n(3)+1
   do j=0,n(2)+1
   do i=0,n(1)+1
    if(.not.ieee_is_finite(s%potential(t,i,j,k)))return
   enddo
   enddo
   enddo
   do k=1,n(3)
   do j=1,n(2)
   do i=1,n(1)
    if(.not.ieee_is_finite(s%charge(t,i,j,k)))return
   enddo
   enddo
   enddo
  enddo
  if(.not.ieee_is_finite(s%continuity_error).or..not.ieee_is_finite(s%gauss_error))return
  if(.not.ieee_is_finite(s%work).or..not.ieee_is_finite(s%energy_change))return
  ! Transfer only after success. Separate calls and plans share no mutable state.
  call move_alloc(s%charge,result%charge);call move_alloc(s%potential,result%potential)
  call move_alloc(s%field,result%field);call move_alloc(s%current,result%current)
  result%time_step=dt;result%cell_volume=vol
  result%continuity_error=s%continuity_error;result%gauss_error=s%gauss_error
  result%work=s%work;result%energy_change=s%energy_change;result%work_error=s%work_error
  status=0
 end subroutine
! Keep the full Maxwell field and injected current intact. Only the field
 ! supplied to the molecule is corrected. No extra charge/current is emitted.
 subroutine molecular_driving_field(step,total,drive,work_total,work_drive,work_residual,status)
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  type(polarization_step),intent(in)::step
  real(real64),intent(in)::total(:,:,0:,0:,0:)
  real(real64),intent(inout)::drive(:,:,0:,0:,0:),work_total,work_drive,work_residual
  integer,intent(out)::status
  real(real64),allocatable::candidate(:,:,:,:,:)
  real(real64)::wt,wd,residual,jvalue,factor,et,ed
  integer::n(3),i,j,k,d,t,ios
  status=1
  if(.not.allocated(step%field).or..not.allocated(step%current))return
  if(any(shape(total)/=shape(step%field)).or.any(shape(drive)/=shape(total)))return
  if(size(total,1)/=2.or.size(total,2)/=3)return
  n=shape(total(1,1,:,:,:))-1
  if(any(shape(step%current)/=[3,n+1]))return
  if(.not.ieee_is_finite(step%time_step).or..not.ieee_is_finite(step%cell_volume))return
  if(step%time_step<=0d0.or.step%cell_volume<=0d0)return
  if(.not.ieee_is_finite(step%energy_change))return
  do k=0,n(3)
  do j=0,n(2)
  do i=0,n(1)
  do d=1,3
   if(.not.ieee_is_finite(step%current(d,i,j,k)))return
   do t=1,2
    if(.not.ieee_is_finite(total(t,d,i,j,k)))return
    if(.not.ieee_is_finite(step%field(t,d,i,j,k)))return
   enddo
  enddo
  enddo
  enddo
  enddo
  allocate(candidate(2,3,0:n(1),0:n(2),0:n(3)),stat=ios)
  status=2
  if(ios/=0)return
  status=3;wt=0d0;wd=0d0
  factor=step%time_step*step%cell_volume
  do k=0,n(3)
  do j=0,n(2)
  do i=0,n(1)
  do d=1,3
   do t=1,2
    candidate(t,d,i,j,k)=total(t,d,i,j,k)-step%field(t,d,i,j,k)
    if(.not.ieee_is_finite(candidate(t,d,i,j,k)))return
   enddo
   jvalue=step%current(d,i,j,k)
   et=.5d0*total(1,d,i,j,k)+.5d0*total(2,d,i,j,k)
   ed=.5d0*candidate(1,d,i,j,k)+.5d0*candidate(2,d,i,j,k)
   wt=wt+factor*jvalue*et;wd=wd+factor*jvalue*ed
  enddo
  enddo
  enddo
  enddo
  residual=wd-wt-step%energy_change
  if(.not.ieee_is_finite(wt).or..not.ieee_is_finite(wd).or..not.ieee_is_finite(residual))return
  drive=candidate;work_total=wt;work_drive=wd;work_residual=residual;status=0
 end subroutine
end module

! Compatible charge-cloud / dual-face transfer on translated Cartesian grids.
! Cell charge uses coarse linear hats at fine cell centers. Face polarization
! uses overlaps of the dual intervals between neighboring charge centers.
! Their incidence relation preserves charge/curl; column sums preserve dipoles
! and constants. Matching grids give the identity, without a special branch.
! Input DOFs are normal face-average densities; return uses the volume adjoint.
module salmonpy_polarization_transfer
 use iso_fortran_env,only:real64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 private
 public::polarization_transfer_plan,initialize_polarization_transfer
 public::transfer_polarization,pullback_electric_field
 public::transfer_edge_quantity,pullback_edge_field,curl_edge_to_face,curl_face_to_edge
 type transfer_axis
  real(real64),allocatable::cell(:,:),face(:,:)
 end type
 type polarization_transfer_plan
  private
  type(transfer_axis)::axis(3)
  integer::nf(3)=0,nc(3)=0
  real(real64)::hf(3)=0d0,hc(3)=0d0,volume_ratio=0d0
  logical::ready=.false.
 end type
contains
 subroutine initialize_polarization_transfer(plan,nf,hf,origin_f,nc,hc,origin_c,status)
  type(polarization_transfer_plan),intent(inout)::plan
  integer,intent(in)::nf(3),nc(3)
  real(real64),intent(in)::hf(3),hc(3),origin_f(3),origin_c(3)
  integer,intent(out)::status
  type(polarization_transfer_plan)::p
  integer::d,i,j,ios
  real(real64)::offset,extent_f,extent_c,tol,lo,hi,x,vf,vc,halo
  status=1
  if(any(nf<1).or.any(nc<1))return
  do d=1,3
   if(.not.ieee_is_finite(hf(d)).or..not.ieee_is_finite(hc(d)))return
   if(.not.ieee_is_finite(origin_f(d)).or..not.ieee_is_finite(origin_c(d)))return
   if(hf(d)<=0d0.or.hc(d)<=0d0)return
   offset=origin_f(d)-origin_c(d)
   extent_f=offset+nf(d)*hf(d);extent_c=nc(d)*hc(d)
   if(.not.ieee_is_finite(offset).or..not.ieee_is_finite(extent_f))return
   if(.not.ieee_is_finite(extent_c))return
   tol=32d0*epsilon(1d0)*max(abs(offset),abs(extent_f),extent_c,hf(d),hc(d))
   ! Fine charge centers must lie between the outer coarse charge centers.
   ! This also keeps nonzero fine interior faces off coarse boundary faces.
   halo=max(0d0,.5d0*(hc(d)-hf(d)))
   if(offset< halo-tol.or.extent_f>extent_c-halo+tol)then
    status=4;return
   endif
  enddo
  vf=product(hf);vc=product(hc)
  if(.not.ieee_is_finite(vf).or..not.ieee_is_finite(vc))return
  if(vf<=0d0.or.vc<=0d0)return
  p%volume_ratio=vc/vf
  if(.not.ieee_is_finite(p%volume_ratio))return
  status=2
  do d=1,3
   allocate(p%axis(d)%cell(nc(d),nf(d)),p%axis(d)%face(0:nc(d),0:nf(d)),stat=ios)
   if(ios/=0)return
   offset=origin_f(d)-origin_c(d)
   do j=1,nf(d)
    x=offset+(j-.5d0)*hf(d)
    do i=1,nc(d)
     p%axis(d)%cell(i,j)=(hf(d)/hc(d))*max(0d0,1d0-abs(x-(i-.5d0)*hc(d))/hc(d))
     if(.not.ieee_is_finite(p%axis(d)%cell(i,j)))return
    enddo
   enddo
   do j=0,nf(d)
    x=offset+j*hf(d)
    do i=0,nc(d)
     lo=max(x-.5d0*hf(d),(i-.5d0)*hc(d))
     hi=min(x+.5d0*hf(d),(i+.5d0)*hc(d))
     p%axis(d)%face(i,j)=max(0d0,hi-lo)/hc(d)
     if(.not.ieee_is_finite(p%axis(d)%face(i,j)))return
    enddo
   enddo
  enddo
  ! Only commit complete candidates. No shared selector or geometry state.
  do d=1,3
   call move_alloc(p%axis(d)%cell,plan%axis(d)%cell)
   call move_alloc(p%axis(d)%face,plan%axis(d)%face)
  enddo
  plan%nf=nf;plan%nc=nc;plan%hf=hf;plan%hc=hc
  plan%volume_ratio=p%volume_ratio;plan%ready=.true.;status=0
 end subroutine

 logical function finite_faces(f,n) result(ok)
  real(real64),intent(in)::f(:,0:,0:,0:)
  integer,intent(in)::n(3)
  integer::i,j,k,d
  ok=.false.
  if(any(shape(f)/=[3,n+1]))return
  do k=0,n(3)
  do j=0,n(2)
  do i=0,n(1)
  do d=1,3
   if(.not.ieee_is_finite(f(d,i,j,k)))return
  enddo
  enddo
  enddo
  enddo
  ok=.true.
 end function

 ! R, or (Vc/Vf) R^T. Both use exactly the same tensor-product weights.
 subroutine apply_face_map(plan,input,output,transpose,status,edge)
  type(polarization_transfer_plan),intent(in)::plan
  real(real64),intent(in)::input(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::output(:,:,:,:)
  logical,intent(in)::transpose
  logical,intent(in),optional::edge
  logical::edge_mode
  integer,intent(out)::status
  real(real64),allocatable::v(:,:,:,:)
  integer::d,i,j,k,a,b,c,lf(3),lc(3),n(3),ios
  real(real64)::wx,wy,wz,weight
  status=1;edge_mode=.false.
  if(present(edge))edge_mode=edge
  if(.not.plan%ready)return
  n=plan%nf
  if(transpose)n=plan%nc
  if(.not.finite_faces(input,n))return
  n=plan%nc
  if(transpose)n=plan%nf
  allocate(v(3,0:n(1),0:n(2),0:n(3)),stat=ios)
  status=2
  if(ios/=0)return
  status=3;v=0d0
  do d=1,3
   lf=1;lc=1;lf(d)=0;lc(d)=0
   if(edge_mode)then
    lf=0;lc=0;lf(d)=1;lc(d)=1
   endif
   do k=lc(3),plan%nc(3)
   do j=lc(2),plan%nc(2)
   do i=lc(1),plan%nc(1)
    do c=lf(3),plan%nf(3)
     if((d==3).neqv.edge_mode)then
      wz=plan%axis(3)%face(k,c)
     else
      wz=plan%axis(3)%cell(k,c)
     endif
     if(wz==0d0)cycle
     do b=lf(2),plan%nf(2)
      if((d==2).neqv.edge_mode)then
       wy=plan%axis(2)%face(j,b)
      else
       wy=plan%axis(2)%cell(j,b)
      endif
      if(wy==0d0)cycle
      do a=lf(1),plan%nf(1)
       if((d==1).neqv.edge_mode)then
        wx=plan%axis(1)%face(i,a)
       else
        wx=plan%axis(1)%cell(i,a)
       endif
       if(wx==0d0)cycle
       weight=wx*wy*wz
       if(transpose)then
        v(d,a,b,c)=v(d,a,b,c)+plan%volume_ratio*weight*input(d,i,j,k)
       else
        v(d,i,j,k)=v(d,i,j,k)+weight*input(d,a,b,c)
       endif
      enddo
     enddo
    enddo
   enddo
   enddo
   enddo
  enddo
  if(.not.finite_faces(v,n))return
  call move_alloc(v,output);status=0
 end subroutine

 subroutine transfer_polarization(plan,fine,coarse,charge,status)
  type(polarization_transfer_plan),intent(in)::plan
  real(real64),intent(in)::fine(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::coarse(:,:,:,:),charge(:,:,:)
  integer,intent(out)::status
  real(real64),allocatable::p(:,:,:,:),rho(:,:,:),source(:,:,:)
  real(real64)::weight,wy,wz
  integer::n(3),i,j,k,a,b,c,ios
  status=1
  if(.not.plan%ready)return
  n=plan%nf
  if(.not.finite_faces(fine,n))return
  ! Zero extension of the compact source must not create an unrepresented
  ! surface charge: boundary-normal polarization is zero.
  if(any(fine(1,0,1:n(2),1:n(3))/=0d0).or.any(fine(1,n(1),1:n(2),1:n(3))/=0d0))return
  if(any(fine(2,1:n(1),0,1:n(3))/=0d0).or.any(fine(2,1:n(1),n(2),1:n(3))/=0d0))return
  if(any(fine(3,1:n(1),1:n(2),0)/=0d0).or.any(fine(3,1:n(1),1:n(2),n(3))/=0d0))return
  call apply_face_map(plan,fine,p,.false.,status)
  if(status/=0)return
  allocate(source(n(1),n(2),n(3)),rho(plan%nc(1),plan%nc(2),plan%nc(3)),stat=ios)
  status=2
  if(ios/=0)return
  status=3
  do c=1,n(3)
  do b=1,n(2)
  do a=1,n(1)
   source(a,b,c)=-(fine(1,a,b,c)-fine(1,a-1,b,c))/plan%hf(1) &
    -(fine(2,a,b,c)-fine(2,a,b-1,c))/plan%hf(2)-(fine(3,a,b,c)-fine(3,a,b,c-1))/plan%hf(3)
   if(.not.ieee_is_finite(source(a,b,c)))return
  enddo
  enddo
  enddo
  rho=0d0
  do k=1,plan%nc(3)
  do j=1,plan%nc(2)
  do i=1,plan%nc(1)
   do c=1,n(3)
    wz=plan%axis(3)%cell(k,c)
    if(wz==0d0)cycle
    do b=1,n(2)
     wy=plan%axis(2)%cell(j,b)
     if(wy==0d0)cycle
     do a=1,n(1)
      weight=plan%axis(1)%cell(i,a)*wy*wz
      rho(i,j,k)=rho(i,j,k)+weight*source(a,b,c)
     enddo
    enddo
   enddo
   if(.not.ieee_is_finite(rho(i,j,k)))return
  enddo
  enddo
  enddo
  call move_alloc(p,coarse);call move_alloc(rho,charge);status=0
 end subroutine

 subroutine pullback_electric_field(plan,coarse,fine,status)
  type(polarization_transfer_plan),intent(in)::plan
  real(real64),intent(in)::coarse(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::fine(:,:,:,:)
  integer,intent(out)::status
  call apply_face_map(plan,coarse,fine,.true.,status)
 end subroutine
 subroutine transfer_edge_quantity(plan,fine,coarse,status)
  type(polarization_transfer_plan),intent(in)::plan
  real(real64),intent(in)::fine(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::coarse(:,:,:,:)
  integer,intent(out)::status
  call apply_face_map(plan,fine,coarse,.false.,status,.true.)
 end subroutine
 subroutine pullback_edge_field(plan,coarse,fine,status)
  type(polarization_transfer_plan),intent(in)::plan
  real(real64),intent(in)::coarse(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::fine(:,:,:,:)
  integer,intent(out)::status
  call apply_face_map(plan,coarse,fine,.true.,status,.true.)
 end subroutine
 subroutine curl_edge_to_face(n,h,input,output,status)
  integer,intent(in)::n(3)
  real(real64),intent(in)::h(3),input(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::output(:,:,:,:)
  integer,intent(out)::status
  real(real64),allocatable::v(:,:,:,:)
  integer::d,a,b,i,j,k,index(3),lower(3),lo(3),ios
  status=1
  if(any(n<1))return
  do d=1,3
   if(.not.ieee_is_finite(h(d)).or.h(d)<=0d0)return
  enddo
  if(.not.finite_faces(input,n))return
  allocate(v(3,0:n(1),0:n(2),0:n(3)),stat=ios)
  status=2
  if(ios/=0)return
  v=0d0
  do d=1,3
   a=mod(d,3)+1;b=mod(d+1,3)+1;lo=1;lo(d)=0
   do k=lo(3),n(3)
   do j=lo(2),n(2)
   do i=lo(1),n(1)
    index=[i,j,k];lower=index;lower(a)=lower(a)-1
    v(d,i,j,k)=(input(b,i,j,k)-input(b,lower(1),lower(2),lower(3)))/h(a)
    lower=index;lower(b)=lower(b)-1
    v(d,i,j,k)=v(d,i,j,k)-(input(a,i,j,k)-input(a,lower(1),lower(2),lower(3)))/h(b)
   enddo
   enddo
   enddo
  enddo
  status=3
  if(.not.finite_faces(v,n))return
  call move_alloc(v,output);status=0
 end subroutine
 subroutine curl_face_to_edge(n,h,input,output,status)
  integer,intent(in)::n(3)
  real(real64),intent(in)::h(3),input(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::output(:,:,:,:)
  integer,intent(out)::status
  real(real64),allocatable::v(:,:,:,:)
  real(real64)::upper_value
  integer::d,a,b,i,j,k,index(3),upper(3),lo(3),ios
  status=1
  if(any(n<1))return
  do d=1,3
   if(.not.ieee_is_finite(h(d)).or.h(d)<=0d0)return
  enddo
  if(.not.finite_faces(input,n))return
  allocate(v(3,0:n(1),0:n(2),0:n(3)),stat=ios)
  status=2
  if(ios/=0)return
  v=0d0
  do d=1,3
   a=mod(d,3)+1;b=mod(d+1,3)+1;lo=0;lo(d)=1
   do k=lo(3),n(3)
   do j=lo(2),n(2)
   do i=lo(1),n(1)
    index=[i,j,k];upper=index;upper(a)=upper(a)+1;upper_value=0d0
    if(upper(a)<=n(a))upper_value=input(b,upper(1),upper(2),upper(3))
    v(d,i,j,k)=(upper_value-input(b,i,j,k))/h(a)
    upper=index;upper(b)=upper(b)+1;upper_value=0d0
    if(upper(b)<=n(b))upper_value=input(a,upper(1),upper(2),upper(3))
    v(d,i,j,k)=v(d,i,j,k)-(upper_value-input(a,i,j,k))/h(b)
   enddo
   enddo
   enddo
  enddo
  status=3
  if(.not.finite_faces(v,n))return
  call move_alloc(v,output);status=0
 end subroutine
end module

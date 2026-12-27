! Manual finite-box vacuum FDTD study; not required physical CI.
module self_coulomb_vacuum
 use iso_c_binding
 use salmonpy_self_coulomb
 use salmonpy_polarization_transfer
 implicit none
contains
 integer(c_int) function sc_prepare(box,steps,dt,ramp,amplitude,indices,current,self_field,shifted) bind(C) result(code)
  integer(c_int),value::box,steps,shifted
  real(c_double),value::dt,ramp,amplitude
  integer(c_int),intent(out)::indices(3,343)
  real(c_double),intent(out)::current(3,343,steps),self_field(3,343,0:steps)
  type(polarization_transfer_plan)::mapping
  real(c_double)::fine(3,0:4,0:4,0:4)
  type(self_coulomb_plan)::plan
  type(polarization_step)::state
  real(c_double)::zero(3,0:6,0:6,0:6),p(3,0:6,0:6,0:6),left,right
  integer::i,j,k,l,row,status
  code=1
  if(box<32.or.steps<1.or.dt<=0d0.or.ramp<=0d0)return
  call initialize_self_coulomb(plan,[6,6,6],[1d0,1d0,1d0],64,status)
  if(status/=0)return
  p=0d0;zero=0d0
  do k=1,6
  do j=1,6
  do i=1,5
   p(1,i,j,k)=exp(-((i-3d0)**2+(j-3.5d0)**2+(k-3.5d0)**2))
  enddo
  enddo
  enddo
  if(shifted/=0)then
   call shifted_source(mapping,fine,p,status)
   if(status/=0)return
  endif
  call polarization_self_step(plan,zero,p,1d0,state,status)
  if(status/=0)return
  row=0
  do k=0,6
  do j=0,6
  do i=0,6
   row=row+1;indices(:,row)=box/2-4+[i,j,k]
   do l=0,steps
    right=ramp_value(l*dt,ramp)
    self_field(:,row,l)=amplitude*right*state%field(2,:,i,j,k)
    if(l==0)cycle
    left=ramp_value((l-1)*dt,ramp)
    current(:,row,l)=amplitude*(right-left)*p(:,i,j,k)/dt
   enddo
  enddo
  enddo
  enddo
  code=0
 end function
 real(c_double) function ramp_value(t,duration) result(value)
  real(c_double),intent(in)::t,duration
  if(t>=duration)then
   value=1d0
  else
   value=.5d0*(1d0-cos(acos(-1d0)*t/duration))
  endif
 end function
 integer function point(i,j,k) result(p)
  integer,intent(in)::i,j,k
  p=1+i+7*j+49*k
 end function
 integer(c_int) function sc_analyse(steps,field,self_field,stats) bind(C) result(code)
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  integer(c_int),value::steps
  real(c_double),intent(in)::field(3,343,0:steps),self_field(3,343,0:steps)
  real(c_double),intent(out)::stats(7)
  real(c_double)::error,total,reference,final_total,divergence
  integer::i,j,k,l,d,p,n,final_n
  logical::active
  code=1;stats=0d0;total=0d0;reference=0d0;final_total=0d0;n=0;final_n=0
  if(steps<4)return
  do l=0,steps
  do p=1,343
  do d=1,3
   if(.not.ieee_is_finite(field(d,p,l)).or..not.ieee_is_finite(self_field(d,p,l)))return
  enddo
  enddo
  enddo
  do l=3*steps/4,steps
  do k=0,6
  do j=0,6
  do i=0,6
   p=point(i,j,k)
   do d=1,3
    active=(d==1.and.j>0.and.k>0).or.(d==2.and.i>0.and.k>0).or.(d==3.and.i>0.and.j>0)
    if(.not.active)cycle
    error=field(d,p,l)-self_field(d,p,l)
    total=total+error**2;reference=reference+self_field(d,p,l)**2;n=n+1
    stats(3)=max(stats(3),abs(error))
    if(l==steps)then
     final_total=final_total+error**2;final_n=final_n+1
    endif
   enddo
  enddo
  enddo
  enddo
  do k=1,6
  do j=1,6
  do i=1,6
   divergence=0d0
   do d=1,3
    p=point(i,j,k)
    divergence=divergence+field(d,p,l)-self_field(d,p,l)
    select case(d)
    case(1);p=point(i-1,j,k)
    case(2);p=point(i,j-1,k)
    case(3);p=point(i,j,k-1)
    end select
    divergence=divergence-field(d,p,l)+self_field(d,p,l)
   enddo
   stats(6)=max(stats(6),abs(divergence))
  enddo
  enddo
  enddo
  enddo
  stats(1)=sqrt(total/n);stats(4)=sqrt(reference/n);stats(5)=sqrt(final_total/final_n)
  if(reference>0d0)stats(2)=sqrt(total/reference)
  stats(7)=3d0*steps/4d0
  code=0
 end function
 subroutine shifted_source(mapping,fine,coarse,status)
  type(polarization_transfer_plan),intent(inout)::mapping
  real(c_double),intent(out)::fine(3,0:4,0:4,0:4),coarse(3,0:6,0:6,0:6)
  integer,intent(out)::status
  real(c_double),allocatable::p(:,:,:,:),rho(:,:,:)
  integer::i,j,k,d,lo(3),hi(3)
  fine=0d0
  do d=1,3
   lo=1;hi=4;hi(d)=3
   do k=lo(3),hi(3)
   do j=lo(2),hi(2)
   do i=lo(1),hi(1)
    fine(d,i,j,k)=exp(-((i-2d0)**2+(j-2d0)**2+(k-2d0)**2))*(1d0-.2d0*(d-1))
   enddo
   enddo
   enddo
  enddo
  call initialize_polarization_transfer(mapping,[4,4,4],[.8d0,.9d0,.7d0],[.37d0,.59d0,.41d0], &
   [6,6,6],[1d0,1d0,1d0],[0d0,0d0,0d0],status)
  if(status/=0)return
  call transfer_polarization(mapping,fine,p,rho,status)
  if(status==0)coarse=p
 end subroutine

 integer(c_int) function sc_shifted_work(steps,field,dt,ramp,amplitude,stats) bind(C) result(code)
  integer(c_int),value::steps
  real(c_double),intent(in)::field(3,343,0:steps)
  real(c_double),value::dt,ramp,amplitude
  real(c_double),intent(out)::stats(4)
  type(polarization_transfer_plan)::mapping
  real(c_double)::fine(3,0:4,0:4,0:4),coarse(3,0:6,0:6,0:6),avg(3,0:6,0:6,0:6)
  real(c_double),allocatable::returned(:,:,:,:)
  real(c_double)::increment,wf,wc
  integer::l,status
  code=1;stats=0d0
  call shifted_source(mapping,fine,coarse,status)
  if(status/=0)return
  do l=1,steps
   avg=.5d0*(reshape(field(:,:,l),shape(avg))+reshape(field(:,:,l-1),shape(avg)))
   call pullback_electric_field(mapping,avg,returned,status)
   if(status/=0)return
   increment=amplitude*(ramp_value(l*dt,ramp)-ramp_value((l-1)*dt,ramp))
   wf=increment*(.8d0*.9d0*.7d0)*sum(fine*returned)
   wc=increment*sum(coarse*avg)
   stats(1)=stats(1)+wf;stats(2)=stats(2)+wc;stats(4)=max(stats(4),abs(wf-wc))
  enddo
  stats(3)=stats(1)-stats(2);code=0
 end function
end module

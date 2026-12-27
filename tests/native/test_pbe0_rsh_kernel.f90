! PBE0/RSH exchange identity, linearity and independent ownership; no GS.
program pbe0_rsh_kernel
 use iso_c_binding,only:c_double
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 use rsh_parameters,only:rsh_kernel,s_rsh_parameters,rsh_read
 use exx_k_exchange,only:exx_k_kernel,exx_k_kernel_init,exx_k_kernel_apply,exx_k_kernel_destroy
 implicit none
 type(exx_k_kernel)::full,screened,rsh,limit,bad
 real(8)::cell(3,3),reciprocal(3,3),k(3,8),pi,alpha,mu,error,scale
 complex(8)::source(64,2,8),target(64,2,8),a(64,2,8),b(64,2,8),c(64,2,8),d(64,2,8),saved(64,2,8)
 integer::axis,ix,iy,iz,i,j,ik,status,geometry
 pi=acos(-1d0);alpha=.08d0;mu=.64d0;error=0d0
 do geometry=1,2
  cell=0d0
  if(geometry==1)then
   do axis=1,3;cell(axis,axis)=4d0;enddo
   reciprocal=0d0
   do axis=1,3;reciprocal(axis,axis)=pi/2d0;enddo
  else
   cell(:,1)=[0d0,2d0,2d0];cell(:,2)=[2d0,0d0,2d0];cell(:,3)=[2d0,2d0,0d0]
   reciprocal(:,1)=pi*[-.5d0,.5d0,.5d0]
   reciprocal(:,2)=pi*[.5d0,-.5d0,.5d0]
   reciprocal(:,3)=pi*[.5d0,.5d0,-.5d0]
  endif
  ik=0
  do iz=0,1;do iy=0,1;do ix=0,1
   ik=ik+1;k(:,ik)=matmul(reciprocal,([ix,iy,iz]+.5d0)/2d0-.5d0)
  enddo;enddo;enddo
  do ik=1,8;do j=1,2;do i=1,64
   source(i,j,ik)=cmplx(sin(real(i+3*j+ik,8)),cos(real(2*i+j+ik,8)),8)*.01d0
   target(i,j,ik)=cmplx(cos(real(i+2*j+ik,8)),sin(real(i+j+2*ik,8)),8)*.02d0
  enddo;enddo;enddo
  call open(full,0d0);call apply(full,a);saved=a
  call open(screened,mu);call apply(screened,b)
  call open(rsh,0d0,alpha,mu);call apply(rsh,c)
  call open(limit,0d0,.25d0,mu);call apply(limit,d)
  if(any(a/=d))stop 2
  error=max(error,maxval(abs(c-(alpha/.25d0*a+(1d0-alpha/.25d0)*b))))
  scale=max(maxval(abs(c)),1d-30)
  if(error>2d-12*scale)stop 3
  call apply(full,d);if(any(saved/=d))stop 4
  call exx_k_kernel_init(bad,[4,4,4],[2,2,2],[1d0,1d0,1d0],k,0d0,2,status, &
    cell=cell,reciprocal=reciprocal,rsh_alpha=ieee_value(0d0,ieee_quiet_nan),rsh_mu=mu)
  if(status==0)stop 5
  call apply(rsh,d);if(any(c/=d))stop 6
  call close(full);call close(screened);call close(rsh);call close(limit)
 enddo
 if(rsh_kernel(0d0,2d0,.25d0,mu)/=8d0*pi)stop 7
 write(*,'(a,es24.16)')'PBE0_RSH_KERNEL PASS maximum linearity error: ',error
contains
 subroutine open(op,omega,lr,screen)
  type(exx_k_kernel),target,intent(inout)::op
  real(8),intent(in)::omega
  real(8),optional,intent(in)::lr,screen
  call exx_k_kernel_init(op,[4,4,4],[2,2,2],[1d0,1d0,1d0],k,omega,2,status, &
    cell=cell,reciprocal=reciprocal,rsh_alpha=lr,rsh_mu=screen)
  if(status/=0)stop 10
 end subroutine
 subroutine apply(op,action)
  type(exx_k_kernel),target,intent(inout)::op
  complex(8),intent(out)::action(:,:,:)
  call exx_k_kernel_apply(op,source,target,action,0,1,status)
  if(status/=0)stop 11
 end subroutine
 subroutine close(op)
  type(exx_k_kernel),intent(inout)::op
  call exx_k_kernel_destroy(op,status)
  if(status/=0)stop 12
 end subroutine
end program

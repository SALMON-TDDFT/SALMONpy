program test_molecular_transfer
 use salmonpy_molecular_source_transfer
 use salmonpy_polarization_transfer
 use iso_fortran_env,only:real64
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 type(molecular_source_transfer_plan)::plan,independent
 integer::code,d,i,j,k
 logical::converged
 real(real64)::base(2),guess(2),response(2),next(2),defect(3),kept_next(2),kept_defect(3)
 real(real64)::origins(3,3),h(3),origin(3),hc(3),p0(3,4,4,4),p1(3,4,4,4),jfine(3,4,4,4)
 real(real64),allocatable::p(:,:,:,:),jcoarse(:,:,:,:),rho0(:,:,:),rho1(:,:,:),e(:,:,:,:),returned(:,:,:,:)
 real(real64),allocatable::kept(:,:,:,:),saved_j(:,:,:,:)
 real(real64)::residual,work0,work1,work(4)
 h=1d0;hc=1.3d0;origin=-2d0
 origins=-.5d0
 do d=1,3
  origins(d,d)=0d0
 enddo
 call initialize_molecular_source_transfer(plan,[4,4,4],origins,h,[7,7,7],hc,origin,code)
 if(code/=0)stop 1
 p0=0d0;p1=0d0;p1(1,2,2,2)=1d0;p1(2,3,2,2)=-.3d0;jfine=p1/.2d0
 call transfer_molecular_source(plan,p0,p1,jfine,.2d0,p,jcoarse,rho0,rho1,residual,code)
 if(code/=0.or.residual>1d-14)stop 2
 allocate(e(3,0:7,0:7,0:7));e=0d0
 do k=1,7
 do j=1,7
 do i=1,7
 do d=1,3
  e(d,i,j,k)=sin(real(i+2*j+3*k+d,real64))
 enddo
 enddo
 enddo
 enddo
 call pullback_molecular_electric(plan,e,returned,code)
 if(code/=0)stop 3
 work0=.2d0*product(h)*sum(jfine*returned)
 work1=.2d0*product(hc)*sum(jcoarse*e)
 if(abs(work0-work1)>1d-14)stop 4
 kept=returned;saved_j=jcoarse
 ! A rejected geometry cannot replace the accepted caller-owned plan.
 origins(1,2)=origins(1,2)+.125d0
 call initialize_molecular_source_transfer(plan,[4,4,4],origins,h,[7,7,7],hc,origin,code)
 if(code==0)stop 5
 origins(1,2)=origins(1,2)-.125d0
 call pullback_molecular_electric(plan,e,returned,code)
 if(code/=0.or.any(kept/=returned))stop 6
 call initialize_molecular_source_transfer(independent,[4,4,4],origins,h,[7,7,7],hc,origin,code)
 if(code/=0)stop 7
 e(1,2,2,2)=ieee_value(0d0,ieee_quiet_nan)
 call pullback_molecular_electric(plan,e,returned,code)
 if(code==0.or.any(kept/=returned))stop 8
 e(1,2,2,2)=ieee_value(0d0,ieee_positive_inf)
 call pullback_molecular_electric(plan,e,returned,code)
 if(code==0.or.any(kept/=returned))stop 9
 jfine(1,2,2,2)=ieee_value(0d0,ieee_positive_inf)
 call transfer_molecular_source(plan,p0,p1,jfine,.2d0,p,jcoarse,rho0,rho1,residual,code)
 if(code==0.or.any(jcoarse/=saved_j))stop 10
 jfine=p1/.2d0
 call transfer_molecular_source(independent,p0,p1,jfine,.2d0,p,jcoarse,rho0,rho1,residual,code)
 if(code/=0.or.any(jcoarse/=saved_j))stop 11
 e=0d0
 call initialize_molecular_source_transfer(plan,[4,4,4],origins,h,[7,7,7],hc,origin,code,48)
 if(code/=0)stop 12
 call couple_molecular_source(plan,p0,p1,jfine,.2d0,e,jcoarse,returned,work,residual,code)
 if(code/=0.or.abs(work(4))>1d-13)stop 13
 if(abs(.2d0*product(h)*sum(jfine*returned)-work(2))>1d-13)stop 14
 print *, 'CORRECTED_MOLECULAR_WORK',work,residual
 base=0d0;guess=0d0;response=[1d0,-2d0];next=-8d0;defect=-9d0
 call refine_molecular_endpoint(base,guess,response,.5d0,1d-12,1d-6,next,defect,converged,code)
 if(code/=0.or.converged.or.any(next/=[.5d0,-1d0]))stop 20
 if(abs(defect(1)-2d0)>1d-14.or.abs(defect(2)-2d0)>1d-14)stop 21
 guess=response
 call refine_molecular_endpoint(base,guess,response,1d0,1d-12,1d-6,next,defect,converged,code)
 if(code/=0.or..not.converged.or.any(next/=guess))stop 22
 kept_next=next;kept_defect=defect
 response(1)=ieee_value(0d0,ieee_quiet_nan)
 call refine_molecular_endpoint(base,guess,response,1d0,1d-12,1d-6,next,defect,converged,code)
 if(code==0.or.any(next/=kept_next).or.any(defect/=kept_defect))stop 23
 response(1)=ieee_value(0d0,ieee_positive_inf)
 call refine_molecular_endpoint(base,guess,response,1d0,1d-12,1d-6,next,defect,converged,code)
 if(code==0.or.any(next/=kept_next).or.any(defect/=kept_defect))stop 24
 call magnetic_contract()
 call resolution_scan()
 print *, 'ENDPOINT_ITERATION PASS'
 print *, 'MOLECULAR_TRANSFER PASS'   ,residual,abs(work0-work1)
contains

 subroutine resolution_scan()
  ! Every spacing and translation must preserve constants and dipoles,
  ! independently of charge, power and the magnetic curl contract.
  type(polarization_transfer_plan)::mapping
  integer,parameter::nf(3)=[6,6,6],nc(3)=[20,20,20]
  real(real64),parameter::ratios(5)=[.5d0,1d0,1.3d0,2.5d0,8d0],shifts(3)=[0d0,.37d0,.73d0]
  real(real64)::fine(3,0:6,0:6,0:6),h(3),hc(3),of(3),oc(3),expected(3),moment(3),dipole(3)
  real(real64)::e(3,0:20,0:20,0:20),absolute,relative,constant_error,adjoint,identity,x(3),continuity,herror,curlerror
  real(real64),allocatable::coarse(:,:,:,:),charge(:,:,:),returned(:,:,:,:)
  real(real64)::mf(3,0:6,0:6,0:6),magnetic_field(3,0:20,0:20,0:20)
  real(real64),allocatable::mc(:,:,:,:),cf(:,:,:,:),cc(:,:,:,:),mapped(:,:,:,:),crho(:,:,:),hback(:,:,:,:)
  integer::r,t,i,j,k,d,status,lo(3),hi(3)
  h=1d0;fine=0d0
  expected=[1d0,.6d0,-.2d0];fine(:,3,3,3)=expected
  mf=0d0;mf(:,3,3,3)=[.3d0,-.4d0,.7d0]
  magnetic_field=0d0
  do k=0,20
  do j=0,20
  do i=0,20
   if(i>=1)magnetic_field(1,i,j,k)=1d0
   if(j>=1)magnetic_field(2,i,j,k)=1d0
   if(k>=1)magnetic_field(3,i,j,k)=1d0
  enddo
  enddo
  enddo
  e=0d0
  do k=0,20
  do j=0,20
  do i=0,20
   if(j>=1.and.k>=1)e(1,i,j,k)=1d0
   if(i>=1.and.k>=1)e(2,i,j,k)=1d0
   if(i>=1.and.j>=1)e(3,i,j,k)=1d0
  enddo
  enddo
  enddo
  do r=1,size(ratios)
  do t=1,size(shifts)
   hc=ratios(r);oc=-hc;of=[shifts(t),.5d0*shifts(t),.25d0*shifts(t)]
   call initialize_polarization_transfer(mapping,nf,h,of,nc,hc,oc,status)
   if(status/=0)stop 60
   call transfer_polarization(mapping,fine,coarse,charge,status)
   if(status/=0)stop 61
   call pullback_electric_field(mapping,e,returned,status)
   if(status/=0)stop 62
   do d=1,3
    moment(d)=product(hc)*sum(coarse(d,:,:,:))
   enddo
   dipole=0d0
   do k=1,nc(3)
   do j=1,nc(2)
   do i=1,nc(1)
    x=oc+hc*([real(i,real64),real(j,real64),real(k,real64)]-.5d0)
    dipole=dipole+product(hc)*charge(i,j,k)*x
   enddo
   enddo
   enddo
   absolute=maxval(abs(moment-expected));relative=absolute/maxval(abs(expected))
   constant_error=0d0
   do d=1,3
    lo=1;hi=nf;hi(d)=hi(d)-1
    constant_error=max(constant_error,maxval(abs(returned(d,lo(1):hi(1),lo(2):hi(2),lo(3):hi(3))-1d0)))
   enddo
   continuity=0d0
   do k=1,nc(3)
   do j=1,nc(2)
   do i=1,nc(1)
    continuity=max(continuity,abs(charge(i,j,k)+(coarse(1,i,j,k)-coarse(1,i-1,j,k))/hc(1) &
      +(coarse(2,i,j,k)-coarse(2,i,j-1,k))/hc(2)+(coarse(3,i,j,k)-coarse(3,i,j,k-1))/hc(3)))
   enddo
   enddo
   enddo
   call transfer_edge_quantity(mapping,mf,mc,status)
   if(status/=0)stop 65
   call curl_edge_to_face(nf,h,mf,cf,status)
   if(status/=0)stop 66
   call transfer_polarization(mapping,cf,mapped,crho,status)
   if(status/=0)stop 67
   call curl_edge_to_face(nc,hc,mc,cc,status)
   if(status/=0)stop 68
   curlerror=maxval(abs(mapped-cc))
   call pullback_edge_field(mapping,magnetic_field,hback,status)
   if(status/=0)stop 69
   herror=0d0
   do d=1,3
    lo=1;hi=nf-1;hi(d)=nf(d)
    herror=max(herror,maxval(abs(hback(d,lo(1):hi(1),lo(2):hi(2),lo(3):hi(3))-1d0)))
   enddo
   adjoint=abs(product(h)*sum(fine*returned)-product(hc)*sum(coarse*e))
   identity=maxval(abs(moment-dipole))
   write(*,'(a,2(1x,f9.4),9(1x,es24.16))') 'SOURCE_RESOLUTION', &
      ratios(r),shifts(t),absolute,relative,constant_error,adjoint,identity,abs(product(hc)*sum(charge)),continuity,herror,curlerror
   if(adjoint>1d-12.or.identity>1d-12)stop 63
   if(relative>1d-12.or.constant_error>1d-12)stop 64
   if(max(continuity,herror,curlerror)>1d-12)stop 70
  enddo
  enddo
 end subroutine
 subroutine magnetic_contract()
  type(polarization_transfer_plan)::map
  real(real64)::mf(3,0:5,0:5,0:5),hcfield(3,0:7,0:7,0:7),error
  real(real64)::hs0(3,0:7,0:7,0:7),hs1(3,0:7,0:7,0:7),mag(3,4,4,4),balance(9),keep_balance(9)
  real(real64),allocatable::eout(:,:,:,:),h0out(:,:,:,:),h1out(:,:,:,:),current_out(:,:,:,:),keep_current(:,:,:,:)
  real(real64),allocatable::mc(:,:,:,:),cf(:,:,:,:),cc(:,:,:,:),mapped(:,:,:,:),rho(:,:,:)
  real(real64),allocatable::hfback(:,:,:,:),efback(:,:,:,:),curlback(:,:,:,:),pulled(:,:,:,:)
  integer::code,i,j,k,d
  call initialize_polarization_transfer(map,[5,5,5],[1d0,1d0,1d0],[-1d0,-1d0,-1d0], &
    [7,7,7],[1.3d0,1.3d0,1.3d0],[-2d0,-2d0,-2d0],code)
  if(code/=0)stop 30
  mf=0d0
  do k=1,4
  do j=1,4
  do i=1,4
  do d=1,3
   mf(d,i,j,k)=sin(real(i+2*j+3*k+d,real64))
  enddo
  enddo
  enddo
  enddo
  call transfer_edge_quantity(map,mf,mc,code)
  if(code/=0)stop 31
  call curl_edge_to_face([5,5,5],[1d0,1d0,1d0],mf,cf,code)
  if(code/=0)stop 32
  call transfer_polarization(map,cf,mapped,rho,code)
  if(code/=0)stop 33
  call curl_edge_to_face([7,7,7],[1.3d0,1.3d0,1.3d0],mc,cc,code)
  if(code/=0)stop 34
  error=maxval(abs(mapped-cc))
  if(error>1d-14)stop 35
  hcfield=0d0
  do k=0,7
  do j=0,7
  do i=0,7
  do d=1,3
   hcfield(d,i,j,k)=cos(real(i+2*j+3*k+d,real64))
  enddo
  enddo
  enddo
  enddo
  call pullback_edge_field(map,hcfield,hfback,code)
  if(code/=0)stop 36
  if(abs(sum(mf*hfback)-1.3d0**3*sum(mc*hcfield))>1d-13)stop 37
  call pullback_electric_field(map,hcfield,efback,code)
  if(code/=0)stop 38
  call curl_face_to_edge([5,5,5],[1d0,1d0,1d0],efback,curlback,code)
  if(code/=0)stop 39
  call curl_face_to_edge([7,7,7],[1.3d0,1.3d0,1.3d0],hcfield,cc,code)
  if(code/=0)stop 40
  call pullback_edge_field(map,cc,pulled,code)
  if(code/=0)stop 41
  if(maxval(abs(curlback(:,1:4,1:4,1:4)-pulled(:,1:4,1:4,1:4)))>1d-14)stop 42
  hs0=0d0;hs1=-137.035999084d0*.2d0*cc
  mag=mf(:,1:4,1:4,1:4)
  call couple_molecular_em_source(plan,p0,p1,jfine,mag,.2d0,hcfield,hs0,hs1, &
       current_out,eout,h0out,h1out,balance,residual,code)
  if(code/=0.or.abs(balance(4))>1d-12.or.abs(balance(7))>1d-12.or.balance(9)>1d-12)stop 43
  keep_current=current_out;keep_balance=balance
  hs1(1,2,2,2)=ieee_value(0d0,ieee_quiet_nan)
  call couple_molecular_em_source(plan,p0,p1,jfine,mag,.2d0,hcfield,hs0,hs1, &
       current_out,eout,h0out,h1out,balance,residual,code)
  if(code==0.or.any(current_out/=keep_current).or.any(balance/=keep_balance))stop 44
  hs1(1,2,2,2)=ieee_value(0d0,ieee_positive_inf)
  call couple_molecular_em_source(plan,p0,p1,jfine,mag,.2d0,hcfield,hs0,hs1, &
       current_out,eout,h0out,h1out,balance,residual,code)
  if(code==0.or.any(current_out/=keep_current).or.any(balance/=keep_balance))stop 45
  hs1=0d0;mag=0d0
  call couple_molecular_em_source(plan,p0,p1,jfine,mag,.2d0,hcfield,hs0,hs1, &
       current_out,eout,h0out,h1out,balance,residual,code)
  if(code/=0)stop 46
  call couple_molecular_source(plan,p0,p1,jfine,.2d0,hcfield,jcoarse,returned,work,residual,code)
  if(code/=0.or.any(balance(1:4)/=work).or.any(current_out/=jcoarse).or.any(eout/=returned))stop 47
  print *, 'MAGNETIC_TRANSFER_CURL PASS',error,keep_balance(7),keep_balance(9)
 end subroutine
end program

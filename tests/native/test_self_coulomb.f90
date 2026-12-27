program test_self_coulomb
 use iso_fortran_env,only:real64
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 use salmonpy_self_coulomb
 use salmonpy_self_coulomb,only:coarsen_polarization,polarization_coupling_energy
 use salmonpy_polarization_transfer
 implicit none
 type(self_coulomb_plan)::plan,other,electronic_box
 type(polarization_step)::s,t,saved,environment,extended
 real(real64)::energy_sum,work_sum,maximum_continuity,maximum_gauss,maximum_work
 real(real64)::functional(2),gradient,eta,fd_error,field_gradient(3,0:6,0:6,0:6)
 real(real64)::p(3,0:6,0:6,0:6),q(3,0:6,0:6,0:6),bad(3,0:6,0:6,0:6),v
 real(real64)::total(2,3,0:6,0:6,0:6),drive(2,3,0:6,0:6,0:6),old_drive(2,3,0:6,0:6,0:6)
 real(real64)::total_work,drive_work,closure,reciprocity,zero(3,0:6,0:6,0:6)
 real(real64)::wide0(3,0:10,0:10,0:10),wide1(3,0:10,0:10,0:10),inner_error
 real(real64)::wide_total(2,3,0:10,0:10,0:10),wide_drive(2,3,0:10,0:10,0:10)
 real(real64)::fine0(3,0:8,0:12,0:8),fine1(3,0:8,0:12,0:8),fine_j(3,0:8,0:12,0:8)
 real(real64),allocatable::coarse0(:,:,:,:),coarse1(:,:,:,:),coarse_j(:,:,:,:)
 real(real64),allocatable::rho0(:,:,:),rho1(:,:,:),rho_j(:,:,:)
 real(real64)::mapping_error,continuity,divergence
 integer::i,j,k,code,l,d
 real(real64)::beginning(3,0:6,0:6,0:6),ending(3,0:6,0:6,0:6)
 call initialize_self_coulomb(plan,[6,6,6],[.7d0,.7d0,.7d0],48,code)
 if(code/=0)stop 1
 p=0d0
 do k=1,6
 do j=1,6
 do i=1,5
  p(1,i,j,k)=exp(-((i-3d0)**2+(j-3.5d0)**2+(k-3.5d0)**2))
 enddo
 enddo
 enddo
 q=1.2d0*p
 call polarization_self_step(plan,p,q,.04d0,s,code)
 if(code/=0)stop 2
 print *, 'continuity, Gauss, work residual:',s%continuity_error,s%gauss_error,s%work_error
 if(s%continuity_error>1d-12.or.s%gauss_error>1d-9.or.abs(s%work_error)>1d-12)stop 3
 if(abs(sum(s%charge(2,:,:,:)))>1d-12)stop 4
 ! Kernel is the open infinite lattice inverse, checked locally at its source.
 v=6d0*plan%kernel(0,0,0)-2d0*(plan%kernel(1,0,0)+plan%kernel(0,1,0)+plan%kernel(0,0,1))
 if(abs(v/.7d0**2-1d0)>1d-10)stop 5
 call initialize_self_coulomb(other,[6,6,6],[.7d0,.7d0,.7d0],72,code)
 if(code/=0)stop 6
 call polarization_self_step(other,p,q,.04d0,t,code)
 if(code/=0)stop 7
 if(maxval(abs(s%potential-t%potential))>1d-9)stop 8
 ! Coulomb asymptote and rotational symmetry check the open kernel independently.
 if(abs(plan%kernel(7,0,0)/( .7d0**2/(4d0*acos(-1d0)*7d0))-1d0)>.01d0)stop 18
 if(abs(plan%kernel(7,0,0)-plan%kernel(0,0,7))>1d-10)stop 19
 saved=s
 call polarization_self_step(plan,2d0*p,2d0*q,.04d0,t,code)
 if(code/=0)stop 9
 if(abs(t%energy_change-4d0*s%energy_change)>1d-12)stop 10
 if(maxval(abs(s%potential-saved%potential))/=0d0)stop 11
 ! Zero change gives zero current/work, but retains the endpoint charge.
 call polarization_self_step(plan,p,p,.04d0,t,code)
 if(code/=0.or.abs(t%work)>1d-15.or.maxval(abs(t%current))>1d-15)stop 12
 saved=t
 bad=q;bad(1,2,2,2)=ieee_value(0d0,ieee_quiet_nan)
 call polarization_self_step(plan,p,bad,.04d0,t,code)
 if(code==0)stop 13
 if(maxval(abs(t%potential-saved%potential))/=0d0)stop 14
 bad=q;bad(3,2,2,2)=ieee_value(0d0,ieee_positive_inf)
 call polarization_self_step(plan,p,bad,.04d0,t,code)
 if(code==0)stop 15
 bad=q;bad(1,0,2,2)=1d0
 call polarization_self_step(plan,p,bad,.04d0,t,code)
 if(code==0)stop 16
 call polarization_self_step(plan,p,q,0d0,t,code)
 if(code==0)stop 17
 ! Several substeps and all polarization components on an anisotropic grid.
 call initialize_self_coulomb(other,[6,6,6],[.7d0,.9d0,1.1d0],64,code)
 if(code/=0)stop 20
 do k=1,6
 do j=1,5
 do i=1,6
  p(2,i,j,k)=.3d0*exp(-((i-3.5d0)**2+(j-3d0)**2+(k-3.5d0)**2))
 enddo
 enddo
 enddo
 do k=1,5
 do j=1,6
 do i=1,6
  p(3,i,j,k)=-.2d0*exp(-((i-3.5d0)**2+(j-3.5d0)**2+(k-3d0)**2))
 enddo
 enddo
 enddo
 energy_sum=0d0;work_sum=0d0;maximum_continuity=0d0;maximum_gauss=0d0;maximum_work=0d0
 beginning=p
 do l=1,16
  ending=(1d0+.02d0*l)*p
  call polarization_self_step(other,beginning,ending,.0025d0,t,code)
  if(code/=0)stop 21
  maximum_continuity=max(maximum_continuity,t%continuity_error)
  maximum_gauss=max(maximum_gauss,t%gauss_error);maximum_work=max(maximum_work,abs(t%work_error))
  energy_sum=energy_sum+t%energy_change;work_sum=work_sum+t%work
  beginning=ending
 enddo
 call polarization_self_step(other,p,ending,.04d0,s,code)
 if(code/=0)stop 22
 if(abs(s%work-work_sum)>1d-11.or.abs(s%energy_change-energy_sum)>1d-11)stop 23
 if(maximum_continuity>1d-11.or.maximum_gauss>1d-9.or.maximum_work>1d-11)stop 24
 print *, 'anisotropic16 continuity, Gauss, work residual:',maximum_continuity,maximum_gauss,maximum_work
 print *, 'energy change, J.E work, cumulative residual:',energy_sum,work_sum,energy_sum+work_sum
 ! The environment has a different, nonuniform longitudinal field. Only the
 ! molecular self field may be removed; the full input/current stay unchanged.
 bad=0d0
 do k=1,6
 do j=1,5
 do i=1,6
  bad(2,i,j,k)=exp(-((i-2.5d0)**2+(j-3d0)**2+(k-4.5d0)**2))
 enddo
 enddo
 enddo
 call polarization_self_step(other,-.4d0*bad,.6d0*bad,.04d0,environment,code)
 if(code/=0)stop 25
 total=s%field+environment%field
 saved=s;old_drive=total
 total_work=0d0;drive_work=0d0;closure=0d0
 call molecular_driving_field(s,total,drive,total_work,drive_work,closure,code)
 if(code/=0)stop 26
 if(maxval(abs(drive-environment%field))>1d-13)stop 27
 if(maxval(abs(total-old_drive))/=0d0)stop 28
 if(maxval(abs(s%current-saved%current))/=0d0)stop 29
 if(abs(closure)>1d-11)stop 30
 print *, 'field subtraction, corrected work identity:',maxval(abs(drive-environment%field)),closure
 call molecular_driving_field(s,s%field,drive,total_work,drive_work,closure,code)
 if(code/=0.or.maxval(abs(drive))>1d-14.or.abs(drive_work)>1d-14)stop 31
 old_drive=drive;total(1,1,2,2,2)=ieee_value(0d0,ieee_quiet_nan)
 total_work=7d0;drive_work=8d0;closure=9d0
 call molecular_driving_field(s,total,drive,total_work,drive_work,closure,code)
 if(code==0)stop 32
 if(maxval(abs(drive-old_drive))/=0d0.or.total_work/=7d0.or.drive_work/=8d0.or.closure/=9d0)stop 33
 total(1,1,2,2,2)=ieee_value(0d0,ieee_positive_inf)
 call molecular_driving_field(s,total,drive,total_work,drive_work,closure,code)
 if(code==0)stop 34
 if(maxval(abs(drive-old_drive))/=0d0.or.total_work/=7d0.or.drive_work/=8d0.or.closure/=9d0)stop 35
 ! Known cubic lattice Green value and independent charge patterns.
 if(abs(plan%kernel(0,0,0)/.7d0**2-.252731009858663d0)>2d-12)stop 36
 print *, 'cubic origin kernel:',plan%kernel(0,0,0)/.7d0**2
 zero=0d0
 call polarization_self_step(other,zero,p,.04d0,s,code)
 if(code/=0)stop 37
 call polarization_self_step(other,zero,bad,.04d0,environment,code)
 if(code/=0)stop 38
 reciprocity=s%cell_volume*(sum(s%charge(2,:,:,:)*environment%potential(2,1:6,1:6,1:6)) &
  -sum(environment%charge(2,:,:,:)*s%potential(2,1:6,1:6,1:6)))
 if(abs(reciprocity)>1d-11)stop 39
 energy_sum=0d0;work_sum=0d0;maximum_continuity=0d0;maximum_gauss=0d0;maximum_work=0d0
 beginning=p
 do l=1,16
  ending=(1d0+.02d0*l)*p+.15d0*sin(.4d0*l)*bad
  call polarization_self_step(other,beginning,ending,.0025d0,t,code)
  if(code/=0)stop 40
  energy_sum=energy_sum+t%energy_change;work_sum=work_sum+t%work
  maximum_continuity=max(maximum_continuity,t%continuity_error)
  maximum_gauss=max(maximum_gauss,t%gauss_error);maximum_work=max(maximum_work,abs(t%work_error))
  beginning=ending
 enddo
 call polarization_self_step(other,p,ending,.04d0,s,code)
 if(code/=0)stop 41
 if(abs(s%work-work_sum)>1d-11.or.abs(s%energy_change-energy_sum)>1d-11)stop 42
 if(abs(energy_sum+work_sum)>1d-11.or.maximum_gauss>1d-9.or.maximum_continuity>1d-11)stop 43
 print *, 'reshaping16 continuity, Gauss, work:',maximum_continuity,maximum_gauss,maximum_work
 print *, 'independent-pattern reciprocity, accumulated work:',reciprocity,energy_sum+work_sum
 if(plan%kernel_equation_error>1d-10)stop 44
 ! Evaluate on a larger electronic box by padding the same compact source.
 ! No interpolation or physical rescaling: both boxes have the same spacing.
 call initialize_self_coulomb(electronic_box,[10,10,10],[.7d0,.9d0,1.1d0],64,code)
 if(code/=0)stop 45
 wide0=0d0;wide1=0d0
 wide0(:,2:8,2:8,2:8)=p;wide1(:,2:8,2:8,2:8)=ending
 call polarization_self_step(electronic_box,wide0,wide1,.04d0,extended,code)
 if(code/=0)stop 46
 inner_error=maxval(abs(extended%potential(:,2:9,2:9,2:9)-s%potential))
 inner_error=max(inner_error,maxval(abs(extended%field(:,1,2:8,3:8,3:8)-s%field(:,1,0:6,1:6,1:6))))
 inner_error=max(inner_error,maxval(abs(extended%field(:,2,3:8,2:8,3:8)-s%field(:,2,1:6,0:6,1:6))))
 inner_error=max(inner_error,maxval(abs(extended%field(:,3,3:8,3:8,2:8)-s%field(:,3,1:6,1:6,0:6))))
 if(inner_error>2d-12)stop 47
 if(abs(extended%work-s%work)>1d-11.or.abs(extended%energy_change-s%energy_change)>1d-11)stop 48
 if(extended%gauss_error>1d-9.or.abs(extended%work_error)>1d-11)stop 49
 ! These samples lie outside the charge support, but their potential/field must
 ! not be set to zero. Whole-box Gauss above includes these empty cells.
 if(maxval(abs(extended%charge(:,:,1:2,:)))>0d0)stop 50
 if(maxval(abs(extended%field(:,1,1,1:10,1:10)))<1d-10)stop 51
 print *, 'extended electronic box inner field/potential:',inner_error
 print *, 'extended box Gauss, work difference:',extended%gauss_error,extended%work-s%work
 ! Re-evaluating another state cannot overwrite the previous compact result.
 if(maxval(abs(s%charge(2,:,:,:)-extended%charge(2,3:8,3:8,3:8)))>1d-13)stop 52
 wide_total=extended%field
 wide_total(:,1,0:10,1:10,1:10)=wide_total(:,1,0:10,1:10,1:10)+.0001d0
 wide_drive=0d0
 call molecular_driving_field(extended,wide_total,wide_drive,total_work,drive_work,closure,code)
 if(code/=0.or.abs(closure)>1d-11)stop 53
 if(maxval(abs(wide_drive(:,1,0:10,1:10,1:10)-.0001d0))>1d-13)stop 54
 if(maxval(abs(wide_drive(:,2:3,:,:,:)))>1d-13)stop 55
 print *, 'extended box external field, corrected work:', &
  maxval(abs(wide_drive(:,1,0:10,1:10,1:10)-.0001d0)),closure
 ! Conservative nested-grid face restriction: 2x3x2 fine cells per coarse cell.
 fine0=0d0;fine1=0d0
 do k=1,8
 do j=1,12
 do i=1,7
  fine0(1,i,j,k)=exp(-((i-4d0)/2)**2-((j-6.5d0)/3)**2-((k-4.5d0)/2)**2)
 enddo
 enddo
 enddo
 do k=1,8
 do j=1,11
 do i=1,8
  fine0(2,i,j,k)=.3d0*sin(.3d0*j)*exp(-((i-4.5d0)/2)**2-((k-4.5d0)/2)**2)
 enddo
 enddo
 enddo
 do k=1,7
 do j=1,12
 do i=1,8
  fine0(3,i,j,k)=-.2d0*sin(.4d0*k)*exp(-((i-4.5d0)/2)**2-((j-6.5d0)/3)**2)
 enddo
 enddo
 enddo
 fine1=1.1d0*fine0
 fine1(2,:,:,:)=.7d0*fine0(2,:,:,:)
 fine_j=(fine1-fine0)/.04d0
 call coarsen_polarization(fine0,[2,3,2],[.35d0,.3d0,.55d0],coarse0,rho0,code)
 if(code/=0)stop 56
 call coarsen_polarization(fine1,[2,3,2],[.35d0,.3d0,.55d0],coarse1,rho1,code)
 if(code/=0)stop 57
 call coarsen_polarization(fine_j,[2,3,2],[.35d0,.3d0,.55d0],coarse_j,rho_j,code)
 if(code/=0)stop 58
 mapping_error=0d0;continuity=0d0
 do k=1,4
 do j=1,4
 do i=1,4
  divergence=(coarse1(1,i,j,k)-coarse1(1,i-1,j,k))/.7d0 &
   +(coarse1(2,i,j,k)-coarse1(2,i,j-1,k))/.9d0 &
   +(coarse1(3,i,j,k)-coarse1(3,i,j,k-1))/1.1d0
  mapping_error=max(mapping_error,abs(divergence+rho1(i,j,k)))
  divergence=(coarse_j(1,i,j,k)-coarse_j(1,i-1,j,k))/.7d0 &
   +(coarse_j(2,i,j,k)-coarse_j(2,i,j-1,k))/.9d0 &
   +(coarse_j(3,i,j,k)-coarse_j(3,i,j,k-1))/1.1d0
  continuity=max(continuity,abs((rho1(i,j,k)-rho0(i,j,k))/.04d0+divergence))
 enddo
 enddo
 enddo
 if(mapping_error>1d-12.or.continuity>1d-12)stop 59
 if(maxval(abs(coarse_j-(coarse1-coarse0)/.04d0))>1d-13)stop 60
 if(abs(sum(rho1))>1d-12)stop 61
 ! A normal flux at the outer boundary is allowed by the mapper, not discarded.
 fine_j=1d0
 call coarsen_polarization(fine_j,[2,3,2],[.35d0,.3d0,.55d0],coarse_j,rho_j,code)
 if(code/=0.or.abs(coarse_j(1,0,1,1)-1d0)>1d-14)stop 62
 if(maxval(abs(rho_j))>1d-14)stop 63
 ! Rejected input cannot replace previously returned arrays.
 v=coarse_j(1,0,1,1)
 fine_j(1,1,1,1)=ieee_value(0d0,ieee_quiet_nan)
 call coarsen_polarization(fine_j,[2,3,2],[.35d0,.3d0,.55d0],coarse_j,rho_j,code)
 if(code==0.or.coarse_j(1,0,1,1)/=v)stop 64
 fine_j(1,1,1,1)=ieee_value(0d0,ieee_positive_inf)
 call coarsen_polarization(fine_j,[2,3,2],[.35d0,.3d0,.55d0],coarse_j,rho_j,code)
 if(code==0.or.coarse_j(1,0,1,1)/=v)stop 66
 call coarsen_polarization(fine0,[3,3,2],[.35d0,.3d0,.55d0],coarse_j,rho_j,code)
 if(code==0.or.coarse_j(1,0,1,1)/=v)stop 65
 call initialize_self_coulomb(electronic_box,[4,4,4],[.7d0,.9d0,1.1d0],64,code)
 if(code/=0)stop 67
 call polarization_self_step(electronic_box,coarse0,coarse1,.04d0,extended,code)
 if(code/=0)stop 68
 if(maxval(abs(extended%charge(2,:,:,:)-rho1))>1d-13)stop 69
 if(abs(extended%work_error)>1d-11.or.extended%gauss_error>1d-9)stop 70
 print *, 'coarsened source Gauss, work:',extended%gauss_error,extended%work_error
 print *, 'nested-grid divergence, continuity:' ,mapping_error,continuity
 ! A single coupling functional must return the same corrected field that its
 ! derivative generates. Field held fixed during the polarization variation.
 call initialize_self_coulomb(plan,[6,6,6],[.7d0,.9d0,1.1d0],64,code)
 if(code/=0)stop 92
 total=environment%field
 call polarization_coupling_energy(plan,p,total(2,:,:,:,:),gradient,field_gradient,code)
 if(code/=0)stop 93
 gradient=-product([.7d0,.9d0,1.1d0])*sum(bad*field_gradient)
 eta=1d-4
 call polarization_coupling_energy(plan,p-eta*bad,total(2,:,:,:,:),functional(1),field_gradient,code)
 if(code/=0)stop 94
 call polarization_coupling_energy(plan,p+eta*bad,total(2,:,:,:,:),functional(2),field_gradient,code)
 if(code/=0)stop 95
 fd_error=abs((functional(2)-functional(1))/(2*eta)-gradient)
 if(fd_error>1d-9)stop 96
 print *, 'coupling functional derivative residual:',fd_error
 call offgrid_contract(fine0,fine1)
 print *, 'SELF_COULOMB PASS'
contains
 subroutine offgrid_contract(f0,f1)
  real(real64),intent(in)::f0(3,0:8,0:12,0:8),f1(3,0:8,0:12,0:8)
  type(polarization_transfer_plan)::mapping,aligned
  real(real64),allocatable::a0(:,:,:,:),a1(:,:,:,:),jmap(:,:,:,:),r0(:,:,:),r1(:,:,:),rj(:,:,:)
  real(real64),allocatable::returned(:,:,:,:),ec(:,:,:,:),kept(:,:,:,:),saved_map(:,:,:,:),saved_rho(:,:,:)
  real(real64)::invalid(3,0:8,0:12,0:8),small(3,0:2,0:2,0:2)
  real(real64)::hf(3),hc(3),error,ct,wf,wc,divj,offset(3)
  integer::i,j,k,d,c,l
  hf=[.35d0,.3d0,.55d0];hc=[.8d0,1.1d0,1.3d0]
  allocate(ec(3,0:7,0:5,0:6));ec=0d0
  do k=0,6
  do j=0,5
  do i=0,7
  do d=1,3
   if((d/=1.and.i==0).or.(d/=2.and.j==0).or.(d/=3.and.k==0))cycle
   ec(d,i,j,k)=sin(.3d0*i+.7d0*j-.4d0*k+.2d0*d)
  enddo
  enddo
  enddo
  enddo
  ! Different non-integer translations, including fine/coarse face crossings.
  do l=1,3
   offset=[1.13d0+.19d0*(l-1),.77d0+.13d0*(l-1),1.77d0-.21d0*(l-1)]
   call initialize_polarization_transfer(mapping,[8,12,8],hf,offset,[7,5,6],hc,[0d0,0d0,0d0],c)
   if(c/=0)stop 71
   call transfer_polarization(mapping,f0,a0,r0,c)
   if(c/=0)stop 72
   call transfer_polarization(mapping,f1,a1,r1,c)
   if(c/=0)stop 73
   call transfer_polarization(mapping,(f1-f0)/.04d0,jmap,rj,c)
   if(c/=0)stop 74
   error=0d0;ct=0d0
   do k=1,6
   do j=1,5
   do i=1,7
    divj=(a1(1,i,j,k)-a1(1,i-1,j,k))/hc(1) &
     +(a1(2,i,j,k)-a1(2,i,j-1,k))/hc(2)+(a1(3,i,j,k)-a1(3,i,j,k-1))/hc(3)
    error=max(error,abs(divj+r1(i,j,k)))
    divj=(jmap(1,i,j,k)-jmap(1,i-1,j,k))/hc(1) &
     +(jmap(2,i,j,k)-jmap(2,i,j-1,k))/hc(2)+(jmap(3,i,j,k)-jmap(3,i,j,k-1))/hc(3)
    ct=max(ct,abs((r1(i,j,k)-r0(i,j,k))/.04d0+divj))
   enddo
   enddo
   enddo
   if(error>2d-12.or.ct>2d-12.or.abs(sum(r1)*product(hc))>1d-12)stop 75
   if(maxval(abs(jmap-(a1-a0)/.04d0))>1d-12)stop 76
   call pullback_electric_field(mapping,ec,returned,c)
   if(c/=0)stop 77
   wf=product(hf)*sum((f1-f0)*returned)
   wc=product(hc)*sum((a1-a0)*ec)
   if(abs(wf-wc)>2d-12)stop 78
   print *, 'off-grid translation, charge, continuity, work:',l,error,ct,wf-wc
  enddo
  ! Integer-ratio geometry still conserves dipoles, without a trace fallback.
  call initialize_polarization_transfer(aligned,[8,12,8],hf,[0d0,0d0,0d0], &
   [6,6,6],[.7d0,.9d0,1.1d0],[-.7d0,-.9d0,-1.1d0],c)
  if(c/=0)stop 79
  call transfer_polarization(aligned,f0,a1,r1,c)
  if(c/=0)stop 80
  do d=1,3
   if(abs(product(hf)*sum(f0(d,:,:,:))-product([.7d0,.9d0,1.1d0])*sum(a1(d,:,:,:)))>1d-12)stop 81
  enddo
  saved_map=a1;saved_rho=r1
  invalid=f0;invalid(1,0,1,1)=1d0
  call transfer_polarization(mapping,invalid,a1,r1,c)
  if(c==0.or.maxval(abs(a1-saved_map))/=0d0.or.maxval(abs(r1-saved_rho))/=0d0)stop 86
  invalid=f0;invalid(1,1,1,1)=ieee_value(0d0,ieee_quiet_nan)
  call transfer_polarization(mapping,invalid,a1,r1,c)
  if(c==0.or.maxval(abs(a1-saved_map))/=0d0.or.maxval(abs(r1-saved_rho))/=0d0)stop 87
  invalid(1,1,1,1)=ieee_value(0d0,ieee_positive_inf)
  call transfer_polarization(mapping,invalid,a1,r1,c)
  if(c==0.or.maxval(abs(a1-saved_map))/=0d0.or.maxval(abs(r1-saved_rho))/=0d0)stop 88
  ! Independent exact dual overlaps and cloud weights, shifted by 1/4 cell.
  ! Normal overlap and each transverse summed weight are 3/4.
  small=0d0;small(1,1,1:2,1:2)=1d0
  call initialize_polarization_transfer(aligned,[2,2,2],[1d0,1d0,1d0],[.25d0,.25d0,.25d0], &
   [5,5,5],[1d0,1d0,1d0],[-1d0,-1d0,-1d0],c)
  if(c/=0)stop 89
  call transfer_polarization(aligned,small,a1,r1,c)
  if(c/=0.or.abs(a1(1,2,2,2)-(.75d0)**3)>1d-14)stop 90
  if(abs(sum(a1(1,:,:,:))-4d0)>1d-14.or.abs(sum(r1))>1d-14)stop 91
  ! A matching source/target grid is the identity to roundoff, not extra smoothing.
  call initialize_polarization_transfer(aligned,[8,12,8],hf,[0d0,0d0,0d0], &
   [8,12,8],hf,[0d0,0d0,0d0],c)
  if(c/=0)stop 92
  call transfer_polarization(aligned,f0,a1,r1,c)
  if(c/=0.or.maxval(abs(a1-f0))>1d-13)stop 93
  ! Geometry failure preserves the existing plan and input/output ownership.
  kept=returned
  call initialize_polarization_transfer(mapping,[8,12,8],hf,[9d0,0d0,0d0], &
   [7,5,6],hc,[0d0,0d0,0d0],c)
  if(c==0)stop 82
  call pullback_electric_field(mapping,ec,returned,c)
  if(c/=0.or.maxval(abs(kept-returned))/=0d0)stop 83
  ec(1,2,2,2)=ieee_value(0d0,ieee_quiet_nan)
  call pullback_electric_field(mapping,ec,returned,c)
  if(c==0.or.maxval(abs(kept-returned))/=0d0)stop 84
  ec(1,2,2,2)=ieee_value(0d0,ieee_positive_inf)
  call pullback_electric_field(mapping,ec,returned,c)
  if(c==0.or.maxval(abs(kept-returned))/=0d0)stop 85
 end subroutine

end program

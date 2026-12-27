! Source and power-adjoint field adapter between molecular E grids and RT0 faces.
! P/current are densities conjugate to the existing E-component samples.
! Source charge is -div(P); it is not an independently interpolated electron density.
module salmonpy_molecular_source_transfer
 use iso_fortran_env,only:real64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use salmonpy_polarization_transfer
 use salmonpy_self_coulomb,only:self_coulomb_plan,polarization_step,initialize_self_coulomb,polarization_self_step
 implicit none
 private
 public::molecular_source_transfer_plan,initialize_molecular_source_transfer
 public::transfer_molecular_source,pullback_molecular_electric,couple_molecular_source
 public::refine_molecular_endpoint
 public::molecular_magnetic_current,pullback_molecular_magnetic,couple_molecular_em_source
 type molecular_source_transfer_plan
  private
  type(polarization_transfer_plan)::mapping
  type(self_coulomb_plan)::self
  logical::self_ready=.false.
  integer::samples(3)=0,target(3)=0
  real(real64)::h_target(3)=0d0,h_source(3)=0d0
  logical::ready=.false.
 end type
contains
 subroutine initialize_molecular_source_transfer(plan,samples,e_origins,h,nc,hc,origin_c,status,self_quadrature_order)
  type(molecular_source_transfer_plan),intent(inout)::plan
  integer,intent(in)::samples(3),nc(3)
  real(real64),intent(in)::e_origins(3,3),h(3),hc(3),origin_c(3)
  integer,intent(out)::status
  integer,intent(in),optional::self_quadrature_order
  type(molecular_source_transfer_plan)::candidate
  real(real64)::origin(3),other(3),shift(3),tol
  integer::a,d
  status=1
  if(any(samples<2).or.any(samples==huge(1)))return
  do d=1,3
   do a=1,3
    if(.not.ieee_is_finite(e_origins(a,d)))return
   enddo
   if(.not.ieee_is_finite(h(d)).or.h(d)<=0d0)return
  enddo
  do d=1,3
   shift=.5d0*h;shift(d)=h(d)
   other=e_origins(:,d)-shift
   if(d==1)origin=other
   tol=64d0*epsilon(1d0)*max(1d0,maxval(abs(origin)),maxval(abs(other)),maxval(h))
   if(any(abs(other-origin)>tol))return
  enddo
  ! Molecular sample (i,j,k) is face (i,j,k), not (i-1,j-1,k-1).
  ! One zero layer at 0 and samples+1 preserves physical coordinates and support.
  call initialize_polarization_transfer(candidate%mapping,samples+1,h,origin,nc,hc,origin_c,status)
  if(status/=0)return
  candidate%samples=samples;candidate%target=nc;candidate%h_target=hc;candidate%h_source=h;candidate%ready=.true.
  if(present(self_quadrature_order))then
   call initialize_self_coulomb(candidate%self,nc,hc,self_quadrature_order,status)
   if(status/=0)return
   candidate%self_ready=.true.
  endif
  plan=candidate
 end subroutine

 subroutine pack(plan,samples,faces,status)
  type(molecular_source_transfer_plan),intent(in)::plan
  real(real64),intent(in)::samples(:,:,:,:)
  real(real64),allocatable,intent(out)::faces(:,:,:,:)
  integer,intent(out)::status
  integer::n(3),ios
  status=1
  if(.not.plan%ready)return
  n=plan%samples
  if(any(shape(samples)/=[3,n]))return
  allocate(faces(3,0:n(1)+1,0:n(2)+1,0:n(3)+1),stat=ios)
  status=2
  if(ios/=0)return
  faces=0d0;faces(:,1:n(1),1:n(2),1:n(3))=samples;status=0
 end subroutine

 subroutine transfer_molecular_source(plan,p0,p1,current,dt,polarization,source_current,rho0,rho1,continuity,status)
  type(molecular_source_transfer_plan),intent(in)::plan
  real(real64),intent(in)::p0(:,:,:,:),p1(:,:,:,:),current(:,:,:,:),dt
  real(real64),allocatable,intent(inout)::polarization(:,:,:,:),source_current(:,:,:,:),rho0(:,:,:),rho1(:,:,:)
  real(real64),intent(inout)::continuity
  integer,intent(out)::status
  real(real64),allocatable::f(:,:,:,:),cp0(:,:,:,:),cp1(:,:,:,:),cj(:,:,:,:),r0(:,:,:),r1(:,:,:),rj(:,:,:)
  real(real64)::error,divj
  integer::n(3),i,j,k
  status=1
  if(.not.ieee_is_finite(dt).or.dt<=0d0)return
  call pack(plan,p0,f,status)
  if(status/=0)return
  call transfer_polarization(plan%mapping,f,cp0,r0,status)
  if(status/=0)return
  call pack(plan,p1,f,status)
  if(status/=0)return
  call transfer_polarization(plan%mapping,f,cp1,r1,status)
  if(status/=0)return
  call pack(plan,current,f,status)
  if(status/=0)return
  call transfer_polarization(plan%mapping,f,cj,rj,status)
  if(status/=0)return
  n=plan%target;error=0d0;status=3
  do k=1,n(3)
  do j=1,n(2)
  do i=1,n(1)
   divj=(cj(1,i,j,k)-cj(1,i-1,j,k))/plan%h_target(1) &
       +(cj(2,i,j,k)-cj(2,i,j-1,k))/plan%h_target(2) &
       +(cj(3,i,j,k)-cj(3,i,j,k-1))/plan%h_target(3)
   divj=(r1(i,j,k)-r0(i,j,k))/dt+divj
   if(.not.ieee_is_finite(divj))return
   error=max(error,abs(divj))
  enddo
  enddo
  enddo
  call move_alloc(cp1,polarization);call move_alloc(cj,source_current)
  call move_alloc(r0,rho0);call move_alloc(r1,rho1)
  continuity=error;status=0
 end subroutine

 subroutine pullback_molecular_electric(plan,coarse,samples,status)
  type(molecular_source_transfer_plan),intent(in)::plan
  real(real64),intent(in)::coarse(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::samples(:,:,:,:)
  integer,intent(out)::status
  real(real64),allocatable::f(:,:,:,:),candidate(:,:,:,:)
  integer::n(3),ios
  status=1
  if(.not.plan%ready)return
  call pullback_electric_field(plan%mapping,coarse,f,status)
  if(status/=0)return
  n=plan%samples
  allocate(candidate(3,n(1),n(2),n(3)),stat=ios)
  status=2
  if(ios/=0)return
  candidate=f(:,1:n(1),1:n(2),1:n(3))
  call move_alloc(candidate,samples);status=0
 end subroutine
 ! pleft/pright are the actually injected DeltaP endpoints, relative to one
 ! fixed initial reference. E is the same interval-average field as FDTD work.
 ! Hartree is retained. Only the matching source's longitudinal vacuum field
 ! is removed; the source current itself is NOT corrected/subtracted.
 subroutine couple_molecular_source(plan,pleft,pright,current,dt,e_total, &
      source_current,returned,work,continuity,status,coarse_driving_field)
  type(molecular_source_transfer_plan),intent(in)::plan
  real(real64),intent(in)::pleft(:,:,:,:),pright(:,:,:,:),current(:,:,:,:),dt
  real(real64),intent(in)::e_total(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::source_current(:,:,:,:),returned(:,:,:,:)
  real(real64),intent(inout)::work(4),continuity
  integer,intent(out)::status
  real(real64),allocatable,intent(inout),optional::coarse_driving_field(:,:,:,:)
  type(polarization_step)::step
  real(real64),allocatable::zero(:,:,:,:),left(:,:,:,:),right(:,:,:,:),cj(:,:,:,:),ef(:,:,:,:),drive(:,:,:,:)
  real(real64),allocatable::r0(:,:,:),r1(:,:,:),discard(:,:,:,:)
  real(real64)::candidate_work(4),candidate_continuity,ignored
  integer::ios,k
  status=1
  if(.not.plan%self_ready)return
  allocate(zero(3,plan%samples(1),plan%samples(2),plan%samples(3)),stat=ios)
  status=2
  if(ios/=0)return
  zero=0d0;ignored=0d0
  call transfer_molecular_source(plan,pleft,pleft,zero,dt,left,discard,r0,r1,ignored,status)
  if(status/=0)return
  call transfer_molecular_source(plan,pleft,pright,current,dt,right,cj,r0,r1,candidate_continuity,status)
  if(status/=0)return
  call polarization_self_step(plan%self,left,right,dt,step,status)
  if(status/=0)return
  ! Validate total field and prepare the raw power-conjugate molecular field.
  call pullback_molecular_electric(plan,e_total,ef,status)
  if(status/=0)return
  allocate(drive,source=e_total,stat=ios)
  status=2
  if(ios/=0)return
  drive=e_total-.5d0*(step%field(1,:,:,:,:)+step%field(2,:,:,:,:))
  candidate_work(1)=dt*product(plan%h_target)*sum(cj*e_total)
  call pullback_molecular_electric(plan,drive,ef,status)
  if(status/=0)return
  candidate_work(2)=dt*product(plan%h_source)*sum(current*ef)
  candidate_work(3)=step%energy_change
  candidate_work(4)=candidate_work(2)-candidate_work(1)-candidate_work(3)
  status=3
  do k=1,4
   if(.not.ieee_is_finite(candidate_work(k)))return
  enddo
  call move_alloc(cj,source_current);call move_alloc(ef,returned)
  if(present(coarse_driving_field))call move_alloc(drive,coarse_driving_field)
  work=candidate_work;continuity=candidate_continuity;status=0
 end subroutine
 subroutine molecular_magnetic_current(plan,magnetization,current,coarse_magnetization,status)
  type(molecular_source_transfer_plan),intent(in)::plan
  real(real64),intent(in)::magnetization(:,:,:,:)
  real(real64),allocatable,intent(inout)::current(:,:,:,:),coarse_magnetization(:,:,:,:)
  integer,intent(out)::status
  real(real64),allocatable::fine(:,:,:,:),curl(:,:,:,:),mapped(:,:,:,:),mc(:,:,:,:),rho(:,:,:)
  call pack(plan,magnetization,fine,status)
  if(status/=0)return
  call curl_edge_to_face(plan%samples+1,plan%h_source,fine,curl,status)
  if(status/=0)return
  curl=137.035999084d0*curl
  call transfer_polarization(plan%mapping,curl,mapped,rho,status)
  if(status/=0)return
  call transfer_edge_quantity(plan%mapping,fine,mc,status)
  if(status/=0)return
  call move_alloc(mapped,current);call move_alloc(mc,coarse_magnetization)
 end subroutine

 subroutine pullback_molecular_magnetic(plan,coarse,samples,status)
  type(molecular_source_transfer_plan),intent(in)::plan
  real(real64),intent(in)::coarse(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::samples(:,:,:,:)
  integer,intent(out)::status
  real(real64),allocatable::full(:,:,:,:),candidate(:,:,:,:)
  integer::n(3),ios
  status=1
  if(.not.plan%ready)return
  call pullback_edge_field(plan%mapping,coarse,full,status)
  if(status/=0)return
  n=plan%samples
  allocate(candidate(3,n(1),n(2),n(3)),stat=ios)
  status=2
  if(ios/=0)return
  candidate=full(:,1:n(1),1:n(2),1:n(3))
  call move_alloc(candidate,samples);status=0
 end subroutine

 subroutine couple_molecular_em_source(plan,pleft,pright,electric_current,magnetization,dt, &
      e_total,h_left,h_right,source_current,e_return,h_return_left,h_return_right,work,continuity,status)
  type(molecular_source_transfer_plan),intent(in)::plan
  real(real64),intent(in)::pleft(:,:,:,:),pright(:,:,:,:),electric_current(:,:,:,:),magnetization(:,:,:,:),dt
  real(real64),intent(in)::e_total(:,0:,0:,0:),h_left(:,0:,0:,0:),h_right(:,0:,0:,0:)
  real(real64),allocatable,intent(inout)::source_current(:,:,:,:),e_return(:,:,:,:)
  real(real64),allocatable,intent(inout)::h_return_left(:,:,:,:),h_return_right(:,:,:,:)
  real(real64),intent(inout)::work(9),continuity
  integer,intent(out)::status
  real(real64),allocatable::jp(:,:,:,:),jm(:,:,:,:),mc(:,:,:,:),ef(:,:,:,:),hl(:,:,:,:),hr(:,:,:,:)
  real(real64),allocatable::drive(:,:,:,:),total_j(:,:,:,:),full_e(:,:,:,:),curl_e(:,:,:,:)
  real(real64)::wp(4),candidate(9),divj,error,magnetic_corrected
  integer::n(3),i,j,k,d,ios
  call couple_molecular_source(plan,pleft,pright,electric_current,dt,e_total,jp,ef,wp,error,status,drive)
  if(status/=0)return
  call molecular_magnetic_current(plan,magnetization,jm,mc,status)
  if(status/=0)return
  call pullback_molecular_magnetic(plan,h_left,hl,status)
  if(status/=0)return
  call pullback_molecular_magnetic(plan,h_right,hr,status)
  if(status/=0)return
  n=plan%target
  allocate(total_j(3,0:n(1),0:n(2),0:n(3)),stat=ios)
  status=2
  if(ios/=0)return
  total_j=jp+jm
  candidate(5)=dt*product(plan%h_target)*sum(jm*e_total)
  magnetic_corrected=dt*product(plan%h_target)*sum(jm*drive)
  candidate(6)=-product(plan%h_source)*sum(magnetization*(hr-hl))
  candidate(7)=candidate(5)-candidate(6)
  candidate(8)=magnetic_corrected-candidate(5)
  candidate(1)=wp(1)+candidate(5)
  candidate(2)=wp(2)+magnetic_corrected
  candidate(3)=wp(3)
  candidate(4)=candidate(2)-candidate(1)-candidate(3)
  call pullback_electric_field(plan%mapping,drive,full_e,status)
  if(status/=0)return
  call curl_face_to_edge(plan%samples+1,plan%h_source,full_e,curl_e,status)
  if(status/=0)return
  n=plan%samples
  candidate(9)=maxval(abs((hr-hl)/dt+137.035999084d0*curl_e(:,1:n(1),1:n(2),1:n(3))))
  n=plan%target
  do k=1,n(3)
  do j=1,n(2)
  do i=1,n(1)
   divj=(jm(1,i,j,k)-jm(1,i-1,j,k))/plan%h_target(1) &
    +(jm(2,i,j,k)-jm(2,i,j-1,k))/plan%h_target(2)+(jm(3,i,j,k)-jm(3,i,j,k-1))/plan%h_target(3)
   error=max(error,abs(divj))
  enddo
  enddo
  enddo
  status=3
  do d=1,9
   if(.not.ieee_is_finite(candidate(d)))return
  enddo
  do k=0,n(3)
  do j=0,n(2)
  do i=0,n(1)
  do d=1,3
   if(.not.ieee_is_finite(total_j(d,i,j,k)))return
  enddo
  enddo
  enddo
  enddo
  call move_alloc(total_j,source_current);call move_alloc(ef,e_return)
  call move_alloc(hl,h_return_left);call move_alloc(hr,h_return_right)
  work=candidate;continuity=error;status=0
 end subroutine

 ! Endpoint defect and damped Picard update. The caller decides acceptance;
 ! a finite unconverged result is diagnostic, not an automatic calculation stop.
 subroutine refine_molecular_endpoint(base,guess,response,mixing,atol,rtol,next,report,converged,status)
  real(real64),intent(in)::base(:),guess(:),response(:),mixing,atol,rtol
  real(real64),intent(inout)::next(:),report(3)
  logical,intent(out)::converged
  integer,intent(out)::status
  real(real64),allocatable::candidate(:)
  real(real64)::error,scale,threshold,difference
  integer::i,ios,n
  status=1;converged=.false.;n=size(base)
  if(n<1.or.size(guess)/=n.or.size(response)/=n.or.size(next)/=n)return
  if(.not.ieee_is_finite(mixing).or..not.ieee_is_finite(atol).or..not.ieee_is_finite(rtol))return
  if(mixing<=0d0.or.mixing>1d0.or.atol<0d0.or.rtol<0d0)return
  allocate(candidate(n),stat=ios)
  status=2
  if(ios/=0)return
  status=3;error=0d0;scale=0d0
  do i=1,n
   if(.not.ieee_is_finite(base(i)).or..not.ieee_is_finite(guess(i)))return
   if(.not.ieee_is_finite(response(i)))return
   difference=response(i)-guess(i)
   if(.not.ieee_is_finite(difference))return
   error=max(error,abs(difference))
   difference=response(i)-base(i)
   if(.not.ieee_is_finite(difference))return
   scale=max(scale,abs(difference))
   candidate(i)=guess(i)+mixing*(response(i)-guess(i))
   if(.not.ieee_is_finite(candidate(i)))return
  enddo
  threshold=atol+rtol*scale
  if(.not.ieee_is_finite(threshold))return
  next=candidate;report=[error,scale,threshold]
  converged=error<=threshold;status=0
 end subroutine
end module

! Private C transport for the Python-owned compact molecular coupling plan.
! Handles are caller-owned opaque pointers; no selector or registry is global.
module salmonpy_molecular_coupling_c
 use iso_c_binding
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use salmonpy_molecular_source_transfer
 implicit none
 private
 public::sp_mc_protocol,sp_mc_create,sp_mc_close,sp_mc_reference,sp_mc_begin,sp_mc_source,sp_mc_checkpoint
 public::sp_mc_optical,sp_mc_result,sp_mc_pull,sp_mc_predict,sp_mc_refine,sp_mc_gap
 type coupling_context
  type(molecular_source_transfer_plan)::plan
  integer::nf(3),nc(3),substeps,order,next=0
  real(c_double)::hf(3),origins(3,3,2),oc(3),hc(3),dt,work(9)=0d0,diagnostic(3)=0d0
  logical::magnetic=.false.,started=.false.
  real(c_double),allocatable::reference(:,:,:,:),base(:,:,:,:),guess(:,:,:,:),je(:,:,:,:),mid_m(:,:,:,:)
  real(c_double),allocatable::average(:,:,:,:),hl(:,:,:,:),hr(:,:,:,:),source(:,:,:,:)
 end type
contains
 integer(c_int) function sp_mc_protocol() bind(C)
  sp_mc_protocol=1
 end function
 integer(c_int) function sp_mc_create(nf,origins,hf,nc,oc,hc,dt,substeps,order,magnetic,handle) bind(C) result(status)
  integer(c_int),intent(in)::nf(3),nc(3)
  real(c_double),intent(in)::origins(3,3,2),hf(3),oc(3),hc(3)
  real(c_double),value::dt
  integer(c_int),value::substeps,order,magnetic
  type(c_ptr),intent(out)::handle
  type(coupling_context),pointer::p
  real(c_double)::expected(3),tol
  integer::code,d,a
  status=1;handle=c_null_ptr
  if(.not.ieee_is_finite(dt).or.dt<=0d0.or.substeps<1)return
  if(magnetic/=0.and.magnetic/=1)return
  if(any(nf<2).or.any(nc<1).or.any(nf==huge(1)).or.any(nc==huge(1)))return
  if(6_8*product(int(nc+1,8))>huge(1).or.3_8*product(int(nf,8))>huge(1))return
  do d=1,3
   do a=1,3
    if(.not.ieee_is_finite(origins(a,d,2)))return
   enddo
   expected=origins(:,d,1)+.5d0*hf;expected(d)=expected(d)-hf(d)
   tol=64d0*epsilon(1d0)*max(1d0,maxval(abs(expected)))
   if(any(abs(origins(:,d,2)-expected)>tol))return
  enddo
  allocate(p,stat=code)
  status=2
  if(code/=0)return
  call initialize_molecular_source_transfer(p%plan,nf,origins(:,:,1),hf,nc,hc,oc,code,order)
  status=code
  if(code/=0)then
   deallocate(p);return
  endif
  p%nf=nf;p%nc=nc;p%hf=hf;p%origins=origins;p%oc=oc;p%hc=hc;p%dt=dt;p%substeps=substeps;p%order=order;p%magnetic=magnetic==1
  allocate(p%reference(3,nf(1),nf(2),nf(3)),p%base(3,nf(1),nf(2),nf(3)), &
   p%guess(3,nf(1),nf(2),nf(3)),p%je(3,nf(1),nf(2),nf(3)),p%mid_m(3,nf(1),nf(2),nf(3)), &
   p%average(3,nf(1),nf(2),nf(3)),p%hl(3,nf(1),nf(2),nf(3)),p%hr(3,nf(1),nf(2),nf(3)), &
   p%source(3,0:nc(1),0:nc(2),0:nc(3)),stat=code)
  if(code/=0)then
   deallocate(p);status=2;return
  endif
  p%reference=0d0;p%base=0d0;p%guess=0d0;p%je=0d0;p%mid_m=0d0
  p%average=0d0;p%hl=0d0;p%hr=0d0;p%source=0d0
  handle=c_loc(p);status=0
 end function

 integer(c_int) function sp_mc_checkpoint(handle,path,loading) bind(C) result(status)
  type(c_ptr),value::handle
  character(c_char),intent(in)::path(*)
  integer(c_int),value::loading
  type(coupling_context),pointer::p
  type(coupling_context)::t
  character(len=4096)::filename
  character(len=32)::magic
  integer::i,j,k,d,u,ios,last,nf(3),nc(3),substeps,order,next,magnetic,started
  integer(kind=8)::position,bytes
  real(c_double)::dt,hf(3),origins(3,3,2),oc(3),hc(3)
  status=1
  if(.not.c_associated(handle).or.(loading/=0.and.loading/=1))return
  filename='';last=0
  do i=1,len(filename)
   if(path(i)==c_null_char)exit
   filename(i:i)=path(i);last=i
  enddo
  if(last==0.or.last==len(filename))return
  call c_f_pointer(handle,p)
  if(loading==0.and.p%started.and.p%next/=p%substeps+1)return
  status=2
  if(loading==0)then
   open(newunit=u,file=filename(:last),access='stream',form='unformatted',status='new',action='write',iostat=ios)
  else
   open(newunit=u,file=filename(:last),access='stream',form='unformatted',status='old',action='read',iostat=ios)
  endif
  if(ios/=0)return
  if(loading==0)then
   magic='salmonpy-molecular-transfer-1'
   write(u,iostat=ios)magic,p%nf,p%nc,p%substeps,p%order,p%next,p%dt,p%hf,p%origins,p%oc,p%hc, &
      merge(1,0,p%magnetic),merge(1,0,p%started)
   if(ios==0)write(u,iostat=ios)p%reference,p%base,p%guess,p%je,p%mid_m,p%average,p%hl,p%hr, &
      p%source,p%work,p%diagnostic
   close(u,iostat=last)
   if(ios==0.and.last==0)status=0
   return
  endif
  read(u,iostat=ios)magic,nf,nc,substeps,order,next,dt,hf,origins,oc,hc,magnetic,started
  if(ios/=0)then
   close(u,iostat=last);return
  endif
  status=1
  if(magic/='salmonpy-molecular-transfer-1'.or.any(nf/=p%nf).or.any(nc/=p%nc) &
      .or.substeps/=p%substeps.or.order/=p%order.or.dt/=p%dt.or.any(hf/=p%hf).or.any(origins/=p%origins) &
      .or.any(oc/=p%oc).or.any(hc/=p%hc).or.magnetic/=merge(1,0,p%magnetic) &
      .or.(started/=0.and.started/=1).or.next<0.or.next>substeps+1)then
   close(u,iostat=last);return
  endif
  if((started==0.and.next/=0).or.(started==1.and.next/=substeps+1))then
   close(u,iostat=last);return
  endif
  t=p;t%next=next;t%started=started==1
  status=2
  read(u,iostat=ios)t%reference,t%base,t%guess,t%je,t%mid_m,t%average,t%hl,t%hr, &
      t%source,t%work,t%diagnostic
  if(ios==0)then
   inquire(unit=u,pos=position,size=bytes,iostat=ios)
   if(ios==0.and.position/=bytes+1)ios=1
  endif
  close(u,iostat=last)
  if(ios/=0.or.last/=0)return
  status=3
  do k=1,nf(3)
  do j=1,nf(2)
  do i=1,nf(1)
  do d=1,3
   if(.not.ieee_is_finite(t%reference(d,i,j,k)).or..not.ieee_is_finite(t%base(d,i,j,k)))return
   if(.not.ieee_is_finite(t%guess(d,i,j,k)).or..not.ieee_is_finite(t%je(d,i,j,k)))return
   if(.not.ieee_is_finite(t%mid_m(d,i,j,k)).or..not.ieee_is_finite(t%average(d,i,j,k)))return
   if(.not.ieee_is_finite(t%hl(d,i,j,k)).or..not.ieee_is_finite(t%hr(d,i,j,k)))return
  enddo
  enddo
  enddo
  enddo
  do k=0,nc(3)
  do j=0,nc(2)
  do i=0,nc(1)
  do d=1,3
   if(.not.ieee_is_finite(t%source(d,i,j,k)))return
  enddo
  enddo
  enddo
  enddo
  do i=1,9
   if(.not.ieee_is_finite(t%work(i)))return
  enddo
  do i=1,3
   if(.not.ieee_is_finite(t%diagnostic(i)))return
  enddo
  p=t;status=0
 end function
 integer(c_int) function sp_mc_close(handle) bind(C) result(status)
  type(c_ptr),value::handle
  type(coupling_context),pointer::p
  status=1
  if(.not.c_associated(handle))return
  call c_f_pointer(handle,p);deallocate(p);status=0
 end function
 integer(c_int) function sp_mc_reference(handle,reference) bind(C) result(status)
  type(c_ptr),value::handle
  real(c_double),intent(in)::reference(*)
  type(coupling_context),pointer::p
  integer::n,i
  call c_f_pointer(handle,p);status=1
  if(p%started)return
  n=3*product(p%nf)
  do i=1,n
   if(.not.ieee_is_finite(reference(i)))return
  enddo
  p%reference=reshape(reference(1:n),[3,p%nf]);status=0
 end function
 integer(c_int) function sp_mc_begin(handle,base,guess,mbase,mguess) bind(C) result(status)
  type(c_ptr),value::handle
  real(c_double),intent(in)::base(*),guess(*),mbase(*),mguess(*)
  type(coupling_context),pointer::p
  real(c_double),allocatable::cp(:,:,:,:),cj(:,:,:,:),r0(:,:,:),r1(:,:,:),jm(:,:,:,:),mc(:,:,:,:)
  real(c_double)::error
  integer::n,i,code
  call c_f_pointer(handle,p);n=3*product(p%nf);status=1
  do i=1,n
   if(.not.ieee_is_finite(base(i)).or..not.ieee_is_finite(guess(i)))return
   if(.not.ieee_is_finite(mbase(i)).or..not.ieee_is_finite(mguess(i)))return
  enddo
  p%base=reshape(base(1:n),[3,p%nf]);p%guess=reshape(guess(1:n),[3,p%nf])
  p%je=(p%guess-p%base)/p%dt;p%mid_m=0d0
  if(p%magnetic)p%mid_m=reshape(.5d0*(mbase(1:n)+mguess(1:n)),[3,p%nf])
  call transfer_molecular_source(p%plan,p%base-p%reference,p%guess-p%reference,p%je,p%dt, &
    cp,cj,r0,r1,error,code)
  status=code
  if(code/=0)return
  p%diagnostic=0d0
  if(p%magnetic)then
   call molecular_magnetic_current(p%plan,p%mid_m,jm,mc,code)
   status=code
   if(code/=0)return
   cj=cj+jm;p%diagnostic(3)=maxval(abs(jm))
  endif
  p%source=cj;p%average=0d0;p%hl=0d0;p%hr=0d0;p%work=0d0
  p%next=1;p%started=.true.;status=0
 end function
 integer(c_int) function sp_mc_source(handle,current) bind(C) result(status)
  type(c_ptr),value::handle
  real(c_double),intent(out)::current(*)
  type(coupling_context),pointer::p
  integer::n
  call c_f_pointer(handle,p);status=1
  if(p%next<1)return
  n=3*product(p%nc+1);current(1:n)=reshape(p%source,[n]);status=0
 end function
 integer(c_int) function sp_mc_optical(handle,step,before,after) bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),value::step
  real(c_double),intent(in)::before(*),after(*)
  type(coupling_context),pointer::p
  real(c_double),allocatable::v0(:,:,:,:,:),v1(:,:,:,:,:),ec(:,:,:,:),left(:,:,:,:),right(:,:,:,:)
  real(c_double),allocatable::cj(:,:,:,:),ef(:,:,:,:),hl(:,:,:,:),hr(:,:,:,:)
  real(c_double)::work(9),error,wp(4)
  integer::n,code
  call c_f_pointer(handle,p);status=1
  if(step/=p%next.or.step>p%substeps)return
  n=6*product(p%nc+1)
  allocate(v0(3,0:p%nc(1),0:p%nc(2),0:p%nc(3),2),v1(3,0:p%nc(1),0:p%nc(2),0:p%nc(3),2),stat=code)
  status=2
  if(code/=0)return
  v0=reshape(before(1:n),[3,p%nc+1,2]);v1=reshape(after(1:n),[3,p%nc+1,2])
  ec=.5d0*(v0(:,:,:,:,1)+v1(:,:,:,:,1))
  left=p%base-p%reference+real(step-1,c_double)/p%substeps*(p%guess-p%base)
  right=p%base-p%reference+real(step,c_double)/p%substeps*(p%guess-p%base)
  work=0d0
  if(p%magnetic)then
   call couple_molecular_em_source(p%plan,left,right,p%je,p%mid_m,p%dt/p%substeps,ec, &
     v0(:,:,:,:,2),v1(:,:,:,:,2),cj,ef,hl,hr,work,error,code)
  else
   call couple_molecular_source(p%plan,left,right,p%je,p%dt/p%substeps,ec,cj,ef,wp,error,code)
   work(1:4)=wp
  endif
  status=code
  if(code/=0)return
  p%average=p%average+ef/p%substeps
  p%work(1:8)=p%work(1:8)+work(1:8);p%work(9)=max(p%work(9),work(9))
  p%diagnostic(1)=max(p%diagnostic(1),error)
  p%diagnostic(2)=max(p%diagnostic(2),maxval(abs(cj-p%source)))
  if(p%magnetic)then
   if(step==1)p%hl=hl
   p%hr=hr
  endif
  p%next=p%next+1;status=0
 end function
 integer(c_int) function sp_mc_result(handle,e,hl,hr,work,diagnostic) bind(C) result(status)
  type(c_ptr),value::handle
  real(c_double),intent(out)::e(*),hl(*),hr(*),work(9),diagnostic(3)
  type(coupling_context),pointer::p
  integer::n,i,j,k,d
  call c_f_pointer(handle,p);status=1
  if(p%next/=p%substeps+1)return
  status=3
  do i=1,9
   if(.not.ieee_is_finite(p%work(i)))return
  enddo
  do i=1,3
   if(.not.ieee_is_finite(p%diagnostic(i)))return
  enddo
  do k=1,p%nf(3)
  do j=1,p%nf(2)
  do i=1,p%nf(1)
  do d=1,3
   if(.not.ieee_is_finite(p%average(d,i,j,k)))return
   if(.not.ieee_is_finite(p%hl(d,i,j,k)).or..not.ieee_is_finite(p%hr(d,i,j,k)))return
  enddo
  enddo
  enddo
  enddo
  n=3*product(p%nf);e(1:n)=reshape(p%average,[n]);hl(1:n)=reshape(p%hl,[n]);hr(1:n)=reshape(p%hr,[n])
  work=p%work;diagnostic=p%diagnostic;status=0
 end function
 integer(c_int) function sp_mc_pull(handle,fields,e,h) bind(C) result(status)
  type(c_ptr),value::handle
  real(c_double),intent(in)::fields(*)
  real(c_double),intent(out)::e(*),h(*)
  type(coupling_context),pointer::p
  real(c_double),allocatable::v(:,:,:,:,:),ef(:,:,:,:),hf(:,:,:,:)
  integer::n,code
  call c_f_pointer(handle,p);n=6*product(p%nc+1)
  allocate(v(3,0:p%nc(1),0:p%nc(2),0:p%nc(3),2),stat=code)
  status=2
  if(code/=0)return
  v=reshape(fields(1:n),[3,p%nc+1,2])
  call pullback_molecular_electric(p%plan,v(:,:,:,:,1),ef,code)
  status=code
  if(code/=0)return
  if(p%magnetic)then
   call pullback_molecular_magnetic(p%plan,v(:,:,:,:,2),hf,code)
   status=code
   if(code/=0)return
  endif
  n=3*product(p%nf);e(1:n)=reshape(ef,[n]);h(1:n)=0d0
  if(p%magnetic)h(1:n)=reshape(hf,[n])
  status=0
 end function
 integer(c_int) function sp_mc_predict(n,base,previous,guess) bind(C) result(status)
  integer(c_int),value::n
  real(c_double),intent(in)::base(n),previous(n)
  real(c_double),intent(out)::guess(n)
  real(c_double),allocatable::candidate(:)
  integer::i,code
  status=1
  if(n<1)return
  allocate(candidate(n),stat=code)
  status=2
  if(code/=0)return
  status=3
  do i=1,n
   if(.not.ieee_is_finite(base(i)).or..not.ieee_is_finite(previous(i)))return
   candidate(i)=base(i)+(base(i)-previous(i))
   if(.not.ieee_is_finite(candidate(i)))return
  enddo
  guess=candidate;status=0
 end function
 integer(c_int) function sp_mc_refine(n,base,guess,response,mixing,atol,rtol,next,report,converged) bind(C) result(status)
  integer(c_int),value::n
  real(c_double),intent(in)::base(n),guess(n),response(n)
  real(c_double),value::mixing,atol,rtol
  real(c_double),intent(inout)::next(n),report(3)
  integer(c_int),intent(out)::converged
  logical::ok
  integer::code
  call refine_molecular_endpoint(base,guess,response,mixing,atol,rtol,next,report,ok,code)
  converged=merge(1_c_int,0_c_int,ok);status=code
 end function
 integer(c_int) function sp_mc_gap(handle,pbase,presponse,mbase,mresponse,work) bind(C) result(status)
  type(c_ptr),value::handle
  real(c_double),intent(in)::pbase(*),presponse(*),mbase(*),mresponse(*)
  real(c_double),intent(out)::work(9)
  type(coupling_context),pointer::p
  real(c_double),allocatable::delta(:,:,:,:),mid(:,:,:,:)
  integer::n
  call c_f_pointer(handle,p);status=1
  if(p%next/=p%substeps+1)return
  n=3*product(p%nf);delta=reshape(presponse(1:n)-pbase(1:n),[3,p%nf])
  work(1)=product(p%hf)*sum(delta*p%average)
  work(2)=product(p%hf)*sum((p%guess-p%base)*p%average);work(3)=work(1)-work(2)
  mid=reshape(.5d0*(mbase(1:n)+mresponse(1:n)),[3,p%nf])
  work(4)=-product(p%hf)*sum(mid*(p%hr-p%hl))
  work(5)=-product(p%hf)*sum(p%mid_m*(p%hr-p%hl));work(6)=work(4)-work(5)
  work(7:9)=work(1:3)+work(4:6);status=0
 end function
end module

! Explicit real-molecule validation primitives. No time propagation or GS I/O.
module molecular_variational_probe
 use iso_c_binding
 use salmonpy_grid_response
 use salmonpy_grid_field,only:grid_potentials
 use salmonpy_self_coulomb
 use salmonpy_molecular_source_transfer
 implicit none
contains
 integer(c_int) function mv_projection(n,counts,origins,h,position,center,points,volumes,q,direction,P,predicted) &
  bind(C) result(status)
  integer(c_int),value::n
  integer(c_int),intent(in)::counts(3)
  real(c_double),intent(in)::origins(3,3,2),h(3),position(3),center(3),points(3,n),volumes(n),q(n)
  real(c_double),intent(in)::direction(3,counts(1),counts(2),counts(3))
  real(c_double),intent(inout)::P(3,counts(1),counts(2),counts(3)),predicted(2)
  real(c_double)::data(3,counts(1),counts(2),counts(3),2),potential,Ac(3)
  integer::i,code
  status=sp_grid_electric_response(0_c_int,n,counts,origins(:,:,1),h,position,center,points,volumes,q,q,1d0,P)
  if(status/=0)return
  predicted(1)=-product(h)*sum(P*direction)
  predicted(2)=0d0;data=0d0;data(:,:,:,:,1)=direction
  do i=1,n
   call grid_potentials(counts,origins,h,data,position,points(:,i)-center,potential,Ac,code)
   if(code/=0)then
    status=code;return
   endif
   predicted(2)=predicted(2)-q(i)*volumes(i)*potential
  enddo
 end function

 integer(c_int) function mv_fields(counts,h,E,Hdot) bind(C) result(status)
  integer(c_int),intent(in)::counts(3)
  real(c_double),intent(in)::h(3)
  real(c_double),intent(out)::E(3,counts(1),counts(2),counts(3)),Hdot(3,counts(1),counts(2),counts(3))
  integer::i,j,k,d,idx(3),upper(3),a
  real(c_double)::forward(3,3),v(3)
  do k=1,counts(3)
  do j=1,counts(2)
  do i=1,counts(1)
   E(:,i,j,k)=[.02d0,-.03d0,.015d0]
   do d=1,3
    E(d,i,j,k)=E(d,i,j,k)+.001d0*sin(.15d0*i+.10d0*j-.17d0*k+d)
   enddo
  enddo
  enddo
  enddo
  do k=1,counts(3)
  do j=1,counts(2)
  do i=1,counts(1)
   idx=[i,j,k];v=E(:,i,j,k);forward=0d0
   do a=1,3
    upper=idx;upper(a)=upper(a)+1
    if(upper(a)<=counts(a))forward(:,a)=E(:,upper(1),upper(2),upper(3))
    forward(:,a)=(forward(:,a)-v)/h(a)
   enddo
   Hdot(:,i,j,k)=-137.035999084d0*[forward(3,2)-forward(2,3), &
                                              forward(1,3)-forward(3,1),forward(2,1)-forward(1,2)]
  enddo
  enddo
  enddo
  status=0
 end function

 integer(c_int) function mv_frames(counts,frames,h,dt,E,Hdot,historyE,historyH) bind(C) result(status)
  integer(c_int),intent(in)::counts(3)
  integer(c_int),value::frames
  real(c_double),value::dt
  real(c_double),intent(in)::h(3),E(3,counts(1),counts(2),counts(3)),Hdot(3,counts(1),counts(2),counts(3))
  real(c_double),intent(out)::historyE(3,counts(1),counts(2),counts(3),frames)
  real(c_double),intent(out)::historyH(3,counts(1),counts(2),counts(3),frames)
  integer::n,d
  do n=1,frames
   historyE(:,:,:,:,n)=E
   historyH(:,:,:,:,n)=(n-1)*dt*Hdot
   do d=1,3
    historyH(d,:,:,:,n)=historyH(d,:,:,:,n)+.005d0*d
   enddo
  enddo
  status=0
 end function

 integer(c_int) function mv_self(counts,h,pref,pnow,background,total,drive,selfE,stats) bind(C) result(status)
  integer(c_int),intent(in)::counts(3)
  real(c_double),intent(in)::h(3)
  real(c_double),intent(in)::pref(3,0:counts(1)-1,0:counts(2)-1,0:counts(3)-1)
  real(c_double),intent(in)::pnow(3,0:counts(1)-1,0:counts(2)-1,0:counts(3)-1)
  real(c_double),intent(in)::background(3,0:counts(1)-1,0:counts(2)-1,0:counts(3)-1)
  real(c_double),intent(out)::total(3,0:counts(1)-1,0:counts(2)-1,0:counts(3)-1)
  real(c_double),intent(out)::drive(3,0:counts(1)-1,0:counts(2)-1,0:counts(3)-1)
  real(c_double),intent(out)::selfE(3,0:counts(1)-1,0:counts(2)-1,0:counts(3)-1),stats(6)
  type(self_coulomb_plan)::plan
  type(polarization_step)::s
  real(c_double),allocatable::delta(:,:,:,:),zero(:,:,:,:),trial(:,:,:,:)
  real(c_double)::f0,fp,fm,predicted,eps
  integer::code
  status=1;stats=0d0
  allocate(delta(3,0:counts(1)-1,0:counts(2)-1,0:counts(3)-1), &
   zero(3,0:counts(1)-1,0:counts(2)-1,0:counts(3)-1))
  delta=pnow-pref;zero=0d0;trial=zero
  call initialize_self_coulomb(plan,counts-1,h,48,code)
  if(code/=0)return
  call polarization_self_step(plan,zero,delta,1d0,s,code)
  if(code/=0)return
  selfE=s%field(2,:,:,:,:);total=background+selfE
  call polarization_coupling_energy(plan,delta,total,f0,drive,code)
  if(code/=0)return
  predicted=-product(h)*sum(delta*drive);eps=1d-3
  call polarization_coupling_energy(plan,(1d0+eps)*delta,total,fp,trial,code)
  if(code/=0)return
  call polarization_coupling_energy(plan,(1d0-eps)*delta,total,fm,trial,code)
  if(code/=0)return
  stats=[s%energy_change,f0,predicted,(fp-fm)/(2*eps)-predicted,maxval(abs(drive-background)),s%gauss_error]
  status=0
 end function

 integer(c_int) function mv_work(counts,h,dt,p0,p1,m0,m1,E,Hdot,full_current,stats) bind(C) result(status)
  integer(c_int),intent(in)::counts(3)
  real(c_double),intent(in)::h(3)
  real(c_double),value::dt
  real(c_double),intent(in)::p0(3,counts(1),counts(2),counts(3)),p1(3,counts(1),counts(2),counts(3))
  real(c_double),intent(in)::m0(3,counts(1),counts(2),counts(3)),m1(3,counts(1),counts(2),counts(3))
  real(c_double),intent(in)::E(3,counts(1),counts(2),counts(3)),Hdot(3,counts(1),counts(2),counts(3))
  real(c_double),intent(out)::full_current(3,counts(1),counts(2),counts(3)),stats(6)
  real(c_double),allocatable::M(:,:,:,:),Jm(:,:,:,:),Jp(:,:,:,:)
  real(c_double)::divj,before(3),value(3),volume
  integer::i,j,k,a,idx(3),lower(3)
  M=.5d0*(m0+m1);Jp=(p1-p0)/dt;Jm=M
  status=sp_grid_magnetization_current(counts,h,M,Jm)
  if(status/=0)return
  full_current=Jp+Jm;volume=product(h)
  stats=0d0;stats(1)=dt*volume*sum(Jp*E);stats(2)=dt*volume*sum(Jm*E)
  stats(3)=dt*volume*sum(full_current*E)
  stats(4)=-dt*volume*sum(M*Hdot)
  stats(5)=stats(2)-stats(4)
  do k=1,counts(3)
  do j=1,counts(2)
  do i=1,counts(1)
   idx=[i,j,k];divj=0d0
   do a=1,3
    lower=idx;lower(a)=lower(a)-1;before=0d0
    if(lower(a)>=1)before=Jm(:,lower(1),lower(2),lower(3))
    divj=divj+(Jm(a,i,j,k)-before(a))/h(a)
   enddo
   stats(6)=max(stats(6),abs(divj))
  enddo
  enddo
  enddo
 end function
 integer(c_int) function mv_transfer(counts,origins,h,dt,work_dt,p0,p1,current,ec,pc,jc,returned,stats) &
  bind(C) result(status)
  integer(c_int),intent(in)::counts(3)
  real(c_double),intent(in)::origins(3,3,2),h(3)
  real(c_double),value::dt,work_dt
  real(c_double),intent(in)::p0(3,counts(1),counts(2),counts(3)),p1(3,counts(1),counts(2),counts(3))
  real(c_double),intent(in)::current(3,counts(1),counts(2),counts(3))
  real(c_double),intent(in)::ec(3,0:16,0:16,0:16)
  real(c_double),intent(out)::pc(3,0:16,0:16,0:16),jc(3,0:16,0:16,0:16)
  real(c_double),intent(out)::returned(3,counts(1),counts(2),counts(3)),stats(7)
  type(molecular_source_transfer_plan)::plan
  real(c_double),allocatable::cp(:,:,:,:),cj(:,:,:,:),r0(:,:,:),r1(:,:,:),ef(:,:,:,:)
  real(c_double)::continuity
  integer::code
  call initialize_molecular_source_transfer(plan,counts,origins(:,:,1),h,[16,16,16], &
   [2.5d0,2.5d0,2.5d0],[-20d0,-20d0,-20d0],code)
  status=code
  if(code/=0)return
  call transfer_molecular_source(plan,p0,p1,current,dt,cp,cj,r0,r1,continuity,code)
  status=code
  if(code/=0)return
  call pullback_molecular_electric(plan,ec,ef,code)
  status=code
  if(code/=0)return
  pc=cp;jc=cj;returned=ef
  stats(1)=work_dt*product(h)*sum(current*ef)
  stats(2)=work_dt*2.5d0**3*sum(cj*ec)
  stats(3)=stats(1)-stats(2);stats(4)=continuity
  stats(5)=2.5d0**3*sum(r1-r0)
  stats(6)=product(h)*sum((p1-p0)*ef)
  stats(7)=2.5d0**3*sum(cp*ec)
 end function
 integer(c_int) function mv_corrected(counts,origins,h,dt,work_dt,fraction,pref,p0,p1,current,ec,returned,stats) &
  bind(C) result(status)
  integer(c_int),intent(in)::counts(3)
  real(c_double),intent(in)::origins(3,3,2),h(3)
  real(c_double),value::dt,work_dt,fraction
  real(c_double),intent(in)::pref(3,counts(1),counts(2),counts(3))
  real(c_double),intent(in)::p0(3,counts(1),counts(2),counts(3)),p1(3,counts(1),counts(2),counts(3))
  real(c_double),intent(in)::current(3,counts(1),counts(2),counts(3)),ec(3,0:16,0:16,0:16)
  real(c_double),intent(out)::returned(3,counts(1),counts(2),counts(3)),stats(6)
  type(molecular_source_transfer_plan)::plan
  real(c_double),allocatable::left(:,:,:,:),right(:,:,:,:),ef(:,:,:,:),cj(:,:,:,:)
  real(c_double)::work(4),continuity
  integer::code
  call initialize_molecular_source_transfer(plan,counts,origins(:,:,1),h,[16,16,16], &
   [2.5d0,2.5d0,2.5d0],[-20d0,-20d0,-20d0],code,48)
  status=code
  if(code/=0)return
  left=p0-pref+fraction*(p1-p0)
  right=p0-pref+(fraction+work_dt/dt)*(p1-p0)
  call couple_molecular_source(plan,left,right,current,work_dt,ec,cj,ef,work,continuity,code)
  status=code
  if(code/=0)return
  returned=ef;stats(1:4)=work;stats(5)=continuity
  stats(6)=work_dt*product(h)*sum(current*returned)-work(2)
 end function
end module

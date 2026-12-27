! Copyright 2026 SALMON developers. Apache-2.0.
! Positive-frequency TL/CL reference functions, atomic Gaussian units.
! KK is evaluated on [0,infinity), with its principal singularity subtracted.
module salmonpy_band_edge_optics
 use iso_c_binding
 use salmonpy_critical_point,only:cp_validate
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
contains
 integer(c_int) function sp_be_quadrature(n,x,w) bind(C) result(status)
  integer(c_int),value::n
  real(c_double),intent(out)::x(*),w(*)
  real(c_double)::z,old,p0,p1,p2,dp,pi
  integer::i,j,k
  status=1
  if(n<4.or.n>256)return
  pi=acos(-1d0)
  do i=1,(n+1)/2
   z=cos(pi*(real(i,c_double)-.25d0)/(real(n,c_double)+.5d0))
   do k=1,100
    p0=1d0;p1=z
    do j=2,n
     p2=((2d0*j-1d0)*z*p1-(j-1d0)*p0)/j
     p0=p1;p1=p2
    enddo
    dp=n*(z*p1-p0)/(z*z-1d0)
    old=z;z=z-p1/dp
    if(abs(z-old)<4d0*epsilon(z))exit
   enddo
   if(k>100)return
   x(i)=-z;x(n+1-i)=z
   w(i)=2d0/((1d0-z*z)*dp*dp);w(n+1-i)=w(i)
  enddo
  status=0
 end function

 subroutine above(kind,n,p,e,g,dg)
  integer,intent(in)::kind,n
  real(c_double),intent(in)::p(*),e
  real(c_double),intent(out)::g,dg
  real(c_double)::a,r,c,d,dd,l,dl,u,v,f,df,k
  integer::j
  g=0d0;dg=0d0
  if(e<=p(2))return
  l=0d0;dl=0d0
  do j=1,n
   a=p(3*j);r=p(3*j+1);c=p(3*j+2)
   d=(e*e-r*r)**2+c*c*e*e
   dd=4d0*e*(e*e-r*r)+2d0*c*c*e
   k=a*r*c
   if(kind==0)then
    u=e-p(2)
    g=g+k*u*u/d
    dg=dg+k*(2d0*u*d-u*u*dd)/(d*d)
   else
    l=l+k*e*e/d
    dl=dl+k*(2d0*e*d-e*e*dd)/(d*d)
   endif
  enddo
  if(kind==1)then
   u=e-p(2);v=p(3*n+3)**2
   f=u*u/(u*u+v);df=2d0*u*v/(u*u+v)**2
   g=f*l;dg=df*l+f*dl
  endif
 end subroutine

 subroutine join_point(kind,n,p,join,at_join,status)
  integer,intent(in)::kind,n
  real(c_double),intent(in)::p(*)
  real(c_double),intent(out)::join,at_join
  integer,intent(out)::status
  real(c_double)::left,right,middle,g,dg,eu,delta
  integer::j
  status=0;join=p(2);at_join=0d0
  eu=p(3*n+4)
  if(kind==0.or.eu==0d0)return
  delta=max(1d-12,abs(p(2))*1d-10)
  left=p(2)+delta;right=left
  do j=1,256
   call above(kind,n,p,right,g,dg)
   if(g>0d0)then
    if(dg/g<=1d0/eu)exit
   endif
   left=right;delta=delta*1.3d0;right=p(2)+delta
  enddo
  if(j>256)then
   status=1;return
  endif
  do j=1,80
   middle=.5d0*(left+right)
   call above(kind,n,p,middle,g,dg)
   if(g>0d0)then
    if(dg/g>1d0/eu)then
     left=middle
    else
     right=middle
    endif
   else
    left=middle
   endif
  enddo
  join=.5d0*(left+right)
  call above(kind,n,p,join,at_join,dg)
 end subroutine

 subroutine value_slope(kind,n,p,e,join,gj,g,dg)
  integer,intent(in)::kind,n
  real(c_double),intent(in)::p(*),e,join,gj
  real(c_double),intent(out)::g,dg
  if(kind==1.and.p(3*n+4)>0d0.and.e<join)then
   g=gj*exp((e-join)/p(3*n+4));dg=g/p(3*n+4)
  else
   call above(kind,n,p,e,g,dg)
  endif
 end subroutine

 integer(c_int) function sp_be_eval(kind,n,nw,nq,p,e,x,w,out,join) bind(C) result(status)
  integer(c_int),value::kind,n,nw,nq
  real(c_double),intent(in)::p(*),e(*),x(*),w(*)
  complex(c_double_complex),intent(out)::out(*)
  real(c_double),intent(out)::join
  real(c_double),allocatable::edges(:),node(:),weight(:),gn(:)
  real(c_double)::gj,top,r,c,v,tmp,left,right,g,dg,ge,dge,kernel,total,scale,t,pi
  integer::i,j,k,s,ne,nn,ios
  status=1;join=0d0
  if(kind<0.or.kind>1.or.n<1.or.nw<1.or.nq<4.or.nq>256)return
  if(n>(huge(n)-8)/8)return
  if(int(nq,c_int64_t)*int(8*n+8,c_int64_t)>huge(n))return
  do i=1,3*n+4
   if(.not.ieee_is_finite(p(i)))then
    status=4;return
   endif
  enddo
  if(p(1)<=0d0.or.p(2)<0d0.or.p(3*n+4)<0d0)return
  if(kind==0.and.p(3*n+4)/=0d0)return
  if(kind==1.and.p(3*n+3)<=0d0)return
  do j=1,n
   if(p(3*j)<=0d0.or.p(3*j+1)<=0d0.or.p(3*j+2)<=0d0)return
  enddo
  do i=1,nw
   if(.not.ieee_is_finite(e(i)))then
    status=4;return
   endif
   if(e(i)<=0d0)return
  enddo
  do i=1,nq
   if(.not.ieee_is_finite(x(i)).or..not.ieee_is_finite(w(i)))then
    status=4;return
   endif
   if(abs(x(i))>=1d0.or.w(i)<=0d0)return
  enddo
  call join_point(kind,n,p,join,gj,ios)
  if(ios/=0)return
  allocate(edges(8*n+8),node(nq*(8*n+8)),weight(nq*(8*n+8)),gn(nq*(8*n+8)),stat=ios)
  if(ios/=0)then
   status=3;return
  endif
  ne=3;edges(1)=0d0;edges(2)=p(2);edges(3)=join
  top=max(join,p(2))
  do j=1,n
   r=p(3*j+1);c=p(3*j+2)
   do k=-3,3
    ne=ne+1;edges(ne)=max(0d0,r+k*c)
   enddo
   top=max(top,r+3d0*c)
  enddo
  top=2d0*max(top,1d-4)
  ne=ne+1;edges(ne)=top
  do i=2,ne
   tmp=edges(i);j=i-1
   do while(j>=1)
    if(edges(j)<=tmp)exit
    edges(j+1)=edges(j);j=j-1
   enddo
   edges(j+1)=tmp
  enddo
  nn=0
  do s=1,ne-1
   left=edges(s);right=edges(s+1)
   if(right<=left)cycle
   do k=1,nq
    nn=nn+1;node(nn)=.5d0*((right-left)*x(k)+right+left)
    weight(nn)=.5d0*(right-left)*w(k)
   enddo
  enddo
  scale=top
  do k=1,nq
   t=.5d0*(x(k)+1d0)
   nn=nn+1;node(nn)=top+scale*t/(1d0-t)
   weight(nn)=.5d0*w(k)*scale/(1d0-t)**2
  enddo
  do j=1,nn
   call value_slope(kind,n,p,node(j),join,gj,gn(j),dg)
   if(.not.ieee_is_finite(gn(j)))then
    status=4;return
   endif
  enddo
  pi=acos(-1d0)
  do i=1,nw
   call value_slope(kind,n,p,e(i),join,gj,ge,dge)
   total=0d0
   do j=1,nn
    if(abs(node(j)-e(i))<=1d-9*max(1d0,e(i)))then
     kernel=dge/(2d0*e(i))
    else
     kernel=(gn(j)-ge)/((node(j)-e(i))*(node(j)+e(i)))
    endif
    total=total+weight(j)*kernel
   enddo
   v=p(1)+2d0*total/pi
   if(.not.ieee_is_finite(v).or..not.ieee_is_finite(ge))then
    status=4;return
   endif
   out(i)=cmplx(v,ge/e(i),kind=c_double)
  enddo
  status=0
 end function

 integer(c_int) function sp_be_residual(n,mode,floor,target,model,r,stats) bind(C) result(status)
  integer(c_int),value::n,mode
  real(c_double),value::floor
  complex(c_double_complex),intent(in)::target(*),model(*)
  real(c_double),intent(out)::r(*),stats(3)
  real(c_double)::a,b,scale,ss,tt,delta
  integer::i
  status=1;stats=0d0
  if(n<1.or.mode<0.or.mode>1)return
  if(.not.ieee_is_finite(floor).or.floor<=0d0)return
  ss=0d0;tt=0d0
  do i=1,n
   a=real(target(i),c_double);b=aimag(target(i));scale=max(1d0,abs(target(i)))
   if(.not.ieee_is_finite(a).or..not.ieee_is_finite(b))return
   if(mode==1.and.b<0d0)return
   r(i)=(real(model(i),c_double)-a)/scale
   if(mode==1)then
    r(n+i)=log((aimag(model(i))+floor)/(b+floor))
   else
    r(n+i)=(aimag(model(i))-b)/max(floor,abs(b))
   endif
   if(.not.ieee_is_finite(r(i)).or..not.ieee_is_finite(r(n+i)))return
   delta=abs(model(i)-target(i));ss=ss+delta*delta;tt=tt+abs(target(i))**2
   if(.not.ieee_is_finite(ss).or..not.ieee_is_finite(tt))return
   stats(2)=max(stats(2),delta/scale)
   stats(3)=max(stats(3),abs(aimag(model(i))-b))
  enddo
  stats(1)=sqrt(ss/max(tt,tiny(tt)))
  if(.not.ieee_is_finite(stats(1)))return
  status=0
 end function
 integer(c_int) function sp_be_region(n,omega,limit,target,model,stats) bind(C) result(status)
  integer(c_int),value::n
  real(c_double),value::limit
  real(c_double),intent(in)::omega(*)
  complex(c_double_complex),intent(in)::target(*),model(*)
  real(c_double),intent(out)::stats(5)
  integer::i
  real(c_double)::a,b,error
  status=1;stats=0d0
  if(n<1.or..not.ieee_is_finite(limit).or.limit<=0d0)return
  do i=1,n
   a=aimag(target(i));b=aimag(model(i));error=abs(a-b)
   if(.not.ieee_is_finite(omega(i)).or..not.ieee_is_finite(a).or..not.ieee_is_finite(b))return
   if(omega(i)<=limit)then
    stats(1)=max(stats(1),abs(a));stats(2)=max(stats(2),abs(b))
    stats(3)=max(stats(3),error);stats(5)=stats(5)+1d0
   else
    stats(4)=max(stats(4),error)
   endif
  enddo
  status=0
 end function
 ! Causal dispersive susceptibility, chi(t)=2/pi integral eps2(w) sin(w*t) dw.
 ! P(t)=1/(4*pi) integral chi(t-s) E(s) ds. Background epsilon_inf is separate.
 ! Explicit finite cutoff; tail bound excludes quadrature/discretization error.
 integer(c_int) function sp_be_impulse(kind,n,nt,nq,panels,p,t,cutoff,x,w,out,tail) bind(C) result(status)
  integer(c_int),value::kind,n,nt,nq,panels
  real(c_double),value::cutoff
  real(c_double),intent(in)::p(*),t(*),x(*),w(*)
  real(c_double),intent(out)::out(*),tail
  real(c_double)::join,gj,g,dg,energy,width,center,total,coefficient,pi,probe(1)
  complex(c_double_complex)::checked(1)
  integer::i,j,k
  status=1;tail=0d0
  if(nt<1.or.panels<1)return
  if(.not.ieee_is_finite(cutoff))return
  if(cutoff<=0d0)return
  probe(1)=1d0
  status=sp_be_eval(kind,n,1,nq,p,probe,x,w,checked,join)
  if(status/=0)return
  status=1
  if(cutoff<2d0*max(p(2),join))return
  coefficient=0d0
  do j=1,n
   if(cutoff<2d0*p(3*j+1))return
   coefficient=coefficient+p(3*j)*p(3*j+1)*p(3*j+2)
  enddo
  do i=1,nt
   if(.not.ieee_is_finite(t(i)))return
  enddo
  call join_point(kind,n,p,join,gj,status)
  if(status/=0)return
  pi=acos(-1d0)
  ! For w>=cutoff>=2*resonances, eps2(w)<=16/9 * coefficient/w**3.
  tail=16d0*coefficient/(9d0*pi*cutoff*cutoff)
  width=cutoff/real(panels,c_double)
  do i=1,nt
   out(i)=0d0
   if(t(i)<=0d0)cycle
   total=0d0
   do j=1,panels
    center=(real(j,c_double)-.5d0)*width
    do k=1,nq
     energy=center+.5d0*width*x(k)
     call value_slope(kind,n,p,energy,join,gj,g,dg)
     total=total+w(k)*g*sin(energy*t(i))/energy
    enddo
   enddo
   out(i)=total*width/pi
   if(.not.ieee_is_finite(out(i)))then
    status=4;return
   endif
  enddo
  if(.not.ieee_is_finite(tail))then
   status=4;return
  endif
  status=0
 end function
 ! Real symmetrization: [R(s)+conjg(R(conjg(s)))]/2, s=-i*w.
 ! Each input pole produces one real second-order term, without pair matching.
 integer(c_int) function sp_be_rational(n,p,r,constant,eps,terms,background) bind(C) result(status)
  integer(c_int),value::n
  complex(c_double_complex),intent(in)::p(*),r(*),constant
  real(c_double),value::eps
  real(c_double),intent(out)::terms(4,*),background
  integer::j
  status=1
  if(n<1)return
  if(.not.ieee_is_finite(eps))return
  if(.not.ieee_is_finite(real(constant)).or..not.ieee_is_finite(aimag(constant)))return
  background=eps+real(constant,c_double)
  if(background<=0d0.or..not.ieee_is_finite(background))return
  do j=1,n
   if(.not.ieee_is_finite(real(p(j))).or..not.ieee_is_finite(aimag(p(j))).or. &
      .not.ieee_is_finite(real(r(j))).or..not.ieee_is_finite(aimag(r(j))))return
   if(real(p(j))>=0d0)return
   terms(1,j)=-real(r(j)*conjg(p(j)),c_double)
   terms(2,j)=real(r(j),c_double)
   terms(3,j)=abs(p(j))
   terms(4,j)=-2d0*real(p(j),c_double)
   if(.not.ieee_is_finite(terms(1,j)).or..not.ieee_is_finite(terms(2,j)).or. &
      .not.ieee_is_finite(terms(3,j)).or..not.ieee_is_finite(terms(4,j)))return
  enddo
  status=0
 end function

 ! Add r/(s+q), r>=0: nonnegative absorption r*w/(q*q+w*w).
 ! Required strength covers supplied samples and exact low/high-frequency limits.
 integer(c_int) function sp_be_repair(n,terms,nw,w,q,strength,correction) bind(C) result(status)
  integer(c_int),value::n,nw
  real(c_double),intent(in)::terms(4,*),w(*)
  real(c_double),value::q
  real(c_double),intent(out)::strength,correction(4)
  real(c_double)::slope,leading,a,b,o,g,im,value,den
  integer::i,j,k
  status=1;strength=0d0
  if(n<1.or.nw<1)return
  if(.not.ieee_is_finite(q))return
  if(q<=0d0)return
  slope=0d0;leading=0d0
  do j=1,n
   do k=1,4
    if(.not.ieee_is_finite(terms(k,j)))return
   enddo
   a=terms(1,j);b=terms(2,j);o=terms(3,j);g=terms(4,j)
   if(o<=0d0.or.g<=0d0)return
   slope=slope+(a*g-b*o*o)/(o**4)
   leading=leading+b
  enddo
  if(.not.ieee_is_finite(slope).or..not.ieee_is_finite(leading))return
  strength=max(0d0,-leading,-q*q*slope)
  do i=1,nw
   if(.not.ieee_is_finite(w(i)))return
   if(w(i)<=0d0)return
   im=0d0
   do j=1,n
    a=terms(1,j);b=terms(2,j);o=terms(3,j);g=terms(4,j)
    den=(o*o-w(i)*w(i))**2+(g*w(i))**2
    im=im+w(i)*(a*g-b*(o*o-w(i)*w(i)))/den
   enddo
   value=-im*(q*q+w(i)*w(i))/w(i)
   if(.not.ieee_is_finite(value))return
   strength=max(strength,value)
  enddo
  if(.not.ieee_is_finite(strength))return
  strength=strength*(1d0+1d-8)
  correction=[strength*q,strength,q,2d0*q]
  do k=1,4
   if(.not.ieee_is_finite(correction(k)))return
  enddo
  status=0
 end function

 integer(c_int) function sp_be_cp_impulse(n,a,b,o,g,nt,t,out) bind(C) result(status)
  integer(c_int),value::n,nt
  real(c_double),intent(in)::a(*),b(*),o(*),g(*),t(*)
  real(c_double),intent(out)::out(*)
  complex(c_double_complex)::z,part,centre,delta
  integer::i,j,checked
  real(c_double)::d,total
  status=1
  if(n<1.or.nt<1)return
  call cp_validate(n,a(1:n),b(1:n),o(1:n),g(1:n),1d0,checked)
  if(checked/=0)then
   status=checked;return
  endif
  do i=1,nt
   if(.not.ieee_is_finite(t(i)))return
   total=0d0
   if(t(i)>=0d0)then
    do j=1,n
     d=g(j)*g(j)/4d0-o(j)*o(j)
     if(.not.ieee_is_finite(d))then
      status=4;return
     endif
     if(abs(d)<=64d0*epsilon(1d0)*max(g(j)*g(j)/4d0,o(j)*o(j)))then
      part=exp(-g(j)*t(i)/2d0)*(b(j)+(a(j)-b(j)*g(j)/2d0)*t(i))
     else
      z=sqrt(cmplx(d,0d0,c_double))
      centre=-g(j)/2d0
      delta=(a(j)-b(j)*g(j)/2d0)/z
      part=.5d0*(b(j)+delta)*exp((centre+z)*t(i)) &
          +.5d0*(b(j)-delta)*exp((centre-z)*t(i))
     endif
     total=total+real(part,c_double)
    enddo
   endif
   if(.not.ieee_is_finite(total))then
    status=4;return
   endif
   out(i)=total
  enddo
  status=0
 end function
 ! Pack conjugate Laplace samples and subtract the instantaneous background.
 integer(c_int) function sp_be_samples(n,w,target,eps,points,values) bind(C) result(status)
  integer(c_int),value::n
  real(c_double),intent(in)::w(*)
  complex(c_double_complex),intent(in)::target(*)
  real(c_double),value::eps
  complex(c_double_complex),intent(out)::points(*),values(*)
  integer::i
  status=1
  if(n<2.or.n>huge(n)/2)return
  if(.not.ieee_is_finite(eps))return
  do i=1,n
   if(.not.ieee_is_finite(w(i)))return
   if(w(i)<=0d0)return
   if(.not.ieee_is_finite(real(target(i))).or..not.ieee_is_finite(aimag(target(i))))return
   points(i)=cmplx(0d0,-w(i),c_double)
   points(n+i)=conjg(points(i))
   values(i)=target(i)-eps
   if(.not.ieee_is_finite(real(values(i))).or..not.ieee_is_finite(aimag(values(i))))return
   values(n+i)=conjg(values(i))
  enddo
  status=0
 end function
end module

"""Manual Fortran checks of isolated exchange, ordinary ACE and Libxc B3LYP variants.

No molecular GS is computed. Optional SALMON build checks use synthetic orbitals
and the existing isolated FT Poisson path, not mandatory physical-reproduction CI.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

CORE_TEST = r'''program check_isolated
 use iso_c_binding
 use exx_isolated
 use exx_ace
 use hybrid_semilocal,only:b3lyp_semilocal_evaluate,b3lyp_spin_semilocal_evaluate
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf,ieee_quiet_nan
 implicit none
 integer,parameter::ng=4,no=2
 complex(8)::u(ng,no),v(ng,no),w(ng,no),ref(ng,no),z(ng,no),a(ng,no),b(ng,no),vv(ng,no)
 complex(8)::partial(ng,no),joined(ng,no)
 complex(8)::one(ng,1),onew(ng,1),x(ng,no,1),y(ng,no,1)
 character(8)::variant
 real(8)::rp(ng),sp(ng),ee(ng),vp(ng),vs0(ng),epv(ng),emv(ng),tmp
 real(8)::g(ng,ng),occ(no),dv,e,ep,em,der,h,err,den,rho(ng),sig(ng),eps(ng),vr(ng),vs(ng),frac
 type(s_exx_ace)::ace,old
 integer::i,j,k,l,s,fail_mode,poisson_calls,lda_mode,lda_calls,complex_calls,complex_failure
 fail_mode=0;poisson_calls=0;dv=.3d0;occ=[1d0,.7d0]
 do j=1,ng
 do i=1,ng
 g(i,j)=1d0/sqrt(1d0+real((i-j)**2,8))
 enddo
 enddo
 do j=1,no
 do i=1,ng
 u(i,j)=cmplx(sin(real(i*j,8)),.2d0*cos(real(i+j,8)),8)
 v(i,j)=cmplx(cos(real(2*i+j,8)),sin(real(i-j,8)),8)
 enddo
 enddo
 u(:,1)=u(:,1)/sqrt(sum(abs(u(:,1))**2)*dv)
 u(:,2)=u(:,2)-u(:,1)*sum(conjg(u(:,1))*u(:,2))*dv
 u(:,2)=u(:,2)/sqrt(sum(abs(u(:,2))**2)*dv)
 call isolated_exchange_action(u,occ,v,dv,.2d0,w,s,solve)
 if(s/=0)stop 1
 ref=0d0
 do j=1,no
 do k=1,no
 do i=1,ng
 do l=1,ng
 ref(i,j)=ref(i,j)-.2d0*occ(k)*u(i,k)*g(i,l)*conjg(u(l,k))*v(l,j)*dv
 enddo
 enddo
 enddo
 enddo
 if(maxval(abs(ref-w))>2d-13)stop 2
 poisson_calls=0
 call isolated_exchange_action(u,occ,u,dv,.2d0,a,s,solve)
 if(s/=0.or.poisson_calls/=8)stop 30
 poisson_calls=0
 call isolated_exchange_refresh(u,occ,dv,.2d0,ace,e,s,solve)
 if(s/=0)stop 3
 if(poisson_calls/=4)stop 31
 print *,'Poisson real solves, complex two-orbital refresh: full=8, Hermitian=',poisson_calls
 joined=0d0
 do k=0,3
 partial=0d0
 call isolated_exchange_occupied(u,occ,dv,.2d0,partial,s,solve,rank=k,rank_count=4,threads=2)
 if(s/=0)stop 50
 joined=joined+partial
 enddo
 if(maxval(abs(joined-a))>2d-13)stop 51
 print *,'PASS: four pair partitions and two OMP threads match full occupied action'
 x(:,:,1)=u;call exx_ace_apply(ace,x,y,s)
 if(s/=0.or.maxval(abs(y(:,:,1)-a))>2d-12)stop 4
 ! Unequal occupations, real orbitals and zero-weight sources.
 tmp=0d0
 do j=1,no
 tmp=tmp+.5d0*occ(j)*real(sum(conjg(u(:,j))*a(:,j)))*dv
 enddo
 if(abs(tmp-e)>2d-13)stop 32
 do j=1,no
 vv(:,j)=u(:,j)*exp(cmplx(0d0,.37d0*j,8))
 enddo
 ep=0d0
 call isolated_exchange_refresh(vv,occ,dv,.2d0,old,ep,s,solve)
 if(s/=0.or.abs(ep-e)>2d-13)stop 33
 x(:,:,1)=v
 call exx_ace_apply(ace,x,y,s);z=y(:,:,1)
 call exx_ace_apply(old,x,y,s)
 if(s/=0.or.maxval(abs(z-y(:,:,1)))>2d-12)stop 34
 vv=cmplx(real(u),0d0,8)
 call isolated_exchange_action(vv,occ,vv,dv,.2d0,z,s,solve)
 poisson_calls=0
 call isolated_exchange_occupied(vv,occ,dv,.2d0,w,s,solve)
 if(s/=0.or.poisson_calls/=3.or.maxval(abs(w-z))>2d-13)stop 35
 print *,'Poisson real solves, real two-orbital refresh: full=8, Hermitian=',poisson_calls
 call isolated_exchange_action(u,[1d0,0d0],u,dv,.2d0,z,s,solve)
 call isolated_exchange_occupied(u,[1d0,0d0],dv,.2d0,w,s,solve)
 if(s/=0.or.maxval(abs(w-z))>2d-13)stop 36
 call isolated_exchange_occupied(u,[0d0,1d0],dv,.2d0,w,s,solve)
 call isolated_exchange_action(u,[0d0,1d0],u,dv,.2d0,z,s,solve)
 if(s/=0.or.maxval(abs(w-z))>2d-13)stop 37
 poisson_calls=0
 call isolated_exchange_occupied(u,occ,dv,0d0,w,s,solve)
 if(s/=0.or.poisson_calls/=0.or.any(w/=0d0))stop 38
 call isolated_exchange_action(u,occ,v,dv,.2d0,b,s,solve)
 err=abs(sum(conjg(u)*b)*dv-conjg(sum(conjg(v)*a)*dv))
 if(err>2d-12)stop 5
 h=1d-5
 vv=u+h*v;call isolated_exchange_refresh(vv,occ,dv,.2d0,old,ep,s,solve)
 vv=u-h*v;call isolated_exchange_refresh(vv,occ,dv,.2d0,old,em,s,solve)
 der=0d0
 do j=1,no
 der=der+2d0*occ(j)*real(sum(conjg(v(:,j))*a(:,j)))*dv
 enddo
 if(abs((ep-em)/(2*h)-der)>1d-9)stop 6
 one(:,1)=u(:,1)
 call isolated_exchange_action(one,[1d0],one,dv,1d0,onew,s,solve)
 den=.5d0*sum(abs(one(:,1))**2*matmul(g,abs(one(:,1))**2))*dv**2
 if(abs(.5d0*real(sum(conjg(one)*onew))*dv+den)>2d-13)stop 7
 old=ace
 do k=1,4
 fail_mode=k;poisson_calls=0;ep=e
 call isolated_exchange_refresh(u,occ,dv,.2d0,ace,ep,s,solve)
 if(s==0.or.any(ace%factors/=old%factors).or.ep/=e)stop 8
 enddo
 w=b
 fail_mode=2
 call isolated_exchange_action(u,occ,v,dv,.2d0,w,s,solve)
 if(s==0.or.any(w/=b))stop 9
 fail_mode=0
 rho=[.1d0,.3d0,.8d0,1.2d0];sig=[.02d0,.01d0,.03d0,.05d0]
 do k=1,3
 if(k==1)then
 call b3lyp_semilocal_evaluate(rho,sig,eps,vr,vs,frac,s,'b3lyp')
 else if(k==2)then
 call b3lyp_semilocal_evaluate(rho,sig,eps,vr,vs,frac,s,'b3lyp3')
 else
 call b3lyp_semilocal_evaluate(rho,sig,eps,vr,vs,frac,s,'b3lyp5')
 endif
 if(s/=0.or.abs(frac-.2d0)>1d-14)stop 10
 select case(k)
 case(1);variant='b3lyp'
 case(2);variant='b3lyp3'
 case(3);variant='b3lyp5'
 end select
 vp=vr;vs0=vs
 do j=1,ng
 rp=rho;rp(j)=rp(j)+h
 call b3lyp_semilocal_evaluate(rp,sig,epv,vr,vs,frac,s,trim(variant))
 if(s/=0)stop 11
 rp=rho;rp(j)=rp(j)-h
 call b3lyp_semilocal_evaluate(rp,sig,emv,vr,vs,frac,s,trim(variant))
 if(s/=0)stop 12
 if(abs((epv(j)*(rho(j)+h)-emv(j)*(rho(j)-h))/(2*h)-vp(j))>2d-8)stop 13
 sp=sig;sp(j)=sp(j)+h
 call b3lyp_semilocal_evaluate(rho,sp,epv,vr,vs,frac,s,trim(variant))
 sp=sig;sp(j)=sp(j)-h
 call b3lyp_semilocal_evaluate(rho,sp,emv,vr,vs,frac,s,trim(variant))
 if(abs((epv(j)-emv(j))*rho(j)/(2*h)-vs0(j))>2d-8)stop 14
 enddo
 enddo
 fail_mode=3
 call isolated_exchange_action(u,occ,v,dv,.2d0,w,s,solve)
 if(s==0.or.any(w/=b))stop 15
 fail_mode=0
 call test_lda_start()
 call test_spinor_exchange()
 call test_spin_semilocal()
 print *,'PASS: isolated action, ACE, Hermiticity, energy derivative, cancellation, failure preservation, B3LYP variants'
contains
 subroutine test_spin_semilocal()
 real(8)::r(2,ng),sg(3,ng),en(ng),v(2,ng),vg(3,ng),xp(ng),xm(ng),vwork(2,ng),gwork(3,ng)
 real(8)::rr(2,ng),ss(3,ng),fraction,e0(ng),v0(ng),s0(ng),vr_saved(2,ng),vg_saved(3,ng)
 character(8)::name
 integer::variant,j,component,status
 do variant=1,3
 select case(variant)
 case(1);name='b3lyp'
 case(2);name='b3lyp3'
 case(3);name='b3lyp5'
 end select
 r(1,:)=rho/2d0;r(2,:)=rho/2d0
 sg(1,:)=sig/4d0;sg(2,:)=sig/4d0;sg(3,:)=sig/4d0
 call b3lyp_spin_semilocal_evaluate(r,sg,en,v,vg,fraction,status,trim(name))
 if(status/=0.or.abs(fraction-.2d0)>1d-14)stop 100
 call b3lyp_semilocal_evaluate(rho,sig,e0,v0,s0,fraction,status,trim(name))
 if(status/=0.or.maxval(abs(en-e0))>3d-12)stop 101
 if(maxval(abs(v(1,:)-v0))>3d-12.or.maxval(abs(v(2,:)-v0))>3d-12)stop 102
 if(maxval(abs(sum(vg,dim=1)/4d0-s0))>3d-12)stop 103
 r(1,:)=rho*.6d0;r(2,:)=rho*.4d0
 sg(1,:)=.014d0;sg(2,:)=.003d0;sg(3,:)=.025d0
 call b3lyp_spin_semilocal_evaluate(r,sg,en,v,vg,fraction,status,trim(name))
 if(status/=0)stop 104
 vr_saved=v;vg_saved=vg
 do j=1,ng
 do component=1,2
 rr=r;rr(component,j)=rr(component,j)+1d-6
 call b3lyp_spin_semilocal_evaluate(rr,sg,xp,vwork,gwork,fraction,status,trim(name))
 if(status/=0)stop 105
 rr=r;rr(component,j)=rr(component,j)-1d-6
 call b3lyp_spin_semilocal_evaluate(rr,sg,xm,vwork,gwork,fraction,status,trim(name))
 if(status/=0)stop 106
 if(abs((xp(j)*(sum(r(:,j))+1d-6)-xm(j)*(sum(r(:,j))-1d-6))/2d-6-vr_saved(component,j))>2d-8)stop 107
 enddo
 do component=1,3
 ss=sg;ss(component,j)=ss(component,j)+1d-6
 call b3lyp_spin_semilocal_evaluate(r,ss,xp,vwork,gwork,fraction,status,trim(name))
 if(status/=0)stop 108
 ss=sg;ss(component,j)=ss(component,j)-1d-6
 call b3lyp_spin_semilocal_evaluate(r,ss,xm,vwork,gwork,fraction,status,trim(name))
 if(status/=0)stop 109
 if(abs((xp(j)-xm(j))*sum(r(:,j))/2d-6-vg_saved(component,j))>2d-8)stop 110
 enddo
 enddo
 ! Failed evaluations do not overwrite any output.
 xp=en;vwork=v;gwork=vg;ss=sg;ss(3,ng)=ieee_value(0d0,ieee_positive_inf)
 call b3lyp_spin_semilocal_evaluate(r,ss,en,v,vg,fraction,status,trim(name))
 if(status==0.or.any(en/=xp).or.any(v/=vwork).or.any(vg/=gwork))stop 111
 enddo
 print *,'PASS: B3LYP/VWN3/VWN5 spin-density derivatives and unpolarized controls'
 end subroutine
 subroutine test_spinor_exchange()
 complex(8)::su(2*ng,no),sv(2*ng,no),sw(2*ng,no),sr(2*ng,no),part(2*ng,no),summed(2*ng,no)
 complex(8)::rotated(2*ng,no),expected(2*ng,no),axis(2*ng,no),y3(2*ng,no,1),x3(2*ng,no,1)
 complex(8)::plus(2*ng,no),minus(2*ng,no)
 type(s_exx_ace)::spin_ace,other
 type(s_isolated_lda_report)::start_report
 real(8)::start_weights(no),start_energy
 real(8)::energy,eplus,eminus,expected_derivative,theta,angle
 integer::i,j,k,l,component,other_component,status,rank
 do j=1,no
 do i=1,2*ng
 su(i,j)=cmplx(sin(.37d0*i*j),cos(.21d0*(i+j)),8)
 sv(i,j)=cmplx(cos(.17d0*i*j),sin(.31d0*(i+j)),8)
 enddo
 enddo
 su(:,1)=su(:,1)/sqrt(sum(abs(su(:,1))**2)*dv)
 su(:,2)=su(:,2)-su(:,1)*sum(conjg(su(:,1))*su(:,2))*dv
 su(:,2)=su(:,2)/sqrt(sum(abs(su(:,2))**2)*dv)
 call isolated_exchange_action(su,occ,su,dv,.2d0,sw,status,solve,spin_components=2)
 if(status/=0)stop 80
 ! Full independent spin-density-matrix expression, including cross-spin terms.
 sr=0d0
 do j=1,no
 do k=1,no
 do component=0,1
 do other_component=0,1
 do i=1,ng
 do l=1,ng
 sr(component*ng+i,j)=sr(component*ng+i,j)-.2d0*occ(k)*su(component*ng+i,k)* &
                      g(i,l)*conjg(su(other_component*ng+l,k))*su(other_component*ng+l,j)*dv
 enddo
 enddo
 enddo
 enddo
 enddo
 enddo
 if(maxval(abs(sw-sr))>2d-13)stop 81
 summed=0d0
 do rank=0,3
 call isolated_exchange_occupied(su,occ,dv,.2d0,part,status,solve,rank=rank,rank_count=4,threads=2,spin_components=2)
 if(status/=0)stop 82
 summed=summed+part
 enddo
 if(maxval(abs(summed-sr))>2d-13)stop 83
 ! Two real diagonals and one complex off-diagonal share the same pair order.
 poisson_calls=0;split_count: block
 integer::split
 call isolated_exchange_occupied(su,occ,dv,.2d0,part,status,solve,spin_components=2)
 split=poisson_calls
 if(status/=0.or.split/=4.or.maxval(abs(part-sr))>2d-13)stop 120
 poisson_calls=0;complex_calls=0;complex_failure=0
 call isolated_exchange_occupied(su,occ,dv,.2d0,part,status,solve,spin_components=2,solve_complex=solve_pair)
 if(status/=0.or.poisson_calls/=2.or.complex_calls/=1.or.maxval(abs(part-sr))>2d-13)stop 121
 print *,'PASS: spinor solves split, fused',split,poisson_calls+complex_calls
 do complex_failure=1,3
 part=sr
 call isolated_exchange_occupied(su,occ,dv,.2d0,part,status,solve,spin_components=2,solve_complex=solve_pair)
 if(status==0.or.any(part/=sr))stop 122
 enddo
 complex_failure=0
 end block split_count
 energy=0d0
 call isolated_exchange_refresh(su,occ,dv,.2d0,spin_ace,energy,status,solve,spin_components=2)
 if(status/=0)stop 84
 x3(:,:,1)=su
 call exx_ace_apply(spin_ace,x3,y3,status)
 if(status/=0.or.maxval(abs(y3(:,:,1)-sr))>2d-12)stop 85
 ! A global spin rotation must rotate the action and preserve energy.
 theta=.37d0;angle=.21d0
 rotated(:ng,:)=cos(theta)*su(:ng,:)+sin(theta)*exp(cmplx(0d0,angle,8))*su(ng+1:,:)
 rotated(ng+1:,:)=-sin(theta)*exp(cmplx(0d0,-angle,8))*su(:ng,:)+cos(theta)*su(ng+1:,:)
 expected(:ng,:)=cos(theta)*sr(:ng,:)+sin(theta)*exp(cmplx(0d0,angle,8))*sr(ng+1:,:)
 expected(ng+1:,:)=-sin(theta)*exp(cmplx(0d0,-angle,8))*sr(:ng,:)+cos(theta)*sr(ng+1:,:)
 call isolated_exchange_occupied(rotated,occ,dv,.2d0,sw,status,solve,spin_components=2)
 if(status/=0.or.maxval(abs(sw-expected))>2d-13)stop 86
 eplus=0d0
 call isolated_exchange_refresh(rotated,occ,dv,.2d0,other,eplus,status,solve,spin_components=2)
 if(status/=0.or.abs(eplus-energy)>2d-13)stop 87
 ! A scalar fully spin-polarized control must retain the scalar result exactly.
 axis=0d0;axis(:ng,:)=u
 call isolated_exchange_action(u,occ,u,dv,.2d0,a,status,solve)
 call isolated_exchange_occupied(axis,occ,dv,.2d0,sw,status,solve,spin_components=2)
 if(status/=0.or.maxval(abs(sw(:ng,:)-a))>2d-13.or.any(sw(ng+1:,:)/=0d0))stop 88
 ! Fractional occupations: dE_x/dh=2 Re sum_j f_j <delta u_j|V_x u_j>.
 plus=su+1d-6*sv;minus=su-1d-6*sv
 eplus=0d0;eminus=0d0
 call isolated_exchange_refresh(plus,occ,dv,.2d0,other,eplus,status,solve,spin_components=2)
 if(status/=0)stop 89
 call isolated_exchange_refresh(minus,occ,dv,.2d0,other,eminus,status,solve,spin_components=2)
 if(status/=0)stop 90
 expected_derivative=0d0
 do j=1,no
 expected_derivative=expected_derivative+2d0*occ(j)*real(sum(conjg(sv(:,j))*sr(:,j)),8)*dv
 enddo
 if(abs((eplus-eminus)/2d-6-expected_derivative)>2d-8)stop 91
 ! Nonfinite values and malformed spin packing cannot change the last action.
 sw=sr;plus=su;plus(2*ng,1)=cmplx(ieee_value(0d0,ieee_quiet_nan),0d0,8)
 call isolated_exchange_occupied(plus,occ,dv,.2d0,sw,status,solve,spin_components=2)
 if(status==0.or.any(sw/=sr))stop 92
 call isolated_exchange_occupied(su,occ,dv,.2d0,sw,status,solve,spin_components=3)
 if(status==0.or.any(sw/=sr))stop 93
 ! LDA and target exchange retain the same two-component spinor layout.
 plus=su;start_weights=occ;start_energy=0d0;lda_mode=0;lda_calls=0;poisson_calls=0
 call isolated_hybrid_start(plus,start_weights,dv,.2d0,other,start_energy,start_report,status,lda_step,solve, &
     threshold=.2d0,max_iterations=8,required_steps=2,spin_components=2)
 if(status/=0.or.start_report%iterations/=4.or.abs(start_energy-energy)>2d-13)stop 94
 if(maxval(abs(plus-su*exp(cmplx(0d0,.4d0,8))))>2d-14)stop 95
 print *,'PASS: spinor full-pair reference, Hermitian MPI/OMP partitions, spin rotation, scalar limit, ACE and derivative'
 end subroutine
 subroutine test_lda_start()
 type(s_isolated_lda_report)::report,saved_report
 type(s_exx_ace)::prepared,saved_ace
 complex(8)::waves(ng,no),original(ng,no)
 real(8)::weights(no),energy,expected_energy
 integer::status
 waves=u;original=u;weights=occ;energy=123d0
 lda_mode=0;lda_calls=0;poisson_calls=0
 call isolated_hybrid_start(waves,weights,dv,.2d0,prepared,energy,report,status,lda_step,solve, &
     threshold=.2d0,max_iterations=8,required_steps=2)
 if(status/=0.or.lda_calls/=4.or.report%iterations/=4.or..not.report%threshold_reached)stop 60
 if(size(report%residuals)/=4.or.abs(report%residuals(4)-.0625d0)>1d-15)stop 61
 if(maxval(abs(waves-original*exp(cmplx(0d0,.4d0,8))))>2d-14)stop 62
 if(any(weights/=occ))stop 63
 if(abs(energy-e)>2d-13)stop 64
 saved_ace=prepared;saved_report=report;original=waves;expected_energy=energy
 ! An LDA failure cannot alter either the old GS estimate or target exchange.
 lda_mode=1;lda_calls=0;poisson_calls=0
 call isolated_hybrid_start(waves,weights,dv,.2d0,prepared,energy,report,status,lda_step,solve)
 if(status==0.or.any(waves/=original).or.any(weights/=occ).or.energy/=expected_energy)stop 65
 if(any(prepared%factors/=saved_ace%factors).or.any(report%residuals/=saved_report%residuals))stop 66
 ! A preparation iteration limit is recorded, not confused with a converged GS.
 lda_mode=0;lda_calls=0;poisson_calls=0
 call isolated_hybrid_start(waves,weights,dv,.2d0,prepared,energy,report,status,lda_step,solve, &
     threshold=1d-8,max_iterations=2,required_steps=2)
 if(status/=0.or.report%threshold_reached.or.report%iterations/=2)stop 67
 ! Nonfinite LDA residual: reject and retain every published value.
 saved_ace=prepared;saved_report=report;original=waves;expected_energy=energy
 lda_mode=2;lda_calls=0;poisson_calls=0
 call isolated_hybrid_start(waves,weights,dv,.2d0,prepared,energy,report,status,lda_step,solve)
 if(status==0.or.any(waves/=original).or.energy/=expected_energy)stop 68
 if(any(prepared%factors/=saved_ace%factors).or.any(report%residuals/=saved_report%residuals))stop 69
 ! Target exchange can fail after successful LDA; publication is still atomic.
 lda_mode=0;lda_calls=0;poisson_calls=0;fail_mode=1
 call isolated_hybrid_start(waves,weights,dv,.2d0,prepared,energy,report,status,lda_step,solve, &
     threshold=.2d0,max_iterations=8,required_steps=2)
 if(status==0.or.any(waves/=original).or.energy/=expected_energy)stop 71
 if(any(prepared%factors/=saved_ace%factors).or.any(report%residuals/=saved_report%residuals))stop 72
 fail_mode=0
 lda_mode=0
 print *,'PASS: LDA preparation, residual history, budget exit, fresh ACE and failure preservation'
 end subroutine
 subroutine lda_step(functional,iteration,waves,weights,residual,status)
 character(*),intent(in)::functional
 integer,intent(in)::iteration
 complex(8),intent(inout)::waves(:,:)
 real(8),intent(inout)::weights(:)
 real(8),intent(out)::residual
 integer,intent(out)::status
 if(functional/='pz'.or.poisson_calls/=0)stop 70
 lda_calls=lda_calls+1
 waves=waves*exp(cmplx(0d0,.1d0,8))
 residual=.5d0**iteration;status=0
 if(lda_mode==1.and.iteration==2)then
 weights=0d0;status=1
 endif
 if(lda_mode==2)residual=ieee_value(0d0,ieee_quiet_nan)
 end subroutine
 subroutine solve_pair(density,potential,status)
 complex(8),intent(in)::density(:)
 complex(8),intent(out)::potential(:)
 integer,intent(out)::status
 complex_calls=complex_calls+1
 potential=matmul(g,density)*dv
 status=merge(1,0,complex_failure==1)
 if(complex_failure==2)potential(1)=cmplx(0d0,ieee_value(0d0,ieee_quiet_nan),8)
 if(complex_failure==3)potential(1)=cmplx(ieee_value(0d0,ieee_positive_inf),0d0,8)
 end subroutine
 subroutine solve(density,potential,status)
 real(8),intent(in)::density(:)
 real(8),intent(out)::potential(:)
 integer,intent(out)::status
!$omp atomic update
 poisson_calls=poisson_calls+1
 potential=matmul(g,density)*dv;status=0
 if(fail_mode==1.or.(fail_mode==4.and.poisson_calls==2))status=1
 if(fail_mode==2)potential(1)=ieee_value(0d0,ieee_positive_inf)
 if(fail_mode==3)potential(1)=ieee_value(0d0,ieee_quiet_nan)
 end subroutine
end program
'''

SALMON_TEST = r'''program check_salmon
 use mpi
 use structures
 use initialization_sub,only:init_reciprocal_grid_isolated_ft,init_reciprocal_grid
 use salmon_global,only:iperiodic,yn_ffte,method_poisson,aEwald
 use exx_isolated_hartree,only:exx_isolated_hartree_refresh
 use exx_ace,only:s_exx_ace,exx_ace_apply
 use poisson_isolated,only:poisson_isolated_ft
 use poisson_periodic,only:poisson_ft
 use hartree_sub,only:hartree
 implicit none
 type(s_rgrid)::lg,mg,other_lg
 type(s_parallel_info)::info
 type(s_dft_system)::system,other_system
 type(s_reciprocal_grid)::fg
 type(s_poisson)::pair_poisson,reference_poisson,other_poisson,hartree_poisson,periodic_poisson,periodic_ref_poisson
 type(s_reciprocal_grid)::reference_fg,other_fg,hartree_fg,periodic_fg,periodic_ref_fg
 type(s_sendrecv_grid)::srg
 type(s_stencil)::stencil
 type(s_scalar)::rho,phi,hartree_rho,hartree_phi
 type(s_exx_ace)::ace,other_ace,one_ace
 complex(8)::u(64,2),target(64,2,1),actual(64,2,1),expected(64,2),pot(64)
 complex(8)::other_u(216,2),other_target(216,2,1),other_action(216,2,1),other_saved(216,2,1)
 real(8)::other_energy,other_energy_saved,energy_saved,reference_energy
 real(8)::hartree_saved(64),density_saved(64),hartree_energy,energy_ref_h,potential_error
 real(8)::variation(64),plus_energy,minus_energy,step_h,derivative_ref,one_energy,one_hartree
 real(8)::energy,occ(2),eh,err,saved(64),coeff_error
 integer::i,j,k,l,s,ix,iy,iz,ierr
 call MPI_Init(ierr)
 iperiodic=0;yn_ffte='n';method_poisson='ft';aEwald=1d0
 lg%num=4;lg%is=1;lg%ie=4;lg%is_array=1;lg%ie_array=4;mg=lg
 info%isize_r=1;info%isize_o=1;info%isize_k=1;info%nporbital=1
 info%isize_y=1;info%isize_z=1
 info%isize_y_isolated_ffte=1;info%isize_z_isolated_ffte=1
 info%id_o_isolated_ffte=0;info%id_y_isolated_ffte=0;info%id_z_isolated_ffte=0
 info%icomm_y_isolated_ffte=MPI_COMM_SELF;info%icomm_z_isolated_ffte=MPI_COMM_SELF
 info%icomm_x=MPI_COMM_SELF;info%icomm_y=MPI_COMM_SELF;info%icomm_z=MPI_COMM_SELF
 info%icomm_r=MPI_COMM_SELF;info%icomm_xy=MPI_COMM_SELF
 system%primitive_b=0d0
 do i=1,3
 system%primitive_b(i,i)=2d0*acos(-1d0)/4d0
 enddo
 system%hvol=1d0
 call init_reciprocal_grid(lg,mg,periodic_ref_fg,system,info,periodic_ref_poisson)
 yn_ffte='y'
 call init_reciprocal_grid(lg,mg,periodic_fg,system,info,periodic_poisson)
 yn_ffte='n'
 call init_reciprocal_grid_isolated_ft(lg,mg,reference_fg,system,info,reference_poisson)
 yn_ffte='y'
 call init_reciprocal_grid_isolated_ft(lg,mg,fg,system,info,pair_poisson)
 call init_reciprocal_grid_isolated_ft(lg,mg,hartree_fg,system,info,hartree_poisson)
 ! A different model prepares a different FFTE length between our init and use.
 ! Its shared twiddle cache must not contaminate this model's pair solves.
 other_lg=lg;other_lg%num=6;other_lg%ie=6;other_lg%ie_array=6
 call init_reciprocal_grid_isolated_ft(other_lg,other_lg,other_fg,system,info,other_poisson)
 other_system=system;other_system%hvol=(4d0/6d0)**3
 do i=1,216
 other_u(i,1)=cmplx(sin(.13d0*i),.1d0*cos(.21d0*i),8)
 other_u(i,2)=cmplx(cos(.11d0*i),.2d0*sin(.31d0*i),8)
 enddo
 other_u(:,1)=other_u(:,1)/sqrt(sum(abs(other_u(:,1))**2)*other_system%hvol)
 other_u(:,2)=other_u(:,2)-other_u(:,1)*sum(conjg(other_u(:,1))*other_u(:,2))*other_system%hvol
 other_u(:,2)=other_u(:,2)/sqrt(sum(abs(other_u(:,2))**2)*other_system%hvol)
 other_energy=0d0
 call exx_isolated_hartree_refresh(other_lg,other_lg,info,other_system,other_fg,other_poisson, &
                                  srg,stencil,other_u,[1d0,.7d0],.2d0,other_ace,other_energy,s)
 if(s/=0)stop 24
 other_target(:,:,1)=other_u
 call exx_ace_apply(other_ace,other_target,other_saved,s)
 if(s/=0)stop 25
 other_energy_saved=other_energy
 call allocate_scalar(mg,rho);call allocate_scalar(mg,phi)
 do i=1,64
 u(i,1)=cmplx(sin(.1d0*i),.2d0*cos(.3d0*i),8)
 u(i,2)=cmplx(cos(.2d0*i),.1d0*sin(.4d0*i),8)
 enddo
 u(:,1)=u(:,1)/sqrt(sum(abs(u(:,1))**2))
 u(:,2)=u(:,2)-u(:,1)*sum(conjg(u(:,1))*u(:,2))
 u(:,2)=u(:,2)/sqrt(sum(abs(u(:,2))**2))
 call allocate_scalar(mg,hartree_rho);call allocate_scalar(mg,hartree_phi)
 density_saved=2d0*sum(abs(u)**2,dim=2)
 hartree_rho%f=reshape(density_saved,[4,4,4]);rho%f=hartree_rho%f
 call poisson_isolated_ft(lg,mg,info,reference_fg,rho,phi,reference_poisson)
 ! The6^3 exchange owner was most recently active. A normal4^3 Hartree
 ! invocation must select its own FFT coefficients, without relying on EXX.
 call hartree(lg,mg,info,system,hartree_fg,hartree_poisson,srg,stencil,hartree_rho,hartree_phi)
 hartree_saved=reshape(hartree_phi%f,[64])
 potential_error=maxval(abs(hartree_phi%f-phi%f))
 hartree_energy=.5d0*sum(hartree_rho%f*hartree_phi%f)*system%hvol
 energy_ref_h=.5d0*sum(rho%f*phi%f)*system%hvol
 if(potential_error>2d-12.or.abs(hartree_energy-energy_ref_h)>2d-12)stop 40
 print *,'Hartree FFT/direct FT potential difference=',potential_error
 print *,'Hartree FFT/direct FT energy difference=',abs(hartree_energy-energy_ref_h)
 occ=[1d0,1d0];energy=0d0
 call exx_isolated_hartree_refresh(lg,mg,info,system,fg,pair_poisson,srg,stencil,u,occ,.2d0,ace,energy,s)
 if(s/=0)stop 20
 target(:,:,1)=u;call exx_ace_apply(ace,target,actual,s)
 if(s/=0)stop 21
 expected=0d0
 do j=1,2
 do k=1,2
 call solve(real(conjg(u(:,k))*u(:,j)),pot,.false.)
 call solve(aimag(conjg(u(:,k))*u(:,j)),pot,.true.)
 expected(:,j)=expected(:,j)-.2d0*u(:,k)*pot
 enddo
 enddo
 err=maxval(abs(actual(:,:,1)-expected))
 if(err>2d-12)stop 22
 if(any(fg%coef/=reference_fg%coef))stop 23
 print *,'PASS: SALMON isolated FFTE versus direct FT and occupied ACE action; error=',err
 reference_energy=.5d0*real(sum(conjg(u)*expected))*system%hvol
 if(abs(energy-reference_energy)>2d-13)stop 26
 print *,'FFTE/direct FT energy difference=',abs(energy-reference_energy)
 energy_saved=energy
 call exx_isolated_hartree_refresh(other_lg,other_lg,info,other_system,other_fg,other_poisson, &
                                  srg,stencil,other_u,[1d0,.7d0],.2d0,other_ace,other_energy,s)
 if(s/=0)stop 27
 call exx_ace_apply(other_ace,other_target,other_action,s)
 if(s/=0.or.maxval(abs(other_action-other_saved))>2d-12.or.abs(other_energy-other_energy_saved)>2d-13)stop 28
 call exx_isolated_hartree_refresh(lg,mg,info,system,fg,pair_poisson,srg,stencil,u,occ,.2d0,ace,energy,s)
 if(s/=0)stop 29
 call exx_ace_apply(ace,target,actual,s)
 if(s/=0.or.maxval(abs(actual(:,:,1)-expected))>2d-12.or.abs(energy-energy_saved)>2d-13)stop 30
 print *,'PASS: interleaved FFTE grid4/grid6/grid4 owners preserve action and energy'
 if(any(reshape(hartree_phi%f,[64])/=hartree_saved))stop 41
 if(any(reshape(hartree_rho%f,[64])/=density_saved))stop 42
 if(any(hartree_fg%coef/=fg%coef))stop 43
 print *,'PASS: exchange leaves separate Hartree density/potential/coefficients unchanged'
 step_h=1d-5
 do i=1,64
 variation(i)=cos(.37d0*i)
 enddo
 hartree_rho%f=reshape(density_saved+step_h*variation,[4,4,4])
 call hartree(lg,mg,info,system,hartree_fg,hartree_poisson,srg,stencil,hartree_rho,hartree_phi)
 plus_energy=.5d0*sum(hartree_rho%f*hartree_phi%f)*system%hvol
 hartree_rho%f=reshape(density_saved-step_h*variation,[4,4,4])
 call hartree(lg,mg,info,system,hartree_fg,hartree_poisson,srg,stencil,hartree_rho,hartree_phi)
 minus_energy=.5d0*sum(hartree_rho%f*hartree_phi%f)*system%hvol
 derivative_ref=sum(variation*hartree_saved)*system%hvol
 if(abs((plus_energy-minus_energy)/(2d0*step_h)-derivative_ref)>2d-9)stop 44
 print *,'Hartree energy derivative difference=',abs((plus_energy-minus_energy)/(2d0*step_h)-derivative_ref)
 hartree_rho%f=reshape(abs(u(:,1))**2,[4,4,4])
 call hartree(lg,mg,info,system,hartree_fg,hartree_poisson,srg,stencil,hartree_rho,hartree_phi)
 one_hartree=.5d0*sum(hartree_rho%f*hartree_phi%f)*system%hvol
 one_energy=0d0
 call exx_isolated_hartree_refresh(lg,mg,info,system,fg,pair_poisson,srg,stencil,u(:,1:1), &
                                  [1d0],.2d0,one_ace,one_energy,s)
 if(s/=0.or.abs(.2d0*one_hartree+one_energy)>2d-13)stop 45
 print *,'Single-spin orbital: .2*Hartree + exchange=',abs(.2d0*one_hartree+one_energy)
 hartree_rho%f=reshape(density_saved,[4,4,4]);rho%f=hartree_rho%f
 call poisson_ft(lg,mg,info,periodic_ref_fg,rho,phi,periodic_ref_poisson)
 iperiodic=3
 call hartree(lg,mg,info,system,periodic_fg,periodic_poisson,srg,stencil,hartree_rho,hartree_phi)
 if(maxval(abs(hartree_phi%f-phi%f))>2d-12)stop 46
 print *,'Periodic Hartree FFT/direct FT difference=',maxval(abs(hartree_phi%f-phi%f))
 iperiodic=0
 call hartree(lg,mg,info,system,hartree_fg,hartree_poisson,srg,stencil,hartree_rho,hartree_phi)
 if(maxval(abs(reshape(hartree_phi%f,[64])-hartree_saved))>2d-12)stop 47
 ! Energy/force diagnostics require the forward normalized density, never
 ! a stale inverse-transform workspace. Poison that workspace explicitly.
 rho%f=hartree_rho%f
 reference_poisson%ff4z=cmplx(123d0,.5d0,8)
 call poisson_isolated_ft(lg,mg,info,reference_fg,rho,phi,reference_poisson)
 if(maxval(abs(reference_poisson%zrhoG_ele-hartree_poisson%zrhoG_ele))>2d-13)stop 48
 energy_ref_h=.5d0*sum(hartree_rho%f*phi%f)*system%hvol
 eh=.5d0*8d0*64d0*system%hvol*sum(reference_fg%coef*abs(reference_poisson%zrhoG_ele)**2)
 if(abs(eh-energy_ref_h)>2d-12)stop 49
 if(maxval(abs(reshape(phi%f,[64])-hartree_saved))>2d-12)stop 50
 print *,'PASS: isolated forward Fourier density, poisoned work rejection and real/reciprocal Hartree energy'
 print *,'PASS: isolated/periodic/isolated Hartree FFT resources remain independent'
 call MPI_Finalize(ierr)
contains
 subroutine solve(density,potential,imaginary)
 real(8),intent(in)::density(:)
 complex(8),intent(inout)::potential(:)
 logical,intent(in)::imaginary
 integer::a,b,c,n
 n=0
 do c=1,4
 do b=1,4
 do a=1,4
 n=n+1;rho%f(a,b,c)=density(n)
 enddo
 enddo
 enddo
 call poisson_isolated_ft(lg,mg,info,reference_fg,rho,phi,reference_poisson)
 n=0
 do c=1,4
 do b=1,4
 do a=1,4
 n=n+1
 if(imaginary)then
 potential(n)=potential(n)+cmplx(0d0,phi%f(a,b,c),8)
 else
 potential(n)=cmplx(phi%f(a,b,c),0d0,8)
 endif
 enddo
 enddo
 enddo
 end subroutine
end program
'''

PAIR_MPI_TEST = r'''program pairs
 use mpi
 use structures
 use initialization_sub,only:init_reciprocal_grid_isolated_ft
 use salmon_global,only:yn_ffte,aEwald,iperiodic,method_poisson
 use omp_lib,only:omp_get_num_threads
 use exx_isolated_fft,only:isolated_pair_team,isolated_pair_team_clear,isolated_pair_plan_builds, &
                          exx_isolated_parallel_refresh
 use exx_isolated_hartree,only:exx_isolated_hartree_refresh
 use exx_ace,only:s_exx_ace,exx_ace_apply
 use iso_fortran_env,only:int64
 implicit none
 type(s_rgrid)::lg
 type(s_parallel_info)::info
 type(s_dft_system)::system
 type(s_reciprocal_grid)::fg
 type(s_sendrecv_grid)::srg
 type(s_stencil)::stencil
 type(s_poisson)::p
 type(isolated_pair_team)::team,serial_team
 type(s_exx_ace)::ace,control,legacy_control
 complex(8)::u(96,2),bad(96,2),target(96,2,1),expected(96,2,1),actual(96,2,1)
 complex(8)::many(96,4),many_target(96,4,1),many_reference(96,4,1),many_actual(96,4,1)
 real(8)::many_occupation(4),many_energy
 complex(8)::spin(192,4),spin_bad(192,4),spin_target(192,4,1),spin_reference(192,4,1),spin_actual(192,4,1)
 real(8)::spin_energy,spin_control_energy
 complex(8),allocatable::saved(:,:,:)
 real(8)::energy,reference,occupations(2),error,legacy_energy,errors(2),maximum(2)
 integer::provided,ierr,rank,np,comm,color,i,j,k,status,nt,worldrank,actual_threads,nc
 integer(int64)::plans
 character(32)::arg,mode
 call MPI_Init_thread(MPI_THREAD_FUNNELED,provided,ierr)
 call MPI_Comm_rank(MPI_COMM_WORLD,worldrank,ierr)
 call get_command_argument(1,arg);read(arg,*)nt
 call get_command_argument(2,mode);color=0
 if(trim(mode)=='split')color=worldrank/2
 call MPI_Comm_split(MPI_COMM_WORLD,color,worldrank,comm,ierr)
 call MPI_Comm_rank(comm,rank,ierr);call MPI_Comm_size(comm,np,ierr)
 lg%num=[4,4,6];lg%is=1;lg%ie=lg%num;lg%is_array=1;lg%ie_array=lg%num
 info%isize_r=1;info%isize_o=1;info%isize_k=1;info%nporbital=1
 info%icomm_x=MPI_COMM_SELF;info%icomm_y=MPI_COMM_SELF;info%icomm_z=MPI_COMM_SELF
 info%icomm_r=MPI_COMM_SELF;info%icomm_xy=MPI_COMM_SELF
 system%primitive_b=0d0;system%hvol=1d0
 do i=1,3
 system%primitive_b(i,i)=2d0*acos(-1d0)/real(lg%num(i),8)
 enddo
 yn_ffte='n';aEwald=1d0;iperiodic=0;method_poisson='ft'
 call init_reciprocal_grid_isolated_ft(lg,lg,fg,system,info,p)
 do i=1,96
 u(i,1)=cmplx(sin(.11d0*i),.2d0*cos(.31d0*i),8)
 u(i,2)=cmplx(cos(.21d0*i),.1d0*sin(.41d0*i),8)
 enddo
 u(:,1)=u(:,1)/sqrt(sum(abs(u(:,1))**2))
 u(:,2)=u(:,2)-u(:,1)*sum(conjg(u(:,1))*u(:,2))
 u(:,2)=u(:,2)/sqrt(sum(abs(u(:,2))**2))
 occupations=[1d0,.7d0-.1d0*color];reference=0d0;energy=0d0
 actual_threads=0
!$omp parallel num_threads(nt) reduction(max:actual_threads)
 actual_threads=omp_get_num_threads()
!$omp end parallel
 call require(actual_threads==nt,8)
 legacy_energy=0d0
 call exx_isolated_hartree_refresh(lg,lg,info,system,fg,p,srg,stencil,u,occupations,.2d0, &
                                  legacy_control,legacy_energy,status)
 call require(status==0,9)
 target(:,:,1)=u
 call exx_ace_apply(legacy_control,target,expected,status)
 call require(status==0,10)
 call exx_isolated_parallel_refresh(u,occupations,lg%num,fg%coef,1d0,.2d0,MPI_COMM_SELF,1, &
                                    serial_team,control,reference,status)
 call require(status==0,1)
 call exx_ace_apply(control,target,actual,status)
 call require(status==0.and.maxval(abs(actual-expected))<2d-12.and.abs(reference-legacy_energy)<2d-12,11)
 target(:,:,1)=u;call exx_ace_apply(control,target,expected,status)
 call require(status==0,2)
 call exx_isolated_parallel_refresh(u,occupations,lg%num,fg%coef,1d0,.2d0,comm,nt,team,ace,energy,status)
 call require(status==0,3)
 call exx_ace_apply(ace,target,actual,status)
 error=maxval(abs(actual-expected))
 call require(status==0.and.error<2d-12.and.abs(energy-reference)<2d-12,4)
 saved=ace%factors;plans=isolated_pair_plan_builds(team)
 bad=u
 if(rank==min(1,np-1))bad(:,2)=(1d200,0d0)
 call exx_isolated_parallel_refresh(bad,occupations,lg%num,fg%coef,1d0,.2d0,comm,nt,team,ace,energy,status)
 call require(status/=0.and.all(ace%factors==saved).and.abs(energy-reference)<2d-12,5)
 call exx_isolated_parallel_refresh(u,occupations,lg%num,fg%coef,1d0,.2d0,comm,nt,team,ace,energy,status)
 call require(status==0.and.isolated_pair_plan_builds(team)==plans,6)
 call exx_ace_apply(ace,target,actual,status)
 call require(status==0.and.maxval(abs(actual-expected))<2d-12.and.abs(energy-reference)<2d-12,7)
 do j=1,4
 do i=1,96
 many(i,j)=cmplx(sin((.09d0+.03d0*j)*i),.13d0*cos((.07d0+.02d0*j)*i),8)
 enddo
 do k=1,j-1
 many(:,j)=many(:,j)-many(:,k)*sum(conjg(many(:,k))*many(:,j))
 enddo
 many(:,j)=many(:,j)/sqrt(sum(abs(many(:,j))**2))
 enddo
 many_occupation=[1d0,.8d0,.6d0,.4d0-.05d0*color];many_energy=0d0
 call exx_isolated_hartree_refresh(lg,lg,info,system,fg,p,srg,stencil,many,many_occupation,.2d0, &
                                  legacy_control,legacy_energy,status)
 call require(status==0,12)
 many_target(:,:,1)=many
 call exx_ace_apply(legacy_control,many_target,many_reference,status)
 call require(status==0,13)
 call exx_isolated_parallel_refresh(many,many_occupation,lg%num,fg%coef,1d0,.2d0,comm,nt, &
                                    team,ace,many_energy,status)
 call require(status==0.and.isolated_pair_plan_builds(team)==plans,14)
 call exx_ace_apply(ace,many_target,many_actual,status)
 call require(status==0.and.maxval(abs(many_actual-many_reference))<2d-12.and.abs(many_energy-legacy_energy)<2d-12,15)
 error=max(error,maxval(abs(many_actual-many_reference)))
 ! The same physical FFT plans serve packed spinors; no doubled spatial box.
 do j=1,4
 do i=1,192
 spin(i,j)=cmplx(sin((.09d0+.03d0*j)*i),.13d0*cos((.07d0+.02d0*j)*i),8)
 enddo
 do k=1,j-1
 spin(:,j)=spin(:,j)-spin(:,k)*sum(conjg(spin(:,k))*spin(:,j))
 enddo
 spin(:,j)=spin(:,j)/sqrt(sum(abs(spin(:,j))**2))
 enddo
 spin_control_energy=0d0;spin_energy=0d0
 call exx_isolated_hartree_refresh(lg,lg,info,system,fg,p,srg,stencil,spin,many_occupation,.2d0, &
                                  legacy_control,spin_control_energy,status,spin_components=2)
 call require(status==0,16)
 spin_target(:,:,1)=spin
 call exx_ace_apply(legacy_control,spin_target,spin_reference,status)
 call require(status==0,17)
 call exx_isolated_parallel_refresh(spin,many_occupation,lg%num,fg%coef,1d0,.2d0,comm,nt, &
                                    team,ace,spin_energy,status,spin_components=2)
 call require(status==0.and.isolated_pair_plan_builds(team)==plans,18)
 call exx_ace_apply(ace,spin_target,spin_actual,status)
 call require(status==0.and.maxval(abs(spin_actual-spin_reference))<2d-12 &
              .and.abs(spin_energy-spin_control_energy)<2d-12,19)
 saved=ace%factors;spin_bad=spin
 if(rank==min(1,np-1))spin_bad(192,2)=(1d200,0d0)
 call exx_isolated_parallel_refresh(spin_bad,many_occupation,lg%num,fg%coef,1d0,.2d0,comm,nt, &
                                    team,ace,spin_energy,status,spin_components=2)
 call require(status/=0.and.all(ace%factors==saved).and.abs(spin_energy-spin_control_energy)<2d-12,20)
 ! Inconsistent spin-component declarations are rejected by the setup vote.
 nc=2
 if(rank==min(1,np-1))nc=3
 call exx_isolated_parallel_refresh(spin,many_occupation,lg%num,fg%coef,1d0,.2d0,comm,nt, &
                                    team,ace,spin_energy,status,spin_components=nc)
 call require(status/=0.and.all(ace%factors==saved),21)
 call exx_isolated_parallel_refresh(spin,many_occupation,lg%num,fg%coef,1d0,.2d0,comm,nt, &
                                    team,ace,spin_energy,status,spin_components=2)
 call require(status==0.and.isolated_pair_plan_builds(team)==plans,22)
 call exx_ace_apply(ace,spin_target,spin_actual,status)
 call require(status==0.and.maxval(abs(spin_actual-spin_reference))<2d-12,23)
 error=max(error,maxval(abs(spin_actual-spin_reference)))
 print *,'Spinor action/energy differences: ',maxval(abs(spin_actual-spin_reference)),abs(spin_energy-spin_control_energy)
 errors=[error,max(abs(energy-reference),abs(many_energy-legacy_energy),abs(spin_energy-spin_control_energy))]
 call MPI_Allreduce(errors,maximum,2,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,ierr)
 call isolated_pair_team_clear(team);call isolated_pair_team_clear(serial_team)
 call MPI_Barrier(comm,ierr);call MPI_Comm_free(comm,ierr)
 call MPI_Barrier(MPI_COMM_WORLD,ierr)
 if(worldrank==0)then
 print *,'PASS: pair MPI/OMP, serial agreement, idle ranks, failure preservation/retry, plan reuse; OMP=',nt
 print *,'Maximum action/energy errors: ',maximum
 endif
 call MPI_Finalize(ierr)
contains
 subroutine require(ok,code)
 logical,intent(in)::ok
 integer,intent(in)::code
 integer::error
 if(.not.ok)call MPI_Abort(MPI_COMM_WORLD,code,error)
 end subroutine
end program
'''

SCF_ADAPTER_TEST = r'''program check_b3lyp_scf
 use mpi
 use parallelization,only:setup_parallel,end_parallel
 use inputoutput,only:read_input,s_input_parser
 use salmon_global,only:spin,exx_pre_scf_threshold,exx_pre_scf_steps,nelec,nstate
 use iso_fortran_env,only:int64
 use structures
 use initialization_sub,only:init_reciprocal_grid_isolated_ft
 use salmon_global,only:xc,yn_periodic,yn_spinorbit,yn_dc,yn_md,yn_opt,theory,method_poisson,yn_ffte,aEwald,yn_jm
 use exx_native,only:exx_isolated_configure,exx_bind_system,exx_unbind_system,exx_set_phase,exx_refresh, &
                     exx_add_action,exx_system_energy
 use exx_rt_state,only:s_exx_rt_state,rt_state_clear,rt_values_copy
 use exx_isolated_hartree,only:exx_isolated_hartree_refresh
 use exx_isolated_fft,only:isolated_pair_plan_builds
 use exx_ace,only:s_exx_ace,exx_ace_apply
 use salmon_xc,only:init_xc,calc_xc,finalize_xc
 use total_energy,only:calc_Total_Energy_isolated
 use timer,only:timer_initialize
 use hartree_sub,only:hartree
 use noncollinear_module,only:s_noncollinear_state,swap_noncollinear_state
 implicit none
 type(s_rgrid)::g
 type(s_dft_system),target::system
 type(s_parallel_info)::info
 type(s_reciprocal_grid)::fg
 type(s_poisson)::poisson
 type(s_sendrecv_grid)::srg
 type(s_stencil)::stencil
 type(s_orbital)::psi,hpsi
 type(s_exx_rt_state),target::owner
 type(s_exx_rt_state)::saved_owner
 type(s_exx_ace)::control
 type(s_xc_functional)::b3,pz
 type(s_pp_info)::pp
 type(s_pp_grid)::ppg
 type(s_dft_energy)::energy
 type(s_scalar),allocatable::rho_s(:),vxc(:)
 type(s_scalar)::vh,total_density
 type(s_noncollinear_state)::zero_xc_state
 complex(8),allocatable::u(:,:),x(:,:,:),action(:,:,:),expected(:,:,:)
 real(8)::density(4,4,4),grad(4,4,4,3),e1(4,4,4),e2(4,4,4),v1(4,4,4),v2(4,4,4),dg(4,4,4,3)
 real(8)::reference,number,base,factor
 integer::i,j,k,n,error,provided,nc
 character(16)::mode
 character(512)::filename
 type(s_input_parser)::parser
 integer(int64)::plans
 call get_command_argument(2,filename)
 if(len_trim(filename)>0)then
  call setup_parallel
  call read_input(trim(filename),workspace=parser,status=error)
  call require(error==0,31)
  call require(spin=='noncollinear'.and.yn_spinorbit=='y'.and.yn_periodic=='n'.and.method_poisson=='ft',32)
  call require(nelec==2.and.nstate==2.and.exx_pre_scf_threshold==1d-4.and.exx_pre_scf_steps==3,33)
  call require(xc=='b3lyp'.or.xc=='b3lyp3'.or.xc=='b3lyp5',34)
 else
  call MPI_Init_thread(MPI_THREAD_FUNNELED,provided,error)
 endif
 call timer_initialize
 call get_command_argument(1,mode);nc=1
 if(trim(mode)=='soc')nc=2
 allocate(u(64*nc,2),x(64*nc,2,1),action(64*nc,2,1),expected(64*nc,2,1))
 if(len_trim(filename)==0)then
 xc='b3lyp';yn_periodic='n';yn_spinorbit='n';yn_dc='n';yn_md='n';yn_opt='n';yn_jm='n'
 theory='dft';method_poisson='ft';yn_ffte='n';aEwald=1d0
 else
  call require(nc==2,35)
  print *,'Parsed molecular SOC input: ',trim(xc)
 endif
 g%num=4;g%is=1;g%ie=4;g%is_array=1;g%ie_array=4
 info%isize_r=1;info%isize_o=1;info%isize_k=1;info%nporbital=1
 info%io_s=1;info%io_e=2;info%numo=2;info%ik_s=1;info%ik_e=1;info%numk=1
 info%im_s=1;info%im_e=1;info%numm=1
 info%icomm_x=MPI_COMM_SELF;info%icomm_y=MPI_COMM_SELF;info%icomm_z=MPI_COMM_SELF
 info%icomm_r=MPI_COMM_SELF;info%icomm_xy=MPI_COMM_SELF;info%icomm_rko=MPI_COMM_SELF
 system%no=2;system%nk=1;system%nspin=nc;system%hvol=1d0;system%kmesh=1
 system%primitive_b=0d0
 do i=1,3
 system%primitive_b(i,i)=2d0*acos(-1d0)/4d0
 enddo
 allocate(system%rocc(2,1,nc));system%rocc=0d0;factor=real(3-nc,8)
 system%rocc(:,1,1)=factor*[1d0,.7d0]
 call init_reciprocal_grid_isolated_ft(g,g,fg,system,info,poisson)
 call init_xc(b3,'unpolarized',0d0,xcname=trim(xc))
 call init_xc(pz,'unpolarized',0d0,xcname='pz')
 system%xc_input=b3%config;system%xc_input_ready=.true.
 density=.1d0;grad=.01d0
 call calc_xc(b3,pp,rho=density,grho=grad,eexc=e1,vxc=v1,rdedd=dg,pre_scf_active=.true.)
 call calc_xc(pz,pp,rho=density,eexc=e2,vxc=v2)
 call require(maxval(abs(e1-e2))==0d0.and.maxval(abs(v1-v2))==0d0.and.all(dg==0d0),1)
 if(nc==2)then
  yn_spinorbit='y'
  call finalize_xc(b3)
  call init_xc(b3,'noncollinear',0d0,xcname=trim(xc))
  system%xc_input=b3%config
 endif
 call exx_bind_system(system,owner,error)
 call require(error==0,2)
 call exx_isolated_configure(system,g,info,fg%coef,error)
 call require(error==0,3)
 allocate(psi%zwf(4,4,4,nc,2,1,1),hpsi%zwf(4,4,4,nc,2,1,1))
 do j=1,2
 do i=1,64*nc
 u(i,j)=cmplx(sin(.11d0*i*j),.1d0*cos(.2d0*i*j),8)
 enddo
 do k=1,j-1
 u(:,j)=u(:,j)-u(:,k)*sum(conjg(u(:,k))*u(:,j))
 enddo
 u(:,j)=u(:,j)/sqrt(sum(abs(u(:,j))**2))
 enddo
 psi%zwf(:,:,:,:,:,1,1)=reshape(u,[4,4,4,nc,2]);hpsi%zwf=0d0
 call exx_set_phase(system,.true.)
 call exx_refresh(system,g,info,psi,rt_status=error)
 call require(error==0.and..not.allocated(owner%ace%factors),4)
 call exx_add_action(psi,hpsi,system,g,info,rt_status=error)
 call require(error==0.and.all(hpsi%zwf==0d0),5)
 if(nc==2)call check_spin_iterations()
 call exx_set_phase(system,.false.)
 call exx_refresh(system,g,info,psi,rt_status=error)
 call require(error==0,6)
 reference=0d0
 call exx_isolated_hartree_refresh(g,g,info,system,fg,poisson,srg,stencil,u,[1d0,.7d0],.2d0,control,reference,error,spin_components=nc)
 call require(error==0.and.abs(exx_system_energy(system)-factor*reference)<2d-12,7)
 x(:,:,1)=u;call exx_ace_apply(control,x,expected,error)
 call require(error==0,8)
 hpsi%zwf=cmplx(.3d0,.1d0,8)
 call exx_add_action(psi,hpsi,system,g,info,rt_status=error)
 action(:,:,1)=reshape(hpsi%zwf(:,:,:,:,:,1,1),[64*nc,2])-cmplx(.3d0,.1d0,8)
 call require(error==0.and.maxval(abs(action-expected))<2d-12,9)
 plans=isolated_pair_plan_builds(owner%isolated_team)
 call rt_values_copy(owner,saved_owner,.false.)
 call exx_refresh(system,g,info,psi,rt_status=error)
 call require(error==0.and.isolated_pair_plan_builds(owner%isolated_team)==plans,10)
 call rt_values_copy(owner,saved_owner,.true.)
 call require(isolated_pair_plan_builds(owner%isolated_team)==plans,11)
 ! Total-energy sum of hybrid eigenvalues contains twice exchange.
 method_poisson='cg';energy%E_xc=factor*reference;energy%E_ion_ion=0d0
 allocate(energy%esp(2,1,nc));energy%esp=0d0;energy%esp(:,1,1)=[.4d0,.7d0]
 allocate(rho_s(nc),vxc(nc));call allocate_scalar(g,vh);vh%f=0d0
 do i=1,nc
 call allocate_scalar(g,rho_s(i));call allocate_scalar(g,vxc(i))
 rho_s(i)%f=0d0;vxc(i)%f=0d0
 enddo
 if(nc==2)then
 allocate(zero_xc_state%den_mat(4,4,4,2,2),zero_xc_state%vxc_mat(4,4,4,2,2))
 zero_xc_state%den_mat=0d0;zero_xc_state%vxc_mat=0d0
 call swap_noncollinear_state(zero_xc_state)
 endif
 base=sum(system%rocc*energy%esp)
 call calc_Total_Energy_isolated(system,info,g,g,pp,ppg,fg,poisson,rho_s,vh,vxc,.false.,energy)
 call require(abs(energy%E_tot-(base-factor*reference))<2d-12,12)
 if(nc==2)call swap_noncollinear_state(zero_xc_state)
 call exx_unbind_system(system);call rt_state_clear(owner)
 call finalize_xc(b3);call finalize_xc(pz)
 print *,'PASS: SCF XC, PZ preparation, isolated Fock, energy counting and owned FFT snapshot; components=',nc
 if(len_trim(filename)>0)then
  call end_parallel
 else
  call MPI_Finalize(error)
 endif
contains
 subroutine check_spin_iterations()
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf,ieee_quiet_nan
 use noncollinear_module,only:calc_dm_noncollinear,simple_mixing_so,snapshot_density_noncollinear
 use exx_native,only:exx_pre_scf_initialize,exx_pre_scf_begin,exx_pre_scf_not_ready,exx_pre_scf_count_ready
 use sym_sub,only:use_symmetry
 type(s_mixing)::mix
 type(s_scalar)::channels(2),charge,pot
 complex(8),allocatable::dm(:,:,:,:,:),prior(:,:,:),saved(:,:,:)
 complex(8)::w(64,2,2),refdm(64,2,2),direct(64,2,2),pair(64),v(64)
 real(8)::tr(64),gap(64),errdm,errspin,errace,errenergy,ex,oldenergy
 integer::it,a,b,m,l,part,stat,not_ready
 logical::ready
 info%icomm_ko=MPI_COMM_WORLD
 use_symmetry=.false.
 allocate(system%wtk(1));system%wtk=1d0
 system%rocc=1d0
 call allocate_scalar(g,charge);call allocate_scalar(g,pot)
 do a=1,2
  call allocate_scalar(g,channels(a))
 enddo
 call exx_pre_scf_initialize(system,1d-4,3,stat)
 call require(stat==0,41)
 call exx_pre_scf_begin(system,0)
 errdm=0;errspin=0;errace=0;errenergy=0
 do it=1,6
  ! Supply synthetic trial orbitals instead of solving the physical Hamiltonian.
  w=reshape(u,[64,2,2])
  w(:,2,:)=w(:,2,:)*exp(cmplx(0d0,.31d0*it,8))
  psi%zwf=reshape(w,shape(psi%zwf))
  call calc_dm_noncollinear(psi,system,info,g)
  do a=1,2
   do b=1,2
    refdm(:,a,b)=sum(w(:,a,:)*conjg(w(:,b,:)),dim=2)
   enddo
  enddo
  if(it>1)refdm=.7d0*prior+.3d0*refdm
  prior=refdm
  call simple_mixing_so(g,system,.7d0,.3d0,channels,mix)
  call snapshot_density_noncollinear(dm)
  tr=real(refdm(:,1,1)+refdm(:,2,2),8)
  gap=sqrt(abs(refdm(:,1,1)-refdm(:,2,2))**2+4d0*abs(refdm(:,1,2))**2)
  errdm=max(errdm,maxval(abs(reshape(dm,[64,2,2])-refdm)))
  errspin=max(errspin,maxval(abs(reshape(channels(1)%f,[64])-(tr+gap)/2)), &
                      maxval(abs(reshape(channels(2)%f,[64])-(tr-gap)/2)))
  call require(abs(sum(tr)-2d0)<1d-13.and.maxval(abs(refdm(:,1,2)))>1d-5,42)
  if(it<=4)then
   not_ready=exx_pre_scf_not_ready(system,it,1d-6)
   call MPI_Allreduce(MPI_IN_PLACE,not_ready,1,MPI_INTEGER,MPI_SUM,MPI_COMM_WORLD,stat)
   call require(stat==0,43)
   ready=exx_pre_scf_count_ready(system,not_ready)
   call require(ready.eqv.(it==4),44)
   if(ready)call exx_set_phase(system,.false.)
  endif
  call exx_refresh(system,g,info,psi,rt_status=stat)
  call require(stat==0,45)
  hpsi%zwf=0
  call exx_add_action(psi,hpsi,system,g,info,rt_status=stat)
  call require(stat==0,46)
  if(it<4)then
   call require(all(hpsi%zwf==0d0).and..not.allocated(owner%ace%factors),47)
   cycle
  endif
  direct=0
  do m=1,2
   do l=1,2
    pair=sum(conjg(w(:,:,l))*w(:,:,m),dim=2)
    do part=1,2
     charge%f=reshape(merge(real(pair,8),aimag(pair),part==1),[4,4,4])
     pot%f=0
     call hartree(g,g,info,system,fg,poisson,srg,stencil,charge,pot)
     if(part==1)v=reshape(pot%f,[64])
     if(part==2)v=v+cmplx(0d0,reshape(pot%f,[64]),8)
    enddo
    do a=1,2
     direct(:,a,m)=direct(:,a,m)-.2d0*w(:,a,l)*v
    enddo
   enddo
  enddo
  ex=.5d0*real(sum(conjg(w)*direct),8)
  errenergy=max(errenergy,abs(exx_system_energy(system)-ex))
  errace=max(errace,maxval(abs(reshape(hpsi%zwf,[64,2,2])-direct)))
  call require(all(abs(reshape(hpsi%zwf,[64,2,2])-direct)<2d-12).and.abs(exx_system_energy(system)-ex)<2d-12,48)
 enddo
 print *,'SOC errors DM, channels, ACE, energy',errdm,errspin,errace,errenergy
 call require(errdm<1d-13.and.errspin<1d-13,49)
 saved=owner%ace%factors;oldenergy=exx_system_energy(system)
 do it=1,4
 select case(it)
 case(1)
  system%rocc(1,1,1)=-1d0
 case(2)
  system%rocc(1,1,1)=1.1d0
 case(3)
  system%rocc(1,1,1)=ieee_value(0d0,ieee_quiet_nan)
 case(4)
  system%rocc(1,1,1)=ieee_value(0d0,ieee_positive_inf)
 end select
 call exx_refresh(system,g,info,psi,rt_status=stat)
 call require(stat/=0,50)
 call require(all(saved==owner%ace%factors).and.oldenergy==exx_system_energy(system),51)
 system%rocc=1d0
 hpsi%zwf=0
 call exx_add_action(psi,hpsi,system,g,info,rt_status=stat)
 call require(stat==0.and.all(abs(reshape(hpsi%zwf,[64,2,2])-direct)<2d-12),52)
 enddo
 call swap_noncollinear_state(zero_xc_state)
 zero_xc_state=s_noncollinear_state()
 psi%zwf(:,:,:,:,:,1,1)=reshape(u,[4,4,4,2,2])
 system%rocc(:,1,1)=[1d0,.7d0]
 print *,'PASS synthetic SOC density mixing, phase switch, direct exchange and failed refresh'
 end subroutine
 subroutine require(ok,code)
 logical,intent(in)::ok
 integer,intent(in)::code
 integer::error
 if(.not.ok)call MPI_Abort(MPI_COMM_WORLD,code,error)
 end subroutine
end program
'''

SCF_INPUT_TEST = r'''program check_input
 use parallelization,only:setup_parallel,end_parallel
 use inputoutput,only:read_input,s_input_parser
 use salmon_global,only:xc,exx_pre_scf_threshold,exx_pre_scf_steps,calc_mode
 use exx_functional,only:is_hybrid
 use initialization_sub,only:s_orbital_initial_config,s_orbital_initial_layout, &
   orbital_input_config,resolve_orbital_layout
 implicit none
 type(s_input_parser)::parser
 type(s_orbital_initial_config)::config
 type(s_orbital_initial_layout)::layout
 character(512)::filename
 character(32)::name
 integer::status
 call setup_parallel
 call get_command_argument(1,filename);call get_command_argument(2,name)
 call read_input(trim(filename),workspace=parser,status=status)
 if(status/=0.or.trim(xc)/=trim(name))stop 1
 if(exx_pre_scf_threshold/=1d-4.or.exx_pre_scf_steps/=3)stop 2
 calc_mode='GS'
 call orbital_input_config(config)
 config%hybrid=is_hybrid(xc)
 call resolve_orbital_layout(config,layout,status)
 if(status/=0.or.layout%real_orbital)stop 3
 print *,'PASS: molecular hybrid input, default preparatory SCF and complex orbitals: ',trim(xc)
 call end_parallel
end program
'''

POISSON_REFERENCE_TEST = r'''program poisson_reference
 use structures
 use parallelization,only:setup_parallel,end_parallel,nproc_group_global
 use inputoutput,only:read_input,s_input_parser
 use salmon_global,only:calc_mode,method_poisson,yn_jm,yn_fix_func,theory
 use math_constants,only:set_math_constants,pi
 use timer,only:timer_initialize
 use initialization_sub,only:init_dft
 use hartree_sub,only:hartree
 use total_energy,only:calc_Total_Energy_isolated
 implicit none
 type(s_input_parser)::parser
 type(s_dft_system)::system
 type(s_rgrid)::lg,mg
 type(s_parallel_info)::info
 type(s_stencil)::stencil
 type(s_reciprocal_grid)::fg
 type(s_poisson)::poisson
 type(s_sendrecv_grid)::srg,srg_scalar
 type(s_ofile)::ofile
 type(s_unfold)::unfold
 type(s_scalar)::rho,ft,cg,rhos(1),vxc(1)
 type(s_pp_info)::pp
 type(s_pp_grid)::ppg
 type(s_dft_energy)::energy
 real(8),allocatable::shapes(:,:,:,:)
 real(8)::eh(3),reported(3),variation(3),eps,derivative,expected,lambda
 real(8)::external(3),local_energy(3),shifted,base_energy,constant
 integer::sample,audit_unit
 character(512)::filename
 integer::status,unit,case_id,ix,iy,iz,axis,cy,cx,line_unit
 real(8)::sigma,charge,offset,nonconstant,eh_ft,eh_cg,analytic_error,dv,radius,exact,delta,weighted
 call set_math_constants
 call setup_parallel
 call timer_initialize
 call get_command_argument(1,filename)
 call read_input(trim(filename),workspace=parser,status=status)
 if(status/=0)stop 1
 calc_mode='GS'
 call init_dft(nproc_group_global,info,lg,mg,system,stencil,fg,poisson,srg,srg_scalar,ofile,unfold)
 call allocate_scalar(mg,rho);call allocate_scalar(mg,ft);call allocate_scalar(mg,cg)
 dv=system%hvol
 allocate(shapes(mg%is(1):mg%ie(1),mg%is(2):mg%ie(2),mg%is(3):mg%ie(3),2))
 open(newunit=unit,file='poisson-reference.dat',status='new')
 write(unit,'(a)')'# sigma Q offset_ft_minus_cg weighted_nonconstant_RMS E_H_FT E_H_CG CG_analytic_RMS G0_coefficient'
 open(newunit=line_unit,file='potential-line.dat',status='new')
 write(line_unit,'(a)')'# sigma z V_FT V_CG V_Gaussian_infinite'
 do case_id=1,2
 sigma=1d0
 if(case_id==2)sigma=1.4d0
 rho%f=0d0;ft%f=0d0;cg%f=0d0
 do iz=mg%is(3),mg%ie(3)
 do iy=mg%is(2),mg%ie(2)
 do ix=mg%is(1),mg%ie(1)
 radius=sqrt(lg%coordinate(ix,1)**2+lg%coordinate(iy,2)**2+lg%coordinate(iz,3)**2)
 rho%f(ix,iy,iz)=exp(-(radius/sigma)**2)
 enddo
 enddo
 enddo
 charge=sum(rho%f)*dv;rho%f=rho%f/charge;charge=sum(rho%f)*dv
 shapes(:,:,:,case_id)=rho%f
 method_poisson='ft'
 call hartree(lg,mg,info,system,fg,poisson,srg_scalar,stencil,rho,ft)
 method_poisson='cg'
 call hartree(lg,mg,info,system,fg,poisson,srg_scalar,stencil,rho,cg)
 offset=sum(rho%f*(ft%f-cg%f))*dv/charge
 nonconstant=sqrt(sum(rho%f*(ft%f-cg%f-offset)**2)*dv/charge)
 eh_ft=.5d0*sum(rho%f*ft%f)*dv;eh_cg=.5d0*sum(rho%f*cg%f)*dv
 analytic_error=0d0
 do iz=mg%is(3),mg%ie(3)
 do iy=mg%is(2),mg%ie(2)
 do ix=mg%is(1),mg%ie(1)
 radius=sqrt(lg%coordinate(ix,1)**2+lg%coordinate(iy,2)**2+lg%coordinate(iz,3)**2)
 exact=2d0*charge/(sqrt(pi)*sigma)
 if(radius>1d-12)exact=charge*erf(radius/sigma)/radius
 analytic_error=analytic_error+rho%f(ix,iy,iz)*(cg%f(ix,iy,iz)-exact)**2*dv
 enddo
 enddo
 enddo
 analytic_error=sqrt(analytic_error/charge)
 write(unit,'(8es26.17)')sigma,charge,offset,nonconstant,eh_ft,eh_cg,analytic_error,fg%coef(1,1,1)
 print *,'REFERENCE_AUDIT sigma,Q,offset,nonconstant,EH_FT,EH_CG,CG_error,G0: ', &
 sigma,charge,offset,nonconstant,eh_ft,eh_cg,analytic_error,fg%coef(1,1,1)
 cx=mg%is(1)-1+minloc(abs(lg%coordinate(mg%is(1):mg%ie(1),1)),dim=1)
 cy=mg%is(2)-1+minloc(abs(lg%coordinate(mg%is(2):mg%ie(2),2)),dim=1)
 do iz=mg%is(3),mg%ie(3)
 radius=sqrt(lg%coordinate(cx,1)**2+lg%coordinate(cy,2)**2+lg%coordinate(iz,3)**2)
 exact=2d0*charge/(sqrt(pi)*sigma)
 if(radius>1d-12)exact=charge*erf(radius/sigma)/radius
 write(line_unit,'(5es26.17)')sigma,lg%coordinate(iz,3),ft%f(cx,cy,iz),cg%f(cx,cy,iz),exact
 enddo
 enddo
 close(unit);close(line_unit)
 ! Isolate Hartree bookkeeping with a synthetic band expectation <V_H>.
 ! This is not an SCF/eigensystem or an FT-versus-CG absolute-energy test.
 call allocate_scalar(mg,rhos(1));call allocate_scalar(mg,vxc(1));vxc(1)%f=0d0
 if(allocated(system%rocc))deallocate(system%rocc)
 allocate(system%rocc(system%no,system%nk,1));system%rocc=0d0;system%rocc(1,1,1)=1d0
 allocate(energy%esp(system%no,system%nk,1))
 energy%E_xc=0d0;energy%E_ion_ion=0d0;system%xc_payload%e_tau=0d0
 yn_jm='y';yn_fix_func='n';theory='dft';method_poisson='ft'
 eps=1d-4
 do sample=1,3
 lambda=.5d0+(sample-2)*eps
 rho%f=(1d0-lambda)*shapes(:,:,:,1)+lambda*shapes(:,:,:,2)
 call hartree(lg,mg,info,system,fg,poisson,srg_scalar,stencil,rho,ft)
 eh(sample)=.5d0*sum(rho%f*ft%f)*dv
 variation(sample)=sum((shapes(:,:,:,2)-shapes(:,:,:,1))*ft%f)*dv
 energy%esp=0d0;energy%esp(1,1,1)=2d0*eh(sample)
 rhos(1)%f=rho%f
 call calc_Total_Energy_isolated(system,info,lg,mg,pp,ppg,fg,poisson,rhos,ft,vxc,.false.,energy)
 reported(sample)=energy%E_tot
 enddo
 derivative=(eh(3)-eh(1))/(2d0*eps);expected=variation(2)
 if(abs(derivative-expected)>1d-9)stop 61
 if(abs(sum((shapes(:,:,:,2)-shapes(:,:,:,1)))*dv)>1d-12)stop 62
 open(newunit=audit_unit,file='fixed-charge-variation.dat',status='new')
 write(audit_unit,'(a)')'# dEH/dlambda integral_delta_rho_VH dReported/dlambda difference_from_variational'
 write(audit_unit,'(4es26.17)')derivative,expected, &
 (reported(3)-reported(1))/(2d0*eps),(reported(3)-reported(1))/(2d0*eps)-expected
 close(audit_unit)
 print *,'FIXED_CHARGE_VARIATION Hartree derivative, Hamiltonian, reported derivative: ', &
 derivative,expected,(reported(3)-reported(1))/(2d0*eps)
 if(abs((reported(3)-reported(1))/(2d0*eps)-expected)>1d-9)stop 63
 ! A fixed smooth electron-ion surrogate enters through the same Hamiltonian
 ! expectation, not through an independently reconstructed reciprocal source.
 do sample=1,3
 lambda=.5d0+(sample-2)*eps
 rho%f=(1d0-lambda)*shapes(:,:,:,1)+lambda*shapes(:,:,:,2)
 call hartree(lg,mg,info,system,fg,poisson,srg_scalar,stencil,rho,ft)
 external(sample)=sum(rho%f*(-.2d0*shapes(:,:,:,1)))*dv
 energy%esp=0d0;energy%esp(1,1,1)=2d0*eh(sample)+external(sample)
 rhos(1)%f=rho%f
 call calc_Total_Energy_isolated(system,info,lg,mg,pp,ppg,fg,poisson,rhos,ft,vxc,.false.,energy)
 local_energy(sample)=energy%E_tot
 if(abs(local_energy(sample)-eh(sample)-external(sample))>1d-11)stop 64
 enddo
 expected=variation(2)+sum((shapes(:,:,:,2)-shapes(:,:,:,1))*(-.2d0*shapes(:,:,:,1)))*dv
 if(abs((local_energy(3)-local_energy(1))/(2d0*eps)-expected)>1d-9)stop 65
 ! A constant in the one-body external potential contributes N*C once.
 constant=.137d0;base_energy=local_energy(3)
 energy%esp(1,1,1)=energy%esp(1,1,1)+constant
 call calc_Total_Energy_isolated(system,info,lg,mg,pp,ppg,fg,poisson,rhos,ft,vxc,.false.,energy)
 shifted=energy%E_tot-base_energy
 if(abs(shifted-constant)>1d-11)stop 66
 print *,'PASS: fixed-charge energy derivative, local external energy and one-body reference shift; ',shifted
 open(newunit=audit_unit,file='energy-components.dat',status='new')
 write(audit_unit,'(a)')'# lambda EH Hartree_assembly external_energy full_assembly'
 do sample=1,3
 write(audit_unit,'(5es26.17)') .5d0+(sample-2)*eps,eh(sample),reported(sample),external(sample),local_energy(sample)
 enddo
 close(audit_unit)



 print *,'Poisson reference audit complete; no GS or physical convergence acceptance is claimed.'
 call end_parallel
end program
'''


FORCE_ENERGY_TEST = r"""program force_energy_audit
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 character(1024)::root,line,base,folder
 character(64),allocatable::names(:)
 real(8),allocatable::step(:),energies(:)
 real(8)::residual,threshold,reference(3),difference,relative,fd
 integer::unit,i,j,natom,converged,iterations,table,count
 call get_command_argument(1,root)
 base=trim(root)//'/../c2h2-consistent-energy'
 call read_force(trim(base)//'/gs_forces.dat',reference)
 open(newunit=unit,file=trim(root)//'/scan.dat',status='old',action='read')
 read(unit,*)count
 if(count<1)stop 77
 allocate(step(count),names(2*count),energies(2*count))
 do i=1,count
 read(unit,*)step(i),names(2*i-1),names(2*i)
 if(.not.ieee_is_finite(step(i)))stop 78
 if(step(i)<=0d0)stop 79
 enddo
 close(unit)
 do i=1,2*count
 folder=trim(root)//'/'//names(i)
 open(newunit=unit,file=trim(folder)//'/gs_status.dat',status='old',action='read')
 read(unit,'(a)')line
 if(trim(line)/='SALMONPY_GS_V1')stop 80
 read(unit,*)converged,iterations
 read(unit,*)residual,threshold,energies(i)
 close(unit)
 if(converged/=1.or..not.ieee_is_finite(energies(i)))stop 71
 if(.not.ieee_is_finite(residual))stop 72
 if(.not.ieee_is_finite(threshold))stop 81
 if(threshold<=0d0.or.residual<0d0)stop 82
 if(residual>threshold)stop 73
 enddo
 open(newunit=table,file='force-energy-comparison.dat',status='new')
 write(table,'(a)')'# displacement_bohr force_fd force_reported absolute_error relative_error'
 do i=1,count
 fd=-(energies(2*i-1)-energies(2*i))/(2d0*step(i))
 difference=abs(fd-reference(3));relative=difference/max(abs(fd),abs(reference(3)),1d-14)
 write(table,'(5es26.17)')step(i),fd,reference(3),difference,relative
 print *,'FORCE_AUDIT h,finite_difference,reported,absolute,relative: ',step(i),fd,reference(3),difference,relative
 enddo
 close(table)
 print *,'Force audit recorded; physical convergence and acceptance require review.'
contains
 subroutine read_force(path,force)
 character(*),intent(in)::path
 real(8),intent(out)::force(3)
 integer::u,j
 character(80)::header
 open(newunit=u,file=path,status='old',action='read')
 read(u,'(a)')header
 if(trim(header)/='SALMONPY_FORCES_V1')stop 74
 read(u,*)natom
 if(natom<1)stop 75
 read(u,*)force
 do j=1,3
 if(.not.ieee_is_finite(force(j)))stop 76
 enddo
 close(u)
 end subroutine
end program
"""

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='new external build/record directory')
    parser.add_argument('--blas',type=Path,required=True,help='BLAS/LAPACK library')
    parser.add_argument('--libxc',type=Path,required=True,help='Libxc C library')
    parser.add_argument('--compiler',default='gfortran')
    parser.add_argument('--salmon-build',type=Path,help='existing compatible CMake build; optional isolated-Poisson check')
    parser.add_argument('--mpi-compiler',default='mpifort')
    parser.add_argument('--poisson-reference',type=Path,help='GS-free actual FT/CG potential-reference audit from a PZ input')
    parser.add_argument('--force-results',type=Path,help='analyze recorded C2H2 force trials listed in scan.dat; starts no SCF')
    parser.add_argument('--scf-adapter',action='store_true',help='check real SCF adapter with matching compiled kernel objects')
    parser.add_argument('--use-built-kernels',action='store_true',help='use matching CMake compiled kernels after source-byte checks')
    parser.add_argument('--pair-ranks',nargs='+',type=int,help='also run pair MPI/OMP checks at these rank counts')
    parser.add_argument('--pair-threads',nargs='+',type=int,default=[1,2],help='OMP teams for pair checks')
    args=parser.parse_args()
    if args.poisson_reference is not None and not args.use_built_kernels:
        parser.error('--poisson-reference requires matching compiled kernel objects')
    if args.scf_adapter and not args.use_built_kernels:
        parser.error('--scf-adapter requires --use-built-kernels and a fresh full build')
    if args.use_built_kernels and args.salmon_build is None:
        parser.error('--use-built-kernels requires --salmon-build')
    if args.pair_ranks is not None and args.salmon_build is None:
        parser.error('--pair-ranks requires --salmon-build')
    if any(n<1 for n in (args.pair_ranks or [])+args.pair_threads):
        parser.error('rank/thread counts must be positive')
    repo=Path(__file__).resolve().parents[1]
    out=args.output.resolve();out.mkdir(exist_ok=False)
    checker=repo/'tools/check_forbidden_eigensolvers.py'
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1',OMP_DYNAMIC='FALSE',OMP_MAX_ACTIVE_LEVELS='1')
    commands=[]
    def run(command,cwd=None):
        command=list(map(str,command));commands.append(command)
        subprocess.run(command,cwd=cwd or out,env=env,check=True)
    def audit_source(path):run([sys.executable,checker,'--source-root',path])
    def audit_objects(path):run([sys.executable,checker,'--object-tree',path])
    (out/'check.f90').write_text(CORE_TEST, encoding='utf-8')
    audit_source(repo/'runtime/sources/solver/src');audit_source(out)
    flags=['-O0','-g','-fopenmp','-fcheck=all','-ffree-line-length-none','-J',out,'-I',out]
    objects=[]
    for name in ['exx_ace','exx_isolated','hybrid_semilocal']:
        obj=out/(name+'.o');run([args.compiler,*flags,'-c',repo/('runtime/sources/solver/src/xc/'+name+'.f90'),'-o',obj]);objects.append(obj)
    run([args.compiler,*flags,'-c',out/'check.f90','-o',out/'check.o']);objects.append(out/'check.o')
    audit_objects(out)
    run([args.compiler,'-fopenmp',*objects,args.blas.resolve(),args.libxc.resolve(),'-o',out/'check'])
    run([out/'check'])
    if args.force_results is not None:
        (out/'force_audit.f90').write_text(FORCE_ENERGY_TEST, encoding='utf-8')
        audit_source(out)
        run([args.compiler,*flags,'-c',out/'force_audit.f90','-o',out/'force_audit.o'])
        audit_objects(out)
        run([args.compiler,'-fopenmp',out/'force_audit.o','-o',out/'force_audit'])
        run([out/'force_audit',args.force_results.resolve()])
    if args.salmon_build is not None:
        build=args.salmon_build.resolve();link=build/'src/CMakeFiles/salmon.dir/link.txt'
        if not link.is_file():raise ValueError('a compatible CMake SALMON build is required')
        full=out/'salmon';full.mkdir();(full/'check.f90').write_text(SALMON_TEST, encoding='utf-8')
        audit_source(full)
        extra={}
        sources=[repo/'runtime/sources/solver/src/ext/FFTE/pzfft3dv_mod.f']
        sources += [repo/'runtime/sources/solver/src/poisson/poisson_isolated.f90']
        sources += [repo/('runtime/sources/solver/src/xc/'+name+'.f90')
                    for name in ['exx_isolated','exx_isolated_fft','exx_isolated_hartree','hybrid_semilocal']]
        if args.poisson_reference is not None:
            sources += [repo/'runtime/sources/solver/src/common/total_energy.f90']
        if args.scf_adapter:
            sources += [repo/'runtime/sources/solver/src'/name for name in (
                'xc/exx_native.f90','xc/exx_rt_state.f90','xc/exx_functional.f90',
                'xc/salmon_xc.f90','common/total_energy.f90','common/force.f90',
                'so/noncollinear_module.f90','gs/main_dft.f90','io/inputoutput.f90')]
        if args.use_built_kernels:
            cache=(build/'CMakeCache.txt').read_text(encoding='utf-8')
            home=next(line.split('=',1)[1] for line in cache.splitlines()
                      if line.startswith('CMAKE_HOME_DIRECTORY:'))
            for source in sources:
                relative=source.relative_to(repo/'runtime/sources/solver')
                if (Path(home)/relative).read_bytes()!=source.read_bytes():
                    raise ValueError('CMake kernel source differs: '+str(relative))
        else:
            for source in sources:
                name=source.stem
                obj=full/(name+'.o')
                run([args.mpi_compiler,*flags,'-cpp','-fallow-argument-mismatch','-I',full,'-I',build,
                     '-c',source,'-o',obj]);extra[name]=obj
        run([args.mpi_compiler,*flags,'-I',full,'-I',build,'-c',full/'check.f90','-o',full/'check.o'])
        audit_objects(build);audit_objects(out)
        arguments=shlex.split(link.read_text(encoding='utf-8'));linked=[];index=0;replaced=set()
        while index<len(arguments):
            value=arguments[index]
            if arguments[index:index+2]==['-framework','Accelerate']:
                index+=2;continue
            if value=='-o':linked+=['-o',str(full/'check')];index+=2;continue
            if value.endswith('/main.f90.o'):index+=1;continue
            if value.endswith('.o'):
                obj=Path(value)
                # Every linked application object must be inside an audited tree.
                resolved=(build/'src'/obj).resolve() if not obj.is_absolute() else obj.resolve()
                if not resolved.is_relative_to(build):raise ValueError('application object outside audited build')
                for name,path in extra.items():
                    if value.endswith('/'+name+'.f90.o') or value.endswith('/'+name+'.f.o'):
                        value=str(path);replaced.add(name)
            linked.append(value);index+=1
        linked.extend(str(path) for name,path in extra.items() if name not in replaced)
        linked.extend(map(str,[full/'check.o',args.blas.resolve()]))
        run(linked,build/'src');run([full/'check'])
        if args.poisson_reference is not None:
            (full/'reference.f90').write_text(POISSON_REFERENCE_TEST, encoding='utf-8')
            audit_source(full)
            run([args.mpi_compiler,*flags,'-I',build,'-c',full/'reference.f90','-o',full/'reference.o'])
            audit_objects(out)
            reference_link=[str(full/'reference') if str(x)==str(full/'check') else
                            str(full/'reference.o') if str(x)==str(full/'check.o') else x for x in linked]
            run(reference_link,build/'src')
            reference_directory=full/'potential-reference'
            reference_directory.mkdir()
            run([full/'reference',args.poisson_reference.resolve()],reference_directory)
        if args.scf_adapter:
            (full/'scf.f90').write_text(SCF_ADAPTER_TEST, encoding='utf-8')
            audit_source(full)
            run([args.mpi_compiler,*flags,'-I',build,'-c',full/'scf.f90','-o',full/'scf.o'])
            audit_objects(out)
            scf_link=[str(full/'scf') if str(x)==str(full/'check') else
                      str(full/'scf.o') if str(x)==str(full/'check.o') else x for x in linked]
            from build_embedded_tddft import mpi_link_command
            run(mpi_link_command(scf_link),build/'src')
            for components in ('scalar','soc'):
                for threads in args.pair_threads:
                    env['OMP_NUM_THREADS']=str(threads)
                    run([full/'scf',components])
            env['OMP_NUM_THREADS']='1'
            for name in ('test_pre_scf_state','test_xc_input_config','test_hse_explicit_state','test_hse_native_resources'):
                source=repo/'tests/native'/(name+'.f90')
                run([args.mpi_compiler,*flags,'-I',build,'-c',source,'-o',full/(name+'.o')])
                audit_objects(out)
                regression_link=[str(full/name) if str(x)==str(full/'check') else
                                 str(full/(name+'.o')) if str(x)==str(full/'check.o') else x for x in linked]
                run(regression_link,build/'src')
                test_directory=full/(name+'-run')
                test_directory.mkdir()
                run([full/name],test_directory)
                if name=='test_hse_native_resources':
                    direct_directory=full/(name+'-direct-run')
                    direct_directory.mkdir()
                    run([full/name,'full'],direct_directory)
            (full/'input.f90').write_text(SCF_INPUT_TEST, encoding='utf-8')
            audit_source(full)
            run([args.mpi_compiler,*flags,'-I',build,'-c',full/'input.f90','-o',full/'input.o'])
            audit_objects(out)
            input_link=[str(full/'input') if str(x)==str(full/'check') else
                        str(full/'input.o') if str(x)==str(full/'check.o') else x for x in linked]
            run(input_link,build/'src')
            for variant in ('b3lyp','b3lyp3','b3lyp5'):
                content="""&calculation
 theory='dft'
/
&control
 sysname='synthetic_input'
/
&units
 unit_system='au'
/
&system
 yn_periodic='n', spin='unpolarized', yn_spinorbit='n', al=8,8,8, nelem=1, natom=1, nelec=2, nstate=2
/
&pseudo
 izatom(1)=2, lloc_ps(1)=0, file_pseudo(1)='unused_rps.dat'
/
&functional
 xc='FUNCTIONAL'
/
&rgrid
 num_rgrid=8,8,8
/
&kgrid
 num_kgrid=1,1,1
/
&poisson
 method_poisson='ft'
/
&scf
 nscf=20
/
&atomic_coor
 'He' 0 0 0 1
/
"""
                filename=full/(variant+'.inp')
                filename.write_text(content.replace('FUNCTIONAL',variant), encoding='utf-8')
                input_directory=full/(variant+'-input-run')
                input_directory.mkdir()
                run([full/'input',filename,variant],input_directory)
                # Exercise the Python molecular input and production parser in
                # one process. Only synthetic spinors enter the SCF kernels.
                sys.path.insert(0, str(repo))
                try:
                    from salmonpy.dft import DFT, Pseudopotential
                finally:
                    sys.path.pop(0)
                upf = (b'<UPF version="2.0.1"><PP_HEADER pseudo_type="NC" is_paw="F" '
                       b'is_ultrasoft="F" relativistic="full" has_so="T" z_valence="2" '
                       b'functional="PBE"/><PP_SPIN_ORB/></UPF>')
                model = DFT.molecule([2], [[0, 0, 0]], [8]*3, [Pseudopotential(2, 2, '.upf', upf)],
                                     electrons=2, states=2, grid=[8]*3, xc=variant, spin_orbit=True)
                soc_dir = full/(variant+'-soc-input')
                soc_dir.mkdir()
                (soc_dir/'gs.inp').write_text(model.input_text(), encoding='utf-8')
                for asset, data in model.input_assets:
                    (soc_dir/asset).write_bytes(data)
                run([full/'scf','soc','gs.inp'],soc_dir)
        if args.pair_ranks is not None:
            (full/'pair.f90').write_text(PAIR_MPI_TEST, encoding='utf-8')
            audit_source(full)
            run([args.mpi_compiler,*flags,'-I',full,'-I',build,'-c',full/'pair.f90','-o',full/'pair.o'])
            audit_objects(out)
            pair_link=[str(full/'pair') if str(x)==str(full/'check') else
                       str(full/'pair.o') if str(x)==str(full/'check.o') else x for x in linked]
            run(pair_link,build/'src')
            for ranks in args.pair_ranks:
                for threads in args.pair_threads:
                    run(['mpiexec','-n',ranks,full/'pair',threads])
            if 4 in args.pair_ranks:
                run(['mpiexec','-n',4,full/'pair',2,'split'])
    report={'passed':True,'scope':'synthetic isolated exact action/ACE and B3LYP semilocal backend; not SCF/RT convergence',
            'B3LYP_variants':{'b3lyp':402,'b3lyp3':394,'b3lyp5':475},'exact_fraction':.2,'complex_two_orbital_real_Poisson_solves':{'full':8,'Hermitian':4},
            'real_two_orbital_real_Poisson_solves':{'full':8,'Hermitian':3},
            'isolated_SALMON_Poisson_checked':args.salmon_build is not None,
            'isolated_FFTE_vs_direct_FT_and_interleaved_grids':args.salmon_build is not None,
            'Hartree_FFT_energy_derivative_and_resource_isolation':args.salmon_build is not None,
            'periodic_and_isolated_FFT_interleaving':args.salmon_build is not None,
            'used_CMake_compiled_kernels':args.use_built_kernels,'pair_MPI_ranks':args.pair_ranks,'pair_OMP_teams':args.pair_threads if args.pair_ranks else None,
            'SCF_adapter_checked':args.scf_adapter,'GS_calculations':0,'commands':commands,'binary_sha256':hashlib.sha256((out/'check').read_bytes()).hexdigest()}
    (out/'checks.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')

if __name__=='__main__':main()

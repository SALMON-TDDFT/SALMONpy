! Read-only manual predictor assessment; no solver state or GS data.
module molecular_predictor_probe
use iso_c_binding
use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_positive_inf
implicit none
contains
integer(c_int) function predictor_probe(nt,np,e,h,stats) bind(C) result(code)
 integer(c_int),value::nt,np
 real(c_double),intent(in)::e(3,np,nt),h(3,np,nt)
 real(c_double),intent(out)::stats(8)
 real(c_double)::ep,hp,de,dh,se,sh,count
 integer::n,p,d
 code=1;stats=0d0;se=0d0;sh=0d0
 if(nt<4.or.np<1)return
 code=4
 do n=1,nt
  do p=1,np
   do d=1,3
    if(.not.ieee_is_finite(e(d,p,n)).or..not.ieee_is_finite(h(d,p,n)))return
    stats(5)=max(stats(5),abs(e(d,p,n)));stats(6)=max(stats(6),abs(h(d,p,n)))
   enddo
  enddo
 enddo
 do n=4,nt
  do p=1,np
   do d=1,3
    ep=3d0*e(d,p,n-1)-3d0*e(d,p,n-2)+e(d,p,n-3)
    hp=3d0*h(d,p,n-1)-3d0*h(d,p,n-2)+h(d,p,n-3)
    de=ep-e(d,p,n);dh=hp-h(d,p,n)
    stats(1)=max(stats(1),abs(de));stats(3)=max(stats(3),abs(dh))
    se=se+de*de;sh=sh+dh*dh
   enddo
  enddo
 enddo
 count=real(nt-3,c_double)*real(np,c_double)*3d0
 stats(2)=sqrt(se/count);stats(4)=sqrt(sh/count)
 if(stats(5)>0d0)stats(7)=stats(1)/stats(5)
 if(stats(6)>0d0)stats(8)=stats(3)/stats(6)
 do d=1,8
  if(.not.ieee_is_finite(stats(d)))return
 enddo
 code=0
end function
integer(c_int) function predictor_self_test() bind(C) result(code)
 real(c_double)::e(3,1,8),h(3,1,8),stats(8)
 integer::n
 do n=1,8
  e(:,:,n)=real(n,c_double)**3;h(:,:,n)=2d0*e(:,:,n)
 enddo
 code=2
 if(predictor_probe(8,1,e,h,stats)/=0)return
 if(abs(stats(1)-6d0)>1d-12.or.abs(stats(2)-6d0)>1d-12)return
 if(abs(stats(3)-12d0)>1d-12.or.abs(stats(4)-12d0)>1d-12)return
 e(3,1,8)=ieee_value(0d0,ieee_quiet_nan)
 if(predictor_probe(8,1,e,h,stats)/=4)return
 e(3,1,8)=512d0;h(1,1,1)=ieee_value(0d0,ieee_positive_inf)
 if(predictor_probe(8,1,e,h,stats)/=4)return
 code=0
end function
end module

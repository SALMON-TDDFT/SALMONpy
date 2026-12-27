! Copyright 2026 SALMON developers. Apache-2.0.
! Critical-point dielectric terms, atomic Gaussian units, exp(-i w t):
!   eps(w) = eps_inf + sum_q (a_q - i w b_q) / (w0_q**2 - w**2 - i gamma_q w)
! b = 0 reproduces a Lorentz-Drude term with a = f*wp**2.
! Status: 0 OK, 1 out of range or singular, 4 nonfinite input or result.
module salmonpy_critical_point
  use,intrinsic :: iso_fortran_env,only:real64
  use,intrinsic :: ieee_arithmetic,only:ieee_is_finite
  implicit none
  private
  public :: cp_validate,cp_permittivity,cp_min_imag,cp_high_frequency
contains
  subroutine cp_validate(n,a,b,omega,gamma,eps,status)
    integer,intent(in) :: n
    real(real64),intent(in) :: a(n),b(n),omega(n),gamma(n),eps
    integer,intent(out) :: status
    integer :: q
    status=0
    if(n<1)then
      status=1; return
    endif
    if(.not.ieee_is_finite(eps))then
      status=4; return
    endif
    do q=1,n
      if(.not.ieee_is_finite(a(q)).or..not.ieee_is_finite(b(q)).or. &
         .not.ieee_is_finite(omega(q)).or..not.ieee_is_finite(gamma(q)))then
        status=4; return
      endif
    enddo
    if(eps<=0d0)then
      status=1; return
    endif
    do q=1,n
      if(omega(q)<0d0.or.gamma(q)<0d0)then
        status=1; return
      endif
      if(omega(q)==0d0.and.gamma(q)==0d0)then
        status=1; return
      endif
    enddo
  end subroutine

  subroutine cp_permittivity(n,a,b,omega,gamma,eps,nw,w,out_complex,status)
    integer,intent(in) :: n,nw
    real(real64),intent(in) :: a(n),b(n),omega(n),gamma(n),eps,w(nw)
    complex(real64),intent(out) :: out_complex(nw)
    integer,intent(out) :: status
    complex(real64) :: value,denominator
    integer :: k,q
    call cp_validate(n,a,b,omega,gamma,eps,status)
    if(status/=0)return
    if(nw<0)then
      status=1; return
    endif
    do k=1,nw
      if(.not.ieee_is_finite(w(k)))then
        status=4; return
      endif
      value=cmplx(eps,0d0,kind=real64)
      do q=1,n
        denominator=cmplx(omega(q)*omega(q)-w(k)*w(k),-gamma(q)*w(k),kind=real64)
        if(abs(w(k))==omega(q).and.(gamma(q)==0d0.or.w(k)==0d0))then
          status=1; return
        endif
        if(denominator==cmplx(0d0,0d0,kind=real64))then
          status=1; return
        endif
        value=value+cmplx(a(q),-w(k)*b(q),kind=real64)/denominator
      enddo
      if(.not.ieee_is_finite(real(value,kind=real64)).or..not.ieee_is_finite(aimag(value)))then
        status=4; return
      endif
      out_complex(k)=value
    enddo
  end subroutine

  ! Minimum of Im eps over the supplied grid only; the grid is built by the caller.
  subroutine cp_min_imag(n,a,b,omega,gamma,eps,nw,w,min_value,at_w,status)
    integer,intent(in) :: n,nw
    real(real64),intent(in) :: a(n),b(n),omega(n),gamma(n),eps,w(nw)
    real(real64),intent(out) :: min_value,at_w
    integer,intent(out) :: status
    complex(real64),allocatable :: values(:)
    integer :: k
    min_value=0d0; at_w=0d0
    call cp_validate(n,a,b,omega,gamma,eps,status)
    if(status/=0)return
    if(nw<1)then
      status=1; return
    endif
    allocate(values(nw))
    call cp_permittivity(n,a,b,omega,gamma,eps,nw,w,values,status)
    if(status/=0)return
    min_value=aimag(values(1)); at_w=w(1)
    do k=2,nw
      if(aimag(values(k))<min_value)then
        min_value=aimag(values(k)); at_w=w(k)
      endif
    enddo
  end subroutine
  ! Exact high-frequency passivity condition (no grid). For real w > 0
  !   Im eps(w) = sum_q w*(a_q*gamma_q - b_q*w0_q**2 + b_q*w**2)/|w0_q**2 - w**2 - i*gamma_q*w|**2
  !             = leading/w + following/w**3 + O(w**-5),
  !   leading = sum_q b_q,  following = sum_q (a_q*gamma_q + b_q*w0_q**2 - b_q*gamma_q**2).
  ! passive=1 when leading > tol_lead, or |leading| <= tol_lead and following >= -tol_next;
  ! tol_lead = 64*epsilon*sum|b_q| and tol_next = 64*epsilon*sum(|a_q*gamma_q|+|b_q|*(w0_q**2+gamma_q**2))
  ! absorb the rounding of the sums (a leading term within tol_lead is treated as zero).
  subroutine cp_high_frequency(n,a,b,omega,gamma,eps,leading,following,passive,status)
    integer,intent(in) :: n
    real(real64),intent(in) :: a(n),b(n),omega(n),gamma(n),eps
    real(real64),intent(out) :: leading,following
    integer,intent(out) :: passive,status
    real(real64) :: scale_lead,scale_next,tol_lead,tol_next
    integer :: q
    leading=0d0; following=0d0; passive=0
    call cp_validate(n,a,b,omega,gamma,eps,status)
    if(status/=0)return
    scale_lead=0d0; scale_next=0d0
    do q=1,n
      leading=leading+b(q)
      following=following+(a(q)*gamma(q)+b(q)*omega(q)*omega(q)-b(q)*gamma(q)*gamma(q))
      scale_lead=scale_lead+abs(b(q))
      scale_next=scale_next+abs(a(q)*gamma(q))+abs(b(q))*(omega(q)*omega(q)+gamma(q)*gamma(q))
    enddo
    if(.not.ieee_is_finite(leading).or..not.ieee_is_finite(scale_lead).or. &
       .not.ieee_is_finite(following).or..not.ieee_is_finite(scale_next))then
      leading=0d0; following=0d0; status=4; return
    endif
    tol_lead=64d0*epsilon(1d0)*scale_lead
    tol_next=64d0*epsilon(1d0)*scale_next
    if(leading>tol_lead)then
      passive=1
    elseif(abs(leading)<=tol_lead.and.following>=-tol_next)then
      passive=1
    endif
  end subroutine
end module salmonpy_critical_point

! Copyright 2026 SALMON developers. Apache-2.0.
! Atomic-unit pulse preparation and macroscopic field updates. No global state or I/O.
module salmonpy_macroscopic_fields
  use iso_c_binding, only: c_int, c_double
  implicit none
  private
  public :: sp_field_pulse_samples, sp_field_electric, sp_field_pack_pair, sp_field_integrate_e
  public :: sp_field_longitudinal_step, sp_field_thin_film_step, sp_field_weyl_step, sp_field_centered_e
  public :: sp_field_history_mix
contains
  ! Caller-owned causal vector history. No communication, allocation or persistent state.
  integer(c_int) function sp_field_history_mix(np,weight,checked,base,newer,older,result) bind(C) result(status)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer(c_int),value :: np,checked
    real(c_double),value :: weight
    real(c_double),intent(in) :: base(3,np),newer(3,np),older(3,np)
    real(c_double),intent(out) :: result(3,np)
    real(c_double) :: value
    integer :: i,d
    status=1
    if(np<0.or..not.ieee_is_finite(weight))return
    status=4
    do i=1,np
      do d=1,3
        if(checked/=0)then
          if(.not.ieee_is_finite(base(d,i)))return
          if(.not.ieee_is_finite(newer(d,i)))return
          if(.not.ieee_is_finite(older(d,i)))return
        endif
        value=base(d,i)+weight*(newer(d,i)-older(d,i))
        if(checked/=0)then
          if(.not.ieee_is_finite(value))return
        endif
        result(d,i)=value
      enddo
    enddo
    status=0
  end function

  integer(c_int) function sp_field_pulse_samples(nt,np,time,parameters,values) bind(C) result(status)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer(c_int), value :: nt,np
    real(c_double), intent(in) :: time(nt),parameters(8,np)
    real(c_double), intent(out) :: values(3,nt)
    real(c_double) :: u,amplitude,pi,norm
    integer :: n,p,d
    status=1
    if(nt<2.or.np<0)return
    do n=1,nt
      if(.not.ieee_is_finite(time(n)))return
      if(n>1)then
        if(time(n)<=time(n-1))return
      endif
    enddo
    do p=1,np
      do d=1,8
        if(.not.ieee_is_finite(parameters(d,p)))return
      enddo
      if(parameters(1,p)<0d0.or.parameters(2,p)<=0d0.or.parameters(3,p)<=0d0)return
      norm=0d0
      do d=6,8
        norm=norm+parameters(d,p)**2
      enddo
      if(.not.ieee_is_finite(norm))return
      if(abs(sqrt(norm)-1d0)>1d-12)return
    enddo
    pi=acos(-1d0)
    values=0d0
    status=4
    do p=1,np
      do n=1,nt
        u=time(n)-parameters(4,p)-.5d0*parameters(3,p)
        if(.not.ieee_is_finite(u))return
        if(abs(u)>=.5d0*parameters(3,p))cycle
        amplitude=-parameters(1,p)/parameters(2,p)*cos(pi*u/parameters(3,p))**2 &
                  *sin(parameters(2,p)*u+2d0*pi*parameters(5,p))
        if(.not.ieee_is_finite(amplitude))return
        do d=1,3
          values(d,n)=values(d,n)+amplitude*parameters(5+d,p)
          if(.not.ieee_is_finite(values(d,n)))return
        enddo
      enddo
    enddo
    status=0
  end function

  integer(c_int) function sp_field_electric(nt,time,vector_potential,electric) bind(C) result(status)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer(c_int), value :: nt
    real(c_double), intent(in) :: time(nt),vector_potential(3,nt)
    real(c_double), intent(out) :: electric(3,nt-1)
    real(c_double) :: interval
    integer :: n,d
    status=1
    if(nt<2)return
    do n=1,nt
      if(.not.ieee_is_finite(time(n)))return
      if(n>1)then
        if(time(n)<=time(n-1))return
      endif
      do d=1,3
        if(.not.ieee_is_finite(vector_potential(d,n)))return
      enddo
    enddo
    status=4
    do n=2,nt
      interval=time(n)-time(n-1)
      if(.not.ieee_is_finite(interval))return
      do d=1,3
        electric(d,n-1)=-(vector_potential(d,n)-vector_potential(d,n-1))/interval
        if(.not.ieee_is_finite(electric(d,n-1)))return
      enddo
    enddo
    status=0
  end function
  integer(c_int) function sp_field_longitudinal_step(dt,n,checked,old,external,current,ind,total) &
      bind(C) result(status)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    real(c_double), value :: dt
    integer(c_int), value :: n,checked
    real(c_double), intent(in) :: old(3,2),external(3),current(3)
    real(c_double), intent(out) :: ind(3,2),total(3)
    real(c_double), volatile :: part,feedback
    integer :: d
    status=1
    if(n<0.or.dt<=0d0)return
    if(checked/=0)then
      if(.not.ieee_is_finite(dt))return
    endif
    status=4
    do d=1,3
      ind(d,1)=old(d,2)
      if(n==0)then
        ind(d,2)=0d0
      else
        part=2d0*old(d,2)
        part=part-old(d,1)
        feedback=4d0*acos(-1d0)*current(d)
        feedback=feedback*(dt*dt)
        ind(d,2)=part+feedback
      endif
      total(d)=external(d)+ind(d,2)
      if(checked/=0)then
        if(.not.ieee_is_finite(ind(d,2)))return
        if(.not.ieee_is_finite(total(d)))return
      endif
    enddo
    status=0
  end function

  integer(c_int) function sp_field_thin_film_step(dt,thickness,n1,n2,n,checked,old,previous,external,current, &
      reflected,total) bind(C) result(status)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    real(c_double), value :: dt,thickness,n1,n2
    integer(c_int), value :: n,checked
    real(c_double), intent(in) :: old(3),previous(3),external(3),current(3)
    real(c_double), intent(out) :: reflected(3),total(3)
    real(c_double), parameter :: c=137.035999084d0,pi=3.141592653589793d0
    real(c_double), volatile :: part,feedback,rate,increment,value
    integer :: d,m
    status=1
    if(n<0.or.dt<=0d0.or.thickness<=0d0.or.n1<=0d0.or.n2<=0d0)return
    if(checked/=0)then
      if(.not.ieee_is_finite(dt))return
      if(.not.ieee_is_finite(thickness))return
      if(.not.ieee_is_finite(n1))return
      if(.not.ieee_is_finite(n2))return
    endif
    status=4
    do d=1,3
      if(n==0)then
        value=0d0
      else
        part=((n1-n2)/(n1+n2))*(external(d)-previous(d))
        part=part/dt
        feedback=(4d0*pi/(c*(n1+n2)))*thickness
        feedback=feedback*current(d)
        rate=part+feedback
        increment=(dt/100d0)*rate
        value=old(d)
        do m=1,100
          value=value+increment
        enddo
      endif
      reflected(d)=value
      total(d)=external(d)+value
      if(checked/=0)then
        if(.not.ieee_is_finite(reflected(d)))return
        if(.not.ieee_is_finite(total(d)))return
      endif
    enddo
    status=0
  end function

  integer(c_int) function sp_field_weyl_step(size,dt,h,left,right,checked,old,cur,current,incident,previous,result) &
      bind(C) result(status)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer(c_int), value :: size,left,right,checked
    real(c_double), value :: dt,h
    real(c_double), intent(in) :: old(3,size),cur(3,size),current(3,size),incident(3),previous(3)
    real(c_double), intent(out) :: result(3,size)
    real(c_double), parameter :: c=137.035999084d0,pi=3.141592653589793d0
    real(c_double) :: r2,cdt2,k
    real(c_double), volatile :: part,feedback,rot,value
    integer :: i,d
    status=1
    if(size<3.or.dt<=0d0.or.h<=0d0.or.min(left,right)<0.or.max(left,right)>2)return
    if((left==2).neqv.(right==2))return
    if(checked/=0)then
      if(.not.ieee_is_finite(dt))return
      if(.not.ieee_is_finite(h))return
    endif
    r2=(1d0/h)**2;cdt2=(c*dt)**2
    status=4
    do i=2,size-1
      do d=1,3
        rot=0d0
        if(d>1)then
          part=2d0*cur(d,i)
          part=cur(d,i+1)-part
          part=part+cur(d,i-1)
          rot=-part*r2
        endif
        value=2d0*cur(d,i)
        value=value-old(d,i)
        feedback=current(d,i)*4d0
        feedback=feedback*pi
        feedback=feedback*(dt*dt)
        value=value+feedback
        part=rot*cdt2
        result(d,i)=value-part
      enddo
    enddo
    k=(c*dt-h)/(c*dt+h)
    do d=1,3
      if(left==2)then
        result(d,1)=result(d,size-1);result(d,size)=result(d,2)
      else
        if(left==1)then
          result(d,1)=cur(d,1)
        else
          part=k*result(d,2)
          value=cur(d,2)+part
          part=k*cur(d,1)
          value=value-part
          part=(4d0*h)/(c*dt+h)*(incident(d)-previous(d))
          result(d,1)=value+part
        endif
        if(right==1)then
          result(d,size)=cur(d,size)
        else
          part=k*result(d,size-1)
          value=cur(d,size-1)+part
          part=k*cur(d,size)
          result(d,size)=value-part
        endif
      endif
    enddo
    if(checked/=0)then
      do i=1,size
        do d=1,3
          if(.not.ieee_is_finite(result(d,i)))return
        enddo
      enddo
    endif
    status=0
  end function

  integer(c_int) function sp_field_centered_e(size,dt,old,new,electric) bind(C) result(status)
    integer(c_int), value :: size
    real(c_double), value :: dt
    real(c_double), intent(in) :: old(3,size),new(3,size)
    real(c_double), intent(out) :: electric(3,size)
    real(c_double), volatile :: part
    integer :: i,d
    status=1
    if(size<1.or.dt<=0d0)return
    do i=1,size
      do d=1,3
        part=-(new(d,i)-old(d,i))
        part=part*.5d0
        electric(d,i)=part/dt
      enddo
    enddo
    status=0
  end function
  integer(c_int) function sp_field_pack_pair(n,checked,e0,e1,h0,h1,frames) bind(C) result(status)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer(c_int), value :: n,checked
    real(c_double), intent(in) :: e0(n),e1(n),h0(n),h1(n)
    real(c_double), intent(out) :: frames(n,2,2)
    integer :: i
    status=1
    if(n<1)return
    do i=1,n
      if(checked/=0)then
        if(.not.ieee_is_finite(e0(i)))return
        if(.not.ieee_is_finite(e1(i)))return
        if(.not.ieee_is_finite(h0(i)))return
        if(.not.ieee_is_finite(h1(i)))return
      endif
      frames(i,1,1)=e0(i);frames(i,2,1)=h0(i)
      frames(i,1,2)=e1(i);frames(i,2,2)=h1(i)
    enddo
    status=0
  end function
  integer(c_int) function sp_field_integrate_e(dt,sampling,old,left,right,result) bind(C) result(status)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    real(c_double),value :: dt
    integer(c_int),value :: sampling
    real(c_double),intent(in) :: old(3),left(3),right(3)
    real(c_double),intent(inout) :: result(3)
    real(c_double) :: candidate(3)
    real(c_double),volatile :: average,increment
    integer :: d
    status=1
    if(.not.ieee_is_finite(dt))return
    if(dt<=0d0.or.(sampling/=0.and.sampling/=1))return
    do d=1,3
      if(.not.ieee_is_finite(old(d)))return
      if(.not.ieee_is_finite(left(d)))return
      if(.not.ieee_is_finite(right(d)))return
    enddo
    status=4
    do d=1,3
      if(sampling==0)then
        average=right(d)
      else
        average=.5d0*left(d)+.5d0*right(d)
      endif
      increment=dt*average
      candidate(d)=old(d)-increment
      if(.not.ieee_is_finite(candidate(d)))return
    enddo
    result=candidate
    status=0
  end function
end module

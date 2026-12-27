"""Generate a solver-free real MPI roundoff probe for distributed ACE."""
from pathlib import Path
import hashlib
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
path = 'runtime/sources/solver/src/xc/exx_distributed_metric.f90'
revision = '91249bf1453cc612d03ce323f086b9eb4f129dc6'
checkout = Path(sys.argv[1]) if len(sys.argv) > 1 else root
baseline = subprocess.check_output(['git', 'show', f'{revision}:{path}'], cwd=checkout)
if hashlib.sha256(baseline).hexdigest() != '5b841f026558b451bd64dace46087c0db0fd575a8aebf17a8642eb557cc0b5e6':
    raise ValueError('unexpected baseline source')
old = baseline.decode('utf-8')
new = (root / path).read_text(encoding='utf-8')


def section(source, start, stop):
    i = source.index('  ' + start)
    return source[i:source.index('  ' + stop, i)]


print("""
module probe
 use mpi
 use iso_fortran_env, only: q=>real128
 use ieee_arithmetic
 implicit none
 type s_exx_ace
  integer metric_order,metric_comm
  integer,allocatable::metric_rows(:),metric_cols(:)
  complex(8),allocatable::metric_factor(:,:)
 end type
contains
 subroutine comm_summation(a,b,count,comm)
  complex(8),intent(in)::a(:)
  complex(8),intent(out)::b(:)
  integer,intent(in)::count,comm
  integer e
  call MPI_Allreduce(a,b,count,MPI_DOUBLE_COMPLEX,MPI_SUM,comm,e)
  if(e/=MPI_SUCCESS)error stop 'SUM failed'
 end subroutine
""")
print(section(new, 'pure subroutine metric_grid(', 'subroutine metric_deliver('))
print(section(old, 'subroutine distributed_metric_apply(', 'pure logical function metric_pair_supported').replace(
    'distributed_metric_apply', 'baseline_apply'))
print(section(new, 'subroutine distributed_metric_apply(', 'logical function finite_matrix('))
print("""
 subroutine trial(r,n,mode,bits,steps)
  integer r,n,mode,bits,steps
  integer i,j,t,nr,nc,b
  type(s_exx_ace) ace
  complex(8) a(n,n),x(n),y(n),u(n),v(n),s(n),w(n),pair(2*n),tmp(2*n),work(2*n)
  complex(q) aq(n,n),z(n),h(n),next(n)
  real(q) d(6),peak(6)
  real(8) theta,sigma,entry
  complex(q) projected(n),exact(n)
  real(q) metrics(7)
  call metric_grid(16,n,nr,nc,b)
  ace%metric_order=n
  ace%metric_comm=MPI_COMM_WORLD
  ace%metric_rows=pack([(i,i=1,n)],[(mod((i-1)/b,nr)==r/nc,i=1,n)])
  ace%metric_cols=pack([(i,i=1,n)],[(mod((i-1)/b,nc)==mod(r,nc),i=1,n)])
  if(size(ace%metric_rows)==0)ace%metric_rows=[0]
  if(size(ace%metric_cols)==0)ace%metric_cols=[0]
  allocate(ace%metric_factor(size(ace%metric_rows),size(ace%metric_cols)))
  do j=1,n
   x(j)=cmplx(.1d0*j+2,(-1d0)**j,8)
   do i=1,n
    theta=2*acos(-1d0)*(i-1)*(j-1)/n+.37d0*j+.21d0*i
    a(i,j)=cmplx(cos(theta),sin(theta),8)/sqrt(dble(n))
   enddo
  enddo
  select case(mode)
  case(0)
   a=(.3d0,-.2d0)
  case(1)
   ! Near-null input, cancellation in the adjoint product.
   a=(.3d0,-.2d0)
   x(2)=-x(1)+2d0**(-bits)
  case(2)
   ! Orthogonal rows, cancellation in the second output component.
   a=(.3d0,-.2d0)
   a(2,2)=-a(1,1)
   x(2)=2d0**(-bits)
  case(3)
   ! Nearly unitary repeated application, no renormalization.
  case(4:7)
   ! P = ones/n. Even modes use I-P+sigma P, odd modes P+sigma(I-P).
   ! The complex scale and all entries are exactly binary64 for n<=16, bits<=44.
   sigma=0
   if(bits>=0)sigma=2d0**(-bits)
   do j=1,n
    if(mode==4)x(j)=(2.1d0,-.73d0)
    if(mode==5)x(j)=(-1d0)**j*(2.1d0,-.73d0)
    do i=1,n
     entry=merge(1d0,0d0,i==j)-(1-sigma)/n
     if(mod(mode,2)==1)entry=(1-sigma)/n+merge(sigma,0d0,i==j)
     a(i,j)=entry*(.75d0,.625d0)
    enddo
   enddo
  end select
  ace%metric_factor=0
  do j=1,size(ace%metric_cols)
   if(ace%metric_cols(j)==0)cycle
   do i=1,size(ace%metric_rows)
    if(ace%metric_rows(i)>0)ace%metric_factor(i,j)=a(ace%metric_rows(i),ace%metric_cols(j))
   enddo
  enddo
  aq=cmplx(a,kind=q)
  z=cmplx(x,kind=q)
  y=x
  peak=0
  do t=1,steps
   call baseline_apply(ace,x,w,u,s)
   call distributed_metric_apply(ace,y,w,v,s)
   if(metric_pair_supported(16,n))then
    pair(:n)=y
    pair(n+1:)=y
    call distributed_metric_apply_pair(ace,pair,tmp,work)
    if(any(transfer(pair,[0_8])/=transfer([v,v],[0_8])))error stop 'pair mismatch'
   endif
   if(r==0)then
    h=0
    next=0
    do j=1,n
     do i=1,n
      h(j)=h(j)+conjg(aq(i,j))*z(i)
     enddo
    enddo
    do j=1,n
     do i=1,n
      next(i)=next(i)+aq(i,j)*h(j)
     enddo
    enddo
    if(mode>=4)then
     ! Evaluate the spectral formula independently of the dense quad product.
     projected=sum(z)/n
     if(mod(mode,2)==0)then
      exact=(z-projected)+real(sigma,q)**2*projected
     else
      exact=projected+real(sigma,q)**2*(z-projected)
     endif
     exact=exact*(61.0_q/64)
     metrics=[maxval(abs(exact)),maxval(abs(cmplx(u,kind=q)-exact)),maxval(abs(cmplx(v,kind=q)-exact)), &
              maxval(abs(cmplx(u,kind=q)-cmplx(v,kind=q))),maxval(abs(next-exact)), &
              maxval(abs(z)),maxval(abs(h))]
     do i=1,size(metrics)
      if(.not.ieee_is_finite(metrics(i)))error stop 'nonfinite spectrum'
     enddo
     if(metrics(5)>1e-31_q)error stop 'reference disagreement'
     if(mode<=5.and.bits<0.and.metrics(1)/=0)error stop 'null input'
     print '(3(i5,1x),7(es29.19e3,1x))',mode,n,bits,metrics
    else
    z=next
    d=[maxval(abs(cmplx(u,kind=q)-z)),maxval(abs(cmplx(v,kind=q)-z)), &
       maxval(abs(cmplx(v,kind=q)-cmplx(u,kind=q))),abs(z(n)),abs(cmplx(v(n),kind=q)-z(n)), &
       abs(cmplx(u(n),kind=q)-z(n))]
    do i=1,size(d)
     if(.not.ieee_is_finite(d(i)))error stop 'nonfinite'
    enddo
    peak=max(peak,d)
    if(any(t==[1,8,64,256,1024]))print '(4(i5,1x),9(es23.14e3,1x))',mode,n,bits,t,d,peak(1:3)
    endif
   endif
   x=u
   y=v
  enddo
 end subroutine
end module
program run
 use probe
 implicit none
 integer r,p,e,i,m,k
 character(16) arg
 call get_command_argument(1,arg)
 call MPI_Init(e)
 call MPI_Comm_rank(MPI_COMM_WORLD,r,e)
 call MPI_Comm_size(MPI_COMM_WORLD,p,e)
 if(p/=16.or.precision(1.0_q)<32)error stop 'requires 16 ranks and quad precision'
 if(arg=='spectrum')then
  if(r==0)print '(a)','mode n bits reference old_err new_err gap quad_gap input_norm adjoint_norm'
  do i=1,4
   do m=4,7
    do k=0,44,2
     call trial(r,2**i,m,k,1)
    enddo
    call trial(r,2**i,m,-1,1)
   enddo
  enddo
 else if(arg=='')then
 if(r==0)print '(a)','mode n bits step old_err new_err gap last_ref last_new_err last_old_err peak_old peak_new peak_gap'
 call trial(r,1,0,0,1)
 do i=0,52,4
  call trial(r,2,1,i,1)
  call trial(r,2,2,i,1)
 enddo
 do i=1,4
  call trial(r,2**i,3,0,1024)
 enddo
 else
  error stop 'unknown probe'
 endif
 call MPI_Finalize(e)
end program
""")

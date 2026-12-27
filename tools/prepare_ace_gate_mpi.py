"""Generate synthetic 16-rank checks of the distributed ACE spectrum gate."""
from pathlib import Path

xc = Path(__file__).resolve().parents[1] / 'runtime/sources/solver/src/xc'
src = (xc / 'exx_distributed_metric.f90').read_text(encoding='utf-8')


def extract(start, stop):
    i = src.index(start)
    return src[i:src.index(stop, i)]


print("""
module probe
 use mpi
 use ieee_arithmetic
 use iso_fortran_env, only:q=>real128
 implicit none
 logical,parameter::ace_checked_step=.false.
 type tile
  integer metric_order,metric_comm
  integer,allocatable::metric_rows(:),metric_cols(:)
  real(8) condition
  complex(8),allocatable::metric_factor(:,:)
 end type
contains
 logical function comm_hse_local(bad,label)
  integer bad
  character(*) label
  comm_hse_local=.false.
 end function
 subroutine comm_get_max(bad,comm)
  integer bad,comm,e
  call MPI_Allreduce(MPI_IN_PLACE,bad,1,MPI_INTEGER,MPI_MAX,comm,e)
  if(e/=0)error stop 'vote'
 end subroutine
 subroutine comm_summation(x,y,n,comm)
  real(8) x(:),y(:)
  integer n,comm,e
  call MPI_Allreduce(x,y,n,MPI_DOUBLE_PRECISION,MPI_SUM,comm,e)
  if(e/=0)error stop 'norm'
 end subroutine
 subroutine complex_sum(x,y,n,comm)
  complex(8) x(:),y(:)
  integer n,comm,e
  call MPI_Allreduce(x,y,n,MPI_DOUBLE_COMPLEX,MPI_SUM,comm,e)
  if(e/=0)error stop 'apply'
 end subroutine
""")
print(extract('  pure subroutine metric_grid(', '  subroutine metric_deliver('))
print(extract('  subroutine distributed_metric_apply(', '  pure logical function metric_pair_supported')
      .replace('s_exx_ace', 'tile').replace('comm_summation', 'complex_sum'))
print(extract('  subroutine metric_adjoint_column(', 'end module').replace('s_exx_ace', 'tile'))
print("""
 function identity(n) result(a)
  integer n,i
  complex(8) a(n,n)
  a=0
  do i=1,n
   a(i,i)=1
  enddo
 end function
 subroutine check(rank,np,mode,rho)
  integer rank,np,mode
  real(8) rho
  type(tile) ace
  integer comm,e,accepted,votes
  complex(8) mat(16,16),vec(16),rot(16),out(16),tmp(16)
  real(8) ratio,kappa,err,large
  complex(q) ref(16)
  complex(8) uw(2,16),ww(2,16),rows(2,16)
  real(8) extrema(2)
""")
print(extract('    integer :: context,nprow,npcol', '    n=sum(counts)').replace(',n,rank,np,', ',n,'))
print('    n=16;comm=MPI_COMM_WORLD;ace%metric_order=n;ace%metric_comm=comm')
print(extract('    call metric_grid(np,n,nprow,npcol,block)', '    if(nonzero/=0)then')
      .replace('      return', "      error stop 'descriptor'"))
print("""
    mat=0
    large=0
    if(mode==1)mat=(rho-1d0)/n
    do i=1,n
     mat(i,i)=mat(i,i)+1
     vec(i)=(-1d0)**i
    enddo
    if(mode==0)mat(1,1)=rho
    if(mode==2)then
     ! U=[I;0], W=[-I;L e1 e1^T], so -U^H W=I independently of L.
     large=rho
     uw=0;ww=0
     uw(1,rank+1)=1
     ww(1,rank+1)=-1
     if(rank==0)ww(2,1)=large
     mat=-matmul(transpose(conjg(uw)),ww)
     call MPI_Allreduce(MPI_IN_PLACE,mat,n*n,MPI_DOUBLE_COMPLEX,MPI_SUM,comm,e)
     if(e/=0)error stop 'metric'
    endif
    do j=1,nc
     do i=1,nr
      a(i,j)=mat(ace%metric_rows(i),ace%metric_cols(j))
     enddo
    enddo
""")
print(extract('      allocate(z(nr,nc));z=0d0', '    else\n      bad=0\n      call move_alloc(a,ace%metric_factor)')
      .replace("          if(bad==0)then\n            do i=1,n",
               "          if(bad/=0)error stop 'eigensolve'\n          if(bad==0)then\n            do i=1,n"))
print("""
    call blacs_gridexit(context)
    if(.not.allocated(eigen).or..not.allocated(work))error stop 'pre-solve failure'
    ratio=eigen(1)/eigen(n)
    accepted=merge(1,0,allocated(ace%metric_factor))
    call MPI_Allreduce(accepted,votes,1,MPI_INTEGER,MPI_SUM,comm,e)
    if(votes/=np*accepted.or.e/=0)error stop 'consensus'
    if((accepted==1).neqv.(eigen(1)>1d-12*eigen(n)))error stop 'spectrum'
    if(mode==0.and.((accepted==1).neqv.(rho>1d-12)))error stop 'diagonal boundary'
    if(mode==1.and.(rho==0.or.rho<0).and.accepted/=0)error stop 'rank deficient'
    kappa=0;err=-1
    if(accepted==1)then
     kappa=sqrt(ace%condition)
     call distributed_metric_apply(ace,vec,rot,out,tmp)
     ! Alternating input is orthogonal to the uniform low eigenvector.
     ref=cmplx(vec,kind=q)
     if(mode==0)ref(1)=ref(1)/real(rho,q)
     if(mode==1)ref=ref/(real(mat(1,1),q)-real(mat(1,2),q))
     err=real(maxval(abs(cmplx(out,kind=q)-ref))/maxval(abs(ref)),8)
     if(mode==2)then
      ! Apply the distributed metric factor to the two W rows owned here.
      mat=0
      do j=1,nc
       do i=1,nr
        mat(ace%metric_rows(i),ace%metric_cols(j))=ace%metric_factor(i,j)
       enddo
      enddo
      call MPI_Allreduce(MPI_IN_PLACE,mat,n*n,MPI_DOUBLE_COMPLEX,MPI_SUM,comm,e)
      if(e/=0)error stop 'tile'
      rows=matmul(ww,mat)
      ! W^H W is diagonal. Verify the rotated rows preserve orthonormality
      ! before using the two extreme column norms of W as singular values.
      if(maxval(abs(matmul(mat,conjg(transpose(mat)))-identity(n)))>1d-13)error stop 'unitary'
      extrema=sum(abs(rows)**2,dim=2)
      call MPI_Allreduce(MPI_IN_PLACE,extrema,2,MPI_DOUBLE_PRECISION,MPI_MAX,comm,e)
      if(e/=0.or.abs(extrema(1)-1)>1d-13)error stop 'rotation'
      kappa=sqrt(1+extrema(2))
      if(abs(kappa/sqrt(1+large**2)-1)>1d-13)error stop 'condition'
     endif
     if(.not.ieee_is_finite(err))error stop 'nonfinite'
    endif
    if(rank==0)print '(i2,2es27.17e3,i3,2es27.17e3)',mode,rho,ratio,votes,kappa,err
 end subroutine
end module
program synthetic
 use probe
 implicit none
 integer rank,np,e,i,m
 real(8),parameter::cut=1d-12
 real(8),parameter::ratios(*)=[1d0,1d-6,1d-10,2d-12,1.001d-12,nearest(cut,1d0),cut,nearest(cut,-1d0), &
  .999d-12,5d-13,2d0**(-48),2d0**(-52),2d0**(-56),2d0**(-88),0d0,-1d-8]
 call MPI_Init(e)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,e)
 call MPI_Comm_size(MPI_COMM_WORLD,np,e)
 if(np/=16)error stop '16 ranks required'
 if(rank==0)print '(a)','mode input measured_ratio votes factor_condition relative_action_error'
 do m=0,1
  do i=1,size(ratios)
   call check(rank,np,m,ratios(i))
  enddo
 enddo
 do i=20,44,4
  call check(rank,np,2,2d0**i)
 enddo
 call MPI_Finalize(e)
end program
""")

"""Generate a synthetic comparison of boundary-only ACE spectrum checks."""
import contextlib
import io
from pathlib import Path
import runpy

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    runpy.run_path(str(Path(__file__).with_name('prepare_ace_gate_mpi.py')))
src = buf.getvalue()
print(src[:src.index(' subroutine check(rank')])
print("""
 ! The rounded binary64 entries, not the requested rho, define the reference.
 complex(8) function entry(i,j,mode,rho)
  integer i,j,mode
  real(8) rho
  entry=0
  if(mode/=0)entry=(rho-1d0)/16
  if(mode==3)then
   ! Two orthogonal low modes: uniform and alternating signs.
   entry=(real(rho,q)-1)/16+(real(rho,q)+5e-16_q-1)/16*(-1)**(i+j)
  endif
  if(i==j)entry=entry+1
  if(mode==0.and.i==1.and.j==1)entry=rho
  if(mode==2)entry=entry*(0d0,1d0)**modulo(i-j,4)
 end function

 real(q) function ray(a,v)
  complex(q) a(:,:),v(:)
  ray=real(dot_product(v,matmul(a,v)),q)/real(dot_product(v,v),q)
 end function

 ! Unpivoted Hermitian LDL^H. Stop at the first nonpositive pivot.
 logical function positive(a,scale,shift)
  complex(q) a(16,16),b(16,16)
  real(q) scale,shift,pivot
  integer i,j,k
  positive=.false.
  b=scale*a
  do k=1,16
   pivot=real(b(k,k),q)+shift
   if(.not.ieee_is_finite(pivot).or.pivot<=0)return
   do j=k+1,16
    do i=j,16
     b(i,j)=b(i,j)-b(i,k)*conjg(b(j,k))/pivot
    enddo
   enddo
  enddo
  positive=.true.
 end function

 integer function shifted(a,cut,rounds)
  complex(q) a(16,16)
  real(q) cut,lo,hi,mid
  integer rounds,i
  ! Bracket lambda_max by a diagonal bound and the infinity norm.
  lo=maxval([(real(a(i,i),q),i=1,16)])
  hi=maxval(sum(abs(a),dim=2))
  shifted=-1
  do rounds=1,80
   if(.not.positive(a,1.0_q,-cut*lo))then
    shifted=0
    return
   endif
   if(positive(a,1.0_q,-cut*hi))then
    shifted=1
    return
   endif
   mid=(hi+lo)/2
   if(positive(a,-1.0_q,mid))then
    hi=mid
   else
    lo=mid
   endif
  enddo
 end function

 subroutine check(rank,np,mode,rho)
  integer rank,np,mode
  real(8) rho
  type(tile) ace
  integer comm,e,flags(3),expected,rounds,near,ix,iy,local(3)
  real(q),parameter::cut=real(1d-12,q)
  real(q) exact,rr,d,c
  real(8) ratio,begin,elapsed(3)
  complex(8),allocatable::send(:),recv(:,:)
  complex(q),allocatable::full(:,:),v(:,:)
""")
print(src[src.index('    integer :: context,nprow,npcol'):src.index('    mat=0')])
print("""
    do j=1,nc
     do i=1,nr
      a(i,j)=entry(ace%metric_rows(i),ace%metric_cols(j),mode,rho)
     enddo
    enddo
""")
print(src[src.index('      allocate(z(nr,nc))'):src.index('            if(eigen(n)<=0d0')])
print("""
            if(bad/=0.or..not.finite_matrix(z))error stop 'nonfinite'
          endif
        endif
      endif
    call blacs_gridexit(context)
    if(bad/=0)error stop 'solve'
    ratio=eigen(1)/eigen(n)
    flags=merge(1,0,eigen(1)>1d-12*eigen(n))
    ! Experimental trigger only, never an alternative acceptance threshold.
    near=merge(1,0,abs(eigen(1)-1d-12*eigen(n))<=8*epsilon(1d0)*abs(eigen(n)))
    ! Reuse the checked spectrum MAX vote before any conditional collective.
    call comm_get_max(near,comm)
    rounds=0;rr=-1;elapsed=0
    if(near==1)then
     begin=MPI_Wtime()
     ! Regenerate this synthetic tile on demand. No full matrix copy on the hot path.
     ! Each rank contributes 16 entries and two padded 4-entry vector pieces.
     allocate(send(24),recv(24,merge(np,1,rank==0)))
     send=0
     do j=1,nc
      jc=ace%metric_cols(j)
      do i=1,nr
       ir=ace%metric_rows(i)
       send(i+4*(j-1))=entry(ir,jc,mode,rho)
       if(jc==1)send(16+i)=z(i,j)
       if(jc==n)send(20+i)=z(i,j)
      enddo
     enddo
     call MPI_Gather(send,24,MPI_DOUBLE_COMPLEX,recv,24,MPI_DOUBLE_COMPLEX,0,comm,e)
     if(e/=0)error stop 'gather'
     if(rank==0)then
      allocate(full(n,n),v(n,2))
      do owner=0,np-1
       do i=1,4
        ix=4*(owner/4)+i
        do j=1,4
         iy=4*mod(owner,4)+j
         full(ix,iy)=cmplx(recv(i+4*(j-1),owner+1),kind=q)
        enddo
        if(mod(owner,4)==0)v(ix,1)=cmplx(recv(16+i,owner+1),kind=q)
        if(mod(owner,4)==3)v(ix,2)=cmplx(recv(20+i,owner+1),kind=q)
       enddo
      enddo
      elapsed(1)=MPI_Wtime()-begin
      begin=MPI_Wtime()
      rr=ray(full,v(:,1))/ray(full,v(:,2))
      if(.not.ieee_is_finite(rr))error stop 'rayleigh'
      flags(2)=merge(1,0,rr>cut)
      elapsed(2)=MPI_Wtime()-begin
      begin=MPI_Wtime()
      flags(3)=shifted(full,cut,rounds)
      elapsed(3)=MPI_Wtime()-begin
     endif
     call MPI_Bcast(flags(2:3),2,MPI_INTEGER,0,comm,e)
     if(e/=0)error stop 'decision'
    endif
    ! Test-only agreement and independent analytic reference.
    local=flags
    call MPI_Allreduce(local,flags,3,MPI_INTEGER,MPI_SUM,comm,e)
    if(e/=0.or.any(flags/=np*local))error stop 'disagreement'
    d=real(entry(1,1,mode,rho),q)
    c=real(entry(1,5,mode,rho),q)
    exact=(d+15*c)/(real(entry(2,2,mode,rho),q)-c)
    if(mode==3)exact=(d+7*c-8*abs(real(entry(1,2,mode,rho),q)))/(d-c)
    expected=merge(1,0,exact>cut)
    if(rank==0)print '(i2,1x,4(es28.19e3,1x),6(i4,1x),3(es14.6,1x))', &
      mode,rho,exact,ratio,rr,near,expected,local,rounds,elapsed
 end subroutine
end module
program boundary
 use probe
 implicit none
 integer rank,np,e,m,t,i
 real(8),parameter::cut=1d-12
 real(8),parameter::inputs(*)=[nearest(cut,-1d0),cut,nearest(cut,1d0), &
   .999d0*cut,1.001d0*cut,.99d0*cut,1.01d0*cut,1d-6,0d0]
 call MPI_Init(e)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,e)
 call MPI_Comm_size(MPI_COMM_WORLD,np,e)
 if(np/=16.or.precision(1.0_q)<32)error stop 'requires 16 ranks and real128'
 if(rank==0)print '(a)','mode rho exact distributed ray_ratio trigger expected raw ray shifted rounds gather_s ray_s shifted_s'
 do m=0,3
  do i=1,size(inputs)
   do t=1,merge(128,4,i==2)
    call check(rank,np,m,inputs(i))
   enddo
  enddo
 enddo
 call MPI_Finalize(e)
end program
""")

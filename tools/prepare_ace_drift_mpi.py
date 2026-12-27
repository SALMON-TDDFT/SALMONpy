"""Instrument the synthetic ACE gate, including the overwritten tridiagonal."""
import contextlib
import io
from pathlib import Path
import runpy

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    runpy.run_path(str(Path(__file__).with_name('prepare_ace_gate_mpi.py')))
src = buf.getvalue()


def insert(marker, text):
    global src
    if src.count(marker) != 1:
        raise RuntimeError(marker)
    src = src.replace(marker, text + '\n' + marker)


insert('    n=16;comm=', """
    real(8) tri(31),diag(16),off(15),lo(2),hi(2),bounds(2)
    real(q) exact
    integer info
    complex(8) before(4,4)
""")
insert('      allocate(z(nr,nc))', """
    if(nr/=4.or.nc/=4)error stop 'tile'
    before=a
    exact=(real(mat(1,1),q)+15*real(mat(1,2),q))/(real(mat(2,2),q)-real(mat(1,2),q))
    if(mode==0)exact=real(rho,q)
""")
insert("          call pzheevd('V','U',n,a,1,1,desc,eigen,z,1,1,desc,work,", """
          if(any(transfer(before,[0_8])/=transfer(a,[0_8])))error stop 'input changed'
          if(global_norm(2)/=0)error stop 'Hermiticity'
          work=0;rwork=0;iwork=0
""")
insert('    kappa=0;err=-1', """
    bounds=[eigen(1),eigen(n)]
    call MPI_Allreduce(bounds,lo,2,MPI_DOUBLE_PRECISION,MPI_MIN,comm,e)
    call MPI_Allreduce(bounds,hi,2,MPI_DOUBLE_PRECISION,MPI_MAX,comm,e)
    if(any(lo/=hi))error stop 'spectrum disagreement'
    ! Each entry has one owner. Re-diagonalize the overwritten diagonal
    ! and superdiagonal independently, without touching the gate decision.
    tri=0
    do j=1,nc
      jc=ace%metric_cols(j)
      do i=1,nr
        ir=ace%metric_rows(i)
        if(ir==jc)tri(ir)=real(a(i,j),8)
        if(ir+1==jc)tri(n+ir)=real(a(i,j),8)
      enddo
    enddo
    call MPI_Allreduce(MPI_IN_PLACE,tri,31,MPI_DOUBLE_PRECISION,MPI_SUM,comm,e)
    if(rank==0)then
      diag=tri(:n);off=tri(n+1:)
      call dsterf(n,diag,off,info)
      if(info/=0.or.maxval(abs(diag-eigen))>1d-13)error stop 'tridiagonal check'
      print '(2(i3,1x),es29.20e3,1x,40(es26.17e3,1x))',mode,votes,exact,rho,real(mat(1,1),8), &
        real(mat(1,2),8),global_norm(1),bounds,ratio,diag(1)/diag(n),tri
    endif
    return
""")
src = src[:src.index('    kappa=0;err=-1')] + ' end subroutine\nend module\n' + src[src.index('program synthetic'):]
src = src.replace('end module', """ subroutine reduction_only(group,side,rank)
    integer group,side,rank
    integer context,row,col,desc(9),l,i,j,gi,gj,t,info,e
    integer,external::sys2blacs_handle
    complex(8) a(16,16),tau(16),work(4096)
    real(8) d(16),off(16),tri(31),saved(31),cut
    cut=1d-12
    l=16/side
    context=sys2blacs_handle(group)
    call blacs_gridinit(context,'R',side,side)
    call blacs_gridinfo(context,gi,gj,row,col)
    call descinit(desc,16,16,4,4,0,0,context,16,info)
    if(info/=0)error stop 'reduction descriptor'
    do t=1,128
      a=0;d=0;off=0;tau=0;work=0
      do j=1,l
        do i=1,l
          gi=row*l+i;gj=col*l+j
          a(i,j)=(cut-1d0)/16
          if(gi==gj)a(i,j)=a(i,j)+1
        enddo
      enddo
      call pzhetrd('U',16,a,1,1,desc,d,off,tau,work,size(work),info)
      if(info/=0)error stop 'reduction failed'
      tri=0
      do j=1,l
        do i=1,l
          gi=row*l+i;gj=col*l+j
          if(gi==gj)tri(gi)=real(a(i,j),8)
          if(gi+1==gj)tri(16+gi)=real(a(i,j),8)
        enddo
      enddo
      call MPI_Allreduce(MPI_IN_PLACE,tri,31,MPI_DOUBLE_PRECISION,MPI_SUM,group,e)
      if(e/=0)error stop 'assembly'
      if(t==1)saved=tri
      if(side==1.and.any(saved/=tri))error stop 'local variation'
      d=tri(:16);off(:15)=tri(17:)
      call dsterf(16,d,off,info)
      if(info/=0)error stop 'serial check'
      if(rank==0)print '(a,i2,1x,32(es26.17e3,1x))','TRD',side,d(1)/d(16),tri
    enddo
    call blacs_gridexit(context)
 end subroutine
end module""")
print(src[:src.index(" if(rank==0)print '(a)','mode input")])
print("""
 do i=1,128
  call check(rank,np,1,cut)
 enddo
 do i=1,8
  call check(rank,np,0,cut)
  call check(rank,np,1,cut*.999d0)
  call check(rank,np,1,cut*1.001d0)
 enddo
 call reduction_only(MPI_COMM_WORLD,4,rank)
 call reduction_only(MPI_COMM_SELF,1,rank)
 call MPI_Finalize(e)
end program
""")

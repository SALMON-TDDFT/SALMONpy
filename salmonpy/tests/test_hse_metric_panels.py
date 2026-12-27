"""Mock the column collectives without running a metric eigensolver or MPI."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
XC = ROOT / 'runtime/sources/solver/src/xc'


class MetricPanels(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_build_and_rotate(self):
        src = (XC / 'exx_distributed_metric.f90').read_text(encoding='utf-8')
        sparse = (XC / 'exx_sparse_orbitals.f90').read_text(encoding='utf-8')
        width = src[src.index('  pure integer function metric_panel_width'):src.index('  subroutine distributed_metric_build')]
        build = src[src.index('      batch=metric_panel_width'):src.index('      allocate(z(nr,nc))')]
        rotate = src[src.index('  subroutine distributed_metric_rotate'):src.index('  subroutine distributed_metric_apply')]
        loops = BUILD + build + ' end subroutine\n' + rotate
        single = loops.replace('metric_panel_width(size(w,1),counts)', '1')
        single = single.replace('subroutine build_columns(', 'subroutine old_build(')
        single = single.replace('subroutine distributed_metric_rotate(', 'subroutine old_rotate(')
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True, timeout=60)

            code = sparse + '\n' + MOCK + width + loops + single + DRIVER
            Path(tmp, 'panels.f90').write_text(code, encoding='utf-8')
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-cpp', '-fcheck=all', '-c', 'panels.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'panels.o', '-o', 'panels')
            run(str(Path(tmp, 'panels').resolve()))

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_direct_mailboxes(self):
        src = (XC / 'exx_distributed_metric.f90').read_text(encoding='utf-8')
        sparse = (XC / 'exx_sparse_orbitals.f90').read_text(encoding='utf-8')
        helpers = src[src.index('  pure integer function metric_panel_width'):src.index('  subroutine distributed_metric_build')]
        build = src[src.index('      batch=metric_panel_width'):src.index('      allocate(z(nr,nc))')]
        rotate = src[src.index('  subroutine distributed_metric_rotate'):src.index('  subroutine distributed_metric_apply')]
        mock = MOCK[:MOCK.index(' subroutine comm_summation')].replace('contains', DECL + 'contains')
        code = sparse + '\n' + mock + EXCHANGE + helpers + BUILD + build + ' end subroutine\n' + rotate + REPLAY
        code = code.replace('    use mpi,only:MPI_Alltoallv,MPI_DOUBLE_COMPLEX,MPI_SUCCESS,MPI_Abort', '')
        code = code.replace('if(peers==size(counts)', 'if(pass>2.and.peers==size(counts)')
        # Check delivered values before multiplication can hide the sign of zero.
        marker = 'if(pass==3)total(pos)='
        line = next(line for line in helpers.splitlines() if marker in line)
        code = code.replace(line, line + '''
            if(pass==3.and.dst==rank.and.verify)then
              if(any(transfer(total(pos),[0_8])/=transfer(ref(i+1,k+lane+1),[0_8])))error stop 31
            endif''')
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True, timeout=60)

            Path(tmp, 'direct.f90').write_text(code, encoding='utf-8')
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-cpp', '-DUSE_MPI', '-O2', '-fcheck=all', '-c', 'direct.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'direct.o', '-o', 'direct')
            run(str(Path(tmp, 'direct').resolve()))


DECL = """
 logical::verify
 integer,parameter::MPI_DOUBLE_COMPLEX=1,MPI_SUCCESS=0
 integer,allocatable::lens(:,:,:)
 complex(8),allocatable::wire(:,:,:,:),ref(:,:),saved(:,:,:)
"""

EXCHANGE = """
 subroutine MPI_Abort(comm,code,ierr)
  integer::comm,code,ierr
  error stop 21
 end subroutine
 subroutine MPI_Alltoallv(x,sc,sd,t,y,rc,rd,u,comm,ierr)
  complex(8)::x(:),y(:)
  integer::sc(0:),sd(0:),rc(0:),rd(0:),t,u,comm,ierr,r,m
  if(comm/=22.or.pass<3)error stop 22
  if(size(x)+size(y)+size(sc)>2*size(y))error stop 23
  y=0
  do r=0,size(sc)-1
   m=sc(r)
   if(pass==3)then
    lens(me,r,calls)=m
    wire(:m,me,r,calls)=x(sd(r)+1:sd(r)+m)
   else
    m=rc(r)
    if(m/=lens(r,me,calls))error stop 24
    y(rd(r)+1:rd(r)+m)=wire(:m,r,me,calls)
   endif
  enddo
  sums=cols;reductions=reductions+1;ierr=0
 end subroutine
 subroutine comm_summation(x,y,n,comm)
  complex(8)::x(:),y(:)
  integer::n,comm
  if(pass>2.or.n/=size(ref,1)*(cols-sums))error stop 25
  if(pass==1)ref(:,sums+1:cols)=ref(:,sums+1:cols)+reshape(x,[size(ref,1),cols-sums])
  y=reshape(ref(:,sums+1:cols),[n])
  sums=cols;reductions=reductions+1
 end subroutine
"""

REPLAY = """
end module
program replay
 use mock
 implicit none
 complex(8),allocatable,target::x(:),y(:)
 complex(8),pointer,contiguous::raw(:)
 integer,allocatable::routes(:,:)
 pass=3
 call metric_buffers([1,0,0,0],1,1,4,x,y,raw,routes)
 if(allocated(routes))error stop 26
 call metric_buffers([8,8,8,8],32,8,8,x,y,raw,routes)
 if(allocated(routes))error stop 27
 call metric_buffers([(8,spatial=1,64)],512,8,64,x,y,raw,routes)
 if(.not.allocated(routes).or.size(x)/=512.or.size(y)/=4096)error stop 30
 call check([8,8,8,8])
 call check([9,0,2,17])
 call check([0,3,1,0,0,7])
contains
 subroutine check(counts)
  integer::counts(:),p,n,i,j,first,last,pr,pc,b,mode
  type(s_exx_ace)::ace
  type(s_sparse_orbitals)::sparse
  complex(8),allocatable::w(:,:),a(:,:),u(:,:)
  owners=counts;p=size(counts);n=sum(counts)
  allocate(mail(5,n),ref(n,n),saved(n,n,0:p-1),lens(0:p-1,0:p-1,n),wire(n*8,0:p-1,0:p-1,n))
  do j=1,n
   do i=1,5
    mail(i,j)=cmplx(i-j*0.25d0,j+i*0.1d0,8)
   enddo
  enddo
  mail(:,1)=(-0d0,-0d0)
  ace%metric_order=n
  call metric_grid(p,n,pr,pc,b)
  do mode=1,2
   do phase=1,2
    ref=0;lens=-1
    do pass=1,4
     ! Force the original SUM route for the first two sweeps.
     verify=pass==4
     spatial=1
     do me=0,p-1
      first=sum(counts(:me))+1;last=first+counts(me+1)-1
      w=mail(:,first:last);u=conjg(w)
      ace%metric_rows=pack([(i,i=1,n)],[(mod((i-1)/b,pr)==me/pc,i=1,n)])
      ace%metric_cols=pack([(i,i=1,n)],[(mod((i-1)/b,pc)==mod(me,pc),i=1,n)])
      calls=0;cols=0;sums=0;reductions=0
      if(phase==1)then
       allocate(a(size(ace%metric_rows),size(ace%metric_cols)))
       if(mode==1)then
        call build_columns(ace,u,w,counts,first,a)
       else
        call sparse_pack(sparse,u)
        call build_columns(ace,u,w,counts,first,a,sparse)
        call sparse_clear(sparse)
       endif
      else
       allocate(a(5,size(w,2)))
       allocate(ace%metric_factor(size(ace%metric_rows),size(ace%metric_cols)))
       do j=1,size(ace%metric_cols)
        do i=1,size(ace%metric_rows)
         ace%metric_factor(i,j)=mail(mod(ace%metric_rows(i),5)+1,ace%metric_cols(j))
        enddo
       enddo
       if(size(ace%metric_factor)>0)ace%metric_factor(1,1)=(-0d0,-0d0)
       call distributed_metric_rotate(ace,w,11,counts,first,a)
       deallocate(ace%metric_factor)
      endif
      if(cols/=n.or.reductions/=calls)error stop 28
      if(pass==2)saved(:size(a,1),:size(a,2),me)=a
      if(pass==4)then
       if(any(transfer(a,[0_8])/=transfer(saved(:size(a,1),:size(a,2),me),[0_8])))error stop 29
      endif
      deallocate(a)
     enddo
    enddo
   enddo
  enddo
  deallocate(mail,ref,saved,lens,wire)
 end subroutine
end program
"""

MOCK = """
module mock
 use exx_sparse_orbitals
 implicit none
 type s_exx_ace
  integer::metric_order,metric_comm=22
  integer,allocatable::metric_rows(:),metric_cols(:)
  complex(8),allocatable::metric_factor(:,:)
 end type
 integer::me,calls,sums,reductions,spatial,cols,pass,phase
 integer,allocatable::owners(:)
 complex(8),allocatable::mail(:,:),trace(:,:,:)
contains
 subroutine comm_get_groupinfo(comm,id,p)
  integer::comm,id,p
  if(comm/=11.and.comm/=22)error stop 1
  id=me;p=size(owners)
  if(comm==22)p=p*spatial
 end subroutine
 subroutine comm_bcast(panel,comm,root)
  complex(8)::panel(:,:)
  integer::comm,root,last
  last=cols+size(panel,2)
  if(comm/=11.or..not.is_contiguous(panel).or.sums/=cols)error stop 2
  if(cols<sum(owners(:root)).or.last>sum(owners(:root+1)))error stop 3
  if(root==me)then
   if(any(panel/=mail(:,cols+1:last)))error stop 4
  endif
  panel=mail(:,cols+1:last)
  calls=calls+1;cols=last
 end subroutine
 subroutine comm_summation(x,y,n,comm)
  complex(8)::x(:),y(:)
  integer::n,comm,i,m
  m=size(mail,2)
  if(mod(n,m)/=0.or.comm/=22.or.n/=size(x).or.n/=size(y))error stop 5
  reductions=reductions+1
  do i=1,n,m
   sums=sums+1
   if(sums>cols)error stop 12
   if(pass==1)then
    trace(:,sums,phase)=x(i:i+m-1)
   else
    if(any(transfer(x(i:i+m-1),[0_8])/=transfer(trace(:,sums,phase),[0_8])))error stop 6
   endif
   y(i:i+m-1)=x(i:i+m-1)+cmplx(0.17d0*sums,-0.32d0,8)
  enddo
 end subroutine
"""

BUILD = """
 subroutine build_columns(ace,u,w,counts,first,a,sparse_u)
  type(s_exx_ace)::ace
  type(s_sparse_orbitals),optional::sparse_u
  complex(8)::u(:,:),w(:,:),a(:,:)
  integer::counts(0:),first
  integer::rank_o,np_o,n,nr,nc,k,owner,col,i,j,batch,width,lane,stride,start,last,offset,np
  integer,parameter::comm_o=11,comm=22
  real(8),parameter::dv=0.125d0
  complex(8),allocatable::panel(:,:)
  complex(8),allocatable,target::partial(:),total(:)
  complex(8),pointer,contiguous::raw(:)
  integer,allocatable::map(:,:)
  n=sum(counts);nr=size(a,1);nc=size(a,2);rank_o=me;np_o=size(counts);np=np_o*spatial
"""

DRIVER = """
end module
program test
 use mock
 implicit none
 if(metric_panel_width(8192,[9])/=8.or.metric_panel_width(16384,[9])/=4)error stop 7
 if(metric_panel_width(65537,[9])/=1)error stop 8
 if(metric_sum_width(8,8192,4,4)/=8.or.metric_sum_width(8,8193,4,4)/=1)error stop 13
 do spatial=1,3
 call check([8,8,8],3)
 call check([9,0,2,17],6)
 call check([1],1)
 enddo
contains
 subroutine check(counts,expected)
  integer::counts(:),expected,n,i,j,first,last,kind
  type(s_exx_ace)::ace
  type(s_sparse_orbitals)::sparse
  complex(8),allocatable::u(:,:),w(:,:),a(:,:,:),out(:,:,:)
  owners=counts;n=sum(counts)
  allocate(mail(5,n),trace(n,n,2),a(n,n,2))
  do j=1,n
   do i=1,5
    mail(i,j)=cmplx(i-j*0.25d0,j+i*0.1d0,8)
   enddo
  enddo
  ace%metric_order=n
  ace%metric_rows=[(i,i=1,n)];ace%metric_cols=ace%metric_rows
  do me=0,size(counts)-1
   first=sum(counts(:me))+1;last=first+counts(me+1)-1
   w=mail(:,first:last);u=conjg(w);u(2,:)=0
   call sparse_pack(sparse,u)
   allocate(out(5,counts(me+1),2))
   do kind=1,2
    do pass=1,2
     do phase=1,2
      calls=0;reductions=0;sums=0;cols=0
      if(phase==1)then
       if(pass==1)then
        if(kind==1)call old_build(ace,u,w,counts,first,a(:,:,pass))
        if(kind==2)call old_build(ace,u,w,counts,first,a(:,:,pass),sparse)
       else
        if(kind==1)call build_columns(ace,u,w,counts,first,a(:,:,pass))
        if(kind==2)call build_columns(ace,u,w,counts,first,a(:,:,pass),sparse)
       endif
       ace%metric_factor=a(:,:,pass)
      else
       if(pass==1)call old_rotate(ace,w,11,counts,first,out(:,:,pass))
       if(pass==2)call distributed_metric_rotate(ace,w,11,counts,first,out(:,:,pass))
      endif
      if(calls/=merge(n,expected,pass==1).or.cols/=n.or.sums/=n)error stop 9
      if(reductions/=merge(n,expected,pass==1.or.spatial>1))error stop 14
     enddo
    enddo
    if(any(transfer(a(:,:,1),[0_8])/=transfer(a(:,:,2),[0_8])))error stop 10
    if(any(transfer(out(:,:,1),[0_8])/=transfer(out(:,:,2),[0_8])))error stop 11
   enddo
   deallocate(out)
   call sparse_clear(sparse)
  enddo
  deallocate(mail,trace,a)
 end subroutine
end program
"""

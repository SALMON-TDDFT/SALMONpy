"""Extract the Taylor redistribution and check both directions without MPI."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class TaylorTransfer(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_transfer(self):
        src = (ROOT / 'runtime/sources/solver/src/xc/exx_native.f90').read_text(encoding='utf-8')
        body = src[src.index('  subroutine taylor_redistribute('):
                   src.index('  end subroutine taylor_redistribute')]
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True, timeout=60)

            Path(tmp, 'test.f90').write_text(MOCK + body + DRIVER, encoding='utf-8')
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-cpp', '-DUSE_MPI', '-fcheck=all', '-c', 'test.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'test.o', '-o', 'test')
            run(str(Path(tmp, 'test').resolve()))
            for mode, reason in [('empty', 'layout'), ('overflow', 'count'),
                                 ('shape', 'orbital shape'), ('send', 'Alltoallv'),
                                 ('return', 'Alltoallv')]:
                p = subprocess.run([str(Path(tmp, 'test').resolve()), mode], cwd=tmp, capture_output=True,
                                   text=True, timeout=10)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(reason, p.stderr)
                self.assertIn('parent abort', p.stderr)


MOCK = """
module mpi
 implicit none
 integer,parameter::MPI_SUCCESS=0,MPI_DOUBLE_COMPLEX=8
 integer::me,calls
 character(16)::mode
 integer,allocatable::lengths(:,:)
 complex(8),allocatable::mail(:,:,:)
contains
 subroutine MPI_Abort(parent,code,status)
  integer::parent,code,status
  if(parent/=91.or.code/=1)error stop 90
  error stop 'parent abort'
 end subroutine
 subroutine MPI_Alltoallv(a,sc,sd,t,b,rc,rd,u,c,status)
  complex(8),intent(in)::a(..)
  complex(8),intent(out)::b(..)
  integer,intent(in)::sc(:),sd(:),rc(:),rd(:),t,u,c
  integer::status,j,x,y
  complex(8)::s(size(a)),r(size(b))
  calls=calls+1
  if(c/=19.or.t/=8.or.u/=8)error stop 1
  select rank(a)
  rank(1)
   s=a
  rank(3)
   s=reshape(a,[size(a)])
  end select
  do j=1,size(sc)
   if(sc(j)/=lengths(me,j).or.rc(j)/=lengths(j,me))error stop 2
   x=sum(sc(:j-1));y=sum(rc(:j-1))
   if(sd(j)/=x.or.rd(j)/=y)error stop 3
   if(any(s(x+1:x+sc(j))/=mail(:sc(j),me,j)))error stop 4
   r(y+1:y+rc(j))=mail(:rc(j),j,me)
  enddo
  select rank(b)
  rank(1)
   b=r
  rank(3)
   b=reshape(r,shape(b))
  end select
  status=0
  if(mode=='send'.or.(mode=='return'.and.calls>size(sc)))status=1
 end subroutine
end module
module redistribution
 use iso_fortran_env,only:int64
 implicit none
contains
"""

DRIVER = """
 end subroutine
end module
program test
 use redistribution
 use mpi
 implicit none
 call get_command_argument(1,mode)
 call check([1,4,2],8)
 call check([2,2,2,2],4)
 call check([4],3)
 call check([1,2,3,4,5,6,7,8],19)
contains
 subroutine check(bands,original)
  integer::bands(:),original,nk,n,i,j,k,h,l,x,y,p,q
  complex(8),allocatable::ref(:,:,:),src(:,:,:),dst(:,:,:),work(:,:,:,:)
  nk=original;n=size(bands);calls=0
  allocate(ref(3,sum(bands),nk),src(6,sum(bands),nk),work(3,sum(bands),nk,n))
  allocate(mail(size(ref),n,n),lengths(n,n))
  do k=1,nk
   do j=1,sum(bands)
    do i=1,3
     ref(i,j,k)=cmplx(k*100+j,-i,8)
    enddo
   enddo
  enddo
  ref(1,1,1)=cmplx(-0d0,0d0,8)
  src=0;src(::2,:,:)=ref
  mail=0
  do i=1,n
   x=sum(bands(:i-1))+1;y=sum(bands(:i))
   do j=1,n
    p=(j-1)*nk/n+1;q=j*nk/n
    h=size(ref(:,x:y,p:q));lengths(i,j)=h
    mail(:h,i,j)=reshape(ref(:,x:y,p:q),[h])
   enddo
  enddo
  do me=1,n
   x=sum(bands(:me-1))+1;y=sum(bands(:me))
   p=(me-1)*nk/n+1;q=me*nk/n
   if(mode=='empty')nk=n-1
   if(mode=='overflow')nk=huge(1)
   if(mode=='shape')nk=nk+1
   call taylor_redistribute(src(::2,x:y,:),dst,bands,nk,me-1,19,91,.false.)
   if(any(shape(dst)/=[3,sum(bands),q-p+1]))error stop 5
   if(any(dst/=ref(:,:,p:q)))error stop 6
   work(:,:,p:q,me)=dst
  enddo
  lengths=transpose(lengths)
  do l=1,size(ref)
   mail(l,:,:)=transpose(mail(l,:,:))
  enddo
  do me=1,n
   p=(me-1)*nk/n+1;q=me*nk/n
   x=sum(bands(:me-1))+1;y=sum(bands(:me))
   call taylor_redistribute(work(:,:,p:q,me),dst,bands,nk,me-1,19,91,.true.)
   if(any(shape(dst)/=[3,bands(me),nk]))error stop 7
   if(any(transfer_bits(dst)/=transfer_bits(ref(:,x:y,:))))error stop 8
  enddo
  if(calls/=merge(2*n,0,n>1))error stop 9
  if(any(transfer_bits(src(::2,:,:))/=transfer_bits(ref)))error stop 10
  deallocate(mail,lengths)
 end subroutine
 function transfer_bits(a)result(bits)
  complex(8)::a(:,:,:)
  integer(int64)::bits(2*size(a))
  bits=transfer(a,bits)
 end function
end program
"""

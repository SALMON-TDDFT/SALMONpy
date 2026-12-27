"""Test extracted production pack, MPI adapter and unpack without an MPI library."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
XC = ROOT / 'runtime/sources/solver/src/xc'


class TileExchange(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_variable_transfer(self):
        kernel = (XC / 'exx_k_exchange.f90').read_text(encoding='utf-8')
        native = (XC / 'exx_native.f90').read_text(encoding='utf-8')
        pairs = (XC / 'exx_k_pairs.f90').read_text(encoding='utf-8')
        import re
        statements = re.sub(r'&\s*\n\s*&?', '', native).splitlines()
        spinor = [line for line in statements if 'call exx_spinor_apply_distributed(' in line]
        self.assertEqual(len(spinor), 2)
        for call in spinor:
            self.assertIn('variable_tiles=transpose_orbit_tiles', call)
        self.assertEqual(native.count('variable_tiles=transpose_orbit_tiles'), 5 + len(spinor))
        for source, shapes in ((kernel, ('rank,b,ng', 'rank,cols,1')), (pairs, ('id,batch,1',))):
            self.assertEqual(source.count('call exchange_active_tiles('), 2 * len(shapes))
            for shape in shapes:
                for reverse in ('.false.', '.true.'):
                    self.assertIn(f'call exchange_active_tiles(send,recv,counts,active,{shape},comm,{reverse},variable_tiles)',
                                  source)
        interface = kernel[kernel.index('    subroutine k_tile_exchange('):
                           kernel.index('    subroutine fft_layout_synchronizer(')]
        helper = kernel[kernel.index('  subroutine exchange_active_tiles('):
                        kernel.index('  subroutine exx_k_kernel_apply_distributed(')]
        adapter = native[native.index('  subroutine transpose_orbit_tiles('):
                         native.index('  subroutine check_k_algorithm(')]
        source = (MOCK + interface + '  end interface\ncontains\n' + helper
                  + adapter + 'end module\n' + DRIVER)
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True, timeout=60)

            Path(tmp, 'tiles.f90').write_text(source, encoding='utf-8')
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-cpp', '-DUSE_MPI', '-fcheck=all', '-c', 'tiles.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'tiles.o', '-o', 'tiles')
            run(str(Path(tmp, 'tiles').resolve()))


MOCK = """
module mpi
 implicit none
 integer,parameter::MPI_DOUBLE_COMPLEX=7,MPI_SUCCESS=0
 integer::me,calls,wire,stride
 integer,allocatable::lengths(:,:)
 complex(8),allocatable::mail(:,:,:)
contains
 subroutine MPI_Alltoallv(a,sc,sd,t,b,rc,rd,u,c,s)
  complex(8),intent(in)::a(:)
  complex(8),intent(out)::b(:)
  integer,intent(in)::sc(:),sd(:),rc(:),rd(:),t,u,c
  integer::s,p
  calls=calls+1
  if(t/=7.or.u/=7.or.c/=19)error stop 1
  do p=1,size(sc)
   if(sc(p)/=lengths(me,p).or.rc(p)/=lengths(p,me))error stop 2
   if(sd(p)/=(p-1)*stride.or.rd(p)/=sd(p))error stop 3
   if(any(a(sd(p)+1:sd(p)+sc(p))/=mail(:sc(p),me,p)))error stop 4
   b(rd(p)+1:rd(p)+rc(p))=mail(:rc(p),p,me)
   if(p/=me)wire=wire+sc(p)
  enddo
  s=0
 end subroutine
end module
module tiles
 use iso_c_binding
 implicit none
 abstract interface
"""

DRIVER = """
program test
 use tiles
 use mpi
 implicit none
 integer::a,b,c,k(64),rows(64)
 call check([1],[2],3,5)
 do a=0,3
  do b=0,3
   do c=0,3
    if(a+b+c==0)cycle
    call check([a,b,c],[4,3,0],4,5)
    call check([a,b,c],[15,7,0],15,1)
    call check([a,b,c],[1,1,1],1,9)
   enddo
  enddo
 enddo
 k=1;k(:16)=2;rows=1
 call check(k,rows,1,8)
 rows=0;rows(1)=4
 call check(k,rows,8,1)
contains
 subroutine check(counts,active,h,cols)
  integer::counts(:),active(:),h,cols,n,p,q,i,j,l,idx,pass
  complex(8),allocatable::a(:),b(:),reference(:,:,:)
  n=size(counts);stride=h*cols*maxval(counts)
  allocate(lengths(n,n),mail(stride,n,n),a(n*stride),b(n*stride),reference(stride,n,n))
  reference=0;lengths=0;mail=0
  do p=1,n
   do q=1,n
    do j=1,counts(p)*cols
     do i=1,active(q)
      idx=(j-1)*h+i
      reference(idx,p,q)=cmplx(p*1000+q,-idx,8)
      lengths(p,q)=lengths(p,q)+1
      mail(lengths(p,q),p,q)=reference(idx,p,q)
     enddo
    enddo
   enddo
  enddo
  do pass=1,2
   calls=0;wire=0
   do me=1,n
    do p=1,n
     l=(p-1)*stride
     a(l+1:l+stride)=reference(:,me,p)
    enddo
    call exchange_active_tiles(a,b,counts,active,me-1,h,cols,19,pass==2,transpose_orbit_tiles)
    do p=1,n
     l=(p-1)*stride
     if(any(b(l+1:l+stride)/=reference(:,p,me)))error stop 5
    enddo
   enddo
   if(calls/=n.or.wire/=cols*(sum(counts)*sum(active)-dot_product(counts,active)))error stop 6
   lengths=transpose(lengths)
   do i=1,stride
    reference(i,:,:)=transpose(reference(i,:,:))
    mail(i,:,:)=transpose(mail(i,:,:))
   enddo
  enddo
  deallocate(lengths,mail)
 end subroutine
end program
"""

"""Compare the dense ACE endpoint with its former per-k calls using mock panels."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
XC = ROOT / 'runtime/sources/solver/src/xc'


class AceBatch(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_batch(self):
        native = (XC / 'exx_native.f90').read_text(encoding='utf-8')
        endpoint = native.split('    subroutine apply_endpoint(state)')[1].split('    end subroutine')[0]
        self.assertEqual(endpoint.count('call orbital_ace_apply('), 1)
        self.assertNotIn('slice%', endpoint)
        src = (XC / 'exx_orbitals.f90').read_text(encoding='utf-8')
        layout = src[src.index('  subroutine orbital_check('):src.index('  subroutine orbital_overlap(')]
        apply = src[src.index('  subroutine orbital_ace_apply('):src.index('  subroutine packed_ace_apply(')]
        fixed = apply.replace('subroutine orbital_ace_apply(', 'subroutine fixed_apply(')
        fixed = fixed.replace('sum_width=merge(width,panel_width,spatial_size<=2)', 'sum_width=panel_width')
        fixed = fixed.replace('call comm_bcast(panel(:,:width),', 'call comm_bcast(panel,')
        fixed = fixed.replace('if(rank==owner)panel', 'panel=0d0\n        if(rank==owner)panel')
        finite = src[src.index('  pure logical function finite_real_2d('):
                     src.index('  pure logical function finite_real_3d(')]
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True, timeout=60)

            Path(tmp, 'batch.f90').write_text(MOCK + layout + apply + fixed + finite + DRIVER, encoding='utf-8')
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-fcheck=all', '-c', 'batch.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'batch.o', '-o', 'batch')
            run(str(Path(tmp, 'batch').resolve()))


MOCK = """
module mock
 use ieee_arithmetic
 implicit none
 type s_exx_ace
  complex(8),allocatable::factors(:,:,:)
  real(8)::dv=0.125d0
  logical::packed=.false.
 end type
 integer::me,layouts,panels,sums,columns,spatial,sum_columns
 logical::fixed_width
 integer,parameter::nt(0:2)=[1,3,2],nf(0:2)=[33,0,2]
 logical::fast,peer_error=.false.
 complex(8)::full(5,35,4)
 interface comm_bcast
  module procedure broadcast_count,broadcast_panel
 end interface
 interface salmon_all_finite
  module procedure finite_real_2d
 end interface
contains
 subroutine comm_get_groupinfo(c,r,n)
  integer::c,r,n
  r=me;n=3
  if(c==11)then
   r=0;n=spatial
  endif
 end subroutine
 subroutine comm_get_max(v,c)
  integer::v,c
  if(peer_error.and.c==12)v=1
 end subroutine
 logical function comm_hse_local(bad,stage)
  integer::bad
  character(*)::stage
  comm_hse_local=fast
 end function
 subroutine broadcast_count(v,c,r)
  integer::v,c,r
  if(mod(layouts,6)<3)then
   if(v/=nt(me))error stop 1
   v=nt(r)
  else
   if(v/=nf(me))error stop 2
   v=nf(r)
  endif
  layouts=layouts+1
 end subroutine
 subroutine broadcast_panel(v,c,r)
  integer::c,r,k,j,lo(3),hi(3),owner(3),w
  complex(8)::v(:,:)
  lo=[1,33,34];hi=[32,33,35];owner=[0,0,2]
  k=panels/3+1;j=mod(panels,3)+1;w=hi(j)-lo(j)+1
  if(r/=owner(j).or.c/=12)error stop 3
  if(size(v,2)/=merge(32,w,fixed_width).or..not.is_contiguous(v))error stop 16
  columns=columns+size(v,2)
  if(r==me.and.any(v(:,:w)/=full(:,lo(j):hi(j),k)))error stop 4
  v=0;v(:,:w)=full(:,lo(j):hi(j),k)
  panels=panels+1
 end subroutine
 subroutine comm_summation(x,y,n,c)
  integer::n,c
  complex(8)::x(:,:),y(:,:)
  integer::w,j,widths(3)
  widths=[32,1,2]
  w=merge(32,widths(mod(sums,3)+1),fixed_width.or.spatial>2)
  if(n/=nt(me)*w.or.c/=11.or.size(x)/=n.or.size(y)/=n)error stop 5
  if(.not.is_contiguous(x).or..not.is_contiguous(y))error stop 17
  if(panels/=sums+1)error stop 18
  sum_columns=sum_columns+w
  y=x
  do j=2,spatial
   y=y+cmplx(0.17d0*j,-0.31d0*j,8)
  enddo
  sums=sums+1
 end subroutine
 subroutine packed_ace_apply(a,t,b,r,o,s)
  type(s_exx_ace)::a
  complex(8)::t(:,:,:),b(:,:,:)
  integer::r,o,s
  error stop 6
 end subroutine
"""

DRIVER = """
end module
program test
 use mock
 implicit none
 integer::i,j,k,m,s,lo
 type(s_exx_ace)::a,part
 complex(8),allocatable::t(:,:,:),out(:,:,:),ref(:,:,:)
 do k=1,4
  do j=1,35
   do i=1,5
    full(i,j,k)=cmplx(0.13d0*i-j,0.71d0*k+i,8)
   enddo
  enddo
 enddo
 do spatial=1,4
 do m=0,1
 fast=m==1
 do me=0,2
  lo=sum(nf(:me-1))+1
  a%factors=full(:,lo:lo+nf(me)-1,:)
  t=full(:,:nt(me),:)
  allocate(out(5,nt(me),4),ref(5,nt(me),4))
  layouts=0;panels=0;sums=0
  columns=0;sum_columns=0;fixed_width=.true.
  do k=1,4
   part%factors=a%factors(:,:,k:k)
   call fixed_apply(part,t(:,:,k:k),ref(:,:,k:k),11,12,s)
   if(s/=0)error stop 7
  enddo
  if(layouts/=24.or.panels/=12.or.sums/=12.or.columns/=384)error stop 8
  if(sum_columns/=384)error stop 19
  columns=0;sum_columns=0;fixed_width=.false.
  layouts=0;panels=0;sums=0
  call orbital_ace_apply(a,t,out,11,12,s)
  if(s/=0.or.layouts/=6.or.panels/=12.or.sums/=12.or.columns/=140)error stop 9
  if(sum_columns/=merge(140,384,spatial<=2))error stop 20
  if(any(transfer(out,[0_8])/=transfer(ref,[0_8])))error stop 10
  panels=0;layouts=0
  if(.not.fast)then
   peer_error=.true.
   call orbital_ace_apply(a,t,out,11,12,s)
   peer_error=.false.
   if(s==0.or.panels/=0.or.layouts/=0)error stop 14
  endif
  t(5,1,4)=ieee_value(0d0,ieee_quiet_nan)
  call orbital_ace_apply(a,t,out,11,12,s)
  if(s==0.or.panels/=0)error stop 11
  t=full(:,:nt(me),:)
  call orbital_ace_apply(part,t,out,11,12,s)
  if(s==0.or.panels/=0)error stop 12
  if(nf(me)>0)then
   a%factors(5,nf(me),4)=cmplx(0d0,ieee_value(0d0,ieee_positive_inf),8)
   call orbital_ace_apply(a,t,out,11,12,s)
   if(s==0.or.panels/=0)error stop 13
  endif
  deallocate(a%factors)
  call orbital_ace_apply(a,t,out,11,12,s)
  if(s==0.or.panels/=0.or.layouts/=0)error stop 15
  deallocate(out,ref)
 enddo
 enddo
 enddo
end program
"""

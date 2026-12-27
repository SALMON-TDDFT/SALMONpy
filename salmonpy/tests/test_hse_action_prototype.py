"""Replay each rank's Fortran delivery routine with a checked mock transport."""
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from tools.model_hse_traffic import packed_action_tree

ROOT = Path(__file__).resolve().parents[2]


def write_cases(stream):
    big = 2.**54
    layouts = [[1]*p for p in range(1, 66)]
    layouts.extend(([0, 3, 0, 1, 2], [1, 0, 0, 5], [0]*7))
    for counts in layouts:
        p = len(counts)
        for owner, count in enumerate(counts):
            for target in range(count):
                parts = []
                for r in range(p):
                    a = (big, -big, 1.)[r] if r < 3 else 0.
                    b = (1., big, -big)[r] if r < 3 else 0.
                    parts.append([complex(a, b), complex(.1*(r+1), -.3*(target+1)),
                                  complex(-0., -0.), complex(0., -0.) if r else complex(-0., 0.),
                                  complex(r-owner, r+target) if counts[r] else 0j,
                                  complex(b, -a) if r % 2 else 0j])
                expected = [packed_action_tree(row, owner if p == 2 else None)[0][owner]
                            for row in zip(*parts)]
                stream.write(struct.pack('=ii', p, owner))
                for row in parts+[expected]:
                    for z in row:
                        stream.write(struct.pack('=dd', z.real, z.imag))


class ActionPrototype(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_rank_local_transport(self):
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        source = ROOT / 'tools/packed_action_tree_prototype.f90'
        orbitals = (ROOT / 'runtime/sources/solver/src/xc/exx_orbitals.f90').read_text(encoding='utf-8')
        start = orbitals.index('          partial_action=0d0', orbitals.index('  subroutine packed_ace_apply('))
        fold = orbitals[start:orbitals.index('          ! Reuse only the consumed column', start)]
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True, timeout=60)

            shutil.copyfile(source, Path(tmp, 'prototype.f90'))
            Path(tmp, 'driver.f90').write_text(DRIVER.replace('! LOCAL_FOLD', fold), encoding='utf-8')
            with Path(tmp, 'cases.bin').open('wb') as stream:
                write_cases(stream)
            run(sys.executable, '-B', checker, '--source-root', tmp)
            for opt in ('-O2', '-O3'):
                run('gfortran', opt, '-fcheck=all', '-c', 'prototype.f90', 'driver.f90')
                run(sys.executable, '-B', checker, '--object-tree', tmp)
                run('gfortran', 'prototype.o', 'driver.o', '-o', 'replay')
                run(str(Path(tmp, 'replay').resolve()))


DRIVER = """
module mailbox
 use iso_fortran_env, only: real64
 implicit none
 integer,parameter :: grid=6,limit=65
 integer :: me,dest(0:limit-1),sent_at(0:limit-1),depth(0:limit-1),sends,fail
 complex(real64) :: messages(grid,0:limit-1)
contains
 subroutine exchange(sending,peer,level,values,status)
  logical,intent(in)::sending
  integer,intent(in)::peer,level
  complex(real64),intent(inout)::values(:)
  integer,intent(out)::status
  if(size(values)/=grid.or.peer==me)error stop 1
  status=0
  if(fail==merge(1,2,sending).or.(fail==3.and.level==2))then
   status=91
   return
  endif
  if(sending)then
   if(sent_at(me)/=0.or.level<=depth(me))error stop 2
   messages(:,me)=values
   sent_at(me)=level;dest(me)=peer;sends=sends+1
  else
   if(dest(peer)/=me.or.sent_at(peer)/=level.or.level<=depth(me))error stop 3
   values=messages(:,peer)
   depth(me)=level
   dest(peer)=-1
  endif
 end subroutine
 subroutine local_action(rank,first,coeff,partial_action)
  integer,intent(in)::rank,first
  complex(real64),intent(in)::coeff(:)
  complex(real64),intent(out)::partial_action(:)
  type sparse
   integer,allocatable::offset(:),row(:)
   complex(real64),allocatable::values(:)
  end type
  type(sparse)::ace
  integer::j,k
  select case(rank)
  case(0)
   ace%offset=[1,3,4];ace%row=[1,4,1];ace%values=[(1d0,0d0),(0d0,1d0),(2d0,0d0)]
  case(2)
   ace%offset=[1,2];ace%row=[4];ace%values=[(1d0,-1d0)]
  case default
   ace%offset=[1]
  end select
! LOCAL_FOLD
 end subroutine
end module

program replay
 use mailbox
 use packed_action_tree_prototype
 implicit none
 integer::p,owner,s,idx,pass,level,stat
 integer,parameter::first(0:3)=[1,3,3,4],counts(0:3)=[0,3,1,0]
 complex(real64)::coeff(3)
 complex(real64)::partial(grid),panel(grid,2),answer(grid),expected(grid),values(grid,0:limit-1)
 complex(real64),parameter::guard=(17d0,-3d0)
 open(10,file='cases.bin',access='stream',form='unformatted',status='old',action='read')
 do
  read(10,iostat=s)p,owner
  if(is_iostat_end(s))exit
  if(s/=0.or.p<1.or.p>limit)error stop 4
  read(10)values(:,:p-1),expected
  dest=-1;sent_at=0;depth=0;sends=0;fail=0
  answer=guard
  ! Higher nonowners finish first. The owner receives from either side.
  do idx=p-1,-1,-1
   if(idx==owner)cycle
   me=merge(idx,owner,idx>=0)
   partial=values(:,me);panel=guard
   call deliver_action(me,p,owner,partial,panel(:,1),exchange,stat)
   if(stat/=0.or.any(panel(:,2)/=guard))error stop 5
   if(me==owner)answer=panel(:,1)
  enddo
  if(any(transfer(answer,[0_8])/=transfer(expected,[0_8])))error stop 6
  if(any(dest/=-1).or.sends/=p-1.or.sent_at(owner)/=0)error stop 7
  level=0
  do while(2**level<p)
   level=level+1
  enddo
  if(depth(owner)/=level.or.maxval(sent_at)>level)error stop 8
 enddo
 close(10)
 ! Rank 1 owns targets but no factors. Rank 0 owns factors but no targets.
 do owner=0,3
  do idx=1,counts(owner)
   dest=-1;sent_at=0;depth=0;sends=0;fail=0
   coeff=[cmplx(idx,1,real64),(2d0,-1d0),(-3d0,2d0)]
   expected=0
   expected(1)=-coeff(1)-2*coeff(2)
   expected(4)=-(0d0,1d0)*coeff(1)-(1d0,-1d0)*coeff(3)
   do s=3,-1,-1
    if(s==owner)cycle
    me=merge(s,owner,s>=0)
    call local_action(me,first(me),coeff,partial)
    panel=guard
    call deliver_action(me,4,owner,partial,panel(:,1),exchange,stat)
    if(stat/=0.or.any(panel(:,2)/=guard))error stop 12
    if(me==owner)answer=panel(:,1)
   enddo
   if(any(transfer(answer,[0_8])/=transfer(expected,[0_8])))error stop 13
  enddo
 enddo
 ! Failure at sender and at owner. No retry or publication.
 do pass=1,2
  me=merge(1,0,pass==1);fail=pass
  answer=guard;partial=0;panel=0
  call deliver_action(me,2,0,partial,panel(:,1),exchange,stat)
  if(me==0.and.stat==0)answer=panel(:,1)
  if(stat/=91.or.any(answer/=guard))error stop 9
 enddo
 ! First receive succeeds, then the owner fails to receive the other half.
 dest=-1;sent_at=0;depth=0;sends=0;fail=3
 answer=guard;partial=1;panel=0
 me=1
 call deliver_action(me,4,0,partial,panel(:,1),exchange,stat)
 if(stat/=0)error stop 14
 me=0
 call deliver_action(me,4,0,partial,panel(:,1),exchange,stat)
 if(stat==0)answer=panel(:,1)
 if(stat/=91.or.any(answer/=guard).or.depth(0)/=1.or.any(partial/=2))error stop 15
 call deliver_action(0,2,2,partial,panel(:,1),exchange,stat)
 if(stat==0)error stop 10
 call deliver_action(0,2,0,partial,panel(:grid-1,1),exchange,stat)
 if(stat==0)error stop 11
end program
"""

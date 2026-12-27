"""Extract the native conversion routines. No solver or MPI library is linked."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class NativeRoutes(unittest.TestCase):
    def test_hybrid_projection_schedule(self):
        rt = ROOT / 'runtime/sources/solver/src/rt'
        native = (rt / 'ptcn_native.f90').read_text(encoding='utf-8')
        core = (rt / 'ptcn_core.f90').read_text(encoding='utf-8')
        self.assertNotIn('call project(u,initial_hu', native)
        self.assertEqual(native.count('initial_rhs=rhs_cn'), 1)
        self.assertEqual(core.count('call gradient(u,hu,dv,r,nocc)'), 1)
        self.assertLess(core.index('shape(initial_rhs)'), core.index('call consensus(admission)'))
        self.assertEqual(core.count('call gradient(x,hu,dv,r,nocc)'), 2)
        self.assertEqual(native.count('call state_metrics(x,gram,ne,status)'), 2)
        self.assertIn('call action(x,work_hu,.true.)\n  call project(x,work_hu,', native)
        self.assertIn('work_hu=x+(0d0,.5d0)*dt*initial_hu-rhs_cn', native)

    def test_hybrid_norm_reuse(self):
        rt = ROOT / 'runtime/sources/solver/src/rt'
        native = (rt / 'ptcn_native.f90').read_text(encoding='utf-8')
        core = (rt / 'ptcn_core.f90').read_text(encoding='utf-8')
        self.assertEqual(core.count('scale=norm(u)'), 1)
        self.assertIn('if(scale<=0.or..not.ieee_is_finite(scale))admission=1', core)
        self.assertLess(core.index('if(error<1d-10)then'), core.index('initial_norm=scale'))
        self.assertIn('initial_norm=initial_norm', native)
        self.assertNotIn('global_norm(u)', native)
        self.assertIn('correction_norm=global_norm(x-initial_hu)/initial_norm', native)
        self.assertIn('post_residual=global_norm(work_hu)/initial_norm', native)
        self.assertIn('call reduce(matrix)', core)
        self.assertIn('if(present(consensus))call consensus(mixing_status)', core)

    def test_descriptors_and_conversions(self):
        path = ROOT / 'runtime/sources/solver/src/rt/ptcn_native_matrix.f90'
        source = path.read_text(encoding='utf-8').split(' subroutine ptcn_owner_lowdin(')[0]
        # Instrument only the extracted allocation site, including a local STAT failure.
        marker = '   allocate(work%xbuf'
        self.assertEqual(source.count(marker), 1)
        source = source.replace(marker, """   allocations=allocations+1
   if(allocations==fail_alloc)then
    s=81
   else
    allocate(work%xbuf""").replace('work%pos(0:p%np-1),stat=s)',
                                  'work%pos(0:p%np-1),stat=s)\n   endif')
        source = source.replace(' private', ' public').replace(
            ',ptcn_owner_project,ptcn_owner_lowdin,ptcn_owner_gram', '')
        source = source.replace(' public::ptcn_owner_matrix,ptcn_owner_create,ptcn_owner_destroy', '')
        core = path.with_name('ptcn_core.f90').read_text(encoding='utf-8')
        start = core.index('    rhs=u-')
        rhs = core[start:core.index('    do outer=', start)]
        driver = DRIVER.replace('! INSERT_RHS', rhs)
        native = path.with_name('ptcn_native.f90').read_text(encoding='utf-8')
        norm = native[native.index(' real(8) function global_norm'):native.index(' subroutine pack(')]
        ratios = [line for line in native.splitlines() if '/initial_norm' in line]
        driver = driver.replace('! NORM_BODY', norm).replace('! RATIOS', '\n'.join(ratios))
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True)
            Path(tmp, 'mock.f90').write_text(STUBS+source+'end module\n'+driver, encoding='utf-8')
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-fcheck=all', '-c', 'mock.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'mock.o', '-o', 'mock')
            run(str(Path(tmp, 'mock').resolve()))


STUBS = """
module communication
contains
 logical function comm_hse_local(err,name)
  integer::err
  character(*)::name
  comm_hse_local=.false.
 end function
end module
module mpi
 implicit none
 integer,parameter::MPI_COMM_NULL=-1,MPI_INTEGER=1,MPI_MAX=2,MPI_DOUBLE_COMPLEX=3
 integer::me,lo(0:5),hi(0:5),bs,rows,cols,gathers,moves,swaps,votes,nproc=4,fail_vote=-1
 logical::reverse,projecting=.false.
 integer::allocations=0,fail_alloc=-1,offset
contains
 subroutine MPI_Comm_size(c,n,s)
  integer::c,n,s
  n=nproc;s=0
 end subroutine
 subroutine MPI_Comm_rank(c,r,s)
  integer::c,r,s
  r=me;s=0
 end subroutine
 subroutine MPI_Allreduce(a,b,n,t,op,c,s)
  integer::a,b,n,t,op,c,s
  b=a;s=0;votes=votes+1
  if(votes==fail_vote)b=77
 end subroutine
 subroutine MPI_Allgather(a,n,t,b,m,u,c,s)
  integer::a,n,t,b(0:nproc-1),m,u,c,s
  gathers=gathers+1;b=merge(lo(:nproc-1),hi(:nproc-1),gathers==1);s=0
  if(a/=b(me))error stop 1
 end subroutine
 subroutine MPI_Alltoallv(a,sc,sd,t,b,rc,rd,u,c,s)
  integer::sc(0:nproc-1),sd(0:nproc-1),rc(0:nproc-1),rd(0:nproc-1),t,u,c,s
  complex(8)::a(*),b(*)
  integer::r,j,i,k,l,owner,src,dst
  swaps=swaps+1;s=0
  offset=merge(100,0,projecting.and.swaps==2)
  if(t/=MPI_DOUBLE_COMPLEX.or.u/=t)error stop 30
  k=0;l=0
  do r=0,nproc-1
   if(k/=sd(r).or.l/=rd(r))error stop 31
   owner=0
   do j=1,hi(nproc-1)
    do while(hi(owner)<j)
     owner=owner+1
    enddo
    do i=1,17
     src=owner
     dst=mod((i-1)/bs,rows)*cols+mod((j-1)/bs,cols)
     if(reverse)then
      src=dst;dst=owner
     endif
     if(src==me.and.dst==r)then
      k=k+1
      if(a(k)/=cmplx(i+offset,-j,8))error stop 32
     endif
     if(src==r.and.dst==me)then
      l=l+1;b(l)=cmplx(i+offset,-j,8)
     endif
    enddo
   enddo
   if(k/=sd(r)+sc(r).or.l/=rd(r)+rc(r))error stop 2
  enddo
 end subroutine
end module
module ptcn_distributed_matrix
 implicit none
 type ptcn_matrix_grid
  integer::dw(9)=0,context=2,nprow,npcol,mycol,block,wnc,wnr,wr,wc
 end type
contains
 subroutine ptcn_grid_create(g,ng,n,block,c,err)
  use mpi, only: nproc,me,bs,rows,cols
  type(ptcn_matrix_grid)::g
  integer::ng,n,block,c,err,j
  g%block=block;g%nprow=merge(2,1,nproc==4.or.nproc==6)
  g%npcol=nproc/g%nprow;g%mycol=mod(me,g%npcol)
  bs=block;rows=g%nprow;cols=g%npcol
  g%wnr=0;g%wnc=0
  do j=0,ng-1
   if(mod(j/block,g%nprow)==me/(nproc/g%nprow))g%wnr=g%wnr+1
  enddo
  do j=0,n-1
   if(mod(j/block,nproc/g%nprow)==mod(me,nproc/g%nprow))g%wnc=g%wnc+1
  enddo
  g%wr=max(1,g%wnr);g%wc=max(1,g%wnc)
  g%dw=[1,2,ng,n,block,block,0,0,ng];err=0
 end subroutine
 subroutine ptcn_project(g,a,b,dv,nocc,c,err,occupations)
  use mpi, only: reverse,allocations,swaps
  type(ptcn_matrix_grid)::g
  complex(8)::a(:,:),b(:,:),c(:,:)
  real(8)::dv
  real(8),optional::occupations(:)
  integer::nocc,err
  if(allocations/=1.or.swaps/=2)error stop 40
  if(any(b(:g%wnr,:g%wnc)/=a(:g%wnr,:g%wnc)+100))error stop 41
  c=a;err=0;reverse=.true.
 end subroutine
 subroutine ptcn_grid_destroy(g)
  type(ptcn_matrix_grid)::g
 end subroutine
end module
integer function sys2blacs_handle(c)
 integer::c
 sys2blacs_handle=1
end function
integer function numroc(n,b,r,start,np)
 integer::n,b,r,start,np
 integer::i
 numroc=0
 do i=0,n-1
  if(mod(i/b,np)==r)numroc=numroc+1
 enddo
end function
subroutine blacs_gridinit(c,order,n,m)
 integer::c,n,m
 character(*)::order
 if(n/=1.or.m<1.or.order/='R')error stop 3
end subroutine
subroutine blacs_gridexit(c)
 integer::c
end subroutine
subroutine descinit(d,m,n,mb,nb,i,j,c,lld,s)
 integer::d(9),m,n,mb,nb,i,j,c,lld,s
 d=[1,c,m,n,mb,nb,i,j,lld];s=0
end subroutine
subroutine pzgemr2d(m,n,a,ia,ja,da,b,ib,jb,db,context)
 use mpi
 implicit none
 integer::m,n,ia,ja,da(9),ib,jb,db(9),context,i,j,k,l
 complex(8)::a(m,*),b(m,*)
 moves=moves+1
 if(context/=2.or.any([ia,ja,ib,jb]/=1))error stop 4
 if(da(2)/=merge(2,1,reverse).or.db(2)/=merge(1,2,reverse))error stop 5
 ! Verify every local source column. Synthesize other ranks from global IDs.
 k=0;l=0
 do j=1,n
  if(owns(da,j))then
   k=k+1
   do i=1,m
    if(a(i,k)/=cmplx(i,-j,8))error stop 6
   enddo
  endif
  if(owns(db,j))then
   l=l+1
   do i=1,m
    b(i,l)=cmplx(i,-j,8)
   enddo
  endif
 enddo
contains
 logical function owns(desc,col)
  integer::desc(9),col
  if(desc(2)==1)then
   owns=mod((col-1)/desc(6),4)==me
  else
   ! Mock grid storage replicated; block-cyclic offsets tested in test_ptcn_routes.
   owns=.true.
  endif
 end function
end subroutine
"""

DRIVER = """
program test
 use ptcn_native_matrix
 use ieee_arithmetic
 implicit none
 type mock_info
  integer::icomm_rko=1
 end type
 type(mock_info)::info
 integer::sums
 call check_norm()
 call count_limit()
 call check([3,3,3,3],.true.)
 call check([3,3,2,0],.true.)
 call check([1,1,0,0],.true.)
 call check([0,1,0,0],.false.)
 call check([2,0,5,4,0,6],.false.)
 call check([4,0,9],.false.)
 call check([0,2,0,3],.false.)
 call check([3,2,3,0],.false.)
 call local_copy([1,0,0,0],1,.true.)
 call local_copy([1,1,1,1],17,.false.)
 call local_copy([3,3,3],17,.true.)
 call local_copy([1,1,0],17,.true.)
 call local_copy([3,3,2],17,.false.)
 call local_copy([33],37,.true.)
contains
 ! NORM_BODY
 subroutine comm_summation(local,total,comm)
  real(8)::local,total
  integer::comm
  sums=sums+1
  total=local+9d0
 end subroutine
 subroutine check_norm()
  complex(8)::u(1,1,1),x(1,1,1),initial_hu(1,1,1),work_hu(1,1,1)
  real(8)::initial_norm,correction_norm,post_residual,old_c,old_r
  integer::trial
  do trial=1,2
   u=cmplx(trial,4,8);x=3;initial_hu=1;work_hu=(1d0,2d0)
   sums=0
   initial_norm=global_norm(u)
   ! RATIOS
   if(sums/=3)error stop 51
   old_c=global_norm(x-initial_hu)/global_norm(u)
   old_r=global_norm(work_hu)/global_norm(u)
   if(old_c/=correction_norm.or.old_r/=post_residual)error stop 52
  enddo
 end subroutine
 subroutine count_limit()
  type(ptcn_owner_matrix)::p
  integer::s
  ! Native buffers fit int32, but 500000 x 4299 on the grid does not.
  lo=[1,2147,4294,6441,0,0];hi=[2146,4293,6440,8587,0,0]
  do me=0,3
   gathers=0;votes=0
   call ptcn_owner_create(p,1000000,8587,lo(me),hi(me),1,s)
   if(s/=0.or.p%direct.or.p%packed.or.p%context<0)error stop 36
   call ptcn_owner_destroy(p)
  enddo
 end subroutine
 subroutine local_copy(counts,ng,same)
  integer::counts(0:),ng,i,j,r,s,stride
  logical::same
  type(ptcn_owner_matrix)::p
  complex(8),allocatable::x(:,:),w(:,:)
  nproc=size(counts)
  do r=0,nproc-1
   lo(r)=1+sum(counts(:r-1));hi(r)=lo(r)+counts(r)-1
  enddo
  do me=0,nproc-1
   gathers=0;votes=0
   call ptcn_owner_create(p,ng,sum(counts),lo(me),hi(me),1,s)
   if(s/=0.or.(p%same_layout.neqv.same).or.gathers/=2)error stop 20
   if(same)then
    if(p%context/=-1)error stop 21
    do stride=1,2
     allocate(x(ng*stride,counts(me)),w(p%grid%wr,p%grid%wc))
     moves=0;swaps=0;votes=0
     x=0;w=-1
     do j=1,counts(me)
      do i=1,ng
       x(1+(i-1)*stride,j)=cmplx(i,lo(me)+j-1,8)
      enddo
     enddo
     call to_grid(p,x(::stride,:),w,s)
     if(s/=0)error stop 22
     if(counts(me)==0.and.any(w/=0))error stop 23
     x=0
     call from_grid(p,w,x(::stride,:),s)
     if(s/=0.or.moves/=0.or.swaps/=0.or.votes/=2)error stop 24
     do j=1,counts(me)
      do i=1,ng
       if(x(1+(i-1)*stride,j)/=cmplx(i,lo(me)+j-1,8))error stop 25
      enddo
     enddo
     if(stride==2.and.any(x(2::2,:)/=0))error stop 26
     if(counts(me)>0)then
      x(1,1)=cmplx(0d0,ieee_value(0d0,ieee_positive_inf),8)
      call to_grid(p,x(::stride,:),w,s)
      if(s==0)error stop 27
     endif
     call from_grid(p,w(:0,:),x(::stride,:),s)
     if(s==0)error stop 28
     deallocate(x,w)
    enddo
   endif
   call ptcn_owner_destroy(p)
  enddo
 end subroutine
 subroutine copy_rhs(u,r,initial_rhs)
  complex(8),intent(in)::u(:,:,:),r(:,:,:)
  complex(8),intent(out),optional::initial_rhs(:,:,:)
  complex(8)::rhs(size(u,1),size(u,2),size(u,3))
  real(8),parameter::dt=0.125d0
  ! INSERT_RHS
 end subroutine
 subroutine check_projection(p,x)
  type(ptcn_owner_matrix)::p
  complex(8)::x(:,:),y(size(x,1),size(x,2)),z(size(x,1),size(x,2))
  complex(8)::saved(size(x,1),size(x,2),1)
  integer::s,trial
  y=x+100
  projecting=.true.
  do trial=1,4
   allocations=0;swaps=0;votes=0;moves=0;reverse=.false.
   fail_alloc=-1;fail_vote=-1
   if(trial==1)fail_alloc=1
   if(trial==2)fail_vote=5
   if(trial==3)fail_alloc=2
   call ptcn_owner_project(p,x,y,1d0,1,z,s)
   if(moves/=0)error stop 42
   select case(trial)
   case(1)
    if(s/=81.or.swaps/=0.or.votes/=3)error stop 43
   case(2)
    if(s/=77.or.swaps/=1.or.votes/=5)error stop 44
   case(3)
    if(s/=81.or.swaps/=2.or.votes/=7)error stop 45
   case(4)
    if(s/=0.or.swaps/=3.or.votes/=7.or.allocations/=2.or.any(z/=x))error stop 46
    call copy_rhs(spread(x,3,1),spread(z,3,1),saved)
    call copy_rhs(spread(x,3,1),spread(z,3,1))
    if(any(saved(:,:,1)/=x-(0d0,.0625d0)*z))error stop 47
   end select
  enddo
  projecting=.false.
 end subroutine
 subroutine check(counts,direct)
  integer::counts(0:),i,j,r,s,n,stride
  logical::direct
  type(ptcn_owner_matrix)::p
  complex(8),allocatable::x(:,:),w(:,:)
  nproc=size(counts);n=sum(counts);lo(0)=1
  do r=0,nproc-1
   if(r>0)lo(r)=hi(r-1)+1
   hi(r)=lo(r)+counts(r)-1
  enddo
  do me=0,nproc-1
   gathers=0;votes=0
   call ptcn_owner_create(p,17,n,lo(me),hi(me),1,s)
   if(s/=0.or.(p%direct.neqv.direct).or.gathers/=2)error stop 7
   if(p%packed.eqv.direct)error stop 33
   if(direct)then
    if(any(p%desc/=[1,1,17,n,1,counts(0),0,0,17]))error stop 8
   else
    if(p%context/=-1.or.votes/=2)error stop 34
   endif
   do stride=1,2
    allocate(x(17*stride,counts(me)))
    if(direct)then
     allocate(w(17,n))
    else
     allocate(w(p%grid%wr,p%grid%wc))
    endif
    x=0
    do j=1,counts(me)
     do i=1,17
      x(1+(i-1)*stride,j)=cmplx(i,-(lo(me)+j-1),8)
     enddo
    enddo
    if(p%packed)call check_projection(p,x(::stride,:))
    moves=0;swaps=0;votes=0;reverse=.false.
    call to_grid(p,x(::stride,:),w,s)
    if(s/=0.or.moves/=merge(1,0,direct).or.swaps/=merge(0,1,direct))error stop 9
    x=0;reverse=.true.
    call from_grid(p,w,x(::stride,:),s)
    if(s/=0.or.moves/=merge(2,0,direct).or.swaps/=merge(0,2,direct).or.votes/=4)error stop 10
    do j=1,counts(me)
     do i=1,17
      if(x(1+(i-1)*stride,j)/=cmplx(i,-(lo(me)+j-1),8))error stop 11
     enddo
    enddo
    if(stride==2.and.any(x(2::2,:)/=0))error stop 12
    if(counts(me)>0)then
     x(1,1)=cmplx(ieee_value(0d0,ieee_quiet_nan),0d0,8)
     call to_grid(p,x(::stride,:),w,s)
     if(s==0.or.moves/=merge(2,0,direct).or.swaps/=merge(0,2,direct))error stop 13
     x(1,1)=cmplx(0d0,ieee_value(0d0,ieee_positive_inf),8)
     call to_grid(p,x(::stride,:),w,s)
     if(s==0.or.moves/=merge(2,0,direct).or.swaps/=merge(0,2,direct))error stop 14
    endif
    if(p%packed)then
     fail_vote=votes+2
     call from_grid(p,w,x(::stride,:),s)
     if(s/=77.or.swaps/=2)error stop 37
     fail_vote=-1
     call from_grid(p,w(:0,:),x(::stride,:),s)
     if(s==0.or.swaps/=2)error stop 35
    endif
    deallocate(x,w)
   enddo
   call ptcn_owner_destroy(p)
  enddo
 end subroutine
end program
"""

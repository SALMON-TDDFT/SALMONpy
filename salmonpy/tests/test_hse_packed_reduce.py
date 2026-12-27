"""Exercise the production packed ACE target loop with synthetic peer data."""
from heapq import heappop, heappush
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class PackedReduce(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_owner_reduce(self):
        self.run_loop(False)

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_fixed_tree_integration(self):
        self.run_loop(True)

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_fixed_pair_integration(self):
        self.run_loop(True, pairs=True)

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_cached_pair_integration(self):
        self.run_loop(True, pairs=True, cached=True)

    def run_loop(self, integrated, pairs=False, cached=False):
        src = (ROOT / 'runtime/sources/solver/src/xc/exx_orbitals.f90').read_text(encoding='utf-8')
        layout = src[src.index('  subroutine orbital_layout('):src.index('  subroutine orbital_overlap(')]
        layout = layout.replace('call comm_bcast(', 'call layout_bcast(').replace('call orbital_check(', 'call layout_vote(')
        metric = (ROOT / 'runtime/sources/solver/src/xc/exx_distributed_metric.f90').read_text(encoding='utf-8')
        grid = metric[metric.index('  pure subroutine metric_grid'):metric.index('  subroutine metric_deliver')]
        apply = metric[metric.index('  subroutine distributed_metric_apply('):metric.index('  logical function finite_matrix')]
        packed = src[src.index('  subroutine packed_ace_apply('):src.index('  pure logical function finite_real_1d')]
        packed = packed.replace('    use mpi,only:MPI_Allgatherv,MPI_IN_PLACE,MPI_DOUBLE_COMPLEX,MPI_SUCCESS,MPI_Abort', '')
        reference = packed.replace('subroutine packed_ace_apply(', 'subroutine original_apply(')
        reference = reference.replace('comm_o,dest=owner)', 'comm_o)')
        reference = reference.replace('if(np>1.and.', 'if(.false..and.')
        reference = reference.replace('batch=2', 'batch=1')
        reference = reference.replace('if(spatial_size==1)', 'if(.false.)')
        self.assertIn('comm_o,dest=owner)', packed)
        finite = src[src.index('  pure logical function finite_real_1d'):src.rindex('end module')]
        mock, driver = MOCK, DRIVER
        if integrated:
            # Instrument only the final reduction in a second, test-only copy.
            reference = packed.replace('subroutine packed_ace_apply(', 'subroutine original_apply(')
            start = packed.index('          if(np==2)then')
            end = packed.index('          if(rank==owner)action', start)
            self.assertEqual(packed[start:end].count('call comm_summation('), 2)
            packed = packed[:start] + """
          actions=actions+1
          if(owner/=roots(actions).or.rank/=me.or.np/=p)error stop 50
          call identical(partial_action,partials(:,me,actions))
          call deliver_action(rank,np,owner,partial_action,panel(:,result_lane),exchange,bad)
          if(bad/=0)then
            status=bad
            return
          endif
""" + packed[end:]
            publish = 'if(rank==owner)action(:,i-lane+result_lane,1)=panel(:,result_lane)'
            self.assertEqual(packed.count(publish), 1)
            packed = packed.replace(publish, publish + """
          if(rank==owner.and.fault==0)write(*,*)rank,0,owner,actions,0""")
            if pairs:
                packed = packed.replace('complex(8),allocatable :: panel(:,:),',
                                        """complex(8),allocatable,target :: panel(:,:)
    integer :: used,need
    complex(8),pointer :: flat(:)
    complex(8),allocatable :: tail(:)
    complex(8),allocatable :: """)
                packed = packed.replace('    ! A panel never crosses', """
    used=ng
    if(mask_run)used=masks(me)%width(ng,n,np,epoch,team)
    if(used<0)return
    if(np>1.and.batch==2.and.any(target_counts>=2))then
      need=max(0,2*used-ng)
      call reserve_tail(need,n,tail,bad,fault==4)
      if(bad/=0)then
        status=bad
        return
      endif
      if(allocated(tail).neqv.(need>4*n))error stop 82
      if(allocated(tail))then
        if(size(tail)/=need-4*n)error stop 83
      endif
    endif
    ! A panel never crosses""")
                single = '          call deliver_action(rank,np,owner,partial_action,panel(:,result_lane),exchange,bad)'
                self.assertEqual(packed.count(single), 1)
                packed = packed.replace(single, """
          if(width==2)then
            panel(:,result_lane)=partial_action
            if(result_lane==1)cycle
            flat(1:2*ng)=>panel
            if(mask_run)call masks(me)%compact(flat,2)
            if(used>0)call deliver_action(rank,np,owner,flat(:2*used),partial_action,exchange,bad,overlap,overlap_r,coeff,rotated,tail)
            if(bad/=0)then
              status=bad
              return
            endif
            if(rank==owner)then
              if(mask_run)then
                call masks(me)%expand(flat(:2*used),action(:,i-1:i,1))
              else
                action(:,i-1:i,1)=panel
              endif
              if(fault==0)then
                write(*,*)rank,0,owner,actions-1,0
                write(*,*)rank,0,owner,actions,0
              endif
            endif
            cycle
          endif
          if(mask_run)then
            call masks(me)%compact(partial_action,1)
            if(used>0)call deliver_action(rank,np,owner,partial_action(:used),panel(:used,1),exchange,bad)
            if(bad/=0)then
              status=bad
              return
            endif
            if(rank==owner)then
              call masks(me)%expand(panel(:used,1),action(:,i:i,1))
              if(fault==0)write(*,*)rank,0,owner,actions,0
            endif
            cycle
          endif
""" + single)
            prototype = (ROOT / 'tools/packed_action_tree_prototype.f90').read_text(encoding='utf-8')
            prototype += '\n' + (ROOT / 'tools/packed_action_mask_prototype.f90').read_text(encoding='utf-8')
            declarations, driver = Path(__file__).with_name('packed_action_loop.f90').read_text(
                encoding='utf-8').split('! mock procedures')
            mock = MOCK.replace(' use ieee_arithmetic', ' use packed_action_tree_prototype\n use packed_action_mask_prototype\n use iso_fortran_env,only:int8\n use ieee_arithmetic')
            declarations += ' logical,parameter :: pair_run=' + ('.true.' if pairs else '.false.') + '\n'
            declarations += ' logical,parameter :: mask_run=' + ('.true.' if cached else '.false.') + '\n'
            mock = mock.replace('contains', declarations + 'contains', 1)
            mock = mock.replace('if(me==root.and.any(panel(:,j)/=token))error stop 3',
                                '''if(me==root)then
    if(panel(1,j)/=token.or.any(panel(3:,j)/=token))error stop 3
    if(panel(2,j)/=merge((0d0,0d0),token,cancellation))error stop 3
   endif''').replace('panel(:,j)=token', 'panel(:,j)=token\n   if(cancellation)panel(2,j)=0')
            start = mock.index('  actions=actions+1')
            end = mock.index(' end subroutine', start)
            mock = prototype + '\n' + mock[:start] + """
  actions=actions+1
  if(c/=12.or.n/=5.or.(present(dest).neqv.(p==2)))error stop 51
  if(present(dest))then
   if(dest/=root)error stop 52
  endif
  partials(:,me,actions)=x
  if(me==0)roots(actions)=root
  if(roots(actions)/=root)error stop 53
  y=0
""" + mock[end:]
            build = src[src.index('  subroutine orbital_ace_build_core('):src.index('  subroutine orbital_ace_apply(')]
            self.assertEqual(build.count('call pack_action()'), 3)
            self.assertEqual(build.count('call zheev('), 1)
            build = build.replace('call zheev(', 'call mock_eigen(')
            build = build.replace('call orbital_check(nonzero,', 'call mock_nonzero(nonzero,')
            mock += build
        checker = ROOT / 'tools/check_forbidden_eigensolvers.py'
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                subprocess.run(args, cwd=tmp, check=True, timeout=60)

            Path(tmp, 'packed.f90').write_text(mock + grid + apply + layout + packed + reference + finite + driver, encoding='utf-8')
            run(sys.executable, '-B', checker, '--source-root', tmp)
            run('gfortran', '-cpp', '-DUSE_MPI', '-O2', '-fcheck=all', '-c', 'packed.f90')
            run(sys.executable, '-B', checker, '--object-tree', tmp)
            run('gfortran', 'packed.o', '-o', 'packed')
            if integrated:
                log = subprocess.check_output([str(Path(tmp, 'packed').resolve())], cwd=tmp, timeout=60, text=True)
                self.check_schedules(log, pairs)
            else:
                run(str(Path(tmp, 'packed').resolve()))

    def check_schedules(self, log, pairs):
        cases = []
        for line in log.splitlines():
            rank, *event = map(int, line.split())
            if rank == -1:
                peers, *counts = event
                self.assertEqual(len(counts), peers)
                traces = [[] for _ in counts]
                cases.append((counts, traces))
            else:
                traces[rank].append(tuple(event))
        self.assertEqual(len(cases), 6*3*2*2*3)
        fault_cases = 0
        for counts, traces in cases:
            owners = [r for r, n in enumerate(counts) for _ in range(n)]
            expected = {(r, i) for i, r in enumerate(owners, 1)}
            batches = sum((n+1)//2 for n in counts) if pairs else len(owners)
            for seed in range(4):
                published, matches, aborted = rendezvous(traces, seed)
                self.assertEqual(published, expected)
                self.assertEqual(matches, (len(counts)-1)*batches)
                self.assertFalse(aborted)
            if counts == [3]*4:
                # Rank 1 owns target 5. Fail either endpoint, including a
                # receive after the first pair has already accumulated.
                t0 = 4 if pairs else 5
                for endpoint in ((0, 1, t0, 1), (1, -1, t0, 1), (1, -1, t0, 2)):
                    for delay in range(4):
                        fault_cases += 1
                        published, _, aborted = rendezvous(traces, delay, endpoint)
                        self.assertEqual(aborted, set(range(4)))
                        self.assertTrue(all(t < t0 for _, t in published))
                        # A sender can reach target 5 before the owner commits 4.
                        if not pairs and endpoint[0] == 1:
                            self.assertIn((1, 4), published)
                        with self.assertRaisesRegex(ValueError, 'deadlock'):
                            rendezvous(traces, delay, endpoint, abort=False)

        self.assertEqual(fault_cases, 144)

    def test_paired_owner_schedules(self):
        from tools.model_ace_action import replay

        for counts in ([0, 3, 1, 0, 5], [3]*4, [2, 1], [0]*3, [3]):
            traces = [[] for _ in counts]
            parts = [[[complex(r, k)] for k in range(sum(counts))] for r in range(len(counts))]
            replay(parts, counts, 1, 'fixed_pairs', traces=traces)
            reused = [[] for _ in counts]
            replay(parts, counts, 1, 'reuse_pairs', traces=reused, bands=1)
            self.assertEqual(traces, reused)
            traces = reused
            expected = {(r, sum(counts[:r])+i+1) for r, n in enumerate(counts) for i in range(n)}
            batches = sum((n+1)//2 for n in counts)
            for seed in range(4):
                published, matches, aborted = rendezvous(traces, seed)
                self.assertEqual(published, expected)
                self.assertEqual(matches, batches*(len(counts)-1))
                self.assertFalse(aborted)
                if counts != [3]*4:
                    continue
                # The second owner receives targets 4 and 5 together.
                for endpoint in ((0, 1, 4, 1), (1, -1, 4, 1), (1, -1, 4, 2)):
                    published, _, aborted = rendezvous(traces, seed, endpoint)
                    self.assertEqual(aborted, set(range(4)))
                    self.assertTrue(all(t < 4 for _, t in published))
                    with self.assertRaisesRegex(ValueError, 'deadlock'):
                        rendezvous(traces, seed, endpoint, abort=False)

    def test_broken_schedules(self):
        send = (1, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, 'deadlock'):
            rendezvous([[send], [(1, 0, 1, 1)]], 0)
        for target, level in ((2, 1), (1, 2)):
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                rendezvous([[send], [(-1, 0, target, level)]], 0)


def rendezvous(traces, seed, fail=None, *, abort=True):
    """Replay blocking callbacks with exact peers, one shared tag and no buffering."""
    rng = random.Random(seed)
    ready, blocked, published = [], {}, set()
    positions = [0]*len(traces)
    matches = 0
    now = 0

    def schedule(rank):
        if positions[rank] < len(traces[rank]):
            delay = 0 if seed == 0 else rng.randrange(1, 20)
            if seed and rank == seed % len(traces):
                delay *= 100
            heappush(ready, (now+delay, rank))

    for rank in range(len(traces)):
        schedule(rank)
    while ready:
        now, rank = heappop(ready)
        direction, peer, target, level = traces[rank][positions[rank]]
        positions[rank] += 1
        if not direction:
            if (rank, target) in published:
                raise ValueError('duplicate publication')
            published.add((rank, target))
            schedule(rank)
            continue
        if (rank, direction, target, level) == fail:
            if not abort:
                continue
            # A local return cannot release blocked peers. Simulate a fatal
            # communicator abort, cancelling blocked and future callbacks.
            aborted = set(blocked) | {r for _, r in ready} | {rank}
            blocked.clear()
            ready.clear()
            return published, matches, aborted
        other = blocked.get(peer)
        if other is None or other[:2] != (-direction, rank):
            blocked[rank] = (direction, peer, target, level)
            continue
        # Target and level are diagnostic only, never used to select a match.
        if other[2:] != (target, level):
            raise ValueError('target or level mismatch')
        del blocked[peer]
        matches += 1
        schedule(peer)
        schedule(rank)
    if blocked:
        raise ValueError(f'deadlock at {blocked}')
    return published, matches, set()


MOCK = """
module mock
 use ieee_arithmetic
 implicit none
 logical,parameter::ace_checked_step=.false.
 type s_exx_ace
  integer::grid_rows=5,metric_order,metric_comm=13
  real(8)::dv=1d0
  logical::metric_distributed=.false.,packed=.false.
  real(8)::condition
  complex(8),allocatable::factors(:,:,:)
  integer,allocatable::offset(:),row(:),metric_rows(:),metric_cols(:)
  complex(8),allocatable::values(:),metric_factor(:,:)
 end type
 interface salmon_all_finite
  module procedure finite_real_1d,finite_real_2d,finite_real_3d
 end interface
 integer::sweep,who,slot,step_id
 complex(8),allocatable::parts(:,:,:),answers(:,:)
 integer::metric_calls,metric_words,space,space_calls,space_cols,orb_cols,actions
 logical::veto,reject
 integer::elements,broadcasts,delivered,me,p,nt(0:4),nf(0:4),gathers,root,layouts,cols,checks
 integer,parameter::MPI_IN_PLACE=-1,MPI_DOUBLE_COMPLEX=1,MPI_SUCCESS=0
 logical::fast,baseline
 complex(8)::token
contains
 logical function comm_hse_local(bad,stage)
  integer::bad
  character(*)::stage
  comm_hse_local=fast
 end function
 subroutine orbital_check(bad,r,o)
  integer::bad,r,o
  checks=checks+1
 end subroutine
 subroutine layout_bcast(count,o,owner)
  integer::count,o,owner,expected
  expected=merge(nf(owner),nt(owner),layouts==0)
  if(me==owner.and.count/=expected)error stop 1
  count=expected
 end subroutine
 subroutine comm_get_max(value,c)
  integer::value,c
  if(reject.and.layouts==1)value=value+1
 end subroutine
 subroutine layout_vote(bad,r,o)
  integer::bad,r,o
  if(layouts==1.and.veto)bad=max(1,bad)
  layouts=layouts+1
 end subroutine
 subroutine comm_get_groupinfo(o,rank,np)
  integer::o,rank,np
  rank=me;np=p
  if(o==11)np=space
  if(o==13)np=p*space
 end subroutine
 subroutine comm_bcast(panel,o,owner)
  complex(8)::panel(:,:)
  integer::o,owner,j,last
  if(o/=12.or.actions/=delivered.or.size(panel,1)/=5.or..not.is_contiguous(panel))error stop 2
  last=sum(nt(:owner))
  if(delivered<last-nt(owner).or.size(panel,2)/=min(merge(1,2,baseline),last-delivered))error stop 24
  root=owner;broadcasts=broadcasts+1
  do j=1,size(panel,2)
   delivered=delivered+1
   token=cmplx(0.1d0*delivered,-0.3d0*delivered,8)
   if(me==root.and.any(panel(:,j)/=token))error stop 3
   panel(:,j)=token
  enddo
 end subroutine
 subroutine next_overlap()
  cols=cols+1
  if(cols>delivered)error stop 25
  token=cmplx(0.1d0*cols,-0.3d0*cols,8)
 end subroutine
 subroutine MPI_Abort(c,i,e)
  integer::c,i,e
  error stop 14
 end subroutine
 subroutine MPI_Allgatherv(buf,n,t,x,counts,displs,u,c,ierr)
  integer::buf,n,t,counts(0:),displs(0:),u,c,ierr,r,j,w,l,idx
  complex(8)::x(:),value
  call next_overlap()
  if(baseline.or.buf/=MPI_IN_PLACE.or.n/=0.or.c/=12.or.orb_cols/=actions)error stop 15
  w=merge(delivered-cols+1,1,2*sum(nf(:p-1))<=5)
  if(size(counts)/=p.or.size(displs)/=p.or.any(counts/=w*nf(:p-1)))error stop 16
  if(size(x)/=sum(counts).or..not.is_contiguous(x))error stop 27
  elements=elements+size(x)
  orb_cols=orb_cols+w
  do r=0,p-1
   if(displs(r)/=w*sum(nf(:r-1)))error stop 17
   do j=sum(nf(:r-1))+1,sum(nf(:r))
    do l=1,w
     idx=(j-1)*w+l
     value=cmplx(0.1d0*(cols+l-1),-0.3d0*(cols+l-1),8)*(2**(j-1))
     if(me==r.and.x(idx)/=value)error stop 18
     x(idx)=value
     if(cols+l-1==2)x(idx)=(-0d0,-0d0)
    enddo
   enddo
  enddo
  gathers=gathers+1;cols=orb_cols;ierr=MPI_SUCCESS
 end subroutine
 subroutine comm_summation(x,y,n,c,dest)
  complex(8)::x(:),y(:)
  integer::n,c,j
  integer,optional::dest
  integer::nb,w,l,idx
  complex(8)::expected
  if(c==14)then
   step_id=step_id+1
   if(step_id>2.or.size(x)/=n.or.size(y)/=n)error stop 44
   if(sweep==step_id)parts(slot:slot+n-1,who,step_id)=x
   if(sweep==3)then
    if(any(transfer(x,[0_8])/=transfer(parts(slot:slot+n-1,who,step_id),[0_8])))error stop 45
   endif
   y=answers(slot:slot+n-1,step_id)
   if(n==size(answers,1))then
    y=parts(:,size(parts,2),step_id)
    do j=size(parts,2)-1,1,-1
     y=y+parts(:,j,step_id)
    enddo
   endif
   return
  endif
  nb=sum(nf(:p-1))
  if(c==13)then
   if(size(x)/=n.or.size(y)/=n.or.(n/=nb.and.n/=2*nb))error stop 36
   metric_calls=metric_calls+1
   metric_words=metric_words+n
   y=x+(0d0,0d0)
   return
  endif
  if(c==11)then
   space_calls=space_calls+1
   w=n/nb
   if(n/=nb*w.or.w<1.or.w>2.or.space_cols+w>orb_cols)error stop 31
   do l=1,w
    do j=1,nb
     idx=(j-1)*w+l
     expected=cmplx(0.1d0*(space_cols+l),-0.3d0*(space_cols+l),8)*(2**(j-1))
     if(space_cols+l==2)expected=0
     if(any(transfer(x(idx),[0_8])/=transfer(expected,[0_8])))error stop 20
     y(idx)=x(idx)
     if(space>1)y(idx)=x(idx)+x(idx)
    enddo
   enddo
   space_cols=space_cols+w
   return
  endif
  if(n==nb)then
   call next_overlap()
   orb_cols=orb_cols+1
   if(present(dest).or.c/=12)error stop 4
   do j=1,n
    y(j)=token*(2**(j-1))
    if(j>sum(nf(:me-1)).and.j<=sum(nf(:me)))then
     if(x(j)/=y(j))error stop 5
    else if(x(j)/=0)then
     error stop 19
    endif
    if(cols==2)y(j)=0
   enddo
   return
  endif
  actions=actions+1
  token=cmplx(0.1d0*actions,-0.3d0*actions,8)
  if(space>1)token=token+token
  if(c/=12.or.n/=5.or.any(x(2:)/=0))error stop 6
  if(actions==2)then
   if(any(x/=0))error stop 21
   y=0
   return
  endif
  y(1)=0
  do j=sum(nf(:me-1))+1,sum(nf(:me))
   y(1)=y(1)-token*(4**(j-1))
  enddo
  if(x(1)/=y(1))error stop 22
  if(present(dest).neqv.(p==2.and..not.baseline))error stop 7
  if(present(dest))then
   if(dest/=root)error stop 8
   if(me/=root)then
    y=ieee_value(0d0,ieee_quiet_nan)
    return
   endif
  endif
  ! Each rank contributes a distinct power-of-four multiple. Start
  ! the baseline at rank zero and the two-rank Reduce at its root.
  y=0
  if(present(dest))then
   y=x
   y(1)=y(1)-token*(4**(1-me))
  else
   do j=1,sum(nf(:p-1))
    y(1)=y(1)-token*(4**(j-1))
   enddo
  endif
 end subroutine
 subroutine zgemv(op,m,n,alpha,a,lda,x,inc,beta,y,incy)
  character(*)::op
  integer::m,n,lda,inc,incy
  complex(8)::alpha,a(:,:),x(:),beta,y(:)
  y=x
 end subroutine
"""

DRIVER = """
 subroutine check_tiles(peers,n)
  integer::peers,n,rows,columns,b,rank,i,j,l,stage,other
  type(s_exx_ace)::a
  complex(8)::x(2*n),pair(2*n),tmp(2*n),work(2*n),ref(2*n),rot(2*n)
  call metric_grid(peers,n,rows,columns,b)
  if(metric_pair_supported(peers,n).neqv.(peers==2.or.peers==4.or.n<=2))error stop 40
  if(.not.metric_pair_supported(peers,n))return
  a%metric_order=n;a%metric_comm=14
  allocate(parts(2*n,peers,2),answers(2*n,2))
  answers=0
  do i=1,2*n
   x(i)=cmplx(0.1d0*i,(-1d0)**i,8)
  enddo
  x(1)=(-0d0,-0d0)
  do sweep=1,3
   do rank=0,peers-1
    who=rank+1
    a%metric_rows=pack([(i,i=1,n)],[(mod((i-1)/b,rows)==rank/columns,i=1,n)])
    a%metric_cols=pack([(i,i=1,n)],[(mod((i-1)/b,columns)==mod(rank,columns),i=1,n)])
    allocate(a%metric_factor(size(a%metric_rows),size(a%metric_cols)))
    do j=1,size(a%metric_cols)
     do i=1,size(a%metric_rows)
      a%metric_factor(i,j)=cmplx(0.3d0*a%metric_rows(i),-0.2d0*a%metric_cols(j),8)
     enddo
    enddo
    do l=1,2*n,n
     slot=l;step_id=0
     call distributed_metric_apply(a,x(l:l+n-1),rot(l:l+n-1),ref(l:l+n-1),work(:n))
     if(step_id/=2)error stop 41
    enddo
    if(sweep==3)then
     slot=1;step_id=0;pair=x
     call distributed_metric_apply_pair(a,pair,tmp,work)
     if(step_id/=2.or.any(transfer(pair,[0_8])/=transfer(ref,[0_8])))error stop 42
     if(any(transfer(tmp,[0_8])/=transfer(rot,[0_8])))error stop 43
    endif
    deallocate(a%metric_factor)
   enddo
   if(sweep<=2)then
    stage=sweep
    answers(:,stage)=parts(:,1,stage)
    do other=2,peers
     answers(:,stage)=answers(:,stage)+parts(:,other,stage)
    enddo
   endif
  enddo
  deallocate(parts,answers)
 end subroutine
end module
program test
 use mock
 implicit none
 integer::i,m,d,s,pass,j,first
 type(s_exx_ace)::a
 complex(8),allocatable::t(:,:,:),ref(:,:,:),out(:,:,:)
 integer::nb,local
 do p=2,9
  do nb=1,11
   call check_tiles(p,nb)
  enddo
 enddo
 reject=.false.
 do space=1,3
 do p=1,5
  nf=1
  if(p==3)nf=[0,3,1,0,0]
  if(p==4)nf=[0,1,1,0,0]
  if(p==5)nf=[0,0,1,0,0]
  nb=sum(nf(:p-1))
  a%metric_order=nb
  allocate(a%metric_factor(nb,nb));a%metric_factor=0
  do j=1,nb
   a%metric_factor(j,j)=1
  enddo
  a%metric_rows=[(j,j=1,nb)];a%metric_cols=a%metric_rows
  do d=0,1
   a%metric_distributed=d==1
   do m=0,1
    fast=m==1
    do i=1,6
     veto=i==6
     if(p==4)nf=[0,1,1,0,0]
     if(p==4.and.i==5)nf=[0,2,0,0,0]
     nt=[2,1,0,2,1]
     if(i==2.and.p>1)nt(0)=0
     if(i==3)nt=[5,0,3,4,1]
     if(i==4)nt=0
     if(i==5)nt=[3,3,3,3,3]
     do me=0,p-1
      local=nf(me)
      a%offset=[(j,j=1,local+1)]
      a%row=[(1,j=1,local)]
      a%values=[(cmplx(2**(sum(nf(:me-1))+j-1),0,8),j=1,local)]
      allocate(t(5,nt(me),1),ref(5,nt(me),1),out(5,nt(me),1))
      first=sum(nt(:me-1))
      do j=1,nt(me)
       t(:,j,1)=cmplx(0.1d0*(first+j),-0.3d0*(first+j),8)
      enddo
      do pass=1,2
       metric_words=0;metric_calls=0
       space_cols=0;space_calls=0;orb_cols=0;actions=0
       elements=0;delivered=0;broadcasts=0
       baseline=pass==1;gathers=0;layouts=0;cols=0;checks=0
       if(baseline)then
        call original_apply(a,t,ref,11,12,s)
       else
        call packed_ace_apply(a,t,out,11,12,s)
       endif
       if(s/=0.or.cols/=sum(nt(:p-1)).or.actions/=cols.or.orb_cols/=cols.or.layouts/=2)error stop 9
       if(metric_words/=merge(2*nb*cols,0,d==1))error stop 37
       if(d==1)then
        if(.not.veto.and.p*space>1.and.nb<=2)then
         if(metric_calls/=2*broadcasts)error stop 38
        else
         if(metric_calls/=2*cols)error stop 39
        endif
       endif
       if(space==1.and..not.baseline)then
        if(space_calls/=0)error stop 32
       else
        if(space_cols/=cols)error stop 33
        if(space_calls/=merge(broadcasts,cols,space==2.and.2*nb<=5.and..not.veto))error stop 34
       endif
       if(delivered/=cols.or.broadcasts/=merge(cols,sum((nt(:p-1)+1)/2),baseline))error stop 26
       if(.not.baseline.and.p>1.and.p<=4*nb)then
        if(gathers/=merge(broadcasts,cols,2*nb<=5))error stop 23
        if(elements/=cols*nb)error stop 29
       else if(gathers/=0)then
        error stop 30
       endif
       if(fast.and.checks/=1.or..not.fast.and.checks<=1)error stop 10
      enddo
      if(any(transfer(out,[0_8])/=transfer(ref,[0_8])))error stop 11
      if(.not.salmon_all_finite(real(out)))error stop 12
      if(veto)then
       reject=.true.;layouts=0;broadcasts=0
       call packed_ace_apply(a,t,out,11,12,s)
       if(s==0.or.broadcasts/=0)error stop 35
       reject=.false.
      endif
      if(local>0)then
       a%row=0;cols=0;layouts=0;broadcasts=0
      call packed_ace_apply(a,t,out,11,12,s)
      if(s==0.or.cols/=0.or.broadcasts/=0)error stop 13
      endif
      deallocate(t,ref,out)
     enddo
    enddo
   enddo
  enddo
  deallocate(a%metric_factor)
 enddo
 enddo
end program
"""

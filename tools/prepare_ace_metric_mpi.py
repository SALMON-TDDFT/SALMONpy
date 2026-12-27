"""Emit solver-free distributed ACE panel comparisons for mpifort -cpp -DUSE_MPI."""
from pathlib import Path

xc = Path(__file__).resolve().parents[1]/'runtime/sources/solver/src/xc'
src = (xc/'exx_distributed_metric.f90').read_text(encoding='utf-8')
helpers = src[src.index('  pure integer function metric_panel_width'):src.index('  subroutine distributed_metric_build')]
build = src[src.index('      batch=metric_panel_width'):src.index('      allocate(z(nr,nc))')]
rotate = src[src.index('  subroutine distributed_metric_rotate'):src.index('  subroutine distributed_metric_apply(')]
print((xc/'exx_sparse_orbitals.f90').read_text(encoding='utf-8'))
print("""
module panels
 use exx_sparse_orbitals
 use mpi
 implicit none
 type s_exx_ace
  integer metric_order,metric_comm
  integer,allocatable::metric_rows(:),metric_cols(:)
  complex(8),allocatable::metric_factor(:,:)
 end type
 integer comm_o,comm,me,spatial,bcasts,words,sums,swaps,version
 integer(8) remote
 complex(8),allocatable::sentinel(:,:)
contains
 subroutine comm_get_groupinfo(c,r,p)
  integer,intent(in)::c
  integer,intent(out)::r,p
  integer e
  call MPI_Comm_rank(c,r,e)
  call MPI_Comm_size(c,p,e)
 end subroutine
 subroutine comm_bcast(panel,c,root)
  complex(8)::panel(:,:)
  integer c,root,e
  call MPI_Bcast(panel,size(panel),MPI_DOUBLE_COMPLEX,root,c,e)
  if(e/=MPI_SUCCESS)error stop 'broadcast'
  bcasts=bcasts+1
  words=words+size(panel)
 end subroutine
 subroutine comm_summation(x,y,n,c)
  integer n,c,e
  complex(8)::x(:),y(:)
  call MPI_Allreduce(x,y,n,MPI_DOUBLE_COMPLEX,MPI_SUM,c,e)
  if(e/=MPI_SUCCESS)error stop 'sum'
  sums=sums+1
 end subroutine
""")
# 1: one-column reference. 2: panel SUM. 3: production choice.
helpers = helpers.replace('if(peers==size(counts)', 'if(version==3.and.peers==size(counts)')
helpers = helpers.replace('        call MPI_Alltoallv', '''        swaps=swaps+1
        remote=remote+sum(map(:,1))-map(rank,1)
        call MPI_Alltoallv''')
# Capture the reference before a multiply can conceal a signed zero.
helpers = helpers.replace('      return\n    endif\n#ifdef USE_MPI', '''      if(version==1)sentinel(:,k+1)=total(:n)
      return
    endif
#ifdef USE_MPI''')
line = next(s for s in helpers.splitlines() if 'if(pass==3)total(pos)=' in s)
helpers = helpers.replace(line, line+'''
            if(pass==3.and.dst==rank)then
              if(any(transfer(total(pos),[0_8])/=transfer(sentinel(i+1,k+lane+1),[0_8])))error stop 'wire bits'
            endif''')
assert 'sentinel(:,k+1)' in helpers
print(helpers)
print("""
 subroutine build_columns(ace,u,w,counts,first,a,sparse_u)
  type(s_exx_ace)::ace
  type(s_sparse_orbitals),optional::sparse_u
  complex(8)::u(:,:),w(:,:),a(:,:)
  integer counts(0:),first
  integer rank_o,np_o,n,nr,nc,k,owner,col,i,j,batch,width,lane,stride,start,last,offset,np
  real(8),parameter::dv=0.125d0
  complex(8),allocatable::panel(:,:)
  complex(8),allocatable,target::partial(:),total(:)
  complex(8),pointer,contiguous::raw(:)
  integer,allocatable::map(:,:)
  n=sum(counts)
  nr=size(a,1)
  nc=size(a,2)
  rank_o=me
  np_o=size(counts)
  np=np_o*spatial
""")
loops = build + ' end subroutine\n' + rotate
assert loops.count('batch=metric_panel_width(size(w,1),counts)') == 2
print(loops.replace('batch=metric_panel_width(size(w,1),counts)',
                    'batch=metric_panel_width(size(w,1),counts)\n      if(version==1)batch=1'))
print("""
end module

program test
 use panels
 implicit none
 integer rank,np,err,r,p,c,counts(0:15),s
 call MPI_Init(err)
 call comm_get_groupinfo(MPI_COMM_WORLD,rank,np)
 if(np/=16)error stop 'requires 16 ranks'
 do s=0,2
  spatial=2**s
  p=np/spatial
  call MPI_Comm_split(MPI_COMM_WORLD,0,15-rank,comm,err)
  call MPI_Comm_rank(comm,r,err)
  call MPI_Comm_split(comm,r/p,r,comm_o,err)
  call MPI_Comm_rank(comm_o,me,err)
  do c=1,5
   select case(c)
   case(1)
    counts=8
   case(2)
    counts=[9,0,2,17,0,1,4,7,0,0,8,6,5,0,19,3]
   case(3)
    counts=0
    counts(p-1)=9
   case(4)
    counts=0
    counts(0:p-1:2)=1
   case(5)
    counts=0
    counts(1:p-1:2)=13
   end select
   call check(counts(:p-1))
  enddo
  call MPI_Comm_free(comm_o,err)
  call MPI_Comm_free(comm,err)
 enddo
 if(rank==0)print *,'PASS all panels'
 call MPI_Finalize(err)
contains
 subroutine check(owners)
  integer owners(0:),i,j,n,first,last,pr,pc,b,phase,g,expected,baseline
  type(s_exx_ace) ace
  type(s_sparse_orbitals) sparse
  complex(8),allocatable::u(:,:),w(:,:),a(:,:),ref(:,:)
  integer(8) moved
  n=sum(owners)
  first=1+sum(owners(:me-1))
  last=first+owners(me)-1
  g=7+r/p
  allocate(w(g,owners(me)),sentinel(n,n))
  do j=first,last
   do i=1,g
    w(i,j-first+1)=cmplx(i-0.25d0*j,j+0.1d0*i,8)
    if(mod(i+j,4)==0.or.j==1)w(i,j-first+1)=(-0d0,-0d0)
   enddo
  enddo
  u=conjg(w)
  call sparse_pack(sparse,u)
  ace%metric_order=n
  ace%metric_comm=comm
  call metric_grid(np,n,pr,pc,b)
  ace%metric_rows=pack([(i,i=1,n)],[(mod((i-1)/b,pr)==r/pc,i=1,n)])
  ace%metric_cols=pack([(i,i=1,n)],[(mod((i-1)/b,pc)==mod(r,pc),i=1,n)])
  allocate(ace%metric_factor(size(ace%metric_rows),size(ace%metric_cols)))
  do j=1,size(ace%metric_cols)
   do i=1,size(ace%metric_rows)
    ace%metric_factor(i,j)=cmplx(0.1d0*ace%metric_rows(i),-0.25d0*ace%metric_cols(j),8)
   enddo
  enddo
  if(size(ace%metric_factor)>0)ace%metric_factor(1,1)=(-0d0,-0d0)
  do phase=1,3
   if(phase==3)then
    allocate(a(g,owners(me)))
   else
    allocate(a(size(ace%metric_rows),size(ace%metric_cols)))
   endif
   do version=1,3
    bcasts=0
    words=0
    sums=0
    swaps=0
    remote=0
    a=0
    select case(phase)
    case(1)
     call build_columns(ace,u,w,owners,first,a)
    case(2)
     call build_columns(ace,u,w,owners,first,a,sparse)
    case(3)
     call distributed_metric_rotate(ace,w,comm_o,owners,first,a)
    end select
    if(words/=n*g)error stop 'broadcast volume'
    if(version==1)then
     if(bcasts/=n.or.sums/=n.or.swaps/=0)error stop 'reference'
     ref=a
    else
     if(any(transfer(ref,[0_8])/=transfer(a,[0_8])))error stop 'result bits'
     expected=sum((owners+7)/8)
     if(bcasts/=expected.or.sums+swaps/=merge(n,expected,spatial>1))error stop 'collective count'
     if(spatial>1.and.swaps/=0)error stop 'spatial order'
     if(version==2.and.swaps/=0)error stop 'forced SUM'
     if(version==3.and.spatial==1.and.(c==1.or.c==2.or.c==5).and.swaps==0)error stop 'missing direct'
    endif
   enddo
   call MPI_Reduce(remote,moved,1,MPI_INTEGER8,MPI_SUM,0,MPI_COMM_WORLD,err)
   if(rank==0)print *,spatial,c,phase,n,count(owners==0),bcasts,sums,swaps,moved*16
   deallocate(a,ref)
  enddo
  deallocate(sentinel)
  call sparse_clear(sparse)
 end subroutine
end program
""")

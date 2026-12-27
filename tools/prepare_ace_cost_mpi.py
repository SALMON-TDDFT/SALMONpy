"""Emit the solver-free 16-rank ACE boundary reconstruction benchmark."""
from pathlib import Path

root = Path(__file__).resolve().parent
xc = root.parent / 'runtime/sources/solver/src/xc'
src = (xc/'exx_distributed_metric.f90').read_text(encoding='utf-8')
prior = (root/'prepare_ace_boundary_mpi.py').read_text(encoding='utf-8')


def section(s, a, b):
    start = s.index(a)
    return s[start:s.index(b, start)]


print((xc/'exx_sparse_orbitals.f90').read_text(encoding='utf-8'))
print("""
module cost
 use mpi
 use exx_sparse_orbitals
 use ieee_arithmetic
 use iso_fortran_env, only:q=>real128
 implicit none
 type tile
  integer,allocatable::metric_rows(:),metric_cols(:)
 end type
 integer comm,comm_o,me,spatial,bcasts,sums,swaps,tests
contains
 subroutine comm_bcast(panel,c,root)
  complex(8) panel(:,:)
  integer c,root,e
  call MPI_Bcast(panel,size(panel),MPI_DOUBLE_COMPLEX,root,c,e)
  if(e/=0)error stop 'panel'
  bcasts=bcasts+1
 end subroutine
 subroutine comm_summation(x,y,n,c)
  integer n,c,e
  complex(8) x(:),y(:)
  call MPI_Allreduce(x,y,n,MPI_DOUBLE_COMPLEX,MPI_SUM,c,e)
  if(e/=0)error stop 'sum'
  sums=sums+1
 end subroutine
""")
print(section(src, '  pure integer function metric_panel_width', '  subroutine distributed_metric_build')
      .replace('        call MPI_Alltoallv', '        swaps=swaps+1\n        call MPI_Alltoallv'))
print("""
 subroutine rebuild(ace,u,w,counts,first,a,sparse_u)
  type(tile) ace
  type(s_sparse_orbitals),optional::sparse_u
  complex(8) u(:,:),w(:,:),a(:,:)
  integer counts(0:),first
  integer rank_o,np_o,n,nr,nc,k,owner,col,i,j,batch,width,lane,stride,start,last,offset,np
  real(8),parameter::dv=0.125d0
  complex(8),allocatable::panel(:,:)
  complex(8),allocatable,target::partial(:),total(:)
  complex(8),pointer,contiguous::raw(:)
  integer,allocatable::map(:,:)
  n=sum(counts);nr=size(a,1);nc=size(a,2)
  rank_o=me;np_o=size(counts);np=np_o*spatial
  a=0
""")
print(section(src, '      batch=metric_panel_width', '      allocate(z(nr,nc))'))
print(" end subroutine")
ldl = section(prior, ' logical function positive(', ' subroutine check(rank')
ldl = ldl.replace('a(16,16),b(16,16)', 'a(:,:)\n  complex(q),allocatable::b(:,:)')
ldl = ldl.replace('a(16,16)', 'a(:,:)').replace(',16', ',size(a,1)')
print(ldl.replace('  positive=.false.', '  tests=tests+1\n  positive=.false.'))
print("""
 subroutine bench(rank,n,g)
  integer rank,n,g
  type(tile) ace
  integer i,j,ix,iy,b,pr,pc,first,o,m,l,k,rep,e,peer,rounds,decision,owner
  integer,allocatable::counts(:)
  complex(8),allocatable::u(:,:),w(:,:),a(:,:),ref(:,:),other(:,:),recv(:,:,:)
  complex(q),allocatable::full(:,:)
  real(8) start,dt(6),mx(6),rho,off,diag
  real(q) exact
  real(q),parameter::cut=real(1d-12,q)
  o=16/spatial;m=g/spatial;l=n/4
  allocate(counts(0:o-1));counts=n/o
  first=me*counts(me)+1
  call metric_grid(16,n,pr,pc,b)
  ace%metric_rows=pack([(i,i=1,n)],[(mod((i-1)/b,4)==rank/4,i=1,n)])
  ace%metric_cols=pack([(i,i=1,n)],[(mod((i-1)/b,4)==mod(rank,4),i=1,n)])
  allocate(u(m,n/o),w(m,n/o),a(l,l),other(l,l),ref(l,l))
  ! Normalized coordinate basis. All grid entries traverse dense dot_product.
  rho=1.001d-12
  off=(rho-1)/n;diag=1+off
  exact=(real(diag,q)+(n-1)*real(off,q))/(real(diag,q)-real(off,q))
  u=0;w=0
  do j=1,n/o
   k=first+j-1
   if((k-1)/m==rank/o)u(mod(k-1,m)+1,j)=1
   do i=1,m
    ix=i+m*(rank/o)
    if(ix<=n)w(i,j)=-8*merge(diag,off,ix==k)*(0d0,1d0)**modulo(ix-k,4)
   enddo
  enddo
  peer=4*mod(rank,4)+rank/4
  bcasts=0;sums=0;swaps=0
  call rebuild(ace,u,w,counts,first,ref)
  do rep=1,3
   bcasts=0;sums=0;swaps=0;tests=0;rounds=0;decision=-1;dt=0
   call MPI_Barrier(comm,e)
   start=MPI_Wtime()
   call rebuild(ace,u,w,counts,first,a)
   dt(1)=MPI_Wtime()-start
   if(any(transfer(a,[0_8])/=transfer(ref,[0_8])))error stop 'rebuild bits'
   start=MPI_Wtime()
   call MPI_Sendrecv(a,l*l,MPI_DOUBLE_COMPLEX,peer,1,other,l*l,MPI_DOUBLE_COMPLEX,peer,1,comm,MPI_STATUS_IGNORE,e)
   if(e/=0)error stop 'transpose'
   a=.5d0*(a+conjg(transpose(other)))
   dt(2)=MPI_Wtime()-start
   if(any(a/=ref))error stop 'Hermitian input'
   allocate(recv(l,l,merge(16,1,rank==0)))
   start=MPI_Wtime()
   call MPI_Gather(a,l*l,MPI_DOUBLE_COMPLEX,recv,l*l,MPI_DOUBLE_COMPLEX,0,comm,e)
   if(e/=0)error stop 'gather'
   dt(3)=MPI_Wtime()-start
   start=MPI_Wtime()
   if(rank==0)then
    allocate(full(n,n))
    do owner=0,15
     do j=1,l
      iy=((j-1)/b*4+mod(owner,4))*b+mod(j-1,b)+1
      do i=1,l
       ix=((i-1)/b*4+owner/4)*b+mod(i-1,b)+1
       full(ix,iy)=cmplx(recv(i,j,owner+1),kind=q)
      enddo
     enddo
    enddo
    dt(4)=MPI_Wtime()-start
    deallocate(recv)
    if(g==4096.and.spatial==1.and.n<=256)then
     do j=1,n
      do i=1,n
       if(full(i,j)/=cmplx(merge(diag,off,i==j)*(0d0,1d0)**modulo(i-j,4),kind=q))error stop 'reassembly'
      enddo
     enddo
     start=MPI_Wtime()
     decision=shifted(full,cut,rounds)
     dt(5)=MPI_Wtime()-start
     if(decision/=merge(1,0,exact>cut))error stop 'boundary decision'
    endif
    deallocate(full)
   else
    deallocate(recv)
   endif
   start=MPI_Wtime()
   call MPI_Bcast(decision,1,MPI_INTEGER,0,comm,e)
   dt(6)=MPI_Wtime()-start
   if(rank==0)dt(6)=0
   if(g==4096.and.spatial==1.and.n<=256.and.decision/=merge(1,0,exact>cut))error stop 'vote'
   call MPI_Reduce(dt,mx,6,MPI_DOUBLE_PRECISION,MPI_MAX,0,comm,e)
   if(rank==0)print '(10(i7,1x),6(es15.7,1x))',n,g,spatial,rep,bcasts,sums,swaps,rounds,tests,decision,mx
  enddo
 end subroutine
end module
program benchmark
 use cost
 implicit none
 integer rank,p,np,e,k,s
 call MPI_Init(e)
 comm=MPI_COMM_WORLD
 call MPI_Comm_rank(comm,rank,e)
 call MPI_Comm_size(comm,np,e)
 if(np/=16)error stop 'requires 16 ranks'
 if(rank==0)print '(a)','n grid spatial rep bcast sum swap rounds tests decision rebuild sym gather convert quad bcast_wait'
 do s=0,2,2
  spatial=2**s;p=np/spatial
  call MPI_Comm_split(comm,rank/p,rank,comm_o,e)
  call MPI_Comm_rank(comm_o,me,e)
  do k=5,10
   call bench(rank,2**k,4096)
  enddo
  call bench(rank,256,16384)
  call MPI_Comm_free(comm_o,e)
 enddo
 call MPI_Finalize(e)
end program
""")

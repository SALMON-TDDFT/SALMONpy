"""Extract real8 halo code for a standalone 16-rank synthetic MPI test."""
from pathlib import Path
import sys
from test_eh_face_overlap import MOCK

COMM = """
module communication
 use mpi
 implicit none
 integer,parameter::comm_proc_null=MPI_PROC_NULL
contains
 subroutine comm_get_groupinfo(comm,rank,n)
  integer comm,rank,n,e
  call MPI_Comm_rank(comm,rank,e)
  call MPI_Comm_size(comm,n,e)
 end subroutine
 integer function comm_send_init(buffer,peer,tag,comm)
  real(8),contiguous,target::buffer(:,:,:,:)
  integer peer,tag,comm,e
  call MPI_Send_init(buffer,size(buffer),MPI_DOUBLE_PRECISION,peer,tag,comm,comm_send_init,e)
 end function
 integer function comm_recv_init(buffer,peer,tag,comm)
  real(8),contiguous,target::buffer(:,:,:,:)
  integer peer,tag,comm,e
  call MPI_Recv_init(buffer,size(buffer),MPI_DOUBLE_PRECISION,peer,tag,comm,comm_recv_init,e)
 end function
 subroutine comm_start_all(req)
  integer req(:),e
  call MPI_Startall(size(req),req,e)
 end subroutine
 subroutine comm_wait_all(req)
  integer req(:),e
  call MPI_Waitall(size(req),req,MPI_STATUSES_IGNORE,e)
 end subroutine
 subroutine comm_free_reqs(req)
  integer req(:),e,i
  do i=1,size(req)
   call MPI_Request_free(req(i),e)
  enddo
 end subroutine
end module
"""

DRIVER = """
program halos
 use communication
 use sendrecv_grid
 implicit none
 type(s_rgrid)::g
 type(s_sendrecv_grid)::one,two
 integer::rank,p,e,cart,d,link(2,3),mode,axis,i,j,k,t,trial,nx,ny,nz
 real(8),allocatable::a(:,:,:),b(:,:,:),x(:,:,:),y(:,:,:)
 real(8)::start,elapsed,slow
 call MPI_Init(e)
 call comm_get_groupinfo(MPI_COMM_WORLD,rank,p)
 if(p/=16)call MPI_Abort(MPI_COMM_WORLD,1,e)
 call MPI_Cart_create(MPI_COMM_WORLD,3,[4,2,2],[.true.,.true.,.true.],.false.,cart,e)
 do d=1,3
  call MPI_Cart_shift(cart,d-1,1,link(2,d),link(1,d),e)
 enddo
 do mode=1,2
  nx=merge(1,24,mode==1);ny=merge(2,20,mode==1);nz=merge(3,16,mode==1)
  g%ie=[nx,ny,nz];g%ie_array=g%ie+1
  allocate(a(0:nx+1,0:ny+1,0:nz+1),b(0:nx+1,0:ny+1,0:nz+1))
  allocate(x,y,mold=a)
  call init_sendrecv_grid(one,g,1,cart,link)
  call init_sendrecv_grid(two,g,1,cart,link)
  do axis=-3,3
   a=-1
   do k=1,nz
    do j=1,ny
     do i=1,nx
      a(i,j,k)=rank*1000000+i*10000+j*100+k
     enddo
    enddo
   enddo
   a(1,1,1)=-0d0
   b=-a;x=a;y=b
   call update_face_pair(one,g,x,y)
   if(axis==0)then
    call update_face_pair(one,g,a,b,two)
    if(any(transfer(b,[0_8])/=transfer(y,[0_8])))call MPI_Abort(cart,2,e)
   else
    call update_overlap_real8(one,g,a,srg_begin_real8,axis)
    call update_overlap_real8(one,g,a,srg_end_real8,axis)
    do d=1,3
     if(.not.(axis==d.or.(axis<0.and.axis/=-d)))call omit(d,0)
     if(.not.(axis>0.and.axis/=d))call omit(d,g%ie(d)+1)
    enddo
   endif
   if(any(transfer(a,[0_8])/=transfer(x,[0_8])))call MPI_Abort(cart,3,e)
  enddo
  do trial=1,8
   do j=0,1
    t=mod(trial+j,2)
    call MPI_Barrier(cart,e)
    start=MPI_Wtime()
    do k=1,100
     if(t==0)then
      call update_face_pair(one,g,a,b)
     else
      call update_face_pair(one,g,a,b,two)
     endif
    enddo
    elapsed=(MPI_Wtime()-start)*1d4
    call MPI_Reduce(elapsed,slow,1,MPI_DOUBLE_PRECISION,MPI_MAX,0,cart,e)
    if(rank==0)print *, 'us',mode,trial,t,slow
   enddo
  enddo
  call dealloc_cache(one);call dealloc_cache(two)
  deallocate(a,b,x,y)
 enddo
 call MPI_Comm_free(cart,e)
 if(rank==0)print *, 'PASS'
 call MPI_Finalize(e)
contains
 subroutine omit(dim,pos)
  integer::dim,pos
  select case(dim)
  case(1)
   x(pos,:,: )=-1
  case(2)
   x(:,pos,:)=-1
  case(3)
   x(:,:,pos)=-1
  end select
 end subroutine
end program
"""

if __name__ == '__main__':
    src = Path(__file__).resolve().parents[1] / 'runtime/sources/solver/src/common'
    types = (src / 'structures.f90').read_text(encoding='utf-8')
    types = types[types.index('  type s_pcomm_cache'):types.index('  end type s_sendrecv_grid')]
    grid = (src / 'sendrecv_grid.f90').read_text(encoding='utf-8').split('  subroutine update_overlap_complex8(')[0]
    grid = grid.replace('  module procedure update_overlap_complex8', '')
    with Path(sys.argv[1]).open('x', encoding='utf-8') as f:
        f.write((src / 'pack_unpack.f90').read_text(encoding='utf-8') + '\n'
                + MOCK[:MOCK.index('module communication')] + COMM + MOCK[MOCK.index('module structures'):]
                + types + '  end type s_sendrecv_grid\nend module\n' + grid + '\nend module\n' + DRIVER)

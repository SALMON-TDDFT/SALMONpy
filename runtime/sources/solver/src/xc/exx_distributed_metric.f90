#include "config.h"
! ACE metric tiles are unique over the combined spatial/orbital communicator.
! BLACS contexts live only during construction; ACE copies own plain arrays.
module exx_distributed_metric
  use communication, only: comm_hse_local
  use exx_sparse_orbitals, only: s_sparse_orbitals,sparse_dot
  use communication, only: comm_get_groupinfo,comm_summation,comm_bcast,comm_get_max
  use exx_ace, only: s_exx_ace,ace_checked_step,ace_spectrum_note
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: metric_pair_supported,distributed_metric_apply_pair
  public :: distributed_metric_available,distributed_metric_build,distributed_metric_rotate,distributed_metric_apply
contains
  logical function distributed_metric_available(comm) result(available)
    implicit none
    integer,intent(in) :: comm
    integer :: rank,np
    available=.false.
#ifdef USE_SCALAPACK
    call comm_get_groupinfo(comm,rank,np)
    available=np>1
#endif
  end function

  ! Orbital peers share the same spatial rows. Limit a complex(8) panel
  ! to 1 MiB or one column if that column alone is larger.
  pure integer function metric_panel_width(rows,counts) result(width)
    integer,intent(in)::rows,counts(:)
    width=max(1,min(8,maxval(counts),65536/max(1,rows)))
  end function

  ! One spatial rank gives a unique contributor per entry. Otherwise
  ! retain the original SUM length even when spatial panel widths differ.
  pure integer function metric_sum_width(batch,n,peers,orbital_peers) result(stride)
    integer,intent(in)::batch,n,peers,orbital_peers
    stride=1
    if(peers==orbital_peers.and.n<=65536/batch)stride=batch
  end function

  ! icomm_ro and icomm_o enumerate orbitals in the same order without
  ! spatial splits. BLACS uses row-major ranks and source (0,0).
  subroutine metric_buffers(counts,n,stride,peers,partial,total,raw,map)
    integer,intent(in)::counts(0:),n,stride,peers
    complex(8),allocatable,target,intent(out)::partial(:),total(:)
    complex(8),pointer,contiguous,intent(out)::raw(:)
    integer,allocatable,intent(out)::map(:,:)
    integer::rows,cols,block,cap
    allocate(total(n*stride))
#ifdef USE_MPI
    if(peers==size(counts).and.peers>1)then
      call metric_grid(peers,n,rows,cols,block)
      ! Bound both tile dimensions by whole blocks, even for a short tail.
      cap=stride*max(maxval(counts),((n-1)/(rows*block)+1)*block)
      if(int(n*stride-cap,8)*storage_size(total(1))>=4_8*peers*storage_size(0))then
        allocate(partial(cap),map(0:peers-1,4))
        raw=>total
        return
      endif
    endif
#endif
    allocate(partial(n*stride))
    raw=>partial
  end subroutine

  pure subroutine metric_grid(p,n,rows,cols,block)
    integer,intent(in)::p,n
    integer,intent(out)::rows,cols,block
    rows=int(sqrt(dble(p)))
    do while(mod(p,rows)/=0)
      rows=rows-1
    enddo
    cols=p/rows
    block=min(32,max(1,n/max(rows,cols)))
  end subroutine

  subroutine metric_deliver(counts,n,k,width,rank,comm,rotate,partial,total,map)
#ifdef USE_MPI
    use mpi,only:MPI_Alltoallv,MPI_DOUBLE_COMPLEX,MPI_SUCCESS,MPI_Abort
#endif
    integer,intent(in)::counts(0:),n,k,width,rank,comm
    logical,intent(in)::rotate
    complex(8),intent(inout),contiguous::partial(:),total(:)
    integer,allocatable,intent(inout)::map(:,:)
    integer::rows,cols,block,pass,lane,i,owner,tile,src,dst,pos,j,ierr,abort_err
    if(.not.allocated(map))then
      call comm_summation(partial(:n*width),total(:n*width),n*width,comm)
      return
    endif
#ifdef USE_MPI
    call metric_grid(size(counts),n,rows,cols,block)
    ! Derive both peer counts locally. Reuse counts as cursors while
    ! packing and unpacking in (global column, global index) order.
    map=0
    do pass=1,3
      do lane=0,width-1
        i=0
        do owner=0,size(counts)-1
          do j=1,counts(owner)
            if(rotate)then
              tile=mod((k+lane)/block,rows)*cols+mod(i/block,cols)
              src=tile;dst=owner
            else
              tile=mod(i/block,rows)*cols+mod((k+lane)/block,cols)
              src=owner;dst=tile
            endif
            pos=lane*n+i+1
            if(pass<=2.and.src==rank)then
              map(dst,1)=map(dst,1)+1
              if(pass==2)partial(map(dst,2)+map(dst,1))=total(pos)
            endif
            if(pass/=2.and.dst==rank)then
              map(src,3)=map(src,3)+1
              ! Match reduction against positive zero, including -0.
              if(pass==3)total(pos)=partial(map(src,4)+map(src,3))+(0d0,0d0)
            endif
            i=i+1
          enddo
        enddo
      enddo
      if(pass==1)then
        do j=1,size(counts)-1
          map(j,2)=map(j-1,2)+map(j-1,1)
          map(j,4)=map(j-1,4)+map(j-1,3)
        enddo
        map(:,1)=0
      else if(pass==2)then
        call MPI_Alltoallv(partial,map(:,1),map(:,2),MPI_DOUBLE_COMPLEX,total,map(:,3),map(:,4), &
                           MPI_DOUBLE_COMPLEX,comm,ierr)
        if(ierr/=MPI_SUCCESS)then
          write(0,*)'ACE metric Alltoallv failed',rank,k,rotate,ierr
          call MPI_Abort(comm,ierr,abort_err)
          error stop 'ACE metric Alltoallv failed'
        endif
        j=sum(map(:,3))
        partial(:j)=total(:j)
        map(:,3)=0
      endif
    enddo
#endif
  end subroutine

  subroutine distributed_metric_build(ace,u,w,dv,comm_o,comm,counts,first,nonzero,status,sparse_u)
    implicit none
    type(s_exx_ace),intent(inout) :: ace
    complex(8),intent(in) :: u(:,:),w(:,:)
    type(s_sparse_orbitals),intent(in),optional :: sparse_u
    real(8),intent(in) :: dv
    integer,intent(in) :: comm_o,comm,counts(0:),first,nonzero
    integer,intent(out) :: status
#ifdef USE_SCALAPACK
    integer :: context,nprow,npcol,myrow,mycol,block,desc(9),nr,nc,n,rank,np,rank_o,np_o
    integer :: i,j,k,owner,col,ir,jc,bad,lwork,lrwork,liwork,batch,width,lane,stride,start,last,offset
    integer,allocatable :: iwork(:)
    integer :: iquery(1)
    integer,external :: sys2blacs_handle,numroc
    complex(8),allocatable :: a(:,:),z(:,:),panel(:,:),work(:)
    complex(8),allocatable,target::partial(:),total(:)
    complex(8),pointer,contiguous::raw(:)
    integer,allocatable::map(:,:)
    complex(8) :: query(1)
    real(8),allocatable :: eigen(:),rwork(:)
    real(8) :: rquery(1),local_norm(2),global_norm(2)
    n=sum(counts);status=1
    call comm_get_groupinfo(comm,rank,np)
    call comm_get_groupinfo(comm_o,rank_o,np_o)
    call metric_grid(np,n,nprow,npcol,block)
    context=sys2blacs_handle(comm)
    call blacs_gridinit(context,'R',nprow,npcol)
    call blacs_gridinfo(context,nprow,npcol,myrow,mycol)
    nr=max(1,numroc(n,block,myrow,0,nprow));nc=max(1,numroc(n,block,mycol,0,npcol))
    call descinit(desc,n,n,block,block,0,0,context,nr,bad)
    bad=abs(bad);if(.not.comm_hse_local(bad,'metric descriptor'))call comm_get_max(bad,comm)
    if(bad/=0)then
      call blacs_gridexit(context)
      return
    endif
    allocate(ace%metric_rows(nr),ace%metric_cols(nc))
    ace%metric_rows=0;ace%metric_cols=0
    do i=1,n
      if(mod((i-1)/block,nprow)==myrow)then
        ir=((i-1)/(block*nprow))*block+mod(i-1,block)+1
        ace%metric_rows(ir)=i
      endif
      if(mod((i-1)/block,npcol)==mycol)then
        jc=((i-1)/(block*npcol))*block+mod(i-1,block)+1
        ace%metric_cols(jc)=i
      endif
    enddo
    allocate(a(nr,nc));a=0d0
    if(nonzero/=0)then
      batch=metric_panel_width(size(w,1),counts)
      stride=metric_sum_width(batch,n,np,np_o)
      allocate(panel(size(w,1),batch))
      call metric_buffers(counts,n,stride,np,partial,total,raw,map)
      k=0
      do owner=0,np_o-1
        do col=1,counts(owner),batch
          width=min(batch,counts(owner)-col+1)
          if(rank_o==owner)panel(:,:width)=w(:,col:col+width-1)
          call comm_bcast(panel(:,:width),comm_o,owner)
          do start=1,width,stride
            last=min(width,start+stride-1)
            raw=0d0
            do lane=start,last
              offset=(lane-start)*n
              do i=1,size(u,2)
                if(present(sparse_u))then
                  raw(offset+first+i-1)=-dv*sparse_dot(sparse_u,i,panel(:,lane))
                else
                  raw(offset+first+i-1)=-dv*dot_product(u(:,i),panel(:,lane))
                endif
              enddo
            enddo
            call metric_deliver(counts,n,k+start-1,last-start+1,rank_o,comm,.false.,partial,total,map)
            do lane=start,last
              offset=(lane-start)*n
              do j=1,nc
                if(ace%metric_cols(j)/=k+lane)cycle
                do i=1,nr
                  if(ace%metric_rows(i)>0)a(i,j)=total(offset+ace%metric_rows(i))
                enddo
              enddo
            enddo
          enddo
          k=k+width
        enddo
      enddo
      nullify(raw)
      if(allocated(map))deallocate(map)
      deallocate(panel,partial,total)
      allocate(z(nr,nc));z=0d0
      call pztranc(n,n,(1d0,0d0),a,1,1,desc,(0d0,0d0),z,1,1,desc)
      local_norm=[sum(abs(a)**2),sum(abs(a-z)**2)]
      call comm_summation(local_norm,global_norm,2,comm)
      bad=0
      if(.not.finite_matrix(a).or..not.finite_matrix(z))bad=1
      if(.not.ieee_is_finite(global_norm(1)).or..not.ieee_is_finite(global_norm(2)))bad=1
      if(global_norm(1)<=0d0.or.sqrt(global_norm(2))>1d-10*sqrt(global_norm(1)))bad=1
      if(.not.comm_hse_local(bad,'metric norm'))call comm_get_max(bad,comm)
      if(bad==0)then
        a=.5d0*(a+z)
        allocate(eigen(n))
        call pzheevd('V','U',n,a,1,1,desc,eigen,z,1,1,desc,query,-1,rquery,-1,iquery,-1,bad)
        bad=abs(bad);if(.not.comm_hse_local(bad,'metric workspace'))call comm_get_max(bad,comm)
        if(bad==0)then
          ! Keep distributed local workspaces; use validated Fugaku D&C driver.
          lwork=max(1,ceiling(real(query(1),8)))
          lrwork=max(ceiling(rquery(1)),2*(1+8*n+2*nr*nc))
          liwork=max(iquery(1),2+7*n+8*npcol)
          allocate(work(lwork),rwork(lrwork),iwork(liwork))
          call pzheevd('V','U',n,a,1,1,desc,eigen,z,1,1,desc,work,lwork,rwork,lrwork,iwork,liwork,bad)
          bad=abs(bad);if(.not.comm_hse_local(bad,'metric eigensolve'))call comm_get_max(bad,comm)
          if(bad==0)then
            do i=1,n
              if(.not.ieee_is_finite(eigen(i)))bad=1
            enddo
            if(ace_checked_step.and.rank==0)call ace_spectrum_note(eigen(1),eigen(n))
            if(eigen(n)<=0d0.or.eigen(1)<=1d-12*eigen(n))bad=1
            if(.not.finite_matrix(z))bad=1
            if(.not.comm_hse_local(bad,'metric spectrum'))call comm_get_max(bad,comm)
            if(bad==0)then
              ace%condition=eigen(n)/eigen(1)
              do j=1,nc
                if(ace%metric_cols(j)>0)z(:,j)=z(:,j)/sqrt(eigen(ace%metric_cols(j)))
              enddo
              call move_alloc(z,ace%metric_factor)
            endif
          endif
        endif
      endif
    else
      bad=0
      call move_alloc(a,ace%metric_factor)
    endif
    call blacs_gridexit(context)
    if(bad/=0)return
    ace%metric_distributed=.true.;ace%metric_comm=comm;ace%metric_order=n
    status=0
#else
    status=1
#endif
  end subroutine

  subroutine distributed_metric_rotate(ace,w,comm_o,counts,first,output)
    implicit none
    type(s_exx_ace),intent(in) :: ace
    complex(8),intent(in) :: w(:,:)
    integer,intent(in) :: comm_o,counts(0:),first
    complex(8),intent(out) :: output(:,:)
    complex(8),allocatable :: panel(:,:)
    complex(8),allocatable,target::partial(:),total(:)
    complex(8),pointer,contiguous::raw(:)
    integer,allocatable::map(:,:)
    integer :: rank,np,n,metric_np,metric_rank,owner,k,col,i,j,batch,width,lane,stride,start,last,offset
    call comm_get_groupinfo(comm_o,rank,np)
    batch=metric_panel_width(size(w,1),counts)
    n=ace%metric_order
    call comm_get_groupinfo(ace%metric_comm,metric_rank,metric_np)
    stride=metric_sum_width(batch,n,metric_np,np)
    allocate(panel(size(w,1),batch))
    call metric_buffers(counts,n,stride,metric_np,partial,total,raw,map)
    output=0d0;k=0
    do owner=0,np-1
      do col=1,counts(owner),batch
        width=min(batch,counts(owner)-col+1)
        if(rank==owner)panel(:,:width)=w(:,col:col+width-1)
        call comm_bcast(panel(:,:width),comm_o,owner)
        do start=1,width,stride
          last=min(width,start+stride-1)
          raw=0d0
          do lane=start,last
            offset=(lane-start)*n
            do i=1,size(ace%metric_rows)
              if(ace%metric_rows(i)/=k+lane)cycle
              do j=1,size(ace%metric_cols)
                if(ace%metric_cols(j)>0)raw(offset+ace%metric_cols(j))=ace%metric_factor(i,j)
              enddo
            enddo
          enddo
          call metric_deliver(counts,n,k+start-1,last-start+1,rank,ace%metric_comm,.true.,partial,total,map)
          do lane=start,last
            offset=(lane-start)*n
            do j=1,size(output,2)
              output(:,j)=output(:,j)+panel(:,lane)*total(offset+first+j-1)
            enddo
          enddo
        enddo
        k=k+width
      enddo
    enddo
  end subroutine

  subroutine distributed_metric_apply(ace,input,rotated,output,scratch)
    ! Preserve A (A^H input), including its cancellation behavior near rank loss.
    implicit none
    type(s_exx_ace),intent(in) :: ace
    complex(8),intent(in) :: input(:)
    complex(8),intent(out) :: rotated(:),output(:),scratch(:)
    integer :: n
    n=ace%metric_order;scratch=0d0
    call metric_adjoint_column(ace,input,scratch)
    call comm_summation(scratch,rotated,n,ace%metric_comm)
    scratch=0d0
    call metric_forward_column(ace,rotated,scratch)
    call comm_summation(scratch,output,n,ace%metric_comm)
  end subroutine

  pure logical function metric_pair_supported(peers,n) result(ok)
    integer,intent(in)::peers,n
    integer::rows,cols,block,blocks
    call metric_grid(peers,n,rows,cols,block)
    ! A^H reduces across process rows, A across process columns.
    blocks=1+(n-1)/block
    ok=peers>1.and.min(rows,blocks)<=2.and.min(cols,blocks)<=2
  end function

  subroutine distributed_metric_apply_pair(ace,values,rotated,scratch)
    ! Preserve A (A^H input), including its cancellation behavior near rank loss.
    implicit none
    type(s_exx_ace),intent(in) :: ace
    complex(8),intent(inout) :: values(:)
    complex(8),intent(out) :: rotated(:),scratch(:)
    integer :: n,lane,base
    n=ace%metric_order;scratch=0d0
    do lane=1,2
      base=(lane-1)*n
      call metric_adjoint_column(ace,values(base+1:base+n),scratch(base+1:base+n))
    enddo
    call comm_summation(scratch,rotated,2*n,ace%metric_comm)
    scratch=0d0
    do lane=1,2
      base=(lane-1)*n
      call metric_forward_column(ace,rotated(base+1:base+n),scratch(base+1:base+n))
    enddo
    call comm_summation(scratch,values,2*n,ace%metric_comm)
  end subroutine

  ! Keep the same column kernels and indexing for single and paired targets.
  subroutine metric_adjoint_column(ace,input,scratch)
    type(s_exx_ace),intent(in)::ace
    complex(8),intent(in)::input(:)
    complex(8),intent(inout)::scratch(:)
    integer::i,j,ir,jc
    do j=1,size(ace%metric_cols)
      jc=ace%metric_cols(j)
      if(jc==0)cycle
      do i=1,size(ace%metric_rows)
        ir=ace%metric_rows(i)
        if(ir>0)scratch(jc)=scratch(jc)+conjg(ace%metric_factor(i,j))*input(ir)
      enddo
    enddo
  end subroutine

  subroutine metric_forward_column(ace,rotated,scratch)
    type(s_exx_ace),intent(in)::ace
    complex(8),intent(in)::rotated(:)
    complex(8),intent(inout)::scratch(:)
    integer::i,j,ir,jc
    do j=1,size(ace%metric_cols)
      jc=ace%metric_cols(j)
      if(jc==0)cycle
      do i=1,size(ace%metric_rows)
        ir=ace%metric_rows(i)
        if(ir>0)scratch(ir)=scratch(ir)+ace%metric_factor(i,j)*rotated(jc)
      enddo
    enddo
  end subroutine

  logical function finite_matrix(values) result(finite)
    implicit none
    complex(8),intent(in) :: values(:,:)
    real(8) :: component
    integer :: i,j
    finite=.false.
    do j=1,size(values,2)
      do i=1,size(values,1)
        component=real(values(i,j),8)
        if(.not.ieee_is_finite(component))return
        component=aimag(values(i,j))
        if(.not.ieee_is_finite(component))return
      enddo
    enddo
    finite=.true.
  end function
end module

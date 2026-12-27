! Bounded redistribution from SALMON contiguous orbital owners to block-cyclic waves.
module ptcn_native_matrix
  use communication, only: comm_hse_local
 use mpi
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use ptcn_distributed_matrix
 implicit none
 private
 public::ptcn_owner_matrix,ptcn_owner_create,ptcn_owner_destroy,ptcn_owner_project,ptcn_owner_lowdin,ptcn_owner_gram
 type redistribution_work
  complex(8),allocatable::xbuf(:),wbuf(:)
  integer,allocatable::pos(:)
 end type
 type ptcn_owner_matrix
  type(ptcn_matrix_grid)::grid
  logical::direct=.false.,same_layout=.false.,packed=.false.
  integer::comm=MPI_COMM_NULL,context=-1,desc(9)=0,np=0,rank=0,first=0,last=-1,ng=0,n=0,cyclic=0
  integer,allocatable::starts(:),ends(:),sc(:),sd(:),rc(:),rd(:)
 end type
contains
 subroutine agree(p,err)
  type(ptcn_owner_matrix),intent(in)::p
  integer,intent(inout)::err
  integer::e,s
  if(comm_hse_local(err,'ptcn_native_matrix'))return
  call MPI_Allreduce(err,e,1,MPI_INTEGER,MPI_MAX,p%comm,s);err=e
 end subroutine
 subroutine ptcn_owner_create(p,ng,n,first,last,comm,err)
  type(ptcn_owner_matrix),intent(out)::p
  integer,intent(in)::ng,n,first,last,comm
  integer,intent(out)::err
  integer::s,r,j,width,expected
  integer,external::sys2blacs_handle,numroc
  p%comm=comm;p%ng=ng;p%n=n;p%first=first;p%last=last
  call MPI_Comm_size(comm,p%np,s);call MPI_Comm_rank(comm,p%rank,s)
  call ptcn_grid_create(p%grid,ng,n,min(32,max(1,n/max(1,p%np))),comm,err);if(err/=0)return
  allocate(p%starts(0:p%np-1),p%ends(0:p%np-1),p%sc(0:p%np-1),p%sd(0:p%np-1), &
    p%rc(0:p%np-1),p%rd(0:p%np-1),stat=s);err=abs(s);call agree(p,err);if(err/=0)return
  call MPI_Allgather(first,1,MPI_INTEGER,p%starts,1,MPI_INTEGER,comm,s)
  call MPI_Allgather(last,1,MPI_INTEGER,p%ends,1,MPI_INTEGER,comm,s)
  expected=1
  do r=0,p%np-1
   if(p%starts(r)/=expected.or.p%ends(r)<p%starts(r)-1)err=1
   expected=p%ends(r)+1
  enddo
  if(expected/=n+1)err=1
  if(int(ng,8)*int(max(0,last-first+1),8)>huge(1))err=1
  if(int(ng,8)*int((n+p%np-1)/p%np,8)>huge(1))err=1
  call agree(p,err);if(err/=0)return
  ! The gathered intervals are identical on all ranks. A single pass of
  ! column blocks across a 1 x np grid permits a short tail and empty suffix.
  width=p%ends(0)
  p%direct=width>0
  do r=0,p%np-1
   if(p%ends(r)-p%starts(r)+1/=min(width,n-p%starts(r)+1))p%direct=.false.
  enddo
  ! BLACS uses row-major rank order and zero source coordinates. Every
  ! native column must stay on one rank, and no column block may wrap.
  ! A single rank also owns all blocks when the block size is capped.
  p%same_layout=p%direct.and.(p%np==1.or. &
    ((p%grid%nprow==1.or.ng<=p%grid%block).and.width==p%grid%block))
  if(p%same_layout)return
  ! Rank zero owns the largest block-cyclic rectangle. Use the same
  ! count guard everywhere, retaining the old route for oversized grids.
  if(.not.p%direct)then
   associate(b=>p%grid%block,nr=>p%grid%nprow,nc=>p%grid%npcol,col=>p%grid%mycol)
    p%packed=int(numroc(ng,b,0,0,nr),8)*numroc(n,b,0,0,nc)<=huge(1)
    if(p%packed)then
     do r=0,p%np-1
      j=mod(r,nc)
      p%sc(r)=numroc(ng,b,r/nc,0,nr)*(numroc(last,b,j,0,nc)-numroc(first-1,b,j,0,nc))
      p%rc(r)=p%grid%wnr*(numroc(p%ends(r),b,col,0,nc)-numroc(p%starts(r)-1,b,col,0,nc))
     enddo
     call displacements(p)
     return
    endif
   end associate
  endif
  p%context=sys2blacs_handle(comm);call blacs_gridinit(p%context,'R',1,p%np)
  if(p%direct)then
   call descinit(p%desc,ng,n,1,width,0,0,p%context,ng,s);err=abs(s)
   call agree(p,err)
   return
  endif
  p%cyclic=numroc(n,1,p%rank,0,p%np)
  call descinit(p%desc,ng,n,1,1,0,0,p%context,ng,s);err=abs(s)
  p%sc=0;p%rc=0
  do j=first,last
   r=mod(j-1,p%np);p%sc(r)=p%sc(r)+ng
  enddo
  do r=0,p%np-1;do j=p%starts(r),p%ends(r)
   if(mod(j-1,p%np)==p%rank)p%rc(r)=p%rc(r)+ng
  enddo;enddo
  call displacements(p)
  call agree(p,err)
 end subroutine
 subroutine displacements(p)
  type(ptcn_owner_matrix),intent(inout)::p
  integer::r
  p%sd(0)=0;p%rd(0)=0
  do r=1,p%np-1
   p%sd(r)=p%sd(r-1)+p%sc(r-1);p%rd(r)=p%rd(r-1)+p%rc(r-1)
  enddo
 end subroutine
 subroutine ptcn_owner_destroy(p)
  type(ptcn_owner_matrix),intent(inout)::p
  if(p%context>=0)call blacs_gridexit(p%context)
  call ptcn_grid_destroy(p%grid)
  p%context=-1
  if(allocated(p%starts))deallocate(p%starts,p%ends,p%sc,p%sd,p%rc,p%rd)
 end subroutine
 subroutine check_layout(p,local_shape,grid_shape,err)
  type(ptcn_owner_matrix),intent(in)::p
  integer,intent(in)::local_shape(2),grid_shape(2)
  integer,intent(out)::err
  err=0
  if(any(local_shape/=[p%ng,p%last-p%first+1]))err=1
  if(p%same_layout.or.p%packed)then
   if(any(grid_shape/=[p%grid%wr,p%grid%wc]))err=1
  endif
  if(.not.p%same_layout)return
  ! A padded BLACS array can own zero rows even when it owns columns.
  if(local_shape(2)==0)then
   if(p%grid%wnc>0.and.p%grid%wnr>0)err=1
  else
   if(any(local_shape/=[p%grid%wnr,p%grid%wnc]))err=1
  endif
 end subroutine
 ! One packet per peer, ordered by global column then global row.
 ! Source intervals are consecutive in rank order, so concatenating
 ! packets yields the local BLACS columns without a permutation.
 subroutine exchange_blocks(p,err,work,xin,win,xout,wout)
  type(ptcn_owner_matrix),intent(in)::p
  integer,intent(out)::err
  complex(8),optional,intent(in)::xin(:,:),win(:,:)
  complex(8),optional,intent(out)::xout(:,:),wout(:,:)
  type(redistribution_work),intent(inout)::work
  integer::s,i,j,r,col,lenrow,k,m
  ! A workspace belongs to one fixed plan. Keep the checked vote on reuse.
  s=0
  if(.not.allocated(work%xbuf))then
   allocate(work%xbuf(max(1,sum(p%sc))),work%wbuf(max(1,sum(p%rc))),work%pos(0:p%np-1),stat=s)
  endif
  err=abs(s);call agree(p,err);if(err/=0)return
  associate(xbuf=>work%xbuf,wbuf=>work%wbuf,pos=>work%pos)
  m=p%grid%wnr
  if(present(win))then
   do j=1,p%grid%wnc
    wbuf((j-1)*m+1:j*m)=win(:m,j)
   enddo
   call MPI_Alltoallv(wbuf,p%rc,p%rd,MPI_DOUBLE_COMPLEX,xbuf,p%sc,p%sd,MPI_DOUBLE_COMPLEX,p%comm,s)
  endif
  pos=p%sd
  associate(b=>p%grid%block,nc=>p%grid%npcol)
   do j=1,p%last-p%first+1
    col=mod((p%first+j-2)/b,nc)
    do i=1,p%ng,b
     r=mod((i-1)/b,p%grid%nprow)*nc+col
     lenrow=min(b,p%ng-i+1)
     k=pos(r)
     if(present(xin))then
      xbuf(k+1:k+lenrow)=xin(i:i+lenrow-1,j)
     else
      xout(i:i+lenrow-1,j)=xbuf(k+1:k+lenrow)
     endif
     pos(r)=k+lenrow
    enddo
   enddo
  end associate
  if(present(wout))then
   call MPI_Alltoallv(xbuf,p%sc,p%sd,MPI_DOUBLE_COMPLEX,wbuf,p%rc,p%rd,MPI_DOUBLE_COMPLEX,p%comm,s)
   if(m==0.or.p%grid%wnc==0)wout=0
   do j=1,p%grid%wnc
    wout(:m,j)=wbuf((j-1)*m+1:j*m)
   enddo
  endif
  end associate
 end subroutine
 subroutine to_grid(p,native,w,err,shared)
  type(redistribution_work),optional,intent(inout)::shared
  type(redistribution_work)::local
  type(ptcn_owner_matrix),intent(in)::p
  complex(8),intent(in)::native(:,:)
  complex(8),intent(out)::w(:,:)
  integer,intent(out)::err
  complex(8),allocatable::send(:),recv(:),cyc(:,:)
  logical::stage
  integer::r,j,k,pos,s,i
  call check_layout(p,shape(native),shape(w),err)
  do j=1,size(native,2);do i=1,size(native,1)
   if(.not.ieee_is_finite(real(native(i,j),8)).or..not.ieee_is_finite(aimag(native(i,j))))err=1
  enddo;enddo
  call agree(p,err);if(err/=0)return
  if(p%same_layout)then
   if(size(native,2)==0)then
    w=0
   else
    w=native
   endif
   return
  endif
  if(p%direct)then
   ! Empty owners still participate with a full leading dimension.
   ! Bound noncontiguous copies explicitly so allocation failures agree.
   stage=size(native,2)==0.or..not.is_contiguous(native)
   s=0
   if(stage)allocate(cyc(p%ng,max(1,size(native,2))),stat=s)
   err=abs(s);call agree(p,err);if(err/=0)return
   w=0
   if(stage)then
    cyc=0
    if(size(native,2)>0)cyc(:,:)=native
    call pzgemr2d(p%ng,p%n,cyc,1,1,p%desc,w,1,1,p%grid%dw,p%grid%context)
   else
    call pzgemr2d(p%ng,p%n,native,1,1,p%desc,w,1,1,p%grid%dw,p%grid%context)
   endif
   return
  endif
  if(p%packed)then
   if(present(shared))then
    call exchange_blocks(p,err,shared,xin=native,wout=w)
   else
    call exchange_blocks(p,err,local,xin=native,wout=w)
   endif
   return
  endif
  allocate(send(max(1,sum(p%sc))),recv(max(1,sum(p%rc))),cyc(p%ng,max(1,p%cyclic)),stat=s)
  err=abs(s);call agree(p,err);if(err/=0)return
  do r=0,p%np-1
   pos=p%sd(r)
   do j=p%first,p%last
    if(mod(j-1,p%np)/=r)cycle
    send(pos+1:pos+p%ng)=native(:,j-p%first+1);pos=pos+p%ng
   enddo
  enddo
  call MPI_Alltoallv(send,p%sc,p%sd,MPI_DOUBLE_COMPLEX,recv,p%rc,p%rd,MPI_DOUBLE_COMPLEX,p%comm,s)
  cyc=0
  do r=0,p%np-1
   pos=p%rd(r)
   do j=p%starts(r),p%ends(r)
    if(mod(j-1,p%np)/=p%rank)cycle
    k=(j-1)/p%np+1;cyc(:,k)=recv(pos+1:pos+p%ng);pos=pos+p%ng
   enddo
  enddo
  w=0
  call pzgemr2d(p%ng,p%n,cyc,1,1,p%desc,w,1,1,p%grid%dw,p%grid%context)
 end subroutine
 subroutine from_grid(p,w,native,err)
  type(redistribution_work)::local
  type(ptcn_owner_matrix),intent(in)::p
  complex(8),intent(in)::w(:,:)
  complex(8),intent(out)::native(:,:)
  integer,intent(out)::err
  complex(8),allocatable::send(:),recv(:),cyc(:,:)
  logical::stage
  integer::r,j,k,pos,s
  call check_layout(p,shape(native),shape(w),err)
  call agree(p,err);if(err/=0)return
  if(p%same_layout)then
   if(size(native,2)>0)native=w
   return
  endif
  if(p%direct)then
   stage=size(native,2)==0.or..not.is_contiguous(native)
   s=0
   if(stage)allocate(cyc(p%ng,max(1,size(native,2))),stat=s)
   err=abs(s);call agree(p,err);if(err/=0)return
   if(stage)then
    call pzgemr2d(p%ng,p%n,w,1,1,p%grid%dw,cyc,1,1,p%desc,p%grid%context)
    if(size(native,2)>0)native=cyc
   else
    call pzgemr2d(p%ng,p%n,w,1,1,p%grid%dw,native,1,1,p%desc,p%grid%context)
   endif
   return
  endif
  if(p%packed)then
   call exchange_blocks(p,err,local,win=w,xout=native)
   return
  endif
  allocate(send(max(1,sum(p%rc))),recv(max(1,sum(p%sc))),cyc(p%ng,max(1,p%cyclic)),stat=s)
  err=abs(s);call agree(p,err);if(err/=0)return
  cyc=0
  call pzgemr2d(p%ng,p%n,w,1,1,p%grid%dw,cyc,1,1,p%desc,p%grid%context)
  do r=0,p%np-1
   pos=p%rd(r)
   do j=p%starts(r),p%ends(r)
    if(mod(j-1,p%np)/=p%rank)cycle
    k=(j-1)/p%np+1;send(pos+1:pos+p%ng)=cyc(:,k);pos=pos+p%ng
   enddo
  enddo
  call MPI_Alltoallv(send,p%rc,p%rd,MPI_DOUBLE_COMPLEX,recv,p%sc,p%sd,MPI_DOUBLE_COMPLEX,p%comm,s)
  do r=0,p%np-1
   pos=p%sd(r)
   do j=p%first,p%last
    if(mod(j-1,p%np)/=r)cycle
    native(:,j-p%first+1)=recv(pos+1:pos+p%ng);pos=pos+p%ng
   enddo
  enddo
 end subroutine
 subroutine ptcn_owner_project(p,u,hu,dv,nocc,r,err,occupations)
  type(ptcn_owner_matrix),intent(in)::p
  complex(8),intent(in)::u(:,:),hu(:,:)
  complex(8),intent(out)::r(:,:)
  real(8),intent(in)::dv
  integer,intent(in)::nocc
  integer,intent(out)::err
  complex(8),allocatable::a(:,:),b(:,:),c(:,:)
  real(8),intent(in),optional::occupations(:)
  integer::s
  allocate(a(p%grid%wr,p%grid%wc),b(p%grid%wr,p%grid%wc),c(p%grid%wr,p%grid%wc),stat=s)
  err=abs(s);call agree(p,err);if(err/=0)return
  ! Release the shared buffers before projection allocates its own scratch.
  block
   type(redistribution_work)::work
   call to_grid(p,u,a,err,work);if(err/=0)return
   call to_grid(p,hu,b,err,work);if(err/=0)return
  end block
  call ptcn_project(p%grid,a,b,dv,nocc,c,err,occupations);if(err/=0)return
  call from_grid(p,c,r,err)
 end subroutine
 subroutine ptcn_owner_lowdin(p,x,dv,orth,err)
  type(ptcn_owner_matrix),intent(in)::p
  complex(8),intent(inout)::x(:,:)
  real(8),intent(in)::dv
  real(8),intent(out)::orth
  integer,intent(out)::err
  complex(8),allocatable::a(:,:)
  integer::s
  allocate(a(p%grid%wr,p%grid%wc),stat=s);err=abs(s);call agree(p,err);if(err/=0)return
  call to_grid(p,x,a,err);if(err/=0)return
  call ptcn_lowdin(p%grid,a,dv,orth,err);if(err/=0)return
  call from_grid(p,a,x,err)
 end subroutine
 subroutine ptcn_owner_gram(p,x,dv,orth,err)
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  type(ptcn_owner_matrix),intent(in)::p
  complex(8),intent(in)::x(:,:)
  real(8),intent(in)::dv
  real(8),intent(out)::orth
  integer,intent(out)::err
  complex(8),allocatable::a(:,:),m(:,:)
  integer::s,i,j,gi,gj
  real(8)::local,lo,hi
  allocate(a(p%grid%wr,p%grid%wc),m(p%grid%mr,p%grid%mc),stat=s)
  err=abs(s);call agree(p,err);if(err/=0)return
  if(.not.ieee_is_finite(dv).or.dv<=0)err=1
  call agree(p,err);if(err/=0)return
  call MPI_Allreduce(dv,lo,1,MPI_DOUBLE_PRECISION,MPI_MIN,p%comm,s)
  call MPI_Allreduce(dv,hi,1,MPI_DOUBLE_PRECISION,MPI_MAX,p%comm,s)
  if(lo/=hi)err=1
  call agree(p,err);if(err/=0)return
  call to_grid(p,x,a,err);if(err/=0)return
  m=0
  call pzgemm('C','N',p%n,p%n,p%ng,cmplx(dv,0d0,8),a,1,1,p%grid%dw,a,1,1,p%grid%dw, &
    (0d0,0d0),m,1,1,p%grid%dm)
  local=0
  do j=1,p%grid%mnc;gj=ptcn_global(j,p%grid%block,p%grid%mycol,p%grid%npcol)
  do i=1,p%grid%mnr;gi=ptcn_global(i,p%grid%block,p%grid%myrow,p%grid%nprow)
   if(gi==gj)m(i,j)=m(i,j)-1
   if(.not.ieee_is_finite(real(m(i,j),8)).or..not.ieee_is_finite(aimag(m(i,j))))err=1
   local=max(local,abs(m(i,j)))
  enddo;enddo
  call agree(p,err);if(err/=0)return
  call MPI_Allreduce(local,orth,1,MPI_DOUBLE_PRECISION,MPI_MAX,p%comm,s)
 end subroutine
end module

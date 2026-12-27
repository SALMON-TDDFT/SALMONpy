! Synthetic periodic tensor halo benchmark only. Append to the generated sweep.
module native_halo_probe
 use mpi
 use iso_c_binding
 use synthetic, only: sweep
 implicit none
 type piece
  integer :: c,lo(3),hi(3),delta(3),offset
 end type
 type lane
  integer :: peer(2),tag,offset,n,count
  type(piece) :: parts(4)
 end type
 type(lane),save :: lanes(2,3)
 logical,save :: local(3)
 integer,save :: batch(3),cart
 real(c_double),allocatable,asynchronous,save :: tx(:),rx(:)
contains
 subroutine plan(comm,n,mask,grid) bind(c)
  integer(c_int),value :: comm,mask
  integer(c_int) :: n(3),grid(3)
  integer :: d,b,s,g,minus,plus,ierr,pos,capacity
  logical :: linked(3)
  cart=comm
  local=grid==1
  batch=[1,2,3]
  if(mask==3)batch=[1,2,2]
  if(mask==6)batch=[1,1,2]
  if(mask==5.and.minval(grid(2:3))>1)batch=[1,2,1]
  capacity=0
  lanes%count=0
  do g=1,3
   pos=1
   do d=1,3
    if(batch(d)/=g)cycle
    linked=.false.
    do b=1,3
     if(b/=d)linked(b)=btest(mask,d+b-3)
    enddo
    if(.not.any(linked))cycle
    call MPI_Cart_shift(cart,d-1,1,minus,plus,ierr)
    call guard(ierr)
    do s=1,2
     associate(l=>lanes(s,d))
      l%peer=merge([minus,plus],[plus,minus],s==1)
      l%tag=2*(d-1)+s-1
      l%offset=pos
      if(s==1)call add(d,0,0)
      do b=1,3
       if(.not.linked(b))cycle
       if(s==2)call add(b,0,0)
       if(batch(b)<g)call add(merge(d,b,s==1),b,merge(n(b),1,s==1))
      enddo
      l%n=pos-l%offset
      if(grid(d)==1)pos=l%offset
     end associate
    enddo
   enddo
   capacity=max(capacity,pos-1)
  enddo
  if(allocated(tx))deallocate(tx,rx)
  allocate(tx(capacity),rx(capacity),stat=ierr)
  call guard(ierr)
 contains
  subroutine add(component,edge,idx)
   integer,intent(in)::component,edge,idx
   integer k
   k=lanes(s,d)%count+1
   lanes(s,d)%count=k
   associate(p=>lanes(s,d)%parts(k))
    p%c=component
    p%lo=2
    p%hi=n-1
    p%lo(d)=merge(n(d)-1,2,s==1)
    p%hi(d)=p%lo(d)
    if(edge>0)then
     p%lo(edge)=idx
     p%hi(edge)=idx
    endif
    p%delta=0
    p%delta(d)=merge(2-n(d),n(d)-2,s==1)
    p%offset=pos
    pos=pos+product(p%hi-p%lo+1)
   end associate
  end subroutine
 end subroutine

 subroutine guard(code)
  integer,intent(in)::code
  integer err
  if(code/=0)call MPI_Abort(cart,9,err)
 end subroutine

 subroutine exchange_sweep(nx,ny,nz,v,out,trace) bind(c)
  integer(c_int),value :: nx,ny,nz
  real(c_double) :: v(3,nx,ny,nz),out(3,nx,ny,nz)
  integer(c_int) :: trace(4,12)
  integer :: req(12),statuses(MPI_STATUS_SIZE,12),nr,nt,ierr,g,d,s,op
  logical :: ran
  ran=.false.
  trace=0
  nt=0
  v(:,1,:,:)=0
  v(:,nx,:,:)=0
  v(:,:,1,:)=0
  v(:,:,ny,:)=0
  v(:,:,:,1)=0
  v(:,:,:,nz)=0
  do g=1,3
   nr=0
   do d=1,3
    if(batch(d)/=g.or.lanes(1,d)%count==0)cycle
    if(local(d))then
     call move_face(0)
     cycle
    endif
    call move_face(1)
    do op=1,2
     do s=1,2
      associate(l=>lanes(s,d))
       nr=nr+1
       nt=nt+1
       trace(:,nt)=[op,l%peer(op),l%tag,l%n]
       if(op==1)then
        call MPI_Irecv(rx(l%offset),l%n,MPI_DOUBLE_PRECISION,l%peer(op),l%tag,cart,req(nr),ierr)
       else
        call MPI_Isend(tx(l%offset),l%n,MPI_DOUBLE_PRECISION,l%peer(op),l%tag,cart,req(nr),ierr)
       endif
       call guard(ierr)
      end associate
     enddo
    enddo
   enddo
   if(nr==0)cycle
   if(.not.ran)call sweep(nx,ny,nz,v,out)
   ran=.true.
   call MPI_Waitall(nr,req,statuses,ierr)
   call guard(ierr)
   do d=1,3
    if(batch(d)/=g.or.lanes(1,d)%count==0)cycle
    if(.not.local(d))call move_face(2)
   enddo
  enddo
  if(.not.ran)call sweep(nx,ny,nz,v,out)
 contains
  subroutine move_face(action)
   integer,intent(in)::action
   integer side,k,i,j,z,q,c,dx,dy,dz
   do side=1,2
    do k=1,lanes(side,d)%count
     associate(p=>lanes(side,d)%parts(k))
      q=p%offset
      c=p%c
      dx=p%delta(1)
      dy=p%delta(2)
      dz=p%delta(3)
      do z=p%lo(3),p%hi(3)
      do j=p%lo(2),p%hi(2)
      do i=p%lo(1),p%hi(1)
       select case(action)
       case(0)
        v(c,i+dx,j+dy,z+dz)=v(c,i,j,z)
       case(1)
        tx(q)=v(c,i,j,z)
       case(2)
        v(c,i+dx,j+dy,z+dz)=rx(q)
       end select
       q=q+1
      enddo
      enddo
      enddo
     end associate
    enddo
   enddo
  end subroutine
 end subroutine
end module

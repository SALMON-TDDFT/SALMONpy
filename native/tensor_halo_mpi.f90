! Periodic compact tensor exchange. The host owns the Cartesian communicator.
module salmonpy_tensor_halo
 use mpi
 use iso_c_binding
 implicit none
 private
 public :: sp_halo_open,sp_halo_step,sp_halo_close
 type piece
  integer :: c,lo(3),hi(3),delta(3),offset
 end type
 type lane
  integer :: peer(2),tag,offset,n,count
  type(piece) :: parts(4)
 end type
 type session
  type(lane) :: lanes(2,3)
  logical :: local(3),busy=.false.
  integer :: batch(3),cart,n(3),grid(3),mask=0,group,nr,req(12),allocations=0
  real(c_double),allocatable :: tx(:),rx(:)
  integer(c_int64_t) :: sent
  type(c_ptr) :: address=c_null_ptr
 end type
contains
 integer(c_int) function sp_halo_open(handle,comm,n,grid,rank) bind(c) result(rc)
  type(c_ptr),intent(out)::handle
  integer(c_int),value::comm,rank
  integer(c_int),intent(in)::n(3),grid(3)
  integer :: ierr,me,topo,nd,dims(3),coords(3),a,b
  logical :: active,periods(3)
  type(session),pointer :: h
  rc=1
  handle=c_null_ptr
  call MPI_Initialized(active,ierr)
  if(ierr/=0.or..not.active)return
  call MPI_Finalized(active,ierr)
  if(ierr/=0.or.active)return
  if(comm==MPI_COMM_NULL.or.any(n<3))return
  ! Bound all offsets, packed counts and requests before converting to MPI integers.
  a=maxval(n)
  b=sum(int(n,c_int64_t))-int(a,c_int64_t)-minval(n)
  if(12_c_int64_t*a>huge(1)/b)return
  call MPI_Topo_test(comm,topo,ierr)
  if(ierr/=0.or.topo/=MPI_CART)return
  call MPI_Cartdim_get(comm,nd,ierr)
  if(ierr/=0.or.nd/=3)return
  call MPI_Cart_get(comm,3,dims,periods,coords,ierr)
  if(ierr/=0.or.any(dims/=grid).or..not.all(periods))return
  call MPI_Comm_rank(comm,me,ierr)
  if(ierr/=0.or.me/=rank)return
  allocate(h,stat=ierr)
  if(ierr/=0)return
  h%cart=comm
  h%n=n
  h%grid=grid
  handle=c_loc(h)
  rc=0
 end function

 integer(c_int) function sp_halo_close(handle) bind(c) result(rc)
  type(c_ptr),intent(inout) :: handle
  type(session),pointer :: h
  rc=1
  if(.not.c_associated(handle))return
  call c_f_pointer(handle,h)
  if(h%busy)return
  deallocate(h)
  handle=c_null_ptr
  rc=0
 end function

 subroutine plan(h,n,mask,grid)
  type(session),intent(inout)::h
  integer,intent(in)::n(3),mask,grid(3)
  integer :: d,b,s,g,minus,plus,ierr,pos,capacity
  logical :: linked(3)
  h%local=grid==1
  h%batch=[1,2,3]
  if(mask==3)h%batch=[1,2,2]
  if(mask==6)h%batch=[1,1,2]
  if(mask==5.and.minval(grid(2:3))>1)h%batch=[1,2,1]
  capacity=0
  h%lanes%count=0
  do g=1,3
   pos=1
   do d=1,3
    if(h%batch(d)/=g)cycle
    linked=.false.
    do b=1,3
     if(b/=d)linked(b)=btest(mask,d+b-3)
    enddo
    if(.not.any(linked))cycle
    call MPI_Cart_shift(h%cart,d-1,1,minus,plus,ierr)
    call guard(h%cart,ierr)
    do s=1,2
     associate(l=>h%lanes(s,d))
      l%peer=merge([minus,plus],[plus,minus],s==1)
      l%tag=2*(d-1)+s-1
      l%offset=pos
      if(s==1)call add(d,0,0)
      do b=1,3
       if(.not.linked(b))cycle
       if(s==2)call add(b,0,0)
       if(h%batch(b)<g)call add(merge(d,b,s==1),b,merge(n(b),1,s==1))
      enddo
      l%n=pos-l%offset
      if(grid(d)==1)pos=l%offset
     end associate
    enddo
   enddo
   capacity=max(capacity,pos-1)
  enddo
  if(allocated(h%tx))then
   if(size(h%tx)>=capacity)return
   deallocate(h%tx,h%rx)
  endif
  allocate(h%tx(capacity),h%rx(capacity),stat=ierr)
  call guard(h%cart,ierr)
  h%allocations=h%allocations+1
 contains
  subroutine add(component,edge,idx)
   integer,intent(in)::component,edge,idx
   integer k
   k=h%lanes(s,d)%count+1
   h%lanes(s,d)%count=k
   associate(p=>h%lanes(s,d)%parts(k))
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

 subroutine guard(comm,code)
  integer,intent(in)::comm,code
  integer err
  if(code/=0)then
   call MPI_Abort(comm,9,err)
   error stop
  endif
 end subroutine

 integer(c_int) function sp_halo_step(handle,phase,nx,ny,nz,v,sent,allocations) bind(c) result(rc)
  type(c_ptr),value :: handle
  integer(c_int),value :: phase,nx,ny,nz
  real(c_double),target :: v(3,nx,ny,nz)
  integer(c_int64_t),intent(out)::sent
  integer(c_int),intent(out)::allocations
  type(session),pointer,asynchronous :: h
  integer :: statuses(MPI_STATUS_SIZE,12),ierr,g,d,s,op,n(3),grid(3)
  rc=1
  if(.not.c_associated(handle))return
  call c_f_pointer(handle,h)
  if(any(h%n/=[nx,ny,nz]))return
  if(phase==15)then
   if(.not.h%busy)return
   if(.not.c_associated(h%address,c_loc(v)))return
   if(h%nr>0)call complete(h%group)
   do g=h%group+1,3
    call post(g)
    if(h%nr>0)call complete(g)
   enddo
   h%busy=.false.
   h%address=c_null_ptr
   sent=h%sent
  else
   if(phase<17.or.phase>23.or.h%busy)return
   if(h%mask/=phase-16)then
    n=h%n
    grid=h%grid
    call plan(h,n,phase-16,grid)
    h%mask=phase-16
   endif
   h%busy=.true.
   h%address=c_loc(v)
   h%sent=0
   sent=0
   v(:,1,:,:)=0
   v(:,nx,:,:)=0
   v(:,:,1,:)=0
   v(:,:,ny,:)=0
   v(:,:,:,1)=0
   v(:,:,:,nz)=0
   do g=1,3
    call post(g)
    if(h%nr>0)exit
   enddo
   h%group=min(g,3)
  endif
  allocations=h%allocations
  rc=0
 contains
  subroutine post(group_id)
   integer,intent(in)::group_id
   h%nr=0
   do d=1,3
    if(h%batch(d)/=group_id.or.h%lanes(1,d)%count==0)cycle
    if(h%local(d))then
     call move_face(0)
     cycle
    endif
    call move_face(1)
    do op=1,2
     do s=1,2
      associate(l=>h%lanes(s,d))
       h%nr=h%nr+1
       if(op==2)h%sent=h%sent+8_c_int64_t*l%n
       if(op==1)then
        call MPI_Irecv(h%rx(l%offset),l%n,MPI_DOUBLE_PRECISION,l%peer(op),l%tag,h%cart,h%req(h%nr),ierr)
       else
        call MPI_Isend(h%tx(l%offset),l%n,MPI_DOUBLE_PRECISION,l%peer(op),l%tag,h%cart,h%req(h%nr),ierr)
       endif
       call guard(h%cart,ierr)
      end associate
     enddo
    enddo
   enddo
  end subroutine
  subroutine complete(group_id)
   integer,intent(in)::group_id
   call MPI_Waitall(h%nr,h%req,statuses,ierr)
   call guard(h%cart,ierr)
   do d=1,3
    if(h%batch(d)/=group_id.or.h%lanes(1,d)%count==0)cycle
    if(.not.h%local(d))call move_face(2)
   enddo
  end subroutine
  subroutine move_face(action)
   integer,intent(in)::action
   integer side,k,i,j,z,q,c,dx,dy,dz
   do side=1,2
    do k=1,h%lanes(side,d)%count
     associate(p=>h%lanes(side,d)%parts(k))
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
        h%tx(q)=v(c,i,j,z)
       case(2)
        v(c,i+dx,j+dy,z+dz)=h%rx(q)
       end select
       q=q+1
      enddo
      enddo
      enddo
     end associate
    enddo
   enddo
  end subroutine
 end function
end module

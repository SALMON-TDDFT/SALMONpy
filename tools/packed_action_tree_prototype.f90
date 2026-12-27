! Test-only packed ACE delivery prototype. No MPI or solver dependency.
module packed_action_tree_prototype
  use iso_fortran_env, only: int64, real64
  implicit none
  private
  public :: deliver_action, reserve_tail
  abstract interface
    subroutine exchange_vector(sending,peer,level,values,status)
      import real64
      logical,intent(in) :: sending
      integer,intent(in) :: peer,level
      complex(real64),intent(inout) :: values(:)
      integer,intent(out) :: status
    end subroutine
  end interface
contains
  ! Allocate only the uncovered part of the second column, once per apply.
  subroutine reserve_tail(grid,bands,tail,status,inject_failure)
    integer,intent(in) :: grid,bands
    complex(real64),allocatable,intent(out) :: tail(:)
    integer,intent(out) :: status
    logical,intent(in) :: inject_failure
    integer(int64) :: extra
    extra=int(grid,int64)-4_int64*bands
    status=0
    if(extra<=0)return
    if(inject_failure)then
      status=81
    else
      allocate(tail(extra),stat=status)
    endif
  end subroutine

  ! Single: partial is the action and column receives the final result.
  ! Pair: partial is the flat consumed panel, column is partial_action.
  ! Both band coefficient vectors must be dead before entering pair mode.
  subroutine deliver_action(rank,peers,owner,partial,column,exchange,status,a,b,c,d,tail)
    integer,intent(in) :: rank,peers,owner
    complex(real64),intent(inout) :: partial(:),column(:)
    procedure(exchange_vector) :: exchange
    integer,intent(out) :: status
    complex(real64),optional,intent(inout) :: a(:),b(:),c(:),d(:)
    complex(real64),allocatable,optional,intent(inout) :: tail(:)
    integer(int64) :: span,base,mid,capacity
    logical :: pair
    integer :: level,left,right,j,sender,receiver
    status=1
    if(rank<0.or.rank>=peers.or.owner<0.or.owner>=peers)return
    pair=present(a)
    if(pair)then
      if(.not.(present(b).and.present(c).and.present(d).and.present(tail)))return
      if(size(partial,kind=int64)>2_int64*size(column))return
      capacity=size(a,kind=int64)+size(b)+size(c)+size(d)
      if(allocated(tail))capacity=capacity+size(tail)
      if(peers>1.and.capacity+size(column)<size(partial))return
    else if(size(partial)/=size(column))then
      return
    endif
    status=0
    span=1;level=0
    do while(span<peers)
      level=level+1
      base=(rank/(2*span))*(2*span)
      mid=base+span
      if(mid<peers)then
        ! Each live half is represented by its first rank or by owner.
        left=int(base);right=int(mid)
        if(owner>=base.and.owner<mid)left=owner
        if(owner>=mid.and.owner<mid+span)right=owner
        sender=merge(left,right,right==owner)
        receiver=merge(right,left,right==owner)
        if(rank==sender)then
          call exchange(.true.,receiver,level,partial,status)
          return
        endif
        if(pair)then
          call segments(.true.)
          call exchange(.false.,sender,level,partial,status)
          if(status/=0)return
          call segments(.false.)
        else
          call exchange(.false.,sender,level,column,status)
          if(status/=0)return
          do j=1,size(partial)
            if(right==owner)then
              partial(j)=column(j)+partial(j)
            else
              partial(j)=partial(j)+column(j)
            endif
          enddo
        endif
      endif
      span=2*span
    enddo
    if(rank/=owner)then
      status=2
      return
    endif
    if(.not.pair)column=partial
  contains
    subroutine segments(save_local)
      logical,intent(in) :: save_local
      integer :: offset
      offset=0
      call segment(column,offset,save_local)
      call segment(a,offset,save_local)
      call segment(b,offset,save_local)
      call segment(c,offset,save_local)
      call segment(d,offset,save_local)
      if(allocated(tail))call segment(tail,offset,save_local)
    end subroutine

    subroutine segment(block,offset,save_local)
      complex(real64),intent(inout) :: block(:)
      integer,intent(inout) :: offset
      logical,intent(in) :: save_local
      integer :: k
      do k=1,min(size(block),size(partial)-offset)
        offset=offset+1
        if(save_local)then
          block(k)=partial(offset)
        else if(right==owner)then
          partial(offset)=partial(offset)+block(k)
        else
          partial(offset)=block(k)+partial(offset)
        endif
      enddo
    end subroutine
  end subroutine
end module

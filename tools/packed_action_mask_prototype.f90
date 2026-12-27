! Test-only structural support for one packed ACE generation.
module packed_action_mask_prototype
  use iso_fortran_env, only: int8,real64
  implicit none
  private
  public :: row_mask
  type row_mask
    private
    integer(int8),allocatable :: bits(:)
    integer :: grid,bands,peers,generation,layout,rows
    logical :: ready=.false.,pending=.false.
  contains
    procedure :: publish_from
    procedure :: invalidate
    procedure :: prepare
    procedure :: share
    procedure :: width
    procedure :: active
    procedure :: compact
    procedure :: expand
  end type
contains
  ! Caller has validated all staged participants before any publication.
  subroutine publish_from(self,staged)
    class(row_mask),intent(out) :: self
    type(row_mask),intent(inout) :: staged
    if(.not.staged%ready)return
    call move_alloc(staged%bits,self%bits)
    self%grid=staged%grid;self%bands=staged%bands;self%peers=staged%peers
    self%generation=staged%generation;self%layout=staged%layout
    self%rows=staged%rows;self%ready=.true.
    call staged%invalidate()
  end subroutine

  subroutine invalidate(self)
    class(row_mask),intent(out) :: self
    ! INTENT(OUT) releases the old bits and resets both validity flags.
  end subroutine

  subroutine prepare(self,grid,bands,peers,generation,layout,row,status)
    class(row_mask),intent(out) :: self
    integer,intent(in) :: grid,bands,peers,generation,layout,row(:)
    integer,intent(out) :: status
    integer :: k,i
    status=1
    if(min(grid,bands,peers)<1)return
    allocate(self%bits(1+(grid-1)/8),stat=status)
    if(status/=0)return
    self%bits=0
    do k=1,size(row)
      if(row(k)<1.or.row(k)>grid)then
        status=2
        return
      endif
      i=1+(row(k)-1)/8
      self%bits(i)=ibset(self%bits(i),mod(row(k)-1,8))
    enddo
    self%grid=grid;self%bands=bands;self%peers=peers
    self%generation=generation;self%layout=layout
    self%pending=.true.
  end subroutine

  subroutine share(self,bit_or,status)
    class(row_mask),intent(inout) :: self
    interface
      subroutine bit_or(bits,status)
        import int8
        integer(int8),intent(inout) :: bits(:)
        integer,intent(out) :: status
      end subroutine
    end interface
    integer,intent(out) :: status
    integer :: i
    status=1
    if(.not.self%pending)return
    self%pending=.false.
    if(self%peers>1)then
      call bit_or(self%bits,status)
      if(status/=0)return
    endif
    self%rows=0
    do i=1,self%grid
      if(btest(self%bits(1+(i-1)/8),mod(i-1,8)))self%rows=self%rows+1
    enddo
    self%ready=.true.;status=0
  end subroutine

  integer function width(self,grid,bands,peers,generation,layout)
    class(row_mask),intent(in) :: self
    integer,intent(in) :: grid,bands,peers,generation,layout
    width=-1
    if(.not.self%ready)return
    if(self%grid/=grid.or.self%bands/=bands.or.self%peers/=peers)return
    if(self%generation/=generation.or.self%layout/=layout)return
    width=self%rows
  end function

  logical function active(self,i)
    class(row_mask),intent(in) :: self
    integer,intent(in) :: i
    active=.false.
    if(.not.self%ready)return
    if(i<1.or.i>self%grid)return
    active=btest(self%bits(1+(i-1)/8),mod(i-1,8))
  end function

  ! Destinations never overtake unread source rows.
  subroutine compact(self,panel,lanes)
    class(row_mask),intent(in) :: self
    complex(real64),intent(inout) :: panel(:)
    integer,intent(in) :: lanes
    integer :: i,k,l
    k=0
    do l=0,lanes-1
      do i=1,self%grid
        if(.not.self%active(i))cycle
        k=k+1
        panel(k)=panel(l*self%grid+i)
      enddo
    enddo
  end subroutine

  subroutine expand(self,panel,out)
    class(row_mask),intent(in) :: self
    complex(real64),intent(in) :: panel(:)
    complex(real64),intent(out) :: out(:,:)
    integer :: i,k,l
    out=0;k=0
    do l=1,size(out,2)
      do i=1,self%grid
        if(.not.self%active(i))cycle
        k=k+1
        out(i,l)=panel(k)
      enddo
    enddo
  end subroutine
end module

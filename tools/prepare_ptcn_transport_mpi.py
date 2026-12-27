"""Emit a 16-rank PT-CN transport-only test. Link with host MPI and ScaLAPACK."""
from pathlib import Path

src = Path(__file__).resolve().parents[1]/'runtime/sources/solver/src'
rt = src/'rt'
comm = (src/'parallel/communication.f90').read_text(encoding='utf-8')
grid = (rt/'ptcn_distributed_matrix.f90').read_text(encoding='utf-8')
owner = (rt/'ptcn_native_matrix.f90').read_text(encoding='utf-8')

print('module communication\n implicit none\n integer,private,save::hse_attempt=0\ncontains')
print(comm[comm.index('  subroutine comm_hse_begin('):comm.index('  subroutine comm_hse_sum(')])
print('end module')
print(grid[:grid.index(' subroutine validate(')].replace(',ptcn_project,ptcn_lowdin', ',ptcn_project,mark,equal_bits'))
print("""
 pure complex(8) function mark(i,j,version)
  integer,intent(in)::i,j,version
  mark=cmplx(i+1000*j+100000*version,merge(-0d0,-real(i+j,8),mod(i+j,3)==0),8)
 end function
 pure logical function equal_bits(a,b)
  use iso_fortran_env,only:int64
  complex(8),intent(in)::a,b
  equal_bits=all(transfer(a,[0_int64],2)==transfer(b,[0_int64],2))
 end function
 ! No matrix algebra. Validate both incoming rectangles before returning the second.
 subroutine ptcn_project(g,u,hu,dv,nocc,r,err,occupations)
  type(ptcn_matrix_grid),intent(in)::g
  complex(8),intent(in)::u(:,:),hu(:,:)
  complex(8),intent(out)::r(:,:)
  integer,intent(out)::err
  integer,intent(in)::nocc
  real(8),intent(in)::dv
  real(8),optional,intent(in)::occupations(:)
  integer i,j,x,y
  err=0
  do j=1,g%wnc
   y=((j-1)/g%block*g%npcol+g%mycol)*g%block+mod(j-1,g%block)+1
   do i=1,g%wnr
    x=((i-1)/g%block*g%nprow+g%myrow)*g%block+mod(i-1,g%block)+1
    if(.not.equal_bits(u(i,j),mark(x,y,1)))error stop 'first grid payload'
    if(.not.equal_bits(hu(i,j),mark(x,y,2)))error stop 'second grid payload'
   enddo
  enddo
  r=hu
 end subroutine
end module
""")
# Count the real allocation site, not the number of calls to exchange_blocks.
body = owner[:owner.index(' subroutine ptcn_owner_lowdin(')]
site = '   allocate(work%xbuf'
assert body.count(site) == 1
body = body.replace(',ptcn_owner_lowdin,ptcn_owner_gram', ',allocations,inject')
body = body.replace(' type redistribution_work\n', ''' integer :: allocations=0
 logical :: inject=.false.
 type redistribution_work
''')
body = body.replace(site, '''   allocations=allocations+1
   if(inject)then
    s=81
   else
    allocate(work%xbuf''').replace('work%pos(0:p%np-1),stat=s)', 'work%pos(0:p%np-1),stat=s)\n   endif')
print(body)
print("""
end module
program probe
 use mpi
 use communication
 use ptcn_native_matrix
 use ptcn_distributed_matrix,only:equal_bits,mark
 use ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 integer me,np,comm,n,r,e,m,c,s,i,counts(0:15)
 character(16) mode
 call MPI_Init(e)
 call MPI_Comm_size(MPI_COMM_WORLD,np,e)
 call MPI_Comm_rank(MPI_COMM_WORLD,me,e)
 if(np/=16)error stop 'requires 16 ranks'
 call get_command_argument(1,mode)
 do m=0,1
  if(m==1)call comm_hse_begin(1)
  do i=0,3
   n=16/2**i
   call MPI_Comm_split(MPI_COMM_WORLD,me/n,15-me,comm,e)
   call MPI_Comm_rank(comm,r,e)
   do c=1,7
    counts=0
    select case(c)
    case(1)
     counts=3
    case(2)
     counts=3
     counts(n-1)=1
    case(3)
     counts(:n/2-1)=2
    case(4)
     counts=2
     counts(n-1)=3
    case(5)
     counts(1:n-1:2)=3
    case(6)
     counts(n-1)=1
    case(7)
     counts(0)=1
    end select
    do s=1,2
     call check(counts(:n-1),s)
    enddo
    call MPI_Barrier(MPI_COMM_WORLD,e)
   enddo
   call MPI_Comm_free(comm,e)
  enddo
  if(m==1)call comm_hse_end()
 enddo
 if(me==0)write(*,*)'PASS all PT-CN transport cases'
 call MPI_Finalize(e)
contains
 subroutine check(width,stride)
  integer,intent(in)::width(0:),stride
  type(ptcn_owner_matrix) p
  complex(8),allocatable::a(:,:),b(:,:),out(:,:)
  integer first,last,ng,j,k,x,err,expected,version
  complex(8),parameter::guard=(777d0,-999d0)
  first=1+sum(width(:r-1))
  last=first+width(r)-1
  ng=merge(521,83,c==4)
  if(c==7)ng=1
  call ptcn_owner_create(p,ng,sum(width),first,last,comm,err)
  if(err/=0)error stop 'layout rejected'
  if(p%direct.neqv.(c<=3.or.c==7))error stop 'direct dispatch'
  if(p%packed.neqv.(c>=4.and.c<=6))error stop 'packed dispatch'
  if(p%same_layout.neqv.((n==2.and.c==1).or.c==7))error stop 'local dispatch'
  allocate(a(ng*stride,width(r)),b(ng*stride,width(r)),out(ng*stride,width(r)))
  a=guard
  b=guard
  out=guard
  do j=1,width(r)
   do k=1,ng
    x=1+(k-1)*stride
    a(x,j)=mark(k,first+j-1,1)
    b(x,j)=mark(k,first+j-1,2)
   enddo
  enddo
  if(c==4.and.n==16.and.stride==1)then
   if(m==0.or.mode=='abort')then
    inject=r==0
    call ptcn_owner_project(p,a(::stride,:),b(::stride,:),1d0,1,out(::stride,:),err)
    if(err/=81)error stop 'missing allocation failure consensus'
    inject=.false.
   endif
   if(m==0)then
    do version=1,2
     if(r==0)then
      if(version==1)a(1,1)=cmplx(ieee_value(0d0,ieee_quiet_nan),0d0,8)
      if(version==2)a(1,1)=cmplx(0d0,ieee_value(0d0,ieee_positive_inf),8)
     endif
     call ptcn_owner_project(p,a(::stride,:),b(::stride,:),1d0,1,out(::stride,:),err)
     if(err==0)error stop 'nonfinite accepted'
     if(r==0)a(1,1)=mark(1,1,1)
    enddo
   endif
  endif
  allocations=0
  call ptcn_owner_project(p,a(::stride,:),b(::stride,:),1d0,1,out(::stride,:),err)
  if(err/=0)error stop 'transport failed'
  ! One shared forward workspace for U and HU, one local reverse workspace.
  expected=merge(2,0,p%packed)
  if(allocations/=expected)error stop 'workspace reuse'
  do j=1,width(r)
   do k=1,ng
    x=1+(k-1)*stride
    if(.not.equal_bits(a(x,j),mark(k,first+j-1,1)))error stop 'input modified'
    if(.not.equal_bits(b(x,j),mark(k,first+j-1,2)))error stop 'second input modified'
    if(.not.equal_bits(out(x,j),mark(k,first+j-1,2)))error stop 'return order'
   enddo
  enddo
  if(stride==2)then
   if(any(a(2::2,:)/=guard).or.any(b(2::2,:)/=guard).or.any(out(2::2,:)/=guard))error stop 'guard'
  endif
  if(me==0)write(*,*)'PASS mode,size,case,stride,empty,local,packed,alloc',m,n,c,stride,count(width==0), &
    p%same_layout,p%packed,allocations
  call ptcn_owner_destroy(p)
 end subroutine
end program
""")

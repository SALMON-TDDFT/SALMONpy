"""Emit a solver-free Fortran MPI transport test from the production XC sources."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
xc = root / 'runtime/sources/solver/src/xc'
native = (xc/'exx_native.f90').read_text(encoding='utf-8')
kernel = (xc/'exx_k_exchange.f90').read_text(encoding='utf-8')


def between(src, begin, end):
    start = src.index(begin)
    return src[start:src.index(end, start)]


refresh = between(native, '  subroutine refresh_kspace(', '  ! Crystal reuse')
release = between(refresh, '    call gather(owner%midpoint_ace%factors)', '    call exx_refresh').split('\n', 1)[1]
assert 'if(info%isize_r/=1.or.o<=1.or.p<1.or.system%no<o)return' in native
assert 'if(system%nk/o<p.or.' in native
print("""
module transport
 use iso_c_binding
 use iso_fortran_env, only: int64
 implicit none
 abstract interface
""")
print(between(kernel, '    subroutine k_tile_exchange(', '    subroutine fft_layout_synchronizer('))
print(' end interface\ncontains')
print(between(kernel, '  subroutine exchange_active_tiles(', '  subroutine exx_k_kernel_apply_distributed('))
print(between(native, '  subroutine taylor_redistribute(', '  subroutine check_k_algorithm('))
print("""
 pure complex(8) function mark(i,j,k)
  integer,intent(in)::i,j,k
  mark=cmplx(i+1000*j+100000*k,merge(-0d0,-real(j+100*k,8),mod(i+j+k,3)==0),8)
 end function
 pure logical function same(a,b)
  complex(8),intent(in)::a,b
  same=all(transfer(a,[0_int64],2)==transfer(b,[0_int64],2))
 end function
 subroutine comm_summation(a,b,n,c)
  integer n,c
  complex(8) a(:,:,:),b(:,:,:)
  error stop 'unexpected spatial fallback'
 end subroutine
 subroutine check_gather(counts,nk,comm,me)
  use mpi
  integer counts(0:),nk,comm,me
  type layout
   integer numk,numo,id_o,isize_o,io_s,io_e,icomm_o,icomm_ro
   integer,allocatable::numo_all(:),io_s_all(:),io_e_all(:)
  end type
  type grid
   integer is(3),ie(3),num(3)
  end type
  type dimensions
   integer no
  end type
  type(layout) info
  type(grid) mg
  type(dimensions) system
  integer num_rgrid(3),p,i,j,k,ng,x,y,z,g,f,orbital_type,mpi_status_code,version
  integer,allocatable::offsets(:)
  complex(8),allocatable::data(:,:,:)
  num_rgrid=[2,3,2]
  mg%is=1
  mg%ie=num_rgrid
  mg%num=num_rgrid
  ng=product(num_rgrid)
  info%isize_o=size(counts)
  info%numk=nk
  info%icomm_o=comm
  system%no=sum(counts)
  allocate(info%numo_all(0:size(counts)-1),info%io_s_all(0:size(counts)-1),info%io_e_all(0:size(counts)-1))
  info%numo_all=counts
  do p=0,size(counts)-1
   info%io_s_all(p)=1+sum(counts(:p-1))
   info%io_e_all(p)=sum(counts(:p))
  enddo
  info%id_o=me
  info%io_s=info%io_s_all(me)
  info%io_e=info%io_e_all(me)
  info%numo=counts(me)
  call prepare_orbital_gather()
  do version=1,9
   allocate(data(ng,counts(me),nk))
   do k=1,nk
    do j=1,counts(me)
     do i=1,ng
      data(i,j,k)=mark(i,info%io_s+j-1,k+version)
     enddo
    enddo
   enddo
   call gather(data)
   if(any(shape(data)/=[ng,system%no,nk]))error stop 'gather shape'
   do k=1,nk
    do j=1,system%no
     do i=1,ng
      if(.not.same(data(i,j,k),mark(i,j,k+version)))error stop 'gather placement'
     enddo
    enddo
   enddo
   call scatter(data)
   if(any(shape(data)/=[ng,counts(me),nk]))error stop 'scatter shape'
   do k=1,nk
    do j=1,counts(me)
     do i=1,ng
      if(.not.same(data(i,j,k),mark(i,info%io_s+j-1,k+version)))error stop 'scatter placement'
     enddo
    enddo
   enddo
   deallocate(data)
  enddo
""")
print(release)
print(refresh[refresh.index('  contains'):])
print("""
 subroutine tiles(counts,active,h,cols,comm,r)
  integer counts(:),active(:),h,cols,comm,r
  integer p,j,i,ix,stride,n
  complex(8),allocatable::a(:),b(:),original(:)
  complex(8) expected
  n=size(counts)
  stride=h*cols*maxval(counts)
  allocate(a(n*stride),b(n*stride))
  a=0
  do p=1,n
   do j=1,counts(r+1)*cols
    do i=1,active(p)
     ix=(p-1)*stride+(j-1)*h+i
     a(ix)=mark((j-1)*h+i,r+1,p)
    enddo
   enddo
  enddo
  original=a
  call exchange_active_tiles(a,b,counts,active,r,h,cols,comm,.false.,transpose_orbit_tiles)
  do p=1,n
   do j=1,maxval(counts)*cols
    do i=1,h
     ix=(p-1)*stride+(j-1)*h+i
     expected=0
     if(j<=counts(p)*cols.and.i<=active(r+1))expected=mark((j-1)*h+i,p,r+1)
     if(.not.same(b(ix),expected))error stop 'tile order or padding'
    enddo
   enddo
  enddo
  call exchange_active_tiles(b,a,counts,active,r,h,cols,comm,.true.,transpose_orbit_tiles)
  do i=1,size(a)
   if(.not.same(original(i),a(i)))error stop 'tile return'
  enddo
 end subroutine
 subroutine taylor(bands,nk,comm,r,ng)
  use mpi
  integer bands(:),nk,comm,r,ng
  integer i,j,k,lo,first,last
  complex(8),allocatable::src(:,:,:),work(:,:,:),back(:,:,:)
  allocate(src(ng,bands(r+1),nk))
  lo=sum(bands(:r))
  first=r*nk/size(bands)
  last=(r+1)*nk/size(bands)
  do k=1,nk
   do j=1,bands(r+1)
    do i=1,ng
     src(i,j,k)=mark(i,j+lo,k)
    enddo
   enddo
  enddo
  call taylor_redistribute(src,work,bands,nk,r,comm,MPI_COMM_WORLD,.false.)
  if(any(shape(work)/=[ng,sum(bands),last-first]))error stop 'Taylor shape'
  do k=1,last-first
   do j=1,sum(bands)
    do i=1,ng
     if(.not.same(work(i,j,k),mark(i,j,k+first)))error stop 'Taylor placement'
    enddo
   enddo
  enddo
  call taylor_redistribute(work,back,bands,nk,r,comm,MPI_COMM_WORLD,.true.)
  if(any(shape(back)/=shape(src)))error stop 'Taylor return shape'
  do k=1,nk
   do j=1,bands(r+1)
    do i=1,ng
     if(.not.same(back(i,j,k),src(i,j,k)))error stop 'Taylor return'
    enddo
   enddo
  enddo
 end subroutine
end module

program exercise
 use transport
 use mpi
 implicit none
 integer me,n,r,comm,err,p,i,caseid,nk,no,counts(16),active(16),h,cols
 character(16) mode
 call MPI_Init(err)
 call MPI_Comm_rank(MPI_COMM_WORLD,me,err)
 call MPI_Comm_size(MPI_COMM_WORLD,n,err)
 if(n/=16)error stop '16 ranks required'
 call get_command_argument(1,mode)
 if(mode=='empty'.or.mode=='fewk')then
  counts=1
  if(mode=='empty')counts(2)=0
  call taylor(counts,merge(15,16,mode=='fewk'),MPI_COMM_WORLD,me,4)
  error stop 'invalid Taylor layout accepted'
 endif
 do p=1,3
  n=16/2**(p-1)
  call MPI_Comm_split(MPI_COMM_WORLD,me/n,15-me,comm,err)
  call MPI_Comm_rank(comm,r,err)
  do caseid=1,5
   h=7
   cols=5
   select case(caseid)
   case(1)
    no=n
   case(2)
    no=n+3
   case(3)
    no=n/2
   case(4)
    no=1
   case(5)
    no=3*n+1
   end select
   nk=n+3
   if(caseid==1)nk=n
   if(caseid==5)then
    h=41
    cols=29
   endif
   do i=1,n
    counts(i)=i*no/n-(i-1)*no/n
    active(i)=mod(i*3,h+1)
    if(caseid==1)active(i)=h
    if(caseid==4)active(i)=merge(h,0,i==1)
   enddo
   call tiles(counts(:n),active(:n),h,cols,comm,r)
   call check_gather(counts(:n),mod(caseid,4)+1,comm,r)
   if(no>=n)call taylor(counts(:n),nk,comm,r,merge(257,7,caseid==5))
   call MPI_Barrier(MPI_COMM_WORLD,err)
   if(me==0)write(*,*)'PASS ranks,case,empty,active,padded,Taylor',n,caseid,count(counts(:n)==0), &
    cols*(sum(counts(:n))*sum(active(:n))-dot_product(counts(:n),active(:n))), &
    n*(n-1)*h*cols*maxval(counts(:n)),no>=n
  enddo
  counts=1
  call check_gather(counts(:n),0,comm,r)
  call MPI_Comm_free(comm,err)
 enddo
 call MPI_Barrier(MPI_COMM_WORLD,err)
 if(me==0)write(*,*)'PASS zero-k gather and all groups'
 call MPI_Finalize(err)
end program
""")

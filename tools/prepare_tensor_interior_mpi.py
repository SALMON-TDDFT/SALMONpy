"""Emit just the production tensor interior sweep with synthetic metric data."""
from pathlib import Path
import sys

direct = "--direct" in sys.argv

src = (Path(__file__).resolve().parents[1]/'native/nonuniform_tensor.f90').read_text(encoding='utf-8')
print("""
module synthetic
""")
if direct:
    print(" use mpi")
print(""" use iso_c_binding
 implicit none
 abstract interface
  subroutine poll() bind(c)
  end subroutine
 end interface
 procedure(poll),pointer::progress=>null()
 integer::stride=0
 type s_tensor_metric
  integer dims(3)
  integer,allocatable::owner(:,:,:,:)
  real(8),allocatable::volume(:,:,:),weight(:,:,:,:),model_matrix(:,:,:),diag(:,:,:,:)
 end type
 type(s_tensor_metric),save::g
 real(8),allocatable,save::faces(:)
""")
if direct:
    print("""
 integer :: handles(12),nreq,nchecks,visits_native
 logical :: done(12),native_mode
contains
 subroutine select_native(mode) bind(c)
  integer(c_int),value::mode
  native_mode=mode>0
  nchecks=0
  visits_native=0
  nreq=0
 end subroutine
 subroutine attach_requests(ids,n) bind(c)
  integer(c_int),intent(in)::ids(*)
  integer(c_int),value::n
  if(n<1.or.n>size(handles))error stop
  handles(:n)=ids(:n)
  nreq=n
  done=.false.
 end subroutine
 subroutine check_native()
  integer j,err,status(MPI_STATUS_SIZE)
  visits_native=visits_native+1
  do j=1,nreq
   if(done(j))cycle
   call MPI_Request_get_status(handles(j),done(j),status,err)
   if(err/=MPI_SUCCESS)call MPI_Abort(MPI_COMM_WORLD,8,err)
   nchecks=nchecks+1
  enddo
 end subroutine
 subroutine counts(stats) bind(c)
  integer(c_int),intent(out)::stats(3)
  stats=[visits_native,nchecks,count(done(:nreq))]
 end subroutine
""")
else:
    print('contains')
print("""
 subroutine configure(callback,interval) bind(c)
  type(c_funptr),value::callback
  integer(c_int),value::interval
  call c_f_procpointer(callback,progress)
  stride=interval
 end subroutine
 subroutine setup(x,y,z,m,mask) bind(c)
  integer,value::x,y,z,m,mask
  integer i,j,k,d
  g=s_tensor_metric([x,y,z])
  if(allocated(faces))deallocate(faces)
  allocate(g%volume(x,y,z),g%weight(3,x,y,z),g%diag(3,x,y,z),g%owner(3,x,y,z),g%model_matrix(3,3,m))
  allocate(faces((x-3)*(y-3)+(y-3)*(z-3)+(z-3)*(x-3)))
  g%volume=1d0
  do k=1,z
  do j=1,y
  do i=1,x
  do d=1,3
   g%owner(d,i,j,k)=1+mod(i+j+k+d,max(1,m))
   g%weight(d,i,j,k)=1d0+mod(i+j+k+d,5)*.015625d0
  enddo
  enddo
  enddo
  enddo
  g%diag=g%weight
  g%model_matrix=0d0
  do d=1,m
   if(btest(mask,0))g%model_matrix(1,2,d)=.125d0*d
   if(btest(mask,1))g%model_matrix(1,3,d)=.0625d0*d
   if(btest(mask,2))g%model_matrix(2,3,d)=.03125d0*d
   g%model_matrix(:,:,d)=g%model_matrix(:,:,d)+transpose(g%model_matrix(:,:,d))
  enddo
 end subroutine
 subroutine sweep(nx,ny,nz,v,out) bind(c)
  integer,value::nx,ny,nz
  real(8),intent(in)::v(3,nx,ny,nz)
  real(8),intent(inout)::out(3,nx,ny,nz)
  associate(grid=>g)
""")
print(next(line for line in src.splitlines() if ')=grid%diag(' in line and 'nx-1' in line))
print("""
  if(min(nx,ny,nz)>=4)call tensor_add_coupling(grid,v,out,1,faces)
  end associate
 end subroutine
""")
print(src[src.index(' subroutine tensor_model_gather('):src.index(' subroutine tensor_apply(')])
start = src.index(' subroutine tensor_add_coupling(')
body = src[start:src.index('  if(grid%diagonal_only)return', start)]
assert body.count('    do k=lo,hi(3)') == 1
probe = 'call progress()'
if direct:
    probe = '''then
       if(native_mode)then
        call check_native()
       else
        call progress()
       endif
      endif'''
print(body.replace('    do k=lo,hi(3)', '''    do k=lo,hi(3)
     if(stride>0)then
      if(mod(k-lo+1,stride)==0)''' + probe + '''
     endif'''))
print(' end subroutine\nend module')

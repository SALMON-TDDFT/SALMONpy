! Host-owned MPI callbacks. Numerical loops and reductions are called by Fortran;
! the host only transports buffers. Callback addresses are never checkpointed.
module salmonpy_nonuniform_parallel
 use iso_c_binding
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan
 implicit none
 private
 public::s_grid_parallel,parallel_owned,parallel_exchange,parallel_fields,parallel_aux,parallel_ports
 public::parallel_sum,parallel_sums,parallel_status
 type s_grid_parallel
  ! Session-local only. Attaching a new partition invalidates prior E halos.
  logical::reuse_synced_e=.false.,electric_halo_ready=.false.
  logical::overlap_tensor=.false.,compact_tensor=.false.
  logical::overlap_fields=.false.,split_fields=.false.,active=.false.,probe_owner=.true.,wall(3)=.false.
  integer::global_dims(3)=0,offset(3)=0,core(3)=0
  type(c_funptr)::exchange=c_null_funptr,reduce=c_null_funptr
 end type
 abstract interface
  integer(c_int) function exchange_callback(nx,ny,nz,nc,layout,data) bind(C)
   import c_int,c_ptr
   integer(c_int),value::nx,ny,nz,nc,layout
   type(c_ptr),value::data
  end function
  integer(c_int) function reduce_callback(n,operation,data) bind(C)
   import c_int,c_ptr
   integer(c_int),value::n,operation
   type(c_ptr),value::data
  end function
 end interface
contains
 logical function parallel_owned(p,index) result(owned)
  type(s_grid_parallel),intent(in)::p
  integer,intent(in)::index(3)
  owned=.true.
  if(p%active)owned=all(index>=2).and.all(index<=p%core+1)
 end function
 subroutine parallel_exchange(p,a,status,from_synced_e,tensor_phase)
  integer,optional,intent(in)::tensor_phase
  logical,optional,intent(in)::from_synced_e
  integer::layout
  type(s_grid_parallel),intent(in)::p
  real(8),contiguous,target,intent(inout)::a(:,:,:,:)
  integer,intent(out)::status
  procedure(exchange_callback),pointer::send
  status=0
  if(.not.p%active)return
  status=1
  if(.not.c_associated(p%exchange))return
  call c_f_procpointer(p%exchange,send)
  layout=0
  if(p%reuse_synced_e.and.present(from_synced_e))then
   if(from_synced_e)layout=13
  endif
  if(present(tensor_phase))layout=tensor_phase
  status=send(size(a,2),size(a,3),size(a,4),size(a,1),layout,c_loc(a))
 end subroutine
 subroutine parallel_aux(p,buf,d,side,sent,received,status)
  type(s_grid_parallel),intent(in)::p
  real(8),contiguous,target,intent(inout)::buf(:,:)
  integer,intent(in)::d,side,sent
  integer,intent(out)::received,status
  procedure(exchange_callback),pointer::send
  status=1
  if(.not.c_associated(p%exchange))return
  call c_f_procpointer(p%exchange,send)
  ! Layout 24: two columns, outgoing then incoming. Return count or -1.
  received=send(size(buf,1),sent,d,side,24,c_loc(buf))
  if(received>=0.and.received<=size(buf,1))status=0
 end subroutine
 subroutine parallel_ports(p,polarization,current,predictor,status,cp_faces)
  type(s_grid_parallel),intent(in)::p
  real(8),contiguous,target,intent(inout)::polarization(:,:,:,:),current(:,:,:,:),predictor(:,:,:,:)
  integer,intent(out)::status
  logical,intent(in)::cp_faces
  type(c_ptr),target::arrays(3)
  procedure(exchange_callback),pointer::send
  status=0
  if(.not.p%active)return
  status=1
  if(.not.c_associated(p%exchange))return
  call c_f_procpointer(p%exchange,send)
  arrays=[c_loc(polarization),c_loc(current),c_loc(predictor)]
  status=send(size(current,2),size(current,3),size(current,4),3,merge(6,4,cp_faces),c_loc(arrays))
 end subroutine
 real(8) function parallel_sum(p,value) result(total)
  type(s_grid_parallel),intent(in)::p
  real(8),intent(in)::value
  real(c_double),target::data(1)
  procedure(reduce_callback),pointer::reduce
  integer::status
  total=value
  if(.not.p%active)return
  total=ieee_value(0d0,ieee_quiet_nan)
  if(.not.c_associated(p%reduce))return
  call c_f_procpointer(p%reduce,reduce)
  data(1)=value;status=reduce(1,0,c_loc(data))
  if(status==0)total=data(1)
 end function
 subroutine parallel_sums(p,data,status)
  type(s_grid_parallel),intent(in)::p
  real(c_double),contiguous,target,intent(inout)::data(:)
  integer,intent(out)::status
  procedure(reduce_callback),pointer::reduce
  status=0
  if(.not.p%active)return
  status=1
  if(.not.c_associated(p%reduce))return
  call c_f_procpointer(p%reduce,reduce)
  status=reduce(size(data),0,c_loc(data))
 end subroutine
 subroutine parallel_status(p,status)
  type(s_grid_parallel),intent(in)::p
  integer,intent(inout)::status
  real(c_double),target::data(1)
  procedure(reduce_callback),pointer::reduce
  integer::code
  if(.not.p%active)return
  if(.not.c_associated(p%reduce))then
   status=1;return
  endif
  call c_f_procpointer(p%reduce,reduce)
  data(1)=real(status,8);code=reduce(1,1,c_loc(data))
  if(code/=0.or..not.ieee_is_finite(data(1)))then
   status=6
  else
   status=nint(data(1))
  endif
 end subroutine
 subroutine parallel_fields(p,a,status,phase)
  integer,optional,intent(in)::phase
  type(s_grid_parallel),intent(in)::p
  real(8),contiguous,target,intent(inout)::a(0:,0:,0:,:)
  integer,intent(out)::status
  procedure(exchange_callback),pointer::send
  integer::d,q,component,n(3),layout
  status=0
  if(.not.p%active)return
  status=1
  if(.not.c_associated(p%exchange))return
  call c_f_procpointer(p%exchange,send)
  n=[size(a,1),size(a,2),size(a,3)]-2
  do d=1,3
   if(.not.p%wall(d).or.p%offset(d)/=0)cycle
   do q=1,12
    component=(q+1)/2
    if(q>6)component=(q-5)/2
    if((q<=6.and.component/=d).or.(q>6.and.component==d))call plane(d,2,q,2,0d0)
   enddo
  enddo
  ! Only a phase-aware host may receive a tagged contiguous field buffer.
  layout=1
  if(p%split_fields.and.present(phase).and..not.any(p%wall))layout=phase
  status=send(n(1),n(2),n(3),size(a,4),layout,c_loc(a))
  if(status/=0)return
  ! Apply only the actual global PEC faces, never an internal partition face.
  do d=1,3
   if(.not.p%wall(d))cycle
   do q=1,12
    component=(q+1)/2
    if(q>6)component=(q-5)/2
    if((q<=6.and.component/=d).or.(q>6.and.component==d))then
     if(p%offset(d)==0)then
      call plane(d,2,q,2,0d0);call plane(d,1,q,3,-1d0)
     endif
     if(p%offset(d)+p%core(d)==p%global_dims(d))call plane(d,n(d),q,n(d)-1,0d0)
    else
     if(p%offset(d)==0)call plane(d,1,q,2,1d0)
     if(p%offset(d)+p%core(d)==p%global_dims(d))call plane(d,n(d),q,n(d)-1,1d0)
    endif
   enddo
  enddo
 contains
  subroutine plane(axis,destination,q,source,scale)
   integer,intent(in)::axis,destination,q,source
   real(8),intent(in)::scale
   select case(axis)
   case(1)
    a(destination,:,:,q)=scale*a(source,:,:,q)
   case(2)
    a(:,destination,:,q)=scale*a(:,source,:,q)
   case(3)
    a(:,:,destination,q)=scale*a(:,:,source,q)
   end select
  end subroutine
 end subroutine
end module

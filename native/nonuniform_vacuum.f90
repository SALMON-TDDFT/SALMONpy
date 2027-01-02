! Nonuniform E/H verification with owned dielectric and reciprocal LD states.
! Prescribed electric current and vacuum PML; serial batch checks and owned FDTD states.
module salmonpy_nonuniform_vacuum
 use iso_c_binding
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use fdtd_eh_kernel,only:eh_fd
 use salmonpy_nonuniform_parallel,only:s_grid_parallel,parallel_fields,parallel_owned,parallel_status,parallel_sums,&
  parallel_exchange
 use salmonpy_nonuniform_boundary,only:s_grid_pml,pml_prepare,pml_contains,pml_halo, &
  s_pml_ledger,ledger_prepare,ledger_begin,ledger_electric,ledger_magnetic
 use salmonpy_nonuniform_tensor,only:s_tensor_grid,tensor_input,tensor_prepare,tensor_apply,tensor_solve,tensor_ports
 use salmonpy_nonuniform_tensor_ld,only:s_tensor_ld,tensor_ld_input,tensor_ld_prepare,tensor_ld_matrix,tensor_ld_advance, &
  classify_ld_operator,tensor_cp_input,cp_plus_shift,cp_padding,symmetric_min_eigenvalue,cp_axis_index,cell_slot,expand_ld, &
  cp_value_p,cp_value_j,cp_value_ps,cp_value_js
 use lorentz_drude,only:s_ld_state,ld_allocate,ld_coefficients,ld_store_old,ld_update
 use salmonpy_convergence_kernel,only:sp_local_grid_cfl
 implicit none
 private
 public :: sp_grid_session_save_pipe,sp_grid_tfsf,sp_grid_crystal_substeps
 public::sp_vacuum_grid_check,sp_dielectric_grid_response,sp_ld_grid_response
 public::sp_tensor_grid_response,sp_tensor_ld_grid_response,sp_absorbing_grid_response
 type s_grid_ld
  type(s_ld_state)::state
  integer::nmaterial=0,npole=0
  integer(c_int64_t),allocatable::ids(:)
  real(8),allocatable::wp(:),strength(:,:,:),omega(:,:),gamma(:,:),eps(:,:),m4(:,:),m5(:,:)
  real(8)::heat=0d0,work=0d0,work_error=0d0,relative_work_error=0d0
 end type
 ! Owned continuation: no replay and no process-wide active state.
 type s_incident
  integer::axis=0,sgn,origin,lo(3),hi(3)
  real(8)::pol(6)
  real(8),allocatable::e(:),b(:),ce(:),ch(:),drive(:)
 end type
 type s_grid_continuation
  integer::diagnostic_interval=1 ! runtime control, reapplied on restore
  type(s_incident)::wave
  logical::ready=.false.,tensor_active=.false.
  integer::step=0
  real(8)::length(3),minimum(3),initial_energy,limit,pi
  real(8)::source_work,source_integral,source_scale,source_gauss,budget_scale
  real(8)::stats(24),balance_stats(3),last_history(10),last_material(11),last_source(5),last_balance(7)
  real(8),allocatable::charge(:,:,:)
  logical,allocatable::port_nodes(:,:,:)
  type(s_pml_ledger)::ledger
  real(8),allocatable::f(:,:,:,:)
  real(8),allocatable::co(:,:,:,:)
  real(8),allocatable::one(:,:,:)
  real(8),allocatable::oldh(:,:,:,:)
  real(8),allocatable::h(:,:)
  real(8),allocatable::dual(:,:)
  real(8),allocatable::coord(:,:)
  real(8),allocatable::cb(:)
  real(8),allocatable::ec1(:,:,:,:)
  real(8),allocatable::decay(:,:,:,:)
 end type
 type s_grid_session
  ! Fresh tile only. Never infer inert oscillator state from checkpoint IDs.
  logical::vacuum_tile=.false.
  logical,allocatable::migration_covered(:,:,:)
  type(s_grid_continuation)::continuation
  type(s_tensor_ld)::material
  type(s_grid_pml)::boundary
  integer::dims(3),modes(3),probe(3)
  real(8)::dt
  real(8),allocatable::x(:),y(:),z(:),profile(:)
 end type
 ! The C address refers to this owner. A successful trial can replace
 ! its payload without copying the allocatable simulation arrays again.
 type s_crystal_ports
  integer(c_int),allocatable::nodes(:,:),runs(:,:)
  logical::prepared=.false.
  real(8),allocatable::weights(:,:,:),omega(:),edge_volume(:,:,:),current(:,:,:,:)
 end type
 type s_grid_session_handle
  ! Scratch follows the handle, not the checked trial or serialized state.
  type(s_crystal_ports)::ports
  type(s_grid_session),allocatable::payload
 end type
 public::sp_grid_diagnostic_interval
 public::sp_grid_session_create,sp_grid_session_step,sp_grid_session_close
 public::sp_grid_session_step_current,sp_grid_dipole_current,sp_grid_chi2_axis_current
 public::sp_grid_session_clone,sp_grid_session_assign,sp_grid_predict_fields
 public::sp_grid_session_step_current_fast
 public::sp_grid_session_save,sp_grid_session_load
 public::sp_grid_session_attach_compact
 public::sp_grid_session_attach_overlap,sp_grid_session_attach_reuse,sp_grid_session_attach_tensor
 public::sp_grid_session_crop,sp_grid_session_attach,sp_grid_session_attach_eh
 public::sp_grid_retile_begin,sp_grid_retile_put,sp_grid_retile_finish
 public::sp_grid_tile_axes,sp_grid_session_create_tile,sp_grid_session_storage_bytes
 public::sp_grid_session_create_cp,sp_grid_session_create_tile_cp,sp_grid_session_energy_applicable
 public::sp_grid_cp_plus_eigenvalue

public::sp_grid_session_sample,sp_grid_sample_values,sp_grid_session_crystal_step,sp_grid_session_crystal_protocol
 public::sp_grid_session_crystal_step_performance,sp_grid_session_crystal_performance_protocol
 public::sp_grid_crystal_endpoint_rebase
 public::sp_grid_crystal_history_add,sp_grid_crystal_history_rebase

contains

 subroutine allocate_session(owner,state,ios)
  type(s_grid_session_handle),pointer,intent(out)::owner
  type(s_grid_session),pointer,intent(out)::state
  integer,intent(out)::ios
  nullify(state)
  allocate(owner,stat=ios)
  if(ios/=0)return
  allocate(owner%payload,stat=ios)
  if(ios/=0)then
   deallocate(owner)
   return
  endif
  state=>owner%payload
 end subroutine

 function session_state(handle) result(state)
  type(c_ptr),value::handle
  type(s_grid_session),pointer::state
  type(s_grid_session_handle),pointer::owner
  call c_f_pointer(handle,owner)
  state=>owner%payload
 end function

 integer(c_int) function sp_grid_session_crystal_protocol() bind(C) result(protocol)
  protocol=3
 end function

 ! Aggregate saved scalar histories without replay. Row ordering matches
 ! history(10), material(11), source(5), balance(7). Clock is not additive.
 integer(c_int) function sp_grid_crystal_history_add(nt,first,hist,work,total_hist,total_work) bind(C) result(status)
  integer(c_int),value::nt,first
  real(c_double),intent(in)::hist(33,nt+1),work(2,nt)
  real(c_double),intent(inout)::total_hist(33,nt+1),total_work(2,nt)
  real(8)::v
  integer::n,d
  status=1
  if(nt<0.or.(first/=0.and.first/=1))return
  status=4
  do n=1,nt+1
   do d=1,33
    v=hist(d,n)
    if(.not.ieee_is_finite(v))return
    if(first/=0)then
     total_hist(d,n)=v
    else
     if(.not.ieee_is_finite(total_hist(d,n)))return
     if(d==1)then
      if(v/=total_hist(d,n))return
     else if(d==9.or.d==10.or.d==26.or.d==33)then
      total_hist(d,n)=max(total_hist(d,n),v)
     else
      total_hist(d,n)=total_hist(d,n)+v
     endif
    endif
    if(.not.ieee_is_finite(total_hist(d,n)))return
   enddo
  enddo
  do n=1,nt
   do d=1,2
    v=work(d,n)
    if(.not.ieee_is_finite(v))return
    if(first/=0)then
     total_work(d,n)=v
    else
     if(.not.ieee_is_finite(total_work(d,n)))return
     total_work(d,n)=total_work(d,n)+v
    endif
    if(.not.ieee_is_finite(total_work(d,n)))return
   enddo
  enddo
  status=0
 end function

 ! Rebase bookkeeping on a detached Cartesian candidate. Only global A enters
 ! the Hamiltonian; its saved offset is placed on the unique node owner.
 ! Past work is a global prefix on rank zero, not a new spatial attribution.
 integer(c_int) function sp_grid_crystal_history_rebase(handle,np,indices,global_a,nt,reporter, &
   global_work,local_a,local_e,local_work) bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),value::np,nt,reporter
  integer(c_int),intent(in)::indices(3,np)
  real(c_double),intent(in)::global_a(3,np),global_work(2,nt)
  real(c_double),intent(out)::local_a(3,np),local_e(3,np),local_work(2,nt)
  integer::n,d
  status=sp_grid_crystal_endpoint_rebase(handle,np,indices,global_a,nt,local_a,local_e)
  if(status/=0)return
  status=1
  local_work=0d0
  do n=1,nt
   do d=1,2
    if(.not.ieee_is_finite(global_work(d,n)))return
    if(reporter/=0)local_work(d,n)=global_work(d,n)
   enddo
  enddo
  status=0
 end function

 ! Restart images retain the absolute clock but no analysis work array.
 integer(c_int) function sp_grid_crystal_endpoint_rebase(handle,np,indices,global_a,nt,local_a,local_e) bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),value::np,nt
  integer(c_int),intent(in)::indices(3,np)
  real(c_double),intent(in)::global_a(3,np)
  real(c_double),intent(out)::local_a(3,np),local_e(3,np)
  type(s_grid_session),pointer::t
  integer::p,d,side,q,ix(3),edge(3)
  real(8)::left,right,w,v
  status=1
  if(.not.c_associated(handle).or.np<1.or.nt<0)return
  t=>session_state(handle)
  if(.not.t%continuation%ready.or.t%continuation%step/=nt)return
  if(t%material%solve%grid%parallel%active)return
  local_a=0d0;local_e=0d0
  do p=1,np
   ix=indices(:,p)
   do d=1,3
    if(.not.ieee_is_finite(global_a(d,p)))return
   enddo
   if(all(ix>=2).and.all(ix<=t%dims-1))local_a(:,p)=global_a(:,p)
   if(any(ix<1).or.any(ix>t%dims))cycle
   do d=1,3
    left=t%continuation%h(ix(d)-1,d);right=t%continuation%h(ix(d),d)
    do side=1,2
     edge=ix;edge(d)=ix(d)+side-2
     if(any(edge<2).or.any(edge>t%dims-1))cycle
     w=right/(left+right)
     if(side==2)w=left/(left+right)
     q=2*d-1
     v=t%continuation%f(edge(1),edge(2),edge(3),q)+t%continuation%f(edge(1),edge(2),edge(3),q+1)
     local_e(d,p)=local_e(d,p)+w*v
    enddo
    if(.not.ieee_is_finite(local_e(d,p)))return
   enddo
  enddo
  status=0
 end function

 ! Collocated crystal ports: interpolation and volume-weighted transpose injection.
 ! indices are one-based Yee nodes, away from boundaries; each crystal occupies
 ! its dual node volume. No constitutive material may overlap its six E edges.
 integer(c_int) function sp_grid_session_crystal_performance_protocol() bind(C) result(value)
  value=1
 end function
 integer(c_int) function sp_grid_session_crystal_step(handle,np,indices,jpoint,advance,sample, &
   electric,volumes,work,history,material_history,source_history,balance_history,final) bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),value::np,advance
  integer(c_int),intent(in)::indices(3,np)
  real(c_double),intent(in)::jpoint(3,np)
  real(c_double),value::sample
  real(c_double),intent(out)::electric(3,np),volumes(np),work(2)
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7),final(*)
  status=crystal_step_impl(handle,np,indices,jpoint,advance,sample,electric,volumes,work,history, &
   material_history,source_history,balance_history,final,.true.,.true.)
 end function
 integer(c_int) function sp_grid_session_crystal_step_performance(handle,np,indices,jpoint,advance,sample, &
   electric,volumes,work,history,material_history,source_history,balance_history,final) bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),value::np,advance
  integer(c_int),intent(in)::indices(3,np)
  real(c_double),intent(in)::jpoint(3,np)
  real(c_double),value::sample
  real(c_double),intent(out)::electric(3,np),volumes(np),work(2)
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7),final(*)
  status=crystal_step_impl(handle,np,indices,jpoint,advance,sample,electric,volumes,work,history, &
   material_history,source_history,balance_history,final,advance==0,.true.)
 end function
 ! One electronic interval without intermediate field observers. The caller
 ! owns scratch and history rows. Keep all numerical halo exchanges in order.
 integer(c_int) function sp_grid_crystal_substeps(handle,np,indices,n,linear,now,prior,samples, &
   integral,scratch,electric,volumes,rows,final,active) bind(C) result(status)
  use salmonpy_macroscopic_fields,only:sp_field_history_mix
  type(c_ptr),value::handle
  integer(c_int),value::np,n,linear
  integer(c_int),intent(in)::indices(3,np)
  integer(c_int),intent(out)::active
  real(c_double),intent(in)::now(3,np),prior(3,np),samples(n)
  real(c_double),intent(inout)::integral(3,np)
  real(c_double),intent(out)::scratch(3,np,3),electric(3,np),volumes(np),rows(35,n),final(*)
  type(s_grid_session),pointer::t
  integer::s
  real(c_double)::dt
  active=0;status=1
  if(.not.c_associated(handle).or.np<1.or.n<1.or.n>32)return
  t=>session_state(handle)
  dt=t%dt
  scratch(:,:,3)=0d0
  if(linear==0)scratch(:,:,1)=now
  do s=1,n
   active=s
   if(linear/=0)then
    status=sp_field_history_mix(np,(s-.5d0)/n,0,now,now,prior,scratch(:,:,1))
    if(status/=0)return
   endif
   status=crystal_step_impl(handle,np,indices,scratch(:,:,1),1,samples(s),electric,volumes, &
     rows(34:35,s),rows(1:10,s),rows(11:21,s),rows(22:26,s),rows(27:33,s),final,.false.,s==n)
   if(status/=0)return
   status=sp_field_history_mix(np,-dt,0,integral,electric,scratch(:,:,3),scratch(:,:,2))
   if(status/=0)return
   integral=scratch(:,:,2)
  enddo
 end function
 integer(c_int) function sp_grid_diagnostic_interval(handle,stride) bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),value::stride
  type(s_grid_session),pointer::state
  status=1
  if(.not.c_associated(handle).or.stride<1)return
  state=>session_state(handle)
  state%continuation%diagnostic_interval=stride
  status=0
 end function

 subroutine move_ledger(src,dst)
  type(s_pml_ledger),intent(inout)::src,dst
  dst%work=src%work
  call move_alloc(src%electric,dst%electric)
  call move_alloc(src%magnetic,dst%magnetic)
  call move_alloc(src%previous,dst%previous)
 end subroutine

 subroutine reset_ports(handle)
  type(c_ptr),value::handle
  type(s_grid_session_handle),pointer::owner
  call c_f_pointer(handle,owner)
  owner%ports=s_crystal_ports()
 end subroutine

 subroutine prepare_ports(port,t,np,indices,status)
  type(s_crystal_ports),intent(inout)::port
  type(s_grid_session),intent(in)::t
  integer(c_int),intent(in)::np,indices(3,np)
  integer(c_int),intent(out)::status
  integer::ios,p,d,a,side,ix(3),edge(3)
  real(8)::left,right,ve
  status=0
  if(allocated(port%nodes))then
   if(size(port%nodes,2)==np)then
    if(all(port%nodes==indices))return
   else
    deallocate(port%nodes,port%weights,port%omega,port%edge_volume)
   endif
  endif
  if(.not.allocated(port%nodes))then
   allocate(port%nodes(3,np),port%weights(2,3,np),port%omega(np),port%edge_volume(2,3,np),stat=ios)
   if(ios/=0)then
    port=s_crystal_ports()
    status=2
    return
   endif
  endif
  port%prepared=.false.
  if(allocated(port%runs))deallocate(port%runs)
  port%nodes=indices
  port%omega=0d0
  do p=1,np
   ix=indices(:,p)
   if(any(ix<1).or.any(ix>t%dims))cycle
   port%omega(p)=product([t%continuation%dual(ix(1),1), &
    t%continuation%dual(ix(2),2),t%continuation%dual(ix(3),3)])
   do d=1,3
    left=t%continuation%h(ix(d)-1,d);right=t%continuation%h(ix(d),d)
    port%weights(:,d,p)=[right,left]/(left+right)
    do side=1,2
     edge=ix;edge(d)=ix(d)+side-2
     if(any(edge<1).or.any(edge>t%dims))cycle
     ve=t%continuation%h(edge(d),d)
     do a=1,3
      if(a/=d)ve=ve*t%continuation%dual(edge(a),a)
     enddo
     ! Preserve the division after multiplying by the instantaneous current.
     port%edge_volume(side,d,p)=ve
    enddo
   enddo
  enddo
 end subroutine

 ! Build disjoint x intervals in the original k,j,i traversal order.
 ! Reuse the deposit buffer as a temporary mask. A nonzero edge also
 ! contributes to div J at its successor, including the periodic wrap.
 subroutine prepare_runs(port,t)
  type(s_crystal_ports),intent(inout)::port
  type(s_grid_session),intent(in)::t
  integer::i,j,k,d,p,side,ix(3),pass,first,ios,nx,ny,nz
  integer(c_int64_t)::idx,n,used
  if(port%prepared)return
  nx=t%dims(1);ny=t%dims(2);nz=t%dims(3)
  associate(mask=>port%current(:,:,:,1))
   mask=0d0
   idx=0
   do d=1,3
    do k=1,nz
     do j=1,ny
      do i=1,nx
       idx=idx+1
       if(t%profile(idx)==0d0)cycle
       ix=[i,j,k]
       mask(i,j,k)=1d0
       ix(d)=mod(ix(d),t%dims(d))+1
       mask(ix(1),ix(2),ix(3))=1d0
      enddo
     enddo
    enddo
   enddo
   do p=1,size(port%omega)
    if(port%omega(p)==0d0)cycle
    do d=1,3
     do side=1,2
      ix=port%nodes(:,p);ix(d)=ix(d)+side-2
      if(ix(d)<1)cycle
      mask(ix(1),ix(2),ix(3))=1d0
      ix(d)=mod(ix(d),t%dims(d))+1
      mask(ix(1),ix(2),ix(3))=1d0
     enddo
    enddo
   enddo
   do pass=1,2
    n=0;used=0
    do k=1,nz
     do j=1,ny
      i=1
      do while(i<=nx)
       if(mask(i,j,k)==0d0)then
        i=i+1
        cycle
       endif
       first=i
       do while(i<=nx)
        if(mask(i,j,k)==0d0)exit
        i=i+1
       enddo
       n=n+1;used=used+(i-first)
       if(pass==2)port%runs(:,n)=[first,i-1,j,k]
      enddo
     enddo
    enddo
    ! Above half coverage prefer a contiguous scan without an index.
    if(pass==2.or.used>size(mask,kind=c_int64_t)/2)exit
    allocate(port%runs(4,n),stat=ios)
    if(ios/=0)exit ! Dense traversal also handles an unavailable index.
   enddo
  end associate
  port%current=0d0
  port%prepared=.true.
 end subroutine

 pure subroutine source_span(runs,r,nx,ny,lo,hi,j,k)
  integer(c_int),optional,intent(in)::runs(:,:)
  integer(c_int64_t),intent(in)::r
  integer,intent(in)::nx,ny
  integer,intent(out)::lo,hi,j,k
  if(present(runs))then
   lo=runs(1,r);hi=runs(2,r);j=runs(3,r);k=runs(4,r)
  else
   lo=1;hi=nx;j=int(mod(r-1,int(ny,c_int64_t)))+1;k=int((r-1)/ny)+1
  endif
 end subroutine

 integer(c_int) function crystal_step_impl(handle,np,indices,jpoint,advance,sample, &
   electric,volumes,work,history,material_history,source_history,balance_history,final,checked,export_fields) result(status)
  type(c_ptr),value::handle
  integer(c_int),value::np,advance
  integer(c_int),intent(in)::indices(3,np)
  real(c_double),intent(in)::jpoint(3,np)
  real(c_double),value::sample
  real(c_double),intent(out)::electric(3,np),volumes(np),work(2)
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7),final(*)
  logical,intent(in)::checked,export_fields
  type(s_grid_session),pointer::t
  type(s_grid_session_handle),pointer::owner
  real(8)::ve,value,oldvalue,pointwork,gridwork,position(3)
  integer::p,d,q,a,ix(3),edge(3),side,ios,nx,ny,nz
  integer(c_int64_t)::nexport,r,nruns
  integer::lo,hi
  status=1;work=0d0
  if(.not.c_associated(handle).or.np<1.or.(advance/=0.and.advance/=1))return
  if(checked)then
   if(.not.ieee_is_finite(sample))return
  endif
  call c_f_pointer(handle,owner)
  t=>owner%payload
  if(.not.t%continuation%ready)return
  ! Local indices include one halo. Deposit shared halo sources, but sample
  ! and measure work on owned E edges only. The host sums sparse endpoint data.
  nx=t%dims(1);ny=t%dims(2);nz=t%dims(3)
  call prepare_ports(owner%ports,t,np,indices,status)
  call parallel_status(t%material%solve%grid%parallel,status)
  if(status/=0)return
  associate(weights=>owner%ports%weights,omega=>owner%ports%omega)
  electric=0d0;volumes=0d0
  status=1
  port_validation:block
  do p=1,np
   ix=indices(:,p)
   if(any(ix<1).or.any(ix>t%dims))cycle
   if(parallel_owned(t%material%solve%grid%parallel,ix))volumes(p)=omega(p)
   do d=1,3
    if(checked)then
     if(.not.ieee_is_finite(jpoint(d,p)))exit port_validation
    endif
    do side=1,2
     edge=ix;edge(d)=ix(d)+side-2
     if(any(edge<1).or.any(edge>t%dims))cycle
     position=[t%continuation%coord(edge(1),1),t%continuation%coord(edge(2),2), &
      t%continuation%coord(edge(3),3)]
     position(d)=position(d)+.5d0*t%continuation%h(edge(d),d)
     if(checked)then
      if(pml_contains(t%boundary,position))exit port_validation
     endif
     ! The material identifier is component-specific, including CP models.
     if(checked)then
      if(t%material%solve%grid%owner(d,edge(1),edge(2),edge(3))/=0)exit port_validation
     endif
     if(.not.parallel_owned(t%material%solve%grid%parallel,edge))cycle
     q=2*d-1
     value=t%continuation%f(edge(1),edge(2),edge(3),q)+t%continuation%f(edge(1),edge(2),edge(3),q+1)
     electric(d,p)=electric(d,p)+weights(side,d,p)*value
    enddo
   enddo
  enddo
  status=0
  end block port_validation
  call parallel_status(t%material%solve%grid%parallel,status)
  if(status/=0.or.advance==0)return
  status=0
  if(.not.allocated(owner%ports%current))then
   allocate(owner%ports%current(nx,ny,nz,3),stat=ios)
   if(ios/=0)status=2
  endif
  call parallel_status(t%material%solve%grid%parallel,status)
  if(status/=0)return
  call prepare_runs(owner%ports,t)
  associate(current=>owner%ports%current)
  nruns=int(ny,c_int64_t)*nz
  if(allocated(owner%ports%runs))then
   nruns=size(owner%ports%runs,2,kind=c_int64_t)
   do r=1,nruns
    call source_span(owner%ports%runs,r,nx,ny,lo,hi,side,a)
    current(lo:hi,side,a,:)=0d0
   enddo
  else
   current=0d0
  endif
  do p=1,np
   ix=indices(:,p)
   if(omega(p)==0d0)cycle
   do d=1,3
    do side=1,2
     edge=ix;edge(d)=ix(d)+side-2
     if(any(edge<1).or.any(edge>t%dims))cycle
     ve=owner%ports%edge_volume(side,d,p)
     current(edge(1),edge(2),edge(3),d)=current(edge(1),edge(2),edge(3),d)+ &
      omega(p)*weights(side,d,p)*jpoint(d,p)/ve
    enddo
   enddo
  enddo
  if(checked)then
   status=step_ports(handle,sample,size(current,kind=c_int64_t),current, &
    history,material_history,source_history,balance_history,final,owner%ports%runs)
  else
   status=step_ports_fast(handle,sample,size(current,kind=c_int64_t),current, &
    history,material_history,source_history,balance_history,owner%ports%runs,.not.export_fields)
   if(status==0.and.export_fields)then
    nexport=12_c_int64_t*nx*ny*nz
    final(1:nexport)=reshape(t%continuation%f(1:nx,1:ny,1:nz,1:12),[nexport])
   endif
  endif
  if(status/=0)return
  t=>session_state(handle)
  pointwork=0d0;gridwork=0d0
  do p=1,np
   ix=indices(:,p)
   if(omega(p)==0d0)cycle
   do d=1,3
    oldvalue=electric(d,p);electric(d,p)=0d0;q=2*d-1
    do side=1,2
     edge=ix;edge(d)=ix(d)+side-2
     if(any(edge<1).or.any(edge>t%dims))cycle
     if(.not.parallel_owned(t%material%solve%grid%parallel,edge))cycle
     value=t%continuation%f(edge(1),edge(2),edge(3),q)+t%continuation%f(edge(1),edge(2),edge(3),q+1)
     electric(d,p)=electric(d,p)+weights(side,d,p)*value
    enddo
    pointwork=pointwork+t%dt*omega(p)*jpoint(d,p)*.5d0*(oldvalue+electric(d,p))
   enddo
  enddo
  do d=1,3
   q=2*d-1
   do r=1,nruns
   call source_span(owner%ports%runs,r,nx,ny,lo,hi,side,a)
   do p=lo,hi
    if(current(p,side,a,d)==0d0)cycle
    ix=[p,side,a]
    if(.not.parallel_owned(t%material%solve%grid%parallel,ix))cycle
    ve=t%continuation%h(ix(d),d)
    do ios=1,3
     if(ios/=d)ve=ve*t%continuation%dual(ix(ios),ios)
    enddo
    value=t%continuation%f(p,side,a,q)+t%continuation%f(p,side,a,q+1)
    ! session_run captured the same pre-update E, before any halo exchange.
    oldvalue=t%material%solve%old(d,p,side,a)
    gridwork=gridwork+t%dt*ve*current(p,side,a,d)*.5d0*(oldvalue+value)
   enddo
   enddo
  enddo
  work=[pointwork,gridwork]
  end associate
  end associate
 end function

 ! Read-only E/H observation at common positions and integer field step n.
 ! E is stored at n; H is the average of n-1/2 and n+1/2.
 integer(c_int) function sp_grid_session_sample(handle,npoint,points,electric,magnetic) bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),value::npoint
  real(c_double),intent(in)::points(3,npoint)
  real(c_double),intent(out)::electric(3,npoint),magnetic(3,npoint)
  type(s_grid_session),pointer::state
  status=1
  if(.not.c_associated(handle).or.npoint<0)return
  state=>session_state(handle)
  if(.not.state%continuation%ready)return
  status=grid_sample_values(state%dims,state%continuation%coord,state%continuation%h, &
   state%continuation%f,state%continuation%oldh,npoint,points,electric,magnetic)
 end function

 ! Array entry for independent field providers and affine interpolation checks.
 integer(c_int) function sp_grid_sample_values(nx,ny,nz,x,y,z,f,oldh,npoint, &
   points,electric,magnetic) bind(C) result(status)
  integer(c_int),value::nx,ny,nz,npoint
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),points(3,npoint)
  real(c_double),intent(in)::f(0:nx+1,0:ny+1,0:nz+1,12),oldh(0:nx+1,0:ny+1,0:nz+1,3)
  real(c_double),intent(out)::electric(3,npoint),magnetic(3,npoint)
  real(8),allocatable::coord(:,:),h(:,:)
  integer::maximum,d,i,ios,dims(3)
  status=1
  if(min(nx,ny,nz)<1.or.npoint<0)return
  dims=[nx,ny,nz];maximum=maxval(dims)
  allocate(coord(maximum+1,3),h(0:maximum+1,3),stat=ios)
  status=2
  if(ios/=0)return
  coord=0d0;h=0d0
  coord(:nx+1,1)=x;coord(:ny+1,2)=y;coord(:nz+1,3)=z
  status=1
  do d=1,3
   do i=1,dims(d)+1
    if(.not.ieee_is_finite(coord(i,d)))return
   enddo
   do i=1,dims(d)
    h(i,d)=coord(i+1,d)-coord(i,d)
    if(.not.ieee_is_finite(h(i,d)).or.h(i,d)<=0d0)return
   enddo
   h(0,d)=h(dims(d),d);h(dims(d)+1,d)=h(1,d)
  enddo
  status=grid_sample_values(dims,coord,h,f,oldh,npoint,points,electric,magnetic)
 end function

 integer function grid_sample_values(dims,coord,h,f,oldh,np,points,electric,magnetic) result(status)
  integer,intent(in)::dims(3),np
  real(8),intent(in)::coord(:,:),h(0:,:),f(0:,0:,0:,:),oldh(0:,0:,0:,:),points(3,np)
  real(8),intent(out)::electric(3,np),magnetic(3,np)
  integer::p,d,a,part,index(3),lo,hi,mid,bits(3),i,j,k,ix(3),q
  real(8)::w(3),fraction(3),left,right,center,value,weight
  status=1
  do p=1,np
   do a=1,3
    if(.not.ieee_is_finite(points(a,p)))return
    if(points(a,p)<coord(1,a).or.points(a,p)>coord(dims(a)+1,a))return
   enddo
  enddo
  do p=1,np
   do part=1,2
    do d=1,3
     do a=1,3
      center=0d0
      if((part==1.and.a==d).or.(part==2.and.a/=d))center=.5d0
      lo=0;hi=dims(a)+1
      do while(hi-lo>1)
       mid=(lo+hi)/2
       if(sample_coordinate(coord(:,a),h(:,a),mid,center)<=points(a,p))then
        lo=mid
       else
        hi=mid
       endif
      enddo
      left=sample_coordinate(coord(:,a),h(:,a),lo,center)
      right=sample_coordinate(coord(:,a),h(:,a),hi,center)
      if(.not.ieee_is_finite(left).or..not.ieee_is_finite(right))return
      if(right<=left)return
      index(a)=lo;w(a)=(points(a,p)-left)/(right-left)
     enddo
     value=0d0
     do k=0,1
     do j=0,1
     do i=0,1
      bits=[i,j,k];ix=index+bits;fraction=1d0-w
      do a=1,3
       if(bits(a)==1)fraction(a)=w(a)
      enddo
      weight=product(fraction)
      q=2*d-1
      if(part==1)then
       value=value+weight*(f(ix(1),ix(2),ix(3),q)+f(ix(1),ix(2),ix(3),q+1))
      else
       q=q+6
       value=value+weight*.5d0*(oldh(ix(1),ix(2),ix(3),d)+ &
        f(ix(1),ix(2),ix(3),q)+f(ix(1),ix(2),ix(3),q+1))
      endif
     enddo
     enddo
     enddo
     if(.not.ieee_is_finite(value))return
     if(part==1)then
      electric(d,p)=value
     else
      magnetic(d,p)=value
     endif
    enddo
   enddo
  enddo
  status=0
 end function

 real(8) function sample_coordinate(axis,h,i,center) result(value)
  real(8),intent(in)::axis(:),h(0:),center
  integer,intent(in)::i
  if(i==0)then
   value=axis(1)-h(0)+center*h(0)
  else
   value=axis(i)+center*h(i)
  endif
 end function

 ! Direct stream format: contains owned arrays, never addresses or derived-type padding.
 integer(c_int) function sp_grid_session_save_pipe() bind(C)
   sp_grid_session_save_pipe=1
 end function

 ! The owned tile begins at local index 2. The replicated line follows
 ! propagation, with E at faces and H halfway along each primal interval.
 integer(c_int) function sp_grid_tfsf(handle,ng,off,axis,sgn,m,pol,width,nt,drive) bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),value::axis,sgn,m,nt
  integer(c_int),intent(in)::ng(3),off(3)
  real(c_double),intent(in)::pol(3),width(*),drive(nt)
  type(s_grid_session),pointer::state
  integer::i,j,last,ios
  real(8)::prev,dx,cdt,k(3)
  status=1
  if(.not.c_associated(handle).or.axis<1.or.axis>3.or.abs(sgn)/=1.or.nt<1)return
  state=>session_state(handle)
  if(state%continuation%step/=0.or.state%continuation%wave%axis/=0)return
  if(m<2.or.any(m>(ng-2)/2).or.any(width(1:ng(axis))<=0d0).or.pol(axis)/=0d0)return
  if(any(off<0).or.any(off+state%dims-2>ng).or.any(state%profile/=0d0))return
  if(.not.all(ieee_is_finite(drive)).or..not.all(ieee_is_finite(width(1:ng(axis)))))return
  if(.not.all(ieee_is_finite(pol)).or.ng(axis)>huge(last)-nt/2-6)return
  last=ng(axis)-2*m+5+nt/2
  associate(w=>state%continuation%wave)
   allocate(w%e(0:last),w%b(0:last),w%ce(0:last),w%ch(0:last),w%drive(nt),stat=ios)
   status=2
   if(ios/=0)return
   w%axis=axis;w%sgn=sgn;w%lo=m+2-off;w%hi=ng-m+1-off
   w%origin=merge(w%lo(axis),w%hi(axis),sgn>0)
   k=0d0;k(axis)=sgn
   w%pol(1:3)=pol;w%pol(4:6)=cshift(k,1)*cshift(pol,2)-cshift(k,2)*cshift(pol,1)
   w%e=0d0;w%b=0d0;w%drive=drive
   cdt=137.035999084d0*state%dt
   prev=0d0
   do i=0,last
    j=merge(m-1+i,ng(axis)-m+1-i,sgn>0)
    dx=width(max(1,min(ng(axis),j)))
    w%ch(i)=cdt/dx;w%ce(i)=cdt/(.5d0*(prev+dx))
    prev=dx
   enddo
  end associate
  status=0
 end function
 integer(c_int) function sp_grid_session_save(handle,path) bind(C) result(status)
  type(c_ptr),value::handle
  character(c_char),intent(in)::path(*)
  type(s_grid_session),pointer::state
  character(:),allocatable::filename
  integer::u,ios,closed
  status=1
  if(.not.c_associated(handle))return
  call checkpoint_path(path,filename,status)
  if(status/=0)return
  state=>session_state(handle)
  if(state%continuation%wave%axis/=0)then
   status=1;return
  endif
  if(index(filename,'@pipe:')==1)then
    ios=1
    if(len_trim(filename)>6)then
      if(verify(trim(filename(7:)),'0123456789')==0)then
        open(newunit=u,file='/dev/fd/'//trim(filename(7:)),access='stream', &
             form='unformatted',status='old',action='write',iostat=ios)
      endif
    endif
  else
    open(newunit=u,file=filename,access='stream',form='unformatted',status='new',action='write',iostat=ios)
  endif
  status=6
  if(ios/=0)return
  call session_io(u,state,.true.,ios)
  close(u,iostat=closed)
  if(ios==0.and.closed==0)status=0
 end function
 integer(c_int) function sp_grid_session_load(path,nfinal,handle,info,dt, &
   history,mat,src,bal,final) bind(C) result(status)
  character(c_char),intent(in)::path(*)
  integer(c_int64_t),value::nfinal
  type(c_ptr),intent(out)::handle
  integer(c_int),intent(out)::info(7)
  real(c_double),intent(out)::dt,history(10),mat(11),src(5),bal(7),final(*)
  type(s_grid_session),pointer::state
  type(s_grid_session_handle),pointer::owner
  character(:),allocatable::filename
  integer::u,ios,closed,i,j,k,q
  integer(c_int64_t)::count,offset
  handle=c_null_ptr;status=1
  call checkpoint_path(path,filename,status)
  if(status/=0)return
  open(newunit=u,file=filename,access='stream',form='unformatted',status='old',action='read',iostat=ios)
  status=6
  if(ios/=0)return
  call allocate_session(owner,state,ios)
  if(ios/=0)then
   close(u,iostat=closed);status=2;return
  endif
  call session_io(u,state,.false.,ios)
  close(u,iostat=closed)
  if(ios/=0.or.closed/=0)then
   deallocate(owner);return
  endif
  status=1;count=12
  do i=1,3
   if(state%dims(i)<2.or.state%dims(i)>huge(1)-2)exit
   if(state%dims(i)>huge(count)/count)exit
   count=count*state%dims(i)
  enddo
  if(i/=4.or.count/=nfinal)then
   deallocate(owner);return
  endif
  if(.not.session_layout(state))then
   deallocate(owner);return
  endif
  offset=0
  do q=1,12
  do k=1,state%dims(3)
  do j=1,state%dims(2)
  do i=1,state%dims(1)
   offset=offset+1;final(offset)=state%continuation%f(i,j,k,q)
  enddo
  enddo
  enddo
  enddo
  info=[state%dims,state%continuation%step,state%probe];dt=state%dt
  history=state%continuation%last_history;mat=state%continuation%last_material
  src=state%continuation%last_source;bal=state%continuation%last_balance
  handle=c_loc(owner);status=0
 end function
 subroutine checkpoint_path(path,filename,status)
  character(c_char),intent(in)::path(*)
  character(:),allocatable,intent(out)::filename
  integer,intent(out)::status
  character(4096)::buffer
  integer::i
  status=1;buffer=''
  do i=1,len(buffer)
   if(path(i)==c_null_char)exit
   buffer(i:i)=path(i)
  enddo
  if(i<2.or.i>len(buffer))return
  filename=buffer(:i-1);status=0
 end subroutine
 subroutine session_io(u,t,writing,ios)
  integer,intent(in)::u
  type(s_grid_session),intent(inout)::t
  logical,intent(in)::writing
  integer,intent(out)::ios
  character(32)::magic,tail
  integer(c_int64_t)::position,bytes
  ios=0;magic='SALMONPY_COORDINATE_FDTD_STATE_1';tail='SALMONPY_COORDINATE_FDTD_END_1'
  if(writing)then
   write(u,iostat=ios)magic
  else
   read(u,iostat=ios)magic
   if(magic/='SALMONPY_COORDINATE_FDTD_STATE_1')ios=1
  endif
  if(ios/=0)return
  if(writing)then
   write(u,iostat=ios)t%dims,t%modes,t%probe,t%dt,t%continuation%ready,t%continuation%tensor_active, &
    t%continuation%step,t%continuation%length,t%continuation%minimum,t%continuation%initial_energy, &
    t%continuation%limit,t%continuation%pi,t%continuation%source_work,t%continuation%source_integral, &
    t%continuation%source_scale,t%continuation%source_gauss,t%continuation%budget_scale,t%continuation%stats, &
    t%continuation%balance_stats,t%continuation%last_history,t%continuation%last_material, &
    t%continuation%last_source,t%continuation%last_balance,t%continuation%ledger%work,t%material%nm, &
    t%material%np,t%material%dt,t%material%energy,t%material%heat,t%material%work,t%material%work_error, &
    t%material%factor_error,t%material%solve%lower_bound,t%material%solve%rtol,t%material%solve%max_residual, &
    t%material%solve%port_stats,t%material%solve%maxiter,t%material%solve%iterations, &
    t%material%solve%budget_hits,t%material%solve%grid%dims,t%material%solve%grid%diagonal_only, &
    t%material%solve%grid%constant,t%boundary%thickness,t%boundary%order,t%boundary%reflection,t%boundary%lower, &
    t%boundary%upper,t%boundary%wall,t%boundary%active,t%boundary%stats
  else
   read(u,iostat=ios)t%dims,t%modes,t%probe,t%dt,t%continuation%ready,t%continuation%tensor_active, &
    t%continuation%step,t%continuation%length,t%continuation%minimum,t%continuation%initial_energy, &
    t%continuation%limit,t%continuation%pi,t%continuation%source_work,t%continuation%source_integral, &
    t%continuation%source_scale,t%continuation%source_gauss,t%continuation%budget_scale,t%continuation%stats, &
    t%continuation%balance_stats,t%continuation%last_history,t%continuation%last_material, &
    t%continuation%last_source,t%continuation%last_balance,t%continuation%ledger%work,t%material%nm, &
    t%material%np,t%material%dt,t%material%energy,t%material%heat,t%material%work,t%material%work_error, &
    t%material%factor_error,t%material%solve%lower_bound,t%material%solve%rtol,t%material%solve%max_residual, &
    t%material%solve%port_stats,t%material%solve%maxiter,t%material%solve%iterations, &
    t%material%solve%budget_hits,t%material%solve%grid%dims,t%material%solve%grid%diagonal_only, &
    t%material%solve%grid%constant,t%boundary%thickness,t%boundary%order,t%boundary%reflection,t%boundary%lower, &
    t%boundary%upper,t%boundary%wall,t%boundary%active,t%boundary%stats
  endif
  if(ios/=0)return
  call checkpoint_real_1(u,t%x,writing,ios)
  call checkpoint_real_1(u,t%y,writing,ios)
  call checkpoint_real_1(u,t%z,writing,ios)
  call checkpoint_real_1(u,t%profile,writing,ios)
  call checkpoint_real_1(u,t%continuation%cb,writing,ios)
  call checkpoint_real_2(u,t%continuation%h,writing,ios)
  call checkpoint_real_2(u,t%continuation%dual,writing,ios)
  call checkpoint_real_2(u,t%continuation%coord,writing,ios)
  call checkpoint_real_3(u,t%continuation%charge,writing,ios)
  call checkpoint_real_3(u,t%continuation%one,writing,ios)
  call checkpoint_real_4(u,t%continuation%f,writing,ios)
  call checkpoint_real_4(u,t%continuation%co,writing,ios)
  call checkpoint_real_4(u,t%continuation%oldh,writing,ios)
  call checkpoint_real_4(u,t%continuation%ec1,writing,ios)
  call checkpoint_real_4(u,t%continuation%decay,writing,ios)
  ! Preserve the scratch descriptor on disk without allocating a second E.
  block
   integer::flag,bounds(2,4)
   flag=1;bounds(1,:)=1;bounds(2,:)=[3,t%dims]
   call checkpoint_layout(u,writing,bounds,flag,ios,.true.,8)
   if(ios==0.and.(flag/=1.or.any(bounds(1,:)/=1).or.any(bounds(2,:)/=[3,t%dims])))ios=1
  end block
  call checkpoint_logical_3(u,t%continuation%port_nodes,writing,ios)
  call checkpoint_real_4(u,t%continuation%ledger%electric,writing,ios)
  call checkpoint_real_4(u,t%continuation%ledger%magnetic,writing,ios)
  call checkpoint_real_4(u,t%continuation%ledger%previous,writing,ios)
  call checkpoint_real_3(u,t%material%background,writing,ios)
  call checkpoint_real_3(u,t%material%plus,writing,ios)
  call checkpoint_real_3(u,t%material%minus,writing,ios)
  if(.not.writing.and.ios==0)call classify_ld_operator(t%material)
  call checkpoint_real_3(u,t%material%rootdiag,writing,ios)
  call checkpoint_real_4(u,t%material%factor,writing,ios)
  call checkpoint_real_2(u,t%material%omega,writing,ios)
  call checkpoint_real_2(u,t%material%gamma,writing,ios)
  call checkpoint_real_2(u,t%material%a,writing,ios)
  call checkpoint_real_2(u,t%material%b,writing,ios)
  call checkpoint_real_2(u,t%material%c,writing,ios)
  if(.not.writing.and.allocated(t%material%ld_cells))deallocate(t%material%ld_cells)
  if(writing.and.allocated(t%material%ld_cells))then
   call write_packed_ld(u,t%material,ios)
  else
   call checkpoint_real_6(u,t%material%u,writing,ios)
   call checkpoint_real_6(u,t%material%v,writing,ios)
   call checkpoint_real_6(u,t%material%us,writing,ios)
   call checkpoint_real_6(u,t%material%vs,writing,ios)
  endif
  call checkpoint_real_4(u,t%material%polarization,writing,ios)
  call checkpoint_real_4(u,t%material%current,writing,ios)
  call checkpoint_real_4(u,t%material%oldcurrent,writing,ios)
  call checkpoint_real_4(u,t%material%predictor,writing,ios)
  call checkpoint_real_4(u,t%material%diag_bg,writing,ios)
  call checkpoint_real_4(u,t%material%diag_plus,writing,ios)
  call checkpoint_real_4(u,t%material%diag_minus,writing,ios)
  call checkpoint_real_4(u,t%material%solve%old,writing,ios,workspace=.true.)
  call checkpoint_real_4(u,t%material%solve%pred,writing,ios,workspace=.true.)
  call checkpoint_real_4(u,t%material%solve%b,writing,ios,workspace=.true.)
  call checkpoint_real_4(u,t%material%solve%r,writing,ios,workspace=.true.)
  call checkpoint_real_4(u,t%material%solve%z,writing,ios,workspace=.true.)
  call checkpoint_real_4(u,t%material%solve%p,writing,ios,workspace=.true.)
  call checkpoint_real_4(u,t%material%solve%ap,writing,ios,workspace=.true.)
  call checkpoint_real_4(u,t%material%solve%x,writing,ios)
  call checkpoint_real_4(u,t%material%solve%displacement,writing,ios)
  call checkpoint_real_5(u,t%material%solve%grid%coefficient,writing,ios)
  call checkpoint_real_4(u,t%material%solve%grid%weight,writing,ios)
  call checkpoint_real_4(u,t%material%solve%grid%diag,writing,ios)
  call checkpoint_real_3(u,t%material%solve%grid%volume,writing,ios)
  call checkpoint_real_3(u,t%material%solve%grid%model_matrix,writing,ios)
  call checkpoint_integer_4(u,t%material%solve%grid%owner,writing,ios)
  call checkpoint_real_3(u,t%boundary%factor,writing,ios)
  call checkpoint_real_3(u,t%boundary%decay,writing,ios)
  call checkpoint_real_3(u,t%boundary%rate,writing,ios)
  if(ios/=0)return
  if(writing)then
   write(u,iostat=ios)tail
   ! ncp=0 files end here, byte-identical to the LD-only format.
   if(ios==0.and.t%material%ncp>0)call session_cp_io(u,t%material,.true.,ios)
  else
   read(u,iostat=ios)tail
   if(ios/=0)return
   if(tail/='SALMONPY_COORDINATE_FDTD_END_1')ios=1
   if(ios/=0)return
   inquire(unit=u,pos=position,size=bytes)
   if(position/=bytes+1)then
    call session_cp_io(u,t%material,.false.,ios)
    if(ios/=0)return
    inquire(unit=u,pos=position,size=bytes)
    if(position/=bytes+1)ios=1
   endif
  endif
 end subroutine
 ! Optional trailing CP block, version tag cp1: tag, ncp, parameters/coefficients (ncp,nm),
 ! CP states (3,nx,ny,nz,ncp,nm), end tag. Plus/minus matrices are in the main record.
 subroutine session_cp_io(u,t,writing,ios)
  integer,intent(in)::u
  type(s_tensor_ld),intent(inout)::t
  logical,intent(in)::writing
  integer,intent(out)::ios
  character(32)::tag,last
  integer::ncp
  ios=0
  if(writing)then
   tag='SALMONPY_COORDINATE_FDTD_CP_cp1';last='SALMONPY_COORDINATE_FDTD_CP_END'
   write(u,iostat=ios)tag,t%ncp
  else
   read(u,iostat=ios)tag,ncp
   if(ios/=0)return
   if(tag/='SALMONPY_COORDINATE_FDTD_CP_cp1'.or.ncp<1)then
    ios=1;return
   endif
   t%ncp=ncp
  endif
  if(ios/=0)return
  call checkpoint_real_2(u,t%cp_a,writing,ios)
  call checkpoint_real_2(u,t%cp_b,writing,ios)
  call checkpoint_real_2(u,t%cp_omega,writing,ios)
  call checkpoint_real_2(u,t%cp_gamma,writing,ios)
  call checkpoint_real_2(u,t%cp_alpha,writing,ios)
  call checkpoint_real_2(u,t%cp_c2,writing,ios)
  call checkpoint_real_2(u,t%cp_d,writing,ios)
  call checkpoint_real_2(u,t%cp_c3,writing,ios)
  if(writing.and..not.allocated(t%cp_p))then
   call write_packed_cp(u,t,ios)
  else
   call checkpoint_real_6(u,t%cp_p,writing,ios)
   call checkpoint_real_6(u,t%cp_j,writing,ios)
   call checkpoint_real_6(u,t%cp_ps,writing,ios)
   call checkpoint_real_6(u,t%cp_js,writing,ios)
   if(.not.writing.and..not.(allocated(t%cp_p).and.allocated(t%cp_j).and. &
    allocated(t%cp_ps).and.allocated(t%cp_js)))ios=1
  endif
  if(ios/=0)return
  if(writing)then
   write(u,iostat=ios)last
  else
   read(u,iostat=ios)last
   if(ios==0.and.last/='SALMONPY_COORDINATE_FDTD_CP_END')ios=1
  endif
 end subroutine
 ! Emit the existing dense restart in Fortran order with a single scratch row.
 subroutine write_packed_ld(u,t,ios)
  integer,intent(in)::u
  type(s_tensor_ld),intent(in)::t
  integer,intent(inout)::ios
  integer::dims(3),limits(2,6),flag,j,k,m,p,n,channel
  real(8),allocatable::row(:,:)
  if(ios/=0)return
  dims=t%solve%grid%dims
  allocate(row(3,dims(1)),stat=ios)
  if(ios/=0)return
  do channel=1,4
   flag=1;limits(1,:)=1;limits(2,:)=[3,dims,t%np,t%nm]
   call checkpoint_layout(u,.true.,limits,flag,ios,.false.,storage_size(0d0)/8)
   if(ios/=0)return
   do m=1,t%nm
   associate(c=>t%ld_cells(m))
   do p=1,t%np
    n=1
    do k=1,dims(3)
    do j=1,dims(2)
     row=0d0
     do while(n<=size(c%indices,2))
      if(c%indices(2,n)/=j.or.c%indices(3,n)/=k)exit
      row(:,c%indices(1,n))=c%values(:,n,p,channel)
      n=n+1
     enddo
     write(u,iostat=ios)row
     if(ios/=0)return
    enddo
    enddo
   enddo
   end associate
   enddo
  enddo
 end subroutine
 ! Preserve the cp1 array order and padded bounds. Build one dense row
 ! at a time, with the same local periodic ghost values as the old writer.
 subroutine write_packed_cp(u,t,ios)
  integer,intent(in)::u
  type(s_tensor_ld),intent(in)::t
  integer,intent(inout)::ios
  integer::dims(3),limits(2,6),flag,i,j,k,p,m,n,channel,iy,iz,status
  integer,allocatable::slots(:,:,:),ix(:)
  real(8),allocatable::row(:,:)
  if(ios/=0)return
  dims=t%solve%grid%dims
  allocate(slots(dims(1),dims(2),dims(3)),ix(dims(1)),row(3,dims(1)),stat=status)
  if(status/=0)then
   ios=2;return
  endif
  ix=cp_axis_index([(i,i=1,dims(1))],dims(1),t%cp_periodic_local(1))
  ! cp_axis_index returns packed coordinates on a local periodic axis.
  ! Shift back to the owned coordinates used by the cell list.
  if(t%cp_periodic_local(1))ix=ix+1
  do channel=1,4
   flag=1;limits(1,:)=1;limits(2,:)=[3,dims,t%ncp,t%nm]
   call checkpoint_layout(u,.true.,limits,flag,ios,.false.,storage_size(0d0)/8)
   if(ios/=0)return
   do m=1,t%nm
    slots=0
    if(allocated(t%cp_cells))then
     do n=1,size(t%cp_cells(m)%indices,2)
      associate(loc=>t%cp_cells(m)%indices(:,n))
       slots(loc(1),loc(2),loc(3))=n
      end associate
     enddo
    endif
    do p=1,t%ncp
    do k=1,dims(3)
    do j=1,dims(2)
     iy=cp_axis_index(j,dims(2),t%cp_periodic_local(2))+merge(1,0,t%cp_periodic_local(2))
     iz=cp_axis_index(k,dims(3),t%cp_periodic_local(3))+merge(1,0,t%cp_periodic_local(3))
     row=0d0
     do i=1,dims(1)
      n=slots(ix(i),iy,iz)
      if(n/=0)row(:,i)=t%cp_cells(m)%values(:,n,p,channel)
     enddo
     write(u,iostat=ios)row
     if(ios/=0)return
    enddo
    enddo
    enddo
   enddo
  enddo
 end subroutine
 logical function cp_layout(t,nx,ny,nz) result(ok)
  type(s_tensor_ld),intent(in)::t
  integer,intent(in)::nx,ny,nz
  integer(c_int64_t)::small(2),large(6)
  ok=.false.
  if(t%ncp==0)then
   ok=.not.(allocated(t%cp_a).or.allocated(t%cp_b).or.allocated(t%cp_omega).or.allocated(t%cp_gamma).or. &
    allocated(t%cp_alpha).or.allocated(t%cp_c2).or.allocated(t%cp_d).or.allocated(t%cp_c3).or. &
    allocated(t%cp_p).or.allocated(t%cp_j).or.allocated(t%cp_ps).or.allocated(t%cp_js))
   return
  endif
  if(t%ncp<0)return
  small=int([t%ncp,t%nm],c_int64_t)
  large=int([3,nx,ny,nz,t%ncp,t%nm],c_int64_t)
  if(.not.(allocated(t%cp_a).and.allocated(t%cp_b).and.allocated(t%cp_omega).and.allocated(t%cp_gamma).and. &
   allocated(t%cp_alpha).and.allocated(t%cp_c2).and.allocated(t%cp_d).and.allocated(t%cp_c3)))return
  if(.not.(same2(t%cp_a).and.same2(t%cp_b).and.same2(t%cp_omega).and.same2(t%cp_gamma).and. &
   same2(t%cp_alpha).and.same2(t%cp_c2).and.same2(t%cp_d).and.same2(t%cp_c3)))return
  if(allocated(t%cp_p).or.allocated(t%cp_j).or.allocated(t%cp_ps).or.allocated(t%cp_js))then
   if(allocated(t%cp_cells))return
   if(.not.(allocated(t%cp_p).and.allocated(t%cp_j).and.allocated(t%cp_ps).and.allocated(t%cp_js)))return
   if(.not.(same6(t%cp_p).and.same6(t%cp_j).and.same6(t%cp_ps).and.same6(t%cp_js)))return
  endif
  ok=.true.
 contains
  logical function same2(a)
   real(8),allocatable,intent(in)::a(:,:)
   same2=all(int(shape(a),c_int64_t)==small).and.all(lbound(a)==1)
  end function
  logical function same6(a)
   real(8),allocatable,intent(in)::a(:,:,:,:,:,:)
   same6=all(int(shape(a),c_int64_t)==large).and.all(lbound(a)==1)
  end function
 end function
 logical function session_layout(t) result(ok)
  type(s_grid_session),intent(in)::t
  integer::nx,ny,nz,m
  ok=.false.;nx=t%dims(1);ny=t%dims(2);nz=t%dims(3)
  if(.not.t%continuation%ready.or.t%continuation%step<0)return
  if(.not.ieee_is_finite(t%dt).or.t%dt<=0d0)return
  if(t%material%dt/=t%dt.or.any(t%material%solve%grid%dims/=t%dims))return
  if(any(t%probe<1).or.any(t%probe>t%dims))return
  if(.not.allocated(t%x))return
  if(any(lbound(t%x)/=[1]))return
  if(any(int(shape(t%x),c_int64_t)/=int([nx+1],c_int64_t)))return
  if(.not.allocated(t%y))return
  if(any(lbound(t%y)/=[1]))return
  if(any(int(shape(t%y),c_int64_t)/=int([ny+1],c_int64_t)))return
  if(.not.allocated(t%z))return
  if(any(lbound(t%z)/=[1]))return
  if(any(int(shape(t%z),c_int64_t)/=int([nz+1],c_int64_t)))return
  if(.not.allocated(t%profile))return
  if(any(lbound(t%profile)/=[1]))return
  if(any(int(shape(t%profile),c_int64_t)/=int([3*int(nx,c_int64_t)*ny*nz],c_int64_t)))return
  if(.not.allocated(t%continuation%f))return
  if(any(lbound(t%continuation%f)/=[0,0,0,1]))return
  if(any(int(shape(t%continuation%f),c_int64_t)/=int([nx+2,ny+2,nz+2,12],c_int64_t)))return
  if(.not.allocated(t%continuation%co))return
  if(any(lbound(t%continuation%co)/=[0,0,0,1]))return
  if(any(int(shape(t%continuation%co),c_int64_t)/=int([nx+2,ny+2,nz+2,12],c_int64_t)))return
  if(.not.allocated(t%continuation%oldh))return
  if(any(lbound(t%continuation%oldh)/=[0,0,0,1]))return
  if(any(int(shape(t%continuation%oldh),c_int64_t)/=int([nx+2,ny+2,nz+2,3],c_int64_t)))return
  if(.not.allocated(t%continuation%one))return
  if(any(lbound(t%continuation%one)/=[0,0,0]))return
  if(any(int(shape(t%continuation%one),c_int64_t)/=int([nx+2,ny+2,nz+2],c_int64_t)))return
  if(.not.allocated(t%continuation%charge))return
  if(any(lbound(t%continuation%charge)/=[1,1,1]))return
  if(any(int(shape(t%continuation%charge),c_int64_t)/=int([nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%continuation%h))return
  if(any(lbound(t%continuation%h)/=[0,1]))return
  if(any(int(shape(t%continuation%h),c_int64_t)/=int([max(nx,ny,nz)+2,3],c_int64_t)))return
  if(.not.allocated(t%continuation%dual))return
  if(any(lbound(t%continuation%dual)/=[0,1]))return
  if(any(int(shape(t%continuation%dual),c_int64_t)/=int([max(nx,ny,nz)+2,3],c_int64_t)))return
  if(.not.allocated(t%continuation%coord))return
  if(any(lbound(t%continuation%coord)/=[1,1]))return
  if(any(int(shape(t%continuation%coord),c_int64_t)/=int([max(nx,ny,nz)+1,3],c_int64_t)))return
  if(.not.allocated(t%continuation%cb))return
  if(any(lbound(t%continuation%cb)/=[0]))return
  if(any(int(shape(t%continuation%cb),c_int64_t)/=int([max(nx,ny,nz)+2],c_int64_t)))return
  if(.not.allocated(t%continuation%ec1))return
  if(any(lbound(t%continuation%ec1)/=[0,0,0,1]))return
  if(any(int(shape(t%continuation%ec1),c_int64_t)/=int([nx+2,ny+2,nz+2,3],c_int64_t)))return
  if(.not.allocated(t%material%solve%grid%owner))return
  if(any(lbound(t%material%solve%grid%owner)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%grid%owner),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%grid%volume))return
  if(any(lbound(t%material%solve%grid%volume)/=[1,1,1]))return
  if(any(int(shape(t%material%solve%grid%volume),c_int64_t)/=int([nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%grid%weight))return
  if(any(lbound(t%material%solve%grid%weight)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%grid%weight),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(allocated(t%material%ld_cells))then
   if(size(t%material%ld_cells)/=t%material%nm)return
   do m=1,t%material%nm
    associate(cells=>t%material%ld_cells(m))
     if(.not.allocated(cells%indices).or..not.allocated(cells%values))return
     if(size(cells%indices,1)/=3)return
     if(any(shape(cells%values)/=[3,size(cells%indices,2),t%material%np,4]))return
    end associate
   enddo
  else
   if(.not.allocated(t%material%u))return
   if(any(lbound(t%material%u)/=[1,1,1,1,1,1]))return
   if(any(int(shape(t%material%u),c_int64_t)/=int([3,nx,ny,nz,t%material%np,t%material%nm],c_int64_t)))return
   if(.not.allocated(t%material%v))return
   if(any(lbound(t%material%v)/=[1,1,1,1,1,1]))return
   if(any(int(shape(t%material%v),c_int64_t)/=int([3,nx,ny,nz,t%material%np,t%material%nm],c_int64_t)))return
   if(.not.allocated(t%material%us))return
   if(any(lbound(t%material%us)/=[1,1,1,1,1,1]))return
   if(any(int(shape(t%material%us),c_int64_t)/=int([3,nx,ny,nz,t%material%np,t%material%nm],c_int64_t)))return
   if(.not.allocated(t%material%vs))return
   if(any(lbound(t%material%vs)/=[1,1,1,1,1,1]))return
   if(any(int(shape(t%material%vs),c_int64_t)/=int([3,nx,ny,nz,t%material%np,t%material%nm],c_int64_t)))return
  endif
  if(.not.allocated(t%material%polarization))return
  if(any(lbound(t%material%polarization)/=[1,1,1,1]))return
  if(any(int(shape(t%material%polarization),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%current))return
  if(any(lbound(t%material%current)/=[1,1,1,1]))return
  if(any(int(shape(t%material%current),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%oldcurrent))return
  if(any(lbound(t%material%oldcurrent)/=[1,1,1,1]))return
  if(any(int(shape(t%material%oldcurrent),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%predictor))return
  if(any(lbound(t%material%predictor)/=[1,1,1,1]))return
  if(any(int(shape(t%material%predictor),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%diag_bg))return
  if(any(lbound(t%material%diag_bg)/=[1,1,1,1]))return
  if(any(int(shape(t%material%diag_bg),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%diag_plus))return
  if(any(lbound(t%material%diag_plus)/=[1,1,1,1]))return
  if(any(int(shape(t%material%diag_plus),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%diag_minus))return
  if(any(lbound(t%material%diag_minus)/=[1,1,1,1]))return
  if(any(int(shape(t%material%diag_minus),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%old))return
  if(any(lbound(t%material%solve%old)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%old),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%pred))return
  if(any(lbound(t%material%solve%pred)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%pred),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%x))return
  if(any(lbound(t%material%solve%x)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%x),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%b))return
  if(any(lbound(t%material%solve%b)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%b),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%r))return
  if(any(lbound(t%material%solve%r)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%r),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%z))return
  if(any(lbound(t%material%solve%z)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%z),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%p))return
  if(any(lbound(t%material%solve%p)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%p),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%ap))return
  if(any(lbound(t%material%solve%ap)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%ap),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.allocated(t%material%solve%displacement))return
  if(any(lbound(t%material%solve%displacement)/=[1,1,1,1]))return
  if(any(int(shape(t%material%solve%displacement),c_int64_t)/=int([3,nx,ny,nz],c_int64_t)))return
  if(.not.cp_layout(t%material,nx,ny,nz))return
  if(.not.checkpoint_finite_values([t%dt,t%continuation%length,t%continuation%minimum, &
   t%continuation%initial_energy,t%continuation%limit,t%continuation%pi,t%continuation%source_work, &
   t%continuation%source_integral,t%continuation%source_scale,t%continuation%source_gauss, &
   t%continuation%budget_scale,t%continuation%stats,t%continuation%balance_stats,t%continuation%last_history, &
   t%continuation%last_material,t%continuation%last_source,t%continuation%last_balance,t%continuation%ledger%work, &
   t%material%dt,t%material%energy,t%material%heat,t%material%work,t%material%work_error,t%material%factor_error, &
   t%material%solve%lower_bound,t%material%solve%rtol,t%material%solve%max_residual,t%material%solve%port_stats, &
   reshape(t%boundary%thickness,[6]),t%boundary%order,t%boundary%reflection,t%boundary%lower,t%boundary%upper, &
   t%boundary%stats]))return
  ok=.true.
 end function

 logical function checkpoint_finite_values(values) result(ok)
  real(8),intent(in)::values(:)
  integer::i
  ok=.false.
  do i=1,size(values)
   if(.not.ieee_is_finite(values(i)))return
  enddo
  ok=.true.
 end function
 ! Common size/bounds checks for all typed array payloads.
 subroutine checkpoint_layout(u,writing,limits,flag,ios,scratch,element_bytes)
  integer,intent(in)::u,element_bytes
  logical,intent(in)::writing,scratch
  integer,intent(inout)::limits(:,:),flag,ios
  integer::q
  integer(c_int64_t)::count,extent,position,bytes
  if(ios/=0)return
  if(writing)then
   write(u,iostat=ios)flag
   if(ios==0.and.flag==1)write(u,iostat=ios)limits
   return
  endif
  read(u,iostat=ios)flag
  if(ios/=0.or.flag==0)return
  if(flag/=1)then
   ios=1;return
  endif
  read(u,iostat=ios)limits
  if(ios/=0)return
  count=1
  do q=1,size(limits,2)
   extent=int(limits(2,q),c_int64_t)-int(limits(1,q),c_int64_t)+1
   if(extent<0.or.extent>huge(1))then
    ios=1;return
   endif
   if(extent>huge(count)/max(count,1_c_int64_t))then
    ios=1;return
   endif
   count=count*extent
  enddo
  inquire(unit=u,pos=position,size=bytes,iostat=ios)
  if(ios/=0)return
  if(count>bytes/element_bytes.or.(.not.scratch.and.count>(bytes-position+1)/element_bytes))ios=1
 end subroutine
 subroutine checkpoint_real_1(u,a,writing,ios,workspace)
  integer,intent(in)::u
  real(8),allocatable,intent(inout)::a(:)
  logical,intent(in)::writing
  integer,intent(inout)::ios
  logical,optional,intent(in)::workspace
  integer::flag,limits(2,1),q,allocation_status
  logical::scratch
  integer::i
  if(ios/=0)return
  scratch=.false.;flag=0;limits=0
  if(present(workspace))scratch=workspace
  if(writing)then
   flag=merge(1,0,allocated(a))
   if(flag==1)then
    do q=1,size(limits,2)
     limits(:,q)=[lbound(a,q),ubound(a,q)]
    enddo
   endif
  endif
  call checkpoint_layout(u,writing,limits,flag,ios,scratch,storage_size(0d0)/8)
  if(ios/=0.or.flag==0)return
  if(writing)then
   if(.not.scratch)write(u,iostat=ios)a
   return
  endif
  allocate(a(limits(1,1):limits(2,1)),stat=allocation_status)
  if(allocation_status/=0)then
   ios=2;return
  endif
  if(scratch)then
   a=0d0
   return
  endif
  read(u,iostat=ios)a
  if(ios/=0)return
  do i=lbound(a,1),ubound(a,1)
   if(.not.ieee_is_finite(a(i)))then
    ios=4;return
   endif
  enddo
 end subroutine
 subroutine checkpoint_real_2(u,a,writing,ios,workspace)
  integer,intent(in)::u
  real(8),allocatable,intent(inout)::a(:,:)
  logical,intent(in)::writing
  integer,intent(inout)::ios
  logical,optional,intent(in)::workspace
  integer::flag,limits(2,2),q,allocation_status
  logical::scratch
  integer::i,j
  if(ios/=0)return
  scratch=.false.;flag=0;limits=0
  if(present(workspace))scratch=workspace
  if(writing)then
   flag=merge(1,0,allocated(a))
   if(flag==1)then
    do q=1,size(limits,2)
     limits(:,q)=[lbound(a,q),ubound(a,q)]
    enddo
   endif
  endif
  call checkpoint_layout(u,writing,limits,flag,ios,scratch,storage_size(0d0)/8)
  if(ios/=0.or.flag==0)return
  if(writing)then
   if(.not.scratch)write(u,iostat=ios)a
   return
  endif
  allocate(a(limits(1,1):limits(2,1),limits(1,2):limits(2,2)),stat=allocation_status)
  if(allocation_status/=0)then
   ios=2;return
  endif
  if(scratch)then
   a=0d0
   return
  endif
  read(u,iostat=ios)a
  if(ios/=0)return
  do i=lbound(a,1),ubound(a,1)
  do j=lbound(a,2),ubound(a,2)
   if(.not.ieee_is_finite(a(i,j)))then
    ios=4;return
   endif
  enddo
  enddo
 end subroutine
 subroutine checkpoint_logical_3(u,a,writing,ios,workspace)
  integer,intent(in)::u
  logical,allocatable,intent(inout)::a(:,:,:)
  logical,intent(in)::writing
  integer,intent(inout)::ios
  logical,optional,intent(in)::workspace
  integer::flag,limits(2,3),q,allocation_status
  logical::scratch
  if(ios/=0)return
  scratch=.false.;flag=0;limits=0
  if(present(workspace))scratch=workspace
  if(writing)then
   flag=merge(1,0,allocated(a))
   if(flag==1)then
    do q=1,size(limits,2)
     limits(:,q)=[lbound(a,q),ubound(a,q)]
    enddo
   endif
  endif
  call checkpoint_layout(u,writing,limits,flag,ios,scratch,storage_size(.false.)/8)
  if(ios/=0.or.flag==0)return
  if(writing)then
   if(.not.scratch)write(u,iostat=ios)a
   return
  endif
  allocate(a(limits(1,1):limits(2,1),limits(1,2):limits(2,2),limits(1,3):limits(2,3)),stat=allocation_status)
  if(allocation_status/=0)then
   ios=2;return
  endif
  if(scratch)then
   a=.false.
   return
  endif
  read(u,iostat=ios)a
  if(ios/=0)return
 end subroutine
 subroutine checkpoint_real_3(u,a,writing,ios,workspace)
  integer,intent(in)::u
  real(8),allocatable,intent(inout)::a(:,:,:)
  logical,intent(in)::writing
  integer,intent(inout)::ios
  logical,optional,intent(in)::workspace
  integer::flag,limits(2,3),q,allocation_status
  logical::scratch
  integer::i,j,k
  if(ios/=0)return
  scratch=.false.;flag=0;limits=0
  if(present(workspace))scratch=workspace
  if(writing)then
   flag=merge(1,0,allocated(a))
   if(flag==1)then
    do q=1,size(limits,2)
     limits(:,q)=[lbound(a,q),ubound(a,q)]
    enddo
   endif
  endif
  call checkpoint_layout(u,writing,limits,flag,ios,scratch,storage_size(0d0)/8)
  if(ios/=0.or.flag==0)return
  if(writing)then
   if(.not.scratch)write(u,iostat=ios)a
   return
  endif
  allocate(a(limits(1,1):limits(2,1),limits(1,2):limits(2,2),limits(1,3):limits(2,3)),stat=allocation_status)
  if(allocation_status/=0)then
   ios=2;return
  endif
  if(scratch)then
   a=0d0
   return
  endif
  read(u,iostat=ios)a
  if(ios/=0)return
  do i=lbound(a,1),ubound(a,1)
  do j=lbound(a,2),ubound(a,2)
  do k=lbound(a,3),ubound(a,3)
   if(.not.ieee_is_finite(a(i,j,k)))then
    ios=4;return
   endif
  enddo
  enddo
  enddo
 end subroutine
 subroutine checkpoint_integer_4(u,a,writing,ios,workspace)
  integer,intent(in)::u
  integer,allocatable,intent(inout)::a(:,:,:,:)
  logical,intent(in)::writing
  integer,intent(inout)::ios
  logical,optional,intent(in)::workspace
  integer::flag,limits(2,4),q,allocation_status
  logical::scratch
  if(ios/=0)return
  scratch=.false.;flag=0;limits=0
  if(present(workspace))scratch=workspace
  if(writing)then
   flag=merge(1,0,allocated(a))
   if(flag==1)then
    do q=1,size(limits,2)
     limits(:,q)=[lbound(a,q),ubound(a,q)]
    enddo
   endif
  endif
  call checkpoint_layout(u,writing,limits,flag,ios,scratch,storage_size(0)/8)
  if(ios/=0.or.flag==0)return
  if(writing)then
   if(.not.scratch)write(u,iostat=ios)a
   return
  endif
  allocate(a(limits(1,1):limits(2,1),limits(1,2):limits(2,2),limits(1,3):limits(2,3), &
    limits(1,4):limits(2,4)),stat=allocation_status)
  if(allocation_status/=0)then
   ios=2;return
  endif
  if(scratch)then
   a=0
   return
  endif
  read(u,iostat=ios)a
  if(ios/=0)return
 end subroutine
 subroutine checkpoint_real_4(u,a,writing,ios,workspace)
  integer,intent(in)::u
  real(8),allocatable,intent(inout)::a(:,:,:,:)
  logical,intent(in)::writing
  integer,intent(inout)::ios
  logical,optional,intent(in)::workspace
  integer::flag,limits(2,4),q,allocation_status
  logical::scratch
  integer::i,j,k,l
  if(ios/=0)return
  scratch=.false.;flag=0;limits=0
  if(present(workspace))scratch=workspace
  if(writing)then
   flag=merge(1,0,allocated(a))
   if(flag==1)then
    do q=1,size(limits,2)
     limits(:,q)=[lbound(a,q),ubound(a,q)]
    enddo
   endif
  endif
  call checkpoint_layout(u,writing,limits,flag,ios,scratch,storage_size(0d0)/8)
  if(ios/=0.or.flag==0)return
  if(writing)then
   if(.not.scratch)write(u,iostat=ios)a
   return
  endif
  allocate(a(limits(1,1):limits(2,1),limits(1,2):limits(2,2),limits(1,3):limits(2,3), &
    limits(1,4):limits(2,4)),stat=allocation_status)
  if(allocation_status/=0)then
   ios=2;return
  endif
  if(scratch)then
   a=0d0
   return
  endif
  read(u,iostat=ios)a
  if(ios/=0)return
  do i=lbound(a,1),ubound(a,1)
  do j=lbound(a,2),ubound(a,2)
  do k=lbound(a,3),ubound(a,3)
  do l=lbound(a,4),ubound(a,4)
   if(.not.ieee_is_finite(a(i,j,k,l)))then
    ios=4;return
   endif
  enddo
  enddo
  enddo
  enddo
 end subroutine
 subroutine checkpoint_real_5(u,a,writing,ios,workspace)
  integer,intent(in)::u
  real(8),allocatable,intent(inout)::a(:,:,:,:,:)
  logical,intent(in)::writing
  integer,intent(inout)::ios
  logical,optional,intent(in)::workspace
  integer::flag,limits(2,5),q,allocation_status
  logical::scratch
  integer::i,j,k,l,m
  if(ios/=0)return
  scratch=.false.;flag=0;limits=0
  if(present(workspace))scratch=workspace
  if(writing)then
   flag=merge(1,0,allocated(a))
   if(flag==1)then
    do q=1,size(limits,2)
     limits(:,q)=[lbound(a,q),ubound(a,q)]
    enddo
   endif
  endif
  call checkpoint_layout(u,writing,limits,flag,ios,scratch,storage_size(0d0)/8)
  if(ios/=0.or.flag==0)return
  if(writing)then
   if(.not.scratch)write(u,iostat=ios)a
   return
  endif
  allocate(a(limits(1,1):limits(2,1),limits(1,2):limits(2,2),limits(1,3):limits(2,3), &
    limits(1,4):limits(2,4),limits(1,5):limits(2,5)),stat=allocation_status)
  if(allocation_status/=0)then
   ios=2;return
  endif
  if(scratch)then
   a=0d0
   return
  endif
  read(u,iostat=ios)a
  if(ios/=0)return
  do i=lbound(a,1),ubound(a,1)
  do j=lbound(a,2),ubound(a,2)
  do k=lbound(a,3),ubound(a,3)
  do l=lbound(a,4),ubound(a,4)
  do m=lbound(a,5),ubound(a,5)
   if(.not.ieee_is_finite(a(i,j,k,l,m)))then
    ios=4;return
   endif
  enddo
  enddo
  enddo
  enddo
  enddo
 end subroutine
 subroutine checkpoint_real_6(u,a,writing,ios,workspace)
  integer,intent(in)::u
  real(8),allocatable,intent(inout)::a(:,:,:,:,:,:)
  logical,intent(in)::writing
  integer,intent(inout)::ios
  logical,optional,intent(in)::workspace
  integer::flag,limits(2,6),q,allocation_status
  logical::scratch
  integer::i,j,k,l,m,n
  if(ios/=0)return
  scratch=.false.;flag=0;limits=0
  if(present(workspace))scratch=workspace
  if(writing)then
   flag=merge(1,0,allocated(a))
   if(flag==1)then
    do q=1,size(limits,2)
     limits(:,q)=[lbound(a,q),ubound(a,q)]
    enddo
   endif
  endif
  call checkpoint_layout(u,writing,limits,flag,ios,scratch,storage_size(0d0)/8)
  if(ios/=0.or.flag==0)return
  if(writing)then
   if(.not.scratch)write(u,iostat=ios)a
   return
  endif
  allocate(a(limits(1,1):limits(2,1),limits(1,2):limits(2,2),limits(1,3):limits(2,3), &
    limits(1,4):limits(2,4),limits(1,5):limits(2,5),limits(1,6):limits(2,6)),stat=allocation_status)
  if(allocation_status/=0)then
   ios=2;return
  endif
  if(scratch)then
   a=0d0
   return
  endif
  read(u,iostat=ios)a
  if(ios/=0)return
  do i=lbound(a,1),ubound(a,1)
  do j=lbound(a,2),ubound(a,2)
  do k=lbound(a,3),ubound(a,3)
  do l=lbound(a,4),ubound(a,4)
  do m=lbound(a,5),ubound(a,5)
  do n=lbound(a,6),ubound(a,6)
   if(.not.ieee_is_finite(a(i,j,k,l,m,n)))then
    ios=4;return
   endif
  enddo
  enddo
  enddo
  enddo
  enddo
  enddo
 end subroutine
 ! Direct redistribution: clone coefficients, resize storage, then copy only saved owned cells.
 ! No initialization, factorization, field update or oscillator update is performed.
 integer(c_int) function sp_grid_retile_begin(seed,ng,off,core,gx,gy,gz,probe,handle,x,y,z) bind(C) result(status)
  type(c_ptr),value::seed
  integer(c_int),intent(in)::ng(3),off(3),core(3),probe(3)
  real(c_double),intent(in)::gx(ng(1)+1),gy(ng(2)+1),gz(ng(3)+1)
  type(c_ptr),intent(out)::handle
  real(c_double),intent(out)::x(core(1)+3),y(core(2)+3),z(core(3)+3)
  type(s_grid_session),pointer::source,t
  type(s_grid_session_handle),pointer::session_owner
  integer::ns(3),ios,d,i,g,w,cycle
  real(8),allocatable::coords(:,:),axes(:,:)
  handle=c_null_ptr;status=1
  if(.not.c_associated(seed).or.any(core<1).or.any(off<0).or.any(off+core>ng))return
  source=>session_state(seed)
  call allocate_session(session_owner,t,ios)
  status=2
  if(ios/=0)return
  t=source;t%vacuum_tile=.false.;ns=core+2
  t%material%cp_periodic_local=.false.
  call expand_ld(t%material,[1,1,1],.false.,ios)
  if(ios/=0)goto 900
  if(allocated(t%material%cp_cells))deallocate(t%material%cp_cells)
  call retile_last(t%continuation%f,ns,ios)
  if(ios/=0)goto 900
  call retile_last(t%continuation%co,ns,ios)
  if(ios/=0)goto 900
  call retile_last(t%continuation%oldh,ns,ios)
  if(ios/=0)goto 900
  call retile_last(t%continuation%ec1,ns,ios)
  if(ios/=0)goto 900
  call retile_last(t%continuation%decay,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%continuation%ledger%electric,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%continuation%ledger%magnetic,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%continuation%ledger%previous,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%polarization,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%current,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%oldcurrent,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%predictor,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%diag_bg,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%diag_plus,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%diag_minus,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%old,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%pred,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%x,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%b,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%r,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%z,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%p,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%ap,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%displacement,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%grid%weight,ns,ios)
  if(ios/=0)goto 900
  call retile_first(t%material%solve%grid%diag,ns,ios)
  if(ios/=0)goto 900
  call retile_scalar(t%continuation%charge,ns,ios)
  if(ios/=0)goto 900
  call retile_scalar(t%continuation%one,ns,ios)
  if(ios/=0)goto 900
  call retile_scalar(t%material%solve%grid%volume,ns,ios)
  if(ios/=0)goto 900
  call retile_aux(t%material%u,ns,ios)
  if(ios/=0)goto 900
  call retile_aux(t%material%v,ns,ios)
  if(ios/=0)goto 900
  call retile_aux(t%material%us,ns,ios)
  if(ios/=0)goto 900
  call retile_aux(t%material%vs,ns,ios)
  if(ios/=0)goto 900
  if(t%material%ncp>0)then
   if(allocated(t%material%cp_p))deallocate(t%material%cp_p,t%material%cp_j,t%material%cp_ps,t%material%cp_js)
   associate(m=>t%material)
    allocate(m%cp_p(3,ns(1),ns(2),ns(3),m%ncp,m%nm),m%cp_j(3,ns(1),ns(2),ns(3),m%ncp,m%nm), &
     m%cp_ps(3,ns(1),ns(2),ns(3),m%ncp,m%nm),m%cp_js(3,ns(1),ns(2),ns(3),m%ncp,m%nm),stat=ios)
    if(ios/=0)goto 900
    m%cp_p=0d0;m%cp_j=0d0;m%cp_ps=0d0;m%cp_js=0d0
   end associate
  endif
  if(allocated(t%material%solve%grid%coefficient))then
   deallocate(t%material%solve%grid%coefficient)
   allocate(t%material%solve%grid%coefficient(3,3,ns(1),ns(2),ns(3)),stat=ios)
   if(ios/=0)goto 900
   t%material%solve%grid%coefficient=0d0
  endif
  if(allocated(t%material%solve%grid%owner))deallocate(t%material%solve%grid%owner)
  allocate(t%material%solve%grid%owner(3,ns(1),ns(2),ns(3)),stat=ios)
  if(ios/=0)goto 900
  t%material%solve%grid%owner=0
  if(allocated(t%continuation%port_nodes))deallocate(t%continuation%port_nodes)
  allocate(t%continuation%port_nodes(ns(1),ns(2),ns(3)),t%migration_covered(ns(1),ns(2),ns(3)),stat=ios)
  if(ios/=0)goto 900
  t%continuation%port_nodes=.false.;t%migration_covered=.false.
  allocate(coords(maxval(ns)+1,3),axes(0:maxval(ns)+1,3),stat=ios)
  if(ios/=0)goto 900
  coords=0d0;axes=0d0
  do d=1,3
   do i=1,ns(d)+1
    g=off(d)+i-1;w=modulo(g-1,ng(d))+1;cycle=(g-w)/ng(d)
    select case(d)
    case(1)
     coords(i,d)=gx(w)+real(cycle,8)*source%continuation%length(d)
    case(2)
     coords(i,d)=gy(w)+real(cycle,8)*source%continuation%length(d)
    case(3)
     coords(i,d)=gz(w)+real(cycle,8)*source%continuation%length(d)
    end select
   enddo
  enddo
  call move_alloc(coords,t%continuation%coord)
  call move_alloc(axes,t%continuation%h)
  allocate(axes(0:maxval(ns)+1,3),stat=ios)
  if(ios/=0)goto 900
  axes=0d0;call move_alloc(axes,t%continuation%dual)
  deallocate(t%continuation%cb);allocate(t%continuation%cb(0:maxval(ns)+1),stat=ios)
  if(ios/=0)goto 900
  t%continuation%cb=1d0
  deallocate(t%boundary%factor);allocate(t%boundary%factor(0:maxval(ns)+1,3,2),stat=ios)
  if(ios/=0)goto 900
  t%boundary%factor=0d0
  deallocate(t%boundary%decay);allocate(t%boundary%decay(0:maxval(ns)+1,3,2),stat=ios)
  if(ios/=0)goto 900
  t%boundary%decay=0d0
  deallocate(t%boundary%rate);allocate(t%boundary%rate(0:maxval(ns)+1,3,2),stat=ios)
  if(ios/=0)goto 900
  t%boundary%rate=0d0
  t%x=t%continuation%coord(:ns(1)+1,1);t%y=t%continuation%coord(:ns(2)+1,2)
  t%z=t%continuation%coord(:ns(3)+1,3)
  deallocate(t%profile);allocate(t%profile(3*ns(1)*ns(2)*ns(3)),stat=ios)
  if(ios/=0)goto 900
  t%profile=0d0;t%dims=ns;t%material%solve%grid%dims=ns;t%probe=max(2,min(ns-1,probe-off+1))
  t%material%solve%grid%parallel=s_grid_parallel();t%boundary%parallel=s_grid_parallel()
  x=t%x;y=t%y;z=t%z;handle=c_loc(session_owner);status=0;return
900 deallocate(session_owner)
 end function
 integer(c_int) function sp_grid_retile_put(handle,old,ng,off,oldoff,oldcore) bind(C) result(status)
  type(c_ptr),value::handle,old
  integer(c_int),intent(in)::ng(3),off(3),oldoff(3),oldcore(3)
  type(s_grid_session),pointer::t,a
  integer::i,j,k,l(3),g(3),u(3),d,q,ns(3),os(3),m,slot
  integer(c_int64_t)::ti,si
  status=1
  if(.not.c_associated(handle).or..not.c_associated(old))return
  t=>session_state(handle);a=>session_state(old)
  if(.not.allocated(t%migration_covered))return
  if(t%continuation%step/=a%continuation%step.or.t%dt/=a%dt)return
  if(t%material%nm/=a%material%nm.or.t%material%np/=a%material%np)return
  if(t%material%ncp/=a%material%ncp)return
  ns=t%dims;os=a%dims
  if(any(os/=oldcore+2))return
  do k=1,ns(3)
  do j=1,ns(2)
  do i=1,ns(1)
   l=[i,j,k];g=modulo(off+l-2,ng)+1
   if(any(g<oldoff+1).or.any(g>oldoff+oldcore))cycle
   if(t%migration_covered(i,j,k))return
   u=g-oldoff+1
   if(allocated(t%continuation%f))t%continuation%f(i,j,k,:)=a%continuation%f(u(1),u(2),u(3),:)
   if(allocated(t%continuation%co))t%continuation%co(i,j,k,:)=a%continuation%co(u(1),u(2),u(3),:)
   if(allocated(t%continuation%oldh))t%continuation%oldh(i,j,k,:)=a%continuation%oldh(u(1),u(2),u(3),:)
   if(allocated(t%continuation%ec1))t%continuation%ec1(i,j,k,:)=a%continuation%ec1(u(1),u(2),u(3),:)
   if(allocated(t%continuation%decay))t%continuation%decay(i,j,k,:)=a%continuation%decay(u(1),u(2),u(3),:)
   if(allocated(t%continuation%ledger%electric))t%continuation%ledger%electric(:,i,j,k)= &
    a%continuation%ledger%electric(:,u(1),u(2),u(3))
   if(allocated(t%continuation%ledger%magnetic))t%continuation%ledger%magnetic(:,i,j,k)= &
    a%continuation%ledger%magnetic(:,u(1),u(2),u(3))
   if(allocated(t%continuation%ledger%previous))t%continuation%ledger%previous(:,i,j,k)= &
    a%continuation%ledger%previous(:,u(1),u(2),u(3))
   if(allocated(t%material%polarization))t%material%polarization(:,i,j,k)=a%material%polarization(:,u(1),u(2),u(3))
   if(allocated(t%material%current))t%material%current(:,i,j,k)=a%material%current(:,u(1),u(2),u(3))
   if(allocated(t%material%oldcurrent))t%material%oldcurrent(:,i,j,k)=a%material%oldcurrent(:,u(1),u(2),u(3))
   if(allocated(t%material%predictor))t%material%predictor(:,i,j,k)=a%material%predictor(:,u(1),u(2),u(3))
   if(allocated(t%material%diag_bg))t%material%diag_bg(:,i,j,k)=a%material%diag_bg(:,u(1),u(2),u(3))
   if(allocated(t%material%diag_plus))t%material%diag_plus(:,i,j,k)=a%material%diag_plus(:,u(1),u(2),u(3))
   if(allocated(t%material%diag_minus))t%material%diag_minus(:,i,j,k)=a%material%diag_minus(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%old))t%material%solve%old(:,i,j,k)=a%material%solve%old(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%pred))t%material%solve%pred(:,i,j,k)=a%material%solve%pred(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%x))t%material%solve%x(:,i,j,k)=a%material%solve%x(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%b))t%material%solve%b(:,i,j,k)=a%material%solve%b(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%r))t%material%solve%r(:,i,j,k)=a%material%solve%r(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%z))t%material%solve%z(:,i,j,k)=a%material%solve%z(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%p))t%material%solve%p(:,i,j,k)=a%material%solve%p(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%ap))t%material%solve%ap(:,i,j,k)=a%material%solve%ap(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%displacement))t%material%solve%displacement(:,i,j,k)= &
    a%material%solve%displacement(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%grid%weight))t%material%solve%grid%weight(:,i,j,k)=a%material%solve%grid%weight(:,u(1),u(2),u(3))
   if(allocated(t%material%solve%grid%diag))t%material%solve%grid%diag(:,i,j,k)=a%material%solve%grid%diag(:,u(1),u(2),u(3))
   if(allocated(t%continuation%charge))t%continuation%charge(i,j,k)=a%continuation%charge(u(1),u(2),u(3))
   if(allocated(t%continuation%one))t%continuation%one(i,j,k)=a%continuation%one(u(1),u(2),u(3))
   if(allocated(t%material%solve%grid%volume))t%material%solve%grid%volume(i,j,k)=a%material%solve%grid%volume(u(1),u(2),u(3))
   if(allocated(a%material%ld_cells))then
    do m=1,a%material%nm
     slot=cell_slot(a%material%ld_cells(m)%indices,u)
     if(slot==0)cycle
     associate(values=>a%material%ld_cells(m)%values)
      t%material%u(:,i,j,k,:,m)=values(:,slot,:,1)
      t%material%v(:,i,j,k,:,m)=values(:,slot,:,2)
      t%material%us(:,i,j,k,:,m)=values(:,slot,:,3)
      t%material%vs(:,i,j,k,:,m)=values(:,slot,:,4)
     end associate
    enddo
   else
    if(allocated(t%material%u))t%material%u(:,i,j,k,:,:)=a%material%u(:,u(1),u(2),u(3),:,:)
    if(allocated(t%material%v))t%material%v(:,i,j,k,:,:)=a%material%v(:,u(1),u(2),u(3),:,:)
    if(allocated(t%material%us))t%material%us(:,i,j,k,:,:)=a%material%us(:,u(1),u(2),u(3),:,:)
    if(allocated(t%material%vs))t%material%vs(:,i,j,k,:,:)=a%material%vs(:,u(1),u(2),u(3),:,:)
   endif
   if(allocated(a%material%cp_cells))then
    do m=1,a%material%nm
     slot=cell_slot(a%material%cp_cells(m)%indices,u)
     if(slot==0)cycle
     associate(values=>a%material%cp_cells(m)%values)
      t%material%cp_p(:,i,j,k,:,m)=values(:,slot,:,cp_value_p)
      t%material%cp_j(:,i,j,k,:,m)=values(:,slot,:,cp_value_j)
      t%material%cp_ps(:,i,j,k,:,m)=values(:,slot,:,cp_value_ps)
      t%material%cp_js(:,i,j,k,:,m)=values(:,slot,:,cp_value_js)
     end associate
    enddo
   elseif(allocated(a%material%cp_p))then
    t%material%cp_p(:,i,j,k,:,:)=a%material%cp_p(:,u(1),u(2),u(3),:,:)
    t%material%cp_j(:,i,j,k,:,:)=a%material%cp_j(:,u(1),u(2),u(3),:,:)
    t%material%cp_ps(:,i,j,k,:,:)=a%material%cp_ps(:,u(1),u(2),u(3),:,:)
    t%material%cp_js(:,i,j,k,:,:)=a%material%cp_js(:,u(1),u(2),u(3),:,:)
   endif
   if(allocated(t%material%solve%grid%coefficient)) &
    t%material%solve%grid%coefficient(:,:,i,j,k)=a%material%solve%grid%coefficient(:,:,u(1),u(2),u(3))
   t%material%solve%grid%owner(:,i,j,k)=a%material%solve%grid%owner(:,u(1),u(2),u(3))
   do d=1,3
    t%continuation%h(l(d),d)=a%continuation%h(u(d),d)
    t%continuation%dual(l(d),d)=a%continuation%dual(u(d),d)
    t%boundary%factor(l(d),d,:)=a%boundary%factor(u(d),d,:)
    t%boundary%decay(l(d),d,:)=a%boundary%decay(u(d),d,:)
    t%boundary%rate(l(d),d,:)=a%boundary%rate(u(d),d,:)
   enddo
   do q=1,3
    ti=int(i,c_int64_t)+int(ns(1),c_int64_t)*((j-1)+int(ns(2),c_int64_t)*((k-1)+int(ns(3),c_int64_t)*(q-1)))
    si=int(u(1),c_int64_t)+int(os(1),c_int64_t)*((u(2)-1)+int(os(2),c_int64_t)* &
     ((u(3)-1)+int(os(3),c_int64_t)*(q-1)))
    t%profile(ti)=a%profile(si)
   enddo
   t%migration_covered(i,j,k)=.true.
  enddo
  enddo
  enddo
  status=0
 end function
 integer(c_int) function sp_grid_retile_finish(handle,owner,hist,mat,src,bal,info,final) bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),value::owner
  real(c_double),intent(in)::hist(10),mat(11),src(5),bal(7)
  integer(c_int),intent(out)::info(7)
  real(c_double),intent(out)::final(*)
  type(s_grid_session),pointer::t
  integer::i,j,k,q
  integer(c_int64_t)::n
  status=1
  if(.not.c_associated(handle))return
  t=>session_state(handle)
  if(.not.allocated(t%migration_covered))return
  if(.not.all(t%migration_covered))return
  deallocate(t%migration_covered)
  ! Cumulative work/heat are global offsets, carried once on the reporting rank.
  ! They are not local densities; future owned-cell increments remain local.
  t%material%energy=0d0;t%material%heat=0d0;t%material%work=0d0
  t%continuation%source_work=0d0;t%continuation%ledger%work=0d0
  t%continuation%last_history=0d0;t%continuation%last_material=0d0
  t%continuation%last_source=0d0;t%continuation%last_balance=0d0
  t%continuation%source_gauss=src(5)
  if(owner/=0)then
   t%material%energy=mat(2);t%material%heat=mat(3);t%material%work=mat(4)
   t%continuation%source_work=src(1);t%continuation%ledger%work=bal(5)
   t%continuation%last_history=hist;t%continuation%last_material=mat
   t%continuation%last_source=src;t%continuation%last_balance=bal
  endif
  if(.not.session_layout(t))return
  info=[t%dims,t%continuation%step,t%probe];n=0
  do q=1,12
  do k=1,t%dims(3)
  do j=1,t%dims(2)
  do i=1,t%dims(1)
   n=n+1;final(n)=t%continuation%f(i,j,k,q)
  enddo
  enddo
  enddo
  enddo
  status=0
 end function
 subroutine retile_last(a,ns,ios)
  real(8),allocatable,intent(inout)::a(:,:,:,:)
  integer,intent(in)::ns(3)
  integer,intent(out)::ios
  integer::nc,np,nm
  ios=0
  if(.not.allocated(a))return
  nc=size(a,4)
  deallocate(a);allocate(a(0:ns(1)+1,0:ns(2)+1,0:ns(3)+1,nc),stat=ios)
  if(ios==0)a=0d0
 end subroutine
 subroutine retile_first(a,ns,ios)
  real(8),allocatable,intent(inout)::a(:,:,:,:)
  integer,intent(in)::ns(3)
  integer,intent(out)::ios
  integer::nc,np,nm
  ios=0
  if(.not.allocated(a))return
  nc=size(a,1)
  deallocate(a);allocate(a(nc,ns(1),ns(2),ns(3)),stat=ios)
  if(ios==0)a=0d0
 end subroutine
 subroutine retile_scalar(a,ns,ios)
  real(8),allocatable,intent(inout)::a(:,:,:)
  integer,intent(in)::ns(3)
  integer,intent(out)::ios
  integer::nc,np,nm,low,upper(3)
  ios=0
  if(.not.allocated(a))return
  nc=0;low=lbound(a,1);upper=ns
  if(low==0)upper=ns+1
  deallocate(a);allocate(a(low:upper(1),low:upper(2),low:upper(3)),stat=ios)
  if(ios==0)a=0d0
 end subroutine
 subroutine retile_aux(a,ns,ios)
  real(8),allocatable,intent(inout)::a(:,:,:,:,:,:)
  integer,intent(in)::ns(3)
  integer,intent(out)::ios
  integer::nc,np,nm
  ios=0
  if(.not.allocated(a))return
  nc=size(a,1);np=size(a,5);nm=size(a,6)
  deallocate(a);allocate(a(nc,ns(1),ns(2),ns(3),np,nm),stat=ios)
  if(ios==0)a=0d0
 end subroutine

 integer(c_int) function sp_grid_session_crop(handle,offset,core,x,y,z,info,final) bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),intent(in)::offset(3),core(3)
  real(c_double),intent(out)::x(core(1)+3),y(core(2)+3),z(core(3)+3),final(*)
  integer(c_int),intent(out)::info(7)
  type(s_grid_session),pointer::state
  type(s_grid_session)::t
  integer::ng(3),ns(3),i,j,k,d,q,g,wrapped,cycles,ios
  integer(c_int64_t)::index
  real(8),allocatable::coords(:,:),axes(:,:),temporary(:,:,:,:),vector(:)
  status=1
  if(.not.c_associated(handle).or.any(core<1).or.any(offset<0))return
  state=>session_state(handle)
  ng=state%dims;ns=core+2
  if(any(offset+core>ng).or.state%continuation%step/=0)return
  t=state;status=2
  call crop_last(t%continuation%f,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_last(t%continuation%co,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_last(t%continuation%oldh,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_last(t%continuation%ec1,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_last(t%continuation%decay,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%continuation%ledger%electric,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%continuation%ledger%magnetic,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%continuation%ledger%previous,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%polarization,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%current,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%oldcurrent,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%predictor,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%diag_bg,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%diag_plus,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%diag_minus,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%old,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%pred,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%x,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%b,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%r,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%z,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%p,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%ap,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%displacement,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%grid%weight,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_first(t%material%solve%grid%diag,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_scalar(t%continuation%charge,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_scalar(t%continuation%one,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_scalar(t%material%solve%grid%volume,ng,offset,ns,ios)
  if(ios/=0)return
  call expand_ld(t%material,ng,.true.,ios)
  if(ios/=0)return
  call crop_auxiliary(t%material%u,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_auxiliary(t%material%v,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_auxiliary(t%material%us,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_auxiliary(t%material%vs,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_auxiliary(t%material%cp_p,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_auxiliary(t%material%cp_j,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_auxiliary(t%material%cp_ps,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_auxiliary(t%material%cp_js,ng,offset,ns,ios)
  if(ios/=0)return
  t%material%cp_periodic_local=.false.
  if(allocated(t%material%ld_cells))deallocate(t%material%ld_cells)
  if(allocated(t%material%cp_cells))deallocate(t%material%cp_cells)
  call crop_axis_rates(t%boundary%factor,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_axis_rates(t%boundary%decay,ng,offset,ns,ios)
  if(ios/=0)return
  call crop_axis_rates(t%boundary%rate,ng,offset,ns,ios)
  if(ios/=0)return
  if(allocated(t%material%solve%grid%owner))then
   block
    integer,allocatable::owners(:,:,:,:)
    allocate(owners(3,ns(1),ns(2),ns(3)),stat=ios)
    if(ios/=0)return
    do k=1,ns(3)
    do j=1,ns(2)
    do i=1,ns(1)
     owners(:,i,j,k)=state%material%solve%grid%owner(:, &
      modulo(offset(1)+i-2,ng(1))+1,modulo(offset(2)+j-2,ng(2))+1,modulo(offset(3)+k-2,ng(3))+1)
    enddo
    enddo
    enddo
    call move_alloc(owners,t%material%solve%grid%owner)
   end block
  endif
  if(allocated(t%continuation%port_nodes))then
   deallocate(t%continuation%port_nodes)
   allocate(t%continuation%port_nodes(ns(1),ns(2),ns(3)),stat=ios)
   if(ios/=0)return
   t%continuation%port_nodes=.false.
  endif
  allocate(coords(maxval(ns)+1,3),axes(0:maxval(ns)+1,3),stat=ios)
  if(ios/=0)return
  coords=0d0;axes=0d0
  do d=1,3
   do i=1,ns(d)+1
    g=offset(d)+i-1;wrapped=modulo(g-1,ng(d))+1;cycles=(g-wrapped)/ng(d)
    coords(i,d)=state%continuation%coord(wrapped,d)+real(cycles,8)*state%continuation%length(d)
   enddo
   do i=0,ns(d)+1
    wrapped=modulo(offset(d)+i-2,ng(d))+1
    axes(i,d)=state%continuation%h(wrapped,d)
   enddo
  enddo
  call move_alloc(coords,t%continuation%coord);call move_alloc(axes,t%continuation%h)
  allocate(axes(0:maxval(ns)+1,3),stat=ios)
  if(ios/=0)return
  axes=0d0
  do d=1,3
  do i=0,ns(d)+1
   axes(i,d)=state%continuation%dual(modulo(offset(d)+i-2,ng(d))+1,d)
  enddo
  enddo
  call move_alloc(axes,t%continuation%dual)
  deallocate(t%continuation%cb)
  allocate(t%continuation%cb(0:maxval(ns)+1),stat=ios)
  if(ios/=0)return
  t%continuation%cb=1d0
  t%x=t%continuation%coord(:ns(1)+1,1);t%y=t%continuation%coord(:ns(2)+1,2)
  t%z=t%continuation%coord(:ns(3)+1,3)
  allocate(temporary(ng(1),ng(2),ng(3),3),stat=ios)
  if(ios/=0)return
  temporary=reshape(state%profile,[ng,3])
  call crop_last(temporary,ng,offset,ns,ios)
  if(ios/=0)return
  t%profile=reshape(temporary,[size(temporary)])
  t%dims=ns;t%material%solve%grid%dims=ns;t%probe=max(2,min(ns-1,state%probe-offset+1))
  call reset_ports(handle)
  state=t
  x=state%x;y=state%y;z=state%z;info=[ns,0,state%probe];index=0
  do q=1,12
  do k=1,ns(3)
  do j=1,ns(2)
  do i=1,ns(1)
   index=index+1;final(index)=state%continuation%f(i,j,k,q)
  enddo
  enddo
  enddo
  enddo
  status=0
 end function
 integer(c_int) function sp_grid_session_attach(handle,global_dims,offset,core,probe_owner,exchange,reduce) &
   bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),intent(in)::global_dims(3),offset(3),core(3)
  integer(c_int),value::probe_owner
  type(c_funptr),value::exchange,reduce
  type(s_grid_session),pointer::state
  type(s_grid_parallel)::parallel
  status=1
  if(.not.c_associated(handle).or..not.c_associated(exchange).or..not.c_associated(reduce))return
  state=>session_state(handle)
  if(any(core<1).or.any(offset<0).or.any(offset+core>global_dims).or.any(state%dims/=core+2))return
  parallel%active=.true.;parallel%global_dims=global_dims;parallel%offset=offset;parallel%core=core
  parallel%probe_owner=probe_owner/=0;parallel%wall=state%boundary%wall
  parallel%exchange=exchange;parallel%reduce=reduce
  state%material%cp_periodic_local=core==global_dims.and..not.parallel%wall
  state%material%solve%grid%parallel=parallel;state%boundary%parallel=parallel
  status=0
 end function
 integer(c_int) function sp_grid_session_attach_eh(handle,global_dims,offset,core,probe_owner,exchange,reduce) &
   bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),intent(in)::global_dims(3),offset(3),core(3)
  integer(c_int),value::probe_owner
  type(c_funptr),value::exchange,reduce
  type(s_grid_session),pointer::state
  status=sp_grid_session_attach(handle,global_dims,offset,core,probe_owner,exchange,reduce)
  if(status/=0)return
  state=>session_state(handle)
  state%boundary%parallel%split_fields=.true.
  state%material%solve%grid%parallel%split_fields=.true.
 end function
 integer(c_int) function sp_grid_session_attach_overlap(handle,global_dims,offset,core,probe_owner,exchange,reduce) &
   bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),intent(in)::global_dims(3),offset(3),core(3)
  integer(c_int),value::probe_owner
  type(c_funptr),value::exchange,reduce
  type(s_grid_session),pointer::state
  status=sp_grid_session_attach_eh(handle,global_dims,offset,core,probe_owner,exchange,reduce)
  if(status/=0)return
  state=>session_state(handle)
  state%material%solve%grid%parallel%overlap_fields=.true.
 end function
 integer(c_int) function sp_grid_session_attach_reuse(handle,global_dims,offset,core,probe_owner,exchange,reduce) &
   bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),intent(in)::global_dims(3),offset(3),core(3)
  integer(c_int),value::probe_owner
  type(c_funptr),value::exchange,reduce
  type(s_grid_session),pointer::state
  status=sp_grid_session_attach_overlap(handle,global_dims,offset,core,probe_owner,exchange,reduce)
  if(status/=0)return
  state=>session_state(handle)
  state%material%solve%grid%parallel%reuse_synced_e=.true.
 end function
 integer(c_int) function sp_grid_session_attach_tensor(handle,global_dims,offset,core,probe_owner,exchange,reduce) &
   bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),intent(in)::global_dims(3),offset(3),core(3)
  integer(c_int),value::probe_owner
  type(c_funptr),value::exchange,reduce
  type(s_grid_session),pointer::state
  status=sp_grid_session_attach_reuse(handle,global_dims,offset,core,probe_owner,exchange,reduce)
  if(status/=0)return
  state=>session_state(handle)
  state%material%solve%grid%parallel%overlap_tensor=.true.
 end function
 integer(c_int) function sp_grid_session_attach_compact(handle,global_dims,offset,core,probe_owner,exchange,reduce) &
   bind(C) result(status)
  type(c_ptr),value::handle
  integer(c_int),intent(in)::global_dims(3),offset(3),core(3)
  integer(c_int),value::probe_owner
  type(c_funptr),value::exchange,reduce
  type(s_grid_session),pointer::state
  status=sp_grid_session_attach_tensor(handle,global_dims,offset,core,probe_owner,exchange,reduce)
  if(status/=0)return
  state=>session_state(handle)
  state%material%solve%grid%parallel%compact_tensor=.true.
 end function
 subroutine crop_last(a,ng,offset,ns,ios)
  real(8),allocatable,intent(inout)::a(:,:,:,:)
  integer,intent(in)::ng(3),offset(3),ns(3)
  integer,intent(out)::ios
  real(8),allocatable::out(:,:,:,:)
  integer::i,j,k,low,upper(3),gx,gy,gz
  ios=0
  if(.not.allocated(a))return
  low=lbound(a,1);upper=ns
  if(low==0)upper=ns+1
  allocate(out(low:upper(1),low:upper(2),low:upper(3),size(a,4)),stat=ios)
  if(ios/=0)return
  do k=low,upper(3)
  do j=low,upper(2)
  do i=low,upper(1)
   gx=modulo(offset(1)+i-2,ng(1))+1;gy=modulo(offset(2)+j-2,ng(2))+1;gz=modulo(offset(3)+k-2,ng(3))+1
   out(i,j,k,:)=a(gx,gy,gz,:)
  enddo
  enddo
  enddo
  call move_alloc(out,a)
 end subroutine
 subroutine crop_first(a,ng,offset,ns,ios)
  real(8),allocatable,intent(inout)::a(:,:,:,:)
  integer,intent(in)::ng(3),offset(3),ns(3)
  integer,intent(out)::ios
  real(8),allocatable::out(:,:,:,:)
  integer::i,j,k,low,upper(3),gx,gy,gz
  ios=0
  if(.not.allocated(a))return
  low=1;upper=ns
  allocate(out(size(a,1),ns(1),ns(2),ns(3)),stat=ios)
  if(ios/=0)return
  do k=low,upper(3)
  do j=low,upper(2)
  do i=low,upper(1)
   gx=modulo(offset(1)+i-2,ng(1))+1;gy=modulo(offset(2)+j-2,ng(2))+1;gz=modulo(offset(3)+k-2,ng(3))+1
   out(:,i,j,k)=a(:,gx,gy,gz)
  enddo
  enddo
  enddo
  call move_alloc(out,a)
 end subroutine
 subroutine crop_scalar(a,ng,offset,ns,ios)
  real(8),allocatable,intent(inout)::a(:,:,:)
  integer,intent(in)::ng(3),offset(3),ns(3)
  integer,intent(out)::ios
  real(8),allocatable::out(:,:,:)
  integer::i,j,k,low,upper(3),gx,gy,gz
  ios=0
  if(.not.allocated(a))return
  low=lbound(a,1);upper=ns
  if(low==0)upper=ns+1
  allocate(out(low:upper(1),low:upper(2),low:upper(3)),stat=ios)
  if(ios/=0)return
  do k=low,upper(3)
  do j=low,upper(2)
  do i=low,upper(1)
   gx=modulo(offset(1)+i-2,ng(1))+1;gy=modulo(offset(2)+j-2,ng(2))+1;gz=modulo(offset(3)+k-2,ng(3))+1
   out(i,j,k)=a(gx,gy,gz)
  enddo
  enddo
  enddo
  call move_alloc(out,a)
 end subroutine
 subroutine crop_auxiliary(a,ng,offset,ns,ios)
  real(8),allocatable,intent(inout)::a(:,:,:,:,:,:)
  integer,intent(in)::ng(3),offset(3),ns(3)
  integer,intent(out)::ios
  real(8),allocatable::out(:,:,:,:,:,:)
  integer::i,j,k,low,upper(3),source(3)
  ios=0
  if(.not.allocated(a))return
  low=1;upper=ns
  allocate(out(size(a,1),ns(1),ns(2),ns(3),size(a,5),size(a,6)),stat=ios)
  if(ios/=0)return
  do k=low,upper(3)
  do j=low,upper(2)
  do i=low,upper(1)
   source=modulo(offset+[i,j,k]-2,ng)+1
   out(:,i,j,k,:,:)=a(:,source(1),source(2),source(3),:,:)
  enddo
  enddo
  enddo
  call move_alloc(out,a)
 end subroutine
 subroutine crop_axis_rates(a,ng,offset,ns,ios)
  real(8),allocatable,intent(inout)::a(:,:,:)
  integer,intent(in)::ng(3),offset(3),ns(3)
  integer,intent(out)::ios
  real(8),allocatable::out(:,:,:)
  integer::i,d
  ios=0
  if(.not.allocated(a))return
  allocate(out(0:maxval(ns)+1,3,2),stat=ios)
  if(ios/=0)return
  out=1d0
  do d=1,3
  do i=0,ns(d)+1
   out(i,d,:)=a(modulo(offset(d)+i-2,ng(d))+1,d,:)
  enddo
  enddo
  call move_alloc(out,a)
 end subroutine
 ! Build only the owned tile and one halo, using global one-dimensional coordinates.
 integer(c_int) function sp_grid_tile_axes(ng,off,core,gx,gy,gz,probe,x,y,z,info) bind(C) result(status)
  integer(c_int),intent(in)::ng(3),off(3),core(3),probe(3)
  real(c_double),intent(in)::gx(ng(1)+1),gy(ng(2)+1),gz(ng(3)+1)
  real(c_double),intent(out)::x(core(1)+3),y(core(2)+3),z(core(3)+3)
  integer(c_int),intent(out)::info(7)
  integer::d,i,g,w,cycle
  real(8)::value,length
  status=1
  if(any(ng<2).or.any(core<1).or.any(off<0).or.any(off+core>ng))return
  do d=1,3
   length=global_face(d,ng(d)+1)-global_face(d,1)
   do i=1,ng(d)
    value=global_face(d,i+1)-global_face(d,i)
    if(.not.ieee_is_finite(value).or.value<=0d0)return
   enddo
   do i=1,core(d)+3
    g=off(d)+i-1;w=modulo(g-1,ng(d))+1;cycle=(g-w)/ng(d)
    value=global_face(d,w)+real(cycle,8)*length
    select case(d)
    case(1)
     x(i)=value
    case(2)
     y(i)=value
    case(3)
     z(i)=value
    end select
   enddo
  enddo
  info=[core+2,0,max(2,min(core+1,probe-off+1))];status=0
 contains
  real(8) function global_face(d,i) result(value)
   integer,intent(in)::d,i
   select case(d)
   case(1)
    value=gx(i)
   case(2)
    value=gy(i)
   case(3)
    value=gz(i)
   end select
  end function
 end function
 integer(c_int) function sp_grid_session_create_tile(nx,ny,nz,dt,gx,gy,gz,probe,nm,np,nids,ids, &
   wp,strength,omega,gamma,eps,rtol,maxiter,nprofile,profile,thickness,order,reflection,used,off,core,handle, &
   history,mat,src,bal,final) bind(C) result(status)
  integer(c_int),value::nx,ny,nz,nm,np,maxiter
  integer(c_int64_t),value::nids,nprofile
  real(c_double),value::dt,rtol,order,reflection
  real(c_double),intent(in)::gx(nx+1),gy(ny+1),gz(nz+1),profile(nprofile),thickness(2,3)
  integer(c_int),intent(in)::probe(3),used(0:nm),off(3),core(3)
  integer(c_int64_t),intent(in)::ids(nids)
  real(c_double),intent(in)::wp(nm),strength(np,3,3,nm),omega(np,nm),gamma(np,nm),eps(3,3,nm)
  type(c_ptr),intent(out)::handle
  real(c_double),intent(out)::history(10),mat(11),src(5),bal(7),final(*)
  real(c_double)::empty(1)
  empty=0d0
  status=tile_create(nx,ny,nz,dt,gx,gy,gz,probe,nm,np,nids,ids, &
   wp,strength,omega,gamma,eps,rtol,maxiter,nprofile,profile,thickness,order,reflection,used,off,core,handle, &
   history,mat,src,bal,final,0,empty,empty,empty,empty)
 end function
 ! As sp_grid_session_create_tile, followed by CP terms. cp_* are (ncp,nm) in Fortran order,
 ! i.e. C-contiguous [nm][ncp]; a term with a=b=omega=gamma=0 is padding. ncp must be positive.
 integer(c_int) function sp_grid_session_create_tile_cp(nx,ny,nz,dt,gx,gy,gz,probe,nm,np,nids,ids, &
   wp,strength,omega,gamma,eps,rtol,maxiter,nprofile,profile,thickness,order,reflection,used,off,core,handle, &
   history,mat,src,bal,final, &
   ncp,cp_a,cp_b,cp_omega,cp_gamma) bind(C) result(status)
  integer(c_int),value::nx,ny,nz,nm,np,maxiter
  integer(c_int64_t),value::nids,nprofile
  real(c_double),value::dt,rtol,order,reflection
  real(c_double),intent(in)::gx(nx+1),gy(ny+1),gz(nz+1),profile(nprofile),thickness(2,3)
  integer(c_int),intent(in)::probe(3),used(0:nm),off(3),core(3)
  integer(c_int64_t),intent(in)::ids(nids)
  real(c_double),intent(in)::wp(nm),strength(np,3,3,nm),omega(np,nm),gamma(np,nm),eps(3,3,nm)
  type(c_ptr),intent(out)::handle
  real(c_double),intent(out)::history(10),mat(11),src(5),bal(7),final(*)
  integer(c_int),value::ncp
  real(c_double),intent(in)::cp_a(max(ncp,0),nm),cp_b(max(ncp,0),nm),cp_omega(max(ncp,0),nm),cp_gamma(max(ncp,0),nm)
  handle=c_null_ptr;status=1
  if(ncp<1)return
  status=tile_create(nx,ny,nz,dt,gx,gy,gz,probe,nm,np,nids,ids, &
   wp,strength,omega,gamma,eps,rtol,maxiter,nprofile,profile,thickness,order,reflection,used,off,core,handle, &
   history,mat,src,bal,final,int(ncp),cp_a,cp_b,cp_omega,cp_gamma)
 end function
 integer(c_int) function tile_create(nx,ny,nz,dt,gx,gy,gz,probe,nm,np,nids,ids, &
   wp,strength,omega,gamma,eps,rtol,maxiter,nprofile,profile,thickness,order,reflection,used,off,core,handle, &
   history,mat,src,bal,final, &
   ncp,cp_a,cp_b,cp_omega,cp_gamma) result(status)
  integer(c_int),value::nx,ny,nz,nm,np,maxiter
  integer(c_int64_t),value::nids,nprofile
  real(c_double),value::dt,rtol,order,reflection
  real(c_double),intent(in)::gx(nx+1),gy(ny+1),gz(nz+1),profile(nprofile),thickness(2,3)
  integer(c_int),intent(in)::probe(3),used(0:nm),off(3),core(3)
  integer(c_int64_t),intent(in)::ids(nids)
  real(c_double),intent(in)::wp(nm),strength(np,3,3,nm),omega(np,nm),gamma(np,nm),eps(3,3,nm)
  type(c_ptr),intent(out)::handle
  real(c_double),intent(out)::history(10),mat(11),src(5),bal(7),final(*)
  integer,intent(in)::ncp
  real(c_double),intent(in)::cp_a(ncp,nm),cp_b(ncp,nm),cp_omega(ncp,nm),cp_gamma(ncp,nm)
  type(s_grid_session),pointer::state
  type(s_grid_session_handle),pointer::owner
  type(s_tensor_grid)::small
  integer::ns(3),ng(3),info(7),ios,d,i,j,k,q,g,w,prev,m,part,idx(3)
  integer(c_int64_t)::n
  real(8)::domain(2,3),minimum(3),speed,value,den,pi,limit,lower
  real(8),allocatable::wrapped(:,:),h(:,:),dual(:,:)
  integer,parameter::direction(12)=[2,3,3,1,1,2,2,3,3,1,1,2]
  integer,parameter::signs(12)=[1,-1,1,-1,1,-1,-1,1,-1,1,-1,1]
  handle=c_null_ptr;ng=[nx,ny,nz];ns=core+2;status=1
  if(nprofile/=3_c_int64_t*ns(1)*ns(2)*ns(3))return
  call allocate_session(owner,state,ios);status=2
  if(ios/=0)return
  allocate(state%x(ns(1)+1),state%y(ns(2)+1),state%z(ns(3)+1),stat=ios)
  if(ios/=0)goto 900
  status=sp_grid_tile_axes(ng,off,core,gx,gy,gz,probe,state%x,state%y,state%z,info)
  if(status/=0)goto 900
  state%dims=ns;state%modes=0;state%probe=info(5:7);state%dt=dt;state%profile=profile
  state%boundary%thickness=thickness;state%boundary%order=order;state%boundary%reflection=reflection
  call tensor_ld_input(state%material,ns,nm,np,nids,ids,wp,strength,omega,gamma,eps,dt,rtol,maxiter,status)
  if(status/=0)goto 900
  if(ncp>0)then
   call tensor_cp_input(state%material,ncp,cp_a,cp_b,cp_omega,cp_gamma,status)
   if(status/=0)goto 900
  endif
  state%vacuum_tile=ncp==0.and.used(0)==1.and.all(used(1:)==0).and.all(ids==0)
  lower=huge(1d0)
  if(used(0)/=0)lower=1d0
  do m=1,nm
   if(used(m)==0)cycle
   call tensor_input(small,[2,2,2],9_c_int64_t,eps(:,:,m),rtol,maxiter,status)
   if(status/=0)goto 900
   lower=min(lower,small%lower_bound)
  enddo
  state%material%solve%lower_bound=lower;speed=137.035999084d0;pi=acos(-1d0)
  allocate(wrapped(maxval(ns)+1,3),h(0:maxval(ns)+1,3),dual(0:maxval(ns)+1,3),stat=ios)
  status=2
  if(ios/=0)goto 900
  wrapped=0d0;h=0d0;dual=0d0
  do d=1,3
   domain(:,d)=[global_face(d,1),global_face(d,ng(d)+1)]
   minimum(d)=huge(1d0)
   do i=1,ng(d)
    minimum(d)=min(minimum(d),global_face(d,i+1)-global_face(d,i))
   enddo
   do i=0,ns(d)+1
    g=off(d)+i-1;w=modulo(g-1,ng(d))+1;prev=modulo(w-2,ng(d))+1
    h(i,d)=global_face(d,w+1)-global_face(d,w)
    value=global_face(d,prev+1)-global_face(d,prev)
    dual(i,d)=.5d0*value+.5d0*h(i,d)
    if(thickness(1,d)>0d0.and.w==1)dual(i,d)=.5d0*h(i,d)
    if(i>=1)wrapped(i,d)=global_face(d,w)
   enddo
  enddo
  call pml_prepare(state%boundary,ns,wrapped,h,dual,dt,speed,status,global_domain=domain)
  if(status/=0)goto 900
  call check_tensor_ld_boundary(state%material,state%boundary,ns,wrapped,h,status)
  if(status/=0)goto 900
  status=sp_local_grid_cfl(minimum,speed,limit)
  if(status/=0)goto 900
  limit=limit*sqrt(lower);status=1
  if(.not.ieee_is_finite(limit).or.dt>=limit)goto 900
  if(ncp>0)state%material%cp_periodic_local=core==ng.and..not.state%boundary%wall
  call tensor_ld_prepare(state%material,h,dual,status)
  if(status/=0)goto 900
  associate(t=>state%material%solve)
   t%old=0d0;t%pred=0d0;t%x=0d0;t%b=0d0;t%r=0d0;t%z=0d0;t%p=0d0;t%ap=0d0;t%displacement=0d0
  end associate
  allocate(state%continuation%f(0:ns(1)+1,0:ns(2)+1,0:ns(3)+1,12), &
   state%continuation%co(0:ns(1)+1,0:ns(2)+1,0:ns(3)+1,12), &
   state%continuation%oldh(0:ns(1)+1,0:ns(2)+1,0:ns(3)+1,3), &
   state%continuation%one(0:ns(1)+1,0:ns(2)+1,0:ns(3)+1), &
   state%continuation%ec1(0:ns(1)+1,0:ns(2)+1,0:ns(3)+1,3), &
   state%continuation%charge(ns(1),ns(2),ns(3)), &
   state%continuation%coord(maxval(ns)+1,3),state%continuation%cb(0:maxval(ns)+1),stat=ios)
  status=2
  if(ios/=0)goto 900
  associate(t=>state%continuation)
   t%f=0d0;t%co=0d0;t%oldh=0d0;t%one=1d0;t%ec1=1d0;t%charge=0d0;t%cb=1d0
   t%coord=0d0;t%coord(:ns(1)+1,1)=state%x;t%coord(:ns(2)+1,2)=state%y;t%coord(:ns(3)+1,3)=state%z
   t%h=h;t%dual=dual;t%length=domain(2,:)-domain(1,:);t%minimum=minimum;t%limit=limit;t%pi=pi
   t%source_work=0d0;t%source_integral=0d0;t%source_scale=0d0;t%source_gauss=0d0;t%budget_scale=0d0
   t%initial_energy=0d0;t%stats=0d0;t%stats(1)=limit;t%balance_stats=0d0
   t%last_history=0d0;t%last_material=0d0;t%last_source=0d0;t%last_balance=0d0
   t%last_source(2)=-0d0
   t%step=0;t%ready=.true.;t%tensor_active=.false.
   do d=1,3
    t%ec1(1:ns(1),1:ns(2),1:ns(3),d)=state%material%diag_minus(d,:,:,:)/state%material%diag_plus(d,:,:,:)
   enddo
   if(state%boundary%active)then
    allocate(t%decay(0:ns(1)+1,0:ns(2)+1,0:ns(3)+1,12), &
     t%port_nodes(ns(1),ns(2),ns(3)),stat=ios)
    if(ios/=0)goto 900
    t%decay=1d0;t%port_nodes=.false.
    call ledger_prepare(t%ledger,ns,status)
    if(status/=0)goto 900
   endif
   do k=1,ns(3)
   do j=1,ns(2)
   do i=1,ns(1)
    idx=[i,j,k]
    do q=1,12
     d=direction(q);den=h(idx(d),d)
     if(q<=6)den=dual(idx(d),d)
     t%co(i,j,k,q)=real(signs(q),8)*speed*dt/den
     if(allocated(t%decay))then
      part=1
      if(q>6)part=2
      t%co(i,j,k,q)=t%co(i,j,k,q)*state%boundary%factor(idx(d),d,part)
      t%decay(i,j,k,q)=state%boundary%decay(idx(d),d,part)
      if(q<=6)t%decay(i,j,k,q)=t%decay(i,j,k,q)*t%ec1(i,j,k,(q+1)/2)
     endif
     if(q<=6)t%co(i,j,k,q)=t%co(i,j,k,q)/state%material%diag_plus((q+1)/2,i,j,k)
    enddo
   enddo
   enddo
   enddo
  end associate
  call tensor_ld_matrix(state%material,1)
  if(.not.session_layout(state))then
   status=1;goto 900
  endif
  history=0d0;mat=0d0;src=state%continuation%last_source;bal=0d0
  do n=1,12_c_int64_t*ns(1)*ns(2)*ns(3)
   final(n)=0d0
  enddo
  handle=c_loc(owner);status=0;return
900 deallocate(owner)
 contains
  real(8) function global_face(d,i) result(value)
   integer,intent(in)::d,i
   select case(d)
   case(1)
    value=gx(i)
   case(2)
    value=gy(i)
   case(3)
    value=gz(i)
   end select
  end function
 end function
 subroutine check_tensor_ld_boundary(t,boundary,dims,coord,h,status)
  type(s_tensor_ld),intent(in)::t
  type(s_grid_pml),intent(in)::boundary
  integer,intent(in)::dims(3)
  real(8),intent(in)::coord(:,:),h(0:,:)
  integer,intent(out)::status
  integer::i,j,k,d,q,m,p
  real(8)::position(3),delta
  logical::contrast
  status=0
  if(.not.boundary%active)return
  status=5
  do k=1,dims(3)
  do j=1,dims(2)
  do i=1,dims(1)
  do d=1,3
   m=t%solve%grid%owner(d,i,j,k);contrast=.false.
   do q=1,3
    delta=0d0
    if(q==d)delta=1d0
    if(t%background(d,q,m)/=delta)contrast=.true.
   enddo
   if(m>0)then
    do p=1,t%np
     if(t%rootdiag(d,p,m)>0d0)contrast=.true.
    enddo
    do p=1,t%ncp
     if(.not.cp_padding(t%cp_a(p,m),t%cp_b(p,m),t%cp_omega(p,m),t%cp_gamma(p,m)))contrast=.true.
    enddo
   endif
   position=[coord(i,1),coord(j,2),coord(k,3)]
   select case(d)
   case(1)
    position(d)=position(d)+.5d0*h(i,d)
   case(2)
    position(d)=position(d)+.5d0*h(j,d)
   case(3)
    position(d)=position(d)+.5d0*h(k,d)
   end select
   if(contrast.and.pml_contains(boundary,position))return
  enddo
  enddo
  enddo
  enddo
  status=0
 end subroutine
 integer(c_int64_t) function sp_grid_session_storage_bytes(handle) bind(C) result(bytes)
  type(c_ptr),value::handle
  type(s_grid_session),pointer::t
  type(s_grid_session_handle),pointer::owner
  integer::m
  bytes=0
  if(.not.c_associated(handle))return
  call c_f_pointer(handle,owner)
  t=>owner%payload
  associate(port=>owner%ports)
   if(allocated(port%runs))bytes=bytes+4*size(port%runs,kind=c_int64_t)
   if(allocated(port%current))bytes=bytes+8*size(port%current,kind=c_int64_t)
   if(allocated(port%nodes))bytes=bytes+4*size(port%nodes,kind=c_int64_t)+8*(size(port%omega,kind=c_int64_t)+ &
    size(port%weights,kind=c_int64_t)+size(port%edge_volume,kind=c_int64_t))
  end associate
  if(allocated(t%x))bytes=bytes+size(t%x,kind=c_int64_t)*int(storage_size(t%x)/8,c_int64_t)
  if(allocated(t%y))bytes=bytes+size(t%y,kind=c_int64_t)*int(storage_size(t%y)/8,c_int64_t)
  if(allocated(t%z))bytes=bytes+size(t%z,kind=c_int64_t)*int(storage_size(t%z)/8,c_int64_t)
  if(allocated(t%profile))bytes=bytes+size(t%profile,kind=c_int64_t)*int(storage_size(t%profile)/8,c_int64_t)
  if(allocated(t%continuation%cb))bytes=bytes+ &
   size(t%continuation%cb,kind=c_int64_t)*int(storage_size(t%continuation%cb)/8,c_int64_t)
  if(allocated(t%continuation%h))bytes=bytes+size(t%continuation%h,kind=c_int64_t)*int(storage_size(t%continuation%h)/8,c_int64_t)
  if(allocated(t%continuation%dual))bytes=bytes+ &
   size(t%continuation%dual,kind=c_int64_t)*int(storage_size(t%continuation%dual)/8,c_int64_t)
  if(allocated(t%continuation%coord))bytes=bytes+ &
   size(t%continuation%coord,kind=c_int64_t)*int(storage_size(t%continuation%coord)/8,c_int64_t)
  if(allocated(t%continuation%charge))bytes=bytes+ &
   size(t%continuation%charge,kind=c_int64_t)*int(storage_size(t%continuation%charge)/8,c_int64_t)
  if(allocated(t%continuation%one))bytes=bytes+ &
   size(t%continuation%one,kind=c_int64_t)*int(storage_size(t%continuation%one)/8,c_int64_t)
  if(allocated(t%continuation%f))bytes=bytes+size(t%continuation%f,kind=c_int64_t)*int(storage_size(t%continuation%f)/8,c_int64_t)
  if(allocated(t%continuation%co))bytes=bytes+ &
   size(t%continuation%co,kind=c_int64_t)*int(storage_size(t%continuation%co)/8,c_int64_t)
  if(allocated(t%continuation%oldh))bytes=bytes+ &
   size(t%continuation%oldh,kind=c_int64_t)*int(storage_size(t%continuation%oldh)/8,c_int64_t)
  if(allocated(t%continuation%ec1))bytes=bytes+ &
   size(t%continuation%ec1,kind=c_int64_t)*int(storage_size(t%continuation%ec1)/8,c_int64_t)
  if(allocated(t%continuation%decay))bytes=bytes+ &
   size(t%continuation%decay,kind=c_int64_t)*int(storage_size(t%continuation%decay)/8,c_int64_t)
  if(allocated(t%continuation%port_nodes))bytes=bytes+ &
   size(t%continuation%port_nodes,kind=c_int64_t)*int(storage_size(t%continuation%port_nodes)/8,c_int64_t)
  if(allocated(t%continuation%ledger%electric))bytes=bytes+ &
   size(t%continuation%ledger%electric,kind=c_int64_t)*int(storage_size(t%continuation%ledger%electric)/8,c_int64_t)
  if(allocated(t%continuation%ledger%magnetic))bytes=bytes+ &
   size(t%continuation%ledger%magnetic,kind=c_int64_t)*int(storage_size(t%continuation%ledger%magnetic)/8,c_int64_t)
  if(allocated(t%continuation%ledger%previous))bytes=bytes+ &
   size(t%continuation%ledger%previous,kind=c_int64_t)*int(storage_size(t%continuation%ledger%previous)/8,c_int64_t)
  if(allocated(t%material%background))bytes=bytes+ &
   size(t%material%background,kind=c_int64_t)*int(storage_size(t%material%background)/8,c_int64_t)
  if(allocated(t%material%plus))bytes=bytes+size(t%material%plus,kind=c_int64_t)*int(storage_size(t%material%plus)/8,c_int64_t)
  if(allocated(t%material%minus))bytes=bytes+size(t%material%minus,kind=c_int64_t)*int(storage_size(t%material%minus)/8,c_int64_t)
  if(allocated(t%material%rootdiag))bytes=bytes+ &
   size(t%material%rootdiag,kind=c_int64_t)*int(storage_size(t%material%rootdiag)/8,c_int64_t)
  if(allocated(t%material%factor))bytes=bytes+ &
   size(t%material%factor,kind=c_int64_t)*int(storage_size(t%material%factor)/8,c_int64_t)
  if(allocated(t%material%omega))bytes=bytes+size(t%material%omega,kind=c_int64_t)*int(storage_size(t%material%omega)/8,c_int64_t)
  if(allocated(t%material%gamma))bytes=bytes+size(t%material%gamma,kind=c_int64_t)*int(storage_size(t%material%gamma)/8,c_int64_t)
  if(allocated(t%material%a))bytes=bytes+size(t%material%a,kind=c_int64_t)*int(storage_size(t%material%a)/8,c_int64_t)
  if(allocated(t%material%b))bytes=bytes+size(t%material%b,kind=c_int64_t)*int(storage_size(t%material%b)/8,c_int64_t)
  if(allocated(t%material%c))bytes=bytes+size(t%material%c,kind=c_int64_t)*int(storage_size(t%material%c)/8,c_int64_t)
  if(allocated(t%material%ld_buffer))bytes=bytes+8*size(t%material%ld_buffer,kind=c_int64_t)
  if(allocated(t%material%ld_cells))then
   do m=1,t%material%nm
    bytes=bytes+8*size(t%material%ld_cells(m)%values,kind=c_int64_t)
    associate(indices=>t%material%ld_cells(m)%indices)
     bytes=bytes+size(indices,kind=c_int64_t)*int(storage_size(indices)/8,c_int64_t)
    end associate
   enddo
  endif
  if(allocated(t%material%u))bytes=bytes+size(t%material%u,kind=c_int64_t)*int(storage_size(t%material%u)/8,c_int64_t)
  if(allocated(t%material%v))bytes=bytes+size(t%material%v,kind=c_int64_t)*int(storage_size(t%material%v)/8,c_int64_t)
  if(allocated(t%material%us))bytes=bytes+size(t%material%us,kind=c_int64_t)*int(storage_size(t%material%us)/8,c_int64_t)
  if(allocated(t%material%vs))bytes=bytes+size(t%material%vs,kind=c_int64_t)*int(storage_size(t%material%vs)/8,c_int64_t)
  if(allocated(t%material%cp_a))bytes=bytes+ &
   size(t%material%cp_a,kind=c_int64_t)*int(storage_size(t%material%cp_a)/8,c_int64_t)
  if(allocated(t%material%cp_b))bytes=bytes+ &
   size(t%material%cp_b,kind=c_int64_t)*int(storage_size(t%material%cp_b)/8,c_int64_t)
  if(allocated(t%material%cp_omega))bytes=bytes+ &
   size(t%material%cp_omega,kind=c_int64_t)*int(storage_size(t%material%cp_omega)/8,c_int64_t)
  if(allocated(t%material%cp_gamma))bytes=bytes+ &
   size(t%material%cp_gamma,kind=c_int64_t)*int(storage_size(t%material%cp_gamma)/8,c_int64_t)
  if(allocated(t%material%cp_alpha))bytes=bytes+ &
   size(t%material%cp_alpha,kind=c_int64_t)*int(storage_size(t%material%cp_alpha)/8,c_int64_t)
  if(allocated(t%material%cp_c2))bytes=bytes+ &
   size(t%material%cp_c2,kind=c_int64_t)*int(storage_size(t%material%cp_c2)/8,c_int64_t)
  if(allocated(t%material%cp_d))bytes=bytes+ &
   size(t%material%cp_d,kind=c_int64_t)*int(storage_size(t%material%cp_d)/8,c_int64_t)
  if(allocated(t%material%cp_c3))bytes=bytes+ &
   size(t%material%cp_c3,kind=c_int64_t)*int(storage_size(t%material%cp_c3)/8,c_int64_t)
  if(allocated(t%material%cp_cells))then
   do m=1,t%material%nm
    associate(cells=>t%material%cp_cells(m))
     bytes=bytes+size(cells%indices,kind=c_int64_t)*int(storage_size(cells%indices)/8,c_int64_t) &
      +size(cells%values,kind=c_int64_t)*int(storage_size(cells%values)/8,c_int64_t)
    end associate
   enddo
  endif
  if(allocated(t%material%cp_p))bytes=bytes+size(t%material%cp_p,kind=c_int64_t)*int(storage_size(t%material%cp_p)/8,c_int64_t)
  if(allocated(t%material%cp_j))bytes=bytes+size(t%material%cp_j,kind=c_int64_t)*int(storage_size(t%material%cp_j)/8,c_int64_t)
  if(allocated(t%material%cp_ps))bytes=bytes+size(t%material%cp_ps,kind=c_int64_t)*int(storage_size(t%material%cp_ps)/8,c_int64_t)
  if(allocated(t%material%cp_js))bytes=bytes+size(t%material%cp_js,kind=c_int64_t)*int(storage_size(t%material%cp_js)/8,c_int64_t)
  if(allocated(t%material%polarization))bytes=bytes+ &
   size(t%material%polarization,kind=c_int64_t)*int(storage_size(t%material%polarization)/8,c_int64_t)
  if(allocated(t%material%current))bytes=bytes+ &
   size(t%material%current,kind=c_int64_t)*int(storage_size(t%material%current)/8,c_int64_t)
  if(allocated(t%material%oldcurrent))bytes=bytes+ &
   size(t%material%oldcurrent,kind=c_int64_t)*int(storage_size(t%material%oldcurrent)/8,c_int64_t)
  if(allocated(t%material%predictor))bytes=bytes+ &
   size(t%material%predictor,kind=c_int64_t)*int(storage_size(t%material%predictor)/8,c_int64_t)
  if(allocated(t%material%diag_bg))bytes=bytes+ &
   size(t%material%diag_bg,kind=c_int64_t)*int(storage_size(t%material%diag_bg)/8,c_int64_t)
  if(allocated(t%material%diag_plus))bytes=bytes+ &
   size(t%material%diag_plus,kind=c_int64_t)*int(storage_size(t%material%diag_plus)/8,c_int64_t)
  if(allocated(t%material%diag_minus))bytes=bytes+ &
   size(t%material%diag_minus,kind=c_int64_t)*int(storage_size(t%material%diag_minus)/8,c_int64_t)
  if(allocated(t%material%solve%old))bytes=bytes+ &
   size(t%material%solve%old,kind=c_int64_t)*int(storage_size(t%material%solve%old)/8,c_int64_t)
  if(allocated(t%material%solve%pred))bytes=bytes+ &
   size(t%material%solve%pred,kind=c_int64_t)*int(storage_size(t%material%solve%pred)/8,c_int64_t)
  if(allocated(t%material%solve%b))bytes=bytes+ &
   size(t%material%solve%b,kind=c_int64_t)*int(storage_size(t%material%solve%b)/8,c_int64_t)
  if(allocated(t%material%solve%r))bytes=bytes+ &
   size(t%material%solve%r,kind=c_int64_t)*int(storage_size(t%material%solve%r)/8,c_int64_t)
  if(allocated(t%material%solve%z))bytes=bytes+ &
   size(t%material%solve%z,kind=c_int64_t)*int(storage_size(t%material%solve%z)/8,c_int64_t)
  if(allocated(t%material%solve%p))bytes=bytes+ &
   size(t%material%solve%p,kind=c_int64_t)*int(storage_size(t%material%solve%p)/8,c_int64_t)
  if(allocated(t%material%solve%ap))bytes=bytes+ &
   size(t%material%solve%ap,kind=c_int64_t)*int(storage_size(t%material%solve%ap)/8,c_int64_t)
  if(allocated(t%material%solve%x))bytes=bytes+ &
   size(t%material%solve%x,kind=c_int64_t)*int(storage_size(t%material%solve%x)/8,c_int64_t)
  if(allocated(t%material%solve%displacement))bytes=bytes+ &
   size(t%material%solve%displacement,kind=c_int64_t)*int(storage_size(t%material%solve%displacement)/8,c_int64_t)
  if(allocated(t%material%solve%grid%coefficient))bytes=bytes+ &
   size(t%material%solve%grid%coefficient,kind=c_int64_t)*int(storage_size(t%material%solve%grid%coefficient)/8,c_int64_t)
  if(allocated(t%material%solve%grid%weight))bytes=bytes+ &
   size(t%material%solve%grid%weight,kind=c_int64_t)*int(storage_size(t%material%solve%grid%weight)/8,c_int64_t)
  if(allocated(t%material%solve%grid%diag))bytes=bytes+ &
   size(t%material%solve%grid%diag,kind=c_int64_t)*int(storage_size(t%material%solve%grid%diag)/8,c_int64_t)
  if(allocated(t%material%solve%grid%volume))bytes=bytes+ &
   size(t%material%solve%grid%volume,kind=c_int64_t)*int(storage_size(t%material%solve%grid%volume)/8,c_int64_t)
  if(allocated(t%material%solve%grid%model_matrix))bytes=bytes+ &
   size(t%material%solve%grid%model_matrix,kind=c_int64_t)*int(storage_size(t%material%solve%grid%model_matrix)/8,c_int64_t)
  if(allocated(t%material%solve%grid%owner))bytes=bytes+ &
   size(t%material%solve%grid%owner,kind=c_int64_t)*int(storage_size(t%material%solve%grid%owner)/8,c_int64_t)
  if(allocated(t%boundary%factor))bytes=bytes+ &
   size(t%boundary%factor,kind=c_int64_t)*int(storage_size(t%boundary%factor)/8,c_int64_t)
  if(allocated(t%boundary%decay))bytes=bytes+size(t%boundary%decay,kind=c_int64_t)*int(storage_size(t%boundary%decay)/8,c_int64_t)
  if(allocated(t%boundary%rate))bytes=bytes+size(t%boundary%rate,kind=c_int64_t)*int(storage_size(t%boundary%rate)/8,c_int64_t)
 end function
 integer(c_int) function sp_grid_session_create(nx,ny,nz,dt,x,y,z,probe,nm,np,nids,ids, &
   wp,strength,omega,gamma,eps,rtol,maxiter,nprofile,profile,thickness,order,reflection,handle, &
   history,material_history,source_history,balance_history,final) bind(C) result(status)
  integer(c_int),value::nx,ny,nz,nm,np,maxiter
  integer(c_int64_t),value::nids,nprofile
  real(c_double),value::dt,rtol,order,reflection
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),profile(nprofile),thickness(2,3)
  integer(c_int),intent(in)::probe(3)
  integer(c_int64_t),intent(in)::ids(nids)
  real(c_double),intent(in)::wp(nm),strength(np,3,3,nm),omega(np,nm),gamma(np,nm),eps(3,3,nm)
  type(c_ptr),intent(out)::handle
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7),final(*)
  real(c_double)::empty(1)
  empty=0d0
  status=session_create(nx,ny,nz,dt,x,y,z,probe,nm,np,nids,ids, &
   wp,strength,omega,gamma,eps,rtol,maxiter,nprofile,profile,thickness,order,reflection,handle, &
   history,material_history,source_history,balance_history,final,0,empty,empty,empty,empty)
 end function
 ! As sp_grid_session_create, followed by CP terms. cp_* are (ncp,nm) in Fortran order,
 ! i.e. C-contiguous [nm][ncp]; a term with a=b=omega=gamma=0 is padding. ncp must be positive.
 integer(c_int) function sp_grid_session_create_cp(nx,ny,nz,dt,x,y,z,probe,nm,np,nids,ids, &
   wp,strength,omega,gamma,eps,rtol,maxiter,nprofile,profile,thickness,order,reflection,handle, &
   history,material_history,source_history,balance_history,final, &
   ncp,cp_a,cp_b,cp_omega,cp_gamma) bind(C) result(status)
  integer(c_int),value::nx,ny,nz,nm,np,maxiter
  integer(c_int64_t),value::nids,nprofile
  real(c_double),value::dt,rtol,order,reflection
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),profile(nprofile),thickness(2,3)
  integer(c_int),intent(in)::probe(3)
  integer(c_int64_t),intent(in)::ids(nids)
  real(c_double),intent(in)::wp(nm),strength(np,3,3,nm),omega(np,nm),gamma(np,nm),eps(3,3,nm)
  type(c_ptr),intent(out)::handle
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7),final(*)
  integer(c_int),value::ncp
  real(c_double),intent(in)::cp_a(max(ncp,0),nm),cp_b(max(ncp,0),nm),cp_omega(max(ncp,0),nm),cp_gamma(max(ncp,0),nm)
  handle=c_null_ptr;status=1
  if(ncp<1)return
  status=session_create(nx,ny,nz,dt,x,y,z,probe,nm,np,nids,ids, &
   wp,strength,omega,gamma,eps,rtol,maxiter,nprofile,profile,thickness,order,reflection,handle, &
   history,material_history,source_history,balance_history,final,int(ncp),cp_a,cp_b,cp_omega,cp_gamma)
 end function
 ! 0: CP terms present (stored-energy balance not applicable), 1: LD only, -1: no state.
 integer(c_int) function sp_grid_session_energy_applicable(handle) bind(C) result(flag)
  type(c_ptr),value::handle
  type(s_grid_session),pointer::state
  flag=-1
  if(.not.c_associated(handle))return
  state=>session_state(handle)
  flag=1
  if(state%material%ncp>0.or.state%continuation%wave%axis/=0)flag=0
 end function
 ! Smallest eigenvalue of eps(:,:,m)+2*pi*dt*sum(c2+d)*I over materials with active CP terms,
 ! i.e. the implicit E matrix of a CP material (CP materials carry no LD poles).
 ! Status 0 OK, 1 no active CP term or invalid size/dt, 4 nonfinite input.
 integer(c_int) function sp_grid_cp_plus_eigenvalue(nm,eps,ncp,cp_a,cp_b,cp_omega,cp_gamma,dt,minimum,material) &
   bind(C) result(status)
  integer(c_int),value::nm,ncp
  real(c_double),value::dt
  real(c_double),intent(in)::eps(3,3,max(nm,0)),cp_a(max(ncp,0),max(nm,0)),cp_b(max(ncp,0),max(nm,0))
  real(c_double),intent(in)::cp_omega(max(ncp,0),max(nm,0)),cp_gamma(max(ncp,0),max(nm,0))
  real(c_double),intent(out)::minimum
  integer(c_int),intent(out)::material
  real(8)::matrix(3,3),value
  integer::m,q,d,e
  logical::active
  minimum=0d0;material=0;status=1
  if(nm<1.or.ncp<1)return
  status=4
  if(.not.ieee_is_finite(dt))return
  do m=1,nm
   do e=1,3
   do d=1,3
    if(.not.ieee_is_finite(eps(d,e,m)))return
   enddo
   enddo
   do q=1,ncp
    if(.not.ieee_is_finite(cp_a(q,m)).or..not.ieee_is_finite(cp_b(q,m)))return
    if(.not.ieee_is_finite(cp_omega(q,m)).or..not.ieee_is_finite(cp_gamma(q,m)))return
   enddo
  enddo
  status=1
  if(dt<=0d0)return
  do m=1,nm
   active=.false.
   do q=1,ncp
    if(.not.cp_padding(cp_a(q,m),cp_b(q,m),cp_omega(q,m),cp_gamma(q,m)))active=.true.
   enddo
   if(.not.active)cycle
   matrix=eps(:,:,m);value=cp_plus_shift(int(ncp),cp_a(:,m),cp_b(:,m),cp_omega(:,m),cp_gamma(:,m),dt,.false.)
   do d=1,3
    matrix(d,d)=matrix(d,d)+value
   enddo
   value=symmetric_min_eigenvalue(matrix)
   if(material==0.or..not.(value>=minimum))then
    minimum=value;material=m
   endif
  enddo
  status=0
  if(material==0)status=1
  if(material>0)then
   if(.not.ieee_is_finite(minimum))status=4
  endif
 end function
 integer(c_int) function session_create(nx,ny,nz,dt,x,y,z,probe,nm,np,nids,ids, &
   wp,strength,omega,gamma,eps,rtol,maxiter,nprofile,profile,thickness,order,reflection,handle, &
   history,material_history,source_history,balance_history,final, &
   ncp,cp_a,cp_b,cp_omega,cp_gamma) result(status)
  integer(c_int),value::nx,ny,nz,nm,np,maxiter
  integer(c_int64_t),value::nids,nprofile
  real(c_double),value::dt,rtol,order,reflection
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),profile(nprofile),thickness(2,3)
  integer(c_int),intent(in)::probe(3)
  integer(c_int64_t),intent(in)::ids(nids)
  real(c_double),intent(in)::wp(nm),strength(np,3,3,nm),omega(np,nm),gamma(np,nm),eps(3,3,nm)
  type(c_ptr),intent(out)::handle
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7),final(*)
  integer,intent(in)::ncp
  real(c_double),intent(in)::cp_a(ncp,nm),cp_b(ncp,nm),cp_omega(ncp,nm),cp_gamma(ncp,nm)
  type(s_grid_session),pointer::state
  type(s_grid_session_handle),pointer::owner
  real(8)::dummy(1)
  integer::ios
  handle=c_null_ptr;status=1
  if(min(nx,ny,nz)<2.or.nprofile/=3_c_int64_t*nx*ny*nz)return
  call allocate_session(owner,state,ios);status=2
  if(ios/=0)return
  state%dims=[nx,ny,nz];state%dt=dt;state%modes=0;state%probe=probe
  state%x=x;state%y=y;state%z=z;state%profile=profile
  state%boundary%thickness=thickness;state%boundary%order=order;state%boundary%reflection=reflection
  call tensor_ld_input(state%material,state%dims,nm,np,nids,ids,wp,strength,omega,gamma,eps,dt,rtol,maxiter,status)
  if(status==0.and.ncp>0)call tensor_cp_input(state%material,ncp,cp_a,cp_b,cp_omega,cp_gamma,status)
  if(status==0)status=session_run(state,0,dummy,history,material_history,source_history,balance_history,final)
  if(status/=0)then
   deallocate(owner);return
  endif
  handle=c_loc(owner)
 end function
 ! Export from an accepted payload; a rejected rank must not expose its
 ! trial fields through another rank's public field buffer.
 subroutine export_session_fields(state,final)
  type(s_grid_session),intent(in)::state
  real(8),intent(inout)::final(*)
  integer::nx,i,j,k,q
  integer(c_int64_t)::offset
  nx=state%dims(1);offset=0
  do q=1,12
  do k=1,state%dims(3)
  do j=1,state%dims(2)
   final(offset+1:offset+nx)=state%continuation%f(1:nx,j,k,q)
   offset=offset+nx
  enddo
  enddo
  enddo
 end subroutine

 integer(c_int) function sp_grid_session_step(handle,sample,history,material_history, &
   source_history,balance_history,final) bind(C) result(status)
  type(c_ptr),value::handle
  real(c_double),value::sample
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7)
  real(c_double),intent(inout)::final(*)
  type(s_grid_session),pointer::state
  type(s_grid_session_handle),pointer::owner
  type(s_grid_session),allocatable::trial
  real(8)::hist(10,0:1),mat(11,0:1),src(5,0:1),bal(7,0:1),samples(1),unexported(1)
  integer::ios
  status=1
  if(.not.c_associated(handle))return
  call c_f_pointer(handle,owner)
  state=>owner%payload
  status=0
  if(.not.ieee_is_finite(sample))status=1
  if(status==0)then
   allocate(trial,stat=ios)
   if(ios/=0)status=2
  endif
  call parallel_status(state%material%solve%grid%parallel,status)
  if(status/=0)return
  trial=state;samples=sample
  status=session_run(trial,1,samples,hist,mat,src,bal,unexported,export_fields=.false.)
  call parallel_status(state%material%solve%grid%parallel,status)
  if(status/=0)return
  call move_alloc(trial,owner%payload)
  call export_session_fields(owner%payload,final)
  history=hist(:,1);material_history=mat(:,1);source_history=src(:,1);balance_history=bal(:,1)
 end function
 ! Independent live candidates for fixed-point coupling; never disk replay.
 integer(c_int) function sp_grid_session_clone(handle,backup) bind(C) result(status)
  type(c_ptr),value::handle
  type(c_ptr),intent(out)::backup
  type(s_grid_session),pointer::state,candidate
  type(s_grid_session_handle),pointer::candidate_owner
  integer::ios
  backup=c_null_ptr;status=1
  if(.not.c_associated(handle))return
  state=>session_state(handle)
  call allocate_session(candidate_owner,candidate,ios);status=0
  if(ios/=0)status=2
  call parallel_status(state%material%solve%grid%parallel,status)
  if(status/=0)then
   if(ios==0)deallocate(candidate_owner)
   return
  endif
  candidate=state;backup=c_loc(candidate_owner)
 end function
 integer(c_int) function sp_grid_session_assign(handle,backup,history,mat,src,bal,final) bind(C) result(status)
  type(c_ptr),value::handle,backup
  real(c_double),intent(out)::history(10),mat(11),src(5),bal(7),final(*)
  type(s_grid_session),pointer::state,candidate
  integer::nx,ny,nz
  integer(c_int64_t)::n
  status=1
  if(.not.c_associated(handle).or..not.c_associated(backup))return
  state=>session_state(handle);candidate=>session_state(backup)
  if(any(state%dims/=candidate%dims).or.state%dt/=candidate%dt)return
  call reset_ports(handle)
  state=candidate
  history=state%continuation%last_history;mat=state%continuation%last_material
  src=state%continuation%last_source;bal=state%continuation%last_balance
  nx=state%dims(1);ny=state%dims(2);nz=state%dims(3);n=12_c_int64_t*nx*ny*nz
  final(1:n)=reshape(state%continuation%f(1:nx,1:ny,1:nz,1:12),[n]);status=0
 end function
 ! Causal prediction from one, two or three past spatial E/H frames.
 integer(c_int) function sp_grid_predict_fields(np,nt,values,predicted) bind(C) result(status)
  integer(c_int),value::np,nt
  real(c_double),intent(in)::values(3,np,nt)
  real(c_double),intent(out)::predicted(3,np)
  integer::i,d,t
  real(8)::weights(3,3),value
  status=1
  if(np<0.or.nt<1.or.nt>3)return
  weights=0d0;weights(1,1)=1d0;weights(1:2,2)=[-1d0,2d0];weights(:,3)=[1d0,-3d0,3d0]
  do i=1,np
  do d=1,3
   value=0d0
   do t=1,nt
    if(.not.ieee_is_finite(values(d,i,t)))return
    value=value+weights(t,nt)*values(d,i,t)
   enddo
   if(.not.ieee_is_finite(value))return
   predicted(d,i)=value
  enddo
  enddo
  status=0
 end function

 ! Collinear quadratic polarization on an electric Yee component.
 integer(c_int) function sp_grid_chi2_axis_current(n,dt,old_e,new_e,d_pm_v,current) bind(C) result(status)
  integer(c_int64_t),value::n
  real(c_double),value::dt
  real(c_double),intent(in)::old_e(n),new_e(n),d_pm_v(n)
  real(c_double),intent(out)::current(n)
  ! (10^-12 m/V) times the atomic electric field in V/m, times 2/(4*pi).
  real(c_double),parameter::factor=0.514220675112d0/(2d0*acos(-1d0))
  integer(c_int64_t)::i
  status=1
  if(n<1.or..not.ieee_is_finite(dt).or.dt<=0d0)return
  do i=1,n
   if(.not.ieee_is_finite(old_e(i)).or..not.ieee_is_finite(new_e(i)).or..not.ieee_is_finite(d_pm_v(i)))return
   if(d_pm_v(i)==0d0)then
    current(i)=0d0
   else
    current(i)=factor*d_pm_v(i)*((new_e(i)-old_e(i))/dt)*(new_e(i)+old_e(i))
    if(.not.ieee_is_finite(current(i)))return
   endif
  enddo
  status=0
 end function

 ! Explicit time-dependent current, added to the configured illumination source.
 integer(c_int) function sp_grid_session_step_current(handle,sample,ncurrent,current,history, &
   material_history,source_history,balance_history,final) bind(C) result(status)
  type(c_ptr),value::handle
  real(c_double),value::sample
  integer(c_int64_t),value::ncurrent
  real(c_double),intent(in)::current(ncurrent)
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7)
  real(c_double),intent(inout)::final(*)
  status=step_ports(handle,sample,ncurrent,current,history,material_history,source_history,balance_history,final)
 end function
 integer(c_int) function step_ports(handle,sample,ncurrent,current,history, &
   material_history,source_history,balance_history,final,runs) result(status)
  type(c_ptr),value::handle
  real(c_double),value::sample
  integer(c_int64_t),value::ncurrent
  real(c_double),intent(in)::current(ncurrent)
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7)
  real(c_double),intent(inout)::final(*)
  integer(c_int),optional,intent(in)::runs(:,:)
  type(s_grid_session),pointer::state
  type(s_grid_session_handle),pointer::owner
  type(s_grid_session),allocatable::trial
  real(8)::hist(10,0:1),mat(11,0:1),src(5,0:1),bal(7,0:1),samples(1),unexported(1)
  integer::ios
  integer(c_int64_t)::i
  status=1
  if(.not.c_associated(handle))return
  call c_f_pointer(handle,owner)
  state=>owner%payload
  status=0
  if(ncurrent/=size(state%profile,kind=c_int64_t))status=1
  if(.not.ieee_is_finite(sample))status=1
  do i=1,ncurrent
   if(.not.ieee_is_finite(current(i)))status=1
  enddo
  if(status==0)then
   allocate(trial,stat=ios)
   if(ios/=0)status=2
  endif
  call parallel_status(state%material%solve%grid%parallel,status)
  if(status/=0)return
  trial=state
  trial%profile=sample*state%profile+current;samples=1d0
  status=session_run(trial,1,samples,hist,mat,src,bal,unexported,export_fields=.false.,runs=runs)
  call parallel_status(state%material%solve%grid%parallel,status)
  if(status/=0)return
  trial%continuation%source_integral=state%continuation%source_integral+state%dt*sample
  call move_alloc(state%profile,trial%profile)
  call move_alloc(trial,owner%payload)
  call export_session_fields(owner%payload,final)
  history=hist(:,1);material_history=mat(:,1);source_history=src(:,1);balance_history=bal(:,1)
 end function

 ! Explicit outer-transaction path. Caller must retain and restore a live clone
 ! after rejection. Field reads use sp_grid_session_sample, not the stale export buffer.
 integer(c_int) function sp_grid_session_step_current_fast(handle,sample,ncurrent,current,history, &
   material_history,source_history,balance_history) bind(C) result(status)
  type(c_ptr),value::handle
  real(c_double),value::sample
  integer(c_int64_t),value::ncurrent
  real(c_double),intent(in)::current(ncurrent)
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7)
  status=step_ports_fast(handle,sample,ncurrent,current,history,material_history,source_history,balance_history)
 end function
 integer(c_int) function step_ports_fast(handle,sample,ncurrent,current,history, &
   material_history,source_history,balance_history,runs,intermediate) result(status)
  logical,optional,intent(in)::intermediate
  type(c_ptr),value::handle
  real(c_double),value::sample
  integer(c_int64_t),value::ncurrent
  real(c_double),intent(in)::current(ncurrent)
  real(c_double),intent(out)::history(10),material_history(11),source_history(5),balance_history(7)
  integer(c_int),optional,intent(in)::runs(:,:)
  type(s_grid_session),pointer::state
  real(8)::hist(10,0:1),mat(11,0:1),src(5,0:1),bal(7,0:1),samples(1),dummy(1),integral
  integer(c_int64_t)::i
  real(8)::votes(2)
  logical::vacuum
  status=1
  if(.not.c_associated(handle))return
  state=>session_state(handle);status=0
  if(ncurrent/=size(state%profile,kind=c_int64_t))status=1
  if(.not.ieee_is_finite(sample))status=1
  ! Agree on overflow in the combined drive before entering the halo steps.
  if(status==0)then
   do i=1,ncurrent
    if(.not.ieee_is_finite(current(i)))then
     status=1
    else if(.not.ieee_is_finite(sample*state%profile(i)+current(i)))then
     status=1
    endif
   enddo
  endif
  ! Piggyback consensus on current admission. Never branch on local IDs.
  vacuum=.false.
  associate(group=>state%material%solve%grid%parallel)
   if(group%active.and..not.group%split_fields)then
    votes=[real(status,8),merge(0d0,1d0,state%vacuum_tile)]
    call parallel_sums(group,votes,status)
    if(status/=0.or..not.ieee_is_finite(votes(1)).or..not.ieee_is_finite(votes(2)))then
     status=6
    else
     if(votes(1)/=0d0)status=1
     vacuum=votes(2)==0d0
    endif
   else
    call parallel_status(group,status)
   endif
  end associate
  if(status/=0)return
  integral=state%continuation%source_integral+state%dt*sample
  samples=1d0
  status=session_run(state,1,samples,hist,mat,src,bal,dummy,export_fields=.false., &
   parallel_performance=state%material%solve%grid%parallel%active,drive=sample,external_j=current,vacuum=vacuum, &
   runs=runs,intermediate=intermediate)
  call parallel_status(state%material%solve%grid%parallel,status)
  if(status/=0)return
  state%continuation%source_integral=integral
  history=hist(:,1);material_history=mat(:,1);source_history=src(:,1);balance_history=bal(:,1)
 end function

 ! Volume adjoint of grid_sample_values for an electric point dipole.
 ! offsets are zero-based global indices of local cell1 (including MPI ghosts).
 integer(c_int) function sp_grid_dipole_current(ng,x,y,z,nlocal,offset,position,pold,pnew,dt,current) &
   bind(C) result(status)
  integer(c_int),intent(in)::ng(3),nlocal(3),offset(3)
  real(c_double),intent(in)::x(ng(1)+1),y(ng(2)+1),z(ng(3)+1),position(3),pold(3),pnew(3)
  real(c_double),value::dt
  real(c_double),intent(out)::current(nlocal(1),nlocal(2),nlocal(3),3)
  real(8),allocatable::axis(:,:)
  real(8)::w(3),left,right,weight,volume,width,previous,rate
  integer::d,a,i,j,k,lo,hi,mid,index(3),bits(3),global(3),local(3),ios
  status=1
  if(any(ng<2).or.any(nlocal<1))return
  if(.not.ieee_is_finite(dt).or.dt<=0d0)return
  do a=1,3
   if(.not.ieee_is_finite(position(a)).or..not.ieee_is_finite(pold(a)).or..not.ieee_is_finite(pnew(a)))return
  enddo
  allocate(axis(maxval(ng)+1,3),stat=ios);status=2
  if(ios/=0)return
  axis=0d0;axis(:ng(1)+1,1)=x;axis(:ng(2)+1,2)=y;axis(:ng(3)+1,3)=z
  status=1
  do a=1,3
   do i=1,ng(a)+1
    if(.not.ieee_is_finite(axis(i,a)))return
    if(i>1)then
     if(axis(i,a)<=axis(i-1,a))return
    endif
   enddo
  enddo
  current=0d0
  do d=1,3
   rate=(pnew(d)-pold(d))/dt
   if(.not.ieee_is_finite(rate))return
   do a=1,3
    lo=1;hi=ng(a)
    if(position(a)<coordinate(a,lo,d).or.position(a)>coordinate(a,hi,d))return
    do while(hi-lo>1)
     mid=(lo+hi)/2
     if(coordinate(a,mid,d)<=position(a))then
      lo=mid
     else
      hi=mid
     endif
    enddo
    left=coordinate(a,lo,d);right=coordinate(a,hi,d)
    w(a)=(position(a)-left)/(right-left);index(a)=lo
   enddo
   do k=0,1
   do j=0,1
   do i=0,1
    bits=[i,j,k];global=index+bits;local=global-offset
    if(any(local<1).or.any(local>nlocal))cycle
    weight=1d0;volume=1d0
    do a=1,3
     if(bits(a)==0)then
      weight=weight*(1d0-w(a))
     else
      weight=weight*w(a)
     endif
     width=axis(global(a)+1,a)-axis(global(a),a)
     if(a/=d)then
      previous=axis(ng(a)+1,a)-axis(ng(a),a)
      if(global(a)>1)previous=axis(global(a),a)-axis(global(a)-1,a)
      width=.5d0*(width+previous)
     endif
     volume=volume*width
    enddo
    current(local(1),local(2),local(3),d)=rate*weight/volume
   enddo
   enddo
   enddo
  enddo
  status=0
 contains
  real(8) function coordinate(a,i,d) result(value)
   integer,intent(in)::a,i,d
   value=axis(i,a)
   if(a==d)value=.5d0*(axis(i,a)+axis(i+1,a))
  end function
 end function
 integer(c_int) function sp_grid_session_close(handle) bind(C) result(status)
  type(c_ptr),intent(inout)::handle
  type(s_grid_session_handle),pointer::owner
  status=1
  if(.not.c_associated(handle))return
  call c_f_pointer(handle,owner);deallocate(owner);handle=c_null_ptr;status=0
 end function
 integer function session_run(state,steps,samples,hist,mat,src,bal,final,export_fields,parallel_performance, &
   drive,external_j,vacuum,runs,intermediate) result(status)
  logical,optional,intent(in)::intermediate
  integer(c_int),optional,intent(in)::runs(:,:)
  logical,optional,intent(in)::vacuum
  real(8),optional,intent(in)::drive,external_j(*)
  logical,optional,intent(in)::parallel_performance
  type(s_grid_session),intent(inout)::state
  integer,intent(in)::steps
  real(8),intent(in)::samples(*)
  real(8),intent(out)::hist(10,0:steps),mat(11,0:steps),src(5,0:steps),bal(7,0:steps),final(*)
  real(8)::stats(24),bstats(3),epsilon_one(1),center(3)
  real(8),allocatable::charge(:,:,:)
  logical,intent(in),optional::export_fields
  integer(c_int64_t)::nexport
  integer::nx,ny,nz,ios
  nx=state%dims(1);ny=state%dims(2);nz=state%dims(3);epsilon_one=1d0;center=0d0
  ! Detach while grid_check also owns the continuation. No aliased arguments.
  if(state%continuation%ready)then
   call move_alloc(state%continuation%charge,charge)
  else
   allocate(charge(nx,ny,nz),stat=ios);status=2
   if(ios/=0)return
  endif
  nexport=12_c_int64_t*nx*ny*nz
  if(present(export_fields))then
   if(.not.export_fields)nexport=0
  endif
  status=grid_check(nx,ny,nz,steps,state%dt,137.035999084d0,state%x,state%y,state%z, &
   state%modes,3,0,center,1d0,state%probe,0,nexport,hist,stats,final,1_c_int64_t,epsilon_one, &
   material_history=mat,tensor_material=state%material,nprofile=int(size(state%profile),c_int64_t), &
   profile=state%profile,samples=samples,initial_amplitude=0d0,source_history=src,charge=charge, &
   boundary=state%boundary,balance_history=bal,balance_stats=bstats,continuation=state%continuation, &
   parallel=state%material%solve%grid%parallel,parallel_performance=parallel_performance, &
   drive=drive,external_j=external_j,vacuum=vacuum,runs=runs,intermediate=intermediate)
  call move_alloc(charge,state%continuation%charge)
  associate(p=>state%material%solve%grid%parallel)
   p%electric_halo_ready=status==0.and.steps>0.and.p%reuse_synced_e.and..not.any(p%wall)
  end associate
 end function
 integer(c_int) function sp_vacuum_grid_check(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis, &
   packet_axis,center,width,probe,uniform_reference,nfinal,history,stats,final) bind(C) result(status)
  integer(c_int),value::nx,ny,nz,steps,seed_axis,packet_axis,uniform_reference
  integer(c_int64_t),value::nfinal
  real(c_double),value::dt,speed,width
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),center(3)
  integer(c_int),intent(in)::modes(3),probe(3)
  real(c_double),intent(out)::history(10,0:steps),stats(24),final(*)
  real(c_double)::permittivity(1)
  permittivity=1d0
  status=grid_check(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis,packet_axis,center,width,probe, &
    uniform_reference,nfinal,history,stats,final,1_c_int64_t,permittivity)
 end function
 integer(c_int) function sp_absorbing_grid_response(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis, &
   packet_axis,center,width,probe,uniform_reference,nfinal,history,stats,final, &
   nprofile,profile,samples,initial_amplitude,source_history,charge,thickness,order,reflection,boundary_stats, &
   balance_history,balance_stats) &
   bind(C) result(status)
  integer(c_int),value::nx,ny,nz,steps,seed_axis,packet_axis,uniform_reference
  integer(c_int64_t),value::nfinal,nprofile
  real(c_double),value::dt,speed,width,initial_amplitude,order,reflection
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),center(3),profile(*),samples(*),thickness(2,3)
  integer(c_int),intent(in)::modes(3),probe(3)
  real(c_double),intent(out)::history(10,0:steps),stats(24),final(*),source_history(5,0:steps),charge(nx,ny,nz)
  real(c_double),intent(out)::boundary_stats(3),balance_history(7,0:steps),balance_stats(3)
  real(c_double)::vacuum(1)
  type(s_grid_pml)::boundary
  vacuum=1d0;boundary%thickness=thickness;boundary%order=order;boundary%reflection=reflection
  status=grid_check(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis,packet_axis,center,width,probe, &
    uniform_reference,nfinal,history,stats,final,1_c_int64_t,vacuum, &
    nprofile=nprofile,profile=profile,samples=samples,initial_amplitude=initial_amplitude, &
    source_history=source_history,charge=charge,boundary=boundary,balance_history=balance_history,balance_stats=balance_stats)
  boundary_stats=boundary%stats
 end function
 integer(c_int) function sp_dielectric_grid_response(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis, &
   packet_axis,center,width,probe,uniform_reference,nfinal,history,stats,final,n_epsilon,permittivity, &
   extension,nprofile,profile,samples,initial_amplitude,source_history,charge, &
   thickness,order,reflection,boundary_stats,balance_history,balance_stats) bind(C) result(status)
  integer(c_int),value::extension
  integer(c_int64_t),value::nprofile
  real(c_double),value::initial_amplitude,order,reflection
  real(c_double),intent(in)::profile(*),samples(*),thickness(2,3)
  real(c_double),intent(out)::source_history(*),charge(*),boundary_stats(3),balance_history(*),balance_stats(3)
  integer(c_int),value::nx,ny,nz,steps,seed_axis,packet_axis,uniform_reference
  integer(c_int64_t),value::nfinal
  real(c_double),value::dt,speed,width
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),center(3)
  integer(c_int),intent(in)::modes(3),probe(3)
  real(c_double),intent(out)::history(10,0:steps),stats(24),final(*)
  integer(c_int64_t),value::n_epsilon
  real(c_double),intent(in)::permittivity(*)
  status=configured_grid(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis,packet_axis,center,width,probe, &
    uniform_reference,nfinal,history,stats,final,n_epsilon,permittivity, &
   extension=extension,nprofile=nprofile,profile=profile,samples=samples, &
   initial_amplitude=initial_amplitude,source_history=source_history,charge=charge, &
   thickness=thickness,order=order,reflection=reflection,boundary_stats=boundary_stats, &
   balance_history=balance_history,balance_stats=balance_stats)
 end function
 integer(c_int) function sp_ld_grid_response(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis, &
   packet_axis,center,width,probe,uniform_reference,nfinal,history,stats,final, &
   nm,np,nids,ids,wp,strength,omega,gamma,eps,material_history,material_stats, &
   extension,nprofile,profile,samples,initial_amplitude,source_history,charge, &
   thickness,order,reflection,boundary_stats,balance_history,balance_stats) bind(C) result(status)
  integer(c_int),value::extension
  integer(c_int64_t),value::nprofile
  real(c_double),value::initial_amplitude,order,reflection
  real(c_double),intent(in)::profile(*),samples(*),thickness(2,3)
  real(c_double),intent(out)::source_history(*),charge(*),boundary_stats(3),balance_history(*),balance_stats(3)
  integer(c_int),value::nx,ny,nz,steps,seed_axis,packet_axis,uniform_reference,nm,np
  integer(c_int64_t),value::nfinal,nids
  real(c_double),value::dt,speed,width
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),center(3)
  integer(c_int),intent(in)::modes(3),probe(3)
  integer(c_int64_t),intent(in)::ids(*)
  real(c_double),intent(in)::wp(nm),strength(np,3,nm),omega(np,nm),gamma(np,nm),eps(3,nm)
  real(c_double),intent(out)::history(10,0:steps),stats(24),final(*),material_history(11,0:steps),material_stats(4)
  type(s_grid_ld)::material
  real(c_double)::vacuum(1)
  integer::m,q,d,ios
  integer(c_int64_t)::ncell,i
  status=1;material_stats=0d0;vacuum=1d0
  if(nm<1.or.np<1.or.nm==huge(nm))return
  if(nx<2.or.ny<2.or.nz<2)return
  ncell=int(nx,c_int64_t)
  if(ny>huge(ncell)/ncell)return
  ncell=ncell*ny
  if(nz>huge(ncell)/ncell)return
  ncell=ncell*nz
  if(ncell>huge(ncell)/12)return
  if(nids/=1.and.nids/=3.and.nids/=3*ncell)return
  do i=1,nids
   if(ids(i)<0.or.ids(i)>nm)return
  enddo
  do m=1,nm
   if(.not.ieee_is_finite(wp(m)))return
   if(wp(m)<0d0)return
   do d=1,3
    if(.not.ieee_is_finite(eps(d,m)))return
    if(eps(d,m)<=0d0)return
    do q=1,np
     if(.not.ieee_is_finite(strength(q,d,m)))return
     if(strength(q,d,m)<0d0)return
    enddo
   enddo
   do q=1,np
    if(.not.ieee_is_finite(omega(q,m)).or..not.ieee_is_finite(gamma(q,m)))return
    if(omega(q,m)<0d0.or.gamma(q,m)<0d0)return
   enddo
  enddo
  status=2
  allocate(material%ids(nids),material%wp(0:nm),material%strength(0:nm,np,3), &
   material%omega(0:nm,np),material%gamma(0:nm,np),material%eps(3,0:nm), &
   material%m4(0:nm,3),material%m5(0:nm,3),stat=ios)
  if(ios/=0)return
  material%nmaterial=nm;material%npole=np;material%ids=ids(1:nids)
  material%wp=0d0;material%strength=0d0;material%omega=0d0;material%gamma=0d0;material%eps=1d0
  material%wp(1:)=wp;material%eps(:,1:)=eps
  do m=1,nm
   material%omega(m,:)=omega(:,m);material%gamma(m,:)=gamma(:,m)
   do d=1,3
    material%strength(m,:,d)=strength(:,d,m)
   enddo
  enddo
  status=configured_grid(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis,packet_axis,center,width,probe, &
   uniform_reference,nfinal,history,stats,final,1_c_int64_t,vacuum,material=material,material_history=material_history, &
   extension=extension,nprofile=nprofile,profile=profile,samples=samples, &
   initial_amplitude=initial_amplitude,source_history=source_history,charge=charge, &
   thickness=thickness,order=order,reflection=reflection,boundary_stats=boundary_stats, &
   balance_history=balance_history,balance_stats=balance_stats)
  material_stats=[material%work_error,material%relative_work_error,material%heat,material%work]
  if(status==0.and.extension/=0)material_stats(2)=material_stats(1)/max(balance_stats(3),tiny(1d0))
 end function
 integer(c_int) function sp_tensor_grid_response(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis, &
   packet_axis,center,width,probe,uniform_reference,nfinal,history,stats,final, &
   n_epsilon,epsilon_tensor,rtol,maxiter,tensor_stats, &
   extension,nprofile,profile,samples,initial_amplitude,source_history,charge, &
   thickness,order,reflection,boundary_stats,balance_history,balance_stats) bind(C) result(status)
  integer(c_int),value::extension
  integer(c_int64_t),value::nprofile
  real(c_double),value::initial_amplitude,order,reflection
  real(c_double),intent(in)::profile(*),samples(*),thickness(2,3)
  real(c_double),intent(out)::source_history(*),charge(*),boundary_stats(3),balance_history(*),balance_stats(3)
  integer(c_int),value::nx,ny,nz,steps,seed_axis,packet_axis,uniform_reference,maxiter
  integer(c_int64_t),value::nfinal,n_epsilon
  real(c_double),value::dt,speed,width,rtol
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),center(3),epsilon_tensor(*)
  integer(c_int),intent(in)::modes(3),probe(3)
  real(c_double),intent(out)::history(10,0:steps),stats(24),final(*),tensor_stats(8)
  type(s_tensor_grid)::tensor
  real(c_double)::vacuum(1)
  tensor_stats=0d0;vacuum=1d0
  call tensor_input(tensor,[nx,ny,nz],n_epsilon,epsilon_tensor,rtol,maxiter,status)
  if(status/=0)return
  status=configured_grid(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis,packet_axis,center,width,probe, &
   uniform_reference,nfinal,history,stats,final,1_c_int64_t,vacuum,tensor=tensor, &
   extension=extension,nprofile=nprofile,profile=profile,samples=samples, &
   initial_amplitude=initial_amplitude,source_history=source_history,charge=charge, &
   thickness=thickness,order=order,reflection=reflection,boundary_stats=boundary_stats, &
   balance_history=balance_history,balance_stats=balance_stats)
  tensor_stats=[real(tensor%iterations,8),tensor%max_residual,real(tensor%budget_hits,8), &
   tensor%port_stats,tensor%lower_bound]
 end function
 integer(c_int) function sp_tensor_ld_grid_response(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis, &
   packet_axis,center,width,probe,uniform_reference,nfinal,history,stats,final, &
   nm,np,nids,ids,wp,strength,omega,gamma,eps,material_history,material_stats,rtol,maxiter,tensor_stats, &
   extension,nprofile,profile,samples,initial_amplitude,source_history,charge, &
   thickness,order,reflection,boundary_stats,balance_history,balance_stats) bind(C) result(status)
  integer(c_int),value::extension
  integer(c_int64_t),value::nprofile
  real(c_double),value::initial_amplitude,order,reflection
  real(c_double),intent(in)::profile(*),samples(*),thickness(2,3)
  real(c_double),intent(out)::source_history(*),charge(*),boundary_stats(3),balance_history(*),balance_stats(3)
  integer(c_int),value::nx,ny,nz,steps,seed_axis,packet_axis,uniform_reference,nm,np,maxiter
  integer(c_int64_t),value::nfinal,nids
  real(c_double),value::dt,speed,width,rtol
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),center(3)
  integer(c_int),intent(in)::modes(3),probe(3)
  integer(c_int64_t),intent(in)::ids(*)
  real(c_double),intent(in)::wp(nm),strength(np,3,3,nm),omega(np,nm),gamma(np,nm),eps(3,3,nm)
  real(c_double),intent(out)::history(10,0:steps),stats(24),final(*),material_history(11,0:steps),material_stats(4)
  real(c_double),intent(out)::tensor_stats(9)
  type(s_tensor_ld)::material
  real(c_double)::vacuum(1)
  vacuum=1d0;material_stats=0d0;tensor_stats=0d0
  call tensor_ld_input(material,[nx,ny,nz],nm,np,nids,ids,wp,strength,omega,gamma,eps,dt,rtol,maxiter,status)
  if(status/=0)return
  status=configured_grid(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis,packet_axis,center,width,probe, &
   uniform_reference,nfinal,history,stats,final,1_c_int64_t,vacuum, &
   material_history=material_history,tensor_material=material, &
   extension=extension,nprofile=nprofile,profile=profile,samples=samples, &
   initial_amplitude=initial_amplitude,source_history=source_history,charge=charge, &
   thickness=thickness,order=order,reflection=reflection,boundary_stats=boundary_stats, &
   balance_history=balance_history,balance_stats=balance_stats)
  if(status==0)then
   material_stats=[material%work_error,0d0,material%heat,material%work]
   if(extension==0)material_stats(2)=material%work_error/max(abs(history(2,0))/(4d0*acos(-1d0)),tiny(1d0))
  endif
  tensor_stats=[real(material%solve%iterations,8),material%solve%max_residual, &
   real(material%solve%budget_hits,8),material%solve%port_stats,material%solve%lower_bound,material%factor_error]
  if(status==0.and.extension/=0)material_stats(2)=material_stats(1)/max(balance_stats(3),tiny(1d0))
 end function
 integer(c_int) function configured_grid(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis, &
   packet_axis,center,width,probe,uniform_reference,nfinal,history,stats,final,n_epsilon,permittivity, &
   extension,nprofile,profile,samples,initial_amplitude,source_history,charge,thickness,order,reflection, &
   boundary_stats,balance_history,balance_stats,material,material_history,tensor,tensor_material) result(status)
  integer(c_int),intent(in)::nx,ny,nz,steps,seed_axis,packet_axis,uniform_reference,extension
  integer(c_int64_t),intent(in)::nfinal,n_epsilon,nprofile
  real(c_double),intent(in)::dt,speed,width,initial_amplitude,order,reflection
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),center(3),permittivity(*),profile(*),samples(*),thickness(2,3)
  integer(c_int),intent(in)::modes(3),probe(3)
  real(c_double),intent(out)::history(10,0:steps),stats(24),final(*),source_history(*),charge(*)
  real(c_double),intent(out)::boundary_stats(3),balance_history(*),balance_stats(3)
  type(s_grid_ld),optional,intent(inout)::material
  type(s_tensor_grid),optional,intent(inout)::tensor
  type(s_tensor_ld),optional,intent(inout)::tensor_material
  real(c_double),optional,intent(out)::material_history(11,0:steps)
  type(s_grid_pml)::boundary
  status=1;boundary_stats=0d0;balance_stats=0d0
  if(extension/=0.and.extension/=1)return
  if(extension==0)then
   status=grid_check(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis,packet_axis,center,width,probe, &
    uniform_reference,nfinal,history,stats,final,n_epsilon,permittivity, &
    material=material,material_history=material_history,tensor=tensor,tensor_material=tensor_material)
  else
   boundary%thickness=thickness;boundary%order=order;boundary%reflection=reflection
   status=grid_check(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis,packet_axis,center,width,probe, &
    uniform_reference,nfinal,history,stats,final,n_epsilon,permittivity, &
    material=material,material_history=material_history,tensor=tensor,tensor_material=tensor_material, &
    nprofile=nprofile,profile=profile,samples=samples,initial_amplitude=initial_amplitude, &
    source_history=source_history,charge=charge,boundary=boundary,balance_history=balance_history,balance_stats=balance_stats)
   boundary_stats=boundary%stats
  endif
 end function
 integer(c_int) function grid_check(nx,ny,nz,steps,dt,speed,x,y,z,modes,seed_axis, &
   packet_axis,center,width,probe,uniform_reference,nfinal,history,stats,final,n_epsilon,permittivity, &
   material,material_history,tensor,tensor_material,nprofile,profile,samples,initial_amplitude, &
   source_history,charge,boundary,balance_history,balance_stats,continuation,parallel,parallel_performance, &
   drive,external_j,vacuum,runs,intermediate) result(status)
  logical,optional,intent(in)::intermediate
  integer(c_int),optional,intent(in)::runs(:,:)
  logical,optional,intent(in)::vacuum
  real(8),optional,intent(in)::drive,external_j(*)
  logical,optional,intent(in)::parallel_performance
  integer(c_int),value::nx,ny,nz,steps,seed_axis,packet_axis,uniform_reference
  integer(c_int64_t),value::nfinal
  real(c_double),value::dt,speed,width
  real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),center(3)
  integer(c_int),intent(in)::modes(3),probe(3)
  real(c_double),intent(out)::history(10,0:steps),stats(24),final(*)
  integer(c_int64_t),value::n_epsilon
  real(c_double),intent(in)::permittivity(*)
  type(s_grid_ld),optional,intent(inout)::material
  type(s_tensor_grid),optional,intent(inout)::tensor
  type(s_tensor_ld),optional,intent(inout)::tensor_material
  integer(c_int64_t),optional,intent(in)::nprofile
  real(c_double),optional,intent(in)::profile(*),samples(*),initial_amplitude
  real(c_double),optional,intent(out)::source_history(5,0:steps)
  real(c_double),optional,intent(inout)::charge(nx,ny,nz)
  real(8),allocatable::source_old(:,:,:,:)
  real(8)::source_work,source_integral,source_scale,source_gauss
  real(c_double),optional,intent(out)::balance_history(7,0:steps),balance_stats(3)
  type(s_grid_parallel),optional,intent(in)::parallel
  type(s_grid_parallel)::partition
  type(s_grid_continuation),optional,intent(inout)::continuation
  type(s_pml_ledger)::ledger
  real(8)::budget_scale,material_heat,budget_residual
  type(s_grid_pml),optional,intent(inout)::boundary
  real(8),allocatable::decay(:,:,:,:)
  logical::tensor_active,overlap,empty_medium
  integer::work_status
  logical,allocatable::port_nodes(:,:,:)
  real(c_double),optional,intent(out)::material_history(11,0:steps)
  real(8),allocatable::ec1(:,:,:,:)
  real(c_double)::minimum_epsilon
  integer(c_int64_t)::material_index
  real(8),allocatable::f(:,:,:,:),co(:,:,:,:),one(:,:,:),seed(:,:,:,:),oldh(:,:,:,:)
  real(8),allocatable::h(:,:),dual(:,:),coord(:,:),cb(:)
  real(8)::length(3),minimum(3),position(3),phase,envelope,pi,limit,initial_energy
  real(8)::de,dh,denominator
  integer::dims(3),is(3),ie(3),i,j,k,d,q,n,allocation_status,idx(3),other(3),maximum,base,part
  integer(c_int64_t)::expected,offset
  integer,parameter::direction(12)=[2,3,3,1,1,2,2,3,3,1,1,2]
  logical::detailed,probe_only
  integer,parameter::source1(12)=[11,9,7,11,9,7,5,3,1,5,3,1]
  integer,parameter::source2(12)=[12,10,8,12,10,8,6,4,2,6,4,2]
  integer,parameter::signs(12)=[1,-1,1,-1,1,-1,-1,1,-1,1,-1,1]
  integer,parameter::seed_component(6)=[3,2,1,3,2,1]
  character(1),parameter::directions(3)=['x','y','z']
  if(present(parallel))partition=parallel
  status=1;stats=0d0;dims=[nx,ny,nz];is=1;ie=dims
  if(any(dims<2).or.any(dims>huge(nx)-2).or.steps<0)return
  if(seed_axis<1.or.seed_axis>3.or.packet_axis<0.or.packet_axis>3)return
  if(uniform_reference/=0.and.uniform_reference/=1)return
  if(any(probe<1).or.any(probe>dims))return
  if(.not.ieee_is_finite(dt).or..not.ieee_is_finite(speed).or..not.ieee_is_finite(width))return
  if(dt<=0d0.or.speed<=0d0)return
  if(packet_axis/=0.and.width<=0d0)return
  do d=1,3
   if(.not.ieee_is_finite(center(d)))return
  enddo
  expected=12_c_int64_t
  do d=1,3
   if(int(dims(d),c_int64_t)>huge(expected)/expected)return
   expected=expected*dims(d)
  enddo
  if(nfinal/=0.and.nfinal/=expected)return
  if(n_epsilon/=1.and.n_epsilon/=3.and.n_epsilon/=expected/4)return
  source_work=0d0;source_integral=0d0;source_scale=0d0;source_gauss=0d0;budget_scale=0d0
  if(present(balance_stats))balance_stats=0d0
  if(present(nprofile))then
   if(nprofile/=3.and.nprofile/=expected/4)return
   if(.not.ieee_is_finite(initial_amplitude))return
   if(.not.present(external_j))then
    do offset=1,nprofile
     if(.not.ieee_is_finite(profile(offset)))return
    enddo
   endif
   do n=1,steps
    if(.not.ieee_is_finite(samples(n)))return
   enddo
   source_history=0d0
  endif
  if(present(continuation))then
   if(continuation%ready)then
    call move_alloc(continuation%f,f)
    call move_alloc(continuation%co,co)
    call move_alloc(continuation%one,one)
    call move_alloc(continuation%oldh,oldh)
    call move_alloc(continuation%h,h)
    call move_alloc(continuation%dual,dual)
    call move_alloc(continuation%coord,coord)
    call move_alloc(continuation%cb,cb)
    call move_alloc(continuation%ec1,ec1)
    call move_alloc(continuation%decay,decay)
    call move_alloc(continuation%port_nodes,port_nodes)
    call move_ledger(continuation%ledger,ledger)
    length=continuation%length
    minimum=continuation%minimum
    initial_energy=continuation%initial_energy
    limit=continuation%limit
    pi=continuation%pi
    source_work=continuation%source_work
    source_integral=continuation%source_integral
    source_scale=continuation%source_scale
    source_gauss=continuation%source_gauss
    budget_scale=continuation%budget_scale
    tensor_active=continuation%tensor_active
    stats=continuation%stats;balance_stats=continuation%balance_stats
    history(:,0)=continuation%last_history;material_history(:,0)=continuation%last_material
    source_history(:,0)=continuation%last_source;balance_history(:,0)=continuation%last_balance
    goto 100
   endif
  endif
  if(present(nprofile))charge=0d0
  if(present(nprofile).and..not.present(tensor_material))then
   allocate(source_old(3,nx,ny,nz),stat=allocation_status)
   status=2
   if(allocation_status/=0)return
   status=1
  endif
  minimum_epsilon=huge(1d0)
  do material_index=1,n_epsilon
   if(.not.ieee_is_finite(permittivity(material_index)))return
   if(permittivity(material_index)<=0d0)return
   minimum_epsilon=min(minimum_epsilon,permittivity(material_index))
  enddo
  if(present(material))then
   minimum_epsilon=huge(1d0)
   do d=1,3
   do k=1,nz
   do j=1,ny
   do i=1,nx
    minimum_epsilon=min(minimum_epsilon,eps_at(i,j,k,d))
   enddo
   enddo
   enddo
   enddo
  endif
  tensor_active=.false.
  if(present(tensor))then
   minimum_epsilon=tensor%lower_bound
   tensor_active=.not.tensor%grid%diagonal_only
  endif
  if(present(tensor_material))minimum_epsilon=tensor_material%solve%lower_bound
  maximum=maxval(dims)
  allocate(h(0:maximum+1,3),dual(0:maximum+1,3),coord(maximum+1,3),cb(0:maximum+1),stat=allocation_status)
  status=2
  if(allocation_status/=0)return
  cb=1d0;h=0d0;dual=0d0;coord=0d0
  coord(:nx+1,1)=x;coord(:ny+1,2)=y;coord(:nz+1,3)=z
  status=1
  do d=1,3
   do i=1,dims(d)+1
    if(.not.ieee_is_finite(coord(i,d)))return
   enddo
   length(d)=coord(dims(d)+1,d)-coord(1,d)
   if(.not.ieee_is_finite(length(d)).or.length(d)<=0d0)return
   do i=1,dims(d)
    h(i,d)=coord(i+1,d)-coord(i,d)
    if(.not.ieee_is_finite(h(i,d)).or.h(i,d)<=0d0)return
    if(uniform_reference==1)then
     if(abs(h(i,d)-h(1,d))>64d0*epsilon(1d0)*abs(h(1,d)))return
    endif
   enddo
   h(0,d)=h(dims(d),d);h(dims(d)+1,d)=h(1,d)
   do i=1,dims(d)
    dual(i,d)=.5d0*h(i-1,d)+.5d0*h(i,d)
   enddo
   minimum(d)=minval(h(1:dims(d),d))
  enddo
  if(present(boundary))then
   call pml_prepare(boundary,dims,coord,h,dual,dt,speed,status)
   if(status/=0)return
   if(boundary%active)then
    call check_boundary_material()
    if(status/=0)return
    if(present(tensor).or.present(tensor_material))then
     allocate(port_nodes(nx,ny,nz),stat=allocation_status)
     status=2
     if(allocation_status/=0)return
     do k=1,nz
     do j=1,ny
     do i=1,nx
      position=[coord(i,1),coord(j,2),coord(k,3)]
      port_nodes(i,j,k)=.not.pml_contains(boundary,position)
     enddo
     enddo
     enddo
    endif
   endif
  endif
  status=sp_local_grid_cfl(minimum,speed,limit)
  if(status/=0)return
  status=1
  limit=limit*sqrt(minimum_epsilon)
  if(.not.ieee_is_finite(limit).or.limit<=0d0)return
  if(dt>=limit)return
  if(present(tensor))then
   call tensor_prepare(tensor,h,dual,status)
   if(status/=0)return
  endif
  allocate(f(0:nx+1,0:ny+1,0:nz+1,12),co(0:nx+1,0:ny+1,0:nz+1,12), &
    one(0:nx+1,0:ny+1,0:nz+1),seed(0:nx+1,0:ny+1,0:nz+1,3), &
    oldh(0:nx+1,0:ny+1,0:nz+1,3),stat=allocation_status)
  status=2
  if(allocation_status/=0)return
  f=0d0;co=0d0;one=1d0;seed=0d0;oldh=0d0;pi=acos(-1d0)
  if(present(boundary))then
   if(boundary%active)then
    allocate(decay(0:nx+1,0:ny+1,0:nz+1,12),stat=allocation_status)
    status=2
    if(allocation_status/=0)return
    decay=1d0
    if(present(balance_history))then
     call ledger_prepare(ledger,dims,status)
     if(status/=0)return
    endif
   endif
  endif
  if(present(tensor_material))then
   call tensor_ld_prepare(tensor_material,h,dual,status)
   if(status/=0)return
   allocate(ec1(0:nx+1,0:ny+1,0:nz+1,3),stat=allocation_status)
   status=2
   if(allocation_status/=0)return
   ec1=1d0
   do d=1,3
    ec1(1:nx,1:ny,1:nz,d)=tensor_material%diag_minus(d,:,:,:)/tensor_material%diag_plus(d,:,:,:)
   enddo
   status=0
  endif
  if(present(material))then
   call setup_ld()
   if(status/=0)return
  endif
  do k=1,nz
  do j=1,ny
  do i=1,nx
   idx=[i,j,k]
   do d=1,3
    position(d)=coord(idx(d),d)
    if(d/=seed_axis)position(d)=position(d)+.5d0*h(idx(d),d)
   enddo
   phase=0d0
   do d=1,3
    phase=phase+2d0*pi*real(modes(d),8)*(position(d)-coord(1,d))/length(d)
   enddo
   envelope=1d0
   if(packet_axis/=0)envelope=exp(-((position(packet_axis)-center(packet_axis))/width)**2)
   seed(i,j,k,seed_axis)=envelope*sin(phase)
   do q=1,12
    d=direction(q)
    if(uniform_reference==1)then
     denominator=h(1,d)
    elseif(q<=6)then
     denominator=dual(idx(d),d)
    else
     denominator=h(idx(d),d)
    endif
    co(i,j,k,q)=real(signs(q),8)*speed*dt/denominator
    if(allocated(decay))then
     part=1
     if(q>6)part=2
     co(i,j,k,q)=co(i,j,k,q)*boundary%factor(idx(d),d,part)
     decay(i,j,k,q)=boundary%decay(idx(d),d,part)
     if(q<=6.and.allocated(ec1))decay(i,j,k,q)=decay(i,j,k,q)*ec1(i,j,k,(q+1)/2)
    endif
    if(q<=6)then
     if(present(tensor_material))then
      co(i,j,k,q)=co(i,j,k,q)/tensor_material%diag_plus((q+1)/2,i,j,k)
     elseif(present(material))then
      co(i,j,k,q)=co(i,j,k,q)/material%m4(id_at(i,j,k,(q+1)/2),(q+1)/2)
     else
      co(i,j,k,q)=co(i,j,k,q)/eps_at(i,j,k,(q+1)/2)
     endif
    endif
   enddo
  enddo
  enddo
  enddo
  call halo(seed)
  do k=1,nz
  do j=1,ny
  do i=1,nx
   idx=[i,j,k]
   do q=1,6
    d=direction(q);other=idx;other(d)=other(d)-1
    f(i,j,k,q)=real(signs(q),8)*(seed(i,j,k,seed_component(q))- &
      seed(other(1),other(2),other(3),seed_component(q)))/dual(idx(d),d)/eps_at(i,j,k,(q+1)/2)
   enddo
  enddo
  enddo
  enddo
  deallocate(seed)
  if(present(tensor_material))then
   call tensor_ld_correct(.true.)
   if(status/=0)return
   if(allocated(port_nodes))then
    call tensor_ports(tensor_material%solve,status,port_nodes)
   else
    call tensor_ports(tensor_material%solve,status)
   endif
   if(status/=0)return
  endif
  if(present(tensor))then
   if(tensor_active)then
    call tensor_correct(.true.)
    if(status/=0)return
   else
    do d=1,3
     tensor%x(d,:,:,:)=f(1:nx,1:ny,1:nz,2*d-1)+f(1:nx,1:ny,1:nz,2*d)
    enddo
   endif
   if(allocated(port_nodes))then
    call tensor_ports(tensor,status,port_nodes)
   else
    call tensor_ports(tensor,status)
   endif
   if(status/=0)return
  endif
  if(present(nprofile))f=f*initial_amplitude
  call halo(f)
  ! E[0], H[+1/2] chosen so the time-centered H[0] is zero.
  call magnetic()
  f(:,:,:,7:12)=.5d0*f(:,:,:,7:12)
  if(allocated(decay))then
   do k=1,nz
   do j=1,ny
   do i=1,nx
    idx=[i,j,k]
    do q=7,12
     d=direction(q)
     f(i,j,k,q)=f(i,j,k,q)/boundary%factor(idx(d),d,2)
    enddo
   enddo
   enddo
   enddo
  endif
  call halo(f)
  do d=1,3
   oldh(:,:,:,d)=-(f(:,:,:,2*d+5)+f(:,:,:,2*d+6))
  enddo
  initial_energy=0d0
  call diagnose(0)
  if(status/=0)return
  initial_energy=history(2,0);stats(1)=initial_energy;stats(5)=limit
100 continue
  probe_only=.false.
  if(present(intermediate))probe_only=intermediate
  empty_medium=.false.
  if(present(vacuum))empty_medium=vacuum
  overlap=partition%active.and.partition%overlap_fields.and..not.any(partition%wall).and. &
   .not.allocated(ledger%electric).and.present(nprofile).and.present(tensor_material)
  if(present(continuation))then
   if(continuation%wave%axis/=0)then
    if(steps>size(continuation%wave%drive)-continuation%step)then
     status=1;return
    endif
   endif
  endif
  do n=1,steps
   if(allocated(ledger%electric))call ledger_begin(boundary,ledger,dims,f)
   ! Tensor exchanges refresh ghosts only. Work and PML sums use owned cells.
   if(present(tensor_material))then
!$omp parallel do schedule(static) collapse(2) private(i)
    do k=1,nz
    do j=1,ny
    do i=1,nx
     tensor_material%solve%old(:,i,j,k)=f(i,j,k,1:5:2)+f(i,j,k,2:6:2)
    enddo
    enddo
    enddo
!$omp end parallel do
   elseif(present(nprofile))then
    do d=1,3
     source_old(d,:,:,:)=f(1:nx,1:ny,1:nz,2*d-1)+f(1:nx,1:ny,1:nz,2*d)
    enddo
   endif
   detailed=.true.
   if(present(continuation))detailed=mod(continuation%step+n,continuation%diagnostic_interval)==0
   if(probe_only.and..not.detailed.and..not.allocated(ledger%electric))then
    ! An unobserved interior substep needs only the centered probe H.
    i=probe(1);j=probe(2);k=probe(3)
    oldh(i,j,k,:)=f(i,j,k,7:11:2)+f(i,j,k,8:12:2)
   else
!$omp parallel do collapse(2) schedule(static) private(d)
   do k=lbound(oldh,3),ubound(oldh,3)
   do j=lbound(oldh,2),ubound(oldh,2)
    do d=1,3
     oldh(:,j,k,d)=f(:,j,k,2*d+5)+f(:,j,k,2*d+6)
    enddo
   enddo
   enddo
!$omp end parallel do
   endif
   if(tensor_active)then
    do d=1,3
     tensor%old(d,:,:,:)=f(1:nx,1:ny,1:nz,2*d-1)+f(1:nx,1:ny,1:nz,2*d)
    enddo
   endif
   if(present(tensor_material).and..not.empty_medium)tensor_material%oldcurrent=tensor_material%current
   if(present(material))call ld_store_old(material%state,[0,0,0],dims+1,is,ie,dt, &
    f(:,:,:,1),f(:,:,:,2),f(:,:,:,3),f(:,:,:,4),f(:,:,:,5),f(:,:,:,6))
   do q=1,6
    call apply(q,'e')
   enddo
   if(present(continuation))then
    if(continuation%wave%axis/=0)call inject_wave(continuation%wave,.true.,continuation%step+n)
   endif
   if(present(nprofile))then
    call inject_source(n)
    call parallel_status(partition,status)
    if(status/=0)return
   endif
   if(empty_medium)then
    call diagonal_correct()
    if(status/=0)return
   elseif(present(tensor_material))then
!$omp parallel do collapse(2) schedule(static) private(d,q)
    do k=1,nz
    do j=1,ny
     do d=1,3
     do q=2*d-1,2*d
      f(1:nx,j,k,q)=f(1:nx,j,k,q)- &
       (4d0*pi*dt/tensor_material%diag_plus(d,:,j,k))*tensor_material%predictor(d,:,j,k)/2d0
     enddo
     enddo
    enddo
    enddo
!$omp end parallel do
    call tensor_ld_correct(.false.)
    if(status/=0)return
!$omp parallel do collapse(2) schedule(static) private(i)
    do k=1,nz
    do j=1,ny
     do i=1,nx
      tensor_material%solve%x(:,i,j,k)=f(i,j,k,1:5:2)+f(i,j,k,2:6:2)
     enddo
    enddo
    enddo
!$omp end parallel do
    ! The correction synchronized old if needed. The solve only updates x and scratch.
    call tensor_ld_advance(tensor_material,status,old_synced=overlap)
    call parallel_status(partition,status)
    if(status/=0)return
   endif
   if(tensor_active)then
    call tensor_correct(.false.)
    if(status/=0)return
   endif
   if(present(material))then
    call add_ld_current()
    call ld_update(material%state,[0,0,0],dims+1,is,ie,dt, &
     f(:,:,:,1),f(:,:,:,2),f(:,:,:,3),f(:,:,:,4),f(:,:,:,5),f(:,:,:,6))
    call accumulate_ld_work()
    if(status/=0)return
   endif
   call halo(f,merge(9,7,overlap))
   if(overlap.and.status/=0)return
   if(present(nprofile))then
    ! Only owned E cells contribute. Drain even if the work sum is nonfinite.
    if(present(tensor_material))then
     call accumulate_source_work(n,tensor_material%solve%old)
    else
     call accumulate_source_work(n,source_old)
    endif
    if(overlap)then
     work_status=status
     call halo(f,11)
     if(status/=0)return
     status=work_status
    endif
    call parallel_status(partition,status)
    if(status/=0)return
   endif
   if(allocated(ledger%electric))then
    if(present(tensor_material))then
     call ledger_electric(boundary,ledger,dims,f,tensor_material%solve%old,h,dual,dt,status)
    else
     call ledger_electric(boundary,ledger,dims,f,source_old,h,dual,dt,status)
    endif
    call parallel_status(partition,status)
    if(status/=0)return
   endif
   call magnetic()
   if(present(continuation))then
    if(continuation%wave%axis/=0)call inject_wave(continuation%wave,.false.,continuation%step+n)
   endif
   call halo(f,merge(10,8,overlap))
   if(overlap.and.status/=0)return
   if(allocated(ledger%electric))then
    call ledger_magnetic(boundary,ledger,dims,f,oldh,h,dual,dt,status)
    call parallel_status(partition,status)
    if(status/=0)return
   endif
   if(present(continuation).and.present(tensor_material))then
    if(.not.detailed)then
     if(overlap)then
      call halo(f,12)
      if(status/=0)return
     endif
     call monitor(n)
     if(status/=0)return
     cycle
    endif
   endif
   call diagnose(n,overlap)
   if(status/=0)return
  enddo
  offset=0
  if(nfinal/=0)then
   do q=1,12
   do k=1,nz
   do j=1,ny
   do i=1,nx
    offset=offset+1;final(offset)=f(i,j,k,q)
   enddo
   enddo
   enddo
   enddo
  endif
  base=6
  do part=1,2
   do d=1,3
    do i=1,3
     position(i)=coord(probe(i),i)
     if((part==1.and.i==d).or.(part==2.and.i/=d))position(i)=position(i)+.5d0*h(probe(i),i)
    enddo
    stats(base+1:base+3)=position;base=base+3
   enddo
  enddo
  if(present(continuation))then
   continuation%ready=.true.;continuation%step=continuation%step+steps
   call move_alloc(f,continuation%f)
   call move_alloc(co,continuation%co)
   call move_alloc(one,continuation%one)
   call move_alloc(oldh,continuation%oldh)
   call move_alloc(h,continuation%h)
   call move_alloc(dual,continuation%dual)
   call move_alloc(coord,continuation%coord)
   call move_alloc(cb,continuation%cb)
   call move_alloc(ec1,continuation%ec1)
   call move_alloc(decay,continuation%decay)
   call move_alloc(port_nodes,continuation%port_nodes)
   call move_ledger(ledger,continuation%ledger)
   continuation%length=length
   continuation%minimum=minimum
   continuation%initial_energy=initial_energy
   continuation%limit=limit
   continuation%pi=pi
   continuation%source_work=source_work
   continuation%source_integral=source_integral
   continuation%source_scale=source_scale
   continuation%source_gauss=source_gauss
   continuation%budget_scale=budget_scale
   continuation%tensor_active=tensor_active
   continuation%stats=stats;continuation%balance_stats=balance_stats
   continuation%last_history=history(:,steps);continuation%last_material=material_history(:,steps)
   continuation%last_source=source_history(:,steps);continuation%last_balance=balance_history(:,steps)
  endif
  if(present(nprofile))stats(6)=stats(6)/(4d0*pi)
  status=0
 contains
  ! Never overwrite the session profile. Preserve the original evaluation
  ! order even for a zero drive and for the predecessor in the divergence.
  real(8) function edge_source(index) result(value)
   integer(c_int64_t),intent(in)::index
   value=profile(index)
   if(present(external_j))value=drive*value+external_j(index)
  end function
  real(8) function current_profile(a,b,c,d) result(value)
   integer,intent(in)::a,b,c,d
   integer(c_int64_t)::index
   index=d
   if(nprofile/=3)index=1_c_int64_t+modulo(a-1,nx)+int(nx,c_int64_t)*(modulo(b-1,ny)+ &
    int(ny,c_int64_t)*(modulo(c-1,nz)+int(nz,c_int64_t)*(d-1)))
   value=edge_source(index)
  end function
  subroutine inject_source(step)
   integer,intent(in)::step
   integer(c_int64_t)::r,nruns
   integer::lo,hi,a,b,c,d,q,t(3)
   integer(c_int64_t)::plane,block,row,idx,back(3)
   real(8)::current,divj,coefficient,here,prior
   status=4
   source_integral=source_integral+dt*samples(step)
   if(.not.ieee_is_finite(source_integral))return
   ! Read the effective profile each step: external currents can move.
   ! Uniform sources have zero strides. Ghost cells use the same wrap as current_profile.
   plane=int(nx,c_int64_t)*ny
   block=merge(plane*nz,0_c_int64_t,nprofile/=3)
   nruns=int(ny,c_int64_t)*nz
   if(present(runs))nruns=size(runs,2,kind=c_int64_t)
   do r=1,nruns
   call source_span(runs,r,nx,ny,lo,hi,b,c)
   back(3)=merge(plane,plane-block,c>1)
   back(2)=merge(int(nx,c_int64_t),nx-plane,b>1)
   row=plane*(c-1)+int(nx,c_int64_t)*(b-1)
   do a=lo,hi
    back(1)=merge(1,1-nx,a>1)
    t=[a,b,c];divj=0d0
    do d=1,3
     if(block==0)then
      here=edge_source(int(d,c_int64_t));prior=here
     else
      idx=row+a+block*(d-1)
      here=edge_source(idx);prior=edge_source(idx-back(d))
     endif
     ! A zero edge may still receive charge from its predecessor.
     if(here/=0d0.or.prior/=0d0)divj=divj+(here-prior)/dual(t(d),d)
     current=samples(step)*here
     if(here==0d0)then
      ! Subtraction of negative zero can change the sign of a zero field.
      if(btest(transfer(current,0_c_int64_t),63))then
       f(a,b,c,2*d-1)=f(a,b,c,2*d-1)-current
       f(a,b,c,2*d)=f(a,b,c,2*d)-current
      endif
      cycle
     endif
     coefficient=eps_at(a,b,c,d)
     if(present(material))coefficient=material%m4(id_at(a,b,c,d),d)
     if(present(tensor_material))coefficient=tensor_material%diag_plus(d,a,b,c)
     do q=2*d-1,2*d
      if(allocated(decay))then
       f(a,b,c,q)=f(a,b,c,q)-2d0*pi*dt*current*boundary%factor(t(direction(q)),direction(q),1)/coefficient
      else
       f(a,b,c,q)=f(a,b,c,q)-2d0*pi*dt*current/coefficient
      endif
     enddo
     if(present(boundary))then
      do q=1,3
       position(q)=coord(t(q),q)
       if(q==d)position(q)=position(q)+.5d0*h(t(q),q)
      enddo
      if(pml_contains(boundary,position).and.samples(step)/=0d0) &
       boundary%stats(2)=max(boundary%stats(2),abs(here))
     endif
    enddo
    ! Integrate continuity for time-dependent spatial source profiles.
    charge(a,b,c)=charge(a,b,c)-dt*samples(step)*divj
    if(.not.ieee_is_finite(charge(a,b,c)))return
   enddo
   enddo
   status=0
  end subroutine
  subroutine accumulate_source_work(step,old_e)
   real(8),intent(in)::old_e(:,:,:,:)
   integer,intent(in)::step
   integer(c_int64_t)::r,nruns
   integer::lo,hi,a,b,c,d,q,t(3)
   real(8)::emid,volume,current
   nruns=int(ny,c_int64_t)*nz
   if(present(runs))nruns=size(runs,2,kind=c_int64_t)
   do r=1,nruns
   call source_span(runs,r,nx,ny,lo,hi,b,c)
   do a=lo,hi
    t=[a,b,c]
    if(.not.parallel_owned(partition,t))cycle
    do d=1,3
     current=samples(step)*current_profile(a,b,c,d)
     if(present(runs).and.current==0d0)cycle
     emid=.5d0*(old_e(d,a,b,c)+f(a,b,c,2*d-1)+f(a,b,c,2*d))
     volume=h(t(d),d)
     do q=1,3
      if(q/=d)volume=volume*dual(t(q),q)
     enddo
     source_work=source_work+dt*volume*current*emid
    enddo
   enddo
   enddo
   status=4
   if(.not.ieee_is_finite(source_work))return
   status=0
  end subroutine
  subroutine check_boundary_material()
   integer::a,b,c,d,q,m,pole,t(3),side
   real(8)::position0(3),delta
   logical::contrast
   if(present(tensor_material))then
    call check_tensor_ld_boundary(tensor_material,boundary,dims,coord,h,status)
    return
   endif
   status=5
   do c=1,nz
   do b=1,ny
   do a=1,nx
    t=[a,b,c];position0=[coord(a,1),coord(b,2),coord(c,3)]
    do d=1,3
     contrast=.false.
     if(present(tensor))then
      do q=1,3
       delta=0d0
       if(q==d)delta=1d0
       if(tensor%grid%coefficient(d,q,a,b,c)/=delta)contrast=.true.
      enddo
      if(contrast)then
       do side=1,2
        position=position0
        if(side==1)position(d)=position(d)-.5d0*h(t(d)-1,d)
        if(side==2)position(d)=position(d)+.5d0*h(t(d),d)
        if(pml_contains(boundary,position))return
       enddo
      endif
     else
      contrast=eps_at(a,b,c,d)/=1d0
      if(present(material))then
       m=id_at(a,b,c,d)
       do pole=1,material%npole
        if(material%wp(m)>0d0.and.material%strength(m,pole,d)>0d0)contrast=.true.
       enddo
      endif
      if(present(tensor_material))then
       m=tensor_material%solve%grid%owner(d,a,b,c)
       do q=1,3
        delta=0d0
        if(q==d)delta=1d0
        if(tensor_material%background(d,q,m)/=delta)contrast=.true.
       enddo
       if(m>0)then
        do pole=1,tensor_material%np
         if(tensor_material%rootdiag(d,pole,m)>0d0)contrast=.true.
        enddo
       endif
      endif
      position=position0;position(d)=position(d)+.5d0*h(t(d),d)
      if(contrast.and.pml_contains(boundary,position))return
     endif
    enddo
   enddo
   enddo
   enddo
   status=0
  end subroutine
  integer function id_at(i,j,k,component) result(id)
   integer,intent(in)::i,j,k,component
   integer(c_int64_t)::index
   if(size(material%ids,kind=c_int64_t)==1)then
    index=1
   elseif(size(material%ids,kind=c_int64_t)==3)then
    index=component
   else
    index=1_c_int64_t+modulo(i-1,nx)+int(nx,c_int64_t)*(modulo(j-1,ny)+ &
      int(ny,c_int64_t)*(modulo(k-1,nz)+int(nz,c_int64_t)*(component-1)))
   endif
   id=int(material%ids(index))
  end function
  real(c_double) function eps_at(i,j,k,component) result(value)
   integer,intent(in)::i,j,k,component
   integer(c_int64_t)::index
   if(present(tensor_material))then
    value=tensor_material%background(component,component, &
     tensor_material%solve%grid%owner(component,modulo(i-1,nx)+1,modulo(j-1,ny)+1,modulo(k-1,nz)+1))
   elseif(present(tensor))then
    value=tensor%grid%diag(component,modulo(i-1,nx)+1,modulo(j-1,ny)+1,modulo(k-1,nz)+1)
   elseif(present(material))then
    value=material%eps(component,id_at(i,j,k,component))
   elseif(n_epsilon==1)then
    value=permittivity(1)
   elseif(n_epsilon==3)then
    value=permittivity(component)
   else
    index=1_c_int64_t+modulo(i-1,nx)+int(nx,c_int64_t)*(modulo(j-1,ny)+ &
      int(ny,c_int64_t)*(modulo(k-1,nz)+int(nz,c_int64_t)*(component-1)))
    value=permittivity(index)
   endif
  end function
  subroutine halo(a,phase)
   integer,optional,intent(in)::phase
   real(8),contiguous,intent(inout)::a(0:,0:,0:,:)
   if(partition%active)then
    call parallel_fields(partition,a,status,phase)
    return
   endif
   a(0,:,:,:)=a(nx,:,:,:);a(nx+1,:,:,:)=a(1,:,:,:)
   a(:,0,:,:)=a(:,ny,:,:);a(:,ny+1,:,:)=a(:,1,:,:)
   a(:,:,0,:)=a(:,:,nz,:);a(:,:,nz+1,:)=a(:,:,1,:)
   if(present(boundary))call pml_halo(boundary,dims,a)
  end subroutine
  subroutine apply(q,kind)
   integer,intent(in)::q
   character(1),intent(in)::kind
   if(allocated(decay))then
    call eh_fd(is,ie,is,ie,1,decay(:,:,:,q),co(:,:,:,q),f(:,:,:,q), &
     f(:,:,:,source1(q)),f(:,:,:,source2(q)),kind,directions(direction(q)),cb_x=cb,cb_y=cb,cb_z=cb)
   elseif((present(material).or.present(tensor_material)).and.q<=6)then
    call eh_fd(is,ie,is,ie,1,ec1(:,:,:,(q+1)/2),co(:,:,:,q),f(:,:,:,q), &
     f(:,:,:,source1(q)),f(:,:,:,source2(q)),kind,directions(direction(q)),cb_x=cb,cb_y=cb,cb_z=cb)
   else
    call eh_fd(is,ie,is,ie,1,one,co(:,:,:,q),f(:,:,:,q), &
     f(:,:,:,source1(q)),f(:,:,:,source2(q)),kind,directions(direction(q)),cb_x=cb,cb_y=cb,cb_z=cb)
   endif
  end subroutine
  subroutine inject_wave(w,electric,step)
   type(s_incident),intent(inout)::w
   logical,intent(in)::electric
   integer,intent(in)::step
   integer::q,d,a,side,face,lo(3),hi(3),i,j,k,pos(3),p,last
   real(8)::pol,inc
   a=w%axis;last=ubound(w%e,1)
   if(.not.electric)then
    w%e(0)=w%drive(step)
    w%e(1:last-1)=w%e(1:last-1)-w%ce(1:last-1)*(w%b(1:last-1)-w%b(0:last-2))
   endif
   ! Correct only stencils crossing the mask. Each split curl term
   ! gets its own correction, including at edges and MPI seams.
   do q=merge(1,7,electric),merge(6,12,electric)
    d=direction(q);pol=w%pol((source1(q)+1)/2)
    if(pol==0d0)cycle
    do side=-1,1,2
     face=merge(w%lo(d),w%hi(d)+1,side<0)-merge(0,1,electric)
     if(face<2.or.face>=dims(d))cycle
     lo=max(w%lo,2);hi=min(w%hi,dims-1)
     lo(d)=face;hi(d)=face
     do k=lo(3),hi(3)
     do j=lo(2),hi(2)
     do i=lo(1),hi(1)
      pos=[i,j,k];pos(d)=face+merge(-1,1,electric)
      p=2+w%sgn*(pos(a)-w%origin)
      if(electric)then
       inc=w%b(p-merge(1,0,w%sgn<0))
      else
       inc=w%e(p)
      endif
      f(i,j,k,q)=f(i,j,k,q)+side*co(i,j,k,q)*pol*inc
     enddo
     enddo
     enddo
    enddo
   enddo
   if(.not.electric)w%b(0:last-1)=w%b(0:last-1)-w%ch(0:last-1)*(w%e(1:last)-w%e(0:last-1))
  end subroutine
  subroutine magnetic()
   integer::q
   do q=7,12
    call apply(q,'h')
   enddo
  end subroutine
  subroutine tensor_correct(initial)
   logical,intent(in)::initial
   integer::d,q
   do d=1,3
    tensor%pred(d,:,:,:)=f(1:nx,1:ny,1:nz,2*d-1)+f(1:nx,1:ny,1:nz,2*d)
   enddo
   if(initial)then
    tensor%b=tensor%grid%diag*tensor%pred
   else
    call tensor_apply(tensor%grid,tensor%old,tensor%b)
    tensor%b=tensor%b+tensor%grid%diag*(tensor%pred-tensor%old)
   endif
   tensor%x=tensor%pred
   call tensor_solve(tensor,status)
   if(status/=0)return
   do d=1,3
   do q=2*d-1,2*d
    f(1:nx,1:ny,1:nz,q)=f(1:nx,1:ny,1:nz,q)+.5d0*(tensor%x(d,:,:,:)-tensor%pred(d,:,:,:))
   enddo
   enddo
  end subroutine
  ! For diagonal tensors the old-field terms cancel exactly and the predictor solves D+ x = D+ pred. Retain the
  ! owned norm in solver order for overflow and the zero/underflow branch.
  ! The regular E halo and diagnostics reconstruct x and D after this step.
  subroutine diagonal_correct()
   integer::i,j,k,d,q
   real(8)::b,norm2(1),delta,old_product
   norm2=0d0
   do k=2,nz-1
   do j=2,ny-1
   do i=2,nx-1
   do d=1,3
    b=f(i,j,k,2*d-1)+f(i,j,k,2*d)
    if(.not.empty_medium)then
     old_product=tensor_material%diag_minus(d,i,j,k)*tensor_material%solve%old(d,i,j,k)
     b=tensor_material%diag_plus(d,i,j,k)*b
     ! Preserve collective rejection if the cancelled product overflowed.
     if(.not.ieee_is_finite(old_product))norm2(1)=old_product
    endif
    norm2(1)=norm2(1)+tensor_material%solve%grid%weight(d,i,j,k)*b*b
   enddo
   enddo
   enddo
   enddo
   call parallel_sums(partition,norm2,status)
   if(status/=0)return
   if(.not.ieee_is_finite(norm2(1)).or.norm2(1)<0d0)then
    status=4;return
   endif
   if(norm2(1)==0d0)then
    do k=2,nz-1
    do j=2,ny-1
    do i=2,nx-1
    do d=1,3
     delta=.5d0*(0d0-(f(i,j,k,2*d-1)+f(i,j,k,2*d)))
     f(i,j,k,2*d-1:2*d)=f(i,j,k,2*d-1:2*d)+delta
    enddo
    enddo
    enddo
    enddo
   else
    ! Preserve the solver correction's signed-zero semantics.
    do q=1,6
     f(2:nx-1,2:ny-1,2:nz-1,q)=f(2:nx-1,2:ny-1,2:nz-1,q)+0d0
    enddo
   endif
  end subroutine
  ! The solver keeps the plus matrix. Borrow the other diagonals only
  ! during tensor_apply, including its halo callbacks, then restore them.
  subroutine swap_ld_diagonal(diag)
   real(8),allocatable,intent(inout)::diag(:,:,:,:)
   real(8),allocatable::tmp(:,:,:,:)
   call move_alloc(tensor_material%solve%grid%diag,tmp)
   call move_alloc(diag,tensor_material%solve%grid%diag)
   call move_alloc(tmp,diag)
  end subroutine
  subroutine tensor_ld_correct(initial)
   logical,intent(in)::initial
   integer::d,q,lo,hi(3),i,j,k
   logical::owned_solution
   if(.not.initial.and.partition%active.and..not.partition%split_fields.and.present(parallel_performance))then
    if(parallel_performance.and.tensor_material%diagonal_operator)then
     ! Advance normally exchanges old, except when it relies on this first halo.
     if(overlap.and..not.partition%electric_halo_ready)then
      call parallel_exchange(partition,tensor_material%solve%old,status)
      if(status/=0)return
     endif
     call diagonal_correct()
     return
    endif
   endif
   associate(t=>tensor_material%solve)
   if(initial)then
    do d=1,3
     t%pred(d,:,:,:)=f(1:nx,1:ny,1:nz,2*d-1)+f(1:nx,1:ny,1:nz,2*d)
    enddo
    t%x=t%pred
    call tensor_ld_matrix(tensor_material,0)
    t%b=tensor_material%diag_bg*t%pred
   else
    t%grid%model_matrix=tensor_material%minus
    call swap_ld_diagonal(tensor_material%diag_minus)
    ! First step after attachment must populate old from its owners.
    call tensor_apply(t%grid,t%old,t%b,from_synced_e=overlap.and.partition%electric_halo_ready, &
     exchange_status=status)
    call swap_ld_diagonal(tensor_material%diag_minus)
    t%grid%model_matrix=tensor_material%plus
    if(status/=0)return
    ! Keep predictor rows hot and stream the RHS in contiguous order.
!$omp parallel do schedule(static) collapse(2) private(i)
    do k=1,nz
    do j=1,ny
     do i=1,nx
      t%pred(:,i,j,k)=f(i,j,k,1:5:2)+f(i,j,k,2:6:2)
     enddo
     t%b(:,:,j,k)=t%b(:,:,j,k)-tensor_material%diag_minus(:,:,j,k)*t%old(:,:,j,k) &
                 +tensor_material%diag_plus(:,:,j,k)*t%pred(:,:,j,k)
     t%x(:,:,j,k)=t%pred(:,:,j,k)
    enddo
    enddo
!$omp end parallel do
   endif
   call tensor_solve(t,status,parallel_performance,owned_solution)
   if(status/=0)return
   ! tensor_ld_advance refreshes the reconstructed x before gathering.
   ! The later E exchange refreshes f before any magnetic stencil.
   lo=1;hi=dims
   if(owned_solution)then
    lo=2;hi=dims-1
   endif
!$omp parallel do collapse(2) schedule(static) private(d,q)
   do k=lo,hi(3)
   do j=lo,hi(2)
    do d=1,3
    do q=2*d-1,2*d
     f(lo:hi(1),j,k,q)=f(lo:hi(1),j,k,q)+.5d0*(t%x(d,lo:hi(1),j,k)-t%pred(d,lo:hi(1),j,k))
    enddo
    enddo
   enddo
   enddo
!$omp end parallel do
   if(initial)call tensor_ld_matrix(tensor_material,1)
   end associate
  end subroutine
  subroutine setup_ld()
   real(8),allocatable::c0(:,:),c1(:,:),c2(:,:),c3(:,:),c4(:),c5(:)
   integer,allocatable::media(:),poles(:)
   integer::a,b,c,d,id,pole,ios,nm,np
   nm=material%nmaterial;np=material%npole;status=2
   allocate(c0(np,nm),c1(np,nm),c2(np,nm),c3(np,nm),c4(nm),c5(nm), &
    media(nm),poles(0:nm),ec1(0:nx+1,0:ny+1,0:nz+1,3),stat=ios)
   if(ios/=0)return
   material%state%enabled=.true.;material%state%max_pole_num_ld=np
   call ld_allocate(material%state,[0,0,0],dims+1,ios)
   if(ios/=0)return
   media=[(id,id=1,nm)];poles=np;poles(0)=0;ec1=1d0
   material%m4=1d0;material%m5=1d0
   do d=1,3
    c0=0d0;c1=0d0;c2=0d0;c3=0d0;c4=0d0;c5=0d0
    call ld_coefficients(media,poles,material%gamma,material%omega,material%strength(:,:,d),material%wp,dt,pi, &
     c0,c1,c2,c3,c4,c5,material%eps(d,:))
    status=4
    do id=1,nm
     if(.not.ieee_is_finite(c4(id)).or..not.ieee_is_finite(c5(id)))return
     if(c4(id)<=0d0)return
     do pole=1,np
      if(.not.ieee_is_finite(c1(pole,id)).or..not.ieee_is_finite(c2(pole,id)))return
      if(.not.ieee_is_finite(c3(pole,id)))return
     enddo
    enddo
    material%m4(1:,d)=c4;material%m5(1:,d)=c5
    do c=1,nz
    do b=1,ny
    do a=1,nx
     id=id_at(a,b,c,d)
     if(id==0)cycle
     ec1(a,b,c,d)=c5(id)/c4(id)
     select case(d)
     case(1)
      material%state%c1_jx_ld(a,b,c,:)=c1(:,id)
      material%state%c2_jx_ld(a,b,c,:)=c2(:,id)
      material%state%c3_jx_ld(a,b,c,:)=c3(:,id)
     case(2)
      material%state%c1_jy_ld(a,b,c,:)=c1(:,id)
      material%state%c2_jy_ld(a,b,c,:)=c2(:,id)
      material%state%c3_jy_ld(a,b,c,:)=c3(:,id)
     case(3)
      material%state%c1_jz_ld(a,b,c,:)=c1(:,id)
      material%state%c2_jz_ld(a,b,c,:)=c2(:,id)
      material%state%c3_jz_ld(a,b,c,:)=c3(:,id)
     end select
    enddo
    enddo
    enddo
   enddo
   status=0
  end subroutine
  subroutine add_ld_current()
   integer::a,b,c,d,id,q
   real(8)::predictor,coefficient
   do c=1,nz
   do b=1,ny
   do a=1,nx
   do d=1,3
    id=id_at(a,b,c,d)
    select case(d)
    case(1)
     predictor=material%state%rjx_fdtd_ld(a,b,c)
    case(2)
     predictor=material%state%rjy_fdtd_ld(a,b,c)
    case(3)
     predictor=material%state%rjz_fdtd_ld(a,b,c)
    end select
    coefficient=-4d0*pi*dt/material%m4(id,d)
    do q=2*d-1,2*d
     f(a,b,c,q)=f(a,b,c,q)+coefficient*predictor/2d0
    enddo
   enddo
   enddo
   enddo
   enddo
  end subroutine
  subroutine ld_values(i,j,k,d,pole,polarization,current,oldcurrent,oldfield)
   integer,intent(in)::i,j,k,d,pole
   real(8),intent(out)::polarization,current,oldcurrent,oldfield
   integer::a,b,c
   a=modulo(i-1,nx)+1;b=modulo(j-1,ny)+1;c=modulo(k-1,nz)+1
   select case(d)
   case(1)
    polarization=material%state%px_ld(a,b,c,pole);current=material%state%rjx_ld(a,b,c,pole)
    oldcurrent=material%state%rjx_old_ld(a,b,c,pole);oldfield=material%state%ex_old_ld(a,b,c)
   case(2)
    polarization=material%state%py_ld(a,b,c,pole);current=material%state%rjy_ld(a,b,c,pole)
    oldcurrent=material%state%rjy_old_ld(a,b,c,pole);oldfield=material%state%ey_old_ld(a,b,c)
   case(3)
    polarization=material%state%pz_ld(a,b,c,pole);current=material%state%rjz_ld(a,b,c,pole)
    oldcurrent=material%state%rjz_old_ld(a,b,c,pole);oldfield=material%state%ez_old_ld(a,b,c)
   end select
  end subroutine
  real(8) function displacement(i,j,k,d,e) result(value)
   integer,intent(in)::i,j,k,d
   real(8),intent(in)::e
   real(8)::p,j0,jold,eold
   integer::pole
   if(present(tensor_material))then
    value=tensor_material%solve%displacement(d,modulo(i-1,nx)+1,modulo(j-1,ny)+1,modulo(k-1,nz)+1)+ &
     4d0*pi*tensor_material%polarization(d,modulo(i-1,nx)+1,modulo(j-1,ny)+1,modulo(k-1,nz)+1)
    return
   endif
   if(present(tensor))then
    value=tensor%displacement(d,modulo(i-1,nx)+1,modulo(j-1,ny)+1,modulo(k-1,nz)+1)
    return
   endif
   value=eps_at(i,j,k,d)*e
   if(present(material))then
    do pole=1,material%npole
     call ld_values(i,j,k,d,pole,p,j0,jold,eold)
     value=value+4d0*pi*p
    enddo
   endif
  end function
  subroutine accumulate_ld_work()
   integer::a,b,c,d,id,pole
   real(8)::p,j0,jold,eold,emid,jmid,gain,volume(3)
   status=4
   do c=1,nz
   do b=1,ny
   do a=1,nx
    volume=[h(a,1)*dual(b,2)*dual(c,3),dual(a,1)*h(b,2)*dual(c,3),dual(a,1)*dual(b,2)*h(c,3)]
    do d=1,3
     id=id_at(a,b,c,d)
     do pole=1,material%npole
      call ld_values(a,b,c,d,pole,p,j0,jold,eold)
      if(.not.ieee_is_finite(p).or..not.ieee_is_finite(j0))return
      gain=material%strength(id,pole,d)*material%wp(id)**2/(4d0*pi)
      if(gain<=0d0)cycle
      emid=.5d0*(eold+f(a,b,c,2*d-1)+f(a,b,c,2*d))
      jmid=.5d0*(jold+j0)
      material%work=material%work+dt*volume(d)*jmid*emid
      material%heat=material%heat+dt*volume(d)*material%gamma(id,pole)*jmid**2/gain
     enddo
    enddo
   enddo
   enddo
   enddo
   if(.not.ieee_is_finite(material%work).or..not.ieee_is_finite(material%heat))return
   status=0
  end subroutine
  subroutine record_probe(step)
   integer,intent(in)::step
   integer::a,b,c,d
   history(1,step)=real(step,8)*dt
   if(present(continuation))history(1,step)=real(continuation%step+step,8)*dt
   do d=1,3
    a=probe(1);b=probe(2);c=probe(3)
    history(2+d,step)=f(a,b,c,2*d-1)+f(a,b,c,2*d)
    history(5+d,step)=.5d0*(oldh(a,b,c,d)+f(a,b,c,2*d+5)+f(a,b,c,2*d+6))
   enddo
   if(partition%active.and..not.partition%probe_owner)then
    history(3:8,step)=0d0
    if(present(material_history))material_history(6:11,step)=0d0
   endif
  end subroutine

  ! Between diagnostic samples retain the last detailed columns. Probe
  ! fields and cumulative work/loss must still track each optical step.
  subroutine monitor(step)
   integer,intent(in)::step
   integer::a,b,c,q,lo(3),hi(3)
   status=4
   lo=1;hi=dims
   if(partition%active)then
    lo=2;hi=partition%core+1
   endif
   do q=1,12,2
    do c=lo(3),hi(3)
     do b=lo(2),hi(2)
      do a=lo(1),hi(1)
       if(.not.ieee_is_finite(f(a,b,c,q)+f(a,b,c,q+1)))return
      enddo
     enddo
    enddo
   enddo
   associate(m=>tensor_material)
    if(.not.all(ieee_is_finite([source_work,ledger%work,m%energy,m%heat,m%work])))return
    history(:,step)=history(:,step-1)
    material_history(:,step)=material_history(:,step-1)
    material_history(2:4,step)=[m%energy,m%heat,m%work]
    material_history(6:8,step)=m%polarization(:,probe(1),probe(2),probe(3))
    material_history(9:11,step)=m%current(:,probe(1),probe(2),probe(3))
    source_history(:,step)=source_history(:,step-1)
    source_history(1:2,step)=[source_work,-source_work]
    balance_history(:,step)=balance_history(:,step-1)
    balance_history(2:5,step)=[m%energy,m%heat,source_work,ledger%work]
   end associate
   call record_probe(step)
   status=0
  end subroutine

  subroutine diagnose(step,finish_h)
   logical,optional,intent(in)::finish_h
   integer,intent(in)::step
   integer::a,b,c,d,t(3),prev(3),next(3),pole,id
   real(8)::e0(3),h0(3),vE(3),vH(3),value,errE,errH,em,hp,field_energy,material_energy
   real(8)::polarization,current,oldcurrent,oldfield,gain,reference,balanced,work_defect
   real(8)::gauss_error,total_charge
   integer::lo(3),hi(3),am,bm,cm
   real(8)::flux(3),back(3),forward(3),width(3),spacing(3)


   status=4;value=0d0;errE=0d0;errH=0d0;material_energy=0d0;gauss_error=0d0;total_charge=0d0
   if(present(tensor_material))then
    do d=1,3
     tensor_material%solve%x(d,:,:,:)=f(1:nx,1:ny,1:nz,2*d-1)+f(1:nx,1:ny,1:nz,2*d)
    enddo
    ! Tensor input uses E alone. Finish H before tensor_apply reuses the workspace.
    if(present(finish_h))then
     if(finish_h)then
      call halo(f,12)
      if(status/=0)return
      status=4
     endif
    endif
    tensor_material%solve%grid%model_matrix=tensor_material%background
    call swap_ld_diagonal(tensor_material%diag_bg)
    ! The entire x array, including corners, sums the same E pairs as the owner.
    ! Only the periodic split step guarantees this. Always exchange the output.
    call tensor_apply(tensor_material%solve%grid,tensor_material%solve%x,tensor_material%solve%displacement, &
     from_synced_e=finish_h)
    call swap_ld_diagonal(tensor_material%diag_bg)
    tensor_material%solve%grid%model_matrix=tensor_material%plus
    material_energy=tensor_material%energy
   endif
   if(present(tensor))then
    do d=1,3
     tensor%x(d,:,:,:)=f(1:nx,1:ny,1:nz,2*d-1)+f(1:nx,1:ny,1:nz,2*d)
    enddo
    call tensor_apply(tensor%grid,tensor%x,tensor%displacement)
   endif
   ! Same owned box and traversal order as parallel_owned.
   lo=1;hi=[nx,ny,nz]
   if(partition%active)then
    lo=2;hi=partition%core+1
   endif
   do c=lo(3),hi(3)
   cm=merge(c-1,nz,c>1)
   do b=lo(2),hi(2)
   bm=merge(b-1,ny,b>1)
   do a=lo(1),hi(1)
    if(present(tensor_material))then
     ! Reuse the reconstructed E and Yee volumes from tensor_apply.
     ! Only D wraps here; H already has the physical or exchanged halo.
     am=merge(a-1,nx,a>1)
     associate(g=>tensor_material%solve,pol=>tensor_material%polarization)
      e0=g%x(:,a,b,c)
      vE=g%grid%weight(:,a,b,c)
      flux=g%displacement(:,a,b,c)+4d0*pi*pol(:,a,b,c)
      back=[g%displacement(1,am,b,c)+4d0*pi*pol(1,am,b,c), &
            g%displacement(2,a,bm,c)+4d0*pi*pol(2,a,bm,c), &
            g%displacement(3,a,b,cm)+4d0*pi*pol(3,a,b,cm)]
      h0=f(a,b,c,7:11:2)+f(a,b,c,8:12:2)
      ! A nonfinite split component cannot yield a finite IEEE sum.
      ! Check the final Yee fields after source, material and halo updates.
      if(.not.all(ieee_is_finite(e0)).or..not.all(ieee_is_finite(h0)))return
      forward=[f(a+1,b,c,7)+f(a+1,b,c,8),f(a,b+1,c,9)+f(a,b+1,c,10),f(a,b,c+1,11)+f(a,b,c+1,12)]
      width=[dual(a,1),dual(b,2),dual(c,3)]
      spacing=[h(a,1),h(b,2),h(c,3)]
      vH=[width(1)*spacing(2)*spacing(3),spacing(1)*width(2)*spacing(3),spacing(1)*spacing(2)*width(3)]
      de=0d0;dh=0d0
      do d=1,3
       value=value+.5d0*(vE(d)*e0(d)*g%displacement(d,a,b,c)+vH(d)*oldh(a,b,c,d)*h0(d))
       de=de+(flux(d)-back(d))/width(d)
       dh=dh+(forward(d)-h0(d))/spacing(d)
      enddo
     end associate
    else
     t=[a,b,c]
     do d=1,3
      e0(d)=f(a,b,c,2*d-1)+f(a,b,c,2*d)
      h0(d)=f(a,b,c,2*d+5)+f(a,b,c,2*d+6)
     enddo
     if(.not.all(ieee_is_finite(e0)).or..not.all(ieee_is_finite(h0)))return
     vE=[h(a,1)*dual(b,2)*dual(c,3),dual(a,1)*h(b,2)*dual(c,3),dual(a,1)*dual(b,2)*h(c,3)]
     vH=[dual(a,1)*h(b,2)*h(c,3),h(a,1)*dual(b,2)*h(c,3),h(a,1)*h(b,2)*dual(c,3)]
     de=0d0;dh=0d0
     do d=1,3
      if(tensor_active)then
       value=value+.5d0*(vE(d)*e0(d)*tensor%displacement(d,a,b,c)+vH(d)*oldh(a,b,c,d)*h0(d))
      else
       value=value+.5d0*(vE(d)*eps_at(a,b,c,d)*e0(d)*e0(d)+vH(d)*oldh(a,b,c,d)*h0(d))
      endif
      prev=t;prev(d)=prev(d)-1;next=t;next(d)=next(d)+1
      em=f(prev(1),prev(2),prev(3),2*d-1)+f(prev(1),prev(2),prev(3),2*d)
      hp=f(next(1),next(2),next(3),2*d+5)+f(next(1),next(2),next(3),2*d+6)
      de=de+(displacement(a,b,c,d,e0(d))-displacement(prev(1),prev(2),prev(3),d,em))/dual(t(d),d)
      if(present(material))then
       id=id_at(a,b,c,d)
       do pole=1,material%npole
        call ld_values(a,b,c,d,pole,polarization,current,oldcurrent,oldfield)
        if(.not.ieee_is_finite(polarization).or..not.ieee_is_finite(current))return
        gain=material%strength(id,pole,d)*material%wp(id)**2/(4d0*pi)
        if(gain>0d0)material_energy=material_energy+ &
         vE(d)*(current**2+(material%omega(id,pole)*polarization)**2)/(2d0*gain)
       enddo
      endif
      dh=dh+(hp-h0(d))/h(t(d),d)
     enddo
    endif
    if(present(nprofile))then
     position=[coord(a,1),coord(b,2),coord(c,3)]
     if(present(boundary))then
      if(.not.pml_contains(boundary,position))gauss_error=max(gauss_error,abs(de-4d0*pi*charge(a,b,c)))
     else
      gauss_error=max(gauss_error,abs(de-4d0*pi*charge(a,b,c)))
     endif
     total_charge=total_charge+charge(a,b,c)*dual(a,1)*dual(b,2)*dual(c,3)
    endif
    errE=max(errE,abs(de));errH=max(errH,abs(dh))
   enddo
   enddo
   enddo
   if(.not.ieee_is_finite(value).or..not.ieee_is_finite(errE).or..not.ieee_is_finite(errH))return
   field_energy=value/(4d0*pi)
   value=value+4d0*pi*material_energy
   balanced=value
   if(present(nprofile))then
    balanced=value+4d0*pi*source_work
    if(.not.ieee_is_finite(source_work).or..not.ieee_is_finite(balanced))return
    if(.not.ieee_is_finite(gauss_error).or..not.ieee_is_finite(total_charge))return
    source_gauss=max(source_gauss,gauss_error)
    source_scale=max(source_scale,abs(initial_energy),abs(value),4d0*pi*abs(source_work))
    source_history(:,step)=[source_work,-source_work,(balanced-initial_energy)/(4d0*pi),total_charge,source_gauss]
    if(step==0)source_history(3,step)=0d0
   endif
   if(present(material))then
    balanced=value+4d0*pi*material%heat
    reference=max(abs(initial_energy)/(4d0*pi),tiny(1d0))
    if(present(balance_stats))reference=max(reference,abs(field_energy)+material_energy+material%heat,abs(material%work))
    work_defect=abs(material%work-material_energy-material%heat)
    material%work_error=max(material%work_error,work_defect)
    material%relative_work_error=max(material%relative_work_error,work_defect/reference)
    if(.not.ieee_is_finite(material_energy).or..not.ieee_is_finite(balanced))return
    if(.not.ieee_is_finite(material%relative_work_error))return
    material_history(:,step)=0d0
    material_history(1:5,step)=[field_energy,material_energy,material%heat,material%work, &
     (balanced-initial_energy)/(4d0*pi)]
    if(step==0)material_history(5,step)=0d0
    do d=1,3
    do pole=1,material%npole
     call ld_values(probe(1),probe(2),probe(3),d,pole,polarization,current,oldcurrent,oldfield)
     material_history(5+d,step)=material_history(5+d,step)+polarization
     material_history(8+d,step)=material_history(8+d,step)+current
    enddo
    enddo
   endif
   if(present(tensor_material))then
    balanced=value+4d0*pi*tensor_material%heat
    if(.not.ieee_is_finite(balanced))return
    material_history(:,step)=0d0
    material_history(1:5,step)=[field_energy,material_energy,tensor_material%heat,tensor_material%work, &
     (balanced-initial_energy)/(4d0*pi)]
    if(step==0)material_history(5,step)=0d0
    material_history(6:8,step)=tensor_material%polarization(:,probe(1),probe(2),probe(3))
    material_history(9:11,step)=tensor_material%current(:,probe(1),probe(2),probe(3))
   endif
   if(present(balance_history))then
    material_heat=0d0
    if(present(material))material_heat=material%heat
    if(present(tensor_material))material_heat=tensor_material%heat
    budget_residual=field_energy+material_energy+material_heat+source_work+ledger%work-initial_energy/(4d0*pi)
    if(step==0)budget_residual=0d0
    budget_scale=max(budget_scale,abs(initial_energy)/(4d0*pi),abs(field_energy)+material_energy, &
     abs(material_heat),abs(source_work),abs(ledger%work))
    if(.not.ieee_is_finite(budget_residual).or..not.ieee_is_finite(budget_scale))return
    balance_history(:,step)=[field_energy,material_energy,material_heat,source_work,ledger%work,budget_residual,source_gauss]
    balance_stats(1)=max(balance_stats(1),abs(budget_residual))
    balance_stats(2)=balance_stats(1)/max(budget_scale,tiny(1d0));balance_stats(3)=budget_scale
    if(present(material_history))material_history(5,step)=budget_residual
    source_history(3,step)=budget_residual-ledger%work
   endif
   call record_probe(step)
   history(2,step)=value
   history(9:10,step)=[errE,errH]
   if(step>0)then
    stats(6)=max(stats(6),abs(balanced-initial_energy))
    if(present(nprofile))then
     stats(2)=stats(6)/max(source_scale,tiny(1d0))
    else
     stats(2)=stats(6)/max(abs(initial_energy),tiny(1d0))
    endif
   endif
   stats(3)=max(stats(3),errE);stats(4)=max(stats(4),errH);status=0
  end subroutine
 end function
end module
! Explicit electric sheet source for coordinate-grid FDTD (Gaussian atomic units).
! The downstream continuum wave is E=-2*pi*K/c; the upstream wave is also emitted.
integer(c_int) function sp_grid_plane_source(nx,ny,nz,x,y,z,axis,position,amplitude,omega,duration, &
 start,cep,dt,nt,polarization,profile,samples,stats) bind(C) result(status)
 use iso_c_binding
 use, intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 integer(c_int),value::nx,ny,nz,axis,nt
 real(c_double),intent(in)::x(nx+1),y(ny+1),z(nz+1),polarization(3)
 real(c_double),value::position,amplitude,omega,duration,start,cep,dt
 real(c_double),intent(inout)::profile(nx,ny,nz,3),samples(nt),stats(3)
 integer::i,j,k,d,n,lo,count,index,slot
 real(c_double)::pi,u,phase,envelope,electric,w(2),v(2),face,previous,next,total
 status=1
 if(min(nx,ny,nz)<2.or.nt<1.or.axis<1.or.axis>3)return
 if(.not.ieee_is_finite(position).or..not.ieee_is_finite(amplitude))return
 if(.not.ieee_is_finite(omega).or..not.ieee_is_finite(duration))return
 if(.not.ieee_is_finite(start).or..not.ieee_is_finite(cep).or..not.ieee_is_finite(dt))return
 if(amplitude<0d0.or.omega<=0d0.or.duration<=0d0.or.dt<=0d0)return
 total=0d0
 do d=1,3
  if(.not.ieee_is_finite(polarization(d)))return
  total=total+polarization(d)**2
 enddo
 if(abs(total-1d0)>1d-12.or.abs(polarization(axis))>1d-12)return
 do d=1,3
  count=nx+1
  if(d==2)count=ny+1
  if(d==3)count=nz+1
  do i=1,count
   face=coordinate(d,i)
   if(.not.ieee_is_finite(face))return
   if(i>1)then
    if(face<=coordinate(d,i-1))return
   endif
  enddo
 enddo
 count=nx
 if(axis==2)count=ny
 if(axis==3)count=nz
 if(position<coordinate(axis,1).or.position>coordinate(axis,count))return
 lo=1
 do i=2,count-1
  if(coordinate(axis,i)<=position)lo=i
 enddo
 w(2)=(position-coordinate(axis,lo))/(coordinate(axis,lo+1)-coordinate(axis,lo));w(1)=1d0-w(2)
 do slot=1,2
  i=lo+slot-1
  previous=coordinate(axis,max(1,i-1));next=coordinate(axis,i+1)
  v(slot)=.5d0*(next-previous)
 enddo
 profile=0d0;samples=0d0;stats=0d0
 do d=1,3
 do k=1,nz
 do j=1,ny
 do i=1,nx
  index=i
  if(axis==2)index=j
  if(axis==3)index=k
  if(index==lo)profile(i,j,k,d)=polarization(d)*w(1)/v(1)
  if(index==lo+1)profile(i,j,k,d)=polarization(d)*w(2)/v(2)
  if(.not.ieee_is_finite(profile(i,j,k,d)))then
   status=4;return
  endif
 enddo
 enddo
 enddo
 enddo
 pi=acos(-1d0)
 do n=1,nt
  u=(n-.5d0)*dt-start-.5d0*duration
  electric=0d0
  if(abs(u)<.5d0*duration)then
   phase=omega*u+2d0*pi*cep;envelope=cos(pi*u/duration)**2
   electric=amplitude*(envelope*cos(phase)-pi/(omega*duration)*sin(2d0*pi*u/duration)*sin(phase))
  endif
  samples(n)=-137.035999084d0/(2d0*pi)*electric
  if(.not.ieee_is_finite(electric).or..not.ieee_is_finite(samples(n)))then
   status=4;return
  endif
  stats(3)=max(stats(3),abs(electric))
 enddo
 stats(1)=sum(w);stats(2)=w(1)*coordinate(axis,lo)+w(2)*coordinate(axis,lo+1)
 status=0
contains
 real(c_double) function coordinate(d,i) result(value)
  integer,intent(in)::d,i
  select case(d)
  case(1);value=x(i)
  case(2);value=y(i)
  case(3);value=z(i)
  end select
 end function
end function

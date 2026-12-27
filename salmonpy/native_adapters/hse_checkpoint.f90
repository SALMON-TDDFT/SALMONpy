! Copyright 2026 SALMONpy contributors. Apache-2.0.
! Same-binary numerical checkpoint for serial or k-only MPI full-support fast-PR HSE.
! This module owns no FFT plans, C pointers, accelerators or communicators.
! Callers authenticate the archive/configuration and initialize the fresh CPU
! kernel by exx_refresh before read (operator construction, no propagation).
module hse_checkpoint
 use iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use exx_symmetry,only:s_exx_symmetry_map,symmetry_check_field
 use exx_rt_state,only:s_exx_rt_state
 use exx_ace,only:s_exx_ace
 use exx_factor_history,only:s_factor_history
 use exx_k_exchange,only:exx_k_kernel
 implicit none
 private
 public::hse_checkpoint_write,hse_checkpoint_read,numeric_payload,hse_checkpoint_install,hse_checkpoint_capture
 public::hse_merge_r_array,hse_merge_r_payload
 public::hse_merge_o_array,hse_merge_o_ace,hse_merge_o_payload,hse_merge_o_history
 public::hse_merge_k_array,hse_merge_k_history,hse_merge_k_ace,hse_merge_k_payload,hse_merge_packed_columns
 type numeric_payload
  ! Value-only map/cache: no FFT plans, pointers or communicator ownership.
  type(s_exx_symmetry_map),allocatable::symmetry
  logical::exx_freeze=.false.,exx_force_full_action=.false.
  logical::exx_adaptive_ready=.false.,exx_support_changed=.false.
  real(8)::exx_exchange_energy=0d0
  real(8),allocatable::cached_occupation(:,:)
  complex(8),allocatable::cached_action(:,:,:)
  logical::finite_support_localized=.true.,radius_warning_reported=.false.
  logical::adaptive_active=.false.,cached_adaptive_ready=.false.
  type(s_exx_ace)::scf_damped_ace,ace,initial_ace,midpoint_ace
  logical::scf_operator_damped=.false.
  type(s_factor_history),allocatable::factor_history(:),ptcn_history(:)
  logical::factor_initialized=.false.,factor_configured=.false.,factor_experiment=.false.,factor_learned=.false.
  logical::factor_prediction_installed=.false.,factor_all_ready=.false.
  real(8),allocatable::factor_occupation(:,:,:)
  integer::factor_step=0
  character(512)::factor_restart_directory=''
  integer::factor_restart_step=-1
  integer::ptcn_accepted_step=0
  logical::ptcn_attempted=.false.,ptcn_predicted=.false.
  real(8)::ptcn_history_dt=0d0
  complex(8),allocatable::full_source(:,:,:),initial_source(:,:,:)
  logical::taylor_active=.false.,taylor_midpoint=.false.
  complex(8),allocatable::cached_source(:,:,:),target_work(:,:,:),action_work(:,:,:)
  logical::reported_team=.false.
  integer(int64)::kernel_pair_fft_pairs=0_int64
 end type
 type kernel_metadata
  integer::n(3)=0,mesh(3)=0,ng=0,nk=0,nq=0,block=0,phase_start=0
  integer,allocatable::order(:),point(:,:),shift(:,:),distance_index(:,:,:,:)
  real(8),allocatable::kernel(:,:,:)
  complex(8),allocatable::phase(:,:)
 end type
contains
 subroutine hse_checkpoint_write(unit,state,status)
  integer,intent(in)::unit
  type(s_exx_rt_state),intent(in)::state
  integer,intent(out)::status
  type(numeric_payload)::value
  type(kernel_metadata)::metadata
  character(32)::magic
  integer(int64)::limit
  status=1
  if(.not.supported(state))return
  call capture(state,value,metadata)
  if(.not.valid_payload(value))return
  limit=element_limit(state)
  status=0;magic='SALMONPY_HSE_NUMERIC_V1'
  if(allocated(value%symmetry))magic='SALMONPY_HSE_NUMERIC_V2'
  write(unit,iostat=status)magic
  if(status/=0)return
  call io_metadata(unit,.false.,metadata,limit,status)
  if(allocated(value%symmetry))call io_symmetry(unit,.false.,value%symmetry,state%native_symmetry,status, &
      state%native_kernel%phase_start,size(state%native_kernel%phase,2))
  call io_numeric(unit,.false.,value,limit,status)
  if(status/=0)return
  magic='SALMONPY_HSE_COMPLETE_V1'
  if(allocated(value%symmetry))magic='SALMONPY_HSE_COMPLETE_V2'
  write(unit,iostat=status)magic
 end subroutine
 subroutine hse_checkpoint_read(unit,state,status,validate_only,staged,donor_k)
  integer,intent(in)::unit
  type(s_exx_rt_state),intent(inout)::state
  integer,intent(out)::status
  logical,optional,intent(in)::validate_only
  type(numeric_payload),allocatable,optional,intent(out)::staged
  integer,optional,intent(in)::donor_k(2)
  integer::phase_range(2)
  type(numeric_payload)::candidate
  type(kernel_metadata)::metadata,expected
  character(32)::magic
  integer(int64)::limit
  status=1
  if(.not.supported(state))return
  if(present(donor_k))then
    ! A foreign ownership shard can only become a detached donor, never install.
    if(.not.present(staged))return
    phase_range=donor_k
    if(state%native_symmetry%nsym/=0)then
      if(donor_k(1)<1.or.donor_k(2)>state%native_symmetry%nrep.or.donor_k(2)<donor_k(1))return
      phase_range=[state%native_symmetry%first(donor_k(1)),state%native_symmetry%first(donor_k(2)+1)-1]
    endif
  endif
  call capture(state,candidate,expected)
  metadata=expected
  limit=element_limit(state)
  read(unit,iostat=status)magic
  if(status/=0)return
  if((magic/='SALMONPY_HSE_NUMERIC_V1'.or.allocated(candidate%symmetry)).and. &
     (magic/='SALMONPY_HSE_NUMERIC_V2'.or..not.allocated(candidate%symmetry)))then
    status=1;return
  endif
  call io_metadata(unit,.true.,metadata,limit,status)
  if(status/=0)return
  if(present(donor_k))then
    if(.not.hse_partition_metadata_matches(metadata,expected,phase_range))then
      status=1;return
    endif
  else
    if(.not.same_metadata(metadata,expected))then
      status=1;return
    endif
  endif
  if(allocated(candidate%symmetry))then
    if(present(donor_k))then
      call io_symmetry(unit,.true.,candidate%symmetry,state%native_symmetry,status, &
        phase_range(1),phase_range(2)-phase_range(1)+1)
    else
      call io_symmetry(unit,.true.,candidate%symmetry,state%native_symmetry,status, &
        state%native_kernel%phase_start,size(state%native_kernel%phase,2))
    endif
    if(status/=0)return
  endif
  call io_numeric(unit,.true.,candidate,limit,status)
  if(status/=0)return
  read(unit,iostat=status)magic
  if(status/=0)return
  if(allocated(candidate%symmetry))then
    if(magic/='SALMONPY_HSE_COMPLETE_V2')then
      status=1;return
    endif
  else
    if(magic/='SALMONPY_HSE_COMPLETE_V1')then
      status=1;return
    endif
  endif
  if(.not.valid_payload(candidate))then
    status=1;return
  endif
  if(present(validate_only))then
    if(validate_only)return
  endif
  if(present(staged))then
    allocate(staged)
    staged=candidate
    return
  endif
  call hse_checkpoint_install(state,candidate)
 end subroutine
 subroutine hse_checkpoint_capture(state,value,status)
  type(s_exx_rt_state),intent(in)::state
  type(numeric_payload),intent(out)::value
  integer,intent(out)::status
  status=1
  if(.not.supported(state))return
  call capture(state,value)
  status=0
 end subroutine
 subroutine hse_checkpoint_install(state,candidate)
  type(s_exx_rt_state),intent(inout)::state
  type(numeric_payload),intent(inout)::candidate
  ! Numerical-only commit. In particular, never assign the whole HSE state.
  if(allocated(candidate%symmetry))call install_symmetry(state%native_symmetry,candidate%symmetry)
  state%exx_freeze=candidate%exx_freeze
  state%exx_force_full_action=candidate%exx_force_full_action
  state%exx_adaptive_ready=candidate%exx_adaptive_ready
  state%exx_support_changed=candidate%exx_support_changed
  state%exx_exchange_energy=candidate%exx_exchange_energy
  if(allocated(candidate%cached_occupation))then
    call move_alloc(candidate%cached_occupation,state%cached_occupation)
  else
    if(allocated(state%cached_occupation))deallocate(state%cached_occupation)
  endif
  if(allocated(candidate%cached_action))then
    call move_alloc(candidate%cached_action,state%cached_action)
  else
    if(allocated(state%cached_action))deallocate(state%cached_action)
  endif
  state%finite_support_localized=candidate%finite_support_localized
  state%radius_warning_reported=candidate%radius_warning_reported
  state%adaptive_active=candidate%adaptive_active
  state%cached_adaptive_ready=candidate%cached_adaptive_ready
  state%scf_damped_ace=candidate%scf_damped_ace
  state%ace=candidate%ace
  state%initial_ace=candidate%initial_ace
  state%midpoint_ace=candidate%midpoint_ace
  state%scf_operator_damped=candidate%scf_operator_damped
  if(allocated(candidate%factor_history))then
    call move_alloc(candidate%factor_history,state%factor_history)
  else
    if(allocated(state%factor_history))deallocate(state%factor_history)
  endif
  if(allocated(candidate%ptcn_history))then
    call move_alloc(candidate%ptcn_history,state%ptcn_history)
  else
    if(allocated(state%ptcn_history))deallocate(state%ptcn_history)
  endif
  state%factor_initialized=candidate%factor_initialized
  state%factor_configured=candidate%factor_configured
  state%factor_experiment=candidate%factor_experiment
  state%factor_learned=candidate%factor_learned
  state%factor_prediction_installed=candidate%factor_prediction_installed
  state%factor_all_ready=candidate%factor_all_ready
  if(allocated(candidate%factor_occupation))then
    call move_alloc(candidate%factor_occupation,state%factor_occupation)
  else
    if(allocated(state%factor_occupation))deallocate(state%factor_occupation)
  endif
  state%factor_step=candidate%factor_step
  state%factor_restart_directory=candidate%factor_restart_directory
  state%factor_restart_step=candidate%factor_restart_step
  state%ptcn_accepted_step=candidate%ptcn_accepted_step
  state%ptcn_attempted=candidate%ptcn_attempted
  state%ptcn_predicted=candidate%ptcn_predicted
  state%ptcn_history_dt=candidate%ptcn_history_dt
  if(allocated(candidate%full_source))then
    call move_alloc(candidate%full_source,state%full_source)
  else
    if(allocated(state%full_source))deallocate(state%full_source)
  endif
  if(allocated(candidate%initial_source))then
    call move_alloc(candidate%initial_source,state%initial_source)
  else
    if(allocated(state%initial_source))deallocate(state%initial_source)
  endif
  state%taylor_active=candidate%taylor_active
  state%taylor_midpoint=candidate%taylor_midpoint
  if(allocated(candidate%cached_source))then
    call move_alloc(candidate%cached_source,state%cached_source)
  else
    if(allocated(state%cached_source))deallocate(state%cached_source)
  endif
  if(allocated(candidate%target_work))then
    call move_alloc(candidate%target_work,state%target_work)
  else
    if(allocated(state%target_work))deallocate(state%target_work)
  endif
  if(allocated(candidate%action_work))then
    call move_alloc(candidate%action_work,state%action_work)
  else
    if(allocated(state%action_work))deallocate(state%action_work)
  endif
  state%reported_team=candidate%reported_team
  state%native_kernel%pair_fft_pairs=candidate%kernel_pair_fft_pairs

 end subroutine
 logical function valid_symmetry(map) result(ok)
  type(s_exx_symmetry_map),intent(in)::map
  integer::status,nf,nr,ns,ng,i,j,total
  integer(int64)::points
  ok=.false.
  call symmetry_check_field(map,[0d0,0d0,0d0],status)
  if(status/=0.or.any(map%n<1))return
  nf=map%nfull;nr=map%nrep;ns=map%nsym
  points=1_int64
  do i=1,3
    if(int(map%n(i),int64)>int(huge(0),int64)/points)return
    points=points*int(map%n(i),int64)
  enddo
  ng=int(points)
  if(.not.allocated(map%cart_rotation))return
  if(any(lbound(map%cart_rotation)/=1))return
  if(any(shape(map%cart_rotation)/=[3,3,ns]))return
  if(.not.allocated(map%full_k))return
  if(any(lbound(map%full_k)/=1))return
  if(any(shape(map%full_k)/=[3,nf]))return
  if(.not.allocated(map%rep_k))return
  if(any(lbound(map%rep_k)/=1))return
  if(any(shape(map%rep_k)/=[3,nr]))return
  if(.not.allocated(map%rotation))return
  if(any(lbound(map%rotation)/=1))return
  if(any(shape(map%rotation)/=[3,3,ns]))return
  if(.not.allocated(map%translation))return
  if(any(lbound(map%translation)/=1))return
  if(any(shape(map%translation)/=[3,ns]))return
  if(.not.allocated(map%first))return
  if(any(lbound(map%first)/=1))return
  if(any(shape(map%first)/=[nr+1]))return
  if(.not.allocated(map%owner))return
  if(any(lbound(map%owner)/=1))return
  if(any(shape(map%owner)/=[nf]))return
  if(.not.allocated(map%operations))return
  if(any(lbound(map%operations)/=1))return
  if(any(shape(map%operations)/=[ns,nf]))return
  if(.not.allocated(map%multiplicity))return
  if(any(lbound(map%multiplicity)/=1))return
  if(any(shape(map%multiplicity)/=[nf]))return
  if(.not.allocated(map%grid))return
  if(any(lbound(map%grid)/=1))return
  if(any(shape(map%grid)/=[ng,ns]))return
  block
    integer::a,b,c
    do a=1,size(map%h,1)
      if(.not.ieee_is_finite(map%h(a)))return
    enddo
  end block
  block
    integer::a,b,c
    do a=1,size(map%cell,1)
    do b=1,size(map%cell,2)
      if(.not.ieee_is_finite(map%cell(a,b)))return
    enddo
    enddo
  end block
  block
    integer::a,b,c
    do a=1,size(map%inverse_cell,1)
    do b=1,size(map%inverse_cell,2)
      if(.not.ieee_is_finite(map%inverse_cell(a,b)))return
    enddo
    enddo
  end block
  block
    integer::a,b,c
    do a=1,size(map%cart_rotation,1)
    do b=1,size(map%cart_rotation,2)
    do c=1,size(map%cart_rotation,3)
      if(.not.ieee_is_finite(map%cart_rotation(a,b,c)))return
    enddo
    enddo
    enddo
  end block
  block
    integer::a,b,c
    do a=1,size(map%full_k,1)
    do b=1,size(map%full_k,2)
      if(.not.ieee_is_finite(map%full_k(a,b)))return
    enddo
    enddo
  end block
  block
    integer::a,b,c
    do a=1,size(map%rep_k,1)
    do b=1,size(map%rep_k,2)
      if(.not.ieee_is_finite(map%rep_k(a,b)))return
    enddo
    enddo
  end block
  block
    integer::a,b,c
    do a=1,size(map%rotation,1)
    do b=1,size(map%rotation,2)
    do c=1,size(map%rotation,3)
      if(.not.ieee_is_finite(map%rotation(a,b,c)))return
    enddo
    enddo
    enddo
  end block
  block
    integer::a,b,c
    do a=1,size(map%translation,1)
    do b=1,size(map%translation,2)
      if(.not.ieee_is_finite(map%translation(a,b)))return
    enddo
    enddo
  end block
  if(any(map%h<=0d0))return
  if(any(map%owner<1).or.any(map%owner>nr))return
  if(any(map%grid<1).or.any(map%grid>ng))return
  if(any(map%multiplicity<1).or.any(map%multiplicity>ns))return
  if(map%max_little/=maxval(map%multiplicity))return
  do i=1,nr
    if(map%first(i+1)<=map%first(i).or.map%first(i)<1.or.map%first(i+1)>nf+1)return
    if(any(map%owner(map%first(i):map%first(i+1)-1)/=i))return
  enddo
  do i=1,nf
    if(any(map%operations(:map%multiplicity(i),i)<1))return
    if(any(map%operations(:map%multiplicity(i),i)>ns))return
  enddo
  if(allocated(map%cached_phase).neqv.allocated(map%phase_offset))return
  if(.not.allocated(map%cached_phase))then
    if(map%cached_first/=1.or.map%cached_count/=0)return
  else
    if(map%cached_first<1.or.map%cached_count<1.or.map%cached_count>nf)return
    if(map%cached_first>nf-map%cached_count+1)return
    if(any(lbound(map%phase_offset)/=1).or.size(map%phase_offset)/=map%cached_count+1)return
    if(map%phase_offset(1)/=0)return
    total=0
    do i=1,map%cached_count
      if(map%multiplicity(map%cached_first+i-1)>huge(0)-total)return
      total=total+map%multiplicity(map%cached_first+i-1)
      if(map%phase_offset(i+1)/=total)return
    enddo
    if(any(lbound(map%cached_phase)/=1))return
    if(any(shape(map%cached_phase)/=[ng,total]))return
    do j=1,total;do i=1,ng
      if(.not.ieee_is_finite(real(map%cached_phase(i,j),8)))return
      if(.not.ieee_is_finite(aimag(map%cached_phase(i,j))))return
    enddo;enddo
  endif
  ok=.true.
 end function
 subroutine install_symmetry(target,source)
  type(s_exx_symmetry_map),intent(inout)::target,source
  ! Map has only scalar/allocatable numerical values; moving allocatables cannot
  ! duplicate FFT plans or allocate memory during the commit.
  target%nfull=source%nfull
  target%nrep=source%nrep
  target%nsym=source%nsym
  target%max_little=source%max_little
  target%n=source%n
  target%h=source%h
  target%cell=source%cell
  target%inverse_cell=source%inverse_cell
  target%cached_first=source%cached_first
  target%cached_count=source%cached_count
  if(allocated(target%cart_rotation))deallocate(target%cart_rotation)
  if(allocated(source%cart_rotation))call move_alloc(source%cart_rotation,target%cart_rotation)
  if(allocated(target%full_k))deallocate(target%full_k)
  if(allocated(source%full_k))call move_alloc(source%full_k,target%full_k)
  if(allocated(target%rep_k))deallocate(target%rep_k)
  if(allocated(source%rep_k))call move_alloc(source%rep_k,target%rep_k)
  if(allocated(target%rotation))deallocate(target%rotation)
  if(allocated(source%rotation))call move_alloc(source%rotation,target%rotation)
  if(allocated(target%translation))deallocate(target%translation)
  if(allocated(source%translation))call move_alloc(source%translation,target%translation)
  if(allocated(target%first))deallocate(target%first)
  if(allocated(source%first))call move_alloc(source%first,target%first)
  if(allocated(target%owner))deallocate(target%owner)
  if(allocated(source%owner))call move_alloc(source%owner,target%owner)
  if(allocated(target%operations))deallocate(target%operations)
  if(allocated(source%operations))call move_alloc(source%operations,target%operations)
  if(allocated(target%multiplicity))deallocate(target%multiplicity)
  if(allocated(source%multiplicity))call move_alloc(source%multiplicity,target%multiplicity)
  if(allocated(target%grid))deallocate(target%grid)
  if(allocated(source%grid))call move_alloc(source%grid,target%grid)
  if(allocated(target%phase_offset))deallocate(target%phase_offset)
  if(allocated(source%phase_offset))call move_alloc(source%phase_offset,target%phase_offset)
  if(allocated(target%cached_phase))deallocate(target%cached_phase)
  if(allocated(source%cached_phase))call move_alloc(source%cached_phase,target%cached_phase)
 end subroutine
 subroutine io_symmetry(unit,reading,value,expected,status,phase_first,phase_count)
  integer,intent(in)::unit
  logical,intent(in)::reading
  type(s_exx_symmetry_map),intent(inout)::value
  type(s_exx_symmetry_map),intent(in)::expected
  integer,intent(inout)::status
  integer,intent(in)::phase_first,phase_count
  integer::header(7),first,count,columns,i,allocation_status
  logical::cached
  if(status/=0)return
  ! All static array sizes come from the independently initialized fresh map.
  ! The stream cannot choose allocation sizes. The wrapper authenticated it first.
  header=[value%nfull,value%nrep,value%nsym,value%max_little,value%n]
  if(reading)then
    read(unit,iostat=status)header
    if(status/=0)return
    if(any(header/=[expected%nfull,expected%nrep,expected%nsym,expected%max_little,expected%n]))then
      status=1;return
    endif
  else
    write(unit,iostat=status)header
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%h
  else
    write(unit,iostat=status)value%h
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%h/=expected%h))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%cell
  else
    write(unit,iostat=status)value%cell
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%cell/=expected%cell))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%inverse_cell
  else
    write(unit,iostat=status)value%inverse_cell
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%inverse_cell/=expected%inverse_cell))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%cart_rotation
  else
    write(unit,iostat=status)value%cart_rotation
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%cart_rotation/=expected%cart_rotation))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%full_k
  else
    write(unit,iostat=status)value%full_k
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%full_k/=expected%full_k))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%rep_k
  else
    write(unit,iostat=status)value%rep_k
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%rep_k/=expected%rep_k))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%rotation
  else
    write(unit,iostat=status)value%rotation
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%rotation/=expected%rotation))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%translation
  else
    write(unit,iostat=status)value%translation
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%translation/=expected%translation))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%first
  else
    write(unit,iostat=status)value%first
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%first/=expected%first))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%owner
  else
    write(unit,iostat=status)value%owner
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%owner/=expected%owner))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%operations
  else
    write(unit,iostat=status)value%operations
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%operations/=expected%operations))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%multiplicity
  else
    write(unit,iostat=status)value%multiplicity
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%multiplicity/=expected%multiplicity))then
      status=1;return
    endif
  endif
  if(reading)then
    read(unit,iostat=status)value%grid
  else
    write(unit,iostat=status)value%grid
  endif
  if(status/=0)return
  if(reading)then
    if(any(value%grid/=expected%grid))then
      status=1;return
    endif
  endif
  cached=allocated(value%cached_phase);first=value%cached_first;count=value%cached_count
  if(reading)then
    read(unit,iostat=status)cached,first,count
  else
    write(unit,iostat=status)cached,first,count
  endif
  if(status/=0)return
  ! Cache presence is optional optimization state, not partition identity.
  ! Pin any saved cache to trusted kernel ownership before indexing/allocating.
  if(cached)then
    if(first/=phase_first.or.count/=phase_count)then
      status=1;return
    endif
  else
    if(first/=1.or.count/=0)then
      status=1;return
    endif
  endif
  if(reading)then
    if(allocated(value%cached_phase))deallocate(value%cached_phase)
    if(allocated(value%phase_offset))deallocate(value%phase_offset)
    value%cached_first=first;value%cached_count=count
    if(cached)then
      columns=0
      do i=first,first+count-1
        if(expected%multiplicity(i)>huge(0)-columns)then
          status=1;return
        endif
        columns=columns+expected%multiplicity(i)
      enddo
      allocate(value%phase_offset(count+1),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
      allocate(value%cached_phase(size(expected%grid,1),columns),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    endif
  endif
  if(cached)then
    if(reading)then
      read(unit,iostat=status)value%phase_offset,value%cached_phase
    else
      write(unit,iostat=status)value%phase_offset,value%cached_phase
    endif
    if(status/=0)return
  endif
  if(.not.valid_symmetry(value))status=1
 end subroutine
 logical function supported(state) result(ok)
  type(s_exx_rt_state),intent(in)::state
  ok=.false.
  if(.not.state%native_resources_enabled.or..not.allocated(state%native_kernel))return
  if(any(state%native_kernel%n<1).or.state%native_kernel%ng<1.or.state%native_kernel%nk<1)return
  if(allocated(state%native_kernel%accelerator))return
  if(state%native_kernel%nq/=state%native_kernel%nk)return
  if(state%native_symmetry%nfull/=0.or.state%native_symmetry%nrep/=0.or.state%native_symmetry%nsym/=0)then
    if(.not.valid_symmetry(state%native_symmetry))return
    if(any(state%native_symmetry%n/=state%native_kernel%n))return
    if(state%native_symmetry%nfull/=state%native_kernel%nk)return
    ! Rank-local full-star phase coverage; the outer archive pins MPI ownership.
    if(.not.allocated(state%native_kernel%phase))return
    if(state%native_kernel%phase_start<1.or.size(state%native_kernel%phase,2)<1)return
    if(size(state%native_kernel%phase,2)>state%native_symmetry%nfull)return
    if(state%native_kernel%phase_start>state%native_symmetry%nfull-size(state%native_kernel%phase,2)+1)return
    if(.not.any(state%native_symmetry%first(:state%native_symmetry%nrep)==state%native_kernel%phase_start))return
    if(.not.any(state%native_symmetry%first(2:)== &
        state%native_kernel%phase_start+size(state%native_kernel%phase,2)))return
    if(allocated(state%native_symmetry%cached_phase))then
      if(state%native_symmetry%cached_first/=state%native_kernel%phase_start)return
      if(state%native_symmetry%cached_count/=size(state%native_kernel%phase,2))return
    endif
    ! Local representative histories use the existing bounded history payload.
  endif
  if(state%ace%metric_distributed.or.state%initial_ace%metric_distributed.or. &
     state%midpoint_ace%metric_distributed.or.state%scf_damped_ace%metric_distributed)return
  ok=.true.
 end function
 integer(int64) function element_limit(state) result(limit)
  type(s_exx_rt_state),intent(in)::state
  integer(int64)::orbitals,grid,kpoints
  orbitals=1_int64
  if(allocated(state%cached_occupation))orbitals=max(orbitals,size(state%cached_occupation,1,kind=int64))
  if(allocated(state%full_source))orbitals=max(orbitals,size(state%full_source,2,kind=int64))
  if(allocated(state%cached_source))orbitals=max(orbitals,size(state%cached_source,2,kind=int64))
  if(allocated(state%ace%factors))orbitals=max(orbitals,size(state%ace%factors,2,kind=int64))
  grid=int(state%native_kernel%ng,int64);kpoints=int(state%native_kernel%nk,int64)
  ! This is a per-array allocation sanity bound, not a bound on peak RSS.
  limit=max(4096_int64,32_int64*grid*kpoints*orbitals)
 end function
 subroutine capture(state,value,metadata)
  type(s_exx_rt_state),intent(in)::state
  type(numeric_payload),intent(out)::value
  type(kernel_metadata),optional,intent(out)::metadata
  integer::axis
  if(state%native_symmetry%nsym>0)value%symmetry=state%native_symmetry
  value%exx_freeze=state%exx_freeze
  value%exx_force_full_action=state%exx_force_full_action
  value%exx_adaptive_ready=state%exx_adaptive_ready
  value%exx_support_changed=state%exx_support_changed
  value%exx_exchange_energy=state%exx_exchange_energy
  if(allocated(state%cached_occupation))value%cached_occupation=state%cached_occupation
  if(allocated(state%cached_action))value%cached_action=state%cached_action
  value%finite_support_localized=state%finite_support_localized
  value%radius_warning_reported=state%radius_warning_reported
  value%adaptive_active=state%adaptive_active
  value%cached_adaptive_ready=state%cached_adaptive_ready
  value%scf_damped_ace=state%scf_damped_ace
  value%ace=state%ace
  value%initial_ace=state%initial_ace
  value%midpoint_ace=state%midpoint_ace
  value%scf_operator_damped=state%scf_operator_damped
  if(allocated(state%factor_history))value%factor_history=state%factor_history
  if(allocated(state%ptcn_history))value%ptcn_history=state%ptcn_history
  value%factor_initialized=state%factor_initialized
  value%factor_configured=state%factor_configured
  value%factor_experiment=state%factor_experiment
  value%factor_learned=state%factor_learned
  value%factor_prediction_installed=state%factor_prediction_installed
  value%factor_all_ready=state%factor_all_ready
  if(allocated(state%factor_occupation))value%factor_occupation=state%factor_occupation
  value%factor_step=state%factor_step
  value%factor_restart_directory=state%factor_restart_directory
  value%factor_restart_step=state%factor_restart_step
  value%ptcn_accepted_step=state%ptcn_accepted_step
  value%ptcn_attempted=state%ptcn_attempted
  value%ptcn_predicted=state%ptcn_predicted
  value%ptcn_history_dt=state%ptcn_history_dt
  if(allocated(state%full_source))value%full_source=state%full_source
  if(allocated(state%initial_source))value%initial_source=state%initial_source
  value%taylor_active=state%taylor_active
  value%taylor_midpoint=state%taylor_midpoint
  if(allocated(state%cached_source))value%cached_source=state%cached_source
  if(allocated(state%target_work))value%target_work=state%target_work
  if(allocated(state%action_work))value%action_work=state%action_work
  value%reported_team=state%reported_team
  value%kernel_pair_fft_pairs=state%native_kernel%pair_fft_pairs
  if(.not.present(metadata))return
  metadata%n=state%native_kernel%n
  metadata%mesh=state%native_kernel%mesh
  metadata%ng=state%native_kernel%ng
  metadata%nk=state%native_kernel%nk
  metadata%nq=state%native_kernel%nq
  metadata%block=state%native_kernel%block
  metadata%phase_start=state%native_kernel%phase_start
  if(allocated(state%native_kernel%order))metadata%order=state%native_kernel%order
  if(allocated(state%native_kernel%point))metadata%point=state%native_kernel%point
  if(allocated(state%native_kernel%shift))metadata%shift=state%native_kernel%shift
  if(allocated(state%native_kernel%distance_index))then
    ! The kernel initializes only each axis's active rectangle. Padding in the
    ! max-dimension allocation is undefined and must never enter an archive.
    allocate(metadata%distance_index(0:maxval(metadata%n)-1,0:maxval(metadata%n)-1, &
      0:maxval(metadata%mesh)-1,3),source=0)
    do axis=1,3
      metadata%distance_index(0:metadata%n(axis)-1,0:metadata%n(axis)-1,0:metadata%mesh(axis)-1,axis)= &
        state%native_kernel%distance_index(0:metadata%n(axis)-1,0:metadata%n(axis)-1, &
          0:metadata%mesh(axis)-1,axis)
    enddo
  endif
  if(allocated(state%native_kernel%kernel))metadata%kernel=state%native_kernel%kernel
  if(allocated(state%native_kernel%phase))metadata%phase=state%native_kernel%phase
 end subroutine
 logical function same_metadata(a,b,ignore_phase) result(ok)
  type(kernel_metadata),intent(in)::a,b
  logical,optional,intent(in)::ignore_phase
  integer::axis
  ok=.false.
  if(any(a%n/=b%n))return
  if(any(a%mesh/=b%mesh))return
  if(a%ng/=b%ng)return
  if(a%nk/=b%nk)return
  if(a%nq/=b%nq)return
  if(a%block/=b%block)return
  if(allocated(a%order).neqv.allocated(b%order))return
  if(allocated(a%order))then
    if(any(shape(a%order)/=shape(b%order)))return
    if(any(lbound(a%order)/=lbound(b%order)))return
    if(any(a%order/=b%order))return
  endif
  if(allocated(a%point).neqv.allocated(b%point))return
  if(allocated(a%point))then
    if(any(shape(a%point)/=shape(b%point)))return
    if(any(lbound(a%point)/=lbound(b%point)))return
    if(any(a%point/=b%point))return
  endif
  if(allocated(a%shift).neqv.allocated(b%shift))return
  if(allocated(a%shift))then
    if(any(shape(a%shift)/=shape(b%shift)))return
    if(any(lbound(a%shift)/=lbound(b%shift)))return
    if(any(a%shift/=b%shift))return
  endif
  if(allocated(a%distance_index).neqv.allocated(b%distance_index))return
  if(allocated(a%distance_index))then
    if(any(shape(a%distance_index)/=shape(b%distance_index)))return
    if(any(lbound(a%distance_index)/=lbound(b%distance_index)))return
    ! Older same-binary archives can contain arbitrary unused padding too.
    do axis=1,3
      if(any(a%distance_index(0:a%n(axis)-1,0:a%n(axis)-1,0:a%mesh(axis)-1,axis)/= &
             b%distance_index(0:b%n(axis)-1,0:b%n(axis)-1,0:b%mesh(axis)-1,axis)))return
    enddo
  endif
  if(allocated(a%kernel).neqv.allocated(b%kernel))return
  if(allocated(a%kernel))then
    if(any(shape(a%kernel)/=shape(b%kernel)))return
    if(any(lbound(a%kernel)/=lbound(b%kernel)))return
    if(any(a%kernel/=b%kernel))return
  endif
  if(present(ignore_phase))then
    if(ignore_phase)then
      ok=.true.
      return
    endif
  endif
  if(a%phase_start/=b%phase_start)return
  if(allocated(a%phase).neqv.allocated(b%phase))return
  if(allocated(a%phase))then
    if(any(shape(a%phase)/=shape(b%phase)))return
    if(any(lbound(a%phase)/=lbound(b%phase)))return
    if(any(a%phase/=b%phase))return
  endif
  ok=.true.
 end function
 logical function valid_payload(value) result(ok)
  type(numeric_payload),intent(in)::value
  integer::i
  ok=.false.
  if(value%ace%metric_distributed.or.value%initial_ace%metric_distributed.or. &
    value%midpoint_ace%metric_distributed.or.value%scf_damped_ace%metric_distributed)return
  if(allocated(value%symmetry))then
    if(.not.valid_symmetry(value%symmetry))return
  endif
  if(.not.ieee_is_finite(value%exx_exchange_energy).or..not.ieee_is_finite(value%ptcn_history_dt))return
  if(value%factor_step<0.or.value%ptcn_accepted_step<0.or.value%ptcn_history_dt<0d0)return
  if(allocated(value%factor_history))then
    do i=lbound(value%factor_history,1),ubound(value%factor_history,1)
      if(.not.valid_history(value%factor_history(i)))return
    enddo
  endif
  if(allocated(value%ptcn_history))then
    do i=lbound(value%ptcn_history,1),ubound(value%ptcn_history,1)
      if(.not.valid_history(value%ptcn_history(i)))return
    enddo
  endif
  ok=.true.
 end function
 logical function valid_history(value) result(ok)
  type(s_factor_history),intent(in)::value
  integer::i,j
  ok=value%interval>=1.and.value%n_teach>=0.and.value%count>=0.and.value%teachers>=0
  do j=lbound(value%g,2),ubound(value%g,2)
    do i=lbound(value%g,1),ubound(value%g,1)
      if(.not.ieee_is_finite(value%g(i,j)))ok=.false.
    enddo
  enddo
  do i=lbound(value%b,1),ubound(value%b,1)
    if(.not.ieee_is_finite(value%b(i)))ok=.false.
  enddo
  do i=lbound(value%coeff,1),ubound(value%coeff,1)
    if(.not.ieee_is_finite(value%coeff(i)))ok=.false.
  enddo
 end function
 subroutine io_numeric(unit,reading,value,limit,status)
  integer,intent(in)::unit
  logical,intent(in)::reading
  type(numeric_payload),intent(inout)::value
  integer(int64),intent(in)::limit
  integer,intent(inout)::status
  integer::lo(4),hi(4),i1,k,allocation_status
  integer(int64)::elements,extent
  logical::present_array
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%exx_freeze
  else
    write(unit,iostat=status)value%exx_freeze
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%exx_force_full_action
  else
    write(unit,iostat=status)value%exx_force_full_action
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%exx_adaptive_ready
  else
    write(unit,iostat=status)value%exx_adaptive_ready
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%exx_support_changed
  else
    write(unit,iostat=status)value%exx_support_changed
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%exx_exchange_energy
  else
    write(unit,iostat=status)value%exx_exchange_energy
  endif
  if(status/=0)return
  present_array=allocated(value%cached_occupation)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%cached_occupation))deallocate(value%cached_occupation)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:2),hi(1:2)
      if(status/=0)return
      elements=1_int64
      do k=1,2
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%cached_occupation(lo(1):hi(1),lo(2):hi(2)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:2)=lbound(value%cached_occupation);hi(1:2)=ubound(value%cached_occupation)
      write(unit,iostat=status)lo(1:2),hi(1:2)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%cached_occupation
    else
      write(unit,iostat=status)value%cached_occupation
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%cached_action)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%cached_action))deallocate(value%cached_action)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
      elements=1_int64
      do k=1,3
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%cached_action(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:3)=lbound(value%cached_action);hi(1:3)=ubound(value%cached_action)
      write(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%cached_action
    else
      write(unit,iostat=status)value%cached_action
    endif
    if(status/=0)return
  endif
  if(reading)then
    read(unit,iostat=status)value%finite_support_localized
  else
    write(unit,iostat=status)value%finite_support_localized
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%radius_warning_reported
  else
    write(unit,iostat=status)value%radius_warning_reported
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%adaptive_active
  else
    write(unit,iostat=status)value%adaptive_active
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%cached_adaptive_ready
  else
    write(unit,iostat=status)value%cached_adaptive_ready
  endif
  if(status/=0)return
  call io_ace(unit,reading,value%scf_damped_ace,limit,status)
  if(status/=0)return
  call io_ace(unit,reading,value%ace,limit,status)
  if(status/=0)return
  call io_ace(unit,reading,value%initial_ace,limit,status)
  if(status/=0)return
  call io_ace(unit,reading,value%midpoint_ace,limit,status)
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%scf_operator_damped
  else
    write(unit,iostat=status)value%scf_operator_damped
  endif
  if(status/=0)return
  present_array=allocated(value%factor_history)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%factor_history))deallocate(value%factor_history)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
      elements=1_int64
      do k=1,1
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%factor_history(lo(1):hi(1)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:1)=lbound(value%factor_history);hi(1:1)=ubound(value%factor_history)
      write(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
    endif
    do i1=lbound(value%factor_history,1),ubound(value%factor_history,1)
      call io_history(unit,reading,value%factor_history(i1),limit,status)
      if(status/=0)return
    enddo
  endif
  present_array=allocated(value%ptcn_history)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%ptcn_history))deallocate(value%ptcn_history)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
      elements=1_int64
      do k=1,1
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%ptcn_history(lo(1):hi(1)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:1)=lbound(value%ptcn_history);hi(1:1)=ubound(value%ptcn_history)
      write(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
    endif
    do i1=lbound(value%ptcn_history,1),ubound(value%ptcn_history,1)
      call io_history(unit,reading,value%ptcn_history(i1),limit,status)
      if(status/=0)return
    enddo
  endif
  if(reading)then
    read(unit,iostat=status)value%factor_initialized
  else
    write(unit,iostat=status)value%factor_initialized
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%factor_configured
  else
    write(unit,iostat=status)value%factor_configured
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%factor_experiment
  else
    write(unit,iostat=status)value%factor_experiment
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%factor_learned
  else
    write(unit,iostat=status)value%factor_learned
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%factor_prediction_installed
  else
    write(unit,iostat=status)value%factor_prediction_installed
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%factor_all_ready
  else
    write(unit,iostat=status)value%factor_all_ready
  endif
  if(status/=0)return
  present_array=allocated(value%factor_occupation)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%factor_occupation))deallocate(value%factor_occupation)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
      elements=1_int64
      do k=1,3
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%factor_occupation(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:3)=lbound(value%factor_occupation);hi(1:3)=ubound(value%factor_occupation)
      write(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%factor_occupation
    else
      write(unit,iostat=status)value%factor_occupation
    endif
    if(status/=0)return
  endif
  if(reading)then
    read(unit,iostat=status)value%factor_step
  else
    write(unit,iostat=status)value%factor_step
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%factor_restart_directory
  else
    write(unit,iostat=status)value%factor_restart_directory
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%factor_restart_step
  else
    write(unit,iostat=status)value%factor_restart_step
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%ptcn_accepted_step
  else
    write(unit,iostat=status)value%ptcn_accepted_step
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%ptcn_attempted
  else
    write(unit,iostat=status)value%ptcn_attempted
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%ptcn_predicted
  else
    write(unit,iostat=status)value%ptcn_predicted
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%ptcn_history_dt
  else
    write(unit,iostat=status)value%ptcn_history_dt
  endif
  if(status/=0)return
  present_array=allocated(value%full_source)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%full_source))deallocate(value%full_source)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
      elements=1_int64
      do k=1,3
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%full_source(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:3)=lbound(value%full_source);hi(1:3)=ubound(value%full_source)
      write(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%full_source
    else
      write(unit,iostat=status)value%full_source
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%initial_source)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%initial_source))deallocate(value%initial_source)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
      elements=1_int64
      do k=1,3
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%initial_source(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:3)=lbound(value%initial_source);hi(1:3)=ubound(value%initial_source)
      write(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%initial_source
    else
      write(unit,iostat=status)value%initial_source
    endif
    if(status/=0)return
  endif
  if(reading)then
    read(unit,iostat=status)value%taylor_active
  else
    write(unit,iostat=status)value%taylor_active
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%taylor_midpoint
  else
    write(unit,iostat=status)value%taylor_midpoint
  endif
  if(status/=0)return
  present_array=allocated(value%cached_source)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%cached_source))deallocate(value%cached_source)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
      elements=1_int64
      do k=1,3
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%cached_source(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:3)=lbound(value%cached_source);hi(1:3)=ubound(value%cached_source)
      write(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%cached_source
    else
      write(unit,iostat=status)value%cached_source
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%target_work)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%target_work))deallocate(value%target_work)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
      elements=1_int64
      do k=1,3
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%target_work(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:3)=lbound(value%target_work);hi(1:3)=ubound(value%target_work)
      write(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%target_work
    else
      write(unit,iostat=status)value%target_work
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%action_work)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%action_work))deallocate(value%action_work)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
      elements=1_int64
      do k=1,3
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%action_work(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:3)=lbound(value%action_work);hi(1:3)=ubound(value%action_work)
      write(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%action_work
    else
      write(unit,iostat=status)value%action_work
    endif
    if(status/=0)return
  endif
  if(reading)then
    read(unit,iostat=status)value%reported_team
  else
    write(unit,iostat=status)value%reported_team
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%kernel_pair_fft_pairs
  else
    write(unit,iostat=status)value%kernel_pair_fft_pairs
  endif
  if(status/=0)return
 end subroutine
 subroutine io_metadata(unit,reading,value,limit,status)
  integer,intent(in)::unit
  logical,intent(in)::reading
  type(kernel_metadata),intent(inout)::value
  integer(int64),intent(in)::limit
  integer,intent(inout)::status
  integer::lo(4),hi(4),i1,k,allocation_status
  integer(int64)::elements,extent
  logical::present_array
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%n
  else
    write(unit,iostat=status)value%n
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%mesh
  else
    write(unit,iostat=status)value%mesh
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%ng
  else
    write(unit,iostat=status)value%ng
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%nk
  else
    write(unit,iostat=status)value%nk
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%nq
  else
    write(unit,iostat=status)value%nq
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%block
  else
    write(unit,iostat=status)value%block
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%phase_start
  else
    write(unit,iostat=status)value%phase_start
  endif
  if(status/=0)return
  present_array=allocated(value%order)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%order))deallocate(value%order)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
      elements=1_int64
      do k=1,1
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%order(lo(1):hi(1)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:1)=lbound(value%order);hi(1:1)=ubound(value%order)
      write(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%order
    else
      write(unit,iostat=status)value%order
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%point)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%point))deallocate(value%point)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:2),hi(1:2)
      if(status/=0)return
      elements=1_int64
      do k=1,2
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%point(lo(1):hi(1),lo(2):hi(2)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:2)=lbound(value%point);hi(1:2)=ubound(value%point)
      write(unit,iostat=status)lo(1:2),hi(1:2)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%point
    else
      write(unit,iostat=status)value%point
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%shift)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%shift))deallocate(value%shift)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:2),hi(1:2)
      if(status/=0)return
      elements=1_int64
      do k=1,2
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%shift(lo(1):hi(1),lo(2):hi(2)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:2)=lbound(value%shift);hi(1:2)=ubound(value%shift)
      write(unit,iostat=status)lo(1:2),hi(1:2)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%shift
    else
      write(unit,iostat=status)value%shift
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%distance_index)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%distance_index))deallocate(value%distance_index)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:4),hi(1:4)
      if(status/=0)return
      elements=1_int64
      do k=1,4
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%distance_index(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3),lo(4):hi(4)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:4)=lbound(value%distance_index);hi(1:4)=ubound(value%distance_index)
      write(unit,iostat=status)lo(1:4),hi(1:4)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%distance_index
    else
      write(unit,iostat=status)value%distance_index
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%kernel)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%kernel))deallocate(value%kernel)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
      elements=1_int64
      do k=1,3
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%kernel(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:3)=lbound(value%kernel);hi(1:3)=ubound(value%kernel)
      write(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%kernel
    else
      write(unit,iostat=status)value%kernel
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%phase)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%phase))deallocate(value%phase)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:2),hi(1:2)
      if(status/=0)return
      elements=1_int64
      do k=1,2
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%phase(lo(1):hi(1),lo(2):hi(2)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:2)=lbound(value%phase);hi(1:2)=ubound(value%phase)
      write(unit,iostat=status)lo(1:2),hi(1:2)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%phase
    else
      write(unit,iostat=status)value%phase
    endif
    if(status/=0)return
  endif
 end subroutine
 subroutine io_ace(unit,reading,value,limit,status)
  integer,intent(in)::unit
  logical,intent(in)::reading
  type(s_exx_ace),intent(inout)::value
  integer(int64),intent(in)::limit
  integer,intent(inout)::status
  integer::lo(4),hi(4),i1,k,allocation_status
  integer(int64)::elements,extent
  logical::present_array
  if(status/=0)return
  present_array=allocated(value%factors)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%factors))deallocate(value%factors)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
      elements=1_int64
      do k=1,3
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%factors(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:3)=lbound(value%factors);hi(1:3)=ubound(value%factors)
      write(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%factors
    else
      write(unit,iostat=status)value%factors
    endif
    if(status/=0)return
  endif
  if(reading)then
    read(unit,iostat=status)value%dv
  else
    write(unit,iostat=status)value%dv
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%condition
  else
    write(unit,iostat=status)value%condition
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%packed
  else
    write(unit,iostat=status)value%packed
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%metric_distributed
  else
    write(unit,iostat=status)value%metric_distributed
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%metric_order
  else
    write(unit,iostat=status)value%metric_order
  endif
  if(status/=0)return
  present_array=allocated(value%metric_rows)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%metric_rows))deallocate(value%metric_rows)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
      elements=1_int64
      do k=1,1
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%metric_rows(lo(1):hi(1)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:1)=lbound(value%metric_rows);hi(1:1)=ubound(value%metric_rows)
      write(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%metric_rows
    else
      write(unit,iostat=status)value%metric_rows
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%metric_cols)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%metric_cols))deallocate(value%metric_cols)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
      elements=1_int64
      do k=1,1
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%metric_cols(lo(1):hi(1)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:1)=lbound(value%metric_cols);hi(1:1)=ubound(value%metric_cols)
      write(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%metric_cols
    else
      write(unit,iostat=status)value%metric_cols
    endif
    if(status/=0)return
  endif
  if(reading)then
    read(unit,iostat=status)value%grid_rows
  else
    write(unit,iostat=status)value%grid_rows
  endif
  if(status/=0)return
  present_array=allocated(value%offset)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%offset))deallocate(value%offset)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
      elements=1_int64
      do k=1,1
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%offset(lo(1):hi(1)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:1)=lbound(value%offset);hi(1:1)=ubound(value%offset)
      write(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%offset
    else
      write(unit,iostat=status)value%offset
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%row)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%row))deallocate(value%row)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
      elements=1_int64
      do k=1,1
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%row(lo(1):hi(1)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:1)=lbound(value%row);hi(1:1)=ubound(value%row)
      write(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%row
    else
      write(unit,iostat=status)value%row
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%values)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%values))deallocate(value%values)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
      elements=1_int64
      do k=1,1
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%values(lo(1):hi(1)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:1)=lbound(value%values);hi(1:1)=ubound(value%values)
      write(unit,iostat=status)lo(1:1),hi(1:1)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%values
    else
      write(unit,iostat=status)value%values
    endif
    if(status/=0)return
  endif
  present_array=allocated(value%metric_factor)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%metric_factor))deallocate(value%metric_factor)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:2),hi(1:2)
      if(status/=0)return
      elements=1_int64
      do k=1,2
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%metric_factor(lo(1):hi(1),lo(2):hi(2)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:2)=lbound(value%metric_factor);hi(1:2)=ubound(value%metric_factor)
      write(unit,iostat=status)lo(1:2),hi(1:2)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%metric_factor
    else
      write(unit,iostat=status)value%metric_factor
    endif
    if(status/=0)return
  endif
 end subroutine
 subroutine io_history(unit,reading,value,limit,status)
  integer,intent(in)::unit
  logical,intent(in)::reading
  type(s_factor_history),intent(inout)::value
  integer(int64),intent(in)::limit
  integer,intent(inout)::status
  integer::lo(4),hi(4),i1,k,allocation_status
  integer(int64)::elements,extent
  logical::present_array
  if(status/=0)return
  present_array=allocated(value%x)
  if(reading)then
    read(unit,iostat=status)present_array
  else
    write(unit,iostat=status)present_array
  endif
  if(status/=0)return
  if(reading)then
    if(allocated(value%x))deallocate(value%x)
  endif
  if(present_array)then
    if(reading)then
      read(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
      elements=1_int64
      do k=1,3
        extent=int(hi(k),int64)-int(lo(k),int64)+1_int64
        if(extent<0_int64.or.extent>limit)then
          status=1;return
        endif
        if(extent>0_int64)then
          if(elements>limit/extent)then
            status=1;return
          endif
        endif
        elements=elements*extent
      enddo
      allocate(value%x(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3)),stat=allocation_status)
      if(allocation_status/=0)then
        status=1;return
      endif
    else
      lo(1:3)=lbound(value%x);hi(1:3)=ubound(value%x)
      write(unit,iostat=status)lo(1:3),hi(1:3)
      if(status/=0)return
    endif
    if(reading)then
      read(unit,iostat=status)value%x
    else
      write(unit,iostat=status)value%x
    endif
    if(status/=0)return
  endif
  if(reading)then
    read(unit,iostat=status)value%interval
  else
    write(unit,iostat=status)value%interval
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%n_teach
  else
    write(unit,iostat=status)value%n_teach
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%g
  else
    write(unit,iostat=status)value%g
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%b
  else
    write(unit,iostat=status)value%b
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%coeff
  else
    write(unit,iostat=status)value%coeff
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%count
  else
    write(unit,iostat=status)value%count
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%last
  else
    write(unit,iostat=status)value%last
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%teachers
  else
    write(unit,iostat=status)value%teachers
  endif
  if(status/=0)return
  if(reading)then
    read(unit,iostat=status)value%ready
  else
    write(unit,iostat=status)value%ready
  endif
  if(status/=0)return
 end subroutine

subroutine hse_merge_o_payload(target,source,first,source_first,source_count,target_first,target_count,status,packed_shape)
 type(numeric_payload),intent(inout)::target
 type(numeric_payload),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(inout)::status
 integer(8),optional,intent(in)::packed_shape(3)
 type(numeric_payload)::candidate
 if(status/=0)return
 if(allocated(source%symmetry).or.allocated(source%ptcn_history).or.source%ptcn_attempted)then
  status=11;return
 endif
 if(.not.valid_payload(source))then
  status=11
  return
 endif
 if(.not.hse_replicated_finite(source))then
  status=11
  return
 endif
 if(first)then
  candidate=source
 else
  if(.not.hse_replicated_equal(target,source))then
   status=11
   return
  endif
  candidate=target
 endif
 if(status/=0)return
 call hse_merge_o_array(candidate%cached_action,source%cached_action,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_o_array(candidate%full_source,source%full_source,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_o_array(candidate%initial_source,source%initial_source,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_o_array(candidate%cached_source,source%cached_source,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_o_array(candidate%target_work,source%target_work,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_o_array(candidate%action_work,source%action_work,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_o_ace(candidate%scf_damped_ace,source%scf_damped_ace,first,source_first,source_count, &
                      target_first,target_count,status,packed_shape)
 call hse_merge_o_ace(candidate%ace,source%ace,first,source_first,source_count, &
                      target_first,target_count,status,packed_shape)
 call hse_merge_o_ace(candidate%initial_ace,source%initial_ace,first,source_first,source_count, &
                      target_first,target_count,status,packed_shape)
 call hse_merge_o_ace(candidate%midpoint_ace,source%midpoint_ace,first,source_first,source_count, &
                      target_first,target_count,status,packed_shape)
 call hse_merge_o_history(candidate%factor_history,source%factor_history,first,source_first,source_count, &
                          target_first,target_count,status)
 if(status/=0)return
 ! Rank-local diagnostics are upper bounds after repartition, never physics.
 candidate%kernel_pair_fft_pairs=max(candidate%kernel_pair_fft_pairs,source%kernel_pair_fft_pairs)
 candidate%reported_team=candidate%reported_team.or.source%reported_team
 candidate%radius_warning_reported=candidate%radius_warning_reported.or.source%radius_warning_reported
 target=candidate
end subroutine

subroutine hse_merge_k_payload(target,source,first,source_first,source_count,target_first,target_count,status)
 type(numeric_payload),intent(inout)::target
 type(numeric_payload),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(inout)::status
 type(numeric_payload)::candidate
 if(status/=0)return
 if(.not.valid_payload(source))then
  status=11
  return
 endif
 if(.not.hse_replicated_finite(source))then
  status=11
  return
 endif
 if(first)then
  candidate=source
 else
  if(.not.hse_replicated_equal(target,source))then
   status=11
   return
  endif
  candidate=target
 endif
 if(allocated(source%symmetry))then
  call hse_merge_star_cache(candidate%symmetry,source%symmetry,first,source_first,source_count, &
                            target_first,target_count,status)
 endif
 if(status/=0)return
 call hse_merge_k_array(candidate%cached_action,source%cached_action,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_k_array(candidate%full_source,source%full_source,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_k_array(candidate%initial_source,source%initial_source,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_k_array(candidate%cached_source,source%cached_source,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_k_array(candidate%target_work,source%target_work,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_k_array(candidate%action_work,source%action_work,first,source_first,source_count, &
                        target_first,target_count,status)
 call hse_merge_k_ace(candidate%scf_damped_ace,source%scf_damped_ace,first,source_first,source_count, &
                      target_first,target_count,status)
 call hse_merge_k_ace(candidate%ace,source%ace,first,source_first,source_count, &
                      target_first,target_count,status)
 call hse_merge_k_ace(candidate%initial_ace,source%initial_ace,first,source_first,source_count, &
                      target_first,target_count,status)
 call hse_merge_k_ace(candidate%midpoint_ace,source%midpoint_ace,first,source_first,source_count, &
                      target_first,target_count,status)
 call hse_merge_k_history(candidate%factor_history,source%factor_history,first,source_first,source_count, &
                          target_first,target_count,status)
 call hse_merge_k_history(candidate%ptcn_history,source%ptcn_history,first,source_first,source_count, &
                          target_first,target_count,status)
 if(status/=0)return
 ! Rank-local diagnostics are upper bounds after repartition, never physics.
 candidate%kernel_pair_fft_pairs=max(candidate%kernel_pair_fft_pairs,source%kernel_pair_fft_pairs)
 candidate%reported_team=candidate%reported_team.or.source%reported_team
 candidate%radius_warning_reported=candidate%radius_warning_reported.or.source%radius_warning_reported
 target=candidate
end subroutine

logical function hse_replicated_equal(a,b) result(ok)
 type(numeric_payload),intent(in)::a,b
 ok=.false.
 if(allocated(a%symmetry).neqv.allocated(b%symmetry))return
 if(allocated(a%symmetry))then
  if(.not.hse_same_star_map(a%symmetry,b%symmetry))return
 endif
 if(a%exx_freeze.neqv.b%exx_freeze)return
 if(a%exx_force_full_action.neqv.b%exx_force_full_action)return
 if(a%exx_adaptive_ready.neqv.b%exx_adaptive_ready)return
 if(a%exx_support_changed.neqv.b%exx_support_changed)return
 if(a%finite_support_localized.neqv.b%finite_support_localized)return
 if(a%adaptive_active.neqv.b%adaptive_active)return
 if(a%cached_adaptive_ready.neqv.b%cached_adaptive_ready)return
 if(a%scf_operator_damped.neqv.b%scf_operator_damped)return
 if(a%factor_initialized.neqv.b%factor_initialized)return
 if(a%factor_configured.neqv.b%factor_configured)return
 if(a%factor_experiment.neqv.b%factor_experiment)return
 if(a%factor_learned.neqv.b%factor_learned)return
 if(a%factor_prediction_installed.neqv.b%factor_prediction_installed)return
 if(a%factor_all_ready.neqv.b%factor_all_ready)return
 if(a%ptcn_attempted.neqv.b%ptcn_attempted)return
 if(a%ptcn_predicted.neqv.b%ptcn_predicted)return
 if(a%taylor_active.neqv.b%taylor_active)return
 if(a%taylor_midpoint.neqv.b%taylor_midpoint)return
 if(a%exx_exchange_energy/=b%exx_exchange_energy)return
 if(a%factor_step/=b%factor_step)return
 if(a%factor_restart_directory/=b%factor_restart_directory)return
 if(a%factor_restart_step/=b%factor_restart_step)return
 if(a%ptcn_accepted_step/=b%ptcn_accepted_step)return
 if(a%ptcn_history_dt/=b%ptcn_history_dt)return
 if(allocated(a%cached_occupation).neqv.allocated(b%cached_occupation))return
 if(allocated(a%cached_occupation))then
  if(any(lbound(a%cached_occupation)/=lbound(b%cached_occupation)).or. &
    & any(shape(a%cached_occupation)/=shape(b%cached_occupation)))return
  if(any(a%cached_occupation/=b%cached_occupation))return
 endif
 if(allocated(a%factor_occupation).neqv.allocated(b%factor_occupation))return
 if(allocated(a%factor_occupation))then
  if(any(lbound(a%factor_occupation)/=lbound(b%factor_occupation)).or. &
    & any(shape(a%factor_occupation)/=shape(b%factor_occupation)))return
  if(any(a%factor_occupation/=b%factor_occupation))return
 endif
 ok=.true.
end function

logical function hse_replicated_finite(a) result(ok)
 type(numeric_payload),intent(in)::a
 integer::i,j,k
 ok=.false.
 if(a%kernel_pair_fft_pairs<0_int64)return
 if(allocated(a%cached_occupation))then
  do j=lbound(a%cached_occupation,2),ubound(a%cached_occupation,2)
  do i=lbound(a%cached_occupation,1),ubound(a%cached_occupation,1)
   if(.not.ieee_is_finite(a%cached_occupation(i,j)))return
  enddo
  enddo
 endif
 if(allocated(a%factor_occupation))then
  do k=lbound(a%factor_occupation,3),ubound(a%factor_occupation,3)
  do j=lbound(a%factor_occupation,2),ubound(a%factor_occupation,2)
  do i=lbound(a%factor_occupation,1),ubound(a%factor_occupation,1)
   if(.not.ieee_is_finite(a%factor_occupation(i,j,k)))return
  enddo
  enddo
  enddo
 endif
 ok=.true.
end function

logical function hse_same_star_map(a,b) result(ok)
 type(s_exx_symmetry_map),intent(in)::a,b
 ok=.false.
 if(.not.valid_symmetry(a).or..not.valid_symmetry(b))return
 if(a%nfull/=b%nfull.or.a%nrep/=b%nrep.or.a%nsym/=b%nsym.or.a%max_little/=b%max_little)return
 if(any(a%n/=b%n).or.any(a%h/=b%h).or.any(a%cell/=b%cell).or.any(a%inverse_cell/=b%inverse_cell))return
 if(any(a%cart_rotation/=b%cart_rotation).or.any(a%full_k/=b%full_k).or.any(a%rep_k/=b%rep_k))return
 if(any(a%rotation/=b%rotation).or.any(a%translation/=b%translation))return
 if(any(a%first/=b%first).or.any(a%owner/=b%owner).or.any(a%operations/=b%operations))return
 if(any(a%multiplicity/=b%multiplicity).or.any(a%grid/=b%grid))return
 ok=.true.
end function

subroutine hse_merge_star_cache(target,source,first,source_first,source_count,target_first,target_count,status)
 type(s_exx_symmetry_map),intent(inout)::target
 type(s_exx_symmetry_map),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(inout)::status
 integer::a,b,slo,shi,tlo,thi,i,j,si,ti,total,istat
 if(status/=0)return
 ! Validate representative intervals before indexing the full-star offsets.
 call hse_k_overlap(source_first,source_count,target_first,target_count,a,b,status)
 if(status/=0)return
 if(source_first-1+source_count>source%nrep.or.target_first-1+target_count>source%nrep)then
  status=11;return
 endif
 if(.not.hse_same_star_map(target,source))then
  status=11;return
 endif
 slo=source%first(source_first);shi=source%first(source_first+source_count)-1
 tlo=source%first(target_first);thi=source%first(target_first+target_count)-1
 if(.not.first)then
  if(allocated(target%cached_phase).neqv.allocated(source%cached_phase))then
   status=11;return
  endif
 endif
 if(allocated(source%cached_phase))then
  if(source%cached_first/=slo.or.source%cached_count/=shi-slo+1)then
   status=11;return
  endif
 endif
 if(first)then
  if(allocated(target%cached_phase))deallocate(target%cached_phase)
  if(allocated(target%phase_offset))deallocate(target%phase_offset)
  target%cached_first=1;target%cached_count=0
  if(allocated(source%cached_phase))then
   total=0
   do i=tlo,thi
    if(source%multiplicity(i)>huge(total)-total)then
     status=11;return
    endif
    total=total+source%multiplicity(i)
   enddo
   allocate(target%phase_offset(thi-tlo+2), &
            target%cached_phase(size(source%grid,1),total),stat=istat)
   if(istat/=0)then
    status=4;return
   endif
   target%phase_offset(1)=0
   do i=tlo,thi
    j=i-tlo+1
    target%phase_offset(j+1)=target%phase_offset(j)+source%multiplicity(i)
   enddo
   target%cached_first=tlo;target%cached_count=thi-tlo+1
   target%cached_phase=(0d0,0d0)
  endif
 endif
 if(.not.allocated(source%cached_phase))return
 if(target%cached_first/=tlo.or.target%cached_count/=thi-tlo+1)then
  status=11;return
 endif
 do i=max(slo,tlo),min(shi,thi)
  si=source%phase_offset(i-slo+1);ti=target%phase_offset(i-tlo+1)
  j=source%multiplicity(i)
  target%cached_phase(:,ti+1:ti+j)=source%cached_phase(:,si+1:si+j)
 enddo
end subroutine

subroutine hse_merge_packed_columns(target,source,first,source_first,source_count,target_first,target_count,status)
 type(s_exx_ace),intent(inout)::target
 type(s_exx_ace),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(inout)::status
 type(s_exx_ace)::candidate
 integer,allocatable::offset(:),row(:)
 complex(8),allocatable::values(:)
 integer::n,j,g,col,a,b,nnz,p,istat,total
 logical::from_source
 if(status/=0)return
 status=11
 if(.not.hse_valid_packed_ace(source))return
 n=size(source%metric_factor,1)
 ! Zero-column ranks are valid and must still join collective ACE applications.
 if(source_count<0.or.target_count<0.or.source_first<1.or.target_first<1)return
 if(source_count>n.or.target_count>n)return
 if(source_first-1>n-source_count.or.target_first-1>n-target_count)return
 if(size(source%offset)-1/=source_count)return
 if(first)then
  ! Do not temporarily duplicate a whole donor's sparse orbital columns.
  candidate%dv=source%dv
  candidate%condition=source%condition
  candidate%packed=.true.
  candidate%grid_rows=source%grid_rows
  candidate%metric_factor=source%metric_factor
  allocate(candidate%offset(target_count+1),candidate%row(0),candidate%values(0),stat=istat)
  if(istat/=0)then
   status=4;return
  endif
  candidate%offset=1
 else
  if(.not.hse_valid_packed_ace(target))return
  if(size(target%offset)-1/=target_count)return
  if(target%dv/=source%dv.or.target%grid_rows/=source%grid_rows)return
  if(any(shape(target%metric_factor)/=shape(source%metric_factor)))return
  if(any(target%metric_factor/=source%metric_factor))return
  candidate=target
 endif
 allocate(offset(target_count+1),stat=istat)
 if(istat/=0)then
  status=4;return
 endif
 total=0;offset(1)=1
 do j=1,target_count
  g=target_first-1+j
  from_source=g>=source_first.and.g-source_first<source_count
  if(from_source)then
   col=g-source_first+1
   nnz=source%offset(col+1)-source%offset(col)
  else
   nnz=candidate%offset(j+1)-candidate%offset(j)
  endif
  if(nnz>huge(total)-1-total)return
  total=total+nnz;offset(j+1)=total+1
 enddo
 allocate(row(total),values(total),stat=istat)
 if(istat/=0)then
  status=4;return
 endif
 do j=1,target_count
  g=target_first-1+j;p=offset(j);nnz=offset(j+1)-p
  if(nnz==0)cycle
  from_source=g>=source_first.and.g-source_first<source_count
  if(from_source)then
   col=g-source_first+1;a=source%offset(col);b=source%offset(col+1)-1
   row(p:p+nnz-1)=source%row(a:b);values(p:p+nnz-1)=source%values(a:b)
  else
   a=candidate%offset(j);b=candidate%offset(j+1)-1
   row(p:p+nnz-1)=candidate%row(a:b);values(p:p+nnz-1)=candidate%values(a:b)
  endif
 enddo
 call move_alloc(offset,candidate%offset)
 call move_alloc(row,candidate%row)
 call move_alloc(values,candidate%values)
 candidate%condition=max(candidate%condition,source%condition)
 ! All checks and allocations completed without touching the accepted target.
 target=candidate
 status=0
end subroutine

logical function hse_valid_packed_ace(value) result(ok)
 type(s_exx_ace),intent(in)::value
 integer::i,j,n
 ok=.false.
 if(.not.value%packed.or.value%metric_distributed)return
 if(value%metric_comm/=0.or.value%metric_order/=0)return
 if(allocated(value%metric_rows).or.allocated(value%metric_cols).or.allocated(value%factors))return
 if(.not.allocated(value%offset).or..not.allocated(value%row))return
 if(.not.allocated(value%values).or..not.allocated(value%metric_factor))return
 if(any(lbound(value%offset)/=1).or.any(lbound(value%row)/=1))return
 if(any(lbound(value%values)/=1).or.any(lbound(value%metric_factor)/=1))return
 if(size(value%offset)<1.or.value%grid_rows<1)return
 if(size(value%values,kind=8)>=int(huge(0),8))return
 if(size(value%row)/=size(value%values))return
 n=size(value%metric_factor,1)
 if(n<1.or.n>=huge(0).or.size(value%metric_factor,2)/=n)return
 if(size(value%offset,kind=8)>int(n,8)+1_8)return
 if(value%offset(1)/=1.or.value%offset(size(value%offset))/=size(value%values)+1)return
 do i=1,size(value%offset)-1
  if(value%offset(i+1)<value%offset(i))return
 enddo
 if(.not.ieee_is_finite(value%dv).or..not.ieee_is_finite(value%condition))return
 if(value%dv<=0d0.or.value%condition<0d0)return
 do i=1,size(value%values)
  if(value%row(i)<1.or.value%row(i)>value%grid_rows)return
  if(.not.ieee_is_finite(real(value%values(i),8)))return
  if(.not.ieee_is_finite(aimag(value%values(i))))return
 enddo
 do j=1,n
 do i=1,n
  if(.not.ieee_is_finite(real(value%metric_factor(i,j),8)))return
  if(.not.ieee_is_finite(aimag(value%metric_factor(i,j))))return
 enddo
 enddo
 ok=.true.
end function

subroutine hse_merge_r_array(target,source,first,lo,hi,tl,th,status,source_columns,target_columns)
 complex(8),allocatable,intent(inout)::target(:,:,:)
 complex(8),allocatable,intent(in)::source(:,:,:)
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3),tl(3),th(3)
 integer,intent(inout)::status
 integer,optional,intent(in)::source_columns(2),target_columns(2)
 complex(8),allocatable::candidate(:,:,:)
 integer::a(3),b(3),x,y,z,old,new,istat,sf,tf,nc,ca,cb
 integer(int64)::rows,old_rows
 if(status/=0)return
 if(any(lo>hi).or.any(tl>th))then
  status=11;return
 endif
 old_rows=product(int(hi-lo+1,int64));rows=product(int(th-tl+1,int64))
 if(min(rows,old_rows)<1.or.max(rows,old_rows)>huge(0))then
  status=11;return
 endif
 if(.not.first)then
  if(allocated(source).neqv.allocated(target))then
   status=11;return
  endif
 endif
 if(.not.allocated(source))then
  if(first.and.allocated(target))deallocate(target)
  return
 endif
 if(any(lbound(source)/=1).or.size(source,1,kind=int64)/=old_rows.or..not.hse_transfer_finite3(source))then
  status=11;return
 endif
 sf=1;tf=1;nc=size(source,2);ca=1;cb=nc
 if(present(source_columns).neqv.present(target_columns))then
  status=11;return
 endif
 if(present(source_columns).and.present(target_columns))then
  sf=source_columns(1);tf=target_columns(1)
  nc=target_columns(2)-tf+1
  call hse_k_overlap(sf,source_columns(2)-sf+1,tf,nc,ca,cb,status)
  if(status/=0)return
  if(size(source,2)/=source_columns(2)-sf+1)then
   status=11;return
  endif
 endif
 if(first)then
  allocate(candidate(int(rows),nc,size(source,3)),stat=istat)
  if(istat/=0)then
   status=4;return
  endif
  candidate=0
 else
  if(any(shape(target)/=[int(rows),nc,size(source,3)]))then
   status=11;return
  endif
  candidate=target
 endif
 a=max(lo,tl);b=min(hi,th)
 do z=a(3),b(3);do y=a(2),b(2);do x=a(1),b(1)
  old=1+x-lo(1)+(hi(1)-lo(1)+1)*(y-lo(2)+(hi(2)-lo(2)+1)*(z-lo(3)))
  new=1+x-tl(1)+(th(1)-tl(1)+1)*(y-tl(2)+(th(2)-tl(2)+1)*(z-tl(3)))
  if(ca<=cb)candidate(new,ca-tf+1:cb-tf+1,:)=source(old,ca-sf+1:cb-sf+1,:)
 enddo;enddo;enddo
 call move_alloc(candidate,target)
end subroutine

subroutine hse_merge_r_payload(target,source,first,lo,hi,tl,th,status,source_columns,target_columns)
 type(numeric_payload),intent(inout)::target
 type(numeric_payload),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3),tl(3),th(3)
 integer,intent(inout)::status
 integer,optional,intent(in)::source_columns(2),target_columns(2)
 type(numeric_payload)::candidate
 if(status/=0)return
 if(allocated(source%symmetry).or.allocated(source%ptcn_history).or.source%ptcn_attempted)then
  status=11;return
 endif
 if(.not.valid_payload(source))then
  status=11
  return
 endif
 if(.not.hse_replicated_finite(source))then
  status=11
  return
 endif
 if(first)then
  candidate=source
 else
  if(.not.hse_replicated_equal(target,source))then
   status=11
   return
  endif
  candidate=target
 endif
 if(status/=0)return
 call hse_merge_r_array(candidate%cached_action,source%cached_action,first,lo,hi, &
                        tl,th,status,source_columns,target_columns)
 call hse_merge_r_array(candidate%full_source,source%full_source,first,lo,hi, &
                        tl,th,status,source_columns,target_columns)
 call hse_merge_r_array(candidate%initial_source,source%initial_source,first,lo,hi, &
                        tl,th,status,source_columns,target_columns)
 call hse_merge_r_array(candidate%cached_source,source%cached_source,first,lo,hi, &
                        tl,th,status,source_columns,target_columns)
 call hse_merge_r_array(candidate%target_work,source%target_work,first,lo,hi, &
                        tl,th,status,source_columns,target_columns)
 call hse_merge_r_array(candidate%action_work,source%action_work,first,lo,hi, &
                        tl,th,status,source_columns,target_columns)
 call hse_merge_r_ace(candidate%scf_damped_ace,source%scf_damped_ace,first,lo,hi, &
                      tl,th,status,source_columns,target_columns)
 call hse_merge_r_ace(candidate%ace,source%ace,first,lo,hi, &
                      tl,th,status,source_columns,target_columns)
 call hse_merge_r_ace(candidate%initial_ace,source%initial_ace,first,lo,hi, &
                      tl,th,status,source_columns,target_columns)
 call hse_merge_r_ace(candidate%midpoint_ace,source%midpoint_ace,first,lo,hi, &
                      tl,th,status,source_columns,target_columns)
 call hse_merge_r_history(candidate%factor_history,source%factor_history,first,lo,hi, &
                          tl,th,status,source_columns,target_columns)
 if(status/=0)return
 ! Rank-local diagnostics are upper bounds after repartition, never physics.
 candidate%kernel_pair_fft_pairs=max(candidate%kernel_pair_fft_pairs,source%kernel_pair_fft_pairs)
 candidate%reported_team=candidate%reported_team.or.source%reported_team
 candidate%radius_warning_reported=candidate%radius_warning_reported.or.source%radius_warning_reported
 target=candidate
end subroutine


subroutine hse_merge_r_history(target,source,first,lo,hi,tl,th,status,source_columns,target_columns)
 type(s_factor_history),allocatable,intent(inout)::target(:)
 type(s_factor_history),allocatable,intent(in)::source(:)
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3),tl(3),th(3)
 integer,intent(inout)::status
 integer,optional,intent(in)::source_columns(2),target_columns(2)
 type(s_factor_history),allocatable::candidate(:)
 integer::k
 if(status/=0)return
 if(.not.first)then
  if(allocated(target).neqv.allocated(source))then
   status=11;return
  endif
 endif
 if(.not.allocated(source))then
  if(first.and.allocated(target))deallocate(target)
  return
 endif
 if(.not.first)then
  if(any(lbound(target)/=lbound(source)).or.any(shape(target)/=shape(source)))then
   status=11;return
  endif
 endif
 do k=lbound(source,1),ubound(source,1)
  if(.not.valid_history(source(k)))then
   status=11;return
  endif
  if(.not.first)then
   if(source(k)%interval/=target(k)%interval.or.source(k)%n_teach/=target(k)%n_teach.or. &
      source(k)%count/=target(k)%count.or.source(k)%last/=target(k)%last.or. &
      source(k)%teachers/=target(k)%teachers.or.(source(k)%ready.neqv.target(k)%ready))then
    status=11;return
   endif
   if(any(source(k)%g/=target(k)%g).or.any(source(k)%b/=target(k)%b).or. &
      any(source(k)%coeff/=target(k)%coeff))then
    status=11;return
   endif
  endif
 enddo
 if(first)then
  candidate=source
 else
  candidate=target
 endif
 do k=lbound(source,1),ubound(source,1)
  call hse_merge_r_array(candidate(k)%x,source(k)%x,first,lo,hi,tl,th,status,source_columns,target_columns)
  if(status/=0)return
 enddo
 call move_alloc(candidate,target)
end subroutine


subroutine hse_merge_r_ace(target,source,first,lo,hi,tl,th,status,source_columns,target_columns)
 type(s_exx_ace),intent(inout)::target
 type(s_exx_ace),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3),tl(3),th(3)
 integer,intent(inout)::status
 integer,optional,intent(in)::source_columns(2),target_columns(2)
 type(s_exx_ace)::candidate
 if(status/=0)return
 ! This entry transfers dense factors only. Never discard packed/distributed data.
 if(.not.hse_dense_ace(source))then
  status=11
  return
 endif
 if(.not.first)then
  if(.not.hse_dense_ace(target))then
   status=11
   return
  endif
  if(target%dv/=source%dv)then
   status=11
   return
  endif
  candidate=target
 else
  candidate%dv=source%dv
 endif
 call hse_merge_r_array(candidate%factors,source%factors,first,lo,hi, &
                       tl,th,status,source_columns,target_columns)
 if(status/=0)return
 ! condition is a maximum over k points, not an additive physical quantity.
 if(first)then
  candidate%condition=source%condition
 else
  candidate%condition=max(candidate%condition,source%condition)
 endif
 target=candidate
end subroutine

! BEGIN HSE K TRANSFER

subroutine hse_merge_o_array(target,source,first,source_first,source_count,target_first,target_count,status)
 complex(8),allocatable,intent(inout)::target(:,:,:)
 complex(8),allocatable,intent(in)::source(:,:,:)
 logical,intent(in)::first
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(inout)::status
 integer::a,b,lo(3),hi(3),target_lo(3),target_hi(3),istat
 call hse_k_overlap(source_first,source_count,target_first,target_count,a,b,status)
 if(status/=0)return
 if(allocated(source))then
  lo=lbound(source)
  hi=ubound(source)
  if(lo(2)/=1.or.hi(2)/=source_count.or.hi(1)<lo(1).or.hi(3)<lo(3))then
   status=11
   return
  endif
  if(.not.hse_transfer_finite3(source))then
   status=11
   return
  endif
 endif
 if(.not.first)then
  if(allocated(target).neqv.allocated(source))then
   status=11
   return
  endif
  if(allocated(source))then
   target_lo=lbound(target)
   target_hi=ubound(target)
   if(any(target_lo/=[lo(1),1,lo(3)]).or.any(target_hi/=[hi(1),target_count,hi(3)]))then
    status=11
    return
   endif
  endif
 endif
 if(first)then
  if(allocated(target))deallocate(target)
  if(allocated(source))then
   allocate(target(lo(1):hi(1),1:target_count,lo(3):hi(3)),stat=istat)
   if(istat/=0)then
    status=4
    return
   endif
   target=(0d0,0d0)
  endif
 endif
 if(.not.allocated(source).or.a>b)return
 target(:,a-target_first+1:b-target_first+1,:)=source(:,a-source_first+1:b-source_first+1,:)
end subroutine

subroutine hse_merge_o_history(target,source,first,source_first,source_count,target_first,target_count,status)
 type(s_factor_history),allocatable,intent(inout)::target(:)
 type(s_factor_history),allocatable,intent(in)::source(:)
 logical,intent(in)::first
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(inout)::status
 type(s_factor_history),allocatable::candidate(:)
 integer::k
 if(status/=0)return
 if(.not.first)then
  if(allocated(target).neqv.allocated(source))then
   status=11;return
  endif
 endif
 if(.not.allocated(source))then
  if(first.and.allocated(target))deallocate(target)
  return
 endif
 if(.not.first)then
  if(any(lbound(target)/=lbound(source)).or.any(shape(target)/=shape(source)))then
   status=11;return
  endif
 endif
 do k=lbound(source,1),ubound(source,1)
  if(.not.valid_history(source(k)))then
   status=11;return
  endif
  if(.not.first)then
   if(source(k)%interval/=target(k)%interval.or.source(k)%n_teach/=target(k)%n_teach.or. &
      source(k)%count/=target(k)%count.or.source(k)%last/=target(k)%last.or. &
      source(k)%teachers/=target(k)%teachers.or.(source(k)%ready.neqv.target(k)%ready))then
    status=11;return
   endif
   if(any(source(k)%g/=target(k)%g).or.any(source(k)%b/=target(k)%b).or. &
      any(source(k)%coeff/=target(k)%coeff))then
    status=11;return
   endif
  endif
 enddo
 if(first)then
  candidate=source
 else
  candidate=target
 endif
 do k=lbound(source,1),ubound(source,1)
  call hse_merge_o_array(candidate(k)%x,source(k)%x,first,source_first,source_count,target_first,target_count,status)
  if(status/=0)return
 enddo
 call move_alloc(candidate,target)
end subroutine

subroutine hse_merge_o_ace(target,source,first,source_first,source_count,target_first,target_count,status,packed_shape)
 type(s_exx_ace),intent(inout)::target
 type(s_exx_ace),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(inout)::status
 integer(8),optional,intent(in)::packed_shape(3)
 type(s_exx_ace)::candidate
 if(status/=0)return
 ! Only the orbital reader supplies the checked grid size, orbital order and k count.
 ! Packed action accepts one k point and a replicated metric in this file format.
 if(source%packed)then
  status=11
  if(.not.present(packed_shape))return
  if(.not.allocated(source%metric_factor))return
  if(any(packed_shape/=[int(source%grid_rows,8),size(source%metric_factor,1,kind=8),1_8]))return
  status=0
  call hse_merge_packed_columns(target,source,first,source_first,source_count,target_first,target_count,status)
  return
 endif
 if(.not.hse_dense_ace(source))then
  status=11
  return
 endif
 if(.not.first)then
  if(.not.hse_dense_ace(target))then
   status=11
   return
  endif
  if(target%dv/=source%dv)then
   status=11
   return
  endif
  candidate=target
 else
  candidate%dv=source%dv
 endif
 call hse_merge_o_array(candidate%factors,source%factors,first,source_first,source_count, &
                       target_first,target_count,status)
 if(status/=0)return
 ! condition is a maximum over k points, not an additive physical quantity.
 if(first)then
  candidate%condition=source%condition
 else
  candidate%condition=max(candidate%condition,source%condition)
 endif
 target=candidate
end subroutine

! Value-only building blocks for a detached repartition candidate. Donor coverage
! and complete payload compatibility must be checked by the enclosing reader.
subroutine hse_k_overlap(source_first,source_count,target_first,target_count,a,b,status)
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(out)::a,b
 integer,intent(inout)::status
 a=1
 b=0
 if(status/=0)return
 if(min(source_first,source_count,target_first,target_count)<1)then
  status=11
  return
 endif
 if(source_first>huge(source_first)-source_count+1.or. &
    target_first>huge(target_first)-target_count+1)then
  status=11
  return
 endif
 a=max(source_first,target_first)
 b=min(source_first-1+source_count,target_first-1+target_count)
end subroutine

logical function hse_transfer_finite3(value) result(ok)
 complex(8),intent(in)::value(:,:,:)
 integer::i,j,k
 ok=.false.
 do k=1,size(value,3)
 do j=1,size(value,2)
 do i=1,size(value,1)
  if(.not.ieee_is_finite(real(value(i,j,k),8)))return
  if(.not.ieee_is_finite(aimag(value(i,j,k))))return
 enddo
 enddo
 enddo
 ok=.true.
end function

subroutine hse_merge_k_ace(target,source,first,source_first,source_count,target_first,target_count,status)
 type(s_exx_ace),intent(inout)::target
 type(s_exx_ace),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(inout)::status
 type(s_exx_ace)::candidate
 if(status/=0)return
 ! This entry transfers dense factors only. Never discard packed/distributed data.
 if(.not.hse_dense_ace(source))then
  status=11
  return
 endif
 if(.not.first)then
  if(.not.hse_dense_ace(target))then
   status=11
   return
  endif
  if(target%dv/=source%dv)then
   status=11
   return
  endif
  candidate=target
 else
  candidate%dv=source%dv
 endif
 call hse_merge_k_array(candidate%factors,source%factors,first,source_first,source_count, &
                       target_first,target_count,status)
 if(status/=0)return
 ! condition is a maximum over k points, not an additive physical quantity.
 if(first)then
  candidate%condition=source%condition
 else
  candidate%condition=max(candidate%condition,source%condition)
 endif
 target=candidate
end subroutine

logical function hse_dense_ace(value) result(ok)
 type(s_exx_ace),intent(in)::value
 ok=.false.
 if(value%packed.or.value%metric_distributed)return
 if(allocated(value%metric_rows).or.allocated(value%metric_cols))return
 if(allocated(value%offset).or.allocated(value%row))return
 if(allocated(value%values).or.allocated(value%metric_factor))return
 if(value%metric_comm/=0.or.value%metric_order/=0.or.value%grid_rows/=0)return
 if(.not.ieee_is_finite(value%dv))return
 if(.not.ieee_is_finite(value%condition))return
 if(value%dv<0d0.or.value%condition<0d0)return
 if(allocated(value%factors))then
  if(value%dv<=0d0)return
 endif
 ok=.true.
end function

subroutine hse_merge_k_array(target,source,first,source_first,source_count,target_first,target_count,status)
 complex(8),allocatable,intent(inout)::target(:,:,:)
 complex(8),allocatable,intent(in)::source(:,:,:)
 logical,intent(in)::first
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(inout)::status
 integer::a,b,lo(3),hi(3),target_lo(3),target_hi(3),istat
 call hse_k_overlap(source_first,source_count,target_first,target_count,a,b,status)
 if(status/=0)return
 if(allocated(source))then
  lo=lbound(source)
  hi=ubound(source)
  if(lo(3)/=1.or.hi(3)/=source_count.or.any(hi(:2)<lo(:2)))then
   status=11
   return
  endif
  if(.not.hse_transfer_finite3(source))then
   status=11
   return
  endif
 endif
 if(.not.first)then
  if(allocated(target).neqv.allocated(source))then
   status=11
   return
  endif
  if(allocated(source))then
   target_lo=lbound(target)
   target_hi=ubound(target)
   if(any(target_lo/=[lo(:2),1]).or.any(target_hi/=[hi(:2),target_count]))then
    status=11
    return
   endif
  endif
 endif
 if(first)then
  if(allocated(target))deallocate(target)
  if(allocated(source))then
   allocate(target(lo(1):hi(1),lo(2):hi(2),1:target_count),stat=istat)
   if(istat/=0)then
    status=4
    return
   endif
   target=(0d0,0d0)
  endif
 endif
 if(.not.allocated(source).or.a>b)return
 target(:,:,a-target_first+1:b-target_first+1)=source(:,:,a-source_first+1:b-source_first+1)
end subroutine

subroutine hse_merge_k_history(target,source,first,source_first,source_count,target_first,target_count,status)
 type(s_factor_history),allocatable,intent(inout)::target(:)
 type(s_factor_history),allocatable,intent(in)::source(:)
 logical,intent(in)::first
 integer,intent(in)::source_first,source_count,target_first,target_count
 integer,intent(inout)::status
 integer::a,b,i,istat
 call hse_k_overlap(source_first,source_count,target_first,target_count,a,b,status)
 if(status/=0)return
 if(allocated(source))then
  if(lbound(source,1)/=1.or.ubound(source,1)/=source_count)then
   status=11
   return
  endif
  do i=1,source_count
   if(.not.valid_history(source(i)))then
    status=11
    return
   endif
   if(allocated(source(i)%x))then
    if(.not.hse_transfer_finite3(source(i)%x))then
     status=11
     return
    endif
   endif
  enddo
 endif
 if(.not.first)then
  if(allocated(target).neqv.allocated(source))then
   status=11
   return
  endif
  if(allocated(source))then
   if(lbound(target,1)/=1.or.ubound(target,1)/=target_count)then
    status=11
    return
   endif
  endif
 endif
 if(first)then
  if(allocated(target))deallocate(target)
  if(allocated(source))then
   allocate(target(target_count),stat=istat)
   if(istat/=0)then
    status=4
    return
   endif
  endif
 endif
 if(.not.allocated(source).or.a>b)return
 do i=a,b
  target(i-target_first+1)=source(i-source_first+1)
 enddo
end subroutine

! Validate fixed kernel values and the owned intersection without copying FFT
! metadata or requiring the donor's phase allocation to match the new rank.
logical function hse_partition_metadata_matches(saved,fresh,donor_k) result(ok)
 type(kernel_metadata),intent(in)::saved,fresh
 integer,intent(in)::donor_k(2)
 integer::a,b,i,j,saved_count,fresh_count
 ok=.false.
 if(.not.same_metadata(saved,fresh,ignore_phase=.true.))return
 if(donor_k(1)<1.or.donor_k(2)<donor_k(1).or.donor_k(2)>saved%nk)return
 if(saved%phase_start/=donor_k(1))return
 if(.not.allocated(saved%phase).or..not.allocated(fresh%phase))return
 saved_count=donor_k(2)-donor_k(1)+1
 fresh_count=size(fresh%phase,2)
 if(any(lbound(saved%phase)/=1).or.any(shape(saved%phase)/=[saved%ng,saved_count]))return
 if(any(lbound(fresh%phase)/=1).or.size(fresh%phase,1)/=fresh%ng)return
 if(fresh%phase_start<1.or.fresh%phase_start>fresh%nk.or.fresh_count<1)return
 if(fresh_count>fresh%nk-fresh%phase_start+1)return
 do j=1,saved_count
 do i=1,saved%ng
  if(.not.ieee_is_finite(real(saved%phase(i,j),8)))return
  if(.not.ieee_is_finite(aimag(saved%phase(i,j))))return
 enddo
 enddo
 do j=1,fresh_count
 do i=1,fresh%ng
  if(.not.ieee_is_finite(real(fresh%phase(i,j),8)))return
  if(.not.ieee_is_finite(aimag(fresh%phase(i,j))))return
 enddo
 enddo
 a=max(saved%phase_start,fresh%phase_start)
 b=min(donor_k(2),fresh%phase_start-1+fresh_count)
 if(a<=b)then
  if(any(saved%phase(:,a-saved%phase_start+1:b-saved%phase_start+1)/= &
         fresh%phase(:,a-fresh%phase_start+1:b-fresh%phase_start+1)))return
 endif
 ok=.true.
end function

end module hse_checkpoint

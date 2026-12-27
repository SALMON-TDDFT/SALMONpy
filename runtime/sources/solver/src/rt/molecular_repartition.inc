! Direct molecular repartition. Data movement only; no Hamiltonian or elapsed step.
subroutine isolated_repartition(status)
 use salmonpy_grid_field,only:grid_validate
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 integer,intent(out)::status
 type(isolated_savepoint),allocatable::donor
 integer::u,ios,cs,j,old(6),saved_layout(7),header(8),i,k,lo(3),hi(3),a(3),b(3),ot(4),dst(4),c(4)
 integer::reference_step,grid_status,frame,extra
 real(8)::saved_dt,cell(3,3)
 character(32)::magic,expected_magic
 character(80)::filename
 logical::first,scalar_first,scalar_owner
 logical,allocatable::covered(:,:,:,:),waves(:,:,:,:,:)
 status=0
 expected_magic='SALMONPY_ISOLATED_MPI_V2'
#ifdef USE_HSE
 if(is_b3lyp(xc))expected_magic='SALMONPY_ISOLATED_HYBRID_MPI1'
#endif
 open(newunit=u,file=resolve_path('isolated-repartition.dat'),status='old',action='read',iostat=ios)
 if(ios==0)then
  read(u,*,iostat=ios)old
  close(u,iostat=cs)
  if(cs/=0)ios=cs
 endif
 if(ios/=0)status=4
 if(status==0)then
  if(any(old<1).or.old(2)/=1.or.product(real(old(2:),8))/=real(old(1),8))status=11
 endif
 if(system%xc_payload%use_tau_operator.or.allocated(rt%tpsi0%zwf).or.allocated(rt%tpsi0%rwf))status=15
 call comm_get_max(status,nproc_group_global)
 if(status/=0)return
 dst=[info%io_s,info%io_e,info%ik_s,info%ik_e]
 allocate(covered(mg%is(1):mg%ie(1),mg%is(2):mg%ie(2),mg%is(3):mg%ie(3),1), &
  waves(mg%is(1):mg%ie(1),mg%is(2):mg%ie(2),mg%is(3):mg%ie(3),dst(1):dst(2),dst(3):dst(4)),stat=ios)
 if(ios/=0)status=4
 call comm_get_max(status,nproc_group_global)
 if(status/=0)return
 covered=.false.;waves=.false.;first=.true.;scalar_first=.true.;reference_step=-1
 worker_checkpoint_limit=max(64_8*int(system%ngrid,8),64_8*(int(nt,8)+1_8))
 if(allocated(rt%near_grid_values)) &
  worker_checkpoint_limit=max(worker_checkpoint_limit,size(rt%near_grid_values,kind=8))
 do j=0,old(1)-1
  allocate(donor,stat=ios)
  if(ios/=0)then
   status=4;exit
  endif
  donor%rt%max_steps=rt%max_steps;donor%rt%time_step=rt%time_step
  donor%rt%recover_errors=rt%recover_errors
  donor%rt%factor_endpoint_before_output=rt%factor_endpoint_before_output
  write(filename,'(a,i8.8,a)')'isolated-state-',j,'.bin'
  open(newunit=u,file=resolve_path(trim(filename)),status='old',access='stream',form='unformatted',action='read',iostat=ios)
  if(ios==0)then
   read(u,iostat=ios)magic,header,saved_dt,cell,saved_layout
   if(ios==0)then
    if(magic/=expected_magic.or.any(header/=[1,nt,system%nspin,system%no,system%nk,lg%num]))ios=1
    if(saved_dt/=dt.or.any(cell/=system%primitive_a).or.any(saved_layout/=[old(1),j,old(2:)]))ios=1
   endif
   if(ios/=0)write(*,*)'Molecular repartition: incompatible checkpoint header',j,ios
   if(ios==0)then
    call isolated_payload_io(u,.true.,donor,ios)
    if(ios/=0)write(*,*)'Molecular repartition: payload read failed',j,ios
   endif
   if(ios==0)then
    read(u,iostat=ios)magic
    if(magic/='SALMONPY_ISOLATED_COMPLETE_V8')ios=1
    if(ios==0)then
     read(u,iostat=ios)extra
     if(is_iostat_end(ios))then
      ios=0
     else
      ios=1
     endif
    endif
    if(ios/=0)write(*,*)'Molecular repartition: incomplete checkpoint',j,ios
   endif
   close(u,iostat=cs)
   if(cs/=0)ios=cs
  endif
  if(ios/=0)then
   status=4;exit
  endif
  if(.not.ieee_is_finite(donor%cval))status=11
  do k=1,4
  do i=1,3
   if(.not.ieee_is_finite(donor%fields(i,k)))status=11
  enddo
  enddo
  if(allocated(donor%rt%near_grid_values))then
   do frame=lbound(donor%rt%near_grid_values,6),ubound(donor%rt%near_grid_values,6)
    call grid_validate(donor%rt%near_grid_counts,donor%rt%near_grid_origins, &
     donor%rt%near_grid_spacing,donor%rt%near_grid_values(:,:,:,:,:,frame),grid_status)
    if(grid_status/=0)status=11
   enddo
  endif
  if(status/=0)exit
  if(first)then
   reference_step=donor%step
   worker_saved%rt=donor%rt
   ! Retain new topology's static multipole/FFT layouts and dead Poisson scratch.
   worker_saved%poisson=poisson;worker_saved%poisson%iterVh=donor%poisson%iterVh
   worker_saved%energy=donor%energy;worker_saved%fields=donor%fields
   worker_saved%Vbox=donor%Vbox
   worker_saved%cval=donor%cval;worker_saved%step=donor%step
   worker_saved%xc=donor%xc
   if(allocated(worker_saved%rt%near_projectors))deallocate(worker_saved%rt%near_projectors)
   if(allocated(worker_saved%rt%near_Ac%v))deallocate(worker_saved%rt%near_Ac%v)
   if(allocated(worker_saved%rt%near_div%f))deallocate(worker_saved%rt%near_div%f)
  endif
  if(donor%step/=reference_step.or.reference_step<0.or.reference_step>nt)then
   status=11;exit
  endif
  if(.not.allocated(donor%rho%f).or..not.allocated(donor%spsi_in%zwf))then
   status=15;exit
  endif
  lo=lbound(donor%rho%f);hi=ubound(donor%rho%f)
  if(any(lo<lg%is).or.any(hi>lg%ie).or.any(lo>hi))then
   status=11;exit
  endif
  ot=[lbound(donor%spsi_in%zwf,5),ubound(donor%spsi_in%zwf,5), &
      lbound(donor%spsi_in%zwf,6),ubound(donor%spsi_in%zwf,6)]
  a=max(lo,mg%is);b=min(hi,mg%ie)
  c=[max(ot(1),dst(1)),min(ot(2),dst(2)),max(ot(3),dst(3)),min(ot(4),dst(4))]
  if(all(a<=b).and.c(1)<=c(2).and.c(3)<=c(4))then
   if(any(waves(a(1):b(1),a(2):b(2),a(3):b(3),c(1):c(2),c(3):c(4))))then
    status=11;exit
   endif
   waves(a(1):b(1),a(2):b(2),a(3):b(3),c(1):c(2),c(3):c(4))=.true.
  endif
#ifdef USE_HSE
  if(is_b3lyp(xc))call isolated_exchange_merge(worker_saved%exchange,donor%exchange,first,lo,hi,ot,dst,status)
#endif
  call checkpoint_merge_orbital(worker_saved%spsi_in,donor%spsi_in,first,lo,hi,mg,lg%num,status,dst)
  call checkpoint_merge_orbital(worker_saved%spsi_out,donor%spsi_out,first,lo,hi,mg,lg%num,status,dst)
  call checkpoint_merge_orbital(worker_saved%tpsi,donor%tpsi,first,lo,hi,mg,lg%num,status,dst)
  scalar_owner=ot(1)==1.and.ot(3)==1
  if(scalar_owner)then
   if(all(a<=b))then
    if(any(covered(a(1):b(1),a(2):b(2),a(3):b(3),1)))then
     status=11;exit
    endif
    covered(a(1):b(1),a(2):b(2),a(3):b(3),1)=.true.
   endif
   call checkpoint_merge_scalar(worker_saved%rho,donor%rho,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar(worker_saved%rho_jm,donor%rho_jm,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar(worker_saved%Vh,donor%Vh,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar(worker_saved%Vh_stock1,donor%Vh_stock1,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar(worker_saved%Vh_stock2,donor%Vh_stock2,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar(worker_saved%Vpsl,donor%Vpsl,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar(worker_saved%rt%vonf,donor%rt%vonf,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar_channels(worker_saved%rho_s,donor%rho_s,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar_channels(worker_saved%V_local,donor%V_local,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar_channels(worker_saved%Vxc,donor%Vxc,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar_channels(worker_saved%rt%vloc_t,donor%rt%vloc_t,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar_channels(worker_saved%rt%vloc_new,donor%rt%vloc_new,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar_channels(worker_saved%rt%rho0_s,donor%rt%rho0_s,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar_channels(worker_saved%rt%vloc0,donor%rt%vloc0,scalar_first,lo,hi,mg,status)
   call checkpoint_merge_scalar_history(worker_saved%rt%vloc_old,donor%rt%vloc_old,scalar_first,lo,hi,mg,status)
   if(allocated(donor%rt%j_e%v))status=15
   scalar_first=.false.
  endif
  if(status/=0)exit
  first=.false.;deallocate(donor)
 enddo
 if(status==0)then
  if(.not.all(covered).or..not.all(waves).or.scalar_first)status=11
 endif
 call comm_get_max(status,nproc_group_global)
 if(status/=0)return
 ! Projector/vector-potential values are derived from the saved field without propagation.
 ! Their layout-specific values are rebuilt on publish, not copied from another rank.
end subroutine

#include "checkpoint_tile_transfer.inc"

#ifdef USE_HSE
subroutine isolated_exchange_merge(target,source,first,lo,hi,old_tile,new_tile,status)
 type(s_exx_rt_state),intent(inout)::target,source
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3),old_tile(4),new_tile(4)
 integer,intent(inout)::status
 real(8),allocatable::coefficient(:,:,:)
 if(status/=0)return
 ! B3LYP's current public propagator uses dense ordinary ACE. Other exchange
 ! representations must not be silently interpreted as dense column tiles.
 if(source%ace%packed.or.source%ace%metric_distributed.or.source%taylor_active.or. &
    allocated(source%factor_history).or.allocated(source%ptcn_history))then
  status=15;return
 endif
 if(any(source%isolated_grid/=hi-lo+1))then
  status=11;return
 endif
 if(first)then
  ! The analytic Coulomb coefficients and live FFT map use the new grid layout.
  ! Keep them from fresh initialization, while copying saved numerical flags.
  call move_alloc(target%isolated_coefficient,coefficient)
  call rt_values_copy(source,target,.false.)
  call move_alloc(coefficient,target%isolated_coefficient)
  target%isolated_grid=mg%num
 else
  if(source%exx_exchange_energy/=target%exx_exchange_energy)then
   status=11;return
  endif
 endif
 call isolated_ace_merge(target%ace,source%ace,first,lo,hi,old_tile,new_tile,status)
 call isolated_ace_merge(target%initial_ace,source%initial_ace,first,lo,hi,old_tile,new_tile,status)
 call isolated_ace_merge(target%midpoint_ace,source%midpoint_ace,first,lo,hi,old_tile,new_tile,status)
 call isolated_ace_merge(target%scf_damped_ace,source%scf_damped_ace,first,lo,hi,old_tile,new_tile,status)
 call checkpoint_merge_columns(target%cached_source,source%cached_source,first,lo,hi,mg,old_tile,new_tile,status)
 call checkpoint_merge_columns(target%cached_action,source%cached_action,first,lo,hi,mg,old_tile,new_tile,status)
 call checkpoint_merge_columns(target%target_work,source%target_work,first,lo,hi,mg,old_tile,new_tile,status)
 call checkpoint_merge_columns(target%action_work,source%action_work,first,lo,hi,mg,old_tile,new_tile,status)
 call checkpoint_merge_columns(target%full_source,source%full_source,first,lo,hi,mg,old_tile,new_tile,status)
 call checkpoint_merge_columns(target%initial_source,source%initial_source,first,lo,hi,mg,old_tile,new_tile,status)
end subroutine
subroutine isolated_ace_merge(target,source,first,lo,hi,old_tile,new_tile,status)
 use exx_ace,only:s_exx_ace
 type(s_exx_ace),intent(inout)::target
 type(s_exx_ace),intent(in)::source
 logical,intent(in)::first
 integer,intent(in)::lo(3),hi(3),old_tile(4),new_tile(4)
 integer,intent(inout)::status
 if(status/=0)return
 if(source%packed.or.source%metric_distributed)then
  status=15;return
 endif
 if(first)then
  target%dv=source%dv;target%condition=source%condition
 else
  if(target%dv/=source%dv.or.target%condition/=source%condition)then
   status=11;return
  endif
 endif
 call checkpoint_merge_columns(target%factors,source%factors,first,lo,hi,mg,old_tile,new_tile,status)
end subroutine
#endif

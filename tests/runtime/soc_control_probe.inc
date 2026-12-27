subroutine soc_control_probe(ctx,checked,inject,trace,status,occ,energies)
 use mpi,only:MPI_Barrier
 use exx_native,only:exx_pack,exx_refresh,exx_add_action,exx_taylor_stage,exx_context,exx_recovery_status
 use exx_ace,only:ace_checked_step
 use noncollinear_module
 use density_matrix,only:calc_density,calc_current
 use rt_step_recovery,only:recovery_wave,recovery_scalar
 use exx_functional,only:is_b3lyp
 use hamiltonian,only:update_vlocal
 use salmon_xc,only:salmon_xctype_tbmbj
 use nvtx_wrapper
 use ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 type(tddft_context),pointer,intent(inout)::ctx
 logical,intent(in)::checked,inject
 complex(8),intent(out)::trace(1024,18,2,10)
 integer,intent(out)::status
 real(8),optional,intent(in)::occ(18,18)
 real(8),optional,intent(out)::energies(3)
 type(checkpoint_payload)::base
 type(numeric_payload)::saved
 type(s_orbital)::spsi_in,spsi_out,tpsi
 type(s_scalar)::rho_s(2),Vxc(2),V_local(2),rho,Vh
 type(s_rt)::rt
 integer::calls,n,err
 logical::old_check,old_recover
 status=1
 if(n_hamil/=4.or.yn_predictor_corrector/='y'.or.propagator/='hse_taylor4'.or.yn_fix_func/='n')return
 n=ctx%info%numk
 if(n<1.or.n>2.or.ctx%system%no/=18.or.any(ctx%mg%num/=8))return
 if(present(occ).neqv.present(energies))return
 if(present(occ))then
  if(temperature<=0d0.or.ctx%system%nk/=18)return
  call verify_fixed()
  energies(1)=ctx%hse%exx_exchange_energy
 endif
 trace=0
 call hse_checkpoint_capture(ctx%hse,saved,err)
 if(err/=0)return
 call checkpoint_copy(ctx,base,.false.)
 old_check=ace_checked_step
 old_recover=ctx%hse%recover_errors
 ace_checked_step=checked
 ctx%hse%recover_errors=checked
 spsi_in=ctx%spsi_in
 spsi_out=spsi_in
 tpsi=spsi_in
 rho_s=ctx%rho_s
 rho=ctx%rho
 Vxc=ctx%Vxc
 V_local=ctx%V_local
 Vh=ctx%Vh
 rt=ctx%rt
 rt%recover_errors=checked
 rt%step_error=0
 rt%zc=[.125d0,.03125d0,.0078125d0,.00390625d0]
 calls=0
 call control(ctx%mg,ctx%info)
 call verify_fixed()
 if(inject)then
  if(.not.checked)then
   call MPI_Barrier(ctx%info%icomm_k,err)
   error stop 'missed fatal failure'
  endif
  if(calls/=7.or.rt%step_error/=30.or.ctx%hse%step_error/=30)error stop 'missed checked failure'
  if(.not.ctx%hse%taylor_midpoint)error stop 'premature cleanup'
  call exx_taylor_stage(2,ctx%hse)
 else
  if(calls/=8.or.rt%step_error/=0.or.ctx%hse%taylor_active)error stop 'incomplete correction'
  call exx_pack(spsi_out,ctx%mg,ctx%info,trace(:,:,:n,10))
  call calc_density(ctx%system,rho_s,spsi_out,ctx%info,ctx%mg)
 endif
 call verify_fixed()
 ctx%hse%step_error=0
 call hse_checkpoint_install(ctx%hse,saved)
 call checkpoint_copy(ctx,base,.true.)
 call verify_fixed()
 if(present(energies))then
  energies(3)=ctx%hse%exx_exchange_energy
  if(energies(1)/=energies(3))error stop 'exchange energy leak'
 endif
 ctx%hse%recover_errors=old_recover
 ace_checked_step=old_check
 status=0
contains
 subroutine verify_fixed()
  if(.not.present(occ))return
  if(.not.allocated(ctx%hse%cached_occupation))error stop 'missing thermal cache'
  if(any(shape(ctx%hse%cached_occupation)/=[18,18]))error stop 'thermal cache layout'
  if(any(ctx%system%rocc(:,:,1)/=occ).or.any(ctx%system%rocc(:,:,2)/=occ))error stop 'occupations changed'
  if(any(ctx%hse%cached_occupation/=occ))error stop 'thermal cache changed'
 end subroutine
 subroutine synthetic_operator(x,y,term)
  type(s_orbital),intent(in)::x
  type(s_orbital),intent(inout)::y
  integer,intent(in)::term
  call verify_fixed()
  calls=calls+1
  if(term/=mod(calls-1,4)+1.or.calls>8)error stop 'Taylor sequence'
  if(.not.ctx%hse%taylor_active.or.(ctx%hse%taylor_midpoint.neqv.(calls>4)))error stop 'wrong endpoint'
  if(inject.and.calls==7.and.ctx%info%id_k==7)then
   ctx%hse%ace%factors(1,1,1)=ieee_value(0d0,ieee_quiet_nan)
  endif
  y%zwf=0
  call exx_add_action(x,y,ctx%system,ctx%mg,ctx%info,ctx%hse,err)
  if(ctx%hse%step_error/=0)return
  if(err/=0)error stop 'ACE status'
  call exx_pack(y,ctx%mg,ctx%info,trace(:,:,:n,calls))
 end subroutine
 subroutine synthetic_xc()
  call verify_fixed()
  if(calls/=4)error stop 'predictor order'
  call exx_pack(spsi_out,ctx%mg,ctx%info,trace(:,:,:n,9))
  Vxc(1)%f=1.25d0
  Vxc(2)%f=-.5d0
  call rot_vxc_noncollinear(Vxc,ctx%system,ctx%mg)
  call exx_refresh(ctx%system,ctx%mg,ctx%info,spsi_out,ctx%hse,err)
  if(err/=0.or.ctx%hse%step_error/=0)error stop 'predicted ACE'
  call verify_fixed()
  if(present(energies))energies(2)=ctx%hse%exx_exchange_energy
 end subroutine
! INSERT_CONTROL
! INSERT_TAYLOR
end subroutine

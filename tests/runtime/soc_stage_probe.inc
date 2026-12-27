! Synthetic stages only. Injected into a private copy of salmonpy_tddft_context.
subroutine soc_stage_probe(ctx,checked,fatal,actions,dm,obs,status)
 use mpi,only:MPI_Barrier
 use exx_native,only:exx_pack,exx_refresh,exx_add_action,exx_taylor_stage
 use exx_ace,only:ace_checked_step,exx_ace_apply
 use noncollinear_module
 use density_matrix,only:calc_density,calc_current
 use em_field,only:calc_emfields
 use ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 type(tddft_context),pointer,intent(inout)::ctx
 logical,intent(in)::checked,fatal
 complex(8),intent(out)::actions(1024,18,2,4),dm(512,2,2,4)
 real(8),intent(out)::obs(6,4)
 integer,intent(out)::status
 type(checkpoint_payload)::baseline
 type(numeric_payload)::saved
 type(s_orbital)::wave,result,input,work
 type(s_scalar)::rho(2),v(2)
 type(s_rt)::scratch
 complex(8),allocatable::d(:,:,:,:,:),xc0(:,:,:,:,:),xc1(:,:,:,:,:)
 integer::n,err,stage,calls
 real(8)::mult,ratio
 complex(8)::packed(1024,18,2)
 logical::inject
 real(8)::j(3,2,1)
 logical::old_check
 status=1
 if(yn_predictor_corrector/='y'.or.ctx%accepted/=0.or.any(ctx%mg%num/=8))return
 n=ctx%info%numk
 if(n<1.or.n>2.or.ctx%system%no/=18)return
 actions=0
 call hse_checkpoint_capture(ctx%hse,saved,err)
 if(err/=0)return
 old_check=ace_checked_step
 ace_checked_step=checked
 ctx%hse%recover_errors=checked
 wave=ctx%spsi_in
 result=wave
 rho=ctx%rho_s
 v=ctx%Vxc
 scratch=ctx%rt
 scratch%Ac_ext=0
 scratch%Ac_tot=0
 scratch%Ac_ind=0
 call snapshot_xc_noncollinear(xc0)
 call checkpoint_copy(ctx,baseline,.false.)
 if(n_hamil/=4.or.size(scratch%zc)/=4)error stop 'Taylor order'
 scratch%recover_errors=checked
 scratch%step_error=0
 scratch%zc=[.125d0,.03125d0,.0078125d0,.00390625d0]
 work=wave
 inject=.false.
 do stage=1,4
  if(stage==2.or.stage==3)then
   ! The predictor destroys its input. Restore the accepted input before correction.
   input=ctx%spsi_in
   mult=merge(-2d0,2d0,stage==2)
   ratio=merge(1d0,.5d0*(1d0+.875d0**2),stage==2)
   calls=0
   call run_pass()
   if(calls/=4.or.scratch%step_error/=0)error stop 'Taylor pass'
   call exx_pack(wave,ctx%mg,ctx%info,packed(:,:,:n))
   call exx_pack(ctx%spsi_in,ctx%mg,ctx%info,actions(:,:,:n,stage))
   if(maxval(abs(packed(:,:,:n)-merge(.875d0,1.5d0,stage==2)*actions(:,:,:n,stage)))>1d-14)error stop 'polynomial'
   if(stage==3)call exx_taylor_stage(2,ctx%hse)
  endif
  wave%update_zwf_overlap=.true.
  if(stage==4)then
   wave=ctx%spsi_in
   if(ctx%hse%taylor_active.or.ctx%hse%taylor_midpoint.or.allocated(ctx%hse%initial_ace%factors))error stop 'stage cleanup'
   call hse_checkpoint_install(ctx%hse,saved)
   call checkpoint_copy(ctx,baseline,.true.)
  else
   call calc_density(ctx%system,rho,wave,ctx%info,ctx%mg)
   if(stage==1)then
    call exx_taylor_stage(0,ctx%hse)
   else if(stage==2)then
    v(1)%f=1.25d0
    v(2)%f=-.5d0
    call rot_vxc_noncollinear(v,ctx%system,ctx%mg)
    call snapshot_xc_noncollinear(xc1)
    call average_xc_noncollinear(xc0)
    call snapshot_xc_noncollinear(d)
    if(any(d/=.5d0*(xc0+xc1)))error stop 'XC midpoint'
    call exx_refresh(ctx%system,ctx%mg,ctx%info,wave,ctx%hse,err)
    if(err/=0.or.ctx%hse%step_error/=0)error stop 'trial exchange'
    call exx_taylor_stage(1,ctx%hse)
   endif
  endif
  call snapshot_density_noncollinear(d)
  dm(:,:,:,stage)=reshape(d,[512,2,2])
  call calc_magnetization(ctx%system,ctx%mg,ctx%info,obs(4:6,stage))
  call calc_current(ctx%system,ctx%mg,ctx%stencil,ctx%info,ctx%srg,wave,ctx%ppg,j)
  call calc_emfields(1,2,j(:,:,1),scratch)
  obs(1:3,stage)=-scratch%curr(:,1)
  result%zwf=0
  call exx_add_action(ctx%spsi_in,result,ctx%system,ctx%mg,ctx%info,ctx%hse,err)
  if(err/=0.or.ctx%hse%step_error/=0)error stop 'ACE action'
  call exx_pack(result,ctx%mg,ctx%info,actions(:,:,:n,stage))
  if(stage==3)then
   ! Inject after a successful midpoint. Only rank 7 sees an invalid second endpoint.
   call exx_taylor_stage(0,ctx%hse)
   call exx_taylor_stage(1,ctx%hse)
   inject=.true.
   input=ctx%spsi_in
   calls=0
   if(checked.or.fatal)then
    call run_pass()
    if(fatal)then
     call MPI_Barrier(ctx%info%icomm_k,err)
     error stop 'fatal injection missed'
    endif
    if(calls/=3.or.scratch%step_error/=30)error stop 'did not stop at third term'
   endif
   if(checked)then

    if(ctx%hse%step_error/=30)error stop 'missing stage 30 rejection'
    ctx%hse%step_error=0
   else
    if(ctx%info%id_k==7)ctx%hse%ace%factors(1,1,1)=ieee_value(0d0,ieee_quiet_nan)
    ! Check the local error before the production fatal branch. No failed output is consumed.
    call exx_ace_apply(ctx%hse%ace,ctx%hse%cached_source,actions(:,:,:n,4),err)
    if((err/=0).neqv.(ctx%info%id_k==7))error stop 'unexpected local ACE status'
   endif
   call exx_taylor_stage(2,ctx%hse)
  endif
 enddo
 call snapshot_xc_noncollinear(d)
 if(any(d/=xc0))error stop 'XC state leak'
 ctx%hse%recover_errors=.false.
 ace_checked_step=old_check
 status=0
contains
 subroutine run_pass()
  call taylor(ctx%mg,ctx%system,ctx%info,ctx%stencil,ctx%srg,input,wave,work,ctx%ppg,ctx%V_local,scratch)
 end subroutine
 subroutine synthetic_operator(x,y,term)
  type(s_orbital),intent(in)::x
  type(s_orbital),intent(inout)::y
  integer,intent(in)::term
  calls=calls+1
  if(term/=calls)error stop 'term order'
  if(inject.and.term==3.and.ctx%info%id_k==7)then
   ctx%hse%ace%factors(1,1,1)=ieee_value(0d0,ieee_quiet_nan)
  endif
  y%zwf=0
  call exx_add_action(x,y,ctx%system,ctx%mg,ctx%info,ctx%hse,err)
  if(ctx%hse%step_error/=0)return
  if(err/=0)error stop 'operator status'
  if(.not.inject)then
   call exx_pack(y,ctx%mg,ctx%info,packed(:,:,:n))
   if(maxval(abs(packed(:,:,:n)-ratio*mult**(term-1)*actions(:,:,:n,1)))>1d-12)error stop 'term ACE'
  endif
  y%zwf=mult*x%zwf
 end subroutine
! INSERT_TAYLOR
end subroutine

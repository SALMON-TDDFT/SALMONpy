! Test-only module procedure for the 512-row, 2-orbital, 8-k-point receiver.
! Caller owns buffers. Status 0 is required before any result can be used.
subroutine rt_observe_dense_ace(ctx,staged,steps,factors,history,scalars,counts,stats,status)
 use iso_fortran_env, only: int32, int64
 use exx_ace, only: s_exx_ace
 use exx_factor_history, only: s_factor_history
 type(tddft_context),intent(in)::ctx
 logical,intent(in)::staged
 integer(int32),intent(out)::steps(2),counts(6,8)
 integer(int64),intent(out)::factors(2,512,2,8),history(2,512,2,3,8),scalars(2),stats(8,8)
 integer,intent(out)::status

 status=1
 if(ctx%checkpoint_failed.or.allocated(ctx%step_saved))return
 if(any(ctx%lg%num/=[8,8,8]).or.any(ctx%mg%is/=1).or.any(ctx%mg%ie/=ctx%lg%num))return
 if(any([ctx%info%isize_r,ctx%info%isize_o,ctx%info%isize_k]/=1))return
 if(any([ctx%info%io_s,ctx%info%io_e,ctx%info%ik_s,ctx%info%ik_e]/=[1,2,1,8]))return
 if(ctx%system%no/=2.or.ctx%system%nk/=8)return
 if(staged)then
  if(.not.allocated(ctx%pending).or..not.allocated(ctx%pending_hse))return
  steps=[ctx%pending%accepted,ctx%pending_hse%factor_step]
  call capture(ctx%pending_hse%ace,ctx%pending_hse%factor_history)
 else
  if(allocated(ctx%pending).or.allocated(ctx%pending_hse))return
  steps=[ctx%accepted,ctx%hse%factor_step]
  call capture(ctx%hse%ace,ctx%hse%factor_history)
 endif
contains
 subroutine capture(ace,h)
  type(s_exx_ace),intent(in)::ace
  type(s_factor_history),allocatable,intent(in)::h(:)
  integer::i,j,k,l
  status=2
  if(ace%packed.or.ace%metric_distributed)return
  if(.not.allocated(ace%factors).or..not.allocated(h))return
  if(any(lbound(ace%factors)/=1).or.any(shape(ace%factors)/=[512,2,8]))return
  if(lbound(h,1)/=1.or.size(h)/=8)return
  if(storage_size(ace%factors)/=128.or.storage_size(ace%dv)/=64)return
  do k=1,8
   if(.not.allocated(h(k)%x))return
   if(any(lbound(h(k)%x)/=1).or.any(shape(h(k)%x)/=[512,2,3]))return
  enddo
  ! Preserve both component bit patterns, including signed zeros.
  scalars=transfer([ace%dv,ace%condition],0_int64,2)
  do k=1,8
   counts(:,k)=[h(k)%interval,h(k)%n_teach,h(k)%count,h(k)%last,h(k)%teachers,merge(1,0,h(k)%ready)]
   stats(:,k)=transfer([h(k)%g,h(k)%b,h(k)%coeff],0_int64,8)
   do j=1,2
    do i=1,512
     factors(:,i,j,k)=transfer(ace%factors(i,j,k),0_int64,2)
     do l=1,3
      history(:,i,j,l,k)=transfer(h(k)%x(i,j,l),0_int64,2)
     enddo
    enddo
   enddo
  enddo
  status=0
 end subroutine
end subroutine

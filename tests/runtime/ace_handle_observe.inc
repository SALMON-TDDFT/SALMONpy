! Diagnostic-only, single receiving rank. Lookup checks the attached group,
! token generation and live context without selecting a different owner.
integer(c_int) function sp_ace_trial_begin(token,trial) bind(C) result(code)
 integer(c_int64_t),value::token,trial
 integer::i,rc
 call handle_lookup(token,i,rc,.false.)
 code=rc
 if(rc/=0)return
 code=12
 if(handles(i)%broken.or.trial<=handles(i)%ace_trial.or.handles(i)%ace_phase/=0)return
 handles(i)%ace_trial=trial
 handles(i)%ace_phase=1
 code=0
end function

subroutine ace_observe_transition(i,mode,rc)
 integer,intent(in)::i,mode,rc
 integer::prior
 prior=handles(i)%ace_phase
 handles(i)%ace_phase=0
 if(rc/=0)return
 if(mode==2.and.prior==1)handles(i)%ace_phase=2
 if(mode==3.and.prior==3)handles(i)%ace_phase=4
end subroutine

integer(c_int) function sp_ace_trial_read(token,trial,phase,steps,factors,history,scalars,counts,stats) bind(C) result(code)
 use salmonpy_tddft_context,only:rt_observe_dense_ace
 integer(c_int64_t),value::token,trial
 integer(c_int),value::phase
 integer(c_int32_t),intent(out)::steps(2),counts(6,8)
 integer(c_int64_t),intent(out)::factors(2,512,2,8),history(2,512,2,3,8),scalars(2),stats(8,8)
 integer::i,rc
 call handle_lookup(token,i,rc,.false.)
 code=rc
 if(rc/=0)return
 code=12
 if(handles(i)%broken.or.trial/=handles(i)%ace_trial)return
 if(phase/=2.and.phase/=4)return
 if(handles(i)%ace_phase/=phase)return
 handles(i)%ace_phase=0
 call rt_observe_dense_ace(handles(i)%context,phase==2,steps,factors,history,scalars,counts,stats,rc)
 code=rc
 if(rc==0.and.phase==2)handles(i)%ace_phase=3
end function

! Retire only the observation ticket. This never touches a restore candidate.
integer(c_int) function sp_ace_trial_cancel(token,trial) bind(C) result(code)
 integer(c_int64_t),value::token,trial
 integer::i,rc
 call handle_lookup(token,i,rc,.false.)
 code=rc
 if(rc/=0)return
 code=12
 if(trial<=0.or.trial/=handles(i)%ace_trial)return
 ! Only a live handle with this exact trial can confirm prior retirement.
 if(handles(i)%ace_phase==0)then
  code=13
  return
 endif
 handles(i)%ace_phase=0
 code=0
end function

integer(c_int) function sp_soc_stage_test_v2(checked,actions,dm,obs,trace) bind(C) result(code)
 use salmonpy_tddft_context,only:soc_stage_probe,soc_control_probe
 integer(c_int),value::checked
 complex(c_double_complex),intent(out)::actions(1024,18,2,4),dm(512,2,2,4)
 complex(c_double_complex),intent(out)::trace(1024,18,2,10)
 real(c_double),intent(out)::obs(6,4)
 code=1
 if(.not.attached_main_thread())return
 if(.not.soc_initial_only.or..not.ready.or.failed.or..not.associated(state))return
 call legacy_timer_enter()
 if(checked/=0)call soc_control_probe(state,checked==1,.true.,trace,code)
 if(checked==0.or.code==0)call soc_control_probe(state,checked==1,.false.,trace,code)
 if(code==0)call soc_stage_probe(state,checked==1,.false.,actions,dm,obs,code)
 call legacy_timer_leave()
end function

integer(c_int) function sp_soc_thermal_test(checked,occ,trace,energies) bind(C) result(code)
 use salmonpy_tddft_context,only:soc_control_probe
 integer(c_int),value::checked
 real(c_double),intent(in)::occ(18,18)
 complex(c_double_complex),intent(out)::trace(1024,18,2,10)
 real(c_double),intent(out)::energies(3)
 code=1
 if(.not.attached_main_thread())return
 if(.not.soc_initial_only.or..not.ready.or.failed.or..not.associated(state))return
 call legacy_timer_enter()
 if(checked/=0)call soc_control_probe(state,checked==1,.true.,trace,code,occ,energies)
 if(checked==0.or.code==0)call soc_control_probe(state,checked==1,.false.,trace,code,occ,energies)
 call legacy_timer_leave()
end function

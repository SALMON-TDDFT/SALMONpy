! Source-level RSH input ownership and semilocal consistency; no GS execution.
program pbe0_rsh_inputs
 use parallelization,only:setup_parallel,end_parallel
 use inputoutput,only:read_input,s_input_parser
 use salmonpy_model_inputs,only:s_model_inputs
 use salmon_global,only:pbe0_rsh_alpha,pbe0_rsh_mu,pbe0_rsh_file
 use hybrid_semilocal,only:hybrid_density_evaluate,rsh_density_evaluate
 use iso_c_binding,only:c_int
 implicit none
 interface
  integer(c_int) function sp_gs_pbe0_protocol() bind(C)
   import c_int
  end function
 end interface
 type(s_input_parser)::parser
 type(s_model_inputs)::a,b
 real(8)::rho(1,4),g(1,3,4),core(4),cg(3,4),ea(4),eb(4),ec(4),ed(4)
 real(8)::va(1,4),vb(1,4),vc(1,4),vd(1,4),da(1,3,4),db(1,3,4),dc(1,3,4),dd(1,3,4),err
 integer::status,unit
 real(8)::alpha_a,alpha_b,mu_a,mu_b
 character(256)::file_a
 character(512)::first,second
 if(sp_gs_pbe0_protocol()/=1)stop 50
 call setup_parallel
 call get_command_argument(1,first);call get_command_argument(2,second)
 call read_input(trim(first),workspace=parser,status=status)
 if(status/=0)stop 1
 call a%capture()
 alpha_a=pbe0_rsh_alpha;mu_a=pbe0_rsh_mu;file_a=pbe0_rsh_file
 call read_input(trim(second),workspace=parser,status=status)
 if(status/=0)stop 2
 call b%capture()
 alpha_b=pbe0_rsh_alpha;mu_b=pbe0_rsh_mu
 if(alpha_a==alpha_b.or.mu_a==mu_b)stop 3
 call a%activate(status);if(status/=0)stop 4
 if(pbe0_rsh_alpha/=alpha_a.or.pbe0_rsh_mu/=mu_a)stop 5
 call b%activate(status);if(status/=0)stop 6
 if(pbe0_rsh_alpha/=alpha_b.or.pbe0_rsh_mu/=mu_b)stop 7
 ! Generated SCF IO must carry the newly owned settings without re-reading files.
 open(newunit=unit,status='scratch',access='stream',form='unformatted')
 status=0;call a%disk_io(unit,.false.,status,huge(1_8));if(status/=0)stop 8
 rewind(unit);call b%disk_io(unit,.true.,status,huge(1_8));if(status/=0)stop 9
 close(unit)
 call b%activate(status);if(status/=0)stop 10
 if(pbe0_rsh_alpha/=alpha_a.or.pbe0_rsh_mu/=mu_a.or.pbe0_rsh_file/=file_a)stop 10
 rho(1,:)=[.1d0,.2d0,.3d0,.4d0];core=.01d0;g=0d0;cg=0d0
 g(1,1,:)=[0d0,1d-15,1d-10,.03d0]
 call hybrid_density_evaluate(rho,g,core,cg,ea,va,da,status,exchange_fraction=.25d0)
 if(status/=0)stop 11
 call rsh_density_evaluate(rho,g,core,cg,eb,vb,db,status,.25d0,.64d0)
 if(status/=0.or.any(ea/=eb).or.any(va/=vb).or.any(da/=db))stop 12
 call hybrid_density_evaluate(rho,g,core,cg,ec,vc,dc,status,screening=.64d0)
 if(status/=0)stop 13
 call rsh_density_evaluate(rho,g,core,cg,ed,vd,dd,status,.08d0,.64d0)
 if(status/=0)stop 14
 err=max(maxval(abs(ed-(.32d0*ea+.68d0*ec))),maxval(abs(vd-(.32d0*va+.68d0*vc))), &
   maxval(abs(dd-(.32d0*da+.68d0*dc))))
 if(err>1d-13)stop 15
 call hybrid_density_evaluate(rho,g,core,cg,eb,vb,db,status,screening=.64d0)
 if(status/=0.or.any(ec/=eb).or.any(vc/=vb).or.any(dc/=db))stop 16
 write(*,'(a,es24.16)')'PBE0_RSH_INPUTS PASS semilocal error: ',err
 call end_parallel
end program

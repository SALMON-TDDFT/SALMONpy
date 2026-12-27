program test_molecular_exchange_midpoint
  use mpi
  use structures
  use exx_native,only:exx_bind_system,exx_unbind_system,exx_set_phase,exx_add_action,exx_taylor_stage
  use exx_rt_state,only:s_exx_rt_state,rt_values_copy,rt_state_clear
  use exx_ace,only:exx_ace_build,exx_ace_clear
  use salmon_global,only:xc,theory,yn_periodic,yn_spinorbit,yn_dc,yn_md,yn_opt
  implicit none
  type(s_dft_system),target::system
  type(s_exx_rt_state),target::owner
  type(s_exx_rt_state)::saved
  type(s_rgrid)::g
  type(s_parallel_info)::info
  type(s_orbital)::psi,hpsi
  complex(8)::u(8,1,1),w(8,1,1)
  integer::status,error,provided
  call MPI_Init_thread(MPI_THREAD_FUNNELED,provided,error)
  xc='b3lyp';theory='dft';yn_periodic='n';yn_spinorbit='n';yn_dc='n';yn_md='n';yn_opt='n'
  system%no=1;system%nk=1;system%nspin=1;system%hvol=.37d0;system%kmesh=1
  system%xc_input_ready=.true.;system%xc_input%xcname='b3lyp'
  g%num=2;g%is=1;g%ie=2;g%is_array=1;g%ie_array=2
  info%isize_r=1;info%isize_o=1;info%isize_k=1;info%numm=1
  info%numo=1;info%numk=1;info%io_s=1;info%io_e=1;info%ik_s=1;info%ik_e=1
  info%im_s=1;info%im_e=1
  allocate(psi%zwf(2,2,2,1,1,1,1),hpsi%zwf(2,2,2,1,1,1,1))
  psi%zwf=0d0;psi%zwf(1,1,1,1,1,1,1)=1d0
  u=0d0;u(1,1,1)=1d0
  call exx_bind_system(system,owner,status)
  call require(status==0,1)
  call exx_set_phase(system,.false.)
  w=-.2d0*u
  call exx_ace_build(owner%ace,u,w,system%hvol,status)
  call require(status==0,2)
  hpsi%zwf=0d0
  call exx_add_action(psi,hpsi,system,g,info,rt_status=status)
  call require(status==0.and.abs(hpsi%zwf(1,1,1,1,1,1,1)+.2d0)<1d-14,3)
  call exx_taylor_stage(0,owner)
  w=-.6d0*u
  call exx_ace_build(owner%ace,u,w,system%hvol,status)
  call require(status==0,4)
  call exx_taylor_stage(1,owner)
  hpsi%zwf=0d0
  call exx_add_action(psi,hpsi,system,g,info,rt_status=status)
  call require(status==0.and.abs(hpsi%zwf(1,1,1,1,1,1,1)+.4d0)<1d-14,5)
  call rt_values_copy(owner,saved,.false.)
  call exx_taylor_stage(2,owner)
  hpsi%zwf=0d0
  call exx_add_action(psi,hpsi,system,g,info,rt_status=status)
  call require(status==0.and.abs(hpsi%zwf(1,1,1,1,1,1,1)+.6d0)<1d-14,6)
  call rt_values_copy(owner,saved,.true.)
  hpsi%zwf=0d0
  call exx_add_action(psi,hpsi,system,g,info,rt_status=status)
  call require(status==0.and.abs(hpsi%zwf(1,1,1,1,1,1,1)+.4d0)<1d-14,7)
  call exx_ace_clear(owner%initial_ace)
  hpsi%zwf=7d0
  call exx_add_action(psi,hpsi,system,g,info,rt_status=status)
  call require(status/=0.and.all(hpsi%zwf==7d0),8)
  call rt_values_copy(owner,saved,.true.)
  hpsi%zwf=0d0
  call exx_add_action(psi,hpsi,system,g,info,rt_status=status)
  call require(status==0.and.abs(hpsi%zwf(1,1,1,1,1,1,1)+.4d0)<1d-14,9)
  call exx_unbind_system(system)
  call rt_state_clear(owner)
  print *,'MOLECULAR_EXCHANGE_MIDPOINT_PASS'
  call MPI_Finalize(error)
contains
  subroutine require(ok,code)
    logical,intent(in)::ok
    integer,intent(in)::code
    if(.not.ok)then
      print *,'MOLECULAR_EXCHANGE_MIDPOINT_FAIL ',code
      call MPI_Abort(MPI_COMM_WORLD,code,error)
    endif
  end subroutine
end program

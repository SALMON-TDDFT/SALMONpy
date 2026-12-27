program test_molecular_orbital_ace
  use mpi
  use structures
  use exx_native,only:exx_bind_system,exx_unbind_system,exx_set_phase,exx_add_action
  use exx_rt_state,only:s_exx_rt_state,rt_state_clear
  use exx_ace,only:exx_ace_build
  use salmon_global,only:xc,theory,yn_periodic,yn_spinorbit,yn_dc,yn_md,yn_opt
  implicit none
  type(s_dft_system),target::system
  type(s_exx_rt_state),target::owner
  type(s_rgrid)::g
  type(s_parallel_info)::info
  type(s_orbital)::psi,hpsi
  complex(8)::u(8,4,1),w(8,4,1)
  integer::status,error,provided,rank,ranks,first,last,j,k,a,b,c
  real(8)::residual,global_error
  call MPI_Init_thread(MPI_THREAD_FUNNELED,provided,error)
  call MPI_Comm_rank(MPI_COMM_WORLD,rank,error)
  call MPI_Comm_size(MPI_COMM_WORLD,ranks,error)
  if(mod(4,ranks)/=0)error stop 'test requires 1,2 or 4 ranks'
  first=1+rank*(4/ranks);last=(rank+1)*(4/ranks)
  xc='b3lyp';theory='tddft_pulse';yn_periodic='n';yn_spinorbit='n'
  yn_dc='n';yn_md='n';yn_opt='n'
  system%no=4;system%nk=1;system%nspin=1;system%hvol=1d0;system%kmesh=1
  system%xc_input_ready=.true.;system%xc_input%xcname='b3lyp'
  g%num=2;g%is=1;g%ie=2;g%is_array=1;g%ie_array=2
  info%isize_r=1;info%isize_o=ranks;info%isize_k=1;info%numm=1
  info%icomm_r=MPI_COMM_SELF;info%icomm_o=MPI_COMM_WORLD;info%id_o=rank
  info%numo=last-first+1;info%numk=1;info%io_s=first;info%io_e=last
  info%ik_s=1;info%ik_e=1;info%im_s=1;info%im_e=1
  allocate(psi%zwf(2,2,2,1,first:last,1,1),hpsi%zwf(2,2,2,1,first:last,1,1))
  u=0d0
  do j=1,4
    u(j,j,1)=1d0
  enddo
  w=-.2d0*u
  call exx_bind_system(system,owner,status)
  if(status/=0)error stop 'owner bind failed'
  call exx_set_phase(system,.false.)
  call exx_ace_build(owner%ace,u,w,1d0,status)
  if(status/=0)error stop 'ACE build failed'
  owner%ace%factors=owner%ace%factors(:,first:last,:)
  if(size(owner%ace%factors)/=32/ranks)error stop 'factors not partitioned'
  do j=first,last
    psi%zwf(:,:,:,1,j,1,1)=reshape([(cmplx(.1d0*k+j,.01d0*k,8),k=1,8)],[2,2,2])
  enddo
  hpsi%zwf=0d0
  call exx_add_action(psi,hpsi,system,g,info,rt_status=status)
  if(status/=0)error stop 'distributed ACE action failed'
  residual=0d0
  do j=first,last
    do k=1,8
      a=1+mod(k-1,2);b=1+mod((k-1)/2,2);c=1+(k-1)/4
      if(k<=4)then
        residual=max(residual,abs(hpsi%zwf(a,b,c,1,j,1,1)+.2d0*psi%zwf(a,b,c,1,j,1,1)))
      else
        residual=max(residual,abs(hpsi%zwf(a,b,c,1,j,1,1)))
      endif
    enddo
  enddo
  call MPI_Allreduce(residual,global_error,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,error)
  if(global_error>2d-14)error stop 'sharded ACE differs from full action'
  if(rank==0)write(*,*)'MOLECULAR_ORBITAL_ACE_PASS',ranks,global_error,32/ranks*16
  call exx_unbind_system(system)
  call rt_state_clear(owner)
  call MPI_Finalize(error)
end program

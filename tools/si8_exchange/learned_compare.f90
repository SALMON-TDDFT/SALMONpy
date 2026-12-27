! Synthetic Taylor stages only. No Hamiltonian propagation or ground state.
program learned_compare
  use learned_payload
  use mpi
  use communication,only:comm_init,comm_finalize
  use structures,only:s_dft_system,s_rgrid,s_parallel_info,s_orbital
  use salmon_global
  use exx_native,only:exx_context,exx_refresh,exx_factor_begin,exx_factor_endpoint,exx_add_action,exx_taylor_stage
  use exx_rt_state,only:s_exx_rt_state
  use exx_k_selection,only:resolve_k_algorithm
  use ieee_arithmetic,only:ieee_is_finite
  implicit none
  interface
    integer(8) function peak_bytes() bind(c)
    end function
  end interface
  type(s_dft_system),target::sys
  type(s_rgrid)::mg
  type(s_parallel_info)::info
  type(s_orbital)::psi,hpsi
  type(s_exx_rt_state),pointer::owner
  integer::ir,np,i,j,u,v,ik,it,stage,ierr0,steps,pred,slot
  real(8),parameter::lat=10.26d0,tau=2*acos(-1d0)
  real(8)::rot(3,4,16),t0,tm(4),mx(4),energy,delta(2,2),worst(2,2),clock0
  complex(8)::base(12,12,12,16),ref(12,12,12,16)
  character(32)::arg
  integer(8)::rss,hi,total(3)
  logical::pair
  call comm_init
  call MPI_Comm_rank(MPI_COMM_WORLD,ir,ierr0)
  call MPI_Comm_size(MPI_COMM_WORLD,np,ierr0)
  if(np/=16)error stop 'requires 16 representatives and ranks'
  call get_command_argument(1,exx_k_algorithm)
  call get_command_argument(2,arg)
  read(arg,*)steps
  pair=exx_k_algorithm=='crystal_pair'
  if(.not.pair.and.exx_k_algorithm/='auto')error stop
  xc='hse06';theory='tddft_response';propagator='hse_taylor4'
  yn_dc='n';yn_md='n';yn_opt='n';yn_jm='n';yn_spinorbit='n';yn_symmetrized_stencil='n';yn_hse_wannier='n'
  yn_periodic='y';exx_pre_scf_active=.false.;exx_mlwf_radius=0;exx_mlwf_norm_fraction=0
  yn_predictor_corrector='n';yn_exx_dc_mlwf='n';yn_hse_sr_pair_symmetry='n'
  exx_local_backend='cpu';exx_kpoint_backend='cpu';exx_pair_screening='off';exx_ace_support='occupied'
  hse_q_reduction=1;hse_sr_tolerance=0;hse_block_rows=0;hse_fft_layout='auto'
  pbeh_coulomb_radius=0;pbe0_rsh_alpha=.25d0;pbe0_rsh_mu=0;hse_omega=.11d0;num_rgrid=12;num_kgrid=4
  exx_factor_mode='learned';exx_factor_exact_interval=8;exx_factor_history_frames=3
  exx_factor_n_teach=8;exx_factor_warmup_steps=80
  exx_worker_tile_divisor=0;exx_worker_rprime_groups=0
  call resolve_k_algorithm(exx_k_algorithm,.false.,yn_exx_fft_orbits,yn_exx_k_pair_symmetry, &
       yn_exx_spinor_pair_fft,exx_k_algorithm_reason,ierr0,crystal_reuse_supported=.true.)
  if(ierr0/=0.or.yn_exx_fft_orbits/='y')error stop 'selector'
  ik=ir+1
  info%icomm_k=MPI_COMM_WORLD;info%icomm_rko=MPI_COMM_WORLD
  info%icomm_ro=MPI_COMM_SELF;info%icomm_r=MPI_COMM_SELF;info%icomm_o=MPI_COMM_SELF
  info%id_rko=ir;info%id_k=ir;info%id_o=0;info%id_r=0
  info%isize_k=16;info%isize_o=1;info%isize_r=1;info%numm=1;info%numk=1;info%numo=16
  info%ik_s=ik;info%ik_e=ik;info%io_s=1;info%io_e=16
  mg%num=12;mg%is=1;mg%ie=12
  sys%kmesh=4;sys%nk=16;sys%no=16;sys%nspin=1;sys%hgs=lat/12;sys%hvol=product(sys%hgs)
  sys%primitive_a=0;sys%primitive_b=0
  do i=1,3
    sys%primitive_a(i,i)=lat;sys%primitive_b(i,i)=tau/lat
  enddo
  sys%occupation_input_ready=.true.;sys%occupation_input%temperature=-1
  sys%occupation_input%nelec=32;sys%occupation_input%nstate=16
  sys%xc_input_ready=.false.;sys%xc_phase_owned=.false.
  allocate(sys%rocc(16,16,1),sys%vec_k(3,16),sys%wtk(16),sys%Rion(3,8),sys%kion(8))
  sys%rocc=2;sys%kion=1
  sys%Rion(:,1:4)=reshape([0,0,0,1,1,0,1,0,1,0,1,1],[3,4])*lat/2
  sys%Rion(:,5:8)=sys%Rion(:,1:4)+lat/4
  open(newunit=u,file='diamond.dat',status='old')
  do j=1,16
    do i=1,3
      read(u,*)rot(i,:,j)
    enddo
  enddo
  close(u)
  sys%kpoint_input%use_symmetry=.true.;sys%kpoint_input%symmat_a=rot;sys%kpoint_input%symmat_b=rot
  open(newunit=u,file='in.bin',access='stream',form='unformatted',status='old',action='read')
  do i=1,16
    read(u,pos=1+(i-1)*(32+16*1728*16))sys%vec_k(:,i),sys%wtk(i)
    if(i==ik)read(u)base
  enddo
  close(u)
  sys%vec_k=sys%vec_k*tau/lat
  allocate(psi%zwf(12,12,12,1,16,ik:ik,1))
  allocate(hpsi%zwf,mold=psi%zwf)
  write(arg,'("reference.",i2.2)')ir
  open(newunit=v,file=arg,access='stream',form='unformatted',status=merge('old','new',pair))
  owner=>exx_context(sys)
  tm=0;delta=0;pred=0
  call orbital(0d0)
  call MPI_Barrier(MPI_COMM_WORLD,ierr0)
  clock0=MPI_Wtime()
  call exx_refresh(sys,mg,info,psi)
  tm(1)=MPI_Wtime()-clock0
  do it=1,steps
    t0=MPI_Wtime()
    call exx_factor_begin(it,sys,mg,info,psi)
    if(owner%exx_freeze.neqv.(it>80.and.mod(it,8)/=0))error stop 'unexpected prediction'
    slot=merge(2,1,owner%exx_freeze)
    pred=pred+slot-1
    call exx_taylor_stage(0)
    tm(slot+1)=tm(slot+1)+(MPI_Wtime()-t0)
    do stage=1,2
      call orbital(it-1d0+stage*.5d0)
      t0=MPI_Wtime()
      if(stage==2)call exx_taylor_stage(2)
      call exx_refresh(sys,mg,info,psi)
      if(stage==1)call exx_taylor_stage(1)
      if(stage==2)call exx_factor_endpoint(sys,info,it)
      hpsi%zwf=0
      call exx_add_action(psi,hpsi,sys,mg,info)
      tm(slot+1)=tm(slot+1)+(MPI_Wtime()-t0)
      if(pair)then
        read(v)energy,ref
        delta(1,slot)=max(delta(1,slot),abs(energy-owner%exx_exchange_energy))
        delta(2,slot)=max(delta(2,slot),maxval(abs(ref-hpsi%zwf(:,:,:,1,:,ik,1))))
      else
        write(v)owner%exx_exchange_energy,hpsi%zwf
      endif
      if(.not.ieee_is_finite(owner%exx_exchange_energy).or..not.ieee_is_finite(sum(abs(hpsi%zwf))))error stop
      if(sum(abs(hpsi%zwf))<=0)error stop 'empty action'
    enddo
  enddo
  close(v)
  call MPI_Reduce(traffic,total,3,MPI_INTEGER8,MPI_SUM,0,MPI_COMM_WORLD,ierr0)
  if(ir==0)print *,'K8 calls and bytes',calls,total
  if(steps==96.and.pair.and.any(calls/=[0,167,167]))error stop 'unexpected fallback or skipped correction'
  rss=peak_bytes()
  tm(4)=sum(tm(1:3))
  call MPI_Reduce(rss,hi,1,MPI_INTEGER8,MPI_MAX,0,MPI_COMM_WORLD,ierr0)
  call MPI_Reduce(tm,mx,4,MPI_DOUBLE_PRECISION,MPI_MAX,0,MPI_COMM_WORLD,ierr0)
  call MPI_Allreduce(delta,worst,4,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,ierr0)
  if(ir==0)print *,'K8 timings/RSS/predictions/errors',mx,hi,pred,worst
  if(maxval(worst)>1d-9)error stop 'comparison'
  call comm_finalize
contains
  subroutine orbital(time)
    real(8),intent(in)::time
    real(8)::t,p
    integer::x,z
    t=merge(80d0,time,time==87d0)
    do z=1,12
      do x=1,12
        p=.03d0*sin(.05d0*t)*cos(4*tau*(z-1)/12)+.02d0*cos(.07d0*t)*cos(4*tau*(x-1)/12)
        psi%zwf(x,:,z,1,:,ik,1)=base(x,:,z,:)*exp(cmplx(0d0,p,8))
      enddo
    enddo
  end subroutine
end program

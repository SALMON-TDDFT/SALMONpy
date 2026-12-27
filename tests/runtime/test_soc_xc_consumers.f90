! GS-free regression of SOC XC energy and NLCC consumers; no physical convergence criterion.
program test_soc_xc_consumers
  use structures
  use mpi
  use parallelization,only:setup_parallel,end_parallel
  use timer,only:timer_initialize
  use salmon_global,only:xc,yn_spinorbit,yn_jm,yn_fix_func,theory,kion,iperiodic
  use noncollinear_module,only:s_noncollinear_state,swap_noncollinear_state, &
    snapshot_noncollinear_state,rot_vxc_noncollinear,xc_noncollinear_grid_sum
  use total_energy,only:calc_Total_Energy_isolated
  use salmon_pp,only:calc_nlcc_force
  use force_sub,only:calc_nlcc_force_current_xc
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_finite
  implicit none
  integer::rank,ranks,error
  call setup_parallel
  call timer_initialize
  call MPI_Comm_rank(MPI_COMM_WORLD,rank,error)
  call MPI_Comm_size(MPI_COMM_WORLD,ranks,error)
  call energy_cases
  call core_cases
  if(rank==0)print *,'SOC_XC_CONSUMERS_PASS ranks=',ranks
  call end_parallel
contains
  subroutine require(ok,code)
    logical,intent(in)::ok
    integer,intent(in)::code
    if(.not.ok)then
      print *,'SOC_XC_CONSUMER_FAIL rank,case: ',rank,code
      call MPI_Abort(MPI_COMM_WORLD,code,error)
    endif
  end subroutine
  subroutine energy_cases
    type(s_dft_system)::system
    type(s_parallel_info)::info
    type(s_rgrid)::g
    type(s_scalar)::rho(2),vxc(2),vh
    type(s_pp_info)::pp
    type(s_pp_grid)::ppg
    type(s_reciprocal_grid)::fg
    type(s_poisson)::poisson
    type(s_dft_energy)::energy
    type(s_noncollinear_state)::owner,snapshot,empty,other,restored
    complex(8)::spinor(2,2),matrix(2,2),phase
    real(8)::theta,phi,weights(2),value,original_esp(2,1,2)
    integer::i,a,b,c,ix,status,bad
    xc='pz';yn_spinorbit='y';yn_jm='y';yn_fix_func='n';theory='dft'
    ix=rank+1;g%is=[ix,1,1];g%ie=g%is;g%num=1;g%is_array=g%is;g%ie_array=g%ie
    info%icomm_r=MPI_COMM_WORLD
    system%nspin=2;system%no=2;system%nk=1;system%hvol=.37d0;system%xc_payload%e_tau=0d0
    allocate(system%rocc(2,1,2),energy%esp(2,1,2));system%rocc=0d0
    weights=[.75d0,.25d0];system%rocc(:,1,1)=weights
    call allocate_scalar(g,vh);vh%f=0d0
    do i=1,2
      call allocate_scalar(g,rho(i));call allocate_scalar(g,vxc(i))
      rho(i)%f=weights(i)/(real(ranks,8)*system%hvol)
    enddo
    do c=1,3
      theta=real(min(c-1,1),8)*acos(-1d0)/2d0;phi=0d0
      if(c==3)phi=acos(-1d0)/3d0
      phase=cmplx(cos(phi),sin(phi),8)
      spinor(:,1)=[cmplx(cos(theta/2),0d0,8),phase*sin(theta/2)]
      spinor(:,2)=[-conjg(phase)*sin(theta/2),cmplx(cos(theta/2),0d0,8)]
      owner=empty
      allocate(owner%rot_ang(ix:ix,1:1,1:1,2),owner%den_mat(ix:ix,1:1,1:1,2,2))
      owner%rot_ang=0d0;owner%rot_ang(ix,1,1,1)=phi;owner%rot_ang(ix,1,1,2)=theta
      owner%den_mat=0d0
      do i=1,2
        do b=1,2
          do a=1,2
            owner%den_mat(ix,1,1,a,b)=owner%den_mat(ix,1,1,a,b) &
              +weights(i)*spinor(a,i)*conjg(spinor(b,i))/(real(ranks,8)*system%hvol)
          enddo
        enddo
      enddo
      call swap_noncollinear_state(owner)
      vxc(1)%f=.2d0;vxc(2)%f=.6d0
      call rot_vxc_noncollinear(vxc,system,g)
      call snapshot_noncollinear_state(snapshot)
      matrix=snapshot%vxc_mat(ix,1,1,:,:);energy%esp=0d0
      do i=1,2
        energy%esp(i,1,1)=real(dot_product(spinor(:,i),matmul(matrix,spinor(:,i))),8)
      enddo
      energy%E_xc=.1d0;energy%E_ion_ion=0d0
      call calc_Total_Energy_isolated(system,info,g,g,pp,ppg,fg,poisson,rho,vh,vxc,.false.,energy)
      call require(abs(energy%E_tot-.1d0)<2d-13,10+c)
      call require(maxval(abs(vxc(1)%f))+maxval(abs(vxc(2)%f))==0d0,14)
      ! Two owners differ in XC, not only in a representation rotation. The
      ! second is serialized, dropped, read into a detached candidate and then
      ! selected; observations must not depend on the previously selected owner.
      original_esp=energy%esp
      call snapshot_noncollinear_state(other)
      other%vxc_mat=2d0*other%vxc_mat
      call roundtrip_owner(other,restored)
      call swap_noncollinear_state(restored)
      energy%esp=2d0*original_esp;energy%E_xc=.25d0
      call calc_Total_Energy_isolated(system,info,g,g,pp,ppg,fg,poisson,rho,vh,vxc,.false.,energy)
      call require(abs(energy%E_tot-.25d0)<2d-13,30)
      call swap_noncollinear_state(restored)
      energy%esp=original_esp;energy%E_xc=.1d0
      call calc_Total_Energy_isolated(system,info,g,g,pp,ppg,fg,poisson,rho,vh,vxc,.false.,energy)
      call require(abs(energy%E_tot-.1d0)<2d-13,31)
      ! Reading a truncated candidate must not replace the active workspace.
      if(rank==ranks-1)call failed_candidate(other)
      call calc_Total_Energy_isolated(system,info,g,g,pp,ppg,fg,poisson,rho,vh,vxc,.false.,energy)
      call require(abs(energy%E_tot-.1d0)<2d-13,32)
      if(rank==ranks-1)call swap_noncollinear_state(other)
      ! Invalid matrix on just one rank propagates a nonfinite energy to all
      ! callers without MPI termination; restoring it permits a normal retry.
      do bad=1,2
        call snapshot_noncollinear_state(snapshot)
        if(rank==ranks-1)then
          if(bad==1)then
            snapshot%vxc_mat(ix,1,1,1,1)=cmplx(ieee_value(0d0,ieee_quiet_nan),0d0,8)
          else
            snapshot%vxc_mat(ix,1,1,1,1)=cmplx(ieee_value(0d0,ieee_positive_inf),0d0,8)
          endif
        endif
        call swap_noncollinear_state(snapshot)
        value=17d0
        call xc_noncollinear_grid_sum(g,value,status)
        if(rank==ranks-1)call require(status/=0.and.value==17d0,15)
        call calc_Total_Energy_isolated(system,info,g,g,pp,ppg,fg,poisson,rho,vh,vxc,.false.,energy)
        call require(.not.ieee_is_finite(energy%E_tot),17)
        call swap_noncollinear_state(snapshot)
        call calc_Total_Energy_isolated(system,info,g,g,pp,ppg,fg,poisson,rho,vh,vxc,.false.,energy)
        call require(abs(energy%E_tot-.1d0)<2d-13,18)
      enddo
      call swap_noncollinear_state(owner)
    enddo
    ! Frozen-Hamiltonian mode returns the band sum and does not need a live
    ! density/XC correction workspace. Do not add a new validation prerequisite.
    yn_spinorbit='y';yn_fix_func='y';theory='tddft_pulse'
    call calc_Total_Energy_isolated(system,info,g,g,pp,ppg,fg,poisson,rho,vh,vxc,.false.,energy)
    call require(abs(energy%E_tot-.3d0)<2d-13,19)
    yn_fix_func='n';theory='dft'
    ! Legacy non-SOC branch remains the same scalar arithmetic.
    yn_spinorbit='n';system%nspin=1;system%rocc(:,1,2)=0d0
    rho(1)%f=1d0/(real(ranks,8)*system%hvol);vxc(1)%f=.3d0;energy%esp=0d0;energy%esp(:,1,1)=.3d0
    call calc_Total_Energy_isolated(system,info,g,g,pp,ppg,fg,poisson,rho,vh,vxc,.false.,energy)
    call require(abs(energy%E_tot-.1d0)<2d-13,16)
  end subroutine
  subroutine core_cases
    integer,parameter::n=6,nr=500,na=2
    real(8),parameter::dx=.71d0,pi=acos(-1d0)
    type(s_pp_info)::pp
    type(s_dft_system)::system
    type(s_rgrid)::g
    type(s_scalar)::vxc(2)
    type(s_noncollinear_state)::owner,snapshot,empty,other,restored
    real(8)::before(3,na),after(3,na),r
    integer::i,j,k,a,c,status
    iperiodic=0;pp%input_config%iperiodic=0;pp%flag_nlcc=.true.;pp%nrmax=nr
    allocate(pp%rad(nr,1),pp%rho_nlcc_tbl(nr,1),pp%tau_nlcc_tbl(nr,1))
    allocate(pp%full_nlcc_support(1),pp%mr(1));pp%full_nlcc_support=.false.;pp%mr=nr-2
    do i=1,nr
      r=real(i-1,8)*.012d0;pp%rad(i,1)=r
      pp%rho_nlcc_tbl(i,1)=exp(-(r/.65d0)**2);pp%tau_nlcc_tbl(i,1)=0d0
    enddo
    if(allocated(kion))deallocate(kion)
    allocate(kion(na),system%kion(na));kion=1;system%kion=1
    system%nion=na;system%nspin=2;system%hgs=dx;system%hvol=dx**3;system%rmatrix_a=0d0
    do i=1,3
      system%rmatrix_a(i,i)=1d0
    enddo
    system%primitive_a=system%rmatrix_a*(n*dx)
    allocate(system%Rion(3,na))
    system%Rion(:,1)=[.314d0,.217d0,.173d0];system%Rion(:,2)=[1.213d0,.873d0,2.197d0]
    g%is=1;g%ie=n;g%num=n
    do a=1,2
      call allocate_scalar(g,vxc(a))
    enddo
    do c=1,3
      do a=1,2
        do k=1,n
          do j=1,n
            do i=1,n
              vxc(a)%f(i,j,k)=real(a,8)*(.3d0+.07d0*sin(2*pi*(i-1)/n)+.05d0*cos(2*pi*(j+k-2)/n))
            enddo
          enddo
        enddo
      enddo
      yn_spinorbit='n';system%nspin=1
      call calc_nlcc_force(pp,system,g,vxc,before,status)
      call require(status==0,20)
      call calc_nlcc_force_current_xc(pp,system,g,vxc,after,status)
      call require(status==0.and.maxval(abs(before-after))==0d0,21)
      system%nspin=2
      call calc_nlcc_force(pp,system,g,vxc,before,status)
      call calc_nlcc_force_current_xc(pp,system,g,vxc,after,status)
      call require(status==0.and.maxval(abs(before-after))==0d0,22)
      owner=empty;allocate(owner%rot_ang(n,n,n,2));owner%rot_ang=0d0
      owner%rot_ang(:,:,:,2)=real(min(c-1,1),8)*pi/2d0
      if(c==3)owner%rot_ang(:,:,:,1)=pi/3d0
      call swap_noncollinear_state(owner)
      call rot_vxc_noncollinear(vxc,system,g)
      yn_spinorbit='y'
      call calc_nlcc_force_current_xc(pp,system,g,vxc,after,status)
      call require(status==0.and.maxval(abs(before-after))<1d-13,23)
      call require(maxval(abs(after))>1d-8,24)
      call snapshot_noncollinear_state(other)
      other%vxc_mat=2d0*other%vxc_mat
      call roundtrip_owner(other,restored)
      call swap_noncollinear_state(restored)
      call calc_nlcc_force_current_xc(pp,system,g,vxc,after,status)
      call require(status==0.and.maxval(abs(2d0*before-after))<2d-13,33)
      call swap_noncollinear_state(restored)
      call calc_nlcc_force_current_xc(pp,system,g,vxc,after,status)
      call require(status==0.and.maxval(abs(before-after))<1d-13,34)
      if(rank==ranks-1)call failed_candidate(other)
      call calc_nlcc_force_current_xc(pp,system,g,vxc,after,status)
      call require(status==0.and.maxval(abs(before-after))<1d-13,35)
      if(rank==ranks-1)call swap_noncollinear_state(other)
      call snapshot_noncollinear_state(snapshot)
      snapshot%vxc_mat(1,1,1,1,1)=cmplx(ieee_value(0d0,ieee_quiet_nan),0d0,8)
      call swap_noncollinear_state(snapshot)
      after=7d0
      call calc_nlcc_force_current_xc(pp,system,g,vxc,after,status)
      call require(status/=0.and.maxval(abs(after))==0d0,25)
      call swap_noncollinear_state(snapshot)
      call calc_nlcc_force_current_xc(pp,system,g,vxc,after,status)
      call require(status==0.and.maxval(abs(before-after))<1d-13,26)
      call swap_noncollinear_state(owner)
    enddo
  end subroutine
  subroutine roundtrip_owner(value,restored)
    type(s_noncollinear_state),intent(inout)::value
    type(s_noncollinear_state),intent(out)::restored
    type(s_noncollinear_state)::reference,empty
    integer::unit,ios
    ! Include all optional SCF history arrays, with non-default lower bounds.
    allocate(value%old_mat(-1:0,2:2,3:3),value%dmat_old(-1:0,2:2,3:3,1:2,1:2))
    value%old_mat=cmplx(.13d0,-.07d0,8)
    value%dmat_old=cmplx(-.21d0,.11d0,8)
    reference=value
    open(newunit=unit,status='scratch',access='stream',form='unformatted',iostat=ios)
    call require(ios==0,40)
    call checkpoint_io_noncollinear(unit,.false.,value,ios,1000000_8)
    call require(ios==0,41)
    value=empty
    rewind(unit,iostat=ios)
    call require(ios==0,42)
    call checkpoint_io_noncollinear(unit,.true.,restored,ios,1000000_8)
    call require(ios==0,43)
    close(unit)
    call require(allocated(restored%den_mat).eqv.allocated(reference%den_mat),44)
    if(allocated(reference%den_mat))then
      call require(all(lbound(restored%den_mat)==lbound(reference%den_mat)),58)
      call require(all(restored%den_mat==reference%den_mat),46)
    endif
    call require(all(lbound(restored%vxc_mat)==lbound(reference%vxc_mat)),45)
    call require(all(restored%vxc_mat==reference%vxc_mat),47)
    call require(all(restored%old_mat==reference%old_mat),48)
    call require(all(restored%dmat_old==reference%dmat_old),49)
    call require(all(restored%rot_ang==reference%rot_ang),50)
    call require(all(lbound(restored%old_mat)==lbound(reference%old_mat)),51)
    call require(all(lbound(restored%dmat_old)==lbound(reference%dmat_old)),52)
    ! Mutating the reference must not modify the deserialized candidate.
    reference%vxc_mat=0d0
    call require(maxval(abs(restored%vxc_mat))>0d0,53)
  end subroutine

  subroutine failed_candidate(candidate)
    type(s_noncollinear_state),intent(inout)::candidate
    type(s_noncollinear_state)::reference,observed
    integer::unit,ios
    call snapshot_noncollinear_state(reference)
    open(newunit=unit,status='scratch',access='stream',form='unformatted',iostat=ios)
    call require(ios==0,54)
    write(unit,iostat=ios).true.
    call require(ios==0,55)
    rewind(unit,iostat=ios)
    call require(ios==0,56)
    call checkpoint_io_noncollinear(unit,.true.,candidate,ios,1000000_8)
    call require(ios/=0,57)
    close(unit)
    call snapshot_noncollinear_state(observed)
    call require(all(observed%vxc_mat==reference%vxc_mat),66)
    if(allocated(reference%den_mat))call require(all(observed%den_mat==reference%den_mat),67)
    ! Retry the same, partially read candidate with a complete saved stream.
    ! No propagation or regeneration of the XC matrix is performed.
    open(newunit=unit,status='scratch',access='stream',form='unformatted',iostat=ios)
    call require(ios==0,59)
    call checkpoint_io_noncollinear(unit,.false.,reference,ios,1000000_8)
    call require(ios==0,60)
    rewind(unit,iostat=ios)
    call require(ios==0,61)
    call checkpoint_io_noncollinear(unit,.true.,candidate,ios,1000000_8)
    call require(ios==0,62)
    close(unit)
    call require(all(candidate%vxc_mat==reference%vxc_mat),63)
    call require(allocated(candidate%den_mat).eqv.allocated(reference%den_mat),64)
    if(allocated(reference%den_mat))call require(all(candidate%den_mat==reference%den_mat),65)
    call swap_noncollinear_state(candidate)
  end subroutine

  ! Compile the exact maintained checkpoint leaf used by embedded_tddft. This
  ! checks its real stream layout, not a separately invented test serializer.
  include '../../runtime/sources/solver/src/rt/noncollinear_disk_io.inc'
end program

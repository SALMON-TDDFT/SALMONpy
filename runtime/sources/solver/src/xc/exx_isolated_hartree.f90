! Serial reference adapter using the maintained Hartree solver.
module exx_isolated_hartree
 use iso_fortran_env,only:int64
 use exx_ace,only:s_exx_ace
 implicit none
 private
 public::exx_isolated_hartree_refresh
contains
  ! Explicit isolated entry. The caller prepares a separate pair-Poisson owner.
  ! No molecular capability is inferred for the periodic HSE state machinery.
  subroutine exx_isolated_hartree_refresh(lg,mg,info,system,fg,pair_poisson,srg,stencil, &
                                         source,occupation,fraction,ace,energy_per_spin,status,spin_components)
    use structures,only:s_rgrid,s_parallel_info,s_dft_system,s_reciprocal_grid,s_poisson, &
      s_sendrecv_grid,s_stencil,s_scalar,allocate_scalar
    use exx_isolated,only:isolated_exchange_refresh
    use hartree_sub,only:hartree
    use salmon_global,only:iperiodic
    type(s_rgrid),intent(in)::lg,mg
    type(s_parallel_info),intent(in)::info
    type(s_dft_system),intent(in)::system
    type(s_reciprocal_grid),intent(in)::fg
    type(s_poisson),intent(inout)::pair_poisson
    type(s_sendrecv_grid),intent(inout)::srg
    type(s_stencil),intent(in)::stencil
    complex(8),intent(in)::source(:,:)
    real(8),intent(in)::occupation(:),fraction
    type(s_exx_ace),intent(inout)::ace
    real(8),intent(inout)::energy_per_spin
    integer,intent(out)::status
    integer,optional,intent(in)::spin_components
    integer::nc
    type(s_scalar)::pair_rho,pair_potential
    status=1;nc=1
    if(present(spin_components))nc=spin_components
    if(nc/=1.and.nc/=2)return
    if(iperiodic/=0)return
    ! First connection is serial grid/orbitals; no implicit all-grid gathering.
    if(info%isize_r/=1.or.info%isize_o/=1.or.info%isize_k/=1)return
    if(any(mg%is/=lg%is).or.any(mg%ie/=lg%ie))return
    if(int(size(source,1),int64)/=int(nc,int64)*product(int(mg%num,int64)))return
    call allocate_scalar(mg,pair_rho);call allocate_scalar(mg,pair_potential)
    call isolated_exchange_refresh(source,occupation,system%hvol,fraction,ace,energy_per_spin,status, &
                                   pair_solve,spin_components=nc)
  contains
    subroutine pair_solve(density,potential,error)
      real(8),intent(in)::density(:)
      real(8),intent(out)::potential(:)
      integer,intent(out)::error
      integer::ix,iy,iz,i
      i=0;error=0;pair_rho%f=0d0;pair_potential%f=0d0
      do iz=mg%is(3),mg%ie(3)
       do iy=mg%is(2),mg%ie(2)
        do ix=mg%is(1),mg%ie(1)
         i=i+1;pair_rho%f(ix,iy,iz)=density(i)
        enddo
       enddo
      enddo
      call hartree(lg,mg,info,system,fg,pair_poisson,srg,stencil,pair_rho,pair_potential)
      i=0
      do iz=mg%is(3),mg%ie(3)
       do iy=mg%is(2),mg%ie(2)
        do ix=mg%is(1),mg%ie(1)
         i=i+1;potential(i)=pair_potential%f(ix,iy,iz)
        enddo
       enddo
      enddo
    end subroutine
  end subroutine
end module

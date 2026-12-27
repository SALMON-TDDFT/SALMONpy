! Export the exact generated include with tools/generate_scf_disk_io.py
! --exchange-test-include NEW_DIR/scf_exchange_codec_test.inc before compiling.
program test_scf_exchange_codec
  use iso_c_binding,only:c_int
  use mpi
  use parallelization,only:setup_parallel,end_parallel
  use exx_rt_state,only:s_exx_rt_state,rt_state_clear
  use exx_ace,only:s_exx_ace,exx_ace_build,exx_ace_apply
  use exx_symmetry,only:s_exx_symmetry_map
  use exx_factor_history,only:s_factor_history
  use exx_spatial,only:spatial_exx_state
  use exx_distributed_gauge,only:s_exx_gauge
  use exx_sparse_orbitals,only:s_sparse_orbitals
  implicit none
  interface
    integer(c_int) function sp_gs_scf_state_revision() bind(C)
      import c_int
    end function
  end interface
  type(s_exx_rt_state)::source,restored,rejected
  complex(8)::orbitals(4,2,1),exact(4,2,1),before(4,2,1),after(4,2,1)
  real(8)::coefficients(-1:1,2:3,0:1)
  integer::unit,ios,status,rank,error,i
  call setup_parallel
  call MPI_Comm_rank(MPI_COMM_WORLD,rank,error)
  call require(sp_gs_scf_state_revision()==5,22)
  orbitals=0d0
  orbitals(1,1,1)=1d0;orbitals(2,2,1)=1d0
  exact=-.2d0*orbitals
  call exx_ace_build(source%ace,orbitals,exact,.37d0,status)
  call require(status==0,1)
  call exx_ace_apply(source%ace,orbitals,before,status)
  call require(status==0,2)
  coefficients=reshape([(real(i+rank,8)/17d0,i=1,size(coefficients))],shape(coefficients))
  allocate(source%isolated_coefficient(-1:1,2:3,0:1))
  source%isolated_coefficient=coefficients
  source%isolated_grid=[3,2,2]
  source%exx_exchange_energy=-.13d0
  source%full_source=orbitals
  source%cached_action=exact
  open(newunit=unit,status='scratch',access='stream',form='unformatted',iostat=ios)
  call require(ios==0,3)
  call scf_io_s_exx_rt_state(unit,.false.,source,ios,1000000_8)
  call require(ios==0,4)
  ! Discard numerical state: restoration must read it, not regenerate exchange.
  call rt_state_clear(source)
  rewind(unit,iostat=ios)
  call require(ios==0,5)
  call scf_io_s_exx_rt_state(unit,.true.,restored,ios,1000000_8)
  call require(ios==0,6)
  call require(allocated(restored%isolated_coefficient),7)
  call require(all(lbound(restored%isolated_coefficient)==[-1,2,0]),8)
  call require(all(restored%isolated_coefficient==coefficients),9)
  call require(all(restored%isolated_grid==[3,2,2]),10)
  call require(restored%exx_exchange_energy==-.13d0,11)
  call require(all(restored%full_source==orbitals).and.all(restored%cached_action==exact),12)
  call require(.not.allocated(restored%isolated_team),13)
  call require(.not.allocated(restored%native_kernel),14)
  call exx_ace_apply(restored%ace,orbitals,after,status)
  call require(status==0.and.all(before==after),15)
  ! Capacity rejection is detached; the successfully restored owner stays intact.
  rewind(unit,iostat=ios)
  call require(ios==0,16)
  call scf_io_s_exx_rt_state(unit,.true.,rejected,ios,2_8)
  call require(ios/=0,17)
  call require(all(restored%isolated_coefficient==coefficients),18)
  rewind(unit,iostat=ios)
  call require(ios==0,19)
  call scf_io_s_exx_rt_state(unit,.true.,rejected,ios,1000000_8)
  call require(ios==0.and.all(rejected%isolated_coefficient==coefficients),20)
  rejected%isolated_coefficient=0d0
  call require(all(restored%isolated_coefficient==coefficients),21)
  close(unit)
  call rt_state_clear(restored)
  call rt_state_clear(rejected)
  if(rank==0)print *,'SCF_EXCHANGE_CODEC_PASS'
  call end_parallel
contains
  subroutine require(ok,code)
    logical,intent(in)::ok
    integer,intent(in)::code
    if(.not.ok)then
      print *,'SCF_EXCHANGE_CODEC_FAIL rank,case: ',rank,code
      call MPI_Abort(MPI_COMM_WORLD,code,error)
    endif
  end subroutine
#include "scf_exchange_codec_test.inc"
end program

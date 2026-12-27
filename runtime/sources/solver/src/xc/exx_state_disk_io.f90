! Numerical exchange state only; owning FFT plans/communicators stay with caller.
module exx_state_disk_io
 use exx_rt_state,only:s_exx_rt_state
 use exx_ace,only:s_exx_ace
 use exx_symmetry,only:s_exx_symmetry_map
 use exx_factor_history,only:s_factor_history
 use exx_spatial,only:spatial_exx_state
 use exx_distributed_gauge,only:s_exx_gauge
 use exx_sparse_orbitals,only:s_sparse_orbitals
 implicit none
 private
 public::exx_state_io
contains
 subroutine exx_state_io(unit,reading,state,ios,limit)
  integer,intent(in)::unit
  logical,intent(in)::reading
  type(s_exx_rt_state),intent(inout)::state
  integer,intent(inout)::ios
  integer(8),intent(in)::limit
  call scf_io_s_exx_rt_state(unit,reading,state,ios,limit)
 end subroutine
#include "exx_state_disk_io.inc"
end module

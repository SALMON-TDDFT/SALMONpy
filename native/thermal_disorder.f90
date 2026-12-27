! Harmonic displacement amplitudes and diagnostics; SI constants, public lengths in Angstrom.
module salmonpy_thermal_disorder
  use iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: sp_thermal_displacement, sp_thermal_modes, sp_thermal_structure_moments, thermal_variance
contains
  real(c_double) function thermal_variance(frequency, temperature, quantum) result(variance)
    real(c_double), intent(in) :: frequency, temperature
    integer(c_int), intent(in) :: quantum
    real(c_double), parameter :: hbar=1.054571817d-34, kb=1.380649d-23, amu=1.66053906660d-27
    real(c_double), parameter :: pi=3.1415926535897932384626433832795d0
    real(c_double) :: omega, x
    omega = 2d0*pi*1d12*frequency
    if (quantum == 1) then
      variance = hbar/(2d0*amu*omega)*1d20
      if (temperature > 0d0) then
        x = hbar*omega/(2d0*kb*temperature)
        variance = variance/tanh(x)
      endif
    else
      variance = (kb/amu)*temperature/omega/omega*1d20
    endif
  end function thermal_variance

  integer(c_int) function sp_thermal_structure_moments(natom, current, reference, moment) bind(c)
    integer(c_int), value :: natom
    real(c_double), intent(in) :: current(3,natom), reference(3,natom)
    real(c_double), intent(out) :: moment(3,3,natom)
    real(c_double) :: u(3)
    integer :: i, j, k
    sp_thermal_structure_moments = 1
    if (natom < 1) return
    do i=1,natom
      do j=1,3
        if (.not. ieee_is_finite(current(j,i))) return
        if (.not. ieee_is_finite(reference(j,i))) return
        u(j) = current(j,i)-reference(j,i)
        if (.not. ieee_is_finite(u(j))) return
      enddo
      do j=1,3
        do k=1,3
          moment(j,k,i) = u(j)*u(k)
          if (.not. ieee_is_finite(moment(j,k,i))) return
        enddo
      enddo
    enddo
    sp_thermal_structure_moments = 0
  end function sp_thermal_structure_moments

  integer(c_int) function sp_thermal_modes(natom, force_matrix, masses, eigenvalues, modes) bind(c)
    integer(c_int), value :: natom
    real(c_double), intent(in) :: force_matrix(3*natom,3*natom), masses(natom)
    real(c_double), intent(out) :: eigenvalues(3*natom), modes(3*natom,3*natom)
    real(c_double), allocatable :: work(:)
    integer, allocatable :: iwork(:)
    real(c_double) :: query(1), scale
    integer :: iquery(1), n, i, j, info, istat, lwork, liwork
    external dsyevd
    sp_thermal_modes = 1
    if (natom < 1) return
    n = 3*natom
    do i=1,natom
      if (.not. ieee_is_finite(masses(i))) return
      if (masses(i) <= 0d0) return
    enddo
    do j=1,n
      do i=1,n
        if (.not. ieee_is_finite(force_matrix(i,j))) return
        if (abs(force_matrix(i,j)-force_matrix(j,i)) > &
            1d-10*max(1d0,abs(force_matrix(i,j)),abs(force_matrix(j,i)))) return
        scale = sqrt(masses((i-1)/3+1))*sqrt(masses((j-1)/3+1))
        modes(i,j) = force_matrix(i,j)/scale
        if (.not. ieee_is_finite(modes(i,j))) return
      enddo
    enddo
    sp_thermal_modes = 4
    call dsyevd('V','U',n,modes,n,eigenvalues,query,-1,iquery,-1,info)
    if (info /= 0) return
    if (.not. ieee_is_finite(query(1))) return
    if (query(1) > real(huge(lwork),c_double)) return
    lwork = int(query(1))
    liwork = iquery(1)
    if (lwork < 1 .or. liwork < 1) return
    allocate(work(lwork),iwork(liwork),stat=istat)
    if (istat /= 0) then
      sp_thermal_modes = 2
      return
    endif
    call dsyevd('V','U',n,modes,n,eigenvalues,work,lwork,iwork,liwork,info)
    if (info /= 0) return
    do i=1,n
      if (.not. ieee_is_finite(eigenvalues(i))) return
      do j=1,n
        if (.not. ieee_is_finite(modes(i,j))) return
      enddo
    enddo
    sp_thermal_modes = 0
  end function sp_thermal_modes

  integer(c_int) function sp_thermal_displacement(natom, nmode, frequencies, masses, &
      modes, coefficients, temperature, quantum, displacement, covariance, actual) bind(c)
    integer(c_int), value :: natom, nmode, quantum
    real(c_double), value :: temperature
    real(c_double), intent(in) :: frequencies(nmode), masses(natom)
    real(c_double), intent(in) :: modes(3,natom,nmode), coefficients(nmode)
    real(c_double), intent(out) :: displacement(3,natom), covariance(3,3,natom), actual(3,3,natom)
    real(c_double), parameter :: hbar=1.054571817d-34, kb=1.380649d-23, amu=1.66053906660d-27
    real(c_double), parameter :: pi=3.1415926535897932384626433832795d0
    real(c_double) :: omega, variance, factor
    integer :: i, j, k, m
    sp_thermal_displacement = 1
    displacement = 0d0
    covariance = 0d0
    actual = 0d0
    if (natom < 1 .or. nmode < 1) return
    if (quantum /= 0 .and. quantum /= 1) return
    if (.not. ieee_is_finite(temperature)) return
    if (temperature < 0d0) return
    do i=1,natom
      if (.not. ieee_is_finite(masses(i))) return
      if (masses(i) <= 0d0) return
    enddo
    do m=1,nmode
      if (.not. ieee_is_finite(frequencies(m))) return
      if (frequencies(m) <= 0d0) return
      if (.not. ieee_is_finite(coefficients(m))) return
      do i=1,natom
        do j=1,3
          if (.not. ieee_is_finite(modes(j,i,m))) return
        enddo
      enddo
    enddo
    sp_thermal_displacement = 4
    do m=1,nmode
      omega = 2d0*pi*1d12*frequencies(m)
      if (.not. ieee_is_finite(omega)) return
      if (omega <= 0d0) return
      variance = thermal_variance(frequencies(m),temperature,quantum)
      if (.not. ieee_is_finite(variance)) return
      do i=1,natom
        factor = variance/masses(i)
        do j=1,3
          displacement(j,i) = displacement(j,i) + sqrt(factor)*coefficients(m)*modes(j,i,m)
          do k=1,3
            covariance(j,k,i) = covariance(j,k,i) + factor*modes(j,i,m)*modes(k,i,m)
          enddo
        enddo
      enddo
    enddo
    do i=1,natom
      do j=1,3
        if (.not. ieee_is_finite(displacement(j,i))) return
        do k=1,3
          actual(j,k,i) = displacement(j,i)*displacement(k,i)
          if (.not. ieee_is_finite(covariance(j,k,i))) return
          if (.not. ieee_is_finite(actual(j,k,i))) return
        enddo
      enddo
    enddo
    sp_thermal_displacement = 0
  end function sp_thermal_displacement
end module salmonpy_thermal_disorder

! SDM preparation. Stateless numerical kernels; scalar IEEE inquiries only.
module salmonpy_thermal_sdm
  use iso_c_binding
  use salmonpy_thermal_disorder, only: thermal_variance
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: sp_sdm_gauge, sp_sdm_signs, sp_sdm_features, sp_sdm_displace
contains
  logical function finite_complex(value)
    complex(c_double_complex), intent(in) :: value
    finite_complex = ieee_is_finite(real(value,c_double)) .and. ieee_is_finite(aimag(value))
  end function finite_complex

  integer(c_int) function sp_sdm_gauge(n, frequency, modes, reference, use_reference, &
      tolerance, aligned, metrics) bind(c)
    integer(c_int), value :: n, use_reference
    real(c_double), value :: tolerance
    real(c_double), intent(in) :: frequency(n)
    complex(c_double_complex), intent(in) :: modes(n,n), reference(n,n)
    complex(c_double_complex), intent(out) :: aligned(n,n)
    real(c_double), intent(out) :: metrics(3)
    complex(c_double_complex), allocatable :: projector(:,:), candidate(:), best(:), &
      block(:,:), overlap(:,:), left(:,:), right(:,:), work(:), vector(:)
    real(c_double), allocatable :: singular(:), rwork(:)
    complex(c_double_complex) :: value, query(1), phase
    real(c_double) :: length, best_length, residual
    integer :: first, last, d, i, j, k, p, q, pass, pivot, info, stat, lwork
    external zgesvd
    sp_sdm_gauge = 1
    metrics = 0d0
    if (n < 1 .or. (use_reference /= 0 .and. use_reference /= 1)) return
    if (.not. ieee_is_finite(tolerance)) return
    if (tolerance < 0d0) return
    do i=1,n
      if (.not. ieee_is_finite(frequency(i))) return
      if (i > 1) then
        if (frequency(i) < frequency(i-1)) return
      endif
      do j=1,n
        if (.not. finite_complex(modes(i,j))) return
        if (.not. finite_complex(reference(i,j))) return
      enddo
    enddo
    do j=1,n
      do k=1,n
        value = dot_product(modes(:,j),modes(:,k))
        if (j == k) value = value-1d0
        if (abs(value) > 1d-10) return
        if (use_reference == 1) then
          value = dot_product(reference(:,j),reference(:,k))
          if (j == k) value = value-1d0
          if (abs(value) > 1d-10) return
        endif
      enddo
    enddo
    sp_sdm_gauge = 2
    allocate(projector(n,n),candidate(n),best(n),vector(n),stat=stat)
    if (stat /= 0) return
    aligned = cmplx(0d0,0d0,c_double_complex)
    first = 1
    do while (first <= n)
      last = first
      do while (last < n)
        if (frequency(last+1)-frequency(first) > tolerance) exit
        last = last+1
      enddo
      d = last-first+1
      ! A deterministic frame from the subspace projector, invariant under
      ! arbitrary unitary changes of the input degenerate eigenvectors.
      projector = matmul(modes(:,first:last),transpose(conjg(modes(:,first:last))))
      do j=first,last
        best_length = -1d0
        do p=1,n
          candidate = projector(:,p)
          do pass=1,2
            do k=first,j-1
              candidate = candidate-aligned(:,k)*dot_product(aligned(:,k),candidate)
            enddo
          enddo
          length = real(dot_product(candidate,candidate),c_double)
          if (length > best_length+1d-12) then
            best_length = length
            best = candidate
            pivot = p
          endif
        enddo
        sp_sdm_gauge = 4
        if (best_length <= 1d-20 .or. .not. ieee_is_finite(best_length)) return
        aligned(:,j) = best/sqrt(best_length)
        phase = aligned(pivot,j)/abs(aligned(pivot,j))
        aligned(:,j) = aligned(:,j)*conjg(phase)
      enddo
      if (use_reference == 1) then
        sp_sdm_gauge = 2
        allocate(block(n,d),overlap(d,d),left(d,d),right(d,d),singular(d),rwork(max(1,5*d)),stat=stat)
        if (stat /= 0) return
        block = aligned(:,first:last)
        overlap = matmul(transpose(conjg(block)),reference(:,first:last))
        call zgesvd('A','A',d,d,overlap,d,singular,left,d,right,d,query,-1,rwork,info)
        sp_sdm_gauge = 4
        if (info /= 0 .or. .not. finite_complex(query(1))) return
        if (real(query(1),c_double) > real(huge(lwork),c_double)) return
        lwork = max(1,int(real(query(1),c_double)))
        allocate(work(lwork),stat=stat)
        if (stat /= 0) then
          sp_sdm_gauge = 2
          return
        endif
        call zgesvd('A','A',d,d,overlap,d,singular,left,d,right,d,work,lwork,rwork,info)
        if (info /= 0) return
        aligned(:,first:last) = matmul(block,matmul(left,right))
        deallocate(block,overlap,left,right,singular,rwork,work)
      endif
      first = last+1
    enddo
    metrics = 0d0
    do j=1,n
      vector = cmplx(0d0,0d0,c_double_complex)
      do k=1,n
        value = dot_product(modes(:,k),aligned(:,j))
        vector = vector + modes(:,k)*frequency(k)*value
        value = dot_product(aligned(:,j),aligned(:,k))
        if (j == k) value = value-1d0
        metrics(1) = max(metrics(1),abs(value))
      enddo
      vector = vector-frequency(j)*aligned(:,j)
      residual = sqrt(real(dot_product(vector,vector),c_double))
      metrics(2) = max(metrics(2),residual)
      if (use_reference == 1) metrics(3) = metrics(3)+sum(abs(aligned(:,j)-reference(:,j))**2)
      do i=1,n
        if (.not. finite_complex(aligned(i,j))) return
      enddo
    enddo
    metrics(3) = sqrt(metrics(3))
    do i=1,3
      if (.not. ieee_is_finite(metrics(i))) return
    enddo
    sp_sdm_gauge = 0
  end function sp_sdm_gauge

  integer(c_int) function sp_sdm_features(n, frequency, modes, qpoint, positions, reference, &
      use_reference, tolerance, temperature, quantum, aligned, features, metrics) bind(c)
    integer(c_int), value :: n, use_reference, quantum
    real(c_double), value :: tolerance, temperature
    real(c_double), intent(in) :: frequency(n), qpoint(3), positions(3,n/3)
    complex(c_double_complex), intent(in) :: modes(n,n), reference(n,n)
    complex(c_double_complex), intent(out) :: aligned(n,n), features(n,n)
    real(c_double), intent(out) :: metrics(3)
    complex(c_double_complex), allocatable :: periodic(:,:)
    complex(c_double_complex) :: phase
    real(c_double) :: angle, variance
    real(c_double), parameter :: pi=3.1415926535897932384626433832795d0
    integer :: i, j, k, stat
    sp_sdm_features = 1
    if (n < 3 .or. modulo(n,3) /= 0) return
    if (quantum /= 0 .and. quantum /= 1) return
    if (.not. ieee_is_finite(temperature)) return
    if (temperature < 0d0) return
    do k=1,3
      if (.not. ieee_is_finite(qpoint(k))) return
      do i=1,n/3
        if (.not. ieee_is_finite(positions(k,i))) return
      enddo
    enddo
    do j=1,n
      if (.not. ieee_is_finite(frequency(j))) return
      if (frequency(j) <= 0d0) return
    enddo
    sp_sdm_features = 2
    allocate(periodic(n,n),stat=stat)
    if (stat /= 0) return
    do i=1,n
      angle = 2d0*pi*dot_product(qpoint,positions(:,(i-1)/3+1))
      phase = cmplx(cos(angle),sin(angle),c_double_complex)
      periodic(i,:) = modes(i,:)*phase
    enddo
    sp_sdm_features = sp_sdm_gauge(n,frequency,periodic,reference,use_reference,tolerance,aligned,metrics)
    if (sp_sdm_features /= 0) return
    sp_sdm_features = 4
    do j=1,n
      variance = thermal_variance(frequency(j),temperature,quantum)
      if (.not. ieee_is_finite(variance) .or. variance < 0d0) return
      features(:,j) = aligned(:,j)*sqrt(variance)
      do i=1,n
        if (.not. finite_complex(features(i,j))) return
      enddo
    enddo
    sp_sdm_features = 0
  end function sp_sdm_features

  integer(c_int) function sp_sdm_displace(n, nq, ncell, ns, qpoints, features, signs, &
      lattice_positions, primitive_index, masses, full_tensor, displacement, tensor_b, tensor_sample, stats) bind(c)
    integer(c_int), value :: n, nq, ncell, ns
    real(c_double), intent(in) :: qpoints(3,nq), lattice_positions(3,ns), masses(n/3), full_tensor(3,3,ns)
    complex(c_double_complex), intent(in) :: features(n,n,nq)
    integer(c_int), intent(in) :: signs(n,nq), primitive_index(ns)
    real(c_double), intent(out) :: displacement(3,ns), tensor_b(3,3,n/3), tensor_sample(3,3,n/3), stats(2)
    real(c_double), allocatable :: target(:,:,:)
    integer, allocatable :: counts(:)
    real(c_double) :: angle, normalization, trace_full, trace_b, error, scale
    real(c_double), parameter :: pi=3.1415926535897932384626433832795d0
    complex(c_double_complex) :: phase
    integer :: s, i, a, b, j, q, stat
    sp_sdm_displace = 1
    if (n < 3 .or. modulo(n,3) /= 0 .or. nq < 1 .or. ncell < 1 .or. ns < 1) return
    do i=1,n/3
      if (.not. ieee_is_finite(masses(i))) return
      if (masses(i) <= 0d0) return
    enddo
    do q=1,nq
      do a=1,3
        if (.not. ieee_is_finite(qpoints(a,q))) return
      enddo
      do j=1,n
        if (abs(signs(j,q)) /= 1) return
        do i=1,n
          if (.not. finite_complex(features(i,j,q))) return
        enddo
      enddo
    enddo
    do s=1,ns
      if (primitive_index(s) < 1 .or. primitive_index(s) > n/3) return
      do a=1,3
        if (.not. ieee_is_finite(lattice_positions(a,s))) return
        do b=1,3
          if (.not. ieee_is_finite(full_tensor(a,b,s))) return
        enddo
      enddo
    enddo
    sp_sdm_displace = 2
    allocate(target(3,3,n/3),counts(n/3),stat=stat)
    if (stat /= 0) return
    displacement = 0d0
    tensor_b = 0d0
    tensor_sample = 0d0
    target = 0d0
    counts = 0
    do s=1,ns
      i = primitive_index(s)
      counts(i) = counts(i)+1
      target(:,:,i) = target(:,:,i)+full_tensor(:,:,s)/real(ncell,c_double)
      normalization = 2d0/sqrt(real(ncell,c_double)*masses(i))
      do q=1,nq
        angle = 2d0*pi*dot_product(qpoints(:,q),lattice_positions(:,s))
        phase = cmplx(cos(angle),sin(angle),c_double_complex)
        do a=1,3
          do j=1,n
            displacement(a,s) = displacement(a,s)+normalization* &
              real(phase*features(3*(i-1)+a,j,q),c_double)*real(signs(j,q),c_double)
          enddo
        enddo
      enddo
      do a=1,3
        do b=1,3
          tensor_sample(a,b,i) = tensor_sample(a,b,i)+displacement(a,s)*displacement(b,s)/real(ncell,c_double)
        enddo
      enddo
    enddo
    do i=1,n/3
      if (counts(i) /= ncell) then
        sp_sdm_displace = 1
        return
      endif
      do a=1,3
        do b=1,3
          do q=1,nq
            do j=1,n
              tensor_b(a,b,i) = tensor_b(a,b,i)+2d0/real(ncell,c_double)/masses(i)* &
                real(conjg(features(3*(i-1)+a,j,q))*features(3*(i-1)+b,j,q),c_double)
            enddo
          enddo
        enddo
      enddo
    enddo
    trace_full = 0d0
    trace_b = 0d0
    do i=1,n/3
      do a=1,3
        trace_full = trace_full+target(a,a,i)
        trace_b = trace_b+tensor_b(a,a,i)
      enddo
    enddo
    stats = 0d0
    if (trace_full > 0d0) stats(1) = (trace_full-trace_b)/trace_full
    error = sum((tensor_sample-tensor_b)**2)
    scale = sum(tensor_b**2)
    if (scale > 0d0) stats(2) = sqrt(error/scale)
    sp_sdm_displace = 4
    do s=1,ns
      do a=1,3
        if (.not. ieee_is_finite(displacement(a,s))) return
      enddo
    enddo
    do i=1,n/3
      do a=1,3
        do b=1,3
          if (.not. ieee_is_finite(tensor_b(a,b,i))) return
          if (.not. ieee_is_finite(tensor_sample(a,b,i))) return
        enddo
      enddo
    enddo
    do i=1,2
      if (.not. ieee_is_finite(stats(i))) return
    enddo
    sp_sdm_displace = 0
  end function sp_sdm_displace

  real(c_double) function objective(n, numerator, denominator)
    integer, intent(in) :: n
    real(c_double), intent(in) :: numerator(n,n), denominator(n,n)
    objective = sum(abs(numerator)/denominator)
  end function objective

  integer(c_int) function sp_sdm_signs(n, nq, features, denominator_floor, seed, max_sweeps, signs, stats) bind(c)
    integer(c_int), value :: n, nq, max_sweeps
    integer(c_int64_t), value :: seed
    real(c_double), value :: denominator_floor
    complex(c_double_complex), intent(in) :: features(n,n,nq)
    integer(c_int), intent(out) :: signs(n,nq)
    real(c_double), intent(out) :: stats(5)
    real(c_double), allocatable :: numerator(:,:), denominator(:,:), delta(:,:)
    real(c_double) :: value, cost, trial, scale
    integer(c_int64_t) :: state
    integer :: a, b, j, k, q, sweep, changes, stat
    sp_sdm_signs = 1
    stats = 0d0
    if (n < 1 .or. nq < 1 .or. max_sweeps < 0 .or. seed < 0) return
    if (.not. ieee_is_finite(denominator_floor)) return
    if (denominator_floor <= 0d0 .or. denominator_floor > 1d0) return
    do q=1,nq
      do j=1,n
        do a=1,n
          if (.not. finite_complex(features(a,j,q))) return
        enddo
      enddo
    enddo
    sp_sdm_signs = 2
    allocate(numerator(n,n),denominator(n,n),delta(n,n),stat=stat)
    if (stat /= 0) return
    ! Seeded row selection from sign classes (global antithetic pairs identified
    ! by fixing the first branch +1). No process-global RNG state is touched.
    state = modulo(seed,2147483646_c_int64_t)+1_c_int64_t
    signs = 1_c_int
    do q=1,nq
      do j=2,n
        state = modulo(16807_c_int64_t*state,2147483647_c_int64_t)
        if (btest(state,15)) signs(j,q) = -1_c_int
      enddo
    enddo
    numerator = 0d0
    denominator = 0d0
    do q=1,nq
      do a=1,n
        do b=1,n
          do j=1,n
            denominator(a,b) = denominator(a,b)+real(conjg(features(a,j,q))*features(b,j,q),c_double)
            do k=j+1,n
              numerator(a,b) = numerator(a,b)+real(conjg(features(a,j,q))*features(b,k,q),c_double)* &
                real(signs(j,q)*signs(k,q),c_double)
            enddo
          enddo
        enddo
      enddo
    enddo
    sp_sdm_signs = 4
    scale = maxval(abs(denominator))
    if (.not. ieee_is_finite(scale)) return
    if (scale == 0d0) then
      sp_sdm_signs = 0
      return
    endif
    stats(5) = real(count(abs(denominator) <= denominator_floor*scale),c_double)
    denominator = max(abs(denominator),denominator_floor*scale)
    cost = objective(n,numerator,denominator)
    if (.not. ieee_is_finite(cost)) return
    stats(1) = cost
    do sweep=1,max_sweeps
      changes = 0
      do q=1,nq
        do j=2,n
          delta = 0d0
          do a=1,n
            do b=1,n
              value = 0d0
              do k=1,j-1
                value = value+real(conjg(features(a,k,q))*features(b,j,q),c_double)*real(signs(k,q),c_double)
              enddo
              do k=j+1,n
                value = value+real(conjg(features(a,j,q))*features(b,k,q),c_double)*real(signs(k,q),c_double)
              enddo
              delta(a,b) = -2d0*real(signs(j,q),c_double)*value
            enddo
          enddo
          trial = objective(n,numerator+delta,denominator)
          if (.not. ieee_is_finite(trial)) return
          if (trial < cost-1d-12*max(1d0,cost)) then
            signs(j,q) = -signs(j,q)
            numerator = numerator+delta
            cost = trial
            changes = changes+1
          endif
        enddo
      enddo
      stats(3) = real(sweep,c_double)
      stats(4) = stats(4)+real(changes,c_double)
      if (changes == 0) exit
    enddo
    stats(2) = cost
    sp_sdm_signs = 0
  end function sp_sdm_signs
end module salmonpy_thermal_sdm

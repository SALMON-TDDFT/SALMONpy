! Adaptively compressed exchange: fixed occupied source state, arbitrary targets.
module exx_ace
  use iso_c_binding, only: c_double,c_double_complex
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  ! Dynamic scope of the calling MPI main thread, never part of an ACE cache.
  logical,public,save :: ace_checked_step=.false.
  ! Per checked attempt on the serialized MPI caller. Never part of saved state.
  integer,save :: spectra=0,nearby=0,near_rejected=0,unavailable=0
!$omp threadprivate(ace_checked_step,spectra,nearby,near_rejected,unavailable)
  public :: ace_spectrum_reset,ace_spectrum_note,ace_spectrum_report
  public :: ace_sketch,ace_probes
  public :: exx_ace_scf_mix,exx_ace_action_residual
  public :: s_exx_ace,exx_ace_build,exx_ace_apply,exx_ace_average,exx_ace_clear,exx_ace_ready
  ! Spatial peers must share orbital/k dimensions, dv and collective call order.
  ! The callback sums a small matrix in place; grid rows are never gathered.
  abstract interface
    subroutine blas_thread_control(requested,state)
      implicit none
      integer,intent(in) :: requested
      integer,intent(inout) :: state(3)
    end subroutine
    subroutine grid_sum(matrix)
      import c_double_complex
      implicit none
      complex(c_double_complex),intent(inout) :: matrix(:,:)
    end subroutine
  end interface
  type s_exx_ace
    complex(c_double_complex),allocatable :: factors(:,:,:)
    real(c_double) :: dv=0d0,condition=0d0
    ! Exact-nonzero W and A=V/sqrt(e) with A A^H=(-U^H W dv)^-1.
    logical :: packed=.false.
    ! No BLACS context is retained: ordinary assignment safely copies this state.
    logical :: metric_distributed=.false.
    integer :: metric_comm=0,metric_order=0
    integer,allocatable :: metric_rows(:),metric_cols(:)
    integer :: grid_rows=0
    integer,allocatable :: offset(:),row(:)
    complex(c_double_complex),allocatable :: values(:),metric_factor(:,:)
  end type
contains
  subroutine ace_spectrum_reset()
    spectra=0;nearby=0;near_rejected=0;unavailable=0
  end subroutine

  subroutine ace_spectrum_note(low,high)
    real(8),intent(in)::low,high
    real(8)::boundary
    if(.not.ieee_is_finite(low).or..not.ieee_is_finite(high))then
      unavailable=unavailable+1
      return
    endif
    if(high<=0)then
      unavailable=unavailable+1
      return
    endif
    spectra=spectra+1
    if(low<0)return
    ! Same experimental band as the boundary probe; no division or change to acceptance.
    boundary=1d-12*high
    if(abs(low-boundary)<=8*epsilon(1d0)*high)then
      nearby=nearby+1
      if(low<=boundary)near_rejected=near_rejected+1
    endif
  end subroutine

  subroutine ace_spectrum_report(attempt,rank,status)
    use iso_fortran_env,only:error_unit
    integer,intent(in)::attempt,rank,status
    integer::ios
    if(spectra==0.and.unavailable==0)return
    write(error_unit,'(a,7(a,i0))',iostat=ios)'ACE spectrum',' attempt=',attempt,' rank=',rank,' status=',status, &
      ' evaluated=',spectra,' near=',nearby,' near_rejected=',near_rejected,' unavailable=',unavailable
    call ace_spectrum_reset()
  end subroutine

  subroutine ace_probes(p,first)
    use iso_fortran_env,only:int64
    complex(8),intent(out)::p(:,:)
    integer,intent(in)::first
    integer(int64)::seed
    integer::n,i,k
    real(8)::a,b
    n=size(p,1)
    ! Park-Miller, fixed global column order including uneven ownership.
    seed=20261217_int64
    do i=1,first+n-1
      do k=1,2
        seed=mod(16807_int64*seed,2147483647_int64)
        a=real(seed,8)/2147483647d0-.5d0
        seed=mod(16807_int64*seed,2147483647_int64)
        b=real(seed,8)/2147483647d0-.5d0
        if(i>=first)p(i-first+1,k)=cmplx(a,b,8)
      enddo
    enddo
  end subroutine

  ! Only the serialized checked RT entry opens this scope. Never consume the
  ! solver RNG or change factor acceptance based on a two-probe estimate.
  subroutine ace_sketch(f,u,w,dv,first,report,sum_grid,sum_columns)
    use iso_fortran_env,only:error_unit
    complex(8),intent(in)::f(:,:),u(:,:),w(:,:)
    real(8),intent(in)::dv
    integer,intent(in)::first
    logical,intent(in)::report
    procedure(grid_sum),optional::sum_grid,sum_columns
    complex(8),allocatable::p(:,:),proj(:,:),gram(:,:),action(:,:)
    complex(8)::energy(2,1),d
    integer::m,n,i,j,k,ios
    real(8)::score(4)
    m=size(f,1);n=size(f,2)
    allocate(p(n,2),proj(m,6),gram(n,5),action(m+1,2))
    call ace_probes(p,first)
    proj(:,1:2)=matmul(f,p)
    proj(:,3:4)=matmul(u,p)
    proj(:,5:6)=matmul(w,p)
    if(present(sum_columns).and.m>0)call sum_columns(proj)
    gram=0
    do j=1,n
      do k=1,4
        gram(j,k)=dot_product(f(:,j),proj(:,k))
      enddo
      gram(j,5)=dot_product(f(:,j),f(:,j))
    enddo
    if(present(sum_grid).and.n>0)call sum_grid(gram)
    action=0
    action(:m,:)=dv*matmul(f,gram(:,3:4))
    do k=1,2
      do j=1,n
        d=gram(j,5)*p(j,k)
        action(m+1,k)=action(m+1,k)+cmplx(abs(gram(j,k)-d)**2,abs(d)**2,8)
      enddo
    enddo
    if(present(sum_columns))call sum_columns(action)
    do k=1,2
      energy(k,1)=cmplx(sum(abs(action(:m,k)+proj(:,4+k))**2),sum(abs(proj(:,4+k))**2),8)
    enddo
    if(present(sum_grid))call sum_grid(energy)
    if(.not.report)return
    do i=1,2
      d=sum(action(m+1,:))
      if(i==2)d=sum(energy)
      score(2*i-1)=real(d,8)
      score(2*i)=aimag(d)
    enddo
    do i=1,4
      if(.not.ieee_is_finite(score(i)).or.score(i)<0)then
        write(error_unit,'(a)',iostat=ios)'ACE sketch unavailable: nonfinite energy'
        return
      endif
    enddo
    if(score(2)==0.or.score(4)==0)then
      write(error_unit,'(a)',iostat=ios)'ACE sketch unavailable: zero reference'
      return
    endif
    write(error_unit,'(a,es23.15,a,es23.15)',iostat=ios)'ACE sketch offdiag=',sqrt(score(1))/sqrt(score(2)), &
      ' residual=',sqrt(score(3))/sqrt(score(4))
  end subroutine

  subroutine exx_ace_action_residual(left,right,target,residual,ierr)
    type(s_exx_ace),intent(in)::left,right
    complex(c_double_complex),intent(in)::target(:,:,:)
    real(c_double),intent(out)::residual
    integer,intent(out)::ierr
    complex(c_double_complex),allocatable::a(:,:,:),b(:,:,:)
    real(c_double)::scale,den
    residual=huge(1d0);ierr=1
    allocate(a(size(target,1),size(target,2),size(target,3)),b(size(target,1),size(target,2),size(target,3)))
    call exx_ace_apply(left,target,a,ierr)
    if(ierr/=0)return
    call exx_ace_apply(right,target,b,ierr)
    if(ierr/=0)return
    scale=max(maxval(abs(a)),maxval(abs(b)),tiny(1d0))
    a=a/scale;b=b/scale
    den=sqrt(sum(abs(a)**2))
    residual=sqrt(sum(abs(a-b)**2))/max(den,tiny(1d0))
    if(.not.ieee_is_finite(residual))then
      ierr=1;return
    endif
    ierr=0
  end subroutine

  subroutine exx_ace_scf_mix(history,physical,target,alpha,mixed,residual,ierr)
    type(s_exx_ace),intent(in)::history,physical
    complex(c_double_complex),intent(in)::target(:,:,:)
    real(c_double),intent(in)::alpha
    type(s_exx_ace),intent(out)::mixed
    real(c_double),intent(out)::residual
    integer,intent(out)::ierr
    complex(c_double_complex),allocatable::old(:,:,:),now(:,:,:)
    residual=huge(1d0);ierr=1
    if(.not.ieee_is_finite(alpha))return
    if(alpha<=0d0.or.alpha>1d0)return
    if(.not.exx_ace_ready(physical))return
    if(.not.exx_ace_ready(history))then
      mixed=physical;ierr=0;return
    endif
    call exx_ace_action_residual(physical,history,target,residual,ierr)
    if(ierr/=0)return
    allocate(old(size(target,1),size(target,2),size(target,3)),now(size(target,1),size(target,2),size(target,3)))
    call exx_ace_apply(history,target,old,ierr)
    if(ierr/=0)return
    call exx_ace_apply(physical,target,now,ierr)
    if(ierr/=0)return
    now=(1d0-alpha)*old+alpha*now
    call exx_ace_build(mixed,target,now,physical%dv,ierr)
  end subroutine

  ! Scalar temporaries avoid the array IEEE-expression crash seen with frtpx.
  logical function finite_orbitals(values) result(finite)
    implicit none
    complex(c_double_complex),intent(in) :: values(:,:,:)
    real(c_double) :: component
    integer :: i,j,k
    finite=.false.
    do k=1,size(values,3)
    do j=1,size(values,2)
      do i=1,size(values,1)
        component=real(values(i,j,k),c_double)
        if(.not.ieee_is_finite(component))return
        component=aimag(values(i,j,k))
        if(.not.ieee_is_finite(component))return
      enddo
    enddo
    enddo
    finite=.true.
  end function

  ! Scalar temporaries avoid the array IEEE-expression crash seen with frtpx.
  recursive logical function finite_matrix(values) result(finite)
    implicit none
    complex(c_double_complex),intent(in) :: values(:,:)
    real(c_double) :: component
    integer :: i,j
    finite=.false.
    do j=1,size(values,2)
      do i=1,size(values,1)
        component=real(values(i,j),c_double)
        if(.not.ieee_is_finite(component))return
        component=aimag(values(i,j))
        if(.not.ieee_is_finite(component))return
      enddo
    enddo
    finite=.true.
  end function

  subroutine exx_ace_clear(ace)
    implicit none
    type(s_exx_ace),intent(inout) :: ace
    type(s_exx_ace) :: empty
    ace=empty
  end subroutine

  logical function exx_ace_ready(ace)
    implicit none
    type(s_exx_ace),intent(in) :: ace
    exx_ace_ready=allocated(ace%factors)
    if(ace%packed)exx_ace_ready=allocated(ace%values).and.allocated(ace%metric_factor).and. &
      allocated(ace%offset).and.allocated(ace%row)
  end function

  subroutine exx_ace_average(left,right,average,ierr)
    implicit none
    type(s_exx_ace),intent(in) :: left,right
    type(s_exx_ace),intent(out) :: average
    integer,intent(out) :: ierr
    integer :: ng,nl,nr,nk
    ierr=1
    if(.not.allocated(left%factors).or..not.allocated(right%factors))return
    ng=size(left%factors,1);nl=size(left%factors,2);nk=size(left%factors,3);nr=size(right%factors,2)
    if(size(right%factors,1)/=ng.or.size(right%factors,3)/=nk.or.left%dv/=right%dv)return
    allocate(average%factors(ng,nl+nr,nk))
    average%factors(:,:nl,:)=left%factors/sqrt(2d0)
    average%factors(:,nl+1:,:)=right%factors/sqrt(2d0)
    average%dv=left%dv
    ! This representation applies (K_left+K_right)/2, not an average of orbitals.
    average%condition=max(left%condition,right%condition)
    ierr=0
  end subroutine

  ! Only the MPI caller changes the library scope. OpenMP BLAS may use a
  ! different runtime, so verify the actual team before concurrent GEMMs.
  subroutine ace_team(nk,spatial,control,workers,state)
!$  use omp_lib, only: omp_get_max_threads,omp_in_parallel
    integer,intent(in) :: nk
    logical,intent(in) :: spatial
    procedure(blas_thread_control),optional :: control
    integer,intent(out) :: workers,state(3)
    workers=1;state=0
    if(.not.present(control))return
!$  if(omp_in_parallel())return
!$  workers=min(nk,omp_get_max_threads())
    ! -1 asks the provider for single-thread operations. Only -2 permits a
    ! concurrent team with a read-only query on each worker. Keep other
    ! providers on their existing serial-k path.
    call control(-1,state)
    if(spatial.or.state(3)/=-2)workers=1
  end subroutine

  subroutine exx_ace_build(ace,u,w,dv,ierr,sum_grid,thread_control,spectrum_owner)
!$  use omp_lib,only:omp_get_thread_num,omp_get_num_threads
    implicit none
    type(s_exx_ace),intent(inout) :: ace
    complex(c_double_complex),intent(in) :: u(:,:,:),w(:,:,:)
    real(c_double),intent(in) :: dv
    integer,intent(out) :: ierr
    procedure(grid_sum),optional :: sum_grid
    procedure(blas_thread_control),optional :: thread_control
    logical,optional,intent(in)::spectrum_owner
    complex(c_double_complex) :: check(1,1)
    complex(c_double_complex),allocatable :: metric(:,:),work(:)
    real(c_double),allocatable :: e(:),rwork(:)
    integer :: n,ng,nk,ik,workers,thread_state(3),probe(3)
    integer,allocatable :: errors(:)
    integer :: first,stride
    logical :: unsafe,record
    real(c_double) :: condition
    real(c_double),allocatable :: conditions(:),bounds(:,:)
    ierr=1
    call exx_ace_clear(ace)
    check=0d0
    if(any(shape(u)/=shape(w)).or.dv<=0.or..not.ieee_is_finite(dv))check=1d0
    if(.not.finite_orbitals(u))check=1d0
    if(.not.finite_orbitals(w))check=1d0
    ng=size(u,1);n=size(u,2);nk=size(u,3)
    if(min(n,nk)<1)check=1d0
    if(ng<1.and..not.present(sum_grid))check=1d0
    if(present(sum_grid))call sum_grid(check)
    if(real(check(1,1))/=0d0)return
    allocate(ace%factors(ng,n,nk),conditions(nk),errors(nk),bounds(2,nk))
    ace%dv=dv;ace%condition=0d0
    call ace_team(nk,present(sum_grid),thread_control,workers,thread_state)
    unsafe=.false.
    !$omp parallel if(workers>1) num_threads(workers) private(metric,work,e,rwork,probe,ik,first,stride)
    if(thread_state(3)==-2.and.present(thread_control))then
      call thread_control(-2,probe)
      if(probe(1)==0)then
        !$omp atomic write
        unsafe=.true.
      endif
    endif
    !$omp barrier
    allocate(metric(n,n),work(max(1,2*n)),e(n),rwork(max(1,3*n-2)))
    ! Foreign BLAS workers with independent thread limits must stay idle.
    first=1;stride=1
!$  first=omp_get_thread_num()+1;stride=omp_get_num_threads()
    if(unsafe)then
      if(first/=1)first=nk+1
      stride=1
    endif
    do ik=first,nk,stride
      call build_one(u(:,:,ik),w(:,:,ik),ace%factors(:,:,ik),ng,n,dv,metric,work,e,rwork, &
        conditions(ik),errors(ik),bounds(:,ik),sum_grid)
      if(present(sum_grid).and.(errors(ik)==1.or.errors(ik)==3))exit
    enddo
    deallocate(metric,work,e,rwork)
    !$omp end parallel
    if(present(thread_control))call thread_control(0,thread_state)
    ! Replay checked observations on the caller in original k order, stopping
    ! at the first rejected k, even when later local blocks finished first.
    record=ace_checked_step
    if(present(spectrum_owner))record=record.and.spectrum_owner
    condition=0d0
    do ik=1,nk
      if(record.and.errors(ik)/=1.and.errors(ik)/=2)call ace_spectrum_note(bounds(1,ik),bounds(2,ik))
      if(errors(ik)==1.or.errors(ik)==3)then
        deallocate(ace%factors)
        return
      endif
      condition=max(condition,conditions(ik))
    enddo
    if(ace_checked_step)then
      do ik=1,nk
        call ace_sketch(ace%factors(:,:,ik),u(:,:,ik),w(:,:,ik),dv,1,.true.,sum_grid)
      enddo
    endif
    ace%condition=condition;ierr=0
  end subroutine

    ! Status 0 accepted, 1 invalid input/solve, 2 zero action, 3 rejected spectrum.
  recursive subroutine build_one(u,w,factors,ng,n,dv,metric,work,e,rwork,kcondition,error,bounds,reduce_grid)
    implicit none
    integer,intent(in) :: ng,n
    real(c_double),intent(in) :: dv
    complex(c_double_complex),intent(in) :: u(ng,n),w(ng,n)
    complex(c_double_complex),intent(out) :: factors(ng,n)
    real(c_double),intent(out) :: bounds(2)
    complex(c_double_complex),parameter :: one=(1d0,0d0),zero=(0d0,0d0)
    external :: zgemm,zheev
    complex(c_double_complex),intent(inout) :: metric(:,:),work(:)
    real(c_double),intent(inout) :: e(:),rwork(:)
    real(c_double),intent(out) :: kcondition
    integer,intent(out) :: error
    procedure(grid_sum),optional :: reduce_grid
    complex(c_double_complex) :: nonzero(1,1)
    real(c_double) :: norm
    integer :: column,lapack_status
    bounds=0d0;error=1;nonzero=0d0;kcondition=0d0
    if(any(w/=zero))nonzero=1d0
    if(present(reduce_grid))call reduce_grid(nonzero)
    if(real(nonzero(1,1))==0d0)then
      factors=zero;error=2
      return
    endif
    metric=zero
    if(ng>0)call zgemm('C','N',n,n,ng,-one*dv,u(1,1),ng,w(1,1),ng,zero,metric(1,1),n)
    if(present(reduce_grid))call reduce_grid(metric)
    if(.not.finite_matrix(metric))return
    norm=sqrt(sum(abs(metric)**2))
    if(norm==0d0.or.sqrt(sum(abs(metric-transpose(conjg(metric)))**2))>1d-10*norm)return
    metric=.5d0*(metric+transpose(conjg(metric)))
    call zheev('V','U',n,metric,n,e,work,size(work),rwork,lapack_status)
    if(lapack_status/=0)return
    bounds=[e(1),e(n)];error=3
    if(e(n)<=0.or.e(1)<=1d-12*e(n))return
    kcondition=e(n)/e(1)
    do column=1,n
      metric(:,column)=metric(:,column)/sqrt(e(column))
    enddo
    if(ng>0)call zgemm('N','N',ng,n,n,one,w(1,1),ng,metric(1,1),n,zero,factors(1,1),ng)
    error=0
  end subroutine

  subroutine exx_ace_apply(ace,target,action,ierr,sum_grid,thread_control)
!$  use omp_lib,only:omp_get_thread_num,omp_get_num_threads
    implicit none
    type(s_exx_ace),intent(in) :: ace
    complex(c_double_complex),intent(in) :: target(:,:,:)
    complex(c_double_complex),intent(out) :: action(:,:,:)
    integer,intent(out) :: ierr
    procedure(grid_sum),optional :: sum_grid
    procedure(blas_thread_control),optional :: thread_control
    complex(c_double_complex) :: check(1,1)
    complex(c_double_complex),allocatable :: overlap(:,:)
    complex(c_double_complex),parameter :: zero=(0d0,0d0)
    integer :: ng,no,nt,nk,ik,workers,thread_state(3),probe(3)
    integer :: first,stride
    logical :: unsafe
    ierr=1;action=zero
    check=0d0
    if(.not.allocated(ace%factors))check=1d0
    if(present(sum_grid))call sum_grid(check)
    if(real(check(1,1))/=0d0)return
    ng=size(ace%factors,1);no=size(ace%factors,2);nk=size(ace%factors,3);nt=size(target,2)
    check=0d0
    if(size(target,1)/=ng.or.size(target,3)/=nk.or.nt<1.or.any(shape(target)/=shape(action)))check=1d0
    if(.not.finite_orbitals(target))check=1d0
    if(.not.finite_orbitals(ace%factors))check=1d0
    if(present(sum_grid))call sum_grid(check)
    if(real(check(1,1))/=0d0)return
    call ace_team(nk,present(sum_grid),thread_control,workers,thread_state)
    unsafe=.false.
    !$omp parallel if(workers>1) num_threads(workers) private(overlap,probe,ik,first,stride)
    if(thread_state(3)==-2.and.present(thread_control))then
      call thread_control(-2,probe)
      if(probe(1)==0)then
        !$omp atomic write
        unsafe=.true.
      endif
    endif
    !$omp barrier
    allocate(overlap(no,nt))
    ! Foreign BLAS workers with independent thread limits must stay idle.
    first=1;stride=1
!$  first=omp_get_thread_num()+1;stride=omp_get_num_threads()
    if(unsafe)then
      if(first/=1)first=nk+1
      stride=1
    endif
    do ik=first,nk,stride
      call apply_one(ace%factors(:,:,ik),target(:,:,ik),action(:,:,ik),ng,no,nt,ace%dv,overlap,sum_grid)
    enddo
    deallocate(overlap)
    !$omp end parallel
    if(present(thread_control))call thread_control(0,thread_state)
    ierr=0
  end subroutine

  recursive subroutine apply_one(factors,target,action,ng,no,nt,dv,overlap,reduce_grid)
    implicit none
    integer,intent(in) :: ng,no,nt
    real(c_double),intent(in) :: dv
    complex(c_double_complex),intent(in) :: factors(ng,no),target(ng,nt)
    complex(c_double_complex),intent(out) :: action(ng,nt)
    complex(c_double_complex),parameter :: one=(1d0,0d0),zero=(0d0,0d0)
    external :: zgemm
    complex(c_double_complex),intent(inout) :: overlap(:,:)
    procedure(grid_sum),optional :: reduce_grid
    overlap=zero
    if(ng>0)call zgemm('C','N',no,nt,ng,one*dv,factors(1,1),ng,target(1,1),ng,zero,overlap(1,1),no)
    if(present(reduce_grid))call reduce_grid(overlap)
    if(ng>0)call zgemm('N','N',ng,nt,no,-one,factors(1,1),ng,overlap(1,1),no,zero,action(1,1),ng)
  end subroutine
end module

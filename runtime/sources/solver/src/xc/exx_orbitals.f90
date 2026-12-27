! Column-streamed linear algebra on a Cartesian spatial/orbital process grid.
! Mesh arrays contain local orbital columns; ScaLAPACK ACE metrics use tiles.
module exx_orbitals
  use communication, only: comm_hse_local
  use exx_sparse_orbitals, only: s_sparse_orbitals,sparse_dot,sparse_valid
  use communication, only: comm_get_groupinfo,comm_get_max,comm_summation,comm_bcast
  use exx_ace, only: s_exx_ace,exx_ace_clear,ace_checked_step,ace_spectrum_note
  use exx_distributed_metric, only: distributed_metric_available,distributed_metric_build, &
    distributed_metric_rotate,distributed_metric_apply,metric_pair_supported,distributed_metric_apply_pair
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: orbital_layout,orbital_check,orbital_overlap,orbital_rotate,orbital_factor_align
  public :: orbital_ace_build,orbital_ace_apply,orbital_hermitian_action
  ! Rank-specific loops keep IEEE inquiries scalar on Fujitsu compilers.
  private :: salmon_all_finite,finite_real_1d,finite_real_2d,finite_real_3d
  interface salmon_all_finite
    module procedure finite_real_1d,finite_real_2d,finite_real_3d
  end interface
contains
  subroutine orbital_check(bad,comm_r,comm_o)
    implicit none
    integer,intent(inout) :: bad
    integer,intent(in) :: comm_r,comm_o
    call comm_get_max(bad,comm_r)
    call comm_get_max(bad,comm_o)
  end subroutine

  subroutine orbital_layout(nlocal,comm_r,comm_o,counts,first,status,pair_ok)
    implicit none
    integer,intent(in) :: nlocal,comm_r,comm_o
    integer,allocatable,intent(out) :: counts(:)
    integer,intent(out) :: first,status
    logical,optional,intent(inout) :: pair_ok
    integer :: rank,np,owner,largest
    call comm_get_groupinfo(comm_o,rank,np)
    allocate(counts(0:np-1))
    do owner=0,np-1
      counts(owner)=nlocal
      call comm_bcast(counts(owner),comm_o,owner)
    enddo
    status=0
    do owner=0,np-1
      largest=counts(owner)
      call comm_get_max(largest,comm_r)
      if(largest/=counts(owner).or.counts(owner)<0)status=1
    enddo
    ! Reuse the layout MAX vote: 2 rejects the layout, 1 vetoes pairing.
    if(present(pair_ok))then
      status=merge(2,merge(0,1,pair_ok),status/=0)
    endif
    call orbital_check(status,comm_r,comm_o)
    if(present(pair_ok))then
      pair_ok=status==0
      status=merge(1,0,status>=2)
    endif
    first=1+sum(counts(:rank-1))
  end subroutine

  subroutine orbital_overlap(left,right,dv,comm_r,comm_o,counts,first,matrix,phase,sparse_left)
    ! left/right have the same contiguous column ownership. Optional phase is
    ! applied to right grid rows. Global small matrix is identical on all peers.
    implicit none
    complex(8),intent(in) :: left(:,:),right(:,:)
    real(8),intent(in) :: dv
    integer,intent(in) :: comm_r,comm_o,counts(0:),first
    complex(8),intent(out) :: matrix(:,:)
    complex(8),intent(in),optional :: phase(:)
    type(s_sparse_orbitals),intent(in),optional :: sparse_left
    complex(8),allocatable :: column(:),total(:,:)
    integer :: owner,rank,np,j,k,i
    call comm_get_groupinfo(comm_o,rank,np)
    allocate(column(size(right,1)),total(size(matrix,1),size(matrix,2)))
    matrix=0d0;k=0
    do owner=0,np-1
      do j=1,counts(owner)
        k=k+1
        if(rank==owner)column=right(:,j)
        call comm_bcast(column,comm_o,owner)
        if(present(phase))column=column*phase
        if(present(sparse_left))then
          do i=1,size(left,2)
            matrix(first+i-1,k)=sparse_dot(sparse_left,i,column)*dv
          enddo
        else
          matrix(first:first+size(left,2)-1,k)=matmul(conjg(transpose(left)),column)*dv
        endif
      enddo
    enddo
    call comm_summation(matrix,total,size(matrix),comm_r)
    call comm_summation(total,matrix,size(matrix),comm_o)
  end subroutine

  subroutine orbital_rotate(input,matrix,comm_o,counts,first,output,weights)
    implicit none
    complex(8),intent(in) :: input(:,:),matrix(:,:)
    integer,intent(in) :: comm_o,counts(0:),first
    complex(8),intent(out) :: output(:,:)
    real(8),intent(in),optional :: weights(:)
    complex(8),allocatable :: column(:)
    integer :: rank,np,owner,i,j,k,g
    call comm_get_groupinfo(comm_o,rank,np)
    allocate(column(size(input,1)))
    output=0d0;k=0
    do owner=0,np-1
      do i=1,counts(owner)
        k=k+1
        if(rank==owner)then
          column=input(:,i)
          if(present(weights))column=column*weights(i)
        endif
        call comm_bcast(column,comm_o,owner)
        ! Communication stays outside OMP; each worker owns distinct output elements.
!$omp parallel do collapse(2) default(none) schedule(static) &
!$omp shared(output,column,matrix,k,first) private(j,g)
        do j=1,size(output,2)
          do g=1,size(output,1)
            output(g,j)=output(g,j)+column(g)*matrix(k,first+j-1)
          enddo
        enddo
!$omp end parallel do
      enddo
    enddo
  end subroutine

  subroutine orbital_factor_align(x,ref,comm_r,comm_o,status)
    use exx_factor_history,only:factor_rotation
    implicit none
    complex(8),intent(inout)::x(:,:)
    complex(8),intent(in)::ref(:,:)
    integer,intent(in)::comm_r,comm_o
    integer,intent(out)::status
    integer,allocatable::counts(:)
    complex(8),allocatable::overlap(:,:),rotation(:,:),aligned(:,:)
    integer::first,n,i,j
    status=0
    if(any(shape(x)/=shape(ref)))status=1
    call orbital_check(status,comm_r,comm_o)
    if(status/=0)return
    do j=1,size(x,2)
    do i=1,size(x,1)
      if(.not.ieee_is_finite(real(x(i,j),8)).or..not.ieee_is_finite(aimag(x(i,j))))status=1
      if(.not.ieee_is_finite(real(ref(i,j),8)).or..not.ieee_is_finite(aimag(ref(i,j))))status=1
    enddo
    enddo
    call orbital_check(status,comm_r,comm_o)
    if(status/=0)return
    call orbital_layout(size(x,2),comm_r,comm_o,counts,first,status)
    if(status/=0)return
    n=sum(counts)
    if(n<1)then
      status=1;return
    endif
    allocate(overlap(n,n),rotation(n,n),aligned(size(x,1),size(x,2)))
    ! Stream existing column ownership; only small orbital-space matrices replicate.
    call orbital_overlap(x,ref,1d0,comm_r,comm_o,counts,first,overlap)
    call factor_rotation(overlap,rotation,status)
    call orbital_check(status,comm_r,comm_o)
    if(status/=0)return
    call orbital_rotate(x,rotation,comm_o,counts,first,aligned)
    do j=1,size(aligned,2)
    do i=1,size(aligned,1)
      if(.not.ieee_is_finite(real(aligned(i,j),8)).or..not.ieee_is_finite(aimag(aligned(i,j))))status=1
    enddo
    enddo
    call orbital_check(status,comm_r,comm_o)
    if(status==0)x=aligned
  end subroutine

  subroutine orbital_hermitian_action(u,w,dv,comm_r,comm_o,budget,correction_norm,status)
    ! Complete the projected metric without assuming perfectly orthonormal U.
    ! A=U^dagger W, G=U^dagger U, D=U G^-1 (A^dagger-A)/2.
    ! Measure ||D|| on distributed rows/columns before accepting W+D.
    implicit none
    complex(8),intent(in) :: u(:,:,:)
    complex(8),intent(inout) :: w(:,:,:)
    real(8),intent(in) :: dv,budget
    integer,intent(in) :: comm_r,comm_o
    real(8),intent(out) :: correction_norm
    integer,intent(out) :: status
    integer,allocatable :: counts(:)
    complex(8),allocatable :: gram(:,:),metric(:,:),delta(:,:)
    real(8) :: local_norm,spatial_norm,total_norm,scale,scale_max(1),scale_global(1)
    integer :: first,n,bad
    bad=0;status=1;correction_norm=0d0
    if(any(shape(u)/=shape(w)).or.size(u,3)/=1.or.dv<=0d0.or..not.ieee_is_finite(dv))bad=1
    if(.not.ieee_is_finite(budget).or.budget<0d0)bad=1
    if(.not.salmon_all_finite(real(u)).or..not.salmon_all_finite(aimag(u)))bad=1
    if(.not.salmon_all_finite(real(w)).or..not.salmon_all_finite(aimag(w)))bad=1
    call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    call orbital_layout(size(u,2),comm_r,comm_o,counts,first,bad)
    if(bad/=0.or.sum(counts)<1)return
    n=sum(counts);allocate(gram(n,n),metric(n,n),delta(size(u,1),size(u,2)))
    call orbital_overlap(u(:,:,1),u(:,:,1),dv,comm_r,comm_o,counts,first,gram)
    call orbital_overlap(u(:,:,1),w(:,:,1),dv,comm_r,comm_o,counts,first,metric)
    gram=.5d0*(gram+conjg(transpose(gram)))
    metric=.5d0*(conjg(transpose(metric))-metric)
    if(.not.salmon_all_finite(real(gram)).or..not.salmon_all_finite(aimag(gram)))bad=1
    if(.not.salmon_all_finite(real(metric)).or..not.salmon_all_finite(aimag(metric)))bad=1
    call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    call zposv('U',n,n,gram,n,metric,n,bad)
    if(bad/=0)bad=1
    call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    call orbital_rotate(u(:,:,1),metric,comm_o,counts,first,delta)
    scale=0d0
    if(size(delta)>0)scale=maxval(abs(delta))
    call comm_get_max([scale],scale_max,1,comm_r)
    call comm_get_max(scale_max,scale_global,1,comm_o)
    scale=scale_global(1)
    local_norm=0d0
    if(scale>0d0)local_norm=sum((abs(delta)/scale)**2)*dv
    call comm_summation(local_norm,spatial_norm,comm_r)
    call comm_summation(spatial_norm,total_norm,comm_o)
    correction_norm=scale*sqrt(total_norm)*(1d0+128d0*epsilon(1d0))
    if(.not.ieee_is_finite(correction_norm).or.correction_norm>budget)bad=1
    call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    w(:,:,1)=w(:,:,1)+delta
    status=0
  end subroutine

  ! F=W A is never formed. Fit the diagonal of F^H F independently per
  ! row from two responses; report unexplained energy, not a condition bound.
  subroutine packed_sketch(ace,u,w,comm_r,comm_o,sparse_u,first)
    use exx_ace,only:ace_probes
    use iso_fortran_env,only:error_unit
    type(s_exx_ace),intent(in)::ace
    complex(8),intent(in)::u(:,:),w(:,:)
    integer,intent(in)::comm_r,comm_o,first
    type(s_sparse_orbitals),optional,intent(in)::sparse_u
    complex(8),allocatable::p(:,:),proj(:,:),h(:,:),coeff(:,:),action(:,:),g(:,:)
    complex(8)::energy(2,1),d
    real(8)::cross,total,den,res,norm
    integer::m,n,j,i,k,r,o,nr,no,ios
    m=size(w,1);n=size(ace%metric_factor,1)
    if(ace%metric_distributed)n=ace%metric_order
    call comm_get_groupinfo(comm_r,r,nr)
    call comm_get_groupinfo(comm_o,o,no)
    allocate(p(n,2),proj(m,6),h(n,4),coeff(n,2),action(m,2),g(n,4))
    call ace_probes(p,1)
    call rotate(p,coeff,.false.)
    proj=0
    call project(coeff,proj(:,1:2))
    do j=1,size(w,2)
      k=first+j-1
      do i=1,2
        if(present(sparse_u))then
          call add_sparse(j,p(k,i),proj(:,2+i))
        else
          proj(:,2+i)=proj(:,2+i)+u(:,j)*p(k,i)
        endif
        proj(:,4+i)=proj(:,4+i)+w(:,j)*p(k,i)
      enddo
    enddo
    if(no>1.and.m>0)call reduce(proj,comm_o)
    h=0
    do j=1,size(w,2)
      do i=ace%offset(j),ace%offset(j+1)-1
        h(first+j-1,:)=h(first+j-1,:)+conjg(ace%values(i))*proj(ace%row(i),:4)
      enddo
    enddo
    if(ace%metric_distributed)then
      call reduce(h,ace%metric_comm)
    else
      if(nr>1)call reduce(h,comm_r)
      if(no>1)call reduce(h,comm_o)
    endif
    call rotate(h,g,.true.)
    call rotate(g(:,3:4),coeff,.false.)
    call project(coeff,action)
    if(no>1.and.m>0)call reduce(action,comm_o)
    energy(1,1)=sum(abs(ace%dv*action+proj(:,5:6))**2)
    energy(2,1)=sum(abs(proj(:,5:6))**2)
    if(nr>1)call reduce(energy,comm_r)
    if(r/=0.or.o/=0)return
    cross=0;total=sum(abs(g(:,:2))**2)
    do j=1,n
      den=sum(abs(p(j,:))**2)
      d=dot_product(p(j,:),g(j,:2))/den
      cross=cross+sum(abs(g(j,:2)-d*p(j,:))**2)
    enddo
    res=real(energy(1,1),8);norm=real(energy(2,1),8)
    if(.not.ieee_is_finite(cross).or..not.ieee_is_finite(total).or. &
       .not.ieee_is_finite(res).or..not.ieee_is_finite(norm))then
      write(error_unit,'(a)',iostat=ios)'Packed ACE sketch unavailable: nonfinite energy'
    else if(total<=0.or.norm<=0)then
      write(error_unit,'(a)',iostat=ios)'Packed ACE sketch unavailable: zero reference'
    else
      write(error_unit,'(a,es23.15,a,es23.15)',iostat=ios)'Packed ACE sketch offdiag_fit=',sqrt(cross)/sqrt(total), &
        ' residual=',sqrt(res)/sqrt(norm)
    endif
  contains
    subroutine reduce(x,comm)
      complex(8),intent(inout)::x(:,:)
      integer,intent(in)::comm
      complex(8),allocatable::buf(:,:)
      allocate(buf(size(x,1),size(x,2)))
      call comm_summation(x,buf,size(x),comm)
      x=buf
    end subroutine
    subroutine add_sparse(col,weight,x)
      integer,intent(in)::col
      complex(8),intent(in)::weight
      complex(8),intent(inout)::x(:)
      integer::l
      do l=sparse_u%offset(col),sparse_u%offset(col+1)-1
        x(sparse_u%row(l))=x(sparse_u%row(l))+sparse_u%value(l)*weight
      enddo
    end subroutine
    subroutine project(x,y)
      complex(8),intent(in)::x(:,:)
      complex(8),intent(out)::y(:,:)
      integer::col,l
      y=0
      do col=1,size(w,2)
        do l=ace%offset(col),ace%offset(col+1)-1
          y(ace%row(l),:)=y(ace%row(l),:)+ace%values(l)*x(first+col-1,:)
        enddo
      enddo
    end subroutine
    subroutine rotate(x,y,adj)
      complex(8),intent(in)::x(:,:)
      complex(8),intent(out)::y(:,:)
      logical,intent(in)::adj
      integer::ii,jj,row,col
      y=0
      do jj=1,size(ace%metric_factor,2)
        col=jj
        if(ace%metric_distributed)col=ace%metric_cols(jj)
        if(col==0)cycle
        do ii=1,size(ace%metric_factor,1)
          row=ii
          if(ace%metric_distributed)row=ace%metric_rows(ii)
          if(row==0)cycle
          if(adj)then
            y(col,:)=y(col,:)+conjg(ace%metric_factor(ii,jj))*x(row,:)
          else
            y(row,:)=y(row,:)+ace%metric_factor(ii,jj)*x(col,:)
          endif
        enddo
      enddo
      if(ace%metric_distributed)call reduce(y,ace%metric_comm)
    end subroutine
  end subroutine

  subroutine orbital_sketch(ace,u,w,comm_r,comm_o,sparse_u,first_column)
    use exx_ace,only:ace_sketch
    use exx_sparse_orbitals,only:sparse_column
    type(s_exx_ace),intent(in)::ace
    complex(8),intent(in)::u(:,:,:),w(:,:,:)
    integer,intent(in)::comm_r,comm_o,first_column
    type(s_sparse_orbitals),optional,intent(in)::sparse_u
    complex(8),allocatable::dense(:,:)
    integer::j,r,o,nr,no
    call comm_get_groupinfo(comm_r,r,nr)
    call comm_get_groupinfo(comm_o,o,no)
    if(present(sparse_u))then
      allocate(dense(size(w,1),size(w,2)))
      do j=1,size(w,2)
        call sparse_column(sparse_u,j,dense(:,j))
      enddo
      call ace_sketch(ace%factors(:,:,1),dense,w(:,:,1),ace%dv,first_column,r+o==0,grid,columns)
    else
      call ace_sketch(ace%factors(:,:,1),u(:,:,1),w(:,:,1),ace%dv,first_column,r+o==0,grid,columns)
    endif
  contains
    subroutine grid(x)
      complex(8),intent(inout)::x(:,:)
      complex(8),allocatable::total(:,:)
      if(nr==1)return
      allocate(total(size(x,1),size(x,2)))
      call comm_summation(x,total,size(x),comm_r)
      x=total
    end subroutine
    subroutine columns(x)
      complex(8),intent(inout)::x(:,:)
      complex(8),allocatable::total(:,:)
      if(no==1)return
      allocate(total(size(x,1),size(x,2)))
      call comm_summation(x,total,size(x),comm_o)
      x=total
    end subroutine
  end subroutine

  subroutine orbital_ace_build(ace,u,w,dv,comm_r,comm_o,status,packed,comm_matrix,sparse_u)
    use exx_blas_threads, only: exx_blas_thread_control
!$  use omp_lib, only: omp_get_max_threads,omp_in_parallel
    implicit none
    type(s_exx_ace),intent(inout) :: ace
    complex(8),intent(in) :: u(:,:,:),w(:,:,:)
    real(8),intent(in) :: dv
    integer,intent(in) :: comm_r,comm_o
    integer,intent(out) :: status
    integer,intent(in),optional :: comm_matrix
    logical,intent(in),optional :: packed
    type(s_sparse_orbitals),intent(in),optional :: sparse_u
    integer :: workers,thread_state(3),origin
    workers=1;thread_state=0
!$  workers=omp_get_max_threads()
!$  if(omp_in_parallel())workers=1
    if(workers>1)call exx_blas_thread_control(workers,thread_state)
    ! The core has early exits and an internal packer; keep cleanup in this wrapper.
    call orbital_ace_build_core(ace,u,w,dv,comm_r,comm_o,status,packed,comm_matrix,sparse_u,origin)
    if(ace_checked_step.and.status==0)then
      if(ace%packed)then
        call packed_sketch(ace,u(:,:,1),w(:,:,1),comm_r,comm_o,sparse_u,origin)
      else if(allocated(ace%factors))then
        call orbital_sketch(ace,u,w,comm_r,comm_o,sparse_u,origin)
      endif
    endif
    call exx_blas_thread_control(0,thread_state)
  end subroutine orbital_ace_build

  subroutine orbital_ace_build_core(ace,u,w,dv,comm_r,comm_o,status,packed,comm_matrix,sparse_u,origin)
    implicit none
    type(s_exx_ace),intent(inout) :: ace
    complex(8),intent(in) :: u(:,:,:),w(:,:,:)
    real(8),intent(in) :: dv
    integer,intent(in) :: comm_r,comm_o
    integer,intent(out) :: status
    integer,intent(in),optional :: comm_matrix
    logical,intent(in),optional :: packed
    type(s_sparse_orbitals),intent(in),optional :: sparse_u
    integer,optional,intent(out)::origin
    logical :: store_packed
    integer,allocatable :: counts(:)
    complex(8),allocatable :: metric(:,:),work(:)
    real(8),allocatable :: e(:),rwork(:)
    integer :: first,n,j,bad,nonzero,rr,ro,peers
    real(8) :: scale
    status=1;bad=0
    call exx_ace_clear(ace)
    store_packed=.false.
    if(present(packed))store_packed=packed
    if(any(shape(u)/=shape(w)).or.size(u,3)/=1.or.dv<=0d0.or..not.ieee_is_finite(dv))bad=1
    ! With sparse_u, u supplies only the dimensions (callers may pass w twice).
    if(present(sparse_u))then
      if(.not.sparse_valid(sparse_u,size(w,1),size(w,2)))bad=1
    else
      if(.not.salmon_all_finite(real(u)).or..not.salmon_all_finite(aimag(u)))bad=1
    endif
    if(.not.salmon_all_finite(real(w)).or..not.salmon_all_finite(aimag(w)))bad=1
    call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    call orbital_layout(size(u,2),comm_r,comm_o,counts,first,bad)
    if(bad/=0.or.sum(counts)<1)return
    if(present(origin))origin=first
    n=sum(counts)
    nonzero=0
    if(any(w/=(0d0,0d0)))nonzero=1
    call orbital_check(nonzero,comm_r,comm_o)
    ace%dv=dv;ace%condition=0d0
    if(present(comm_matrix))then
      if(distributed_metric_available(comm_matrix))then
        call distributed_metric_build(ace,u(:,:,1),w(:,:,1),dv,comm_o,comm_matrix,counts,first,nonzero,bad,sparse_u)
        if(bad/=0)then
          call exx_ace_clear(ace)
          return
        endif
        if(store_packed)then
          call pack_action()
        else
          allocate(ace%factors(size(u,1),size(u,2),1))
          call distributed_metric_rotate(ace,w(:,:,1),comm_o,counts,first,ace%factors(:,:,1))
          deallocate(ace%metric_factor,ace%metric_rows,ace%metric_cols)
          ace%metric_distributed=.false.
        endif
        status=0
        return
      endif
    endif
    allocate(metric(n,n),work(2*n),e(n),rwork(max(1,3*n-2)))
    if(nonzero==0)then
      if(store_packed)then
        allocate(ace%metric_factor(n,n));ace%metric_factor=0d0
        call pack_action()
      else
        allocate(ace%factors(size(u,1),size(u,2),1));ace%factors=0d0
      endif
      status=0;return
    endif
    call orbital_overlap(u(:,:,1),w(:,:,1),-dv,comm_r,comm_o,counts,first,metric,sparse_left=sparse_u)
    if(.not.salmon_all_finite(real(metric)).or..not.salmon_all_finite(aimag(metric)))bad=1
    scale=sqrt(sum(abs(metric)**2))
    if(scale==0d0.or.sqrt(sum(abs(metric-transpose(conjg(metric)))**2))>1d-10*scale)bad=1
    call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    metric=.5d0*(metric+transpose(conjg(metric)))
    call zheev('V','U',n,metric,n,e,work,size(work),rwork,bad)
    if(bad/=0)bad=1
    call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    if(ace_checked_step)then
      call comm_get_groupinfo(comm_r,rr,peers)
      call comm_get_groupinfo(comm_o,ro,peers)
      if(rr==0.and.ro==0)call ace_spectrum_note(e(1),e(n))
    endif
    if(e(n)<=0d0.or.e(1)<=1d-12*e(n))bad=1
    call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    ace%condition=e(n)/e(1)
    do j=1,n
      metric(:,j)=metric(:,j)/sqrt(e(j))
    enddo
    if(store_packed)then
      ace%metric_factor=metric
      call pack_action()
    else
      allocate(ace%factors(size(u,1),size(u,2),1))
      call orbital_rotate(w(:,:,1),metric,comm_o,counts,first,ace%factors(:,:,1))
    endif
    status=0
  contains
    subroutine pack_action()
      implicit none
      integer :: column,g,k
      allocate(ace%offset(size(w,2)+1),ace%row(count(w/=(0d0,0d0))),ace%values(count(w/=(0d0,0d0))))
      k=1
      do column=1,size(w,2)
        ace%offset(column)=k
        do g=1,size(w,1)
          if(w(g,column,1)==(0d0,0d0))cycle
          ace%row(k)=g;ace%values(k)=w(g,column,1);k=k+1
        enddo
      enddo
      ace%offset(size(w,2)+1)=k;ace%grid_rows=size(w,1);ace%packed=.true.
    end subroutine
  end subroutine

  subroutine orbital_ace_apply(ace,target,action,comm_r,comm_o,status)
    implicit none
    type(s_exx_ace),intent(in) :: ace
    complex(8),intent(in) :: target(:,:,:)
    complex(8),intent(out) :: action(:,:,:)
    integer,intent(in) :: comm_r,comm_o
    integer,intent(out) :: status
    integer,allocatable :: counts(:),target_counts(:)
    complex(8),allocatable :: panel(:,:),overlap(:,:),total(:,:)
    integer,parameter :: panel_width=32
    integer :: first,rank,np,owner,i,j,g,k,width,bad,packed_mode,ik,spatial_rank,spatial_size,sum_width
    complex(8) :: dot
    status=1;action=0d0;bad=0
    packed_mode=merge(1,0,ace%packed)
    call comm_get_max(packed_mode,comm_r);call comm_get_max(packed_mode,comm_o)
    if((packed_mode==1).neqv.ace%packed)bad=1
    if(.not.comm_hse_local(bad,'ACE apply'))call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    if(ace%packed)then
      call packed_ace_apply(ace,target,action,comm_r,comm_o,status)
      return
    endif
    if(.not.allocated(ace%factors))bad=1
    if(.not.comm_hse_local(bad,'ACE apply'))call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    if(size(ace%factors,1)/=size(target,1).or. &
      size(ace%factors,3)/=size(target,3).or.size(target,3)<1)bad=1
    if(any(shape(target)/=shape(action)).or.ace%dv<=0d0.or..not.ieee_is_finite(ace%dv))bad=1
    ! Bound real/imaginary conversion temporaries to one k slice, including
    ! malformed inputs whose target and factor slice counts differ.
    do ik=1,size(target,3)
      if(.not.salmon_all_finite(real(target(:,:,ik))).or..not.salmon_all_finite(aimag(target(:,:,ik))))bad=1
    enddo
    do ik=1,size(ace%factors,3)
      if(.not.salmon_all_finite(real(ace%factors(:,:,ik))).or..not.salmon_all_finite(aimag(ace%factors(:,:,ik))))bad=1
    enddo
    if(.not.comm_hse_local(bad,'ACE apply'))call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    call orbital_layout(size(target,2),comm_r,comm_o,target_counts,first,bad)
    if(bad/=0)return
    call orbital_layout(size(ace%factors,2),comm_r,comm_o,counts,first,bad)
    if(bad/=0)return
    allocate(panel(size(target,1),max(1,min(panel_width,maxval(counts)))))
    allocate(overlap(size(target,2),panel_width),total(size(target,2),panel_width))
    call comm_get_groupinfo(comm_r,spatial_rank,spatial_size)
    call comm_get_groupinfo(comm_o,rank,np)
    do ik=1,size(target,3)
    do owner=0,np-1
      do i=1,counts(owner),panel_width
        width=min(panel_width,counts(owner)-i+1)
        ! All peers derive width from the validated counts. Only these
        ! contiguous columns are read by the overlap and action loops.
        if(rank==owner)panel(:,:width)=ace%factors(:,i:i+width-1,ik)
        call comm_bcast(panel(:,:width),comm_o,owner)
        overlap=0d0
        ! Preserve the grid sum and factor accumulation order while batching collectives.
!$omp parallel do collapse(2) default(none) private(j,k,g,dot) shared(target,panel,overlap,ace,width,ik)
        do k=1,width
        do j=1,size(target,2)
          dot=0d0
          do g=1,size(target,1)
            dot=dot+conjg(panel(g,k))*target(g,j,ik)
          enddo
          overlap(j,k)=dot*ace%dv
        enddo
        enddo
!$omp end parallel do
        ! With at most two spatial peers each entry has at most one addition.
        ! Keep the old count for larger groups to preserve MPI tree selection.
        sum_width=merge(width,panel_width,spatial_size<=2)
        call comm_summation(overlap(:,:sum_width),total(:,:sum_width),size(target,2)*sum_width,comm_r)
!$omp parallel do default(none) private(j,k) shared(target,action,panel,total,width,ik)
        do j=1,size(target,2)
          do k=1,width
            action(:,j,ik)=action(:,j,ik)-panel(:,k)*total(j,k)
          enddo
        enddo
!$omp end parallel do
      enddo
    enddo
    enddo
    status=0
  end subroutine
  subroutine packed_ace_apply(ace,target,action,comm_r,comm_o,status)
#ifdef USE_MPI
    use mpi,only:MPI_Allgatherv,MPI_IN_PLACE,MPI_DOUBLE_COMPLEX,MPI_SUCCESS,MPI_Abort
#endif
    implicit none
    type(s_exx_ace),intent(in) :: ace
    complex(8),intent(in) :: target(:,:,:)
    complex(8),intent(out) :: action(:,:,:)
    integer,intent(in) :: comm_r,comm_o
    integer,intent(out) :: status
    integer,allocatable :: counts(:),target_counts(:),displs(:)
    complex(8),allocatable :: panel(:,:),partial_action(:),overlap(:),overlap_r(:),coeff(:),rotated(:)
    integer :: batch,width,lane,spatial_rank,spatial_size
    logical :: pair_ok,metric_pair
    integer :: result_lane,first_lane,metric_rank,metric_size
    integer :: bad,ng,n,first,target_first,rank,np,owner,i,j,k,start,finish,distributed_mode
#ifdef USE_MPI
    integer :: ierr,abort_err,scale
    logical :: paired,spatial_pair
#endif
    status=1;action=0d0;bad=0;ng=size(target,1)
    distributed_mode=merge(1,0,ace%metric_distributed)
    call orbital_check(distributed_mode,comm_r,comm_o)
    if((distributed_mode==1).neqv.ace%metric_distributed)bad=1
    if(.not.allocated(ace%offset).or..not.allocated(ace%row).or. &
       .not.allocated(ace%values).or..not.allocated(ace%metric_factor))bad=1
    if(.not.comm_hse_local(bad,'packed ACE apply'))call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    if(ng/=ace%grid_rows.or.size(target,3)/=1.or.any(shape(target)/=shape(action)))bad=1
    if(ace%dv<=0d0.or..not.ieee_is_finite(ace%dv))bad=1
    if(size(ace%offset)<1.or.size(ace%row)/=size(ace%values))bad=1
    if(.not.salmon_all_finite(real(target)).or..not.salmon_all_finite(aimag(target)))bad=1
    if(.not.salmon_all_finite(real(ace%values)).or..not.salmon_all_finite(aimag(ace%values)))bad=1
    if(.not.salmon_all_finite(real(ace%metric_factor)).or..not.salmon_all_finite(aimag(ace%metric_factor)))bad=1
    if(any(ace%row<1).or.any(ace%row>ng))bad=1
    if(.not.comm_hse_local(bad,'packed ACE apply'))call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    if(ace%offset(1)/=1.or.ace%offset(size(ace%offset))/=size(ace%values)+1)bad=1
    if(any(ace%offset(2:)<ace%offset(:size(ace%offset)-1)))bad=1
    if(.not.comm_hse_local(bad,'packed ACE apply'))call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    call orbital_layout(size(ace%offset)-1,comm_r,comm_o,counts,first,bad)
    if(bad/=0)return
    n=sum(counts)
    if(n<1)bad=1
    if(ace%metric_distributed)then
      if(.not.allocated(ace%metric_rows).or..not.allocated(ace%metric_cols))bad=1
      if(.not.comm_hse_local(bad,'packed ACE apply'))call orbital_check(bad,comm_r,comm_o)
      if(bad/=0)return
      if(ace%metric_order/=n)bad=1
      if(any(shape(ace%metric_factor)/=[size(ace%metric_rows),size(ace%metric_cols)]))bad=1
      if(any(ace%metric_rows<0).or.any(ace%metric_rows>n))bad=1
      if(any(ace%metric_cols<0).or.any(ace%metric_cols>n))bad=1
    else
      if(any(shape(ace%metric_factor)/=[n,n]))bad=1
    endif
    if(.not.comm_hse_local(bad,'packed ACE apply'))call orbital_check(bad,comm_r,comm_o)
    if(bad/=0)return
    call comm_get_groupinfo(comm_r,spatial_rank,spatial_size)
    pair_ok=n<=ng/2.and.ng<=huge(ng)/2
    call orbital_layout(size(target,2),comm_r,comm_o,target_counts,target_first,bad,pair_ok)
    if(bad/=0)return
    call comm_get_groupinfo(comm_o,rank,np)
    metric_pair=.false.
    if(ace%metric_distributed.and.pair_ok)then
      call comm_get_groupinfo(ace%metric_comm,metric_rank,metric_size)
      metric_pair=metric_pair_supported(metric_size,n)
    endif
    ! Keep the Bcast count representable by the default MPI integer.
    batch=2
    if(ng>huge(ng)/2)batch=1
    allocate(panel(ng,batch),partial_action(ng),overlap(n),overlap_r(n),coeff(n),rotated(n))
#ifdef USE_MPI
    ! Use only the former overlap_o budget. Orbital layout already checked
    ! the ACE counts, which can differ from target_counts on every peer.
    if(np>1.and.int(np,8)*storage_size(0)<=int(n,8)*storage_size(overlap(1)))then
      allocate(displs(0:np-1))
      scale=1
      displs(0)=0
      do j=1,np-1
        displs(j)=displs(j-1)+counts(j-1)
      enddo
    endif
#endif
    ! A panel never crosses an owner boundary. Consume in target order.
    do owner=0,np-1
      do i=1,target_counts(owner)
        lane=1+mod(i-1,batch)
        if(lane==1)then
          width=min(batch,target_counts(owner)-i+1)
          if(rank==owner)panel(:,:width)=target(:,i:i+width-1,1)
          call comm_bcast(panel(:,:width),comm_o,owner)
        endif
#ifdef USE_MPI
        ! Before the action is formed its buffer can hold two interleaved
        ! overlaps. A short grid or odd tail keeps the single-column path.
        spatial_pair=spatial_size==2.and.pair_ok.and.width==2
        paired=spatial_pair.or.(allocated(displs).and.width==2.and.n<=ng/2)
        if(paired)then
          if(lane==1)then
            if(.not.allocated(displs))partial_action(:2*n)=0d0
!$omp parallel do default(none) private(j,start,finish,k) shared(ace,panel,partial_action,first)
            do j=1,size(ace%offset)-1
              start=ace%offset(j);finish=ace%offset(j+1)-1
              do k=1,2
                partial_action(2*(first+j-2)+k)=sum(conjg(ace%values(start:finish))*panel(ace%row(start:finish),k))*ace%dv
              enddo
            enddo
!$omp end parallel do
          endif
        else
#endif
          if(.not.allocated(displs))overlap=0d0
!$omp parallel do default(none) private(j,start,finish) shared(ace,panel,lane,overlap,first)
          do j=1,size(ace%offset)-1
            start=ace%offset(j);finish=ace%offset(j+1)-1
            overlap(first+j-1)=sum(conjg(ace%values(start:finish))*panel(ace%row(start:finish),lane))*ace%dv
          enddo
!$omp end parallel do
#ifdef USE_MPI
        endif
        if(allocated(displs))then
          if(.not.paired.or.lane==1)then
            ! Reuse both layout arrays. Change units only at width transitions.
            if(scale/=merge(2,1,paired))then
              do j=0,np-1
                if(paired)then
                  counts(j)=2*counts(j)
                  displs(j)=2*displs(j)
                else
                  counts(j)=counts(j)/2
                  displs(j)=displs(j)/2
                endif
              enddo
              scale=merge(2,1,paired)
            endif
            if(paired)then
              call MPI_Allgatherv(MPI_IN_PLACE,0,MPI_DOUBLE_COMPLEX,partial_action(:2*n),counts,displs, &
                                  MPI_DOUBLE_COMPLEX,comm_o,ierr)
            else
              call MPI_Allgatherv(MPI_IN_PLACE,0,MPI_DOUBLE_COMPLEX,overlap,counts,displs,MPI_DOUBLE_COMPLEX,comm_o,ierr)
            endif
            if(ierr/=MPI_SUCCESS)then
              write(0,*)'Packed ACE overlap Allgatherv failed',rank,owner,i,ierr
              call MPI_Abort(comm_o,ierr,abort_err)
              error stop 'Packed ACE overlap Allgatherv failed'
            endif
          endif
        endif
        if(spatial_pair)then
          if(lane==1)then
            if(allocated(displs))then
              do j=1,2*n
                partial_action(j)=partial_action(j)+(0d0,0d0)
              enddo
            else
              ! Keep both original orbital SUMs when gathering is unavailable.
              do k=1,2
                do j=1,n
                  overlap(j)=partial_action(2*j-2+k)
                enddo
                call comm_summation(overlap,coeff,n,comm_o)
                do j=1,n
                  partial_action(2*j-2+k)=coeff(j)
                enddo
              enddo
            endif
            ! Two spatial ranks give exactly one addition per entry.
            ! Both targets have been consumed. Column 2 survives action 1.
            call comm_summation(partial_action(:2*n),panel(:2*n,2),2*n,comm_r)
          endif
          do j=1,n
            overlap_r(j)=panel(2*j-2+lane,2)
          enddo
        else if(allocated(displs))then
          do j=1,n
            if(.not.paired)then
              overlap(j)=overlap(j)+(0d0,0d0)
            else if(lane==1)then
              overlap(j)=partial_action(2*j-1)+(0d0,0d0)
              panel(j,2)=partial_action(2*j)+(0d0,0d0)
            else
              overlap(j)=panel(j,2)
            endif
          enddo
          if(spatial_size==1)then
            overlap_r=overlap
          else
            call comm_summation(overlap,overlap_r,n,comm_r)
          endif
        else
#endif
          ! coeff is scratch until the metric application below.
          call comm_summation(overlap,coeff,n,comm_o)
          if(spatial_size==1)then
            overlap_r=coeff
          else
            call comm_summation(coeff,overlap_r,n,comm_r)
          endif
#ifdef USE_MPI
        endif
#endif
        ! Do not form A A^H explicitly: near the accepted conditioning limit,
        ! that inverse loses cancellation accuracy relative to dense ACE factors.
        first_lane=lane
        if(metric_pair.and.width==2)then
          ! Stage only after the corresponding target is consumed. The
          ! second column may still hold its overlap until lane 2 arrives.
          panel((lane-1)*n+1:lane*n,1)=overlap_r
          if(lane==1)cycle
          call distributed_metric_apply_pair(ace,panel(:2*n,1),panel(:2*n,2),partial_action(:2*n))
          ! Action 1 overwrites column 1. Save both coefficient vectors.
          coeff=panel(:n,1)
          rotated=panel(n+1:2*n,1)
          first_lane=1
        else if(ace%metric_distributed)then
          call distributed_metric_apply(ace,overlap_r,rotated,coeff,overlap)
        else
          call zgemv('C',n,n,(1d0,0d0),ace%metric_factor,n,overlap_r,1,(0d0,0d0),rotated,1)
          call zgemv('N',n,n,(1d0,0d0),ace%metric_factor,n,rotated,1,(0d0,0d0),coeff,1)
        endif
        do result_lane=first_lane,lane
          if(result_lane/=first_lane)coeff=rotated
          partial_action=0d0
          do j=1,size(ace%offset)-1
            do k=ace%offset(j),ace%offset(j+1)-1
              partial_action(ace%row(k))=partial_action(ace%row(k))-ace%values(k)*coeff(first+j-1)
            enddo
          enddo
          ! Reuse only the consumed column, leaving any next target intact.
          ! Only the target owner consumes the action. With two orbital ranks
          ! each component needs one addition, independent of the reduction tree.
          if(np==2)then
            call comm_summation(partial_action,panel(:,result_lane),ng,comm_o,dest=owner)
          else
            call comm_summation(partial_action,panel(:,result_lane),ng,comm_o)
          endif
          if(rank==owner)action(:,i-lane+result_lane,1)=panel(:,result_lane)
        enddo
      enddo
    enddo
    status=0
  end subroutine


  pure logical function finite_real_1d(values) result(finite)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    implicit none
    real(8),intent(in) :: values(:)
    real(8) :: value
    integer :: i
    finite=.false.
    do i=1,size(values,1)
      value=values(i)
      if(.not.ieee_is_finite(value))return
    enddo
    finite=.true.
  end function

  pure logical function finite_real_2d(values) result(finite)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    implicit none
    real(8),intent(in) :: values(:,:)
    real(8) :: value
    integer :: i,j
    finite=.false.
    do j=1,size(values,2)
      do i=1,size(values,1)
        value=values(i,j)
        if(.not.ieee_is_finite(value))return
      enddo
    enddo
    finite=.true.
  end function

  pure logical function finite_real_3d(values) result(finite)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    implicit none
    real(8),intent(in) :: values(:,:,:)
    real(8) :: value
    integer :: i,j,k
    finite=.false.
    do k=1,size(values,3)
      do j=1,size(values,2)
        do i=1,size(values,1)
          value=values(i,j,k)
          if(.not.ieee_is_finite(value))return
        enddo
      enddo
    enddo
    finite=.true.
  end function
end module

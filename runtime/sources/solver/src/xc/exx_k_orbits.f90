#include "config.h"
! CPU space-group reuse of full-q exchange FFTs, in bounded first-coordinate tiles.
! This path uses representative target k points and the existing
! occupied-projector callback. MPI remains outside threaded local loops.
module exx_k_orbits
  use communication, only: comm_summation,comm_get_max
  use iso_c_binding
  use exx_k_exchange, only: exx_k_kernel,execute_kernel_fft
  use exx_collinear_fft, only: collinear_fft_plans,collinear_fft_create
  use exx_symmetry, only: s_exx_symmetry_map,symmetry_transform,symmetry_cache_phases
  use exx_blas_threads, only: exx_blas_thread_control
!$  use omp_lib, only: omp_get_max_threads,omp_get_thread_num,omp_get_num_threads
  implicit none
  private
  include 'fftw3.f03'
  public :: apply_k_orbits,apply_spinor_k_orbits,sp_fast_hse_general_cell_protocol
  ! One invocation only: source weights and orbital gauges can change
  ! between exchange calls. Never retain a projector across SCF/RT steps.
  type :: compact_projector
    integer,allocatable :: index_of(:)
    complex(c_double_complex),allocatable :: value(:,:,:)
    logical :: ready=.false.
  end type
contains
  ! One representative star per rank. Tile the inverse images of r;
  ! each GEMM column is consumed by all operations mapping to that image.
  subroutine star_tiles(op,map,source,points,k0,nk,ir,nc,out,full,budget,spin,packet,groups)
    use iso_fortran_env,only:int64
    type(exx_k_kernel),intent(in)::op
    type(s_exx_symmetry_map),intent(in)::map
    complex(c_double_complex),intent(in)::source(:,:,:)
    integer,intent(in)::points(:),k0,nk,ir,nc
    complex(c_double_complex),allocatable,intent(out)::out(:,:,:,:,:)
    complex(c_double_complex),optional,intent(in)::spin(:,:,:)
    complex(c_double_complex),optional,intent(inout)::packet(:,:,:,:)
    integer,optional,intent(in)::groups
    complex(c_double_complex),allocatable,target,intent(inout)::full(:,:)
    integer(c_int64_t),optional,intent(in)::budget
    complex(c_double_complex),allocatable,target::panel(:,:)
    complex(c_double_complex),pointer,contiguous::proj(:,:)
    integer::stride
    logical::whole,fresh
    integer::begin_op,end_op,slot,nphase,first_phase,cols,rows,peer,lo,hi,nout
    integer,allocatable::phase_id(:)
    real(c_double),allocatable::wrap(:,:)
    integer(int64),parameter::limit=4194304_int64 ! 64 MiB per rank
    integer(int64)::room,ld
    integer::ng,no,nr,ns,cap,i,j,q,k,s,a,t,row,x,y,l,r,stat,used,idx
    integer,allocatable::lookup(:),ids(:),which(:),local(:)
    complex(c_double_complex),allocatable::phase(:,:),left(:,:)
    complex(c_double_complex),parameter::one=(1d0,0d0),zero=(0d0,0d0)
    complex(c_double_complex)::u(2,2),v(2,2),w(2,2),fac
    real(c_double)::gv(3),rot(3,3),sgn(3),parity
    logical::pauli
    integer::axis(3),offset(3),col(3)
    complex(c_double_complex),parameter::imag=(0d0,1d0)
    complex(c_double_complex)::aa,ab,ba,bb,z
    external zgemm
    if(nk<1.or.size(source,3)/=1.or.size(source,2)==0)return
    if(any(map%owner(k0:k0+nk-1)/=ir))return
    ng=size(map%grid,1);ns=size(map%grid,2);nr=size(points);no=size(source,2)
    ld=int(ng,int64)*nc
    if(ld>limit.or.ld/=size(source,1).or.nr<1.or.ns<2)return
    nout=nr
    if(nc==1)then
      if(.not.present(packet).or..not.present(groups))return
      nout=1
      rows=size(packet,1);cols=size(packet,2)
    endif
    if(limit/(ld*nc*nout)<nk)return
    allocate(which(ns),local(ns),phase_id(ns),wrap(3,ns),stat=stat)
    if(stat/=0)return
    t=0;nphase=0
    do j=1,nk
      k=k0+j-1
      first_phase=nphase+1
      do a=1,map%multiplicity(k)
        if(t>=ns)return
        t=t+1
        s=map%operations(a,k)
        which(t)=s;local(t)=j
        gv=matmul(map%cart_rotation(:,:,s),map%rep_k(:,ir))-map%full_k(:,k)
        ! Reuse only identical wraps of the same full k point.
        do slot=first_phase,nphase
          if(all(wrap(:,slot)==gv))exit
        enddo
        if(slot>nphase)then
          nphase=slot
          wrap(:,slot)=gv
        endif
        phase_id(t)=slot
      enddo
    enddo
    if(t/=ns)return
    room=limit-ld*nc*nout*nk-int(ng,int64)*nphase
    if(room<=0)return
    ! Keep common spinor site orbits together to avoid recomputing rows.
    cap=int(min(48_int64*nc,int(ns,int64),room/((ld+no)*nc)))
    if(cap<1)return
    ! The optional budget covers just the extra raw density matrix.
    ! Divide before multiplying to avoid overflow in the size check.
    allocate(lookup(ng),phase(ng,nphase),stat=stat)
    if(stat/=0)return
    nphase=0
    do t=1,ns
      slot=phase_id(t)
      if(slot<=nphase)cycle
      nphase=slot
      gv=wrap(:,slot)
      do q=1,ng
        phase(q,slot)=op%phase(q,local(t))*exp(cmplx(0d0,dot_product(gv,matmul(map%cell,real(op%point(:,q),8)/op%n)),8))
      enddo
    enddo
    ! Only exact Cartesian signed permutations use the axial-vector path.
    ! Keep the original SU(2) product for all other stars.
    pauli=nc==2
    if(pauli)then
      do t=1,ns
        rot=abs(map%cart_rotation(:,:,which(t)))
        if(any(rot/=0d0.and.rot/=1d0).or.any(sum(rot,dim=1)/=1d0).or.any(sum(rot,dim=2)/=1d0))pauli=.false.
      enddo
    endif
    allocate(out(nc,nc,ng,nout,nk),stat=stat)
    if(stat/=0)return
    fresh=.false.
    if(present(budget).and..not.allocated(full))then
      if(budget/16_int64/ld>=ld)then
        allocate(full(ld,ld),stat=stat)
        fresh=stat==0
      endif
    endif
    whole=allocated(full)
    if(whole)then
      proj=>full
      stride=ng
    else
      stride=1
      allocate(ids(cap),left(no,nc*cap),panel(ld,nc*cap),stat=stat)
      if(stat/=0)then
        deallocate(out)
        return
      endif
      proj=>panel
    endif
    out=zero
    lookup=0
    if(whole)then
      do row=1,ng
        lookup(row)=row
      enddo
      if(fresh)then
        call zgemm('N','C',ng*nc,ng*nc,no,one,source,ng*nc,source,ng*nc,zero,proj,ng*nc)
        if(pauli)call decompose(ng)
      endif
    endif
    do i=1,nr
      if(nc==1)out=zero
      ! Bound the panel without changing the operation order.
      begin_op=1
      do while(begin_op<=ns)
        if(whole)then
          end_op=ns
        else
          used=0
          do t=begin_op,ns
            row=map%grid(points(i),which(t))
            if(lookup(row)/=0)cycle
            if(used==cap)exit
            used=used+1
            ids(used)=row;lookup(row)=used
            do x=1,nc
              left(:,nc*(used-1)+x)=conjg(source(row+(x-1)*ng,:,1))
            enddo
          enddo
          end_op=t-1
          ! Store conjugate transpose for unit-stride access over second points.
          call zgemm('N','N',ng*nc,nc*used,no,one,source,ng*nc,left,no,zero,proj,ng*nc)
          if(pauli)call decompose(used)
        endif
        do t=begin_op,end_op
          slot=phase_id(t)
          j=local(t);s=which(t)
          l=lookup(map%grid(points(i),s))
          if(.not.whole)l=nc*(l-1)+1
          fac=phase(points(i),slot)/map%multiplicity(k0+j-1)
          if(nc==1)then
            do q=1,ng
              out(1,1,q,1,j)=out(1,1,q,1,j)+fac*conjg(phase(q,slot)*proj(map%grid(q,s),l))
            enddo
          else if(pauli)then
            ! Magnetization transforms as det(R)*R, including reflections.
            rot=map%cart_rotation(:,:,s)
            axis=maxloc(abs(rot),dim=2)
            parity=merge(1d0,-1d0,modulo(axis(2)-axis(1),3)==1)
            do x=1,3
              sgn(x)=rot(x,axis(x))
            enddo
            sgn=sgn*(parity*product(sgn))
            offset=mod(axis,2)*ng
            col=l+(axis/2)*stride
            do q=1,ng
              r=map%grid(q,s)
              z=fac*conjg(phase(q,slot))
              out(1,1,q,i,j)=out(1,1,q,i,j)+z*proj(r,l)
              out(2,1,q,i,j)=out(2,1,q,i,j)+z*sgn(1)*proj(r+offset(1),col(1))
              out(1,2,q,i,j)=out(1,2,q,i,j)+z*sgn(2)*proj(r+offset(2),col(2))
              out(2,2,q,i,j)=out(2,2,q,i,j)+z*sgn(3)*proj(r+offset(3),col(3))
            enddo
          else
            u=spin(:,:,s)
            do q=1,ng
              r=map%grid(q,s)
              do y=1,2
                idx=r+(y-1)*ng
                v(:,y)=u(:,1)*conjg(proj(idx,l))+u(:,2)*conjg(proj(idx,l+stride))
              enddo
              do y=1,2
                w(:,y)=v(:,1)*conjg(u(y,1))+v(:,2)*conjg(u(y,2))
              enddo
              out(:,:,q,i,j)=out(:,:,q,i,j)+fac*conjg(phase(q,slot))*w
            enddo
          endif
        enddo
        if(.not.whole)lookup(ids(:used))=0
        begin_op=end_op+1
      enddo
      if(nc==1)then
        ! Flush each scalar row into the existing transpose buffer.
        do j=1,nk;do a=1,groups
          lo=1+(a-1)*cols;hi=lo-1+min(ng-lo+1,cols)
          peer=((i-1)/rows)*groups+a
          packet(mod(i-1,rows)+1,:hi-lo+1,j,peer)=out(1,1,lo:hi,1,j)
        enddo;enddo
      endif
      if(pauli)then
        ! Return to spin indices once after the little-group sum.
        do j=1,nk;do q=1,ng
          aa=out(1,1,q,i,j);bb=out(2,2,q,i,j)
          ab=out(2,1,q,i,j);ba=imag*out(1,2,q,i,j)
          out(1,1,q,i,j)=aa+bb;out(2,2,q,i,j)=aa-bb
          out(1,2,q,i,j)=ab-ba;out(2,1,q,i,j)=ab+ba
        enddo;enddo
      endif
    enddo
  contains
    subroutine decompose(count)
      integer,intent(in)::count
      integer::l,q
      complex(c_double_complex)::aa,ab,ba,bb
      ! Off-site blocks are generally non-Hermitian. Retain all
      ! four complex coefficients of (I,sigma_x,sigma_y,sigma_z).
      do l=1,merge(count,2*count,whole),merge(1,2,whole)
        do q=1,ng
          aa=conjg(proj(q,l));ab=conjg(proj(q+ng,l))
          ba=conjg(proj(q,l+stride));bb=conjg(proj(q+ng,l+stride))
          proj(q,l)=(aa+bb)*0.5d0
          proj(q+ng,l)=(ab+ba)*0.5d0
          proj(q,l+stride)=imag*(ab-ba)*0.5d0
          proj(q+ng,l+stride)=(aa-bb)*0.5d0
        enddo
      enddo
    end subroutine
  end subroutine

  subroutine prepare_projector(cache,source,ng,nc,nsym,nfirst)
    use iso_fortran_env,only:int64
    use ieee_arithmetic,only:ieee_is_finite
    type(compact_projector),intent(out)::cache
    complex(c_double_complex),intent(in)::source(:,:,:)
    integer,intent(in)::ng,nc,nsym,nfirst
    integer::nr,no,stat,count,dim,i,j,k,ic,pt
    integer(int64),parameter::limit=1048576_int64 ! 16 MiB complex scratch per rank
    complex(c_double_complex),allocatable::packed(:,:)
    complex(c_double_complex),parameter::one=(1d0,0d0),zero=(0d0,0d0)
    complex(c_double_complex)::z
    external zgemm
    nr=size(source,3);no=size(source,2)
    if(min(nr,no)<1.or.nsym<2.or.ng<1)return
    if(size(source,1,kind=int64)/=int(ng,int64)*nc)return
    allocate(cache%index_of(ng),stat=stat)
    if(stat/=0)return
    cache%index_of=0
    count=0
    ! Only identically zero rows may be removed. Use a common support
    ! over local representatives; stop scanning early for dense inputs.
    do k=1,nr;do j=1,no;do ic=1,nc;do pt=1,ng
      z=source(pt+(ic-1)*ng,j,k)
      if(.not.ieee_is_finite(real(z)).or..not.ieee_is_finite(aimag(z)))return
      if(cache%index_of(pt)/=0.or.z==zero)cycle
      count=count+1
      dim=count*nc
      if(dim>limit.or.int(dim,int64)*nr+no>limit/dim)return
      if(count>ng/4.or.int(count,int64)*count/ng>=int(nsym,int64)*nfirst)return
      cache%index_of(pt)=count
    enddo;enddo;enddo;enddo
    if(count==0)return
    allocate(packed(dim,no),cache%value(dim,dim,nr),stat=stat)
    if(stat/=0)then
      if(allocated(cache%value))deallocate(cache%value)
      return
    endif
    do k=1,nr
      packed=zero
      do j=1,no;do pt=1,ng
        i=cache%index_of(pt)
        if(i==0)cycle
        do ic=1,nc
          packed((i-1)*nc+ic,j)=source(pt+(ic-1)*ng,j,k)
        enddo
      enddo;enddo
      call zgemm('N','C',dim,dim,no,one,packed,dim,packed,dim,zero,cache%value(1,1,k),dim)
    enddo
    cache%ready=.true.
  end subroutine

  integer(c_int) function sp_fast_hse_general_cell_protocol() bind(C)
    sp_fast_hse_general_cell_protocol=1
  end function
  subroutine execute_strided_lanes(op,fr,fs,slot,pair_delta,rows,ns,done)
    type(exx_k_kernel),target,intent(inout) :: op
    complex(c_double_complex),intent(in) :: fr(:,:,:)
    complex(c_double_complex),intent(inout) :: fs(:,:,:)
    integer,intent(in) :: slot(:),pair_delta(:,:,:),rows,ns(3)
    logical,intent(out) :: done
    complex(c_double_complex),pointer,contiguous :: work(:)
    done=.false.
    if(op%contiguous_fft)return
    if(.not.allocated(op%omp_fft%forward))return
    if(op%omp_fft%groups/=1.or.size(op%omp_fft%forward)<2)return
    work(1:size(op%work))=>op%work
    call execute_orbit_lanes(op%omp_fft,work,fr,fs,slot,pair_delta,rows,size(fr,2),ns, &
      op%shift,op%kernel,.false.,op%threads_used)
    done=.true.
  end subroutine

  ! An OpenMP OpenBLAS may use a different runtime from the Fortran caller.
  ! Parent thread limits then do not constrain teams launched by other workers.
  ! Only pthread OpenBLAS supports the process-wide outer GEMM scope here.
#ifdef HAVE_EXX_OPENBLAS_THREADS
  logical function outer_gemm_safe()
    interface
      integer(c_int) function parallel_mode() bind(C,name="openblas_get_parallel")
        use iso_c_binding, only: c_int
      end function
    end interface
    outer_gemm_safe=parallel_mode()==1
  end function
#endif

  subroutine execute_orbit_lanes(plans,work,fr,fs,slot,pair_delta,rows,ncols,ns,shift,kernel,contiguous,threads)
    type(collinear_fft_plans),intent(in) :: plans
    complex(c_double_complex),contiguous,intent(inout) :: work(:)
    complex(c_double_complex),intent(in) :: fr(:,:,:)
    complex(c_double_complex),intent(inout) :: fs(:,:,:)
    integer,intent(in) :: slot(:),pair_delta(:,:,:),rows,ncols,ns(3),shift(:,:)
    real(c_double),intent(in) :: kernel(0:,0:,0:)
    logical,intent(in) :: contiguous
    integer,intent(out) :: threads
    integer :: b,lanes,nk,workers,w,lo,hi,ki,lane,r,g,offset(3),at,lane_stride,k_stride
    b=size(fr,1);lanes=b*size(fr,2);nk=size(slot);workers=size(plans%forward)
    lane_stride=1;k_stride=lanes
    if(contiguous)then
      lane_stride=nk;k_stride=1
    endif
    threads=1
    !$omp parallel do schedule(static) num_threads(workers) private(lo,hi,ki,lane,r,g,offset,at)
    do w=1,workers
!$    if(w==1)threads=omp_get_num_threads()
      lo=(plans%offset(w)-1)/lane_stride+1
      hi=lanes
      if(w<workers)hi=(plans%offset(w+1)-1)/lane_stride
      do ki=1,nk
        do lane=lo,hi
          r=1+modulo(lane-1,b);g=1+(lane-1)/b
          work(1+(lane-1)*lane_stride+(ki-1)*k_stride)=fr(r,g,slot(ki))
        enddo
      enddo
      call fftw_execute_dft(plans%forward(w),work(plans%offset(w):),work(plans%offset(w):))
      do ki=1,nk
        do lane=lo,hi
          r=1+modulo(lane-1,b);g=1+(lane-1)/b
          if(r>rows.or.g>ncols)cycle
          offset=modulo(pair_delta(:,g,r)-shift(:,ki),ns)
          at=1+(lane-1)*lane_stride+(ki-1)*k_stride
          work(at)=work(at)*kernel(offset(1),offset(2),offset(3))
        enddo
      enddo
      call fftw_execute_dft(plans%backward(w),work(plans%offset(w):),work(plans%offset(w):))
      do ki=1,nk
        do lane=lo,hi
          r=1+modulo(lane-1,b);g=1+(lane-1)/b
          fs(r,g,slot(ki))=work(1+(lane-1)*lane_stride+(ki-1)*k_stride)
        enddo
      enddo
    enddo
    !$omp end parallel do
  end subroutine

  ! Crystal orbits of unordered k pairs. No reciprocal wrapping: the
  ! fractional translation contributes only a common, cancelling phase.
  subroutine crystal_action(op,map,local,out,starts,counts,rank,comm,used,ierr)
#ifdef USE_MPI
    use mpi,only:MPI_Allgatherv,MPI_Reduce_scatter,MPI_DOUBLE_COMPLEX,MPI_SUM,MPI_SUCCESS
#endif
    use ieee_arithmetic,only:ieee_is_finite
    type(exx_k_kernel),intent(in)::op
    type(s_exx_symmetry_map),intent(in)::map
    complex(8),intent(in)::local(:,:,:)
    complex(8),intent(out)::out(:,:,:)
    integer,intent(in)::starts(:),counts(:),rank,comm
    logical,intent(out)::used
    integer,intent(out)::ierr
    integer::g,n,m,nk,nr,ns,nb,np,s,i,j,l,q,h,r,x,y,d,p,num,idx(3),dims(3),batch,stat,bad,total
    integer,allocatable::perm(:,:),seen(:,:),vol(:),disp(:)
    real(8),parameter::pi=acos(-1d0)
    real(8)::delta(3),q2,lat,dv,mu,cell(3,3),defect
    real(8),allocatable::weight(:)
    complex(8),allocatable::u(:,:,:),partial(:,:,:),a(:,:),b(:,:),f(:,:),back(:,:),v(:,:),w(:,:),c(:,:),rho(:,:)
    type(c_ptr)::fwd(2),inv(2)
    logical::mine
    used=.false.;ierr=0
    g=op%ng;n=op%n(1);m=op%mesh(1);nk=op%nk;nr=map%nrep;ns=map%nsym;nb=size(local,2);np=size(starts)
    lat=n*map%h(1);dv=product(map%h);mu=op%screening
    cell=map%cell
    do i=1,3
      cell(i,i)=cell(i,i)-lat
    enddo
    if(any(op%n/=n).or.maxval(abs(cell))>1d-12.or.mu<=0.or.nb<1)return
    ! Bound quadratic tables and keep FFTW strides and MPI counts in range.
    if(nk>512.or.ns>384.or.nb>46340.or.nr<1)return
    if(int(g,8)*nb*max(nb,nr)>huge(1))return
    ! Limit additional complex workspace to 512 MiB per rank including
    ! two matrix temporaries. The original orbit kernel stays resident.
    if(int(g,8)*nb*(nb+2*nr+8)+int(nb,8)*nb>33554432_8)return
    ierr=1
    allocate(perm(nk,ns),seen(nk,nk),vol(np),disp(np),weight(g),rho(g,nb**2),c(nb,nb), &
      u(g,nb,nr),partial(g,nb,nr),a(g,nb),b(g,nb),f(g,nb),back(g,nb),v(g,nb),w(g,nb),stat=stat)
    call comm_summation(merge(1,0,stat/=0),total,comm)
    if(total/=0)return
    ierr=0
    do s=1,ns
      do i=1,nk
        delta=matmul(map%rotation(:,:,s),map%full_k(:,i))
        do j=1,nk
          if(maxval(abs(delta-map%full_k(:,j)))<1d-12)exit
        enddo
        if(j>nk)return
        perm(i,s)=j
      enddo
    enddo
    ierr=1
    do l=1,np
      vol(l)=g*nb*count(map%first(:nr)>=starts(l).and.map%first(:nr)<starts(l)+counts(l))
      disp(l)=sum(vol(:l-1))
    enddo
    bad=0
    if(size(local)/=vol(rank+1).or.sum(vol)/=g*nb*nr.or.any(shape(local)/=shape(out)))bad=1
    call comm_summation(bad,total,comm)
    if(total/=0)return
#ifdef USE_MPI
    call MPI_Allgatherv(local,size(local),MPI_DOUBLE_COMPLEX,u,vol,disp,MPI_DOUBLE_COMPLEX,comm,stat)
    if(stat/=MPI_SUCCESS)return
#else
    u=local
#endif
    ! Test the entire occupied projector, allowing arbitrary unitary gauges.
    bad=0
    do r=rank+1,nr,np
      i=map%first(r)
      do l=1,map%multiplicity(i)
        v=u(map%grid(:,map%operations(l,i)),:,r)
        c=matmul(conjg(transpose(v)),u(:,:,r))*dv
        w=matmul(v,c)-u(:,:,r)
        defect=norm2(abs(w))*sqrt(dv)
        if(.not.ieee_is_finite(defect))bad=1
        if(defect>1d-11)bad=1
      enddo
    enddo
    call comm_summation(bad,total,comm)
    ierr=0
    if(total/=0)return
    ierr=1
    dims=n
    do q=1,2
      batch=merge(nb*(nb+1)/2,nb**2,q==1)
      fwd(q)=fftw_plan_many_dft(3,dims,batch,rho,dims,1,g,rho,dims,1,g,FFTW_FORWARD,FFTW_ESTIMATE)
      inv(q)=fftw_plan_many_dft(3,dims,batch,rho,dims,1,g,rho,dims,1,g,FFTW_BACKWARD,FFTW_ESTIMATE)
      if(.not.c_associated(fwd(q)).or..not.c_associated(inv(q)))bad=1
    enddo
    call comm_summation(bad,total,comm)
    if(total/=0)goto 900
    seen=0;num=0;partial=0
    do i=1,nk
      do j=i,nk
        if(seen(i,j)/=0)cycle
        mine=mod(num,np)==rank
        num=num+1
        if(mine)then
          delta=(map%full_k(:,i)-map%full_k(:,j))*lat*m/(2*pi)
          do h=1,g
            idx=[mod(h-1,n),mod((h-1)/n,n),(h-1)/(n*n)]
            idx=modulo(idx*m+nint(delta)+n*m/2,n*m)-n*m/2
            q2=sum(real(idx,8)**2)*(2*pi/(lat*m))**2
            if(q2==0)then
              weight(h)=pi/mu**2
            else
              weight(h)=4*pi*(1-exp(-q2/(4*mu**2)))/q2
            endif
            weight(h)=-weight(h)/(real(g,8)*nk)
          enddo
          a=u(map%grid(:,map%operations(1,i)),:,map%owner(i))
          b=u(map%grid(:,map%operations(1,j)),:,map%owner(j))
          q=merge(1,2,i==j)
          p=0
          do x=1,nb
            do y=merge(x,1,i==j),nb
              p=p+1
              rho(:,p)=a(:,x)*conjg(b(:,y))
            enddo
          enddo
          call fftw_execute_dft(fwd(q),rho,rho)
          do h=1,p
            rho(:,h)=rho(:,h)*weight
          enddo
          call fftw_execute_dft(inv(q),rho,rho)
          f=0;back=0;p=0
          do x=1,nb
            do y=merge(x,1,i==j),nb
              p=p+1
              f(:,x)=f(:,x)+rho(:,p)*b(:,y)
              if(i/=j)then
                back(:,y)=back(:,y)+conjg(rho(:,p))*a(:,x)
              else if(x/=y)then
                f(:,y)=f(:,y)+conjg(rho(:,p))*a(:,x)
              endif
            enddo
          enddo
        endif
        do s=1,ns
          do d=1,-1,-2
            x=perm(merge(i,j,d==1),s);y=perm(merge(j,i,d==1),s)
            if(seen(x,y)==num)cycle
            if(seen(x,y)/=0)goto 900
            seen(x,y)=num
            r=map%owner(x)
            if(.not.mine.or.x/=map%first(r))cycle
            if(d==1)then
              v=a(map%grid(:,s),:);w=f(map%grid(:,s),:)
            else
              v=b(map%grid(:,s),:);w=back(map%grid(:,s),:)
            endif
            c=matmul(conjg(transpose(v)),u(:,:,r))*dv
            partial(:,:,r)=partial(:,:,r)+matmul(w,c)
          enddo
        enddo
      enddo
    enddo
    if(any(seen==0))goto 900
#ifdef USE_MPI
    call MPI_Reduce_scatter(partial,out,vol,MPI_DOUBLE_COMPLEX,MPI_SUM,comm,stat)
    if(stat/=MPI_SUCCESS)goto 900
#else
    out=partial
#endif
    used=.true.;ierr=0
900 do q=1,2
      if(c_associated(fwd(q)))call fftw_destroy_plan(fwd(q))
      if(c_associated(inv(q)))call fftw_destroy_plan(inv(q))
    enddo
  end subroutine crystal_action

  subroutine apply_k_orbits(op,map,source,target,action,starts,counts,rep_start,rank,comm,transpose_tiles,ierr, &
                            reuse_rows,full_bytes,full_used,crystal_pairs,pairs_used)
    use communication, only: comm_bcast
    use ieee_arithmetic,only:ieee_is_finite
#ifdef USE_MPI
    use mpi, only: MPI_Irecv,MPI_Isend,MPI_Waitall,MPI_DOUBLE_COMPLEX,MPI_SUCCESS, &
      MPI_REQUEST_NULL,MPI_STATUSES_IGNORE
#endif
    implicit none
    type(exx_k_kernel),target,intent(inout) :: op
    type(s_exx_symmetry_map),intent(inout) :: map
    complex(c_double_complex),intent(in) :: source(:,:,:),target(:,:,:)
    complex(c_double_complex),intent(out) :: action(:,:,:)
    integer,intent(in) :: starts(:),counts(:),rep_start,rank,comm
    integer,intent(out) :: ierr
    interface
      subroutine transpose_tiles(send,recv,sendcounts,recvcounts,displs,comm)
        import c_double_complex
        implicit none
        complex(c_double_complex),intent(in) :: send(:)
        complex(c_double_complex),intent(out) :: recv(:)
        integer,intent(in) :: sendcounts(:),recvcounts(:),displs(:),comm
      end subroutine
      subroutine zgemm(ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc)
        import c_double_complex
        implicit none
        character,intent(in) :: ta,tb
        integer,intent(in) :: m,n,k,lda,ldb,ldc
        complex(c_double_complex),intent(in) :: alpha,beta,a(lda,*),b(ldb,*)
        complex(c_double_complex),intent(inout) :: c(ldc,*)
      end subroutine
    end interface
    integer :: ng,nk,b,np,km,nmsg,nfirst,nsym,nlocal,nt,nrep,ns(3),i,j,g,s,p,r,base,nactive,lo,rows,ki
    integer :: local_error,total_error
    integer :: sendcounts(size(starts)),recvcounts(size(starts)),displs(size(starts))
    integer :: workers,worker,blas_state(3)
    integer :: first_row,last_row,nrows,ndest,ii,ldrow
    integer,allocatable :: destinations(:)
    integer :: density_workers,no,nops,symop,full_index,rep,stat,band,active_blocks
    integer :: groups,chunk,row_blocks,tile,first_col,local_cols,block_id,col,tile_workers
    integer :: density_blocks,density_rows,batch_end,block,block_rows,row_offset,cache_phases
    character(16) :: group_setting
    logical :: overlap
#ifdef USE_MPI
    integer :: overlap_setting,peer,mpi_error,first_element
    integer,allocatable,asynchronous :: send_requests(:),recv_requests(:)
#endif
    complex(c_double_complex) :: weight,beta
    logical :: fused_fft
    integer :: a,dest,source_g,first_id,global_k,local_k,op_id,ip,offset(3),delta(3),c(3),idx(3)
    integer,allocatable :: forward(:,:),wrap(:,:,:),first(:),owner(:),operation(:),kperm(:,:),lookup(:)
    integer,allocatable :: inverse(:),slot(:),points(:)
    integer,allocatable :: pair_delta(:,:,:),target_k(:,:),reference_k(:)
    complex(c_double_complex),allocatable,target :: tile_work(:),fft_result(:)
    complex(c_double_complex),allocatable,target,asynchronous :: send(:),recv(:)
    complex(c_double_complex),pointer :: sb(:,:,:,:),rb(:,:,:,:),fs(:,:,:),fr(:,:,:),kw(:,:,:)
    complex(c_double_complex),allocatable :: rotated(:,:,:),selected(:,:,:),t(:,:,:),gauge(:,:),phase(:,:)
    complex(c_double_complex),allocatable :: row(:,:,:),contracted(:,:,:)
    complex(c_double_complex),allocatable :: density_tile(:,:,:)
    complex(c_double_complex),parameter :: one=(1d0,0d0),zero=(0d0,0d0)
    real(c_double) :: pi,scaled(3),v(3),length(3),angle,k0(3),axis_cell(3,3)
    type(compact_projector)::cache
    logical,optional,intent(in)::reuse_rows
    integer(c_int64_t),optional,intent(in)::full_bytes
    logical,optional,intent(out)::full_used
    complex(c_double_complex),allocatable::full_density(:,:)
    complex(c_double_complex),allocatable::tiles(:,:,:,:,:)
    logical,optional,intent(in)::crystal_pairs
    logical,optional,intent(out)::pairs_used
    logical :: general_cell,used
    if(present(pairs_used))pairs_used=.false.
    ierr=1;action=zero
    ng=op%ng;nk=op%nk;b=op%block;np=size(starts);nsym=map%nsym
    if(present(full_used))full_used=.false.
    nlocal=counts(rank+1);nt=size(target,2);nrep=size(target,3);ns=op%n*op%mesh
    local_error=0
    if(allocated(op%accelerator).or.op%nq/=nk)local_error=1
    if(size(target,1)/=ng.or.sum(counts)/=nk.or.any(shape(target)/=shape(action)))local_error=1
    if(any(op%n/=map%n).or.any(op%mesh/=op%mesh(1)))local_error=1
    call comm_summation(local_error,total_error,comm)
    if(total_error/=0)return
    if(present(crystal_pairs))then
      if(crystal_pairs)then
        local_error=0
        do i=1,size(source,3)
          do j=1,size(source,2)
            do g=1,size(source,1)
              if(.not.ieee_is_finite(real(source(g,j,i))).or..not.ieee_is_finite(aimag(source(g,j,i))))local_error=1
            enddo
          enddo
        enddo
        call comm_summation(local_error,total_error,comm)
        if(total_error/=0)return
        local_error=merge(1,0,any(shape(source)/=shape(target)))
        if(local_error==0)local_error=merge(1,0,any(source/=target))
        call comm_summation(local_error,total_error,comm)
        if(total_error==0)then
          call crystal_action(op,map,source,action,starts,counts,rank,comm,used,ierr)
          if(present(pairs_used))pairs_used=used
          if(ierr/=0.or.used)return
          action=zero;ierr=1
        endif
        if(rank==0)write(*,'(a)')'EXX_K_ALGORITHM fallback=orbits'
      endif
    endif
    allocate(forward(ng,nsym),wrap(3,ng,nsym),first(ng),owner(ng),operation(ng),gauge(ng,nsym))
    length=map%n*map%h;pi=acos(-1d0);k0=map%full_k(:,1)
    axis_cell=map%cell
    do i=1,3;axis_cell(i,i)=0d0;enddo
    general_cell=any(axis_cell/=0d0)
    do s=1,nsym
      do g=1,ng
        v=matmul(map%rotation(:,:,s),real(op%point(:,g),c_double)/op%n)+map%translation(:,s)
        c=nint(v*op%n);wrap(:,g,s)=floor(real(c,c_double)/op%n);c=modulo(c,op%n)
        forward(g,s)=1+c(1)+op%n(1)*(c(2)+op%n(2)*c(3))
      enddo
      do g=1,ng
        source_g=map%grid(g,s)
        if(general_cell)then
          angle=dot_product(k0,matmul(map%cell,real(op%point(:,source_g)-op%point(:,g),c_double)/op%n))
        else
          angle=sum(k0*map%h*real(op%point(:,source_g)-op%point(:,g),c_double))
        endif
        gauge(g,s)=exp(cmplx(0d0,angle,c_double))
      enddo
    enddo
    owner=0;operation=0;nfirst=0
    do g=1,ng
      if(owner(g)/=0)cycle
      nfirst=nfirst+1;first(nfirst)=g
      do s=1,nsym
        dest=forward(g,s)
        if(owner(dest)/=0)cycle
        owner(dest)=nfirst;operation(dest)=s
      enddo
    enddo
    deallocate(forward)
    allocate(kperm(nk,nsym),lookup(nk))
    lookup=0
    do i=1,nk
      if(general_cell)then
        scaled=matmul(transpose(map%cell),map%full_k(:,i)-k0)*op%mesh/(2*pi)
      else
        scaled=(map%full_k(:,i)-k0)*length*op%mesh/(2*pi)
      endif
      idx=modulo(nint(scaled),op%mesh)
      j=1+idx(1)+op%mesh(1)*(idx(2)+op%mesh(2)*idx(3));lookup(j)=i
    enddo
    do s=1,nsym;do i=1,nk
      if(general_cell)then
        v=matmul(transpose(map%cart_rotation(:,:,s)),map%full_k(:,i))
        scaled=matmul(transpose(map%cell),v-k0)*op%mesh/(2*pi)
      else
        v=matmul(transpose(map%rotation(:,:,s)),map%full_k(:,i))
        scaled=(v-k0)*length*op%mesh/(2*pi)
      endif
      if(maxval(abs(scaled-anint(scaled)))>1d-8)return
      idx=modulo(nint(scaled),op%mesh)
      j=1+idx(1)+op%mesh(1)*(idx(2)+op%mesh(2)*idx(3));kperm(i,s)=lookup(j)
      if(kperm(i,s)<1)return
    enddo;enddo
    deallocate(lookup)
    ! A star remains on one k owner, including all inverse-rotated targets.
    allocate(target_k(nsym,nrep),reference_k(nrep))
    local_error=0
    do j=1,nrep
      global_k=map%first(rep_start+j-1)
      reference_k(j)=global_k-starts(rank+1)+1
      do s=1,nsym
        local_k=kperm(global_k,s)-starts(rank+1)+1
        target_k(s,j)=local_k
        if(local_k<1.or.local_k>nlocal)local_error=1
      enddo
    enddo
    call comm_summation(local_error,total_error,comm)
    if(total_error/=0)return
    ! Distribute representative rows only by default. Each row retains all second-coordinate points.
    groups=1
    if(rank==0)then
      call get_environment_variable('SALMON_EXX_ORBIT_COLUMN_GROUPS',group_setting,status=stat)
      if(stat==0)then
        read(group_setting,*,iostat=stat)groups
        if(stat/=0)groups=1
      endif
    endif
    call comm_bcast(groups,comm,0)
    groups=max(1,min(groups,np,ng))
    chunk=1+(ng-1)/groups
    groups=1+(ng-1)/chunk
    row_blocks=np/groups
    density_blocks=1
    if(rank==0)then
      call get_environment_variable('SALMON_EXX_ORBIT_DENSITY_ROWS',group_setting,status=stat)
      if(stat==0)then
        read(group_setting,*,iostat=stat)density_blocks
        if(stat/=0)density_blocks=1
      endif
    endif
    call comm_bcast(density_blocks,comm,0)
    density_blocks=max(1,min(density_blocks,row_blocks))
    density_rows=b*density_blocks
    cache_phases=1
    if(rank==0)then
      call get_environment_variable('SALMON_EXX_SYMMETRY_CACHE',group_setting,status=stat)
      if(stat==0.and.trim(group_setting)=='0')cache_phases=0
    endif
    call comm_bcast(cache_phases,comm,0)
    call prepare_projector(cache,source,ng,1,nsym,nfirst)
    if(cache_phases==1.and..not.cache%ready)call symmetry_cache_phases(map,starts(rank+1),nlocal)
    overlap=.false.
#ifdef USE_MPI
    if(groups>1)then
      overlap_setting=1
      if(rank==0)then
        call get_environment_variable('SALMON_EXX_ORBIT_OVERLAP',group_setting,status=stat)
        if(stat==0.and.trim(group_setting)=='0')overlap_setting=0
      endif
      call comm_bcast(overlap_setting,comm,0)
      overlap=overlap_setting==1
    endif
    if(overlap)then
      allocate(send_requests(np),recv_requests(np))
  allocate(fft_result(b*chunk*maxval(counts)*np))
    endif
#endif
    km=maxval(counts);nmsg=b*chunk*km
    displs=[((p-1)*nmsg,p=1,np)]
    workers=1
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS) || defined(HAVE_EXX_OPENBLAS_THREADS)
!$  if(nrep>0)workers=min(ng,omp_get_max_threads())
#endif
    no=size(source,2);nops=0
    do j=1,nlocal
      nops=max(nops,map%multiplicity(starts(rank+1)+j-1))
    enddo
    density_workers=1
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS) || defined(HAVE_EXX_OPENBLAS_THREADS)
!$  density_workers=min(max(1,nlocal*groups*min(row_blocks,(nfirst+b-1)/b)),omp_get_max_threads())
#endif
#ifdef HAVE_EXX_OPENBLAS_THREADS
    if(.not.outer_gemm_safe())then
      workers=1
      density_workers=1
    endif
#endif
    allocate(send(nmsg*np),recv(nmsg*np),points(row_blocks*b),t(ng,nt,nrep),phase(27,nrep))
    if(.not.cache%ready)allocate(rotated(ng,no,nlocal),selected(density_rows,no,density_workers))
    if(density_blocks>1)allocate(density_tile(density_rows,chunk,density_workers))
    ! Bound per-thread working storage. Fall back to one row on
    ! allocation pressure, with no change to the MPI layout.
    ldrow=max(1,min(32,262144/max(1,ng)))
    allocate(destinations(ng))
    allocate(row(ng,ldrow,workers),contracted(ldrow,nt,workers),stat=stat)
    if(stat/=0)then
      if(allocated(row))deallocate(row)
      if(allocated(contracted))deallocate(contracted)
      ldrow=1
      allocate(row(ng,ldrow,workers),contracted(ldrow,nt,workers))
    endif
    allocate(pair_delta(3,chunk,b))
    if(groups>1)then
      tile_workers=1
!$    tile_workers=min(b*chunk,omp_get_max_threads())
      allocate(tile_work(b*chunk*nk))
      local_error=0
      if(rank<row_blocks*groups)then
        if(op%orbit_tile_lanes/=b*chunk.or.op%orbit_tile_workers/=tile_workers.or. &
           (op%orbit_tile_contiguous.neqv.op%contiguous_fft))then
          call collinear_fft_create(op%omp_orbit_tile,op%mesh,nk,b*chunk,b*chunk,op%contiguous_fft,tile_work,local_error)
          op%orbit_tile_lanes=0
          if(local_error==0)op%orbit_tile_lanes=b*chunk
          op%orbit_tile_workers=tile_workers
          op%orbit_tile_contiguous=op%contiguous_fft
        endif
      endif
      call comm_summation(local_error,total_error,comm)
      if(total_error/=0)return
    endif
    sb(1:b,1:chunk,1:km,1:np)=>send;rb(1:b,1:chunk,1:km,1:np)=>recv
    fs(1:b,1:chunk,1:km*np)=>send;fr(1:b,1:chunk,1:km*np)=>recv
    if(overlap)fs(1:b,1:chunk,1:km*np)=>fft_result
    allocate(inverse(nk),slot(nk))
    do i=1,nk;inverse(op%order(i))=i;enddo
    do p=1,np;do j=1,counts(p)
      slot(inverse(starts(p)+j-1))=j+(p-1)*km
    enddo;enddo
    deallocate(inverse)
    do j=1,nrep
      global_k=map%first(rep_start+j-1);local_k=reference_k(j)
      do i=1,nt;t(:,i,j)=target(:,i,j)*op%phase(:,local_k);enddo
      do i=1,27
        delta=[mod(i-1,3)-1,mod((i-1)/3,3)-1,(i-1)/9-1]
        if(general_cell)then
          angle=dot_product(map%full_k(:,global_k),matmul(map%cell,real(delta,c_double)))
        else
          angle=sum(map%full_k(:,global_k)*length*delta)
        endif
        phase(i,j)=exp(cmplx(0d0,angle,c_double))
      enddo
    enddo
    if(rank==0)write(*,'(a,2i12)')'EXX_FFT_ORBITS first points/full: ',nfirst,ng
    if(rank==0.and.groups>1)write(*,'(a,2i8)')'EXX_ORBIT_COLUMN_GROUPS groups/columns: ',groups,chunk
    if(rank==0.and.overlap)write(*,'(a)')'EXX_ORBIT_OVERLAP nonblocking forward transpose'
    do base=1,nfirst,row_blocks*b
      nactive=min(row_blocks*b,nfirst-base+1);points(:nactive)=first(base:base+nactive-1)
      if(present(reuse_rows))then
        if(reuse_rows.and..not.cache%ready) &
          call star_tiles(op,map,source,points(:nactive),starts(rank+1),nlocal,rep_start,1,tiles, &
                          full_density,full_bytes,packet=sb,groups=groups)
        if(present(full_used))full_used=allocated(full_density).and.allocated(tiles)
      endif
      active_blocks=(nactive+b-1)/b
      sendcounts=0;recvcounts=0
      sendcounts(:active_blocks*groups)=b*chunk*nlocal
      if(rank<active_blocks*groups)recvcounts=b*chunk*counts
#ifdef HAVE_EXX_OPENBLAS_THREADS
      blas_state=0
      if(density_workers>1)then
        call exx_blas_thread_control(1,blas_state)
        if(blas_state(1)==0)density_workers=1
      endif
#endif
      !$omp parallel if(density_workers>1) num_threads(density_workers) &
      !$omp private(worker,symop,j,p,full_index,rep,stat,band,lo,rows,r,weight,beta,block_id,first_col,local_cols) &
      !$omp private(batch_end,block,block_rows,row_offset,tile) &
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS)
      !$omp private(blas_state)
      blas_state=0
      if(density_workers>1)call exx_blas_thread_control(1,blas_state)
#else
      !$omp shared(blas_state)
#endif
      worker=1
!$  worker=omp_get_thread_num()+1
      !$omp do collapse(2) schedule(static)
      do p=1,active_blocks*groups
        do j=1,nlocal
          block_id=(p-1)/groups
          rows=min(b,nactive-block_id*b)
          first_col=1+mod(p-1,groups)*chunk
          local_cols=min(chunk,ng-first_col+1)
          if(no==0)then
            sb(:,:,j,p)=zero
          else
            sb(rows+1:,:,j,p)=zero
            sb(:rows,local_cols+1:,j,p)=zero
          endif
        enddo
      enddo
      !$omp end do
      if(allocated(tiles))then
        ! Active rows have already been packed.
        continue
      else if(cache%ready)then
        !$omp do schedule(static)
        do j=1,nlocal
          call cached_scalar(j)
        enddo
        !$omp end do
      else
      ! Preserve the little-group sum order while sharing one transformed source across its row blocks.
      do symop=1,nops
        !$omp do schedule(static)
        do j=1,nlocal
          full_index=starts(rank+1)+j-1
          if(symop>map%multiplicity(full_index))cycle
          rep=map%owner(full_index)-rep_start+1
          call symmetry_transform(map,full_index,symop,source(:,:,rep),rotated(:,:,j),stat)
          if(stat/=0)error stop 'HSE symmetry source transformation failed'
          do band=1,no
            rotated(:,band,j)=rotated(:,band,j)*op%phase(:,j)
          enddo
        enddo
        !$omp end do
        beta=one
        if(symop==1)beta=zero
        !$omp do collapse(2) schedule(static)
        do p=1,((active_blocks+density_blocks-1)/density_blocks)*groups
          do j=1,nlocal
            full_index=starts(rank+1)+j-1
            if(symop>map%multiplicity(full_index).or.no==0)cycle
            block_id=((p-1)/groups)*density_blocks
            batch_end=min(active_blocks,block_id+density_blocks)
            lo=block_id*b+1;rows=min(batch_end*b,nactive)-lo+1
            tile=mod(p-1,groups)
            first_col=1+tile*chunk
            local_cols=min(chunk,ng-first_col+1)
            weight=cmplx(1d0/map%multiplicity(full_index),0d0,c_double)
            do band=1,no
              do r=1,rows
                selected(r,band,worker)=rotated(points(lo+r-1),band,j)
              enddo
            enddo
            if(density_blocks==1)then
              call zgemm('N','C',rows,local_cols,no,weight,selected(1,1,worker),b, &
                rotated(first_col,1,j),ng,beta,sb(:,:,j,p),b)
            else
              call zgemm('N','C',rows,local_cols,no,weight,selected(1,1,worker),density_rows, &
                rotated(first_col,1,j),ng,zero,density_tile(1,1,worker),density_rows)
              do block=block_id,batch_end-1
                row_offset=(block-block_id)*b
                block_rows=min(b,rows-row_offset)
                if(symop==1)then
                  sb(:block_rows,:local_cols,j,block*groups+tile+1)= &
                    density_tile(row_offset+1:row_offset+block_rows,:local_cols,worker)
                else
                  sb(:block_rows,:local_cols,j,block*groups+tile+1)= &
                    sb(:block_rows,:local_cols,j,block*groups+tile+1)+ &
                    density_tile(row_offset+1:row_offset+block_rows,:local_cols,worker)
                endif
              enddo
            endif
          enddo
        enddo
        !$omp end do
      enddo
      endif
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS)
      call exx_blas_thread_control(0,blas_state)
#endif
      !$omp end parallel
#ifdef HAVE_EXX_OPENBLAS_THREADS
      call exx_blas_thread_control(0,blas_state)
#endif
      block_id=rank/groups;tile=mod(rank,groups)
      first_col=1+tile*chunk;local_cols=min(chunk,ng-first_col+1)
      rows=max(0,min(b,nactive-block_id*b))
#ifdef USE_MPI
      if(overlap)then
        recv_requests=MPI_REQUEST_NULL;send_requests=MPI_REQUEST_NULL
        do peer=1,np
          if(recvcounts(peer)==0)cycle
          first_element=displs(peer)+1
          call MPI_Irecv(recv(first_element:),recvcounts(peer),MPI_DOUBLE_COMPLEX,peer-1,0,comm, &
            recv_requests(peer),mpi_error)
          if(mpi_error/=MPI_SUCCESS)error stop "HSE orbit nonblocking receive failed"
        enddo
        do peer=1,np
          if(sendcounts(peer)==0)cycle
          first_element=displs(peer)+1
          call MPI_Isend(send(first_element:),sendcounts(peer),MPI_DOUBLE_COMPLEX,peer-1,0,comm, &
            send_requests(peer),mpi_error)
          if(mpi_error/=MPI_SUCCESS)error stop "HSE orbit nonblocking send failed"
        enddo
        call MPI_Waitall(np,recv_requests,MPI_STATUSES_IGNORE,mpi_error)
        if(mpi_error/=MPI_SUCCESS)error stop "HSE orbit receive completion failed"
      else
#endif
        call transpose_tiles(send,recv,sendcounts,recvcounts,displs,comm)
#ifdef USE_MPI
      endif
#endif
      if(rows>0)then
      ! The point-pair displacement is independent of the FFT k index.
      do r=1,rows
        a=first(base+block_id*b+r-1)
        do g=1,local_cols
          pair_delta(:,g,r)=op%point(:,a)-op%point(:,first_col+g-1)
        enddo
      enddo
      if(groups>1)then
        call execute_orbit_lanes(op%omp_orbit_tile,tile_work,fr,fs,slot,pair_delta,rows,local_cols,ns, &
          op%shift,op%kernel,op%contiguous_fft,op%threads_used)
      else
      call execute_strided_lanes(op,fr,fs,slot,pair_delta,rows,ns,fused_fft)
      if(.not.fused_fft)then
      if(op%contiguous_fft)then
        kw(1:nk,1:b,1:ng)=>op%work
        !$omp parallel do private(ki,r) schedule(static)
        do g=1,ng
          do r=1,b;do ki=1,nk
            kw(ki,r,g)=fr(r,g,slot(ki))
          enddo;enddo
        enddo
        !$omp end parallel do
      else
        !$omp parallel do schedule(static)
        do ki=1,nk;op%work(:,:,ki)=fr(:,:,slot(ki));enddo
        !$omp end parallel do
      endif
      call execute_kernel_fft(op,op%forward)
      !$omp parallel do collapse(2) private(r,offset) schedule(static)
      do ki=1,nk;do g=1,ng;do r=1,rows
        offset=modulo(pair_delta(:,g,r)-op%shift(:,ki),ns)
        if(op%contiguous_fft)then
          kw(ki,r,g)=kw(ki,r,g)*op%kernel(offset(1),offset(2),offset(3))
        else
          op%work(r,g,ki)=op%work(r,g,ki)*op%kernel(offset(1),offset(2),offset(3))
        endif
      enddo;enddo;enddo
      !$omp end parallel do
      call execute_kernel_fft(op,op%backward)
      if(op%contiguous_fft)then
        !$omp parallel do private(g,r) schedule(static)
        do ki=1,nk
          do g=1,ng;do r=1,b
            fs(r,g,slot(ki))=kw(ki,r,g)
          enddo;enddo
        enddo
        !$omp end parallel do
      else
        !$omp parallel do schedule(static)
        do ki=1,nk;fs(:,:,slot(ki))=op%work(:,:,ki);enddo
        !$omp end parallel do
      endif
      endif
      endif
      endif
#ifdef USE_MPI
      if(overlap)then
        call MPI_Waitall(np,send_requests,MPI_STATUSES_IGNORE,mpi_error)
        if(mpi_error/=MPI_SUCCESS)error stop 'HSE orbit forward completion failed'
        call transpose_tiles(fft_result,recv,recvcounts,sendcounts,displs,comm)
      else
#endif
        call transpose_tiles(send,recv,recvcounts,sendcounts,displs,comm)
#ifdef USE_MPI
      endif
#endif
      ! Reconstruct only representative-target rows; no expanded target/action.
      if(nrep==0)cycle
      ndest=0
      do dest=1,ng
        if(owner(dest)<base.or.owner(dest)-base>=nactive)cycle
        ndest=ndest+1
        destinations(ndest)=dest
      enddo
#ifdef HAVE_EXX_OPENBLAS_THREADS
      blas_state=0
      if(workers>1)then
        call exx_blas_thread_control(1,blas_state)
        if(blas_state(1)==0)workers=1
      endif
#endif
      !$omp parallel if(workers>1) num_threads(workers) &
      !$omp private(worker,first_id,p,r,a,op_id,j,local_k,g,source_g,delta,ip,col,tile,dest,ii,last_row,nrows) &
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS)
      !$omp private(blas_state)
      blas_state=0
      if(workers>1)call exx_blas_thread_control(1,blas_state)
#else
      !$omp shared(blas_state)
#endif
      worker=1
!$    worker=omp_get_thread_num()+1
      !$omp do schedule(static)
      do first_row=1,ndest,ldrow
        last_row=first_row+min(ldrow-1,ndest-first_row)
        nrows=last_row-first_row+1
        do j=1,nrep
          do ii=1,nrows
            dest=destinations(first_row+ii-1)
            first_id=owner(dest)
            p=(first_id-base)/b+1;r=mod(first_id-base,b)+1
            a=first(first_id);op_id=operation(dest)
            local_k=target_k(op_id,j)
            do g=1,ng
              source_g=map%grid(g,op_id)
              delta=wrap(:,source_g,op_id)-wrap(:,a,op_id)
              if(any(abs(delta)>1))error stop 'EXX orbit wrap exceeds one cell'
              ip=1+delta(1)+1+3*(delta(2)+1+3*(delta(3)+1))
              col=1+mod(source_g-1,chunk)
              tile=(source_g-1)/chunk
              row(g,ii,worker)=rb(r,col,local_k,(p-1)*groups+tile+1)*phase(ip,j)*gauge(dest,op_id)*conjg(gauge(g,op_id))
            enddo
          enddo
          ! Rows already include the complex gauge. Transpose without conjugation.
          call zgemm('T','N',nrows,nt,ng,-one/real(nk,c_double),row(1,1,worker),ng,t(1,1,j),ng, &
                     zero,contracted(1,1,worker),ldrow)
          local_k=reference_k(j)
          do ii=1,nrows
            dest=destinations(first_row+ii-1)
            action(dest,:,j)=contracted(ii,:,worker)*conjg(op%phase(dest,local_k))
          enddo
        enddo
      enddo
      !$omp end do nowait
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS)
      call exx_blas_thread_control(0,blas_state)
#endif
      !$omp end parallel
#ifdef HAVE_EXX_OPENBLAS_THREADS
      call exx_blas_thread_control(0,blas_state)
#endif
    enddo
    ierr=0
  contains
    subroutine cached_scalar(local)
      integer,intent(in)::local
      integer::full,ir,mult,which,rot,left_id,right_id,pt,q,ii,rr,cc,peer_id
      real(c_double)::gv(3)
      complex(c_double_complex)::lf,rf
      full=starts(rank+1)+local-1
      ir=map%owner(full)
      mult=map%multiplicity(full)
      sb(:,:,local,:active_blocks*groups)=zero
      do which=1,mult
        rot=map%operations(which,full)
        gv=matmul(map%cart_rotation(:,:,rot),map%rep_k(:,ir))-map%full_k(:,full)
        do ii=1,nactive
          pt=points(ii)
          left_id=cache%index_of(map%grid(pt,rot))
          if(left_id==0)cycle
          rr=mod(ii-1,b)+1
          lf=op%phase(pt,local)*exp(cmplx(0d0,dot_product(gv,matmul(map%cell,real(op%point(:,pt),8)/op%n)),8))/mult
          do q=1,ng
            right_id=cache%index_of(map%grid(q,rot))
            if(right_id==0)cycle
            cc=mod(q-1,chunk)+1
            peer_id=((ii-1)/b)*groups+(q-1)/chunk+1
            rf=op%phase(q,local)*exp(cmplx(0d0,dot_product(gv,matmul(map%cell,real(op%point(:,q),8)/op%n)),8))
            sb(rr,cc,local,peer_id)=sb(rr,cc,local,peer_id)+lf*conjg(rf)*cache%value(left_id,right_id,ir-rep_start+1)
          enddo
        enddo
      enddo
    end subroutine
  end subroutine

  subroutine apply_spinor_k_orbits(op,map,source,target,action,starts,counts, &
                                  rep_start,rank,comm,transpose_tiles,ierr,representatives,reuse_rows,full_bytes,full_used)
    use communication, only: comm_summation,comm_bcast
    use,intrinsic :: ieee_arithmetic,only:ieee_is_finite
    use iso_fortran_env,only:int64
    use exx_k_exchange, only: exx_k_kernel
    use exx_symmetry, only: s_exx_symmetry_map,symmetry_spin_rotation
    implicit none
    type(exx_k_kernel),target,intent(inout) :: op
    type(s_exx_symmetry_map),intent(in) :: map
    ! Representative inputs are periodic spinors. Legacy full-star inputs
    ! already include both the Bloch phase and the little-group weight.
    logical,optional,intent(in)::representatives
    logical::direct
    type(compact_projector)::cache
    logical,optional,intent(in)::reuse_rows
    integer(c_int64_t),optional,intent(in)::full_bytes
    logical,optional,intent(out)::full_used
    complex(c_double_complex),allocatable::full_density(:,:)
    complex(c_double_complex),allocatable::tiles(:,:,:,:,:)
    integer(int64)::right_start
    integer::tile_rows
    complex(c_double_complex),allocatable::rho(:,:,:),lhs(:,:,:),rhs(:,:,:)
    complex(c_double_complex),contiguous,target,intent(in) :: source(:,:,:)
    complex(c_double_complex),intent(in) :: target(:,:,:)
    complex(c_double_complex),intent(out) :: action(:,:,:)
    integer,intent(in) :: starts(:),counts(:),rep_start,rank,comm
    integer,intent(out) :: ierr
    interface
      subroutine transpose_tiles(send,recv,sendcounts,recvcounts,displs,comm)
        import c_double_complex
        implicit none
        complex(c_double_complex),intent(in) :: send(:)
        complex(c_double_complex),intent(out) :: recv(:)
        integer,intent(in) :: sendcounts(:),recvcounts(:),displs(:),comm
      end subroutine
      subroutine zgemm(ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc)
        import c_double_complex
        implicit none
        character,intent(in) :: ta,tb
        integer,intent(in) :: m,n,k,lda,ldb,ldc
        complex(c_double_complex),intent(in) :: alpha,beta,a(lda,*),b(ldb,*)
        complex(c_double_complex),intent(inout) :: c(ldc,*)
      end subroutine
    end interface
    integer :: ng,nk,b,np,km,nmsg,nfirst,nsym,nlocal,nt,nrep,ns(3),i,j,g,s,p,r,base,nactive,lo,rows,dest_rows
    integer :: local_error,total_error,component,spin_left,spin_right
    integer :: settings(14),expected(14),divisor,chunk,colbase,ncols,stat,nchars
    integer :: nsource,density_workers,band,active_blocks
    integer :: sendcounts(size(starts)),recvcounts(size(starts)),displs(size(starts))
    character(32) :: setting
    integer :: workers,worker,fft_workers,blas_state(3)
    integer,allocatable :: pair_delta(:,:,:)
    integer :: a,dest,source_g,global_k,local_k,delta(3),c(3),idx(3)
    integer,parameter :: batch_limit=32
    integer :: batch,nbatch,ldrow
    integer,allocatable :: head(:),next_dest(:),batch_first(:),batch_size(:)
    integer,allocatable :: forward(:,:),wrap(:,:,:),first(:),owner(:),operation(:),kperm(:,:),lookup(:)
    integer,allocatable :: inverse(:),slot(:),points(:)
    complex(c_double_complex),allocatable,target :: send(:),recv(:),flat(:)
    complex(c_double_complex),allocatable :: spin_rotation(:,:,:)
    complex(c_double_complex),allocatable :: phased(:,:,:)
    complex(c_double_complex),pointer,contiguous :: source_flat(:)
    complex(c_double_complex),pointer :: sb(:,:,:,:),rb(:,:,:,:),fs(:,:,:),fr(:,:,:)
    complex(c_double_complex),allocatable :: left(:,:,:),t(:,:,:),row(:,:,:),contracted(:,:,:),gauge(:,:),phase(:,:)
    complex(c_double_complex),parameter :: one=(1d0,0d0),zero=(0d0,0d0)
    real(c_double) :: pi,scaled(3),v(3),angle,k0(3)
    direct=.false.
    if(present(representatives))direct=representatives
    ierr=1;action=zero;op%threads_used=1;op%pair_fft_pairs=0_int64
    ng=op%ng;nk=op%nk;b=op%block;np=size(starts);nsym=map%nsym
    nt=size(target,2);nrep=size(target,3);ns=op%n*op%mesh
    local_error=0
    if(size(counts)/=np.or.rank<0.or.rank>=np.or.np<1)local_error=1
    if(min(ng,nk,b,nsym)<1.or.any(counts<0).or.any(starts<1))local_error=1
    if(allocated(op%accelerator).or.op%nq/=nk)local_error=1
    if(.not.allocated(op%phase))local_error=1
    if(ng>huge(ng)/2.or.nk>=huge(nk))local_error=1
    if(size(target,1,kind=int64)/=2_int64*ng.or.sum(int(counts,int64))/=nk)local_error=1
    if(any(shape(target)/=shape(action)))local_error=1
    if(any(op%n/=map%n))local_error=1
    call comm_summation(local_error,total_error,comm)
    if(total_error/=0)return
    if(present(full_used))full_used=.false.
    nlocal=counts(rank+1);nsource=size(source,2)
    if(size(source,1)/=2*ng.or.size(source,3)/=merge(nrep,nlocal,direct))local_error=1
    if(starts(1)/=1.or.op%phase_start/=starts(rank+1))local_error=1
    do p=2,np
      if(starts(p)/=starts(p-1)+counts(p-1))local_error=1
    enddo
    if(size(op%phase,2)/=nlocal.or.rep_start<1.or.int(rep_start,int64)+nrep>int(map%nrep,int64)+1)local_error=1
    if(direct.and.local_error==0)then
      if(map%first(rep_start)/=starts(rank+1).or.map%first(rep_start+nrep)/=starts(rank+1)+nlocal)local_error=1
      do j=1,nrep;do i=1,nsource;do g=1,2*ng
        if(.not.ieee_is_finite(real(source(g,i,j))).or..not.ieee_is_finite(aimag(source(g,i,j))))local_error=1
      enddo;enddo;enddo
    endif
    if(maxval(counts)>0)then
      if(int(b,int64)*ng>int(huge(nmsg),int64)/np/maxval(counts))local_error=1
    endif
    divisor=4;setting=' '
    call get_environment_variable('SALMON_EXX_ORBIT_TILE_DIVISOR',setting,length=nchars,status=stat)
    if(stat/=1)then
      if(stat/=0.or.nchars<1.or.nchars>len(setting))then
        local_error=1
      else if(verify(setting(:nchars),'0123456789')/=0)then
        local_error=1
      else
        read(setting(:nchars),*,iostat=stat)divisor
        if(stat/=0.or.divisor<1)local_error=1
      endif
    endif
    settings=[op%n,op%mesh,ng,nk,b,nsym,nt,map%nrep,divisor,merge(1,0,direct)];expected=settings
    call comm_bcast(expected,comm,0)
    if(any(settings/=expected))local_error=1
    do j=1,nrep;do i=1,nt;do g=1,2*ng
      if(.not.ieee_is_finite(real(target(g,i,j))).or..not.ieee_is_finite(aimag(target(g,i,j))))local_error=1
    enddo;enddo;enddo
    call comm_summation(local_error,total_error,comm)
    if(total_error/=0)return
    allocate(forward(ng,nsym),wrap(3,ng,nsym),first(ng),owner(ng),operation(ng),gauge(ng,nsym))
    allocate(spin_rotation(2,2,nsym))
    do s=1,nsym
      call symmetry_spin_rotation(map%cart_rotation(:,:,s),spin_rotation(:,:,s),local_error)
      if(local_error/=0)return
    enddo
    pi=acos(-1d0);k0=map%full_k(:,1)
    do s=1,nsym
      do g=1,ng
        v=matmul(map%rotation(:,:,s),real(op%point(:,g),c_double)/op%n)+map%translation(:,s)
        c=nint(v*op%n);wrap(:,g,s)=floor(real(c,c_double)/op%n);c=modulo(c,op%n)
        forward(g,s)=1+c(1)+op%n(1)*(c(2)+op%n(2)*c(3))
      enddo
      do g=1,ng
        source_g=map%grid(g,s)
        angle=dot_product(k0,matmul(map%cell,real(op%point(:,source_g)-op%point(:,g),c_double)/op%n))
        gauge(g,s)=exp(cmplx(0d0,angle,c_double))
      enddo
    enddo
    owner=0;operation=0;nfirst=0
    do g=1,ng
      if(owner(g)/=0)cycle
      nfirst=nfirst+1;first(nfirst)=g
      do s=1,nsym
        dest=forward(g,s)
        if(owner(dest)/=0)cycle
        owner(dest)=nfirst;operation(dest)=s
      enddo
    enddo
    ! Ownership is complete; do not overlap this map with exchange scratch.
    ! Retain the inverse grid map to stream second-coordinate tiles.
    allocate(kperm(nk,nsym),lookup(nk))
    lookup=0
    do i=1,nk
      scaled=matmul(transpose(map%cell),map%full_k(:,i)-k0)*op%mesh/(2*pi)
      idx=modulo(nint(scaled),op%mesh)
      j=1+idx(1)+op%mesh(1)*(idx(2)+op%mesh(2)*idx(3));lookup(j)=i
    enddo
    do s=1,nsym;do i=1,nk
      v=matmul(transpose(map%cart_rotation(:,:,s)),map%full_k(:,i))
      scaled=matmul(transpose(map%cell),v-k0)*op%mesh/(2*pi)
      if(maxval(abs(scaled-anint(scaled)))>1d-8)return
      idx=modulo(nint(scaled),op%mesh)
      j=1+idx(1)+op%mesh(1)*(idx(2)+op%mesh(2)*idx(3));kperm(i,s)=lookup(j)
      if(kperm(i,s)<1)return
    enddo;enddo
    deallocate(lookup)
    ! A star remains on one k owner, including all inverse-rotated targets.
    local_error=0
    do j=1,nrep
      global_k=map%first(rep_start+j-1)
      do s=1,nsym
        local_k=kperm(global_k,s)-starts(rank+1)+1
        if(local_k<1.or.local_k>nlocal)local_error=1
      enddo
    enddo
    call comm_summation(local_error,total_error,comm)
    if(total_error/=0)return
    km=maxval(counts)
    allocate(inverse(nk),slot(nk))
    do i=1,nk;inverse(op%order(i))=i;enddo
    do p=1,np;do j=1,counts(p)
      slot(inverse(starts(p)+j-1))=j+(p-1)*km
    enddo;enddo
    deallocate(inverse)
    chunk=1+(ng-1)/divisor;nmsg=b*chunk*km
    displs=[((p-1)*nmsg,p=1,np)]
    workers=1
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS) || defined(HAVE_EXX_OPENBLAS_THREADS)
!$  if(nrep>0)workers=min(ng,omp_get_max_threads())
#endif
    density_workers=1
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS) || defined(HAVE_EXX_OPENBLAS_THREADS)
!$  density_workers=min(max(1,nlocal*min(np,(nfirst+b-1)/b)),omp_get_max_threads())
#endif
#ifdef HAVE_EXX_OPENBLAS_THREADS
    if(.not.outer_gemm_safe())then
      workers=1
      density_workers=1
    endif
#endif
    if(.not.direct)source_flat(1:size(source,kind=int64))=>source
    tile_rows=min(nfirst,np*b)
    if(direct)then
      ! One density rectangle per local k. No padding by max_little.
      ! The existing message bound guarantees tile_rows*chunk*km fits
      ! default integer. Keep all additional products in 64-bit arithmetic.
      call prepare_projector(cache,source,ng,2,nsym,nfirst)
      allocate(rho(2*tile_rows,2*chunk,nlocal),stat=stat)
      if(stat==0.and..not.cache%ready)allocate(lhs(2*tile_rows,nsource,density_workers), &
                                               rhs(2*chunk,nsource,density_workers),stat=stat)
      if(stat/=0)local_error=1
    endif
    allocate(send(nmsg*np),recv(nmsg*np),flat(b*chunk*nk),points(np*b),phase(27,nrep))
    allocate(left(b,nsource,density_workers))
    ! Each operation maps a representative to at most one destination.
    ldrow=min(batch_limit,tile_rows)
    allocate(t(chunk,nt,workers),row(ldrow,chunk,workers),contracted(ldrow,nt,workers), &
             phased(2*ng,nt,nrep),head(nsym),next_dest(ng),batch_first(ng),batch_size(ng),stat=stat)
    if(stat/=0)local_error=1
    allocate(pair_delta(3,chunk,b))
    sb(1:b,1:chunk,1:km,1:np)=>send;rb(1:b,1:chunk,1:km,1:np)=>recv
    fs(1:b,1:chunk,1:km*np)=>send;fr(1:b,1:chunk,1:km*np)=>recv
    do j=1,nrep
      global_k=map%first(rep_start+j-1);local_k=global_k-starts(rank+1)+1
      do i=1,27
        delta=[mod(i-1,3)-1,mod((i-1)/3,3)-1,(i-1)/9-1]
        angle=dot_product(map%full_k(:,global_k),matmul(map%cell,real(delta,c_double)))
        phase(i,j)=exp(cmplx(0d0,angle,c_double))
      enddo
    enddo
    fft_workers=1
!$  fft_workers=min(b*chunk,omp_get_max_threads())
    if(local_error==0.and.rank*b<nfirst)then
      if(op%orbit_tile_lanes/=b*chunk.or.op%orbit_tile_workers/=fft_workers.or. &
         (op%orbit_tile_contiguous.neqv.op%contiguous_fft))then
        call collinear_fft_create(op%omp_orbit_tile,op%mesh,nk,b*chunk,b*chunk,op%contiguous_fft,flat,local_error)
        op%orbit_tile_lanes=0
        if(local_error==0)op%orbit_tile_lanes=b*chunk
        op%orbit_tile_workers=fft_workers
        op%orbit_tile_contiguous=op%contiguous_fft
      endif
    endif
    call comm_summation(local_error,total_error,comm)
    if(total_error/=0)return
    ! Phase each target once, outside the tile and spin loops.
    do j=1,nrep
      local_k=map%first(rep_start+j-1)-starts(rank+1)+1
      do band=1,nt
        phased(:ng,band,j)=target(:ng,band,j)*op%phase(:,local_k)
        phased(ng+1:,band,j)=target(ng+1:,band,j)*op%phase(:,local_k)
      enddo
    enddo
    if(rank==0)write(*,'(a,2i12)')'EXX_SPINOR_ORBIT_TILE divisor/columns: ',divisor,chunk
    if(rank==0)write(*,'(a,2i12)')'EXX_SPINOR_FFT_ORBITS first points/full: ',nfirst,ng
    do base=1,nfirst,np*b
      nactive=min(np*b,nfirst-base+1);points(:nactive)=first(base:base+nactive-1)
      ! Disjoint output lists share the same permutation, spin rotation
      ! and inverse-rotated k index. Bound scratch independently of ng.
      head=0
      nbatch=0
      if(nrep>0)then
        do dest=1,ng
          if(owner(dest)<base.or.owner(dest)-base>=nactive)cycle
          s=operation(dest)
          batch=head(s)
          if(batch>0)then
            if(batch_size(batch)==ldrow)batch=0
          endif
          if(batch==0)then
            nbatch=nbatch+1
            batch=nbatch
            head(s)=batch
            batch_size(batch)=0
            batch_first(batch)=0
          endif
          next_dest(dest)=batch_first(batch)
          batch_first(batch)=dest
          batch_size(batch)=batch_size(batch)+1
        enddo
      endif
      active_blocks=(nactive+b-1)/b
      sendcounts=0;recvcounts=0
      sendcounts(:active_blocks)=b*chunk*nlocal
      if(rank<active_blocks)recvcounts=b*chunk*counts
      if(direct.and.present(reuse_rows))then
        if(reuse_rows.and..not.cache%ready) &
          call star_tiles(op,map,source,points(:nactive),starts(rank+1),nlocal,rep_start,2,tiles, &
                          full_density,full_bytes,spin_rotation)
        if(present(full_used))full_used=allocated(full_density).and.allocated(tiles)
      endif
      do colbase=1,ng,chunk
      ncols=min(chunk,ng-colbase+1)
      rows=max(0,min(b,nfirst-base-rank*b+1))
      do r=1,rows
        a=first(base+rank*b+r-1)
        do g=1,ncols
          pair_delta(:,g,r)=op%point(:,a)-op%point(:,colbase+g-1)
        enddo
      enddo
      if(direct.and..not.allocated(tiles))then
        !$omp parallel do num_threads(density_workers) private(worker) schedule(static)
        do j=1,nlocal
          worker=1
!$        worker=omp_get_thread_num()+1
          call project_tile(j,worker)
        enddo
        !$omp end parallel do
      endif
      do component=1,4
      spin_left=1+modulo(component-1,2);spin_right=1+(component-1)/2
#ifdef HAVE_EXX_OPENBLAS_THREADS
      blas_state=0
      if(density_workers>1)then
        call exx_blas_thread_control(1,blas_state)
        if(blas_state(1)==0)density_workers=1
      endif
#endif
      !$omp parallel if(density_workers>1) num_threads(density_workers) &
      !$omp private(worker,p,j,lo,dest_rows,band,r,right_start) &
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS)
      !$omp private(blas_state)
      blas_state=0
      if(density_workers>1)call exx_blas_thread_control(1,blas_state)
#else
      !$omp shared(blas_state)
#endif
      worker=1
!$  worker=omp_get_thread_num()+1
      !$omp do collapse(2) schedule(static)
      do p=1,active_blocks
        do j=1,nlocal
          lo=(p-1)*b+1;dest_rows=min(b,nactive-lo+1)
          if(nsource==0)then
            sb(:,:,j,p)=zero
            cycle
          endif
          if(direct)then
            sb(:,:,j,p)=zero
            if(allocated(tiles))then
              do r=1,dest_rows
                sb(r,:ncols,j,p)=tiles(spin_left,spin_right,colbase:colbase+ncols-1,lo+r-1,j)
              enddo
            else
              sb(:dest_rows,:ncols,j,p)=rho(lo+(spin_left-1)*tile_rows:lo+(spin_left-1)*tile_rows+dest_rows-1, &
                                         1+(spin_right-1)*chunk:ncols+(spin_right-1)*chunk,j)
            endif
            cycle
          endif
          ! The GEMM writes the active rectangle directly into its MPI block.
          sb(dest_rows+1:,:,j,p)=zero
          sb(:dest_rows,ncols+1:,j,p)=zero
          do band=1,nsource
            do r=1,dest_rows
              left(r,band,worker)=source(points(lo+r-1)+(spin_left-1)*ng,band,j)
            enddo
          enddo
          right_start=colbase+(spin_right-1)*ng+(j-1)*2_int64*ng*nsource
          call zgemm('N','C',dest_rows,ncols,nsource,one,left(1,1,worker),b, &
            source_flat(right_start:),2*ng,zero,sb(:,:,j,p),b)
        enddo
      enddo
      !$omp end do nowait
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS)
      call exx_blas_thread_control(0,blas_state)
#endif
      !$omp end parallel
#ifdef HAVE_EXX_OPENBLAS_THREADS
      call exx_blas_thread_control(0,blas_state)
#endif
      call transpose_tiles(send,recv,sendcounts,recvcounts,displs,comm)
      if(rows>0)then
        call execute_orbit_lanes(op%omp_orbit_tile,flat,fr,fs,slot,pair_delta,rows,ncols,ns, &
          op%shift,op%kernel,op%contiguous_fft,op%threads_used)
        op%pair_fft_pairs=op%pair_fft_pairs+int(rows,int64)*ncols
      endif
      ! Packing, FFTs and kernel multiplication share one OpenMP region.
      call transpose_tiles(send,recv,recvcounts,sendcounts,displs,comm)
      ! Linearity permits one spin block at a time: U rho U-dagger is
      ! contracted componentwise, avoiding four retained communication buffers.
#ifdef HAVE_EXX_OPENBLAS_THREADS
      blas_state=0
      if(workers>1)then
        call exx_blas_thread_control(1,blas_state)
        if(blas_state(1)==0)workers=1
      endif
#endif
      !$omp parallel if(workers>1) num_threads(workers) &
      !$omp private(worker) &
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS)
      !$omp private(blas_state)
      blas_state=0
      if(workers>1)call exx_blas_thread_control(1,blas_state)
#else
      !$omp shared(blas_state)
#endif
      worker=1
!$  worker=omp_get_thread_num()+1
      !$omp do schedule(static)
      do batch=1,nbatch
        call contract_batch(batch,worker)
      enddo
      !$omp end do nowait
#if defined(HAVE_EXX_FUJITSU_THREADS) || defined(HAVE_EXX_NVPL_THREADS)
      call exx_blas_thread_control(0,blas_state)
#endif
      !$omp end parallel
#ifdef HAVE_EXX_OPENBLAS_THREADS
      call exx_blas_thread_control(0,blas_state)
#endif
      enddo
      enddo
    enddo
    ierr=0
  contains
    subroutine contract_batch(group,tid)
      integer,intent(in)::group,tid
      integer::rot,nrow,krep,kfull,ksrc,kdst,slot_id,block_id,which,pt,src,ii,q,col,outspin
      integer::shift(3),code,dests(batch_limit)
      complex(c_double_complex)::up,dn,coef
      nrow=batch_size(group)
      pt=batch_first(group)
      rot=operation(pt)
      do ii=1,nrow
        dests(ii)=pt
        pt=next_dest(pt)
      enddo
      up=conjg(spin_rotation(1,spin_right,rot))
      dn=conjg(spin_rotation(2,spin_right,rot))
      do krep=1,nrep
        kfull=map%first(rep_start+krep-1)
        ksrc=kperm(kfull,rot)-starts(rank+1)+1
        kdst=kfull-starts(rank+1)+1
        ! Apply the right spin rotation before contraction. Each tile
        ! needs just one product for both output spin components.
        do col=1,nt
          do q=1,ncols
            src=forward(colbase+q-1,rot)
            t(q,col,tid)=up*phased(src,col,krep)+dn*phased(src+ng,col,krep)
          enddo
        enddo
        do ii=1,nrow
          pt=dests(ii)
          which=owner(pt)
          block_id=(which-base)/b+1
          slot_id=mod(which-base,b)+1
          do q=1,ncols
            src=colbase+q-1
            shift=wrap(:,src,rot)-wrap(:,first(which),rot)
            if(any(abs(shift)>1))error stop 'EXX spinor orbit wrap exceeds one cell'
            code=2+shift(1)+3*(shift(2)+1+3*(shift(3)+1))
            row(ii,q,tid)=rb(slot_id,q,ksrc,block_id)*phase(code,krep)*gauge(pt,rot)*conjg(gauge(forward(src,rot),rot))
          enddo
        enddo
        call zgemm('N','N',nrow,nt,ncols,-one/real(nk,c_double),row(1,1,tid),ldrow, &
                   t(1,1,tid),chunk,zero,contracted(1,1,tid),ldrow)
        do outspin=1,2
          coef=spin_rotation(outspin,spin_left,rot)
          if(coef==zero)cycle
          do ii=1,nrow
            pt=dests(ii)
            src=pt+(outspin-1)*ng
            action(src,:,krep)=action(src,:,krep)+coef*contracted(ii,:,tid)*conjg(op%phase(pt,kdst))
          enddo
        enddo
      enddo
    end subroutine

    subroutine cached_spinor(local,full,ir,mult)
      integer,intent(in)::local,full,ir,mult
      integer::which,rot,ii,pt,q,cc,left_id,right_id,x,y,ix,iy
      real(c_double)::gv(3)
      complex(c_double_complex)::lf,rf,u(2,2),block(2,2)
      do which=1,mult
        rot=map%operations(which,full)
        u=spin_rotation(:,:,rot)
        gv=matmul(map%cart_rotation(:,:,rot),map%rep_k(:,ir))-map%full_k(:,full)
        do ii=1,nactive
          pt=points(ii)
          left_id=cache%index_of(map%grid(pt,rot))
          if(left_id==0)cycle
          ix=2*left_id-1
          lf=op%phase(pt,local)*exp(cmplx(0d0,dot_product(gv,matmul(map%cell,real(op%point(:,pt),8)/op%n)),8))/mult
          do cc=1,ncols
            q=colbase+cc-1
            right_id=cache%index_of(map%grid(q,rot))
            if(right_id==0)cycle
            iy=2*right_id-1
            rf=op%phase(q,local)*exp(cmplx(0d0,dot_product(gv,matmul(map%cell,real(op%point(:,q),8)/op%n)),8))
            block=matmul(u,matmul(cache%value(ix:ix+1,iy:iy+1,ir-rep_start+1),conjg(transpose(u))))
            do y=1,2;do x=1,2
              rho(ii+(x-1)*tile_rows,cc+(y-1)*chunk,local)=rho(ii+(x-1)*tile_rows,cc+(y-1)*chunk,local)+ &
                 lf*conjg(rf)*block(x,y)
            enddo;enddo
          enddo
        enddo
      enddo
    end subroutine

    subroutine project_tile(local,tid)
      integer,intent(in)::local,tid
      integer::full,rep,mult,slot_id,rot,side,pt,ii,jj,band_id,spin1,spin2
      real(c_double)::gv(3),scale
      complex(c_double_complex)::factor,up,dn
      full=starts(rank+1)+local-1
      rep=map%owner(full)
      mult=map%multiplicity(full)
      scale=1d0/sqrt(real(mult,c_double))
      rho(:,:,local)=zero
      if(nsource==0)return
      if(cache%ready)then
        call cached_spinor(local,full,rep,mult)
        return
      endif
      ! Accumulate U P U^H in operation order. The common translation
      ! phase cancels in each outer product. Keep the reciprocal wrap.
      do slot_id=1,mult
        rot=map%operations(slot_id,full)
        gv=matmul(map%cart_rotation(:,:,rot),map%rep_k(:,rep))-map%full_k(:,full)
        do side=1,2
          do ii=1,merge(nactive,ncols,side==1)
            if(side==1)then
              pt=points(ii)
            else
              pt=colbase+ii-1
            endif
            jj=map%grid(pt,rot)
            factor=scale*op%phase(pt,local)*exp(cmplx(0d0,dot_product(gv, &
              matmul(map%cell,real(op%point(:,pt),c_double)/op%n)),c_double))
            do band_id=1,nsource
              up=source(jj,band_id,rep-rep_start+1)
              dn=source(jj+ng,band_id,rep-rep_start+1)
              do spin1=1,2
                if(side==1)then
                  lhs(ii+(spin1-1)*tile_rows,band_id,tid)=factor*(spin_rotation(spin1,1,rot)*up+spin_rotation(spin1,2,rot)*dn)
                else
                  rhs(ii+(spin1-1)*chunk,band_id,tid)=factor*(spin_rotation(spin1,1,rot)*up+spin_rotation(spin1,2,rot)*dn)
                endif
              enddo
            enddo
          enddo
        enddo
        do spin2=0,1;do spin1=0,1
          call zgemm('N','C',nactive,ncols,nsource,one,lhs(1+spin1*tile_rows,1,tid),2*tile_rows, &
                     rhs(1+spin2*chunk,1,tid),2*chunk,one,rho(1+spin1*tile_rows,1+spin2*chunk,local),2*tile_rows)
        enddo;enddo
      enddo
    end subroutine
  end subroutine
end module

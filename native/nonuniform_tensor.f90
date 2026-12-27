! Conservative tensor constitutive operator on a periodic graded Cartesian Yee grid.
module salmonpy_nonuniform_tensor
 use iso_c_binding,only:c_double,c_int64_t
 use salmonpy_nonuniform_parallel,only:s_grid_parallel,parallel_owned,parallel_exchange,parallel_sum,parallel_sums
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use lorentz_drude_tensor,only:positive_matrix
 implicit none
 private
 public::s_tensor_grid,tensor_input,tensor_prepare,tensor_apply,tensor_solve,tensor_ports
 public::tensor_ld_predict,tensor_model_gather,tensor_model_return
 type s_tensor_metric
  type(s_grid_parallel)::parallel
  integer::dims(3)=0
  logical::diagonal_only=.true.,constant=.false.
  real(8),allocatable::coefficient(:,:,:,:,:),weight(:,:,:,:),volume(:,:,:),diag(:,:,:,:)
  integer,allocatable::owner(:,:,:,:)
  real(8),allocatable::model_matrix(:,:,:)
 end type
 type s_tensor_grid
  type(s_tensor_metric)::grid
  real(8)::lower_bound=0d0,rtol=1d-12,max_residual=0d0,port_stats(4)=0d0
  integer::maxiter=200,iterations=0,budget_hits=0
  real(8),allocatable::old(:,:,:,:),pred(:,:,:,:),x(:,:,:,:),b(:,:,:,:),r(:,:,:,:),z(:,:,:,:)
  real(8),allocatable::p(:,:,:,:),ap(:,:,:,:),displacement(:,:,:,:)
 end type
contains
 ! Evaluate one Cartesian vector at a time. Combining the two moment
 ! channels in one packed loop can change multiply-add rounding.
 pure subroutine tensor_ld_predict(a,c,u,v,pred)
  real(8),intent(in)::a,c,u(3),v(3)
  real(8),intent(out)::pred(3)
  pred=.5d0*((1d0+a)*v-c*u)
 end subroutine
 subroutine tensor_input(t,dims,nvalue,values,rtol,maxiter,status)
  type(s_tensor_grid),intent(out)::t
  integer,intent(in)::dims(3),maxiter
  integer(c_int64_t),intent(in)::nvalue
  real(c_double),intent(in)::values(*),rtol
  integer,intent(out)::status
  integer::i,j,k,a,b,ios
  integer(c_int64_t)::count,offset
  real(8)::matrix(3,3),scaled(3,3),inverse(3,3),scale,det,norm_inverse,bound
  status=1
  if(any(dims<2).or.any(dims>huge(1)-2).or.maxiter<0)return
  if(.not.ieee_is_finite(rtol))return
  if(rtol<=0d0)return
  count=9
  do a=1,3
   if(dims(a)>huge(count)/count)return
   count=count*dims(a)
  enddo
  if(nvalue/=9.and.nvalue/=count)return
  status=2
  allocate(t%grid%coefficient(3,3,dims(1),dims(2),dims(3)),stat=ios)
  if(ios/=0)return
  t%grid%dims=dims;t%grid%constant=nvalue==9;t%rtol=rtol;t%maxiter=maxiter
  t%lower_bound=huge(1d0);offset=0;status=1
  do k=1,dims(3)
  do j=1,dims(2)
  do i=1,dims(1)
   if(t%grid%constant)offset=0
   do b=1,3
   do a=1,3
    offset=offset+1;matrix(a,b)=values(offset)
   enddo
   enddo
   if(.not.positive_matrix(matrix,.true.))return
   matrix=.5d0*matrix+.5d0*transpose(matrix)
   t%grid%coefficient(:,:,i,j,k)=matrix
   do b=1,3
   do a=1,3
    if(a/=b.and.matrix(a,b)/=0d0)t%grid%diagonal_only=.false.
   enddo
   enddo
   scale=maxval(abs(matrix));scaled=matrix/scale
   inverse(1,1)=scaled(2,2)*scaled(3,3)-scaled(2,3)*scaled(3,2)
   inverse(1,2)=scaled(1,3)*scaled(3,2)-scaled(1,2)*scaled(3,3)
   inverse(1,3)=scaled(1,2)*scaled(2,3)-scaled(1,3)*scaled(2,2)
   inverse(2,1)=inverse(1,2)
   inverse(2,2)=scaled(1,1)*scaled(3,3)-scaled(1,3)*scaled(3,1)
   inverse(2,3)=scaled(1,3)*scaled(2,1)-scaled(1,1)*scaled(2,3)
   inverse(3,1)=inverse(1,3);inverse(3,2)=inverse(2,3)
   inverse(3,3)=scaled(1,1)*scaled(2,2)-scaled(1,2)*scaled(2,1)
   det=sum(scaled(1,:)*inverse(:,1))
   status=4
   if(.not.ieee_is_finite(det).or.det<=0d0)return
   inverse=inverse/det;norm_inverse=0d0
   do a=1,3
    do b=1,3
     if(.not.ieee_is_finite(inverse(a,b)))return
    enddo
    norm_inverse=max(norm_inverse,sum(abs(inverse(a,:))))
   enddo
   bound=min(scale/norm_inverse,matrix(1,1),matrix(2,2),matrix(3,3))
   if(.not.ieee_is_finite(bound).or.bound<=0d0)return
   t%lower_bound=min(t%lower_bound,bound);status=1
  enddo
  enddo
  enddo
  status=0
 end subroutine
 subroutine tensor_prepare(t,h,dual,status)
  type(s_tensor_grid),intent(inout)::t
  real(8),intent(in)::h(0:,:),dual(0:,:)
  integer,intent(out)::status
  integer::nx,ny,nz,i,j,k,d,ios
  real(8)::diagonal(3)
  nx=t%grid%dims(1);ny=t%grid%dims(2);nz=t%grid%dims(3);status=2
  allocate(t%grid%weight(3,nx,ny,nz),t%grid%volume(nx,ny,nz),t%grid%diag(3,nx,ny,nz), &
   t%old(3,nx,ny,nz),t%pred(3,nx,ny,nz),t%x(3,nx,ny,nz),t%b(3,nx,ny,nz), &
   t%r(3,nx,ny,nz),t%z(3,nx,ny,nz),t%p(3,nx,ny,nz),t%ap(3,nx,ny,nz), &
   t%displacement(3,nx,ny,nz),stat=ios)
  if(ios/=0)return
  status=4
  do k=1,nz
  do j=1,ny
  do i=1,nx
   t%grid%volume(i,j,k)=dual(i,1)*dual(j,2)*dual(k,3)
   t%grid%weight(:,i,j,k)=[h(i,1)*dual(j,2)*dual(k,3), &
    dual(i,1)*h(j,2)*dual(k,3),dual(i,1)*dual(j,2)*h(k,3)]
   if(.not.ieee_is_finite(t%grid%volume(i,j,k)))return
   if(t%grid%volume(i,j,k)<=0d0)return
   do d=1,3
    if(.not.ieee_is_finite(t%grid%weight(d,i,j,k)))return
    if(t%grid%weight(d,i,j,k)<=0d0)return
   enddo
  enddo
  enddo
  enddo
  t%grid%diag=0d0
  if(t%grid%constant)then
   do d=1,3
    t%grid%diag(d,:,:,:)=t%grid%coefficient(d,d,1,1,1)
   enddo
  else
   t%p=0d0
   do k=1,nz
   do j=1,ny
   do i=1,nx
    do d=1,3
     diagonal(d)=t%grid%coefficient(d,d,i,j,k)
    enddo
    call scatter(t%grid,diagonal,[i,j,k],t%p)
   enddo
   enddo
   enddo
   t%grid%diag=t%p
  endif
  status=0
 end subroutine
 ! Finite-volume gather to a primal node; weights are half of adjacent E volumes.
 ! Its volume adjoint returns half of each neighboring nodal source to the edge.
 subroutine gather(grid,v,index,mean)
  type(s_tensor_metric),intent(in)::grid
  real(8),intent(in)::v(:,:,:,:)
  integer,intent(in)::index(3)
  real(8),intent(out)::mean(3)
  integer::d,prev(3)
  real(8)::left,right,volume
  volume=grid%volume(index(1),index(2),index(3))
  do d=1,3
   prev=index;prev(d)=modulo(prev(d)-2,grid%dims(d))+1
   left=grid%weight(d,prev(1),prev(2),prev(3))
   right=grid%weight(d,index(1),index(2),index(3))
   if(left==right)then
    mean(d)=.5d0*(v(d,index(1),index(2),index(3))+v(d,prev(1),prev(2),prev(3)))
   else
    mean(d)=(.5d0*right/volume)*v(d,index(1),index(2),index(3))+ &
     (.5d0*left/volume)*v(d,prev(1),prev(2),prev(3))
   endif
  enddo
 end subroutine
 subroutine scatter(grid,value,index,out)
  type(s_tensor_metric),intent(in)::grid
  real(8),intent(in)::value(3)
  integer,intent(in)::index(3)
  real(8),intent(inout)::out(:,:,:,:)
  integer::d,prev(3)
  do d=1,3
   prev=index;prev(d)=modulo(prev(d)-2,grid%dims(d))+1
   out(d,index(1),index(2),index(3))=out(d,index(1),index(2),index(3))+.5d0*value(d)
   out(d,prev(1),prev(2),prev(3))=out(d,prev(1),prev(2),prev(3))+.5d0*value(d)
  enddo
 end subroutine
 subroutine tensor_model_gather(grid,v,index,model,mean,variance)
  type(s_tensor_metric),intent(in)::grid
  real(8),intent(in)::v(:,:,:,:)
  integer,intent(in)::index(3),model
  real(8),intent(out)::mean(3),variance(3)
  integer::d,prev(3)
  real(8)::wl,wr,left,right,volume
  volume=grid%volume(index(1),index(2),index(3))
  do d=1,3
   prev=index;prev(d)=modulo(prev(d)-2,grid%dims(d))+1
   wl=.5d0*grid%weight(d,prev(1),prev(2),prev(3))/volume
   wr=.5d0*grid%weight(d,index(1),index(2),index(3))/volume
   left=0d0;right=0d0
   if(grid%owner(d,prev(1),prev(2),prev(3))==model)left=v(d,prev(1),prev(2),prev(3))
   if(grid%owner(d,index(1),index(2),index(3))==model)right=v(d,index(1),index(2),index(3))
   if(wl==wr)then
    mean(d)=.5d0*(left+right)
   else
    mean(d)=wl*left+wr*right
   endif
   variance(d)=sqrt(wl*wr)*(right-left)
  enddo
 end subroutine
 subroutine tensor_model_return(grid,mean,variance,index,model,out,stage,face,cursor)
  integer,optional,intent(in)::stage
  real(8),optional,allocatable,intent(inout)::face(:)
  integer,optional,intent(inout)::cursor
  type(s_tensor_metric),intent(in)::grid
  real(8),intent(in)::mean(3),variance(3)
  integer,intent(in)::index(3),model
  real(8),intent(inout)::out(:,:,:,:)
  integer::d,prev(3)
  real(8)::wl,wr,volume,root,second
  logical::early,deferred
  early=.false.;deferred=.false.
  if(present(stage))then
   early=stage==1;deferred=stage==2
  endif
  volume=grid%volume(index(1),index(2),index(3))
  do d=1,3
   if(deferred.and.index(d)/=3)cycle
   prev=index;prev(d)=modulo(prev(d)-2,grid%dims(d))+1
   wl=.5d0*grid%weight(d,prev(1),prev(2),prev(3))/volume
   wr=.5d0*grid%weight(d,index(1),index(2),index(3))/volume
   root=sqrt(wl*wr)
   if(.not.deferred.and.grid%owner(d,index(1),index(2),index(3))==model) &
    out(d,index(1),index(2),index(3))=out(d,index(1),index(2),index(3))+ &
     .5d0*mean(d)+(volume/grid%weight(d,index(1),index(2),index(3)))*root*variance(d)
   ! At index 3 the first add to edge 2 comes from the pending boundary.
   ! Defer just its second add. All other interior edges stay in sweep order.
   if(grid%owner(d,prev(1),prev(2),prev(3))/=model)cycle
   ! Both sweeps visit the same unique owners in model,k,j,i,d order.
   if(early.and.index(d)==3)then
    cursor=cursor+1
    face(cursor)=mean(d)
    cycle
   endif
   second=mean(d)
   if(deferred)then
    cursor=cursor+1
    second=face(cursor)
   endif
   out(d,prev(1),prev(2),prev(3))=out(d,prev(1),prev(2),prev(3))+ &
    .5d0*second-(volume/grid%weight(d,prev(1),prev(2),prev(3)))*root*variance(d)
  enddo
 end subroutine
 subroutine tensor_apply(grid,v,out,from_synced_e,exchange_status,owned_output,tensor_mask,workspace)
  real(8),allocatable,optional,intent(inout)::workspace(:)
  integer,optional,intent(in)::tensor_mask
  logical,optional,intent(in)::owned_output
  integer,optional,intent(out)::exchange_status
  logical,optional,intent(in)::from_synced_e
  type(s_tensor_metric),intent(in)::grid
  real(8),contiguous,target,intent(inout)::v(:,:,:,:)
  real(8),contiguous,target,intent(out)::out(:,:,:,:)
  integer::status,nx,ny,nz,i,phase
  real(8),allocatable::face(:)
  integer(8)::a,b,c
  logical::overlap,split
  split=.false.
  overlap=.false.
  if(present(owned_output))overlap=owned_output.and.grid%parallel%overlap_tensor
  if(overlap)then
   nx=grid%dims(1);ny=grid%dims(2);nz=grid%dims(3)
   phase=14
   if(present(tensor_mask))then
    if(tensor_mask/=0)phase=16+tensor_mask
   endif
   call parallel_exchange(grid%parallel,v,status,tensor_phase=phase)
   if(present(exchange_status))exchange_status=status
   if(status/=0)return
   ! Only packed buffers are in flight. No input ghost is read until completion.
   out(:,2:nx-1,2:ny-1,2:nz-1)=grid%diag(:,2:nx-1,2:ny-1,2:nz-1)*v(:,2:nx-1,2:ny-1,2:nz-1)
   ! Every gather reads the center and one predecessor along each axis.
   split=phase>16.and.min(nx,ny,nz)>=4.and.allocated(grid%model_matrix)
   if(split)then
    ! One scalar per low-face edge, independent of the number of models.
    a=nx-3;b=ny-3;c=nz-3
    ! Borrow the solve-local allocation without copying. On a failed wait
    ! the local face is automatically released before returning the error.
    if(present(workspace))call move_alloc(workspace,face)
    if(allocated(face))then
     if(size(face,kind=8)/=a*b+b*c+c*a)deallocate(face)
    endif
    if(.not.allocated(face))then
     allocate(face(a*b+b*c+c*a),stat=status)
     split=status==0
    endif
   endif
   if(split)call tensor_add_coupling(grid,v,out,1,face)
   call parallel_exchange(grid%parallel,v,status,tensor_phase=15)
   if(present(exchange_status))exchange_status=status
   if(status/=0)return
   ! Complete disjoint faces, edges and corners before boundary adds.
   do i=1,nz,nz-1
    out(:,:,:,i)=grid%diag(:,:,:,i)*v(:,:,:,i)
   enddo
   do i=1,ny,ny-1
    out(:,:,i,2:nz-1)=grid%diag(:,:,i,2:nz-1)*v(:,:,i,2:nz-1)
   enddo
   do i=1,nx,nx-1
    out(:,i,2:ny-1,2:nz-1)=grid%diag(:,i,2:ny-1,2:nz-1)*v(:,i,2:ny-1,2:nz-1)
   enddo
  else
   call parallel_exchange(grid%parallel,v,status,from_synced_e)
   if(present(exchange_status))then
    exchange_status=status
    if(status/=0)return
   endif
   out=grid%diag*v
  endif
  call tensor_add_coupling(grid,v,out,merge(2,0,split),face)
  if(split.and.present(workspace))call move_alloc(face,workspace)
  if(present(owned_output))then
   if(owned_output)return
  endif
  call parallel_exchange(grid%parallel,out,status)
  if(present(exchange_status))exchange_status=status
 end subroutine
 subroutine tensor_add_coupling(grid,v,out,pass,face)
  real(8),allocatable,intent(inout)::face(:)
  integer::cursor
  integer,intent(in)::pass
  integer::lo,hi(3),stage
  type(s_tensor_metric),intent(in)::grid
  real(8),intent(in)::v(:,:,:,:)
  real(8),intent(inout)::out(:,:,:,:)
  integer::i,j,k,a,b,model
  real(8)::mean(3),value(3),variance(3)
  if(allocated(grid%model_matrix))then
   cursor=0
   lo=1;hi=grid%dims
   if(pass==1)then
    lo=3;hi=grid%dims-1
   endif
   do model=1,ubound(grid%model_matrix,3)
    if(grid%model_matrix(1,2,model)==0d0.and.grid%model_matrix(1,3,model)==0d0.and. &
       grid%model_matrix(2,3,model)==0d0)cycle
    do k=lo,hi(3)
    do j=lo,hi(2)
    do i=lo,hi(1)
     stage=pass
     if(pass==2)then
      stage=0
      if(min(i,j,k)>=3.and.i<hi(1).and.j<hi(2).and.k<hi(3))then
       if(min(i,j,k)>3)cycle
       ! Revisit the first inner planes only for deferred predecessor adds.
       call tensor_model_return(grid,[0d0,0d0,0d0],[0d0,0d0,0d0],[i,j,k],model,out,2,face,cursor)
       cycle
      endif
     endif
     call tensor_model_gather(grid,v,[i,j,k],model,mean,variance)
     value=0d0
     do a=1,3
     do b=1,3
      if(a/=b)value(a)=value(a)+grid%model_matrix(a,b,model)*mean(b)
     enddo
     enddo
     call tensor_model_return(grid,value,[0d0,0d0,0d0],[i,j,k],model,out,stage,face,cursor)
    enddo
    enddo
    enddo
   enddo
   return
  endif
  if(grid%diagonal_only)return
  do k=1,grid%dims(3)
  do j=1,grid%dims(2)
  do i=1,grid%dims(1)
   call gather(grid,v,[i,j,k],mean)
   value=0d0
   do a=1,3
   do b=1,3
    if(a/=b)value(a)=value(a)+grid%coefficient(a,b,i,j,k)*mean(b)
   enddo
   enddo
   call scatter(grid,value,[i,j,k],out)
  enddo
  enddo
  enddo
 end subroutine
 real(8) function dot_weighted(grid,a,b) result(value)
  type(s_tensor_metric),intent(in)::grid
  real(8),intent(in)::a(:,:,:,:),b(:,:,:,:)
  value=parallel_sum(grid%parallel,local_dot(grid,a,b))
 end function
 real(8) function local_dot(grid,a,b) result(value)
  type(s_tensor_metric),intent(in)::grid
  real(8),intent(in)::a(:,:,:,:),b(:,:,:,:)
  integer::i,j,k,d
  value=0d0
  do k=1,grid%dims(3)
  do j=1,grid%dims(2)
  do i=1,grid%dims(1)
  if(.not.parallel_owned(grid%parallel,[i,j,k]))cycle
  do d=1,3
   value=value+grid%weight(d,i,j,k)*a(d,i,j,k)*b(d,i,j,k)
  enddo
  enddo
  enddo
  enddo
 end function
 subroutine solver_apply(grid,v,out,owned_only,diagonal,mask,status,workspace)
  real(8),allocatable,intent(inout)::workspace(:)
  type(s_tensor_metric),intent(in)::grid
  real(8),contiguous,target,intent(inout)::v(:,:,:,:)
  real(8),contiguous,target,intent(out)::out(:,:,:,:)
  logical,intent(in)::owned_only,diagonal
  integer,intent(out)::status
  integer,intent(in)::mask
  integer::i,j,k
  if(diagonal)then
   i=grid%dims(1)-1;j=grid%dims(2)-1;k=grid%dims(3)-1
   out(:,2:i,2:j,2:k)=grid%diag(:,2:i,2:j,2:k)*v(:,2:i,2:j,2:k)
   status=0
  else
   call tensor_apply(grid,v,out,exchange_status=status,owned_output=owned_only,tensor_mask=mask,workspace=workspace)
  endif
 end subroutine
 subroutine tensor_solve(t,status,performance,owned_solution)
  logical,optional,intent(out)::owned_solution
  logical::diagonal
  integer::model,d,e,mask
  logical,optional,intent(in)::performance
  logical::confirmed,owned_only
  type(s_tensor_grid),intent(inout)::t
  integer,intent(out)::status
  real(8)::rho,next_rho,den,alpha,beta,normb,normr,dots(3),residual_sq
  integer::iteration,lo,hi(3),ios,i,j,k
  ! One buffer per solve, automatically freed on every exit.
  real(8),allocatable::workspace(:)
  status=4
  owned_only=.false.
  if(present(performance))owned_only=performance.and.t%grid%parallel%active
  ! All tiles have the same material table, even when their local owners
  ! differ. Never select a communication schedule from local material IDs.
  mask=0
  diagonal=owned_only.and.present(owned_solution).and.allocated(t%grid%model_matrix)
  if(diagonal)then
   do model=lbound(t%grid%model_matrix,3),ubound(t%grid%model_matrix,3)
    do d=1,3
    do e=1,3
     if(d==e)cycle
     if(t%grid%model_matrix(d,e,model)/=0d0)then
      diagonal=.false.
      ! Bits 0,1,2 denote XY,XZ,YZ. Include both orientations.
      mask=ibset(mask,d+e-3)
     endif
    enddo
    enddo
   enddo
  endif
  if(.not.t%grid%parallel%compact_tensor)mask=0
  if(present(owned_solution))owned_solution=diagonal.or.mask/=0
  ! Only owned entries enter dot_weighted. Coupled stencils still refresh x and p.
  lo=1;hi=t%grid%dims
  if(owned_only)then
   lo=2;hi=hi-1
  endif
  associate(x=>t%x(:,lo:hi(1),lo:hi(2),lo:hi(3)), &
            b=>t%b(:,lo:hi(1),lo:hi(2),lo:hi(3)), &
            ap=>t%ap(:,lo:hi(1),lo:hi(2),lo:hi(3)), &
            r=>t%r(:,lo:hi(1),lo:hi(2),lo:hi(3)), &
            z=>t%z(:,lo:hi(1),lo:hi(2),lo:hi(3)), &
            p=>t%p(:,lo:hi(1),lo:hi(2),lo:hi(3)), &
            diag=>t%grid%diag(:,lo:hi(1),lo:hi(2),lo:hi(3)))
  call solver_apply(t%grid,t%x,t%ap,owned_only,diagonal,mask,ios,workspace)
  if(ios/=0)return
  if(owned_only)then
   ! Owned sections start at 1. Offset into full-grid weights and retain
   ! the k,j,i,d order of each independent local_dot accumulation.
   dots=0d0
   do k=1,size(r,4)
   do j=1,size(r,3)
   do i=1,size(r,2)
   do d=1,3
    r(d,i,j,k)=b(d,i,j,k)-ap(d,i,j,k)
    z(d,i,j,k)=r(d,i,j,k)/diag(d,i,j,k)
    p(d,i,j,k)=z(d,i,j,k)
    associate(w=>t%grid%weight(d,i+1,j+1,k+1))
     dots(1)=dots(1)+w*r(d,i,j,k)*z(d,i,j,k)
     dots(2)=dots(2)+w*b(d,i,j,k)*b(d,i,j,k)
     dots(3)=dots(3)+w*r(d,i,j,k)*r(d,i,j,k)
    end associate
   enddo
   enddo
   enddo
   enddo
   call parallel_sums(t%grid%parallel,dots,ios)
   if(ios/=0)return
   rho=dots(1);normb=sqrt(dots(2));residual_sq=dots(3)
  else
   r=b-ap;z=r/diag;p=z
   rho=dot_weighted(t%grid,t%r,t%z);normb=sqrt(dot_weighted(t%grid,t%b,t%b))
  endif
  if(.not.ieee_is_finite(normb).or..not.ieee_is_finite(rho))return
  if(normb==0d0)then
   t%x=0d0;status=0;return
  endif
  iteration=0;confirmed=.false.
  do while(iteration<t%maxiter)
   if(owned_only)then
    normr=sqrt(residual_sq)
   else
    normr=sqrt(dot_weighted(t%grid,t%r,t%r))
   endif
   if(.not.ieee_is_finite(normr))return
   if(normr<=t%rtol*normb)then
    call solver_apply(t%grid,t%x,t%ap,owned_only,diagonal,mask,ios,workspace)
    if(ios/=0)return
    r=b-ap;normr=sqrt(dot_weighted(t%grid,t%r,t%r))
    if(.not.ieee_is_finite(normr))return
    if(normr<=t%rtol*normb)then
     ! x, ap and r still describe this verified residual at loop exit.
     if(present(performance))confirmed=performance
     exit
    endif
    z=r/diag;p=z;rho=dot_weighted(t%grid,t%r,t%z)
   endif
   call solver_apply(t%grid,t%p,t%ap,owned_only,diagonal,mask,ios,workspace)
   if(ios/=0)return
   den=dot_weighted(t%grid,t%p,t%ap)
   if(.not.ieee_is_finite(den).or.den<=0d0.or.rho<=0d0)return
   alpha=rho/den
   if(owned_only)then
    dots(1:2)=0d0
    do k=1,size(r,4)
    do j=1,size(r,3)
    do i=1,size(r,2)
    do d=1,3
     x(d,i,j,k)=x(d,i,j,k)+alpha*p(d,i,j,k)
     r(d,i,j,k)=r(d,i,j,k)-alpha*ap(d,i,j,k)
     z(d,i,j,k)=r(d,i,j,k)/diag(d,i,j,k)
     associate(w=>t%grid%weight(d,i+1,j+1,k+1))
      dots(1)=dots(1)+w*r(d,i,j,k)*z(d,i,j,k)
      if(iteration+1<t%maxiter)dots(2)=dots(2)+w*r(d,i,j,k)*r(d,i,j,k)
     end associate
    enddo
    enddo
    enddo
    enddo
   else
    x=x+alpha*p;r=r-alpha*ap;z=r/diag
   endif
   ! Updating p cannot change r. The last iteration needs a fresh true
   ! residual instead, so do not send an unused recurrence norm there.
   if(owned_only.and.iteration+1<t%maxiter)then
    call parallel_sums(t%grid%parallel,dots(1:2),ios)
    if(ios/=0)return
    next_rho=dots(1);residual_sq=dots(2)
   else if(owned_only)then
    next_rho=parallel_sum(t%grid%parallel,dots(1))
   else
    next_rho=dot_weighted(t%grid,t%r,t%z)
   endif
   if(.not.ieee_is_finite(next_rho))return
   beta=next_rho/rho;p=z+beta*p;rho=next_rho;iteration=iteration+1
  enddo
  if(confirmed)then
   normr=normr/normb
  else
   ! Checked runs and budget exits still require the final true residual.
   call solver_apply(t%grid,t%x,t%ap,owned_only,diagonal,mask,ios,workspace)
   if(ios/=0)return
   r=b-ap;normr=sqrt(dot_weighted(t%grid,t%r,t%r))/normb
  endif
  if(.not.ieee_is_finite(normr))return
  t%max_residual=max(t%max_residual,normr);t%iterations=max(t%iterations,iteration)
  if(normr>t%rtol)t%budget_hits=t%budget_hits+1
  end associate
  status=0
 end subroutine
 subroutine tensor_ports(t,status,node_mask)
  type(s_tensor_grid),intent(inout)::t
  integer,intent(out)::status
  logical,optional,intent(in)::node_mask(:,:,:)
  real(8)::mean(3),value(3),lhs,rhs,scale,error_g,error_s
  integer::i,j,k,d
  t%p=0d0;rhs=0d0;scale=0d0
  do k=1,t%grid%dims(3)
  do j=1,t%grid%dims(2)
  do i=1,t%grid%dims(1)
   if(present(node_mask))then
    if(.not.node_mask(i,j,k))cycle
   endif
   call gather(t%grid,t%x,[i,j,k],mean)
   do d=1,3
    value(d)=sin(real(d,8)*i+2d0*j+3d0*k)+.25d0*cos(2d0*i+j+real(d,8)*k)
    rhs=rhs+t%grid%volume(i,j,k)*mean(d)*value(d)
    scale=scale+t%grid%volume(i,j,k)*abs(mean(d)*value(d))
   enddo
   call scatter(t%grid,value,[i,j,k],t%p)
  enddo
  enddo
  enddo
  lhs=dot_weighted(t%grid,t%x,t%p)
  t%port_stats(1:2)=[abs(lhs-rhs),abs(lhs-rhs)/max(scale,tiny(1d0))]
  t%ap=1d0;t%p=0d0;value=1d0;error_g=0d0;error_s=0d0
  do k=1,t%grid%dims(3)
  do j=1,t%grid%dims(2)
  do i=1,t%grid%dims(1)
   call gather(t%grid,t%ap,[i,j,k],mean)
   if(present(node_mask))then
    if(node_mask(i,j,k))error_g=max(error_g,maxval(abs(mean-1d0)))
   else
    error_g=max(error_g,maxval(abs(mean-1d0)))
   endif
   call scatter(t%grid,value,[i,j,k],t%p)
  enddo
  enddo
  enddo
  do k=1,t%grid%dims(3)
  do j=1,t%grid%dims(2)
  do i=1,t%grid%dims(1)
  do d=1,3
   error_s=max(error_s,abs(t%p(d,i,j,k)-1d0))
  enddo
  enddo
  enddo
  enddo
  t%port_stats(3:4)=[error_g,error_s];status=4
  do d=1,4
   if(.not.ieee_is_finite(t%port_stats(d)))return
  enddo
  status=0
 end subroutine
end module

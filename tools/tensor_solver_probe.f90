! Test-only ABI. No field evolution or material update.
subroutine probe(nx,ny,nz,metric,model,diag,mat,rhs,x,limit,fast,exchange,reduce,stats,residual) bind(c)
 use iso_c_binding
 use salmonpy_nonuniform_parallel, only: parallel_status
 use salmonpy_nonuniform_tensor
 implicit none
 integer(c_int),value::nx,ny,nz,limit,fast
 integer(c_int),intent(in)::model(3,nx,ny,nz)
 real(c_double),intent(in)::diag(3,nx,ny,nz),mat(3,3,2),rhs(3,nx,ny,nz)
 real(c_double),intent(out)::x(3,nx,ny,nz),residual
 type(c_funptr),value::exchange,reduce
 integer(c_int),intent(out)::stats(4)
 type(s_tensor_grid)::t
 real(c_double),intent(in)::metric(0:max(nx,ny,nz),3,2)
 integer::status
 logical::owned
 t%grid%dims=[nx,ny,nz]
 t%grid%constant=.true.
 allocate(t%grid%coefficient(3,3,1,1,1))
 t%grid%coefficient=1d0
 call tensor_prepare(t,metric(:,:,1),metric(:,:,2),status)
 stats=-1
 if(status/=0)return
 t%grid%diag=diag
 t%grid%model_matrix=mat
 t%grid%owner=model
 t%grid%constant=.false.
 t%grid%diagonal_only=.false.
 if(limit<0)then
  t%x=rhs
  call tensor_apply(t%grid,t%x,x,exchange_status=status)
  stats(1)=status
  return
 endif
 associate(p=>t%grid%parallel)
  p%active=.true.
  p%core=t%grid%dims-2
  p%overlap_tensor=fast==1
  p%compact_tensor=fast==1
  p%exchange=exchange
  p%reduce=reduce
  t%b=rhs
  t%x=0d0
  t%maxiter=limit
  call tensor_solve(t,status,fast==1,owned)
  call parallel_status(p,status)
 end associate
 stats=[status,t%iterations,t%budget_hits,merge(1,0,owned)]
 residual=t%max_residual
 if(status==0)x=t%x
end subroutine

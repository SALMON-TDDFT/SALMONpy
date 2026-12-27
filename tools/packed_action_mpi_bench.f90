! Standalone synthetic MPI transport benchmark, no solver initialization.
module action_policy
  use iso_fortran_env, only: int64
  implicit none
  integer,parameter :: baseline=1, fixed_pair=4, masked_pair=5
contains
  ! Use only the shared union. The intermediate region stays dense unless
  ! validated separately. No local timing or rank-local sparsity inputs.
  pure integer function select_action(grid,active,checked) result(route)
    integer,intent(in)::grid,active
    logical,intent(in)::checked
    route=baseline
    if(checked)return
    route=0
    if(grid<1.or.active<0.or.active>grid)return
    route=fixed_pair
    if(active>0.and.10_int64*active<=grid)route=masked_pair
  end function
end module

module action_transport
  use mpi_f08
  use iso_fortran_env, only: int8,real64
  implicit none
contains
  subroutine exchange(sending,peer,level,values,status)
    logical,intent(in)::sending
    integer,intent(in)::peer,level
    complex(real64),intent(inout)::values(:)
    integer,intent(out)::status
    type(MPI_Status)::msg
    integer::n
    if(sending)then
      call MPI_Send(values,size(values),MPI_DOUBLE_COMPLEX,peer,level,MPI_COMM_WORLD,status)
    else
      call MPI_Recv(values,size(values),MPI_DOUBLE_COMPLEX,peer,level,MPI_COMM_WORLD,msg,status)
      if(status/=MPI_SUCCESS)return
      call MPI_Get_count(msg,MPI_DOUBLE_COMPLEX,n,status)
      if(n/=size(values))status=91
    endif
  end subroutine
  subroutine share(bits,status)
    integer(int8),intent(inout)::bits(:)
    integer,intent(out)::status
    call MPI_Allreduce(MPI_IN_PLACE,bits,size(bits),MPI_INTEGER1,MPI_BOR,MPI_COMM_WORLD,status)
  end subroutine
end module

program bench
  use action_transport
  use action_policy
  use packed_action_tree_prototype
  use packed_action_mask_prototype
  implicit none
  integer,parameter::g=8192,n=512,trials=5
  integer::rank,p,i,j,k,trial,slot,method,coverage,u,s,counts(0:15),diff(2),total(2)
  integer::lo,hi,stride,run,index,points,position
  integer,parameter::samples(*)=[410,737,819,820,901,1638,2048,4096,8192]
  integer::routes(2),selected,choices(2,16),modes,shared_rows
  logical::automatic
  character(32)::arg
  integer,allocatable::rows(:)
  complex(8),allocatable::tail(:),output(:,:),ref(:,:),fixed(:,:)
  complex(8)::panel(2*g),scratch(g),a(n),b(n),c(n),d(n),input(g,2)
  real(8)::start,elapsed,slow,err,peak
  type(row_mask)::mask
  call MPI_Init()
  call MPI_Comm_rank(MPI_COMM_WORLD,rank)
  call MPI_Comm_size(MPI_COMM_WORLD,p)
  if(p/=16)call MPI_Abort(MPI_COMM_WORLD,1)
  counts=32
  counts(0:3)=[0,63,31,34]
  allocate(output(g,counts(rank)),ref(g,counts(rank)),fixed(g,counts(rank)))
  if(rank==0)print *, 'ranks,targets,rows,bands',p,sum(counts),g,n
  ! Optional sweep: first percent, last percent, increment, run number.
  lo=5;hi=100;stride=5;run=1
  automatic=command_argument_count()==1
  if(automatic)then
    call get_command_argument(1,arg)
    if(arg/='auto')call MPI_Abort(MPI_COMM_WORLD,9)
  else if(command_argument_count()/=0)then
    if(command_argument_count()/=4)call MPI_Abort(MPI_COMM_WORLD,7)
    call get_command_argument(1,arg);read(arg,*)lo
    call get_command_argument(2,arg);read(arg,*)hi
    call get_command_argument(3,arg);read(arg,*)stride
    call get_command_argument(4,arg);read(arg,*)run
  endif
  if(lo<1.or.lo>hi.or.hi>100.or.stride<1.or.run<1)call MPI_Abort(MPI_COMM_WORLD,8)
  points=1+(hi-lo)/stride
  modes=5
  if(automatic)then
    points=size(samples);modes=6
    if(select_action(100,10,.false.)/=masked_pair.or.select_action(100,11,.false.)/=fixed_pair) &
      call MPI_Abort(MPI_COMM_WORLD,10)
    if(select_action(g,-1,.false.)/=0.or.select_action(g,g+1,.false.)/=0)call MPI_Abort(MPI_COMM_WORLD,11)
  endif
  do index=0,points-1
    position=index
    if(mod(run,3)==2)position=points-1-index
    if(mod(run,3)==0)position=mod(index+points/2,points)
    coverage=lo+position*stride
    u=(g*coverage+50)/100
    if(automatic)then
      u=samples(index+1)
      coverage=u ! Use exact row counts as log keys in auto mode.
    endif
    rows=[(1+(i-1)*g/u,i=1,u)]
    input=0
    do j=1,2
      do k=1,size(rows)
        ! Rank zero retains all rows, other ranks have distinct local supports.
        if(automatic.and.rank/=0.and.k>3.and.mod(k,4)/=mod(rank,4))cycle
        i=rows(k)
        input(i,j)=cmplx((rank+1)*0.1d0*j,-0.3d0*i,8)
      enddo
      ! Include contributions on all ranks for rounding and cancellation probes.
      input(1,j)=cmplx(0.1d0*(rank+1),-0.3d0*j,8)
      input(rows(2),j)=(-0d0,-0d0)
      select case(rank)
      case(0)
        input(rows(3),j)=2d0**54
      case(1)
        input(rows(3),j)=-2d0**54
      case(2)
        input(rows(3),j)=1
      end select
    enddo
    if(automatic.and.rank/=0)rows=pack(rows,[(k<=3.or.mod(k,4)==mod(rank,4),k=1,u)])
    call MPI_Barrier(MPI_COMM_WORLD)
    start=MPI_Wtime()
    call mask%prepare(g,n,p,coverage,1,rows,s)
    if(s/=0)call MPI_Abort(MPI_COMM_WORLD,2)
    call mask%share(share,s)
    if(s/=0.or.mask%width(g,n,p,coverage,1)/=u)call MPI_Abort(MPI_COMM_WORLD,3)
    call timing()
    if(rank==0)print *, 'setup',coverage,u,slow
    if(automatic)then
      shared_rows=mask%width(g,n,p,coverage,1)
      routes=[select_action(g,shared_rows,.false.),select_action(g,shared_rows,.true.)]
      ! Benchmark-only agreement assertion, outside the measured dispatch.
      call MPI_Allgather(routes,2,MPI_INTEGER,choices,2,MPI_INTEGER,MPI_COMM_WORLD)
      if(any(choices(1,:)/=merge(masked_pair,fixed_pair,u<=819)).or.any(choices(2,:)/=baseline)) &
        call MPI_Abort(MPI_COMM_WORLD,12)
      if(rank==0)print *, 'agreement',u,routes,p
    endif
    do trial=0,trials
      do slot=1,modes
        selected=slot
        if(trial>0)selected=1+mod(slot+trial+run-3,modes)
        method=selected
        if(automatic.and.selected>=5)method=routes(selected-4)
        call MPI_Barrier(MPI_COMM_WORLD)
        start=MPI_Wtime()
        call apply()
        call timing()
        if(rank==0.and.trial>0)print *, 'seconds',coverage,trial,selected,slow
        if(trial==0.and.method==1)ref=output
        if(trial==0.and.method==3)fixed=output
        diff=0;err=0
        do j=1,counts(rank)
          do i=1,g
            if(any(transfer(output(i,j),[0_8])/=transfer(ref(i,j),[0_8])))diff(1)=diff(1)+1
            if(method>=3)then
              if(any(transfer(output(i,j),[0_8])/=transfer(fixed(i,j),[0_8])))diff(2)=diff(2)+1
            endif
            err=max(err,abs(output(i,j)-ref(i,j)))
          enddo
        enddo
        call MPI_Allreduce(diff,total,2,MPI_INTEGER,MPI_SUM,MPI_COMM_WORLD)
        call MPI_Reduce(err,peak,1,MPI_DOUBLE_PRECISION,MPI_MAX,0,MPI_COMM_WORLD)
        if(rank==0)print *, 'differences',coverage,trial,selected,total,peak
        if(automatic.and.selected>=5.and.any(total/=0))call MPI_Abort(MPI_COMM_WORLD,13)
        if(total(2)/=0.or.(method==1.and.total(1)/=0))call MPI_Abort(MPI_COMM_WORLD,4)
      enddo
    enddo
  enddo
  call MPI_Finalize()
contains
  subroutine timing()
    elapsed=MPI_Wtime()-start
    call MPI_Reduce(elapsed,slow,1,MPI_DOUBLE_PRECISION,MPI_MAX,0,MPI_COMM_WORLD)
  end subroutine
  subroutine apply()
    integer::owner,t,w,l,used,batch
    used=merge(u,g,method==5)
    batch=merge(1,2,method==1.or.method==3)
    if(method>=4)then
      call reserve_tail(max(0,2*used-g),n,tail,s,.false.)
      if(s/=0)call MPI_Abort(MPI_COMM_WORLD,5)
    endif
    do owner=0,p-1
      do t=1,counts(owner),batch
        w=min(batch,counts(owner)-t+1)
        do l=1,w
          panel((l-1)*g+1:l*g)=input(:,1+mod(t+l-2,2))
          panel((l-1)*g+1)=panel((l-1)*g+1)+real(owner*128+t+l-1,8)
        enddo
        if(method==5)call mask%compact(panel,w)
        if(method==1)then
          call MPI_Allreduce(panel,scratch,g,MPI_DOUBLE_COMPLEX,MPI_SUM,MPI_COMM_WORLD,s)
        else if(method==2)then
          call MPI_Allreduce(MPI_IN_PLACE,panel,w*g,MPI_DOUBLE_COMPLEX,MPI_SUM,MPI_COMM_WORLD,s)
        else if(w==1)then
          call deliver_action(rank,p,owner,panel(:used),scratch(:used),exchange,s)
          if(s==0.and.owner==rank)panel(:used)=scratch(:used)
        else
          call deliver_action(rank,p,owner,panel(:2*used),scratch,exchange,s,a,b,c,d,tail)
        endif
        if(s/=0)call MPI_Abort(MPI_COMM_WORLD,6)
        if(owner==rank)then
          if(method==1)then
            output(:,t)=scratch
          else if(method==5)then
            call mask%expand(panel(:w*used),output(:,t:t+w-1))
          else
            do l=1,w
              output(:,t+l-1)=panel((l-1)*g+1:l*g)
            enddo
          endif
        endif
      enddo
    enddo
    if(allocated(tail))deallocate(tail)
  end subroutine
end program

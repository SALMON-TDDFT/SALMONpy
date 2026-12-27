! Inserted into the synthetic mock module by test_hse_packed_reduce.py.
 complex(8)::partials(5,0:4,15),wire(5,0:4,15),reference_sum(5,15)
 integer::roots(15),destinations(0:4,15),levels(0:4,15),fault
 integer::failures(5)
 type(row_mask)::masks(0:4),staged(0:4)
 integer::epoch,team,shares
 integer(int8)::combined,local_bits(0:4)
 logical::cancellation
 logical::sent(0:4,15),received(0:4,15),stopped
 type s_sparse_orbitals
  integer::unused
 end type
 type(s_exx_ace)::built(0:4)
 integer::builds
 logical::all_zero
! mock procedures
 ! The metric is synthetic. Only layout, validation and packing are under test.
 subroutine exx_ace_clear(ace)
  type(s_exx_ace),intent(out)::ace
 end subroutine
 logical function sparse_valid(s,g,n)
  type(s_sparse_orbitals)::s
  integer::g,n
  sparse_valid=.false.
  error stop 110
 end function
 subroutine mock_nonzero(flag,r,o)
  integer::flag,r,o
  flag=merge(0,1,all_zero)
 end subroutine
 logical function distributed_metric_available(comm)
  integer::comm
  distributed_metric_available=comm==13
 end function
 subroutine identity(matrix)
  complex(8)::matrix(:,:)
  integer::j
  matrix=0
  do j=1,size(matrix,1)
   matrix(j,j)=1
  enddo
 end subroutine
 subroutine distributed_metric_build(ace,u,w,dv,o,c,counts,first,nz,bad,sparse)
  type(s_exx_ace)::ace
  complex(8)::u(:,:),w(:,:)
  real(8)::dv
  integer::o,c,counts(:),first,nz,bad,j,n
  type(s_sparse_orbitals),optional::sparse
  n=sum(counts)
  ace%metric_distributed=.true.;ace%metric_order=n;ace%metric_comm=c
  ace%metric_rows=[(j,j=1,n)];ace%metric_cols=ace%metric_rows
  allocate(ace%metric_factor(n,n))
  call identity(ace%metric_factor)
  bad=0
 end subroutine
 subroutine orbital_overlap(u,w,dv,r,o,counts,first,matrix,sparse_left)
  complex(8)::u(:,:),w(:,:),matrix(:,:)
  real(8)::dv
  integer::r,o,counts(:),first
  type(s_sparse_orbitals),optional::sparse_left
  call identity(matrix)
 end subroutine
 subroutine mock_eigen(job,triangle,n,matrix,ld,e,work,lwork,rwork,bad)
  character(*)::job,triangle
  integer::n,ld,lwork,bad
  complex(8)::matrix(:,:),work(:)
  real(8)::e(:),rwork(:)
  call identity(matrix)
  e=1;bad=0
 end subroutine
 subroutine orbital_rotate(w,matrix,o,counts,first,factors)
  complex(8)::w(:,:),matrix(:,:),factors(:,:)
  integer::o,counts(:),first
  error stop 111
 end subroutine
 subroutine distributed_metric_rotate(ace,w,o,counts,first,factors)
  type(s_exx_ace)::ace
  complex(8)::w(:,:),factors(:,:)
  integer::o,counts(:),first
  error stop 112
 end subroutine

 subroutine begin_build(ace,w,distributed,s)
  type(s_exx_ace)::ace
  complex(8)::w(:,:,:)
  logical::distributed
  integer::s
  call masks(me)%invalidate()
  call staged(me)%invalidate()
  layouts=0;checks=0
  if(distributed)then
   call orbital_ace_build_core(ace,w,w,1d0,11,12,s,.true.,13)
  else
   call orbital_ace_build_core(ace,w,w,1d0,11,12,s,.true.)
  endif
  if(s/=0)return
  call staged(me)%prepare(ace%grid_rows,size(ace%metric_factor,1),p,epoch,team,ace%row,s)
 end subroutine

 subroutine build_candidate(ref,ace)
  type(s_exx_ace)::ref,ace
  complex(8)::w(5,nf(me),1)
  integer::j,s,g
  w=(-0d0,-0d0)
  g=merge(5,1,p==5.and.sum(nf(:p-1))==1)
  do j=1,nf(me)
   w(g,j,1)=2d0**(sum(nf(:me-1))+j-1)
   if(cancellation)w(2,j,1)=merge(1d20,1d0,mod(me,2)==0)*merge(1d0,-1d0,me<2)/(2**me)
  enddo
  call begin_build(ace,w,ref%metric_distributed,s)
  if(s/=0.or..not.ace%packed.or.ace%grid_rows/=5.or.layouts/=1)error stop 113
  if(ace%metric_distributed.neqv.ref%metric_distributed)error stop 114
  if(size(ace%offset)/=size(ref%offset).or.size(ace%row)/=size(ref%row))error stop 115
  if(any(ace%offset/=ref%offset).or.any(ace%row/=ref%row))error stop 116
  call identical(ace%values,ref%values)
  builds=builds+1
 end subroutine

 ! Central mock of group success or fatal cancellation. No production vote.
 subroutine begin_group()
  integer::r
  do r=0,p-1
   call masks(r)%invalidate()
   call staged(r)%invalidate()
  enddo
 end subroutine

 subroutine finish_group(build_status,fail_rank,status,wrong_rows)
  integer,intent(in)::build_status(0:),fail_rank
  integer,intent(out)::status
  integer,optional,intent(in)::wrong_rows
  integer::r,s,previous,corrupt
  corrupt=-1
  if(present(wrong_rows))corrupt=wrong_rows
  previous=me
  shares=0;status=0
  do r=0,p-1
   if(build_status(r)/=0)then
    status=build_status(r)
    exit
   endif
  enddo
  if(status==0)then
   do me=0,p-1
    if(me==fail_rank)then
     call staged(me)%share(failed_or,s)
    else if(me==corrupt)then
     call staged(me)%share(wrong_or,s)
    else
     call staged(me)%share(mock_or,s)
    endif
    if(s/=0)then
     status=s
     exit
    endif
    if(staged(me)%width(5,sum(nf(:p-1)),p,epoch,team)/=popcnt(combined))then
     status=98
     exit
    endif
    ! Equal population counts do not imply identical row indices.
    do r=1,5
     if(staged(me)%active(r).neqv.btest(combined,r-1))status=99
    enddo
    if(status/=0)exit
    do r=0,p-1
     if(masks(r)%width(5,sum(nf(:p-1)),p,epoch,team)/=-1)error stop 123
    enddo
   enddo
  endif
  me=previous
  do r=0,p-1
   if(status==0)then
    call masks(r)%publish_from(staged(r))
   else
    call staged(r)%invalidate()
    call masks(r)%invalidate()
    call exx_ace_clear(built(r))
   endif
  enddo
 end subroutine

 subroutine check_group_failure()
  complex(8)::w(5,1,1)
  integer::rc(0:3),s,r,mode,pos,trial,dist
  integer,parameter::expected(5)=[1,97,98,98,99]
  p=4;space=1;nf=[1,0,1,1,0]
  do dist=0,1
   do mode=1,5
    do pos=0,p-1
     if(mode==1.and.nf(pos)==0)cycle
     do trial=1,3
      epoch=epoch+1
      call begin_group()
      combined=0;local_bits=0
      do me=0,p-1
       w=0;w(me+1,1,1)=1
       if(nf(me)>0)local_bits(me)=ibset(0_int8,me)
       combined=ior(combined,local_bits(me))
       if(trial==2.and.mode==1.and.me==pos)w(1,1,1)=ieee_value(0d0,ieee_quiet_nan)
       if(trial==2.and.mode==3.and.me==pos)team=team+1
       if(trial==2.and.mode==4.and.me==pos)epoch=epoch-1
       call begin_build(built(me),w(:,:nf(me),:),dist==1,rc(me))
       if(trial==2.and.mode==4.and.me==pos)epoch=epoch+1
       if(trial==2.and.mode==3.and.me==pos)team=team-1
      enddo
      call finish_group(rc,merge(pos,-1,trial==2.and.mode==2),s,merge(pos,-1,trial==2.and.mode==5))
      if(trial==2)then
       if(s/=expected(mode))error stop 124
       if(mode==1.and.shares/=0)error stop 125
       if(mode==2.and.shares/=pos)error stop 126
      else
       if(s/=0.or.shares/=p)error stop 127
      endif
      do r=0,p-1
       if(staged(r)%width(5,3,p,epoch,team)/=-1)error stop 128
       if(masks(r)%width(5,3,p,epoch-1,team)/=-1)error stop 129
       if(masks(r)%width(5,3,p,epoch,team)/=merge(-1,3,trial==2))error stop 130
       if(built(r)%packed.neqv.(trial/=2))error stop 131
       if(trial==2.and.allocated(built(r)%row))error stop 132
      enddo
     enddo
    enddo
   enddo
  enddo
 end subroutine

 subroutine check_empty_build()
  type(s_exx_ace)::ace
  complex(8)::w(5,3,1)
  integer::s,j
  p=1;me=0;nf=3;space=1;all_zero=.true.
  w=(-0d0,-0d0);layouts=0;checks=0
  call orbital_ace_build_core(ace,w,w,1d0,11,12,s,.true.)
  if(s/=0.or.size(ace%row)/=0.or.any(ace%offset/=1))error stop 117
  all_zero=.false.
  do j=1,2
   w=0;w(5,2,1)=(0d0,-2d0)
   call begin_build(ace,w,.false.,s)
   if(s/=0.or.any(ace%offset/=[1,1,2,2]).or.size(ace%row)/=1)error stop 118
   if(ace%row(1)/=5.or.ace%values(1)/=(0d0,-2d0))error stop 119
   call staged(me)%share(mock_or,s)
   call masks(me)%publish_from(staged(me))
   if(s/=0.or.masks(me)%width(5,3,p,epoch,team)/=1)error stop 121
   if(j==1)w(3,1,1)=ieee_value(0d0,ieee_quiet_nan)
   if(j==2)w(3,1,1)=cmplx(0d0,ieee_value(0d0,ieee_positive_inf),8)
   call begin_build(ace,w,.false.,s)
   if(s==0.or.allocated(ace%row).or.ace%packed)error stop 120
   if(masks(me)%width(5,3,p,epoch,team)/=-1)error stop 122
  enddo
 end subroutine
 subroutine mock_or(bits,status)
  integer(int8),intent(inout)::bits(:)
  integer,intent(out)::status
  shares=shares+1
  if(size(bits)/=1.or.iand(bits(1),combined)/=bits(1))error stop 90
  if(bits(1)/=local_bits(me))error stop 94
  bits(1)=combined;status=0
 end subroutine

 subroutine wrong_or(bits,status)
  integer(int8),intent(inout)::bits(:)
  integer,intent(out)::status
  call mock_or(bits,status)
  bits(1)=ibset(ibclr(bits(1),0),1)
  if(popcnt(bits(1))/=popcnt(combined))error stop 133
 end subroutine

 subroutine failed_or(bits,status)
  integer(int8),intent(inout)::bits(:)
  integer,intent(out)::status
  bits=0;status=97
 end subroutine

 subroutine check_mask()
  type(row_mask)::mask
  integer::s,j
  complex(8)::v(18),out(9,2)
  call mask%prepare(9,2,1,1,2,[1,8,9,9],s)
  if(s/=0.or.mask%width(9,2,1,1,2)/=-1)error stop 100
  call mask%share(failed_or,s)
  if(s/=0.or.mask%width(9,2,1,1,2)/=3)error stop 101
  if(mask%width(9,2,1,2,2)/=-1.or.mask%width(9,2,1,1,3)/=-1)error stop 102
  if(mask%width(8,2,1,1,2)/=-1.or.mask%width(9,3,1,1,2)/=-1.or.mask%width(9,2,2,1,2)/=-1)error stop 103
  v=[(cmplx(j,-j,8),j=1,18)]
  v(8)=(-0d0,-0d0)
  call mask%compact(v,2)
  call mask%expand(v(:6),out)
  call identical(out(8:8,1),[(-0d0,-0d0)])
  if(any(out(2:7,:)/=0).or.any(real(out(:,2))/=[10,0,0,0,0,0,0,17,18]))error stop 104
  call mask%prepare(9,2,2,2,2,[3],s)
  call mask%share(failed_or,s)
  if(s/=97.or.mask%width(9,2,2,2,2)/=-1.or.mask%width(9,2,1,1,2)/=-1)error stop 105
  call mask%prepare(9,2,1,3,2,[integer::],s)
  call mask%share(failed_or,s)
  if(s/=0.or.mask%width(9,2,1,3,2)/=0)error stop 106
  call mask%expand(v(:0),out)
  if(any(out/=0))error stop 107
  call mask%prepare(9,2,1,4,2,[10],s)
  if(s==0.or.mask%width(9,2,1,3,2)/=-1)error stop 108
 end subroutine

 subroutine identical(x,y)
  complex(8),intent(in)::x(:),y(:)
  if(any(transfer(x,[0_8])/=transfer(y,[0_8])))error stop 54
 end subroutine

 ! Compact adjacent pairs independently of the rank-local span algorithm.
 subroutine prepare(t)
  integer::t,reps(5),n,l,k,src,dst,r
  complex(8)::v(5,5)
  v(:,:p)=partials(:,:p-1,t)
  reps(:p)=[(r,r=0,p-1)]
  n=p;l=0
  do while(n>1)
   l=l+1
   do k=1,n,2
    r=(k+1)/2
    if(k==n)then
     v(:,r)=v(:,k);reps(r)=reps(k)
    else
     src=k+1;dst=k
     if(reps(k+1)==roots(t))then
      src=k;dst=k+1
     endif
     wire(:,reps(src),t)=v(:,src)
     destinations(reps(src),t)=reps(dst)
     levels(reps(src),t)=l
     v(:,r)=v(:,k)+v(:,k+1)
     reps(r)=reps(dst)
    endif
   enddo
   n=(n+1)/2
  enddo
  if(reps(1)/=roots(t))error stop 55
  reference_sum(:,t)=v(:,1)
 end subroutine

 subroutine exchange(sending,peer,level,values,status)
  logical,intent(in)::sending
  integer,intent(in)::peer,level
  complex(8),intent(inout)::values(:)
  integer,intent(out)::status
  integer::src,dst,t,first,k,u,j
  if(stopped.or.peer<0.or.peer>=p)error stop 56
  if(.not.is_contiguous(values))error stop 84
  src=merge(me,peer,sending);dst=merge(peer,me,sending)
  first=actions
  ! An odd last target is a single. Even panel ends identify pairs.
  if(pair_run.and.mod(delivered-sum(nt(:root-1)),2)==0)first=delivered-1
  u=5
  if(mask_run)u=popcnt(combined)
  if(size(values)/=u*(actions-first+1))error stop 85
  if(fault==0)write(*,*)me,merge(1,-1,sending),peer,first,level
  status=0
  do t=first,actions
   if(destinations(src,t)/=dst.or.levels(src,t)/=level)error stop 57
   k=u*(t-first)
   if(sending)then
    if(sent(src,t))error stop 58
    do j=1,5
     if(mask_run.and..not.btest(combined,j-1))cycle
     k=k+1
     call identical(values(k:k),wire(j:j,src,t))
    enddo
    sent(src,t)=.true.
   else
    if(received(src,t))error stop 59
    received(src,t)=.true.
    do j=1,5
     if(mask_run.and..not.btest(combined,j-1))cycle
     k=k+1
     values(k)=wire(j,src,t)
    enddo
    if(pair_run.and.fault==5.and.actions==5.and.t==first)then
     stopped=.true.;status=75
     return
    endif
   endif
  enddo
  if(actions==5.and.((sending.and.fault==1).or.(.not.sending.and.fault==level+1)))then
   stopped=.true.;status=70+fault
   values=ieee_value(0d0,ieee_quiet_nan)
  endif
 end subroutine

 subroutine exercise(a,capture)
  type(s_exx_ace)::a
  logical::capture
  integer::j,first,local,s
  complex(8)::t(5,nt(me),1),out(5,nt(me),1)
  local=nf(me);first=sum(nt(:me-1))
  a%offset=[(j,j=1,local+1)]
  a%row=[(1,j=1,local)]
  ! With one factor, row 5 of lane 2 passes through the allocated tail.
  if(p==5.and.a%metric_order==1)a%row=5
  a%values=[(cmplx(2**(sum(nf(:me-1))+j-1),0,8),j=1,local)]
  ! Row 2 contributes to the action but its target value is zero,
  ! so the mock overlap of row 1 remains exact.
  if(cancellation.and.local==1)then
   a%offset=[1,3];a%row=[1,2]
   a%values=[a%values,cmplx(merge(1d20,1d0,mod(me,2)==0)*merge(1d0,-1d0,me<2)/(2**me),0d0,8)]
  endif
  do j=1,nt(me)
   t(:,j,1)=cmplx(0.1d0*(first+j),-0.3d0*(first+j),8)
  enddo
  if(cancellation)t(2,:,:)=0
  metric_words=0;metric_calls=0;space_cols=0;space_calls=0;orb_cols=0
  actions=0;elements=0;delivered=0;broadcasts=0;gathers=0;layouts=0;cols=0;checks=0
  stopped=.false.
  if(capture)then
   if(mask_run.and.shares==-1)then
    call build_candidate(a,built(me))
    local_bits(me)=0
    do j=1,size(a%row)
     local_bits(me)=ibset(local_bits(me),a%row(j)-1)
    enddo
    combined=ior(combined,local_bits(me))
   endif
   layouts=0;checks=0
   call original_apply(a,t,out,11,12,s)
  else if(mask_run)then
   call packed_ace_apply(built(me),t,out,11,12,s)
  else
   call packed_ace_apply(a,t,out,11,12,s)
  endif
  if(fault/=0)failures(fault)=failures(fault)+1
  if(fault==4)then
   if(s/=81.or.actions/=0.or.broadcasts/=0.or.any(out/=0))error stop 86
   return
  else if(fault/=0)then
   if(.not.stopped.or.s/=70+fault.or.actions/=5.or.delivered/=5)error stop 60
   if(fault==3.and..not.received(0,5))error stop 61
  else
   if(s/=0.or.actions/=sum(nt(:p-1)).or.cols/=actions)error stop 62
  endif
  if(fast.and.checks/=1.or..not.fast.and.checks<=1)error stop 63
  if(capture)return
  do j=1,nt(me)
   if(fault/=0.and.first+j>=merge(4,5,pair_run))then
    if(any(out(:,j,1)/=0))error stop 64
   else
    call identical(out(:,j,1),reference_sum(:,first+j))
   endif
  enddo
 end subroutine
end module
program integrated
 use mock
 implicit none
 type(s_exx_ace)::a
 integer::d,m,i,j,nb,total,layout_id,err
 complex(8)::serial(5)
 logical::distinguished
 reject=.false.;baseline=.false.;veto=.false.
 combined=0;shares=0;team=1;epoch=0
 all_zero=.false.
 if(mask_run)then
  call check_mask()
  call check_empty_build()
  call check_group_failure()
 endif
 failures=0
 distinguished=.false.
 do layout_id=1,6
  cancellation=layout_id==6
  p=min(layout_id,5)
  nf=1
  if(p==3)nf=[0,3,1,0,0]
  if(p==4)nf=[0,1,1,0,0]
  if(p==5)nf=[0,0,1,0,0]
  if(layout_id==6)nf=[1,1,1,1,0]
  nb=sum(nf(:p-1));a%metric_order=nb
  allocate(a%metric_factor(nb,nb));a%metric_factor=0
  do j=1,nb
   a%metric_factor(j,j)=1
  enddo
  a%metric_rows=[(j,j=1,nb)];a%metric_cols=a%metric_rows
  do space=1,3
   do d=0,1
    a%metric_distributed=d==1
    do m=0,1
     fast=m==1
     epoch=epoch+1
     if(mask_run)call begin_group()
     shares=-1;combined=0;builds=0
     do i=1,3
      nt=[5,0,3,4,1]
      if(i==2)nt=0
      if(i==3)nt=3
      total=sum(nt(:p-1));fault=0
      do me=0,p-1
       call exercise(a,.true.)
      enddo
      if(mask_run.and.i==1)then
       call finish_group([0,0,0,0,0],-1,err)
       if(err/=0)error stop 92
      endif
      destinations=-1;levels=0
      do j=1,total
       call prepare(j)
       if(layout_id==6)then
        serial=partials(:,0,j)
        do me=1,p-1
         serial=serial+partials(:,me,j)
        enddo
        if(any(serial/=reference_sum(:,j)))distinguished=.true.
       endif
      enddo
      write(*,*)-1,p,nt(:p-1)
      sent=.false.;received=.false.
      do me=0,p-1
       call exercise(a,.false.)
      enddo
      if(count(sent)/=(p-1)*total.or.any(sent.neqv.received))error stop 65
      if(mask_run.and.(shares/=merge(p,0,p>1).or.builds/=p))error stop 93
      if(pair_run.and..not.mask_run.and.layout_id==5.and.i==3)then
       fault=4;me=1
       call exercise(a,.false.)
      endif
      if(p==4.and.i==3)then
       ! Rank 1 owns targets 4 and 5. Also interrupt a pair after its first column.
       do fault=1,merge(5,3,pair_run)
        if(fault==4)cycle
        sent=.false.;received=.false.;me=merge(0,1,fault==1)
        call exercise(a,.false.)
       enddo
      endif
     enddo
    enddo
   enddo
  enddo
  deallocate(a%metric_factor)
 enddo
 if(.not.distinguished)error stop 66
 if(any(failures(1:3)/=12))error stop 87
 if(failures(4)/=merge(12,0,pair_run.and..not.mask_run))error stop 88
 if(failures(5)/=merge(12,0,pair_run))error stop 89
end program

! Offline decomposition and I/O test. Run in a fresh scratch directory.
module parallelization
  implicit none
  integer :: nproc_group_global=7,nproc_id_global=0,nproc_size_global=1
end module
module communication
  implicit none
  integer :: remote_error=0,votes=0,verification_error=0
contains
  subroutine comm_get_max(status,group)
    integer :: status,group
    if(group/=7)error stop 100
    votes=votes+1
    status=max(status,remote_error)
    if(votes==2)status=max(status,verification_error)
  end subroutine
end module

program test_point_shards
  use parallelization,only:nproc_id_global,nproc_size_global
  use communication
  use salmonpy_point_shards
  use, intrinsic :: ieee_arithmetic
  implicit none
  integer,parameter :: n=1220
  real(8) :: coords(-5:5,3),loc(n,3),time,values(6)
  real(8),allocatable :: sample(:,:,:)
  type rank_data
    type(probe_writer) :: writer
    integer,allocatable :: ids(:),cells(:,:)
  end type
  type(rank_data) :: ranks(0:2)
  integer :: counts(129),offsets(129)
  integer :: p,r,i,j,ios,first(3),last(3),lo(3),hi(3),id,seen(n),rows
  integer,allocatable :: ids(:),cells(:,:)
  character(40) :: name
  character(120) :: header
  logical :: exists
  first=[-5,-5,-5]
  last=[5,5,5]
  do i=-5,5
    coords(i,:)=dble(i)
  enddo
  do p=1,n
    loc(p,:)=dble([mod(p,8)-4,mod(p,11)-5,0])
  enddo
  seen=0
  allocate(sample(-5:5,-5:5,-5:5))
  do i=-5,5
    sample(i,:,:)=i
  enddo
  do r=0,2
    lo=first
    hi=last
    lo(1)=-5+5*r
    hi(1)=min(5,lo(1)+4)
    call local_probe_map(loc,first,last,lo,hi,-5,coords,[1d0,1d0,1d0],ids,cells,ios)
    if(ios/=0)error stop 1
    counts(r+1)=size(ids)
    call move_alloc(ids,ranks(r)%ids)
    call move_alloc(cells,ranks(r)%cells)
  enddo
  counts(4:)=0
  counts(65)=7
  counts(66)=3
  call probe_layout(counts,offsets)
  if(any(counts(:64)/=n).or.any(counts(65:128)/=10).or.counts(129)/=0)error stop 101
  if(offsets(65)/=0.or.offsets(66)/=7.or.offsets(129)/=0)error stop 102
  name='obs_group_0_rt.data'
  do r=0,2
    ranks(r)%writer%first=offsets(r+1)
    ranks(r)%writer%total=counts(r+1)
    call open_probe_shard(ranks(r)%writer,name,'au',size(ranks(r)%ids),ios)
    if(ios/=0)error stop 2
  enddo
  ! The later owner finishes both samples before the first writes anything.
  do r=2,0,-1
    do j=1,2
      call write_probe_shard(ranks(r)%writer,ranks(r)%ids,ranks(r)%cells,ios,dble(j),2d0,3d0, &
                             sample,sample,sample,sample,sample,sample)
      if(ios/=0)error stop 3
    enddo
    call close_probe_shard(ranks(r)%writer)
    call close_probe_shard(ranks(r)%writer)
  enddo
  if(votes/=0)error stop 106
  inquire(file=name,exist=exists)
  if(exists)error stop 107
  nproc_size_global=67
  do r=2,0,-1
    nproc_id_global=64+r
    call finish_probe_output(ranks(r)%writer,name,'au',5,5,2,.false.,ios)
    if(ios/=0)error stop 108
  enddo
  nproc_id_global=0
  nproc_size_global=1
  if(votes/=9)error stop 109
  inquire(file=trim(name)//'.partial',exist=exists)
  if(exists)error stop 110
  call open_probe_shard(ranks(2)%writer,'empty.data','au',0,ios)
  inquire(file='empty.data.partial',exist=exists)
  if(exists.or.ios/=0)error stop 4
  call open_probe_shard(ranks(1)%writer,'missing.data','au',size(ranks(1)%ids),ios)
  if(ios==0)error stop 103
  call open_probe_shard(ranks(0)%writer,'missing/header.data','au',size(ranks(0)%ids),ios)
  if(ios==0)error stop 104
  open(20,file=name,status='old',action='read')
  read(20,'(A)')header
  if(index(header,'unit_system=au')==0)error stop 5
  do j=1,2
    do r=0,2
      ids=ranks(r)%ids
      cells=ranks(r)%cells
      do rows=1,size(ids)
        read(20,*)id,time,values
        if(id/=ids(rows).or.time/=dble(j))error stop 6
        if(any(cells(rows,:)/=int(loc(id,:))))error stop 7
        if(any(values(1:3)/=2*loc(id,1)).or.any(values(4:6)/=3*loc(id,1)))error stop 8
        seen(id)=seen(id)+1
      enddo
    enddo
  enddo
  read(20,*,iostat=ios)id
  if(.not.is_iostat_end(ios))error stop 9
  close(20)
  if(any(seen/=2))error stop 10
  loc(n,1)=0.5d0
  call local_probe_map(loc,first,last,lo,hi,-5,coords,[1d0,1d0,1d0],ids,cells,ios)
  if(ios/=1)error stop 11
  loc(n,1)=ieee_value(0d0,ieee_quiet_nan)
  call local_probe_map(loc,first,last,lo,hi,-5,coords,[1d0,1d0,1d0],ids,cells,ios)
  if(ios/=1)error stop 12
  call batch_check(1023,'below.data')
  call batch_check(1024,'threshold.data')
  call batch_check(1025,'tail.data')
  call batch_check(probe_block+1,'batch.data')
  call sparse_check()
  call failures()
  call distributed_check(.false.)
  call distributed_check(.true.)
  call large_layout()
  print *, 'local probe output PASS'
contains
  ! INSERT_FINISH_PROBE_OUTPUT
  subroutine distributed_check(skew)
    use iso_c_binding,only:c_int64_t
    logical,intent(in) :: skew
    integer,parameter :: owners=64, samples=3
    type(probe_writer) :: w(owners)
    integer(c_int64_t) :: got(owners),bytes,head,position
    integer :: k,t,err,idx,peer
    character,parameter :: nul=achar(0)
    character :: saved
    character(24) :: path
    integer :: local,labels(owners),indices(owners,3)
    path='check64.data'
    if(skew)path='skew64.data'
    nproc_size_global=owners
    labels=[(k,k=1,owners)]
    indices=0
    ! Different owners write interleaved samples, but verify contiguous rows.
    do k=1,owners
      w(k)%first=merge(0,k-1,skew)
      w(k)%total=owners
      local=1
      if(skew)local=merge(owners,0,k==owners)
      call open_probe_shard(w(k),path,'au',local,err)
      if(err/=0)error stop 120
    enddo
    do k=owners,1,-1
      local=w(k)%local_rows
      do t=1,samples
        call write_probe_shard(w(k),labels(w(k)%first+1:w(k)%first+local),indices(:local,:),err,dble(t),2d0,3d0, &
                               sample,sample,sample,sample,sample,sample)
        if(err/=0)error stop 121
      enddo
      call close_probe_shard(w(k))
    enddo
    inquire(file=trim(path)//'.partial',size=bytes)
    head=bytes-172*owners*samples
    do k=1,owners
      call verify_probe_file(w(k),path,'au',samples,k-1,owners,err,got(k))
      if(err/=0.or.got(k)/=172*samples+merge(head,0_c_int64_t,k==1))error stop 122
    enddo
    if(sum(got)/=bytes)error stop 123
    print *, trim(path),' verification bytes total/min/max',bytes,minval(got),maxval(got)
    ! Both sides of a partition boundary and the last byte must be covered.
    do idx=1,3
      position=head+172*samples+idx-1
      peer=idx
      if(idx==3)then
        position=bytes
        peer=owners
      endif
      open(22,file=trim(path)//'.partial',access='stream',form='unformatted',status='old')
      read(22,pos=position)saved
      write(22,pos=position)nul
      close(22)
      do k=1,owners
        call verify_probe_file(w(k),path,'au',samples,k-1,owners,err)
        if(err/=merge(8,0,k==peer))error stop 124
      enddo
      if(idx==2)then
        votes=0
        nproc_id_global=peer-1
        call finish_probe_output(w(peer),path,'au',samples,samples,1,.false.,err)
        if(err/=8.or.votes/=2)error stop 125
        verification_error=err
        nproc_id_global=merge(owners-1,0,skew)
        votes=0
        call finish_probe_output(w(nproc_id_global+1),path,'au',samples,samples,1,.false.,err)
        if(err/=8.or.votes/=2)error stop 126
        inquire(file=path,exist=exists)
        if(exists)error stop 127
        verification_error=0
      endif
      open(22,file=trim(path)//'.partial',access='stream',form='unformatted',status='old')
      write(22,pos=position)saved
      close(22)
    enddo
    ! Replay the successful close, with the publishing owner last.
    do k=1,owners
      nproc_id_global=merge(k-1,owners-k,skew)
      call finish_probe_output(w(nproc_id_global+1),path,'au',samples,samples,1,.false.,err)
      if(err/=0)error stop 128
    enddo
    inquire(file=path,exist=exists)
    if(.not.exists)error stop 129
    nproc_id_global=0
    nproc_size_global=1
  end subroutine

  subroutine batch_check(count_rows,path)
    integer,intent(in) :: count_rows
    character(*),intent(in) :: path
    type(probe_writer) :: w
    integer,allocatable :: labels(:),indices(:,:)
    integer :: k,t,err,label
    real(8) :: stamp
    w%total=count_rows
    allocate(labels(w%total),indices(w%total,3))
    labels=[(k,k=1,w%total)]
    indices=0
    indices(:,1)=mod(labels,11)-5
    call open_probe_shard(w,path,'au',w%total,err)
    if(err/=0)error stop 142
    if(len(w%rows_buffer)/=172*min(count_rows,probe_block))error stop 143
    do t=1,2
      call write_probe_shard(w,labels,indices,err,dble(t),2d0,3d0,sample,sample,sample,sample,sample,sample)
      if(err/=0)error stop 144
    enddo
    call close_probe_shard(w,err)
    if(err/=0.or.allocated(w%rows_buffer))error stop 145
    call verify_probe_file(w,path,'au',2,0,1,err)
    if(err/=0)error stop 146
    open(23,file=path//'.partial',status='old',action='read')
    read(23,*)
    do t=1,2
      do k=1,w%total
        read(23,*)label,stamp,values
        if(any(values(:3)/=2d0*indices(k,1)).or.any(values(4:)/=3d0*indices(k,1)))error stop 148
        if(label/=k.or.stamp/=dble(t))error stop 147
      enddo
    enddo
    close(23)
  end subroutine

  subroutine sparse_check()
    use iso_c_binding,only:c_int64_t
    type(probe_writer) :: w
    integer(c_int64_t) :: got(5),bytes
    integer :: k,err
    character(*),parameter :: path='obs_group_2_rt.data'
    call verify_probe_file(w,path,'au',1,64,69,err,got(1))
    if(err/=0.or.got(1)/=0)error stop 130
    w%total=1
    call open_probe_shard(w,path,'au',1,err)
    if(err/=0)error stop 131
    call write_probe_shard(w,[1],reshape([0,0,0],[1,3]),err,1d0,2d0,3d0,sample,sample,sample,sample,sample,sample)
    if(err/=0)error stop 132
    call close_probe_shard(w)
    inquire(file=path//'.partial',size=bytes)
    do k=1,5
      call verify_probe_file(w,path,'au',1,63+k,69,err,got(k))
      if(err/=0)error stop 133
    enddo
    if(sum(got)/=bytes.or.got(5)/=172.or.any(got(2:4)/=0))error stop 134
    do k=0,128
      call assign_probe_reader(w,[1,0,128],k,129)
      if(w%reader_group/=merge(0,2,k==0))error stop 135
    enddo
    call assign_probe_reader(w,[0,0,1],0,129)
    if(w%total/=0.or.w%reader_count/=129)error stop 136
    if(probe_read_path(w,'./obs_group_0_rt.data',0)/='./'//path)error stop 137
    call verify_probe_file(w,path,'au',1,0,129,err,got(1))
    if(err/=0.or.got(1)/=bytes-172)error stop 138
    call assign_probe_reader(w,[0,0,1,0],192,193)
    if(probe_read_path(w,'obs_group_3_rt.data',192)/=path)error stop 141
    call verify_probe_file(w,path,'au',1,192,193,err,got(2))
    if(err/=0.or.got(2)/=172)error stop 139
    open(22,file=path//'.partial',access='stream',form='unformatted',status='old')
    write(22,pos=bytes)achar(0)
    close(22)
    call verify_probe_file(w,path,'au',1,192,193,err)
    if(err/=8)error stop 140
  end subroutine

  subroutine failures()
    type(probe_writer) :: w
    integer :: trial,steps,err
    character(40) :: path
    do trial=1,11
      w=probe_writer()
      w%total=1
      steps=1
      write(path,'(A,I0,A)')'bad',trial,'.data'
      call open_probe_shard(w,path,'au',1,err)
      if(err/=0)error stop 111
      if(trial==1)call close_probe_shard(w)
      call write_probe_shard(w,[1],reshape([0,0,0],[1,3]),err,1d0,2d0,3d0,sample,sample,sample,sample,sample,sample)
      if((err/=0).neqv.(trial==1))error stop 112
      select case(trial)
      case(2)
        steps=2
      case(3,4)
        call close_probe_shard(w)
        open(21,file=trim(path)//'.partial',access='stream',form='unformatted',status='old')
        if(trial==3)write(21,pos=60)achar(0)
        if(trial==4)write(21,pos=1)'!'
        close(21)
      case(10)
        ! Local completion, remote stop.
        remote_error=1
      case(11)
        ! Local stop, remote completion.
        verification_error=11
      case(5)
        remote_error=4
      case(6)
        call close_probe_shard(w)
        open(21,file=trim(path)//'.partial',status='replace')
        close(21)
      case(7)
        call write_probe_shard(w,[1,2],reshape([0,0,0,0,0,0],[2,3]),err,2d0,2d0,3d0, &
                               sample,sample,sample,sample,sample,sample)
        if(err==0.or.w%samples/=1)error stop 113
      end select
      votes=0
      call finish_probe_output(w,path,'au',steps,merge(2,steps,trial==8.or.trial==11),1,.false.,err)
      if(trial>=10.and.(err/=11.or.votes/=2))error stop 135
      verification_error=0
      remote_error=0
      if((err==0).neqv.(trial==8))error stop 114
      inquire(file=path,exist=exists)
      if(exists.neqv.(trial==9))error stop 115
      if(trial==9.and.err/=10)error stop 117
      inquire(file=trim(path)//'.partial',exist=exists)
      if(.not.exists)error stop 116
    enddo
  end subroutine

  subroutine large_layout()
    integer,parameter :: points=77952
    real(8),allocatable :: probes(:,:)
    real(8) :: axis(64,3)
    integer,allocatable :: owners(:),local_ids(:),local_cells(:,:)
    integer :: q,part,stat
    allocate(probes(points,3),owners(points))
    owners=0
    do q=1,64
      axis(q,:)=dble(q)
    enddo
    do q=1,points
      probes(q,:)=dble([mod(q-1,64)+1,mod((q-1)/64,29)+1,(q-1)/(64*29)+1])
    enddo
    do part=0,15
      call local_probe_map(probes,[1,1,1],[64,29,42],[4*part+1,1,1],[4*part+4,29,42], &
                           1,axis,[1d0,1d0,1d0],local_ids,local_cells,stat)
      if(stat/=0.or.size(local_ids)/=points/16)error stop 13
      do q=1,size(local_ids)
        if(any(local_cells(q,:)/=int(probes(local_ids(q),:))))error stop 14
        owners(local_ids(q))=owners(local_ids(q))+1
      enddo
    enddo
    if(any(owners/=1))error stop 15
  end subroutine
end program

! Run with the extracted production distribute_probes procedure in the driver module below.
module parallelization
  implicit none
  integer :: nproc_id_global
  integer,parameter :: nproc_group_global=7
end module
module communication
  use parallelization
  implicit none
  integer :: mode,shape_saved(2),transferred,coord_bcasts
  integer :: layout(4,2)
  integer :: rounds,peak,totals(4),lengths(4,8),positions(4,8)
  integer,allocatable :: packed(:,:)
  real(8),allocatable :: saved(:,:)
  logical :: fail_vote
  interface comm_bcast
    module procedure bcast_i,bcast_shape,bcast_coords
  end interface
contains
  subroutine bcast_i(v,g)
    integer :: v,g
    if(g/=7)error stop 1
    if(nproc_id_global==0)mode=v
    v=mode
  end subroutine
  subroutine bcast_shape(v,g)
    integer :: v(:),g
    if(g/=7)error stop 2
    if(nproc_id_global==0)shape_saved(:size(v))=v
    v=shape_saved(:size(v))
  end subroutine
  subroutine bcast_coords(v,g)
    integer :: g
    real(8) :: v(:,:)
    if(g/=7)error stop 3
    if(nproc_id_global==0)saved=v
    v=saved
    coord_bcasts=coord_bcasts+1
  end subroutine
  subroutine comm_get_max(v,g)
    integer :: v,g
    if(g/=7)error stop 4
    if(fail_vote)v=2
  end subroutine
  subroutine comm_scatter_count(counts,n,g)
    use salmon_global, only: obs_loc_em,obs_plane_ene_em
    integer,intent(in) :: counts(:),g
    integer,intent(out) :: n
    if(allocated(obs_plane_ene_em))error stop 20
    if(allocated(obs_loc_em))error stop 24
    if(g/=7)error stop 5
    rounds=rounds+1
    if(rounds==1)then
      if(nproc_id_global==0)totals=counts
      n=totals(nproc_id_global+1)
    else if(rounds==2)then
      if(nproc_id_global==0)layout(:,rounds-1)=counts
      n=layout(nproc_id_global+1,rounds-1)
    else
      if(nproc_id_global==0)lengths(:,rounds-2)=counts
      n=lengths(nproc_id_global+1,rounds-2)
    endif
  end subroutine
  subroutine comm_scatterv_int(data,counts,offsets,local,g)
    integer,intent(in) :: data(:),counts(:),offsets(:),g
    integer,intent(out) :: local(:)
    integer :: r
    if(g/=7.or.fail_vote)error stop 6
    if(nproc_id_global==0)then
      peak=max(peak,size(data))
      if(sum(counts)>size(data))error stop 25
      packed(:sum(counts),rounds-2)=data(:sum(counts))
      positions(:,rounds-2)=offsets
      if(any(counts/=lengths(:,rounds-2)))error stop 7
    endif
    r=nproc_id_global+1
    if(size(local)/=lengths(r,rounds-2))error stop 8
    local=packed(positions(r,rounds-2)+1:positions(r,rounds-2)+lengths(r,rounds-2),rounds-2)
    if(r>1)transferred=transferred+size(local)
  end subroutine
end module

module driver
  use salmonpy_point_shards
  implicit none
contains
! INSERT_DISTRIBUTE_PROBES
end module
program test_distribution
  use driver
  use parallelization
  use communication
  use salmon_global, only: obs_num_em,obs_loc_em,allocate_observations,obs_root_only
  implicit none
  type(probe_writer) :: writer
  integer,parameter :: n=77952
  integer :: r,p,i,ios,starts(3,4),ends(3,4),first(3),last(3),trial
  integer,allocatable :: ids(:),cells(:,:),seen(:)
  real(8) :: axis(-5:5,3)
  first=[-5,-5,-5]
  last=[5,5,5]
  do i=-5,5
    axis(i,:)=i
  enddo
  starts=spread(first,2,4)
  ends=spread(last,2,4)
  starts(1,:)=[1,-5,4,-2]
  ends(1,:)=[3,-3,5,0]
  allocate(seen(n),packed(4*probe_block,8))
  obs_num_em=n
  do trial=1,7
    if(trial==6)obs_num_em=2*probe_block
    if(trial==7)obs_num_em=201
    peak=0
    seen=0
    coord_bcasts=0
    transferred=0
    fail_vote=trial==3
    starts(1,4)=-2
    if(trial==4)starts(1,4)=1
    do r=0,3
      rounds=0
      nproc_id_global=r
      obs_root_only=.true.
      call allocate_observations([merge(n,1,r==0),1],ios)
      if(ios/=0)error stop 9
      if(r==0)then
        do p=1,n
          obs_loc_em(p,:)=dble([mod(p*5,9)-5,mod(p,11)-5,1])
        enddo
        if(trial>=5)obs_loc_em=1d0
        if(trial==2)obs_loc_em(n,1)=0.5d0
      endif
      call distribute_probes(first,last,starts,ends,-5,axis,[1d0,1d0,1d0],ids,cells,ios,writer)
      if(trial==1.or.trial>=5)then
        if(writer%first/=sum(totals(:r)).or.writer%total/=obs_num_em)error stop 29
        if(rounds/=3+(obs_num_em-1)/probe_block.or.peak/=4*min(obs_num_em,probe_block))error stop 26
        if(sum(lengths(:,rounds-2))/=4*(1+mod(obs_num_em-1,probe_block)))error stop 27
      else
        if(peak/=0)error stop 28
      endif
      select case(trial)
      case(1)
        if(ios/=0.or.allocated(obs_loc_em))error stop 10
        if(r==2.and.size(ids)/=0)error stop 11
        do i=1,size(ids)
          p=ids(i)
          if(i>1)then
            if(p<=ids(i-1))error stop 12
          endif
          if(any(cells(i,:)/=[mod(p*5,9)-5,mod(p,11)-5,1]))error stop 13
          if(any(cells(i,:)<starts(:,r+1)).or.any(cells(i,:)>ends(:,r+1)))error stop 14
          seen(p)=seen(p)+1
        enddo
      case(5:7)
        if(ios/=0.or.size(ids)/=merge(obs_num_em,0,r==0))error stop 21
        if(any(cells/=1).or.transferred/=0.or.coord_bcasts/=0)error stop 22
        do i=1,size(ids)
          if(ids(i)/=i)error stop 23
        enddo
      case(2,4)
        if(ios/=1.or.obs_root_only.or.size(obs_loc_em,1)/=n)error stop 15
        if(any(saved/=obs_loc_em))error stop 16
      case(3)
        if(ios/=2.or.allocated(obs_loc_em))error stop 17
      end select
    enddo
    if(trial==1)then
      if(any(seen/=1).or.coord_bcasts/=0)error stop 18
      if(transferred/=4*(n-totals(1)))error stop 19
      print *, 'blocks',rounds-2,'peak send bytes',peak*4
      print *, 'distributed bytes',transferred*4,'previous coordinates',3*n*3*8
    endif
  enddo
  call check_encoding(11,1)
  call check_encoding(1291,3)
  print *, 'probe distribution PASS'
contains
  subroutine check_encoding(side,words)
    integer,intent(in) :: side,words
    real(8) :: grid(-5:side-6,3),loc(3,3)
    integer :: j,rc,hi(3),owner(0:0,0:0,0:0),counts(1),offsets(1),data(12)
    integer,allocatable :: sites(:,:)
    do j=-5,side-6
      grid(j,:)=j
    enddo
    hi=side-6
    loc(1,:)=first
    loc(2,:)=hi
    loc(3,:)=[-3,1,4]
    call encode_probe_sites(first,hi,loc,-5,grid,[1d0,1d0,1d0],sites,rc)
    if(rc/=0.or.size(sites,1)/=words)error stop 29
    owner=1
    call pack_probe_block(first,hi,sites,hi-first+1,owner,37,counts,offsets,data)
    do j=1,3
      if(any(data(4*j-3:4*j)/=[36+j,int(loc(j,:))]))error stop 30
    enddo
    print *, 'grid side',side,'site bytes',words*storage_size(sites)/8
  end subroutine
end program

program compare
  use iso_c_binding
  use mpi
  use exx_symmetry
  use exx_k_exchange
  use exx_k_orbits
  use exx_ace
  use ieee_arithmetic,only: ieee_is_finite
  implicit none
  type(exx_k_kernel)::op
  type(s_exx_symmetry_map)::map
  type(s_exx_ace)::ace
  integer,parameter :: np=16
  integer :: nb=16
  integer :: n=12,g,m=4,nk,nr=4,ns=192,njobs=74
  real(8) :: dv
  real(8),parameter :: lat=10.26d0,pi=acos(-1d0),mu=.11d0
  integer::rank,p,i,j,u,err,rc,t,nt,starts(np),counts(np),vol(np),ffts,base(np+1),first
  logical,allocatable::covered(:)
  integer(8)::rss,peak,traffic,transfers(2)
  real(8),allocatable::rot(:,:,:),kr(:,:),wt(:)
  real(8)::cell(3,3),time,init,elapsed
  real(8)::local(4),worst(4),sums(4),total(4),w
  complex(8),allocatable::phi(:,:,:),action(:,:,:),ref(:,:,:),fit(:,:,:)
  logical::used,broken,overlap
  integer::columns
  character(32)::route,filename
  interface
    integer(c_int64_t) function peak_bytes() bind(c)
      import c_int64_t
    end function
  end interface
  call MPI_Init(rc)
  call MPI_Comm_rank(MPI_COMM_WORLD,rank,rc)
  call MPI_Comm_size(MPI_COMM_WORLD,p,rc)
  columns=1
  call get_environment_variable('SALMON_EXX_ORBIT_COLUMN_GROUPS',filename,status=err)
  if(err==0)read(filename,*)columns
  call get_environment_variable('SALMON_EXX_ORBIT_OVERLAP',filename)
  overlap=columns>1.and.trim(filename)/='0'
  call get_command_argument(1,route)
  call check(p==np.and.(route=='kfft'.or.route=='native'))
  open(newunit=u,file='case.txt',status='old',action='read')
  read(u,*)n,m,nr,ns,njobs
  close(u)
  open(newunit=u,file='bands.txt',status='old',action='read')
  read(u,*)nb
  close(u)
  call check(any(nb==[8,16,32,64]))
  call check(any(n==[8,12,16,20]).and.any(m==[4,6,8]).and.any(ns==[32,192]))
  call check(nr>0.and.nr<=80.and.njobs>0.and.njobs<=17088)
  g=n**3;nk=m**3;dv=(lat/n)**3
  allocate(covered(g),rot(3,4,ns),kr(3,nr),wt(nr))
  do i=1,np+1
    base(i)=1+(i-1)*(nr/np)+min(i-1,mod(nr,np))
  enddo
  first=base(rank+1)
  open(newunit=u,file='diamond.dat',status='old',action='read')
  do j=1,ns
    do i=1,3
      read(u,*)rot(i,:,j)
    enddo
  enddo
  close(u)
  nt=base(rank+2)-first
  allocate(phi(g,nb,nt),action(g,nb,nt),ref(g,nb,nt),fit(g,nb,nt))
  open(newunit=u,file='in.bin',access='stream',form='unformatted',status='old',action='read')
  do i=1,nr
    read(u,pos=1_8+(i-1)*(32+16_8*g*nb))kr(:,i),wt(i)
    if(i>=first.and.i<first+nt)then
      read(u)phi(:,:,i-first+1)
    endif
  enddo
  close(u)
  if(route/='kfft'.and.nt>0)then
    write(filename,'(a,i0,a)')'kfft-',rank,'.bin'
    open(newunit=u,file=filename,status='old',action='read',form='unformatted',access='stream')
    read(u)ref
    close(u)
  endif
  inquire(file='broken',exist=broken)
  if(broken.and.rank==0)phi(1,:,1)=-phi(1,:,1)
  cell=0
  do i=1,3
    cell(i,i)=lat
  enddo
  kr=kr*(2*pi/lat)
  call symmetry_init(map,[n,n,n],[(lat/n,i=1,3)],kr,wt,rot,rot,m,err,cell)
  call check(err==0)
  do i=1,np
    starts(i)=map%first(base(i))
    counts(i)=map%first(base(i+1))-starts(i)
    vol(i)=g*nb*(base(i+1)-base(i))
  enddo
  call MPI_Barrier(MPI_COMM_WORLD,rc)
  time=MPI_Wtime()
  call exx_k_kernel_init(op,[n,n,n],[m,m,m],[(lat/n,i=1,3)],map%full_k,mu, &
      max(1,min(16,64/np)),err,starts(rank+1),counts(rank+1), &
      fft_layout='auto',cell=cell,reciprocal=cell*(2*pi/lat**2),fft_layout_sync=sync)
  call check(err==0)
  if(rank==0)print *, 'block, contiguous layout',op%block,op%contiguous_fft
  covered=.false.
  ffts=0
  do i=1,g
    if(covered(i))cycle
    covered(map%grid(i,:))=.true.
    ffts=ffts+g
  enddo
  call check(all(covered))
  time=MPI_Wtime()-time
  call MPI_Reduce(time,init,1,MPI_DOUBLE_PRECISION,MPI_MAX,0,MPI_COMM_WORLD,rc)
  if(route=='native'.and..not.broken)ffts=njobs*nb**2-nr*nb*(nb-1)/2
  if(rank==0)print *,route,' init, FFT per direction',init,ffts
  do t=0,3
    traffic=0;used=.false.
    call MPI_Barrier(MPI_COMM_WORLD,rc)
    time=MPI_Wtime()
    call apply_k_orbits(op,map,phi,phi,action,starts,counts,first,rank,MPI_COMM_WORLD,exchange,err, &
      crystal_pairs=route=='native',pairs_used=used)
    call check(used.eqv.(route=='native'.and..not.broken))
    if(used)traffic=vol(rank+1)*(np-1)
    call check(err==0)
    action=action*.25d0
    time=MPI_Wtime()-time
    call MPI_Reduce(time,elapsed,1,MPI_DOUBLE_PRECISION,MPI_MAX,0,MPI_COMM_WORLD,rc)
    ! Without overlap both transposes are already counted by exchange().
    ! Otherwise infer the forward volume from the reciprocal reverse call.
    if(.not.used.and..not.overlap)then
      call MPI_Reduce([traffic*16,0_8],transfers,2,MPI_INTEGER8,MPI_SUM,0,MPI_COMM_WORLD,rc)
    else
      call MPI_Reduce([traffic*16,traffic*16],transfers,2,MPI_INTEGER8,MPI_SUM,0,MPI_COMM_WORLD,rc)
    endif
    if(rank==0)print *, 'exchange',t,elapsed,' aggregate payload bytes',sum(transfers)
    local=0;sums=0
    time=MPI_Wtime()
    if(nt>0)then
      call exx_ace_build(ace,phi,action,dv,err)
      call check(err==0)
      call exx_ace_apply(ace,phi,fit,err)
      call check(err==0)
      if(route=='kfft'.and.t==0)ref=action
      do i=1,nt
        w=wt(first+i-1)
        sums=sums+[dv*w*real(sum(conjg(phi(:,:,i))*action(:,:,i))),dv*w*real(sum(conjg(phi(:,:,i))*ref(:,:,i))), &
                   w*sum(abs(action(:,:,i)-ref(:,:,i))**2),w*sum(abs(ref(:,:,i))**2)]
      enddo
      local(1:3)=[maxval(abs(action-ref)),maxval(abs(fit-ref)),maxval(abs(fit-action))]
      call exx_ace_clear(ace)
    endif
    local(4)=MPI_Wtime()-time
    call MPI_Allreduce(sums,total,4,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,rc)
    call MPI_Allreduce(local,worst,4,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,rc)
    rss=peak_bytes()
    call MPI_Reduce(rss,peak,1,MPI_INTEGER8,MPI_MAX,0,MPI_COMM_WORLD,rc)
    if(rank==0)then
      print *,'E, reference E, rel L2',total(:2),sqrt(total(3)/total(4))
      print *,'action, ACE vs ref, ACE fit, ACE time',worst
      print *,'peak RSS',peak
    endif
    do i=1,4
      call check(ieee_is_finite(total(i)).and.ieee_is_finite(worst(i)))
    enddo
    call check(maxval(worst(:3))<1d-10.and.abs(total(1)-total(2))<1d-10.and.total(3)<1d-20*total(4))
  enddo
  if(nt>0)then
    write(filename,'(a,a,i0,a)')trim(route),'-',rank,'.bin'
    open(newunit=u,file=filename,status='new',form='unformatted',access='stream')
    write(u)action,fit
    close(u)
  endif
  call exx_k_kernel_destroy(op)
  call MPI_Finalize(rc)
contains
  subroutine check(ok)
    logical,intent(in)::ok
    integer :: ierr
    if(.not.ok)then
      write(*,*) 'synthetic comparison failed'
      call MPI_Abort(MPI_COMM_WORLD,1,ierr)
    endif
  end subroutine

  subroutine sync(times,contiguous,status,automatic)
    use exx_fft_consensus,only:agree_fft_layout
    real(8),intent(inout)::times(2)
    logical,intent(inout)::contiguous
    logical,intent(in)::automatic
    integer,intent(inout)::status
    call agree_fft_layout(times,contiguous,status,MPI_COMM_WORLD,automatic)
  end subroutine
  subroutine exchange(send,recv,sc,recvcounts,displs,comm)
    complex(8),intent(in)::send(:)
    complex(8),intent(out)::recv(:)
    integer,intent(in)::sc(:),recvcounts(:),displs(:),comm
    integer::status
    traffic=traffic+sum(sc)-sc(rank+1)
    call MPI_Alltoallv(send,sc,displs,MPI_DOUBLE_COMPLEX,recv,recvcounts,displs,MPI_DOUBLE_COMPLEX,comm,status)
    call check(status==MPI_SUCCESS)
  end subroutine
end program

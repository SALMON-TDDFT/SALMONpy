! Compare old/new builds on two real MPI ranks. Only synthetic grid/orbital data.
program random_halo
 use mpi
 use structures
 use init_gs,only:init_wf
 use timer,only:timer_initialize
 use salmon_global,only:yn_periodic,yn_spinorbit,yn_gramschmidt_blas,method_init_wf,iseed_number_change,exx_mlwf_radius
 implicit none
 type(s_dft_system)::sys
 type(s_rgrid)::lg,mg
 type(s_parallel_info)::info
 type(s_pp_info)::pp
 type(s_orbital)::wf
 integer::rank,n,ierr,p,c,axis,lo(3),hi(3),unit
 real(8)::next(8)
 character(32)::file
 call MPI_Init(ierr)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,ierr)
 call MPI_Comm_size(MPI_COMM_WORLD,n,ierr)
 if(n/=2)error stop 'two ranks required'
 call timer_initialize
 method_init_wf='random';iseed_number_change=42;exx_mlwf_radius=0d0
 yn_gramschmidt_blas='n'
 info%isize_r=n;info%isize_o=1;info%isize_k=1;info%nporbital=1;info%id_o=0
 info%io_s=1;info%io_e=2;info%numo=2;info%numo_max=2
 info%ik_s=1;info%ik_e=1;info%im_s=1;info%im_e=1
 info%if_divide_rspace=.true.;info%if_divide_orbit=.false.
 info%icomm_r=MPI_COMM_WORLD;info%icomm_ro=MPI_COMM_WORLD;info%icomm_o=MPI_COMM_SELF
 sys%no=2;sys%nk=1;sys%hvol=1d0
 allocate(lg%coordinate(-20:20,3));lg%coordinate=0d0
 write(file,'("rank",i1,".bin")')rank
 open(newunit=unit,file=file,access='stream',form='unformatted',status='new')
 do p=0,1
  yn_periodic=merge('y','n',p==1)
  lg%num=13;lg%is=merge(1,-6,p==1);lg%ie=lg%is+12
  do axis=1,3
   mg%is=lg%is;mg%ie=lg%ie
   if(rank==0)mg%ie(axis)=lg%is(axis)+6
   if(rank==1)mg%is(axis)=lg%is(axis)+7
   mg%num=mg%ie-mg%is+1
   lo=mg%is-4;hi=mg%ie+4;hi(2)=hi(2)+1
   mg%is_array=lo;mg%ie_array=hi
   do c=0,2
    sys%if_real_orbital=c==0
    sys%nspin=max(c,1);yn_spinorbit=merge('y','n',c==2)
    if(c==0)then
     allocate(wf%rwf(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3),1,2,1,1))
    else
     allocate(wf%zwf(lo(1):hi(1),lo(2):hi(2),lo(3):hi(3),c,2,1,1))
    endif
    call init_wf(lg,mg,system=sys,info=info,pp=pp,spsi=wf)
    call random_number(next)
    write(unit) p,axis,c,lg%is,lg%ie,mg%is,mg%ie,lo,hi,next
    if(c==0)then
     write(unit) wf%rwf
     deallocate(wf%rwf)
    else
     write(unit) wf%zwf
     deallocate(wf%zwf)
    endif
   enddo
  enddo
 enddo
 close(unit)
 call MPI_Finalize(ierr)
end program

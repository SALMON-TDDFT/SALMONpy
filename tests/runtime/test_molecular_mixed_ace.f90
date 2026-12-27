program test_molecular_mixed_ace
 use mpi
 use structures
 use exx_native,only:exx_bind_system,exx_unbind_system,exx_set_phase,exx_add_action
 use exx_rt_state,only:s_exx_rt_state,rt_state_clear
 use exx_orbitals,only:orbital_ace_build
 use salmon_global,only:xc,theory,yn_periodic,yn_spinorbit,yn_dc,yn_md,yn_opt
 implicit none
 type(s_dft_system),target::system
 type(s_exx_rt_state),target::owner
 type(s_rgrid)::g
 type(s_parallel_info)::info
 type(s_orbital)::psi,hpsi
 complex(8),allocatable::u(:,:,:),w(:,:,:)
 integer::status,error,provided,rank,ranks,spatial,orbital,ir,io,cr,co,first,last,ng,i,j,k,t,index
 real(8)::residual,total
 call MPI_Init_thread(MPI_THREAD_FUNNELED,provided,error)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,error)
 call MPI_Comm_size(MPI_COMM_WORLD,ranks,error)
 if(ranks/=1.and.ranks/=2.and.ranks/=4)error stop 'test needs 1,2 or 4 ranks'
 spatial=min(2,ranks);orbital=ranks/spatial;ir=mod(rank,spatial);io=rank/spatial
 call MPI_Comm_split(MPI_COMM_WORLD,io,ir,cr,error)
 call MPI_Comm_split(MPI_COMM_WORLD,ir,io,co,error)
 first=1+io*(4/orbital);last=(io+1)*(4/orbital)
 xc='b3lyp';theory='tddft_pulse';yn_periodic='n';yn_spinorbit='n'
 yn_dc='n';yn_md='n';yn_opt='n'
 system%no=4;system%nk=1;system%nspin=1;system%ngrid=8;system%hvol=1d0;system%kmesh=1
 system%xc_input_ready=.true.;system%xc_input%xcname='b3lyp'
 g%num=[2,2,2/spatial];g%is=[1,1,1+ir*(2/spatial)];g%ie=g%is+g%num-1
 g%is_array=g%is;g%ie_array=g%ie;ng=product(g%num)
 info%isize_r=spatial;info%isize_o=orbital;info%isize_k=1;info%numm=1
 info%icomm_r=cr;info%icomm_o=co;info%icomm_ro=MPI_COMM_WORLD
 info%id_r=ir;info%id_o=io
 info%numo=last-first+1;info%numk=1;info%io_s=first;info%io_e=last
 info%ik_s=1;info%ik_e=1;info%im_s=1;info%im_e=1
 allocate(psi%zwf(2,2,g%is(3):g%ie(3),1,first:last,1,1),hpsi%zwf(2,2,g%is(3):g%ie(3),1,first:last,1,1))
 allocate(u(ng,4,1),w(ng,4,1));u=0d0;t=0
 do k=g%is(3),g%ie(3);do j=1,2;do i=1,2
  t=t+1;index=i+2*(j-1)+4*(k-1)
  if(index<=4)u(t,index,1)=1d0
 enddo;enddo;enddo
 w=-.2d0*u
 call exx_bind_system(system,owner,status)
 if(status/=0)error stop 'mixed owner bind failed'
 call exx_set_phase(system,.false.)
 call orbital_ace_build(owner%ace,u(:,first:last,:),w(:,first:last,:),1d0,cr,co,status)
 if(status/=0)error stop 'mixed ACE build failed'
 if(size(owner%ace%factors)/=32/ranks)error stop 'retained ACE not distributed across both axes'
 do t=first,last
  do k=g%is(3),g%ie(3);do j=1,2;do i=1,2
   index=i+2*(j-1)+4*(k-1)
   psi%zwf(i,j,k,1,t,1,1)=cmplx(.1d0*index+t,.01d0*index,8)
  enddo;enddo;enddo
 enddo
 hpsi%zwf=0d0
 call exx_add_action(psi,hpsi,system,g,info,rt_status=status)
 if(status/=0)error stop 'mixed ACE action failed'
 residual=0d0
 do t=first,last
  do k=g%is(3),g%ie(3);do j=1,2;do i=1,2
   index=i+2*(j-1)+4*(k-1)
   if(index<=4)then
    residual=max(residual,abs(hpsi%zwf(i,j,k,1,t,1,1)+.2d0*psi%zwf(i,j,k,1,t,1,1)))
   else
    residual=max(residual,abs(hpsi%zwf(i,j,k,1,t,1,1)))
   endif
  enddo;enddo;enddo
 enddo
 call MPI_Allreduce(residual,total,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,error)
 if(total>2d-14)error stop 'mixed ACE differs from full action'
 if(rank==0)write(*,*)'MOLECULAR_MIXED_ACE_PASS',ranks,total,32/ranks*16
 call exx_unbind_system(system);call rt_state_clear(owner)
 call MPI_Comm_free(cr,error);call MPI_Comm_free(co,error)
 call MPI_Finalize(error)
end program

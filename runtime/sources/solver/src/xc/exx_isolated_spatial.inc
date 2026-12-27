! Distributed doubled-box Coulomb FFT. Geometry maps belong to the live owner;
! only numerical ACE/coefficient payloads are checkpointed.
subroutine slab_map(n,lo,shape_local,comm,map,status)
 use mpi
 integer,intent(in)::n(3),lo(3),shape_local(3),comm
 type(slab_transfer),intent(out)::map
 integer,intent(out)::status
 integer::rank,ranks,error,i,j,k,p,t,q,slot,gz,ns,nr
 integer,allocatable::cursor(:),position(:)
 status=1
 call MPI_Comm_rank(comm,rank,error)
 call MPI_Comm_size(comm,ranks,error)
 allocate(map%sc(0:ranks-1),map%rc(0:ranks-1),map%sd(0:ranks-1),map%rd(0:ranks-1),cursor(0:ranks-1))
 map%sc=0
 do k=1,shape_local(3)
  p=(lo(3)+k-2)/(n(3)/ranks)
  map%sc(p)=map%sc(p)+shape_local(1)*shape_local(2)
 enddo
 call MPI_Alltoall(map%sc,1,MPI_INTEGER,map%rc,1,MPI_INTEGER,comm,error)
 if(error/=MPI_SUCCESS)return
 map%sd(0)=0;map%rd(0)=0
 do p=1,ranks-1
  map%sd(p)=map%sd(p-1)+map%sc(p-1)
  map%rd(p)=map%rd(p-1)+map%rc(p-1)
 enddo
 ns=sum(map%sc);nr=sum(map%rc)
 allocate(map%order(ns),position(ns),map%index(nr),map%send(ns),map%receive(nr))
 cursor=map%sd;t=0
 do k=1,shape_local(3)
  gz=lo(3)+k-2;p=gz/(n(3)/ranks)
  do j=1,shape_local(2)
   do i=1,shape_local(1)
    t=t+1;cursor(p)=cursor(p)+1;q=cursor(p)
    map%order(q)=t
    position(q)=lo(1)+i-1+n(1)*((lo(2)+j-2)+n(2)*mod(gz,n(3)/ranks))
   enddo
  enddo
 enddo
 call MPI_Alltoallv(position,map%sc,map%sd,MPI_INTEGER,map%index,map%rc,map%rd,MPI_INTEGER,comm,error)
 if(error==MPI_SUCCESS)status=0
end subroutine
subroutine isolated_slab_prepare(team,n,origin,shape_local,coefficient,comm,status)
 use mpi
 type(isolated_pair_team),intent(inout)::team
 integer,intent(in)::n(3),origin(3),shape_local(3),comm
 real(c_double),intent(in)::coefficient(:,:,:)
 integer,intent(out)::status
 type(slab_transfer)::coeff_map
 integer::ranks,rank,error,bad,total,i,j,k,q,index,n2(3),remaining,prime
 real(c_double),allocatable::flat(:)
 status=1;bad=0
 call MPI_Comm_size(comm,ranks,error)
 call MPI_Comm_rank(comm,rank,error)
 ! FFTE's fixed twiddle tables have 4096 entries; its transforms use
 ! factors 2/3/5. Reject unsupported lengths before entering the FFT kernel.
 n2=2*min(max(n,1),2048)
 if(any(n<1).or.any(n>2048).or.any(mod(n2,ranks)/=0))bad=1
 do i=1,3
  remaining=n2(i)
  do prime=2,5
   if(prime==4)cycle
   do while(mod(remaining,prime)==0)
    remaining=remaining/prime
   enddo
  enddo
  if(remaining/=1)bad=1
 enddo
 if(any(origin<1).or.any(origin+shape_local-1>n))bad=1
 if(any(shape(coefficient)/=2*shape_local))bad=1
 do k=1,size(coefficient,3)
  do j=1,size(coefficient,2)
   do i=1,size(coefficient,1)
    if(.not.ieee_is_finite(coefficient(i,j,k)))bad=1
   enddo
  enddo
 enddo
 call MPI_Allreduce(bad,total,1,MPI_INTEGER,MPI_MAX,comm,error)
 if(total/=0.or.error/=MPI_SUCCESS)return
 call isolated_pair_team_clear(team)
 team%slab_n=n;team%slab_comm=comm;team%slab_rank=rank;team%slab_ranks=ranks
 allocate(team%slab_a(n2(1),n2(2),n2(3)/ranks),team%slab_b(n2(1),n2(2),n2(3)/ranks))
 allocate(team%slab_coefficient(n2(1),n2(2),n2(3)/ranks))
 call slab_map(n2,origin,shape_local,comm,team%transfer,status)
 if(status/=0)return
 call slab_map(n2,2*(origin-1)+1,2*shape_local,comm,coeff_map,status)
 if(status/=0)return
 flat=reshape(coefficient,[size(coefficient)])
 do q=1,size(coeff_map%send)
  coeff_map%send(q)=cmplx(flat(coeff_map%order(q)),0d0,c_double)
 enddo
 call MPI_Alltoallv(coeff_map%send,coeff_map%sc,coeff_map%sd,MPI_DOUBLE_COMPLEX, &
   coeff_map%receive,coeff_map%rc,coeff_map%rd,MPI_DOUBLE_COMPLEX,comm,error)
 if(error/=MPI_SUCCESS)then
  status=1;return
 endif
 team%slab_coefficient=0d0
 do q=1,size(coeff_map%index)
  index=coeff_map%index(q)-1
  i=1+mod(index,n2(1));j=1+mod(index/n2(1),n2(2));k=1+index/(n2(1)*n2(2))
  team%slab_coefficient(i,j,k)=real(coeff_map%receive(q),c_double)
 enddo
 team%slab_a=0d0;team%slab_b=0d0
 call PZFFT3DV_MOD(team%slab_a,team%slab_b,n2(1),n2(2),n2(3),1,ranks,0,MPI_COMM_SELF,comm)
 status=0
end subroutine
subroutine isolated_slab_solve(team,density,potential,status)
 use mpi
 type(isolated_pair_team),intent(inout)::team
 complex(c_double_complex),intent(in)::density(:)
 complex(c_double_complex),intent(out)::potential(:)
 integer,intent(out)::status
 integer::q,index,i,j,k,error,n2(3)
 status=1;n2=2*team%slab_n
 if(.not.allocated(team%slab_a))return
 if(size(density)/=size(team%transfer%order).or.size(potential)/=size(density))return
 do q=1,size(density)
  team%transfer%send(q)=density(team%transfer%order(q))
 enddo
 call MPI_Alltoallv(team%transfer%send,team%transfer%sc,team%transfer%sd,MPI_DOUBLE_COMPLEX, &
   team%transfer%receive,team%transfer%rc,team%transfer%rd,MPI_DOUBLE_COMPLEX,team%slab_comm,error)
 if(error/=MPI_SUCCESS)return
 team%slab_a=0d0
 do q=1,size(team%transfer%index)
  index=team%transfer%index(q)-1
  i=1+mod(index,n2(1));j=1+mod(index/n2(1),n2(2));k=1+index/(n2(1)*n2(2))
  team%slab_a(i,j,k)=team%transfer%receive(q)
 enddo
 call PZFFT3DV_MOD(team%slab_a,team%slab_b,n2(1),n2(2),n2(3),1,team%slab_ranks,-1, &
   MPI_COMM_SELF,team%slab_comm)
 team%slab_b=team%slab_b*team%slab_coefficient
 call PZFFT3DV_MOD(team%slab_b,team%slab_a,n2(1),n2(2),n2(3),1,team%slab_ranks,1, &
   MPI_COMM_SELF,team%slab_comm)
 do q=1,size(team%transfer%index)
  index=team%transfer%index(q)-1
  i=1+mod(index,n2(1));j=1+mod(index/n2(1),n2(2));k=1+index/(n2(1)*n2(2))
  team%transfer%receive(q)=team%slab_a(i,j,k)
 enddo
 call MPI_Alltoallv(team%transfer%receive,team%transfer%rc,team%transfer%rd,MPI_DOUBLE_COMPLEX, &
   team%transfer%send,team%transfer%sc,team%transfer%sd,MPI_DOUBLE_COMPLEX,team%slab_comm,error)
 if(error/=MPI_SUCCESS)return
 do q=1,size(density)
  potential(team%transfer%order(q))=team%transfer%send(q)
 enddo
 status=0
end subroutine
integer(int64) function isolated_slab_bytes(team) result(bytes)
 type(isolated_pair_team),intent(in)::team
 bytes=0_int64
 if(allocated(team%slab_a))bytes=16_int64*(size(team%slab_a,kind=int64)+size(team%slab_b,kind=int64)) &
   +8_int64*size(team%slab_coefficient,kind=int64)
end function

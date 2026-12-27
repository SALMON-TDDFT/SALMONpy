! Benchmark only. Count logical complex data transfers excluding self.
module learned_payload
  implicit none
  integer(8)::traffic(3)=0,calls(3)=0
contains
  subroutine record_payload(which,counts,datatype,comm)
    use mpi
    integer::which,counts(*),datatype,comm,n,r,rc
    if(datatype/=MPI_DOUBLE_COMPLEX)return
    call MPI_Comm_size(comm,n,rc)
    call MPI_Comm_rank(comm,r,rc)
    traffic(which)=traffic(which)+16_8*(sum(int(counts(:n),8))-counts(r+1))
    calls(which)=calls(which)+1
  end subroutine
end module

subroutine mpi_alltoallv(s,sc,sd,st,r,rc,rd,rt,c,i)
  use learned_payload
  implicit none
  integer::sc(*),sd(*),st,rc(*),rd(*),rt,c,i
  integer(1)::s(*),r(*)
  call record_payload(1,sc,st,c)
  call pmpi_alltoallv(s,sc,sd,st,r,rc,rd,rt,c,i)
end subroutine

subroutine mpi_allgatherv(s,n,st,r,rc,rd,rt,c,i)
  use learned_payload
  implicit none
  integer::n,st,rc(*),rd(*),rt,c,i
  integer(1)::s(*),r(*)
  call record_payload(2,rc,rt,c)
  call pmpi_allgatherv(s,n,st,r,rc,rd,rt,c,i)
end subroutine

subroutine mpi_reduce_scatter(s,r,rc,rt,op,c,i)
  use learned_payload
  implicit none
  integer::rc(*),rt,op,c,i
  integer(1)::s(*),r(*)
  call record_payload(3,rc,rt,c)
  call pmpi_reduce_scatter(s,r,rc,rt,op,c,i)
end subroutine

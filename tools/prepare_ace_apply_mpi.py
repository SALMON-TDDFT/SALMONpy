"""Extract ACE metric application and column dispatch, without solver setup."""
from pathlib import Path

xc = Path(__file__).resolve().parents[1]/'runtime/sources/solver/src/xc'
src = (xc/'exx_distributed_metric.f90').read_text(encoding='utf-8')
orb = (xc/'exx_orbitals.f90').read_text(encoding='utf-8')


def section(text, begin, end):
    start = text.index(begin)
    return text[start:text.index(end, start)]


print("""
module probe
 use mpi
 implicit none
 type s_exx_ace
  integer metric_order,metric_comm
  logical metric_distributed
  integer,allocatable::metric_rows(:),metric_cols(:)
  complex(8),allocatable::metric_factor(:,:)
 end type
 integer calls,words,base,phase,order
 logical capture,replay
 complex(8),allocatable::parts(:,:,:),results(:,:,:)
contains
 subroutine comm_get_groupinfo(comm,r,p)
  integer comm,r,p,e
  call MPI_Comm_rank(comm,r,e)
  call MPI_Comm_size(comm,p,e)
 end subroutine
 subroutine comm_summation(a,b,count,comm)
  complex(8),intent(in)::a(:)
  complex(8),intent(out)::b(:)
  integer,intent(in)::count,comm
  integer e,l,k,ii,rr
  calls=calls+1
  words=words+count
  phase=phase+1
  if(phase>2.or.(count/=order.and.count/=2*order))error stop 'SUM shape'
  ! Replay isolates collective ordering from compiler-dependent local arithmetic.
  if(replay.and..not.capture)then
   call MPI_Allreduce(parts(1,base,phase),b,count,MPI_DOUBLE_COMPLEX,MPI_SUM,comm,e)
  else
   call MPI_Allreduce(a,b,count,MPI_DOUBLE_COMPLEX,MPI_SUM,comm,e)
  endif
  if(e/=MPI_SUCCESS)error stop 'SUM failed'
  do l=1,count/order
   k=(l-1)*order
   if(capture)then
    parts(:,base,phase)=a
    results(:,base,phase)=b
   else
    if(.not.replay)then
     if(any(transfer(a(k+1:k+order),[0_8])/=transfer(parts(:,base+l-1,phase),[0_8])))error stop 'local order'
    endif
    do ii=1,order
     if(any(transfer(b(k+ii),[0_8])/=transfer(results(ii,base+l-1,phase),[0_8])))then
      call MPI_Comm_rank(comm,rr,e)
      print *,rr,order,count,base,l,phase,ii,b(k+ii),results(ii,base+l-1,phase)
      flush(6)
      error stop 'SUM order'
     endif
    enddo
   endif
  enddo
 end subroutine
""")
print(section(src, '  pure subroutine metric_grid(', '  subroutine metric_deliver('))
print(section(src, '  subroutine distributed_metric_apply(', '  logical function finite_matrix('))
print("""
 subroutine check(comm,n,ng,kind)
  integer comm,n,ng,kind
  type(s_exx_ace) ace
  integer r,p,nr,nc,b,i,j,x,y,lane,width,first_lane,result_lane,metric_rank,metric_size,empty,unused
  integer start,err,reference_words
  logical pair_ok,metric_pair
  complex(8) inputs(n,3),ref(n,3),overlap_r(n),rotated(n),coeff(n),overlap(n),panel(ng,2),partial_action(ng)
  call comm_get_groupinfo(comm,r,p)
  call metric_grid(p,n,nr,nc,b)
  ace%metric_order=n
  ace%metric_comm=comm
  ace%metric_distributed=.true.
  ace%metric_rows=pack([(i,i=1,n)],[(mod((i-1)/b,nr)==r/nc,i=1,n)])
  ace%metric_cols=pack([(i,i=1,n)],[(mod((i-1)/b,nc)==mod(r,nc),i=1,n)])
  empty=merge(1,0,size(ace%metric_rows)*size(ace%metric_cols)==0)
  call MPI_Allreduce(empty,unused,1,MPI_INTEGER,MPI_SUM,comm,err)
  if(size(ace%metric_rows)==0)ace%metric_rows=[0]
  if(size(ace%metric_cols)==0)ace%metric_cols=[0]
  allocate(ace%metric_factor(size(ace%metric_rows),size(ace%metric_cols)))
  do j=1,size(ace%metric_cols)
   y=ace%metric_cols(j)
   do i=1,size(ace%metric_rows)
    x=ace%metric_rows(i)
    ace%metric_factor(i,j)=cmplx(.3d0*x,-.2d0*y,8)
    if(kind==2)ace%metric_factor(i,j)=cmplx((-1d0)**(x+y),0d0,8)
    if(kind==3)ace%metric_factor(i,j)=(-0d0,-0d0)
   enddo
  enddo
  do j=1,3
   do i=1,n
    inputs(i,j)=cmplx(.1d0*i+j,(-1d0)**i,8)
    if(kind==2)inputs(i,j)=cmplx(merge(2d0**54,1d0,i<=2),j*1d0,8)
    if(kind==3)inputs(i,j)=(-0d0,-0d0)
   enddo
  enddo
  order=n
  allocate(parts(n,3,2),results(n,3,2))
  capture=.true.
  calls=0
  words=0
  do base=1,3
   phase=0
   call distributed_metric_apply(ace,inputs(:,base),rotated,ref(:,base),overlap)
   if(phase/=2)error stop 'reference'
  enddo
  reference_words=words
  if(calls/=6.or.words/=6*n)error stop 'reference count'
  capture=.false.
  words=0
  calls=0
  pair_ok=n<=ng/2.and.ng<=huge(ng)/2
""")
print(section(orb, '    metric_pair=.false.', '    ! Keep the Bcast count'))
print("""
  if(metric_pair.neqv.(pair_ok.and.(p==2.or.p==4.or.n<=2)))error stop 'eligibility'
  do start=1,3,2
   width=min(2,4-start)
   do lane=1,width
    overlap_r=inputs(:,start+lane-1)
    base=merge(start,start+lane-1,metric_pair.and.width==2)
    phase=0
""")
print(section(orb,'        first_lane=lane\n        if(metric_pair.and.width==2)',"        else\n          call zgemv('C'"))
print('        endif')
print(section(orb, '        do result_lane=first_lane,lane','          partial_action=0d0'))
print("""
          if(phase/=2)error stop 'phase count'
          if(any(transfer(coeff,[0_8])/=transfer(ref(:,start+result_lane-1),[0_8])))error stop 'coefficient'
        enddo
   enddo
  enddo
  if(words/=reference_words.or.calls/=merge(4,6,metric_pair))error stop 'volume'
  call MPI_Comm_rank(MPI_COMM_WORLD,i,err)
  if(i==0)print *,p,n,ng,kind,unused,metric_pair,calls,words*16
  deallocate(parts,results)
 end subroutine
end module
program exercise
 use probe
 implicit none
 integer rank,np,e,g,p,i,n,k,comm
 integer,parameter::sizes(8)=[1,2,3,7,16,33,128,257]
 character(32) mode
 call get_command_argument(1,mode)
 replay=mode=='replay'
 if(mode/=''.and..not.replay)error stop 'invalid mode'
 call MPI_Init(e)
 call comm_get_groupinfo(MPI_COMM_WORLD,rank,np)
 if(np/=16)error stop 'requires 16 ranks'
 do g=0,3
  p=16/2**g
  call MPI_Comm_split(MPI_COMM_WORLD,rank/p,15-rank,comm,e)
  do i=1,size(sizes)
   n=sizes(i)
   do k=1,3
    call check(comm,n,2*n,k)
    call check(comm,n,2*n-1,k)
   enddo
  enddo
  call MPI_Comm_free(comm,e)
 enddo
 call MPI_Barrier(MPI_COMM_WORLD,e)
 if(rank==0)then
  if(replay)then
   print *,'PASS communication replay only'
  else
   print *,'PASS all ACE applications'
  endif
 endif
 call MPI_Finalize(e)
end program
""")

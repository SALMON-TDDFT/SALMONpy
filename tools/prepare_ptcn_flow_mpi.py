"""Emit synthetic 16-rank PT-CN projection and norm tests, without physical operators.

Split before program flow. Compile communication, production ptcn_core,
ptcn_distributed_matrix and ptcn_native_matrix, then flow with -DUSE_SCALAPACK.
Audit sources and application objects before linking with ScaLAPACK and BLAS.
Run --abort separately to exercise the intentional MPI_Abort.
"""
from pathlib import Path

src = Path(__file__).resolve().parents[1]/'runtime/sources/solver/src'
comm = (src/'parallel/communication.f90').read_text(encoding='utf-8')
native = (src/'rt/ptcn_native.f90').read_text(encoding='utf-8')


def part(text, begin, end):
    i = text.index(begin)
    return text[i:text.index(end, i)]


print("""
module communication
 use mpi
 implicit none
 integer,private,save::hse_attempt=0
 interface comm_summation
  module procedure sum_real,sum_matrix
 end interface
contains
""")
print(part(comm, '  subroutine comm_hse_begin(', '  subroutine comm_hse_sum('))
print("""
 subroutine sum_real(a,b,group)
  real(8)::a,b
  integer::group,e
  call MPI_Allreduce(a,b,1,MPI_DOUBLE_PRECISION,MPI_SUM,group,e)
  if(e/=MPI_SUCCESS)error stop 11
 end subroutine
 subroutine sum_matrix(a,b,n,group)
  complex(8)::a(:,:),b(:,:)
  integer::n,group,e
  call MPI_Allreduce(a,b,n,MPI_DOUBLE_COMPLEX,MPI_SUM,group,e)
  if(e/=MPI_SUCCESS)error stop 12
 end subroutine
 subroutine comm_get_max(code,group)
  integer::code,group,e
  call MPI_Allreduce(MPI_IN_PLACE,code,1,MPI_INTEGER,MPI_MAX,group,e)
  if(e/=MPI_SUCCESS)error stop 13
 end subroutine
end module
program flow
 use communication
 use ptcn_native_matrix
 use ptcn_core
 use ieee_arithmetic
 use iso_fortran_env, only:int64
 implicit none
 type info_type
  integer::icomm_rko,ik_s=1
 end type
 type system_type
  integer::no
  real(8)::hvol=1d0
  real(8),allocatable::rocc(:,:,:)
 end type
 type(info_type)::info
 type(system_type)::system
 type(ptcn_owner_matrix)::owner
 integer,parameter::ng=83,nk=2
 real(8),parameter::dt=.0078125d0
 integer::e,me,np,layout,mode,width(0:15),first,nlocal,norms,projects,callback_status
 integer::apps,builds,err,i,j,k,col,bad,ref_apps,other_apps,other_builds
 real(8)::initial_norm,residual,post_residual,correction_norm,scale,ref_post,ref_residual,other_residual
 complex(8),allocatable::u(:,:,:),initial_hu(:,:,:),rhs_cn(:,:,:),x(:,:,:),work_hu(:,:,:),ref(:,:,:),expected(:,:,:)
 character(16)::arg
 call MPI_Init(e)
 info%icomm_rko=MPI_COMM_WORLD
 call MPI_Comm_size(info%icomm_rko,np,e)
 call MPI_Comm_rank(info%icomm_rko,me,e)
 if(np/=16)call MPI_Abort(MPI_COMM_WORLD,1,e)
 call get_command_argument(1,arg)
 do layout=1,5
  if(arg=='--abort'.and.layout/=4)cycle
  width=2
  select case(layout)
  case(2)
   width(15)=1
  case(3)
   width(15)=3
  case(4)
   width(0:15:2)=0
  case(5)
   width=0
   width(15)=1
  end select
  system%no=sum(width)
  first=1+sum(width(:me-1))
  nlocal=width(me)
  allocate(system%rocc(system%no,nk,1),u(ng,nlocal,nk))
  allocate(initial_hu,work_hu,rhs_cn,x,ref,expected,mold=u)
  system%rocc=2
  system%rocc(2::2,2,1)=1
  u=0
  do k=1,nk
   do j=1,nlocal
    col=first+j-1
    u(col,j,k)=1
   enddo
  enddo
  call ptcn_owner_create(owner,ng,system%no,first,first+nlocal-1,info%icomm_rko,err)
  if(err/=0)error stop 14
  if(owner%direct.neqv.(layout<=2))error stop 27
  if(owner%packed.neqv.(layout>=3))error stop 15
  do mode=0,1
   if(mode==1)call comm_hse_begin(1)
   callback_status=0
   if(mode==0.or.arg=='--abort')then
    do bad=1,3
     call action(u,initial_hu,.true.)
     norms=0
     projects=0
     if(me==15)then
      if(bad==1)initial_hu(1,1,1)=ieee_value(0d0,ieee_quiet_nan)
      if(bad==2)initial_hu(1,1,1)=ieee_value(0d0,ieee_positive_inf)
     endif
     if(bad==3)initial_hu=0
     if(bad<3)then
      call solve()
     else
      call exx_ptcn_solve(initial_hu,dt,1d0,action,precondition,global_norm,x,residual,builds,apps,err, &
       noccupied=system%no,projection=project,consensus=consensus)
     endif
     if(err==0.or.projects/=0.or.apps/=0.or.builds/=0.or.norms/=merge(1,0,bad==3))error stop 16
    enddo
   endif
   if(mode==0.and.me==0)print *,'PASS checked NaN, Infinity, zero norm',layout
   call action(u,initial_hu,.true.)
   norms=0
   projects=0
   call solve()
   if(err/=0.or.builds/=1.or.apps<2)error stop 17
   if(projects/=1+apps+builds.or.norms/=1+apps+builds)error stop 18
   if(initial_norm/=sqrt(real(nk*system%no,8)))error stop 19
   ! u consists of basis vectors. Only same-occupation rows are projected out.
   expected=initial_hu
   do k=1,nk
    do j=1,nlocal
     do i=1,system%no
      if(system%rocc(i,k,1)==system%rocc(first+j-1,k,1))expected(i,j,k)=0
     enddo
    enddo
   enddo
   expected=u-(0d0,.5d0)*dt*expected
   if(any(expected/=rhs_cn))error stop 20
   ! Independent legacy recomputation, excluded from the measured call counts.
   call project(u,initial_hu,system%hvol,work_hu,system%no)
   work_hu=u-(0d0,.5d0)*dt*work_hu
   scale=global_norm(u)
   if(.not.same_bits(work_hu,rhs_cn).or.scale/=initial_norm)error stop 21
   norms=0
   projects=0
   initial_hu=u
""")
print(part(native, '  correction_norm=global_norm(x-initial_hu)', '  call state_metrics(x,gram,ne,status)'))
print(part(native, '  call action(x,work_hu,.true.)\n  call project(x,work_hu', '  status=0'))
print("""
   if(norms/=2.or.projects/=1)error stop 22
   if(.not.ieee_is_finite(correction_norm).or..not.ieee_is_finite(post_residual))error stop 23
   if(correction_norm/=global_norm(x-u)/scale)error stop 24
   if(post_residual/=residual.or.post_residual>=1d-10)error stop 25
   ! Independent solve without cached initial action, RHS or norm exports.
   norms=0
   projects=0
   call exx_ptcn_solve(u,dt,system%hvol,action,precondition,global_norm,work_hu,other_residual, &
    other_builds,other_apps,err,noccupied=system%no,use_anderson=.true.,projection=project, &
    consensus=consensus,mixing_reduce=reduce_gram)
   if(err/=0.or.other_builds/=builds+1.or.other_apps/=apps.or.other_residual/=residual)error stop 28
   if(.not.same_bits(work_hu,x))error stop 29
   if(mode==0)then
    ref=x
    ref_apps=apps
    ref_post=post_residual
    ref_residual=residual
   else
    if(.not.same_bits(x,ref).or.apps/=ref_apps.or.ref_post/=post_residual.or.ref_residual/=residual)error stop 26
    call comm_hse_end()
   endif
   if(me==0)print *,'PASS layout mode empty apps norm residual',layout,mode,count(width==0),apps,initial_norm,residual
  enddo
  call ptcn_owner_destroy(owner)
  deallocate(system%rocc,u,initial_hu,work_hu,rhs_cn,x,ref,expected)
 enddo
 call MPI_Finalize(e)
contains
 logical function same_bits(a,b)
  complex(8),intent(in)::a(:,:,:),b(:,:,:)
  same_bits=all(transfer(a,[0_int64],2*size(a))==transfer(b,[0_int64],2*size(b)))
 end function
 subroutine solve()
""")
print(part(native, '  call exx_ptcn_solve(u,dt,system%hvol,action,precondition,global_norm,x,residual,builds,apps,err, &',
           '  builds=builds+1 ! Account'))
print("""
 end subroutine
 subroutine action(a,b,refresh)
  complex(8),intent(in)::a(:,:,:)
  complex(8),intent(out)::b(:,:,:)
  logical,intent(in)::refresh
  integer::l,q,p
  b=0
  do q=1,nk
   do l=1,nlocal
    p=first+l-1
    b(p,l,q)=.25d0
    b(mod(p,system%no)+1,l,q)=.125d0
    b(p+system%no,l,q)=cmplx(p,q,8)/128d0
   enddo
  enddo
 end subroutine
 subroutine precondition(a,b)
  complex(8),intent(in)::a(:,:,:)
  complex(8),intent(out)::b(:,:,:)
  b=a
 end subroutine
""")
print(part(native,' subroutine reduce_gram(', ' subroutine action(').replace(
    ' do kk=1,size(a,3)', ' projects=projects+1\n do kk=1,size(a,3)'))
print(part(native,' real(8) function global_norm(', ' subroutine pack(').replace(
    ' local=sum(abs(a)**2)', ' norms=norms+1\n local=sum(abs(a)**2)'))
print('end program')

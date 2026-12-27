program test_molecular_scf_restart
  use iso_c_binding
  use mpi
  use communication,only:comm_attach
  implicit none
  interface
    integer(c_int) function start(path,steps,token) bind(C,name='sp_gs_start')
      import
      character(c_char),intent(in)::path(*)
      integer(c_int),value::steps
      integer(c_int64_t),intent(out)::token
    end function
    integer(c_int) function bootstrap(path,token) bind(C,name='sp_gs_scf_bootstrap')
      import
      character(c_char),intent(in)::path(*)
      integer(c_int64_t),intent(out)::token
    end function
    integer(c_int) function disk(token,path,mode) bind(C,name='sp_gs_scf_disk')
      import
      integer(c_int64_t),value::token
      character(c_char),intent(in)::path(*)
      integer(c_int),value::mode
    end function
    integer(c_int) function candidate(token,snapshot,mode) bind(C,name='sp_gs_scf_candidate')
      import
      integer(c_int64_t),value::token,snapshot
      integer(c_int),value::mode
    end function
    integer(c_int) function advance(token,steps) bind(C,name='sp_gs_continue')
      import
      integer(c_int64_t),value::token
      integer(c_int),value::steps
    end function
    integer(c_int) function close_state(token) bind(C,name='sp_gs_close')
      import
      integer(c_int64_t),value::token
    end function
    integer(c_int) function observations(token,stats,values) bind(C,name='sp_gs_info')
      import
      integer(c_int64_t),value::token
      integer(c_int),intent(out)::stats(4)
      real(c_double),intent(out)::values(3)
    end function
    integer(c_int) function state_info(token,values) bind(C,name='sp_gs_scf_info')
      import
      integer(c_int64_t),value::token
      integer(c_int),intent(out)::values(6)
    end function
    integer(c_int) function layout(token,quantity,ndim,dims,lower) bind(C,name='sp_gs_array_info')
      import
      integer(c_int64_t),value::token
      integer(c_int),value::quantity
      integer(c_int),intent(out)::ndim
      integer(c_int64_t),intent(out)::dims(7),lower(7)
    end function
    integer(c_int) function read_array(token,quantity,r,im,n) bind(C,name='sp_gs_read')
      import
      integer(c_int64_t),value::token,n
      integer(c_int),value::quantity
      type(c_ptr),value::r,im
    end function
  end interface
  type data_array
    real(c_double),allocatable::r(:),im(:)
  end type
  type(data_array)::reference(5),restored,before_failure(5)
  integer,parameter::quantities(5)=[1,2,3,5,6]
  integer(c_int64_t)::token
  integer(c_int)::counts(6),previous_counts(6),stats(4)
  real(c_double)::reference_values(3),previous_values(3),current_values(3)
  integer::error,status,split,i,provided,unit
  character(32)::argument,mode
  call MPI_Init_thread(MPI_THREAD_FUNNELED,provided,error)
  if(provided<MPI_THREAD_FUNNELED)stop 1
  call comm_attach(MPI_COMM_WORLD,status)
  call require(status==0,1)
  split=46
  call get_environment_variable('SALMONPY_SCF_SPLIT',argument,status=status)
  if(status==0)read(argument,*)split
  mode='all'
  call get_environment_variable('SALMONPY_SCF_MODE',argument,status=status)
  if(status==0)mode=argument
  if(mode=='resume')then
    call reference_file(.true.)
  else
  call require(start('input.inp'//c_null_char,split+4,token)==0,2)
  call require(observations(token,stats,reference_values)==0,60)
  do i=1,5
    call capture(token,quantities(i),reference(i))
  enddo
  call require(close_state(token)==0,3)
  if(mode=='save')call reference_file(.false.)
  call require(start('input.inp'//c_null_char,split,token)==0,4)
  call require(disk(token,'molecular-scf.bin'//c_null_char,0)==0,5)
  call require(close_state(token)==0,6)
  if(mode=='save')then
    print *,'MOLECULAR_SCF_SAVED split=',split
    call MPI_Finalize(error)
    stop
  endif
  endif
  call require(bootstrap('input.inp'//c_null_char,token)==0,7)
  call require(state_info(token,counts)==0,8)
  call require(counts(5)==0,9)
  call require(disk(token,'molecular-scf.bin'//c_null_char,2)==0,10)
  call require(candidate(token,0_c_int64_t,3)==0,11)
  call require(state_info(token,counts)==0,12)
  call require(counts(2)==split.and.counts(5)==0,13)
  previous_counts=counts
  call require(observations(token,stats,previous_values)==0,61)
  do i=1,5
    call capture(token,quantities(i),before_failure(i))
  enddo
  open(newunit=unit,file='truncated-scf.bin',access='stream',form='unformatted',status='new')
  write(unit)1234
  close(unit)
  call require(disk(token,'truncated-scf.bin'//c_null_char,2)/=0,50)
  call require(state_info(token,counts)==0,51)
  call require(all(counts==previous_counts),52)
  call require(observations(token,stats,current_values)==0,62)
  call require(all(current_values==previous_values),63)
  do i=1,5
    call capture(token,quantities(i),restored)
    call require(all(restored%r==before_failure(i)%r),53)
    call require(all(restored%im==before_failure(i)%im),54)
  enddo
  ! Re-read and publish the valid candidate after the rejected truncated stream.
  call require(disk(token,'molecular-scf.bin'//c_null_char,2)==0,55)
  call require(candidate(token,0_c_int64_t,3)==0,56)
  call require(advance(token,4)==0,14)
  call require(state_info(token,counts)==0,15)
  call require(counts(2)==split+4.and.counts(5)==4,16)
  call require(observations(token,stats,current_values)==0,64)
  call require(all(current_values==reference_values),65)
  do i=1,5
    call capture(token,quantities(i),restored)
    call require(size(restored%r)==size(reference(i)%r),17)
    call require(all(restored%r==reference(i)%r),20+quantities(i))
    call require(all(restored%im==reference(i)%im),30+quantities(i))
  enddo
  call require(close_state(token)==0,18)
  print *,'MOLECULAR_SCF_RESTART_PASS split=',split,' executed_after_bootstrap=',counts(5)
  call MPI_Finalize(error)
contains
  subroutine reference_file(reading)
    logical,intent(in)::reading
    integer::u,j,saved_split
    integer(c_int64_t)::n
    if(reading)then
      open(newunit=u,file='continuous-reference.bin',access='stream',form='unformatted',status='old')
      read(u)saved_split,reference_values
      call require(saved_split==split,70)
    else
      open(newunit=u,file='continuous-reference.bin',access='stream',form='unformatted',status='new')
      write(u)split,reference_values
    endif
    do j=1,5
      if(reading)then
        read(u)n
        call require(n>0.and.n<10000000,71)
        allocate(reference(j)%r(n),reference(j)%im(n))
        read(u)reference(j)%r,reference(j)%im
      else
        n=size(reference(j)%r,kind=c_int64_t)
        write(u)n
        write(u)reference(j)%r,reference(j)%im
      endif
    enddo
    close(u)
  end subroutine

  subroutine capture(owner,quantity,values)
    integer(c_int64_t),intent(in)::owner
    integer,intent(in)::quantity
    type(data_array),intent(out),target::values
    integer(c_int)::ndim
    integer(c_int64_t)::dims(7),lower(7),n
    call require(layout(owner,quantity,ndim,dims,lower)==0,40)
    n=product(dims(:ndim))
    allocate(values%r(n),values%im(n));values%im=0d0
    call require(read_array(owner,quantity,c_loc(values%r),c_loc(values%im),n)==0,41)
  end subroutine
  subroutine require(ok,code)
    logical,intent(in)::ok
    integer,intent(in)::code
    if(.not.ok)then
      print *,'MOLECULAR_SCF_RESTART_FAIL ',code
      call MPI_Abort(MPI_COMM_WORLD,code,error)
    endif
  end subroutine
end program

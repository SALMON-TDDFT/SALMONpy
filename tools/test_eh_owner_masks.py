"""Standalone synthetic Yee ownership check. No solver or MPI initialization."""
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / 'runtime/sources/solver/src'
    checker = [sys.executable, str(root / 'tools/check_forbidden_eigensolvers.py')]
    subprocess.run(checker + ['--source-root', source], check=True)
    text = (source / 'maxwell/embedded_eh.f90').read_text(encoding='utf-8')

    def section(first, following):
        start = text.index(first)
        return text[start:text.index(following, start)]

    routines = section('  logical function owns_lower_face', '  integer(c_int) function sp_eh_step_owned')
    routines += section('  logical function owns_sample', '  integer(c_int) function sp_eh_step_performance')
    deposit = section('    state%current=0d0;row=0;cursor=0', '    state%step=state%step+1')
    initial = section('    row=0;cursor=0\n    local_A=0d0', '    do s=0,nsteps-1')
    points = (source / 'maxwell/fdtd_eh.f90').read_text(encoding='utf-8')
    program = points[points.index('module salmonpy_eh_points'):points.index('module salmonpy_point_shards')] + '''module synthetic
  use salmonpy_eh_points
  use iso_c_binding
  implicit none
  type grid
    integer :: is(3),ie(3)
  end type
  type system_type
    type(grid) :: mg
  end type
  type field_buffers
    real(8) :: ex_y(-1:7,-1:7,-1:7),ex_z(-1:7,-1:7,-1:7)
    real(8) :: ey_z(-1:7,-1:7,-1:7),ey_x(-1:7,-1:7,-1:7)
    real(8) :: ez_x(-1:7,-1:7,-1:7),ez_y(-1:7,-1:7,-1:7)
  end type
  type field_context
    type(field_buffers) :: fe
    real(8) :: current(3,0:7,0:7,0:7)
    integer :: mpi_child_owner=0
    type(system_type) :: fs
''' + section('    type(point_table) :: points', '    real(8),allocatable :: current') + '''
  end type
  type(field_context),allocatable :: state
contains
''' + routines + section('  subroutine checkpoint_points(', '  end subroutine checkpoint_i2') + '''  end subroutine checkpoint_i2

  subroutine comm_end_children(owner)
    integer :: owner
    error stop 10
  end subroutine
  subroutine route(J,A_old,local_A,nlocal,owned)
    integer :: nlocal,owned,p,cursor,row,d,side,index(3),status,site(3)
    logical :: center
    real(8) :: J(3,nlocal),A_old(3,nlocal),local_A(3,nlocal)
''' + deposit + '''
    if(owned==0)return
''' + initial + '''
  end subroutine
end module
program test
  use synthetic
  implicit none
  integer,parameter :: n=512
  integer :: rank,p,d,side,idx(3),mode,lo(3),hi(3)
  integer(c_int) :: currents(n),centers(n),want(n),samples(n),total(n)
  integer :: count_local,i,jj,k,layout,ios,unit,other
  integer(c_int),allocatable :: raw(:,:),large(:,:)
  type(point_table) :: test_map
  integer :: base(3),q,boxes(6,2)
  integer(kind=8) :: length1,length2
  character(1) :: byte1,byte2
  real(8) :: values(3,n),packed(3,n),sampled(3,n),expected(3,n),a(3,n),initial(3,n)
  real(8) :: reference(3,0:7,0:7,0:7)
  allocate(large(3,77952))
  do p=1,size(large,2)
    q=mod(p-1,38976)
    if(p<=38976)then
      large(:,p)=[10+q/(29*64),20+mod(q/64,29),30+mod(q,64)]
    else
      large(:,p)=[60+q/(21*64),21+mod(q/64,21),50+mod(q,64)]
    endif
  enddo
  call build_points(test_map,large,ios)
  if(ios/=0.or.test_map%period/=64)error stop 16
  if(size(test_map%runs,2)/=1218.or.allocated(test_map%dense))error stop 17
  base=[-50,3,-21]
  test_map%base=base
  do p=size(large,2),1,-1
    if(any(point_at(test_map,p)/=large(:,p)+base))error stop 18
  enddo
  print *, 'native point bytes',size(test_map%runs)*storage_size(ios)/8,'previous',size(large)*storage_size(ios)/8
  boxes(:,1)=[38976,10,20,30,29*64,64]
  boxes(:,2)=[77952,60,21,50,21*64,64]
  allocate(state)
  call build_layer_points(state%points,77952,boxes,ios)
  if(ios/=0.or.allocated(state%points%dense).or.allocated(state%points%runs))error stop 30
  state%points%base=base
  do p=1,77952
    large(:,p)=large(:,p)+base
    if(any(point_at(state%points,p)/=large(:,p)))error stop 31
  enddo
  open(newunit=unit,status='scratch',access='stream',form='unformatted')
  open(newunit=other,status='scratch',access='stream',form='unformatted')
  call checkpoint_points(unit,.false.,ios)
  call checkpoint_i2(other,.false.,large,ios)
  if(ios/=0)error stop 32
  inquire(unit,size=length1)
  inquire(other,size=length2)
  if(length1/=length2)error stop 33
  rewind(unit)
  rewind(other)
  do i=1,int(length1)
    read(unit)byte1
    read(other)byte2
    if(byte1/=byte2)error stop 34
  enddo
  close(unit)
  close(other)
  print *, 'layer bytes',size(state%points%layers)*storage_size(ios)/8,'stream bytes',length1
  deallocate(state)
  do i=1,6
    q=boxes(i,2)
    boxes(i,2)=-1
    call build_layer_points(test_map,77952,boxes,ios)
    if(ios==0)error stop 35
    boxes(i,2)=q
  enddo
  boxes(2,2)=huge(1)
  call build_layer_points(test_map,77952,boxes,ios)
  if(ios==0)error stop 36
  ! Unequal runs on different axes, a duplicate and a final singleton.
  do p=1,10
    large(:,p)=[p,11,13]
  enddo
  do p=11,22
    large(:,p)=[10,p,13]
  enddo
  large(:,23)=[1,2,3]
  call build_points(test_map,large(:,:23),ios)
  if(ios/=0.or.allocated(test_map%dense).or.test_map%period/=0)error stop 26
  do p=1,23
    if(any(point_at(test_map,p)/=large(:,p)))error stop 27
  enddo
  call build_points(test_map,large(:,:1),ios)
  if(ios/=0.or..not.allocated(test_map%dense))error stop 28
  if(any(point_at(test_map,1)/=large(:,1)))error stop 29
  allocate(raw(3,n))
  do layout=1,3
    total=0
    do rank=0,8
      allocate(state)
      do p=1,n
        d=p-1
        if(layout==1)d=mod(173*p,n)
        if(layout==3)d=mod(p+1,n)
        raw(:,p)=[mod(d,8),mod(d/8,8),d/64]
      enddo
      call build_points(state%points,raw,ios)
      if(ios/=0)error stop 19
      if(allocated(state%points%dense).neqv.(layout==1))error stop 20
      if(layout==3.and.state%points%period/=0)error stop 21
      if(rank==0)then
        open(newunit=unit,status='scratch',access='stream',form='unformatted')
        open(newunit=other,status='scratch',access='stream',form='unformatted')
        call checkpoint_points(unit,.false.,ios)
        call checkpoint_i2(other,.false.,raw,ios)
        if(ios/=0)error stop 22
        inquire(unit,size=length1)
        inquire(other,size=length2)
        if(length1/=length2)error stop 23
        rewind(unit)
        rewind(other)
        do i=1,int(length1)
          read(unit)byte1
          read(other)byte2
          if(byte1/=byte2)error stop 24
        enddo
        close(unit)
        close(other)
      endif
      lo=[mod(rank,2),mod(rank/2,2),rank/4]*4
      hi=lo+3
      state%fs%mg=grid(lo,hi)
      do k=-1,7
        do jj=-1,7
          do i=-1,7
            state%fe%ex_y(i,jj,k)=i+10*jj+100*k
          enddo
        enddo
      enddo
      state%fe%ey_z=state%fe%ex_y
      state%fe%ez_x=state%fe%ex_y
      state%fe%ex_z=0
      state%fe%ey_x=0
      state%fe%ez_y=0
      expected=0;reference=0;initial=0;count_local=0
      want=0
      samples=0
      do p=1,n
        if(any(point_at(state%points,p)/=raw(:,p)))error stop 25
        call index_local_point(p)
        values(:,p)=[3*p,3*p+1,3*p+2]
        do d=1,3
          do side=0,1
            idx=raw(:,p)
            idx(d)=idx(d)-side
            if(all(idx>=lo).and.all(idx<=hi))then
              reference(d,idx(1),idx(2),idx(3))=reference(d,idx(1),idx(2),idx(3))+.5d0*values(d,p)
              want(p)=1
              if(side==0)samples(p)=1
            endif
          enddo
        enddo
        if(want(p)==1)then
          count_local=count_local+1
          packed(:,count_local)=values(:,p)
          if(samples(p)==1)then
            expected(:,p)=dot_product(raw(:,p),[1,10,100])-[.5d0,5d0,50d0]
            initial(:,count_local)=values(:,p)
          endif
        endif
        if(owns_current_point(p).neqv.(want(p)==1))error stop 1
      enddo
      if(state%nrows/=sum(want))error stop 2
      do mode=1,2
        if(mode==2)state%nrows=-1
        call route(values,values,a,n,0)
        if(any(state%current/=reference))error stop 11
        call sample_local_e(sampled)
        if(any(sampled/=expected))error stop 12
        call route(packed,packed,a,count_local,1)
        if(any(state%current/=reference))error stop 13
        if(any(a(:,:count_local)/=initial(:,:count_local)))error stop 14
        call sample_local_e(sampled(:,:count_local),.true.)
        i=0
        do p=1,n
          if(want(p)==0)cycle
          i=i+1
          if(any(sampled(:,i)/=expected(:,p)))error stop 15
        enddo
        if(sp_eh_current_mask(n,currents)/=0)error stop 3
        if(sp_eh_sample_mask(n,centers)/=0)error stop 4
        if(any(currents/=want).or.any(centers/=samples))error stop 5
      enddo
      total=total+centers
      deallocate(state)
    enddo
    if(any(total/=1))error stop 6
  enddo
  print *, 'Yee masks PASS'
end program
'''
    # Link only the two production C wrappers and the table module. Replace the
    # solver body with a verifier for the Python two-layer fixture.
    abi = points[points.index('module salmonpy_eh_points'):points.index('module salmonpy_point_shards')]
    abi += '''module mock_field
  use iso_c_binding
  use salmonpy_eh_points
  implicit none
contains
''' + section('  integer(c_int) function sp_eh_init(path', '  integer(c_int) function init_field(') + '''
  integer(c_int) function init_field(path,npoints,indices,layers)
    character(c_char),intent(in) :: path(*)
    integer(c_int),value :: npoints
    integer(c_int),optional,intent(in) :: indices(:,:),layers(:,:)
    type(point_table) :: table
    integer :: p,q,expected(3),ios
    init_field=1
    if(npoints/=77952.or.path(1)/='i')return
    if(present(layers))then
      call build_layer_points(table,npoints,layers,ios)
    else
      call build_points(table,indices,ios)
    endif
    if(ios/=0)return
    do p=1,npoints
      q=mod(p-1,38976)
      if(p<=38976)then
        expected=[10+q/(29*64),20+mod(q/64,29),30+mod(q,64)]
      else
        expected=[60+q/(21*64),21+mod(q/64,21),50+mod(q,64)]
      endif
      if(any(point_at(table,p)/=expected))return
    enddo
    init_field=0
  end function
end module
'''
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / 'masks.f90').write_text(program, encoding='utf-8')
        (path / 'abi.f90').write_text(abi, encoding='utf-8')
        subprocess.run(checker + ['--source-root', path], check=True)
        subprocess.run(['gfortran', '-fcheck=all', '-ftrapv', '-c', 'masks.f90'], cwd=path, check=True)
        subprocess.run(['gfortran', '-fPIC', '-fcheck=all', '-c', 'abi.f90'], cwd=path, check=True)
        subprocess.run(checker + ['--object-tree', path], check=True)
        subprocess.run(['gfortran', 'masks.o', '-o', 'masks'], cwd=path, check=True)
        subprocess.run([path / 'masks'], cwd=path, check=True)
        subprocess.run(['gfortran', '-shared', 'abi.o', '-o', 'mock_field.so'], cwd=path, check=True)
        import ctypes
        sys.path.insert(0, str(root))
        sys.modules['mpi4py'] = None
        from salmonpy.coupled import _field_init_arguments
        from salmonpy.layers import _LayerCells
        lib = ctypes.CDLL(str(path / 'mock_field.so'))
        cells = _LayerCells((38976, 77952), ((10, 20, 30), (60, 21, 50)),
                            ((29*64, 64), (21*64, 64)))
        for mapping in (cells, dict(cells)):
            from salmonpy.api import _bind_field_operations
            _bind_field_operations(lib, ('sp_eh_init',))
            _, _, fn, args = _field_init_arguments(lib, mapping, range(1, len(cells)+1))
            if fn(b'inputfile', len(cells), *args):
                raise AssertionError('native grid argument mismatch')
        print('Python to Fortran field map ABI PASS')


if __name__ == '__main__':
    main()

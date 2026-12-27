"""Emit with --emit, audit and build as an MPI shared library, then run
mpirun -np 16 python -m mpi4py tools/check_native_probe_mpi.py LIB NEW_DIRECTORY.
Only synthetic samples. Never open an existing run directory.
"""
import ctypes as c
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def emit():
    folder = ROOT/'runtime/sources/solver/src/maxwell'
    source = (folder/'fdtd_eh.f90').read_text(encoding='utf-8')
    embedded = (folder/'embedded_eh.f90').read_text(encoding='utf-8')
    start = source.index('module salmonpy_point_shards\n')
    print(source[start:source.index('end module salmonpy_point_shards', start)] + 'end module salmonpy_point_shards')
    print("""
module parallelization
 implicit none
 integer::nproc_group_global,nproc_id_global,nproc_size_global
end module
module communication
 use mpi
 implicit none
contains
 subroutine comm_get_max(code,group)
  integer::code,group,err
  call MPI_Allreduce(MPI_IN_PLACE,code,1,MPI_INTEGER,MPI_MAX,group,err)
  if(err/=MPI_SUCCESS)error stop 11
 end subroutine
end module
module probe_test
 use iso_c_binding
 use salmonpy_point_shards
 use parallelization
 use communication
 implicit none
 type(probe_writer),save::writer
 character(1024),save::path
 logical,save::warned
 integer,save::steps,capacity,last_status
 interface
  function reopen(name,mode,fp) bind(c,name='freopen') result(handle)
   import c_char,c_ptr
   character(c_char)::name(*),mode(*)
   type(c_ptr),value::fp
   type(c_ptr)::handle
  end function
 end interface
contains
""")
    start = source.index('  subroutine finish_probe_output(')
    print(source[start:source.index('  end subroutine', start)] + '  end subroutine')
    print("""
 integer(c_int) function output(group,name,n,ids,kind) bind(c)
  integer(c_int),value::group,n,kind
  character(c_char)::name(*)
  integer(c_int),intent(in)::ids(n)
  integer::counts(16),offsets(16),cells(n,3),rank,e,ios,i,t
  real(8),allocatable::ex(:,:,:),ey(:,:,:),ez(:,:,:),hx(:,:,:),hy(:,:,:),hz(:,:,:)
  nproc_group_global=group
  call MPI_Comm_rank(group,rank,e)
  nproc_id_global=rank
  call MPI_Comm_size(group,nproc_size_global,e)
  if(nproc_size_global/=16)error stop 12
  path=' '
  do i=1,len(path)
   if(name(i)==c_null_char)exit
   path(i:i)=name(i)
  enddo
  writer=probe_writer()
  warned=.false.
  capacity=7
  steps=capacity
  if(kind==3.or.(kind==4.and.rank==15))steps=5
  call MPI_Allgather(n,1,MPI_INTEGER,counts,1,MPI_INTEGER,group,e)
  call probe_layout(counts,offsets)
  writer%first=offsets(rank+1)
  call assign_probe_reader(writer,counts(1::probe_group_size),rank,16)
  ios=0
  if(writer%first==0)call open_probe_shard(writer,path,'au',n,ios)
  call comm_get_max(ios,group)
  if(ios==0)then
   if(writer%first/=0)call open_probe_shard(writer,path,'au',n,ios)
   call comm_get_max(ios,group)
  endif
  if(ios/=0)error stop 13
  allocate(ex(n,1,1),ey(n,1,1),ez(n,1,1),hx(n,1,1),hy(n,1,1),hz(n,1,1))
  cells=1
  do i=1,n
   cells(i,1)=n+1-i
  enddo
  do t=2,steps,2
   if(rank==15.and.t==4)then
    if(kind==1)cycle
    if(kind==2)then
     writer%stream=reopen(trim(path)//'.partial'//c_null_char,'rb'//c_null_char,writer%stream)
     if(.not.c_associated(writer%stream))error stop 14
    endif
   endif
   if(warned)cycle
   do i=1,n
    ex(n+1-i,1,1)=ids(i)+t/8d0
   enddo
   ey=-ex
   ez=-0d0
   hx=ex/4
   hy=-hx
   hz=ex*2
   call write_probe_shard(writer,ids,cells,ios,t/16d0,2d0,.5d0,ex,ey,ez,hx,hy,hz)
   if(ios/=0)warned=.true.
  enddo
  output=writer%samples
  if(warned)output=-1
 end function
 integer(c_int) function sp_eh_close() bind(c)
  integer::status
  call finish_probe_output(writer,path,'au',steps,capacity,2,warned,status)
  last_status=status
""")
    print(next(line for line in embedded.splitlines() if 'sp_eh_close=merge(1121' in line))
    print("""
 end function
 integer(c_int) function finish_status() bind(c)
  finish_status=last_status
 end function
end module
""")


if __name__ == '__main__' and sys.argv[1:] == ['--emit']:
    emit()
    sys.exit()

sys.path.insert(0, str(ROOT))
from mpi4py import MPI
import numpy as np
from salmonpy.coupled import NativeEHField
from salmonpy.errors import InputError

comm = MPI.COMM_WORLD


def run(mode, case, expected):
    folder = root / (mode+'-'+case)
    path = folder/'obs_group_0_rt.data'
    partial = path.with_suffix('.data.partial')
    sentinel = b'previous complete output\n'
    if not comm.rank:
        folder.mkdir()
        if case == 'publish':
            path.mkdir()
        elif expected:
            path.write_bytes(sentinel)
    comm.Barrier()
    counts = [0, 2, 1, 0, 6, 3, 2, 9, 1, 0, 1, 5, 2, 1, 3, 4]
    if case == 'complete':
        counts[7] = 16401
    order = np.random.default_rng(101).permutation(sum(counts)).astype(np.intc)+1
    offset = sum(counts[:comm.rank])
    ids = order[offset:offset+counts[comm.rank]]
    kind = {'skip': 1, 'write': 2, 'early': 3, 'inconsistent': 4}.get(case, 0)
    done = lib.output(comm.py2f(), bytes(path), ids.size, ids.ctypes.data, kind)
    steps = 5 if case == 'early' or (case == 'inconsistent' and comm.rank == 15) else 7
    want = steps//2 if ids.size else 0
    if comm.rank == 15 and kind in (1, 2):
        want = 2 if kind == 1 else -1
    assert done == want, (case, comm.rank, done, want)
    comm.Barrier()
    if not comm.rank:
        if case == 'missing':
            partial.rename(folder/'withheld')
        elif case in ('short', 'header', 'hole', 'blank', 'newline'):
            with partial.open('r+b') as stream:
                if case == 'short':
                    stream.truncate(partial.stat().st_size-1)
                elif case == 'header':
                    stream.write(b'!')
                else:
                    stream.seek(-172, 2)
                    stream.write({'hole': b'\0', 'blank': b' '*171, 'newline': b' '*172}[case])
    comm.Barrier()
    events = []
    f = object.__new__(NativeEHField)
    f.context = SimpleNamespace(solver_comm=comm)
    f._execution_mode = mode
    f.initialized = True
    f.closed = f.failed = False
    f.capacity = 7
    f.step_index = steps
    f._manifest = {}
    f._write_manifest = lambda: events.append(f._manifest.copy())
    f.native = SimpleNamespace(close=lambda: events.append('released'))
    f.lib = lib
    f._call = lambda fn: fn()
    try:
        f.close()
    except InputError as exc:
        assert expected and 'incomplete grouped observation' in str(exc)
    f.close()
    status = lib.finish_status()
    assert comm.allgather(status) == [expected]*16, (case, status)
    assert f.closed and f.failed == bool(expected) and len(events) == 2 and events[0] == 'released'
    assert events[1]['status'] == ('failed' if expected else 'stopped' if steps < 7 else 'completed')
    if not comm.rank:
        if case == 'publish':
            assert path.is_dir() and partial.is_file()
        elif expected:
            assert path.read_bytes() == sentinel
        elif case == 'early':
            assert not path.exists() and partial.is_file()
        else:
            assert not partial.exists()
            header = b'# probe time Ex Ey Ez Hx Hy Hz unit_system=au\n'
            data = path.read_bytes()
            assert data.startswith(header) and len(data) == len(header)+172*3*len(order)
            rows = np.loadtxt(path)
            t = np.repeat([2, 4, 6], len(order))
            p = np.tile(order, 3)
            x = p+t/8
            values = np.column_stack((p, t/16, 2*x, -2*x, np.full(len(x), -0.), x/8, -x/8, x))
            assert rows.shape == values.shape and rows.tobytes() == values.tobytes()
            if mode == 'performance':
                assert data == (root/'checked-complete'/path.name).read_bytes()
        print('PASS', mode, case, status, events[1]['status'], flush=True)


if __name__ == '__main__':
    if not __debug__ or comm.size != 16 or len(sys.argv) != 3:
        raise RuntimeError('requires 16 ranks, assertions, LIB and NEW_DIRECTORY')
    lib = c.CDLL(sys.argv[1])
    lib.output.argtypes = [c.c_int, c.c_char_p, c.c_int, c.c_void_p, c.c_int]
    lib.output.restype = c.c_int
    root = Path(sys.argv[2]).resolve()
    if not comm.rank:
        root.mkdir()
    comm.Barrier()
    for mode in ('checked', 'performance'):
        for case, code in [('complete', 0), ('skip', 3), ('write', 4), ('missing', 5),
                           ('short', 6), ('header', 7), ('hole', 8), ('blank', 8),
                           ('newline', 8), ('publish', 10), ('early', 0), ('inconsistent', 11)]:
            run(mode, case, code)

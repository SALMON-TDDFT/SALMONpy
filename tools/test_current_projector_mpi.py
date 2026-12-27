"""Two-rank synthetic check of the solver's post-reduction current projection."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'runtime/sources/solver/src'
SHIM = """module sym_sub
 implicit none
 real(8):: Amat(3,3),Ainv(3,3)
 real(8),allocatable:: SymMatA(:,:,:),SymMatB(:,:,:)
 logical:: use_symmetry=.true.
real(8)::current_projector(3,3)
contains
@builder@
end module
"""
PROBE = """program probe
 use mpi
 use sym_sub
 use sym_vector_sub
 use ieee_arithmetic
 implicit none
 type history
   real(8)::curr(3,1)
 end type
 type context
   type(history)::rt
 end type
 type(context)::ctx
 type(history)::rt
 integer :: ierr,rank,n,i,k,ispin,im,itt,nspin
 real(8)::curr(3,2,1)=0d0,current(3),curr_in(3,2)
 real(8) :: local(3),raw(3),unit(3,3),v(3)
 call MPI_Init(ierr)
 call MPI_Comm_size(MPI_COMM_WORLD,n,ierr)
 call MPI_Comm_rank(MPI_COMM_WORLD,rank,ierr)
 if(n/=2) call MPI_Abort(MPI_COMM_WORLD,1,ierr)
 unit=0
 do i=1,3
    unit(i,i)=1
 enddo
 Amat=10.26d0*unit; Ainv=unit/10.26d0
 local=[0.1d0,0.3333333333333333d0,1d-28]*(rank+1)
 call MPI_Allreduce(local,raw,3,MPI_DOUBLE_PRECISION,MPI_SUM,MPI_COMM_WORLD,ierr)
 allocate(SymMatA(3,4,32))
 open(10,file='sym.dat',status='old')
 do k=1,32
    do i=1,3
       read(10,*) SymMatA(i,:,k)
    enddo
 enddo
 close(10)
 call build_current_projector()
 call check([0d0,0d0,raw(3)])
 SymMatA(1,1,3)=SymMatA(1,1,3)+1d-12
 call build_current_projector()
 call check([0d0,0d0,raw(3)])
 do nspin=1,2
   im=1;itt=1
   do ispin=1,nspin
     curr(:,ispin,im)=raw
     @project@
   enddo
   curr_in=curr(:,:,im)
   if(nspin==1)then
     @single@
   else
     @double@
   endif
   ctx%rt=rt
   @return_j@
   if(any(rt%curr(:,itt)/=[0d0,0d0,nspin*raw(3)])) call MPI_Abort(MPI_COMM_WORLD,5,ierr)
   if(any(current/=-rt%curr(:,itt))) call MPI_Abort(MPI_COMM_WORLD,6,ierr)
 enddo
 deallocate(SymMatA)
 allocate(SymMatA(3,4,2))
 SymMatA=0;SymMatA(:,1:3,1)=unit;SymMatA(:,1:3,2)=unit
 SymMatA(:,4,2)=0.5d0
 call build_current_projector()
 call check(raw)
 SymMatA(:,1:3,2)=-unit
 call build_current_projector()
 call check([0d0,0d0,0d0])
 use_symmetry=.false.
 call check(raw)
 use_symmetry=.true.
 SymMatA(:,1:3,2)=unit(:,[2,1,3])
 call build_current_projector()
 call check([(raw(1)+raw(2))/2,(raw(1)+raw(2))/2,raw(3)])
 ! Skew basis: swapping the two fractional axes reflects Cartesian y.
 Amat=reshape([1,1,0,1,-1,0,0,0,2],[3,3]);Ainv=Amat/2;Ainv(3,3)=0.5d0
 call build_current_projector()
 call check([raw(1),0d0,raw(3)])
 v=raw;v(1)=ieee_value(0d0,ieee_quiet_nan)
 call sym_vector_xyz(v)
 if(ieee_is_finite(v(1))) call MPI_Abort(MPI_COMM_WORLD,3,ierr)
 v=raw;v(1)=ieee_value(0d0,ieee_positive_inf)
 call sym_vector_xyz(v)
 if(ieee_is_finite(v(1))) call MPI_Abort(MPI_COMM_WORLD,4,ierr)
 if(rank==0) print *, 'PASS 2 ranks, Si32, translations, inversion, disabled, diagonal axis, skew, NaN/Inf'
 call MPI_Finalize(ierr)
contains
 subroutine check(expected)
 real(8),intent(in)::expected(3)
 integer::step
 v=raw
 do step=1,2
   call sym_vector_xyz(v)
   if(any(v/=expected)) call MPI_Abort(MPI_COMM_WORLD,2,ierr)
 enddo
 end subroutine
end program
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('si32', type=Path, help='Si8 z-preserving sym.dat, 32 operations')
    p.add_argument('--checker', type=Path, default=ROOT/'tools/check_forbidden_eigensolvers.py')
    args = p.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(ROOT):
        raise ValueError('Use a new external output directory')
    out.mkdir()
    src = out/'src'
    src.mkdir()
    (out/'sym.dat').write_bytes(args.si32.read_bytes())
    symmetry = (SRC/'symmetry/symmetry.f90').read_text(encoding='utf-8')
    builder = symmetry[symmetry.index('  subroutine build_current_projector()'):
                       symmetry.index('  subroutine symmetry_validate_field')]
    builder = builder.replace('use ieee_finite_check, only: ieee_is_finite => is_finite',
                              'use ieee_arithmetic, only: ieee_is_finite')
    (src/'shim.f90').write_text(SHIM.replace('@builder@', builder), encoding='utf-8')
    (src/'symmetry_vector.f90').write_bytes((SRC/'symmetry/symmetry_vector.f90').read_bytes())
    # Compile the production statements against synthetic post-reduction data.
    probe = PROBE
    for token, path, prefix in [
        ('project', SRC/'common/density_matrix.f90', 'call sym_vector_xyz('),
        ('single', SRC/'rt/em_field.f90', 'rt%curr(1:3,itt) = curr_in(1:3,1)'),
        ('double', SRC/'rt/em_field.f90', 'rt%curr(1:3,itt) = curr_in(1:3,1) +'),
        ('return_j', ROOT/'salmonpy/native_adapters/tddft_context.f90', 'current=-ctx%rt%curr(:,itt)'),
    ]:
        lines = path.read_text(encoding='utf-8').splitlines()
        statement, = [line.strip() for line in lines if
                      (line.strip() == prefix if token == 'single' else line.strip().startswith(prefix))]
        probe = probe.replace('@'+token+'@', statement)
    (src/'probe.f90').write_text(probe, encoding='utf-8')

    def run(*cmd):
        subprocess.run(cmd, cwd=out, check=True, timeout=60)

    checker = args.checker.resolve()
    run(sys.executable, checker, '--source-root', src)
    run('mpifort', '-O2', '-fcheck=all', '-c', 'src/shim.f90', 'src/symmetry_vector.f90', 'src/probe.f90')
    run(sys.executable, checker, '--object-tree', out)
    run('mpifort', 'shim.o', 'symmetry_vector.o', 'probe.o', '-o', 'probe')
    exe = out/'probe'
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    (out/'probe.sha256').write_text(digest+'  probe\n', encoding='utf-8')
    run('shasum', '-a', '256', '-c', 'probe.sha256')
    run('mpiexec', '-np', '2', './probe')


if __name__ == '__main__':
    main()

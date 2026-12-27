"""Emit the synthetic full-loop MPI harness into a fresh audit directory.

Copy packed_action_{tree,mask}_prototype.f90 there too. Audit the solver
and generated sources before compiling. Use mpifort -cpp -DUSE_MPI -O3 -c
on the two modules then the generated source, audit objects before linking.
Run 16 ranks without arguments for correctness or pass 1, 2 or 3 for
rotated timed sweeps. Each seconds record gives active rows, layout,
checked flag, trial, path (0 original, 1 auto, 2 forced dense), maximum
rank seconds and differing output count. The identity metric is a stub.
"""
from pathlib import Path
import sys


def generate():
    tools = Path(__file__).resolve().parent
    src = (tools.parent / 'runtime/sources/solver/src/xc/exx_orbitals.f90').read_text(encoding='utf-8')
    transport = (tools / 'packed_action_mpi_bench.f90').read_text(encoding='utf-8')
    layout = src[src.index('  subroutine orbital_layout('):src.index('  subroutine orbital_overlap(')]
    packed = src[src.index('  subroutine packed_ace_apply('):src.index('  pure logical function finite_real_1d')]
    finite = src[src.index('  pure logical function finite_real_1d'):src.rindex('end module')]
    ref = packed.replace('subroutine packed_ace_apply(', 'subroutine reference_apply(')
    template = (tools / 'packed_loop_mpi.f90.in').read_text(encoding='utf-8')
    driver, setup, delivery = template.split('! INSERT BLOCK')
    for marker, block in (
        ('    complex(8),allocatable :: panel(:,:),',
         '    complex(8),allocatable,target :: panel(:,:)\n    complex(8),allocatable :: '),
        ('    integer :: batch,width,', '    complex(8),pointer :: flat(:)\n'
         '    complex(8),allocatable :: tail(:)\n    integer :: used,batch,width,'),
        ('    ! A panel never crosses', setup+'    ! A panel never crosses'),
        ('          if(np==2)then', delivery+'          if(np==2)then'),
    ):
        if packed.count(marker) != 1:
            raise ValueError(marker)
        packed = packed.replace(marker, block)
    if driver.count('! INSERT ROUTINES') != 1:
        raise ValueError('missing or ambiguous routine insertion point')
    return transport[:transport.index('program bench')] + driver.replace(
        '! INSERT ROUTINES', layout + ref + packed + finite)


if __name__ == '__main__':
    with Path(sys.argv[1]).open('x', encoding='utf-8') as stream:
        stream.write(generate())

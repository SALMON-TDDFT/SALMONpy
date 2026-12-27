"""Three dispersive materials. Run serial Python; runner launches MPI explicitly."""
import argparse
import numpy as np
from salmonpy.fdtd import FDTDMPI,SalmonExecutable
from salmonpy.examples._inputs import example_args,fdtd_model
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('build_record');p.add_argument('directory')
p.add_argument('--grid',type=int,nargs=3);p.add_argument('--threads',type=int)
a,cfg=example_args(p,'fdtd_mpi_layers');calculation=fdtd_model(cfg['calculation'])
mpi=FDTDMPI(tuple(a.grid))
print('MPI ranks:',mpi.ranks,'OpenMP threads/rank:',a.threads)
print('Synthetic connection example; physical convergence not established.')
result=SalmonExecutable.from_mpi_build(a.build_record).run(calculation,a.directory,mpi=mpi,threads=a.threads)
print(result.directory)

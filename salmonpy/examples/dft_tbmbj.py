"""Prepare periodic Si states with built-in TB-mBJ (no Libxc requirement).

python -m salmonpy.examples.dft_tbmbj RUNTIME SI_RPS NEW_GS [--cval 1.2]
An explicit GS calculation; use a compute node. Values are starter settings,
not converged optical properties. Energy/forces are diagnostic, not ASE fitting.
"""
import argparse
import numpy as np
from salmonpy.dft import DFT,Pseudopotential,SCFSettings
from salmonpy.runtime import load_runtime
from salmonpy.examples._inputs import example_args

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('runtime');p.add_argument('pseudo');p.add_argument('directory')
p.add_argument('--cval',type=float,default=None,help='fixed c; omitted means native automatic c')
p.add_argument('--threads',type=int,default=None)
a,cfg=example_args(p,'dft_tbmbj')
model=DFT(**cfg['model'],pseudopotentials=[Pseudopotential.from_file(a.pseudo,**cfg['pseudo'])],cval=a.cval)
engine=load_runtime(a.runtime,required=['dft'])
result=model.run(engine,a.directory,
    scf=SCFSettings(**cfg['scf']),threads=a.threads)
print(result.directory)
print('SCF converged:',result.converged,'iterations:',result.iterations)
# result.tddft_initial_state(executable=engine) retains the same cval in RT input.

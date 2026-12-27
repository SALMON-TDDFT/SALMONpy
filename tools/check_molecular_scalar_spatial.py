"""Synthetic isolated SCF, max rank wall time and single-rank density reference.

Arguments: build.json XC fresh_directory grid_size [orbital_ranks_or_0_for_auto] [states] [workspace_bytes].
Run one rank first in each directory to write the independent layout reference.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import json
import numpy as np
from mpi4py import MPI
from check_molecular_soc_scf import pseudo
from salmonpy.dft import DFT, SCFSettings
from salmonpy.native_gs import NativeGSBackend

comm = MPI.COMM_WORLD
build, xc, root = sys.argv[1:4]
root = Path(root)
n = int(sys.argv[4])
orb = int(sys.argv[5]) if len(sys.argv)>5 else 1
states = int(sys.argv[6]) if len(sys.argv)>6 else 4
budget = int(sys.argv[7]) if len(sys.argv)>7 else None
if not 0 <= orb <= states or (orb and comm.size % orb) or comm.size > 16:
    raise ValueError("invalid synthetic decomposition")
layout = {1:(1,1,1), 2:(2,1,1), 4:(2,2,1), 8:(2,2,2), 16:(4,2,2)}[comm.size // orb] if orb else None
model = DFT.molecule([2,2], [[-1.,0,0],[1.,0,0]], [10]*3, [pseudo(False)],
                     electrons=4, states=states, grid=[n]*3, xc=xc)

context = SimpleNamespace(solver_comm=comm,closed=False,_dependents=0,group=SimpleNamespace(role='material'))
backend = NativeGSBackend.for_molecule(build, root, context, model,
    decomposition=(1,orb,*layout) if orb else None, workspace_bytes_per_rank=budget)
_, orb, *layout = backend.decomposition
settings = SCFSettings(max_iterations=160,tolerance=1e-6,mixing_method='simple',
                       initial_wavefunction='gauss',random_seed=42)
with backend.open(context) as session:
    comm.Barrier()
    start = MPI.Wtime()
    with session.run(model,scf=settings,save_restart=False) as state:
        elapsed = comm.allreduce(MPI.Wtime()-start,op=MPI.MAX)
        info = state.info
        assert info.converged and np.isfinite(info.energy_hartree)
        assert len(set(comm.allgather((info.energy_hartree,info.iterations)))) == 1
        block = state.array('density')
        pieces = comm.gather((block.lower_indices,block.values),root=0)
        if comm.rank == 0:
            origin = np.min([lo for lo,_ in pieces],axis=0)
            density = np.full((n,n,n),np.nan)
            copies = {}
            for lo,x in pieces:
                key = tuple(lo)
                if key in copies:
                    copies[key] += 1
                    np.testing.assert_array_equal(density[tuple(slice(i,i+d) for i,d in zip(lo-origin,x.shape))],x)
                    continue
                copies[key] = 1
                region = tuple(slice(i,i+d) for i,d in zip(lo-origin,x.shape))
                assert np.isnan(density[region]).all()
                density[region] = x
            assert len(copies) == comm.size // orb and set(copies.values()) == {orb}
            np.testing.assert_allclose(density.sum()*(10/n)**3,4.,rtol=0,atol=1e-10)
            ref = root / f'{xc}-{n}-{states}.npz'
            if comm.size == 1 and not ref.exists():
                with ref.open('xb') as f:
                    np.savez(f,density=density,energy=info.energy_hartree)
            with np.load(ref) as data:
                de = float(abs(info.energy_hartree-data['energy']))
                drho = float(abs(density-data['density']).max())
            print('RESULT', json.dumps(dict(xc=xc,n=n,states=states,budget=budget,ranks=comm.size,orb=orb,space=layout,seconds=elapsed,
                  iterations=info.iterations,residual=info.residual,energy=info.energy_hartree,
                  delta_energy=de,delta_density=drho)),flush=True)
            assert de < 1e-8 and drho < 1e-8

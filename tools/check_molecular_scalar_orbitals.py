"""Compare a synthetic scalar molecular SCF against an independent one-rank run."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from mpi4py import MPI
from check_molecular_soc_scf import pseudo
from salmonpy.dft import DFT, SCFSettings
from salmonpy.native_gs import NativeGSBackend

comm = MPI.COMM_WORLD
build, xc, root = sys.argv[1:4]
bands = int(sys.argv[4]) if len(sys.argv)>4 else 4
root = Path(root)
model = DFT.molecule([2,2], [[-1.,0,0],[1.,0,0]], [10]*3, [pseudo(False)],
                     electrons=4, states=bands, grid=[12]*3, xc=xc)
backend = NativeGSBackend(build, root, decomposition=(1,comm.size,1,1,1))
context = SimpleNamespace(solver_comm=comm,closed=False,_dependents=0,group=SimpleNamespace(role='material'))
settings = SCFSettings(max_iterations=150,tolerance=1e-6,mixing_method='simple',
                       initial_wavefunction='gauss',random_seed=42)
with backend.open(context) as session:
    with session.run(model,scf=settings,save_restart=False) as state:
        info = state.info
        print(comm.rank, info, flush=True)
        density = state.array('density').values
        np.testing.assert_allclose(density.sum()*(10/12)**3,4.,rtol=0,atol=1e-10)
        assert info.converged and np.isfinite(info.energy_hartree)
        ref = root / (xc + str(bands) + '.npz')
        if comm.size == 1:
            with ref.open('xb') as f:
                np.savez(f,density=density,energy=info.energy_hartree)
        else:
            with np.load(ref) as data:
                print('errors',abs(data['energy']-info.energy_hartree),abs(data['density']-density).max(),flush=True)
                np.testing.assert_allclose(info.energy_hartree,data['energy'],rtol=0,atol=1e-8)
                np.testing.assert_allclose(density,data['density'],rtol=0,atol=1e-8)

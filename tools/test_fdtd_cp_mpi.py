"""Spatial-MPI check of the critical-point (CP) FDTD block; launch explicitly with mpiexec.

mpiexec -n 2 python tools/test_fdtd_cp_mpi.py NEW_DIRECTORY --grid 2 1 1 --retile-grid 1 2 1
Runs salmonpy.tests.test_fdtd_cp.slab(cp_material()) on the given Cartesian grid. With
--retile-grid, the state is saved at the midpoint and resumed on the other grid, so the
CP polarization/current states pass through the Fortran retile path. Rank0 writes
fields.npz (full E/H split fields after the last step). No downloads.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from mpi4py import MPI

from salmonpy.fdtd import MPIFDTDState
from salmonpy.tests.test_fdtd_cp import STEPS, cp_material, slab


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--grid', type=int, nargs=3, required=True)
    parser.add_argument('--retile-grid', type=int, nargs=3)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    error = None
    if comm.rank == 0:
        try:
            args.directory.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            error = str(exc)
    error = comm.bcast(error, root=0)
    if error:
        raise RuntimeError(error)
    calculation = slab(cp_material())
    state = calculation.new_state(comm=comm, grid=tuple(args.grid))
    retiled = False
    if args.retile_grid is not None:
        with state:
            while state.step_number < STEPS // 2:
                state.step()
            state.save_checkpoint(args.directory / 'half')
        state = MPIFDTDState.from_checkpoint(args.directory / 'half', comm=comm, grid=tuple(args.retile_grid))
        retiled = bool(getattr(state, 'restart', {}).get('repartitioned', False))
    with state:
        while state.step_number < STEPS:
            state.step()
        fields = state.gather_fields()
        if comm.rank == 0:
            np.savez(args.directory / 'fields.npz', fields=fields, retiled=np.array(retiled),
                     material_history=state.material_history, balance_history=state.balance_history,
                     source_history=state.source_history)
    assert comm.allreduce(1) == comm.size


if __name__ == '__main__':
    main()

"""Synthetic only. Run with mpiexec -n 4 python -m salmonpy.tests.mpi_gs_restore_review."""
from types import SimpleNamespace
from mpi4py import MPI
from salmonpy.examples.gs_restore_review import review_restore

comm = MPI.COMM_WORLD
if comm.size != 4:
    raise SystemExit('Use four ranks')
reference = dict(energy_hartree=-31.771116671050443, residual=1e-9, tolerance=1e-8,
                 iterations=45, converged=True, atoms=8, bands=16)


class State:
    @property
    def info(self):
        comm.allgather(False)  # Mirror the collective inside NativeGSState.info.
        value = -31.771116671050436 if comm.rank == 2 else reference['energy_hartree']
        return SimpleNamespace(**dict(reference, energy_hartree=value))

    @property
    def scf_status(self):
        if case == 'local error' and comm.rank == 2:
            raise ValueError('local status')
        return dict(executed_iterations=0)


for case in ('roundoff', 'strict', 'local error', 'different limits'):
    strict = case == 'strict' or (case == 'different limits' and comm.rank == 1)
    report = review_restore(comm, State(), reference, energy_atol_ha=0 if strict else 1e-12,
                            residual_atol=1e-14)
    reports = comm.allgather(report)
    if not all(item == report for item in reports) or report['ok'] != (case == 'roundoff'):
        raise AssertionError(case)
if comm.rank == 0:
    print('PASS: four collective restore cases')

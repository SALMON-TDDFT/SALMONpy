"""Run with mpiexec -n 2 python -m mpi4py tools/test_coordinate_vacuum_mpi.py."""
from pathlib import Path
import sys
import hashlib
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mpi4py import MPI
import numpy as np

from demo_local_molecular_feedback import advance
from salmonpy.fdtd import Boundaries, CurrentSource, FDTD, MPIFDTDState
from salmonpy.geometry import Geometry, Grid
from salmonpy.ld import LorentzDrude, TensorLorentzDrude


def check(metal):
    comm = MPI.COMM_WORLD
    digest = hashlib.sha256()
    axes = [np.linspace(-128, 128, 33).tolist(), [-16, -8, 0, 8, 16], [-12, 0, 12]]
    grid = Grid.from_local_plan(dict(schema="salmonpy.local-grid-plan/1", coordinates=axes))
    ids = np.zeros((3, 2, 4, 32), dtype=np.int64)
    materials = ()
    if metal:
        ids[:, :, :, 8:10] = 1  # the other rank has only vacuum
        materials = (LorentzDrude(plasma_frequency=.4, strength=[.8], resonance=[.6], damping=[.1]),)
        if metal in ('diagonal', 'coupled'):
            xy = .1 if metal == 'coupled' else 0.
            materials = (TensorLorentzDrude(
                plasma_frequency=.4, resonance=[.6], damping=[.1],
                strength=[[[.8, xy, 0], [xy, .9, 0], [0, 0, .7]]],
                epsilon_infinity=np.diag([1.4, 1.5, 1.3])),)
    profile = np.zeros_like(ids, dtype=float)
    profile[1, :, :, 11] = 1.
    samples = np.array([0., 1.e-190, .001, -.002, 0., .001, 0.])
    model = FDTD(Geometry(grid), materials, .005, len(samples),
                 source=CurrentSource(profile, samples), material_ids=ids,
                 boundaries=Boundaries(('pml', 'pml') + ('periodic',)*4),
                 pml_thickness=((32, 32), (0, 0), (0, 0)))
    def create():
        return MPIFDTDState(model, comm=comm, grid=(comm.size, 1, 1))
    with create() as fast, create() as ref:
        current = np.zeros_like(fast._local.calculation.source.profile)
        if comm.rank == 0:
            current.flat[-1] = np.nan
        try:
            advance(fast, current, execution_mode='performance')
        except ValueError:
            assert fast.step_number == 0
        else:
            raise AssertionError('invalid current accepted')
        for i in range(len(samples)-1):
            current.fill(0.)
            if i >= 2:
                current[0, 1, 2, 2] = (i-3)*1.e-7
            advance(fast, current, execution_mode='performance')
            advance(ref, current, execution_mode='checked')
            for a, b in zip(fast._local._buffers, ref._local._buffers):
                digest.update(a.tobytes())
                assert a.tobytes() == b.tobytes(), (metal, i, comm.rank)
        # Publish the fast path's internal fields through the same collective sample API.
        points = np.array([[0., 0., 0.], [-60., 0., 0.]]) if comm.rank == 0 else None
        a, b = fast.sample_fields(points), ref.sample_fields(points)
        if comm.rank == 0:
            for key in ('E', 'H'):
                assert a[key].tobytes() == b[key].tobytes()
        print(metal, comm.rank, digest.hexdigest(), flush=True)
        if metal != "coupled":
            assert fast.communication['halo_calls'] < ref.communication['halo_calls']
            with TemporaryDirectory() as scratch:
                dest = Path(comm.bcast(scratch if comm.rank == 0 else None, root=0)) / 'state'
                fast.save_checkpoint(dest)
                with MPIFDTDState.from_checkpoint(dest, comm=comm) as resumed:
                    for state in (fast, resumed):
                        advance(state, current, execution_mode='performance')
                    for a, b in zip(fast._local._buffers, resumed._local._buffers):
                        assert a.tobytes() == b.tobytes()
                    a, b = fast.sample_fields(points), resumed.sample_fields(points)
                    if comm.rank == 0:
                        for key in ('E', 'H'):
                            assert a[key].tobytes() == b[key].tobytes()
                comm.Barrier()


if __name__ == '__main__':
    for medium in (False, True, 'diagonal', 'coupled'):
        check(medium)
    if MPI.COMM_WORLD.rank == 0:
        print('vacuum, isotropic, diagonal and coupled LD passed')

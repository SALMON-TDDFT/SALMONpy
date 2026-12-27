"""mpirun -np 16 python -B -m mpi4py tools/check_field_history_transfer_mpi.py

Exercise only packed index routing and coordinate observation accumulation.
Requires an audited native history adder. All synthetic fixtures are retained.
"""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from zipfile import ZipFile

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy import _coupled_checkpoint as cp
from salmonpy._checkpoint_inventory import write_rank_record
from salmonpy._point_timing import _GridMap
from salmonpy.config import _configure_cli_streams
from salmonpy.coordinate_coupling import CoordinateEHField, _distributed_tile_history

NT = 5
NX = 69
X = np.array([0, 1, 2, 3, 4, 8, 9, 10, 18, 19, 24, 30, 68])
XYZ = np.column_stack((X, np.full_like(X, 2), np.full_like(X, 2)))
GRID = _GridMap(XYZ)
NAMES = ('J', 'response_A', 'field_A', 'field_E', 'initial_E', 'J_preceding')


def ports(i, n):
    lo, hi = NX*i//n, NX*(i+1)//n
    return np.flatnonzero((X >= lo-1) & (X <= hi))


def vector(rows, k):
    values = (np.arange(len(X)*3, dtype=float).reshape(-1, 3) + 100*k) / 7
    values[0, 0] = -0.0
    values[-1, 2] = np.nextafter(1.0, 2.0)
    return values[rows]


def observations(i):
    h = (np.arange((NT+1)*33, dtype=float).reshape(-1, 33) + 101*i) / 7
    h[:, 0] = np.arange(NT+1)/8
    # Cancellation across two-, three- and four-donor grouping boundaries.
    # Pre-summing the negative term and unit before the positive term loses 1.
    for boundary in (2, 3, 4):
        h[:, boundary] = {0: 2.**54, boundary: -2.**54, boundary+1: 1.}.get(i, 0.)
    h[:, 1] = (2.**54, -2.**54, 1.)[i] if i < 3 else 0.
    h[:, 8] = -i
    return h, h[1:, 1:3].copy()


def save(root, i, n, coordinate, fault):
    rows = ports(i, n)
    if i == n-1 and fault == 'coverage':
        rows = rows[:-1]
    if i == 0 and fault == 'duplicate':
        rows = np.append(rows, rows[0])
    if i == n-1 and fault == 'missing':
        return
    fields = {key: vector(rows, k).tolist() for k, key in enumerate(NAMES)}
    if fault == 'shared' and i == 1:
        assert rows[0] in ports(0, n)
        fields['field_A'][0][1] += 1
    history = dict(step=NT, field_owner=True, current_rows=rows.tolist(),
                   J_accepted=fields['J'], initial_E=fields.pop('initial_E'),
                   J_preceding=fields.pop('J_preceding'))
    record = dict(step=NT, field_history_shard=1, states={}, coupling_rows=rows.tolist(),
                  field_port_rows=rows.tolist(), scheduler_history=history, **fields)
    write_rank_record(root, i, json.dumps(record).encode('utf-8'))
    if not coordinate:
        return
    write_tile(root/f'field-{i}.bin', i, n, rows, fields, NT, 'performance', fault)


def write_tile(path, i, n, rows, fields, nt, mode, fault='ok', *, prefix=None):
    lo = NX*i//n
    tile = dict(grid=[n, 1, 1], offset=[lo, 0, 0], core=[NX*(i+1)//n-lo, 5, 5],
                global_counts=[NX, 5, 5])
    data, work = observations(i)
    data, work = data[:nt+1], work[:nt]
    if prefix is not None:
        # The first tile carries the already reduced sum. Replicate maxima
        # and time stamps, which do not accumulate across tiles.
        old, old_work = prefix
        data[:len(old)] = old if not i else 0.
        work[:len(old_work)] = old_work if not i else 0.
        for col in (0, 8, 9, 25, 32):
            data[:len(old), col] = old[:, col]
    if i == n-1:
        if fault == 'time':
            data[2, 0] += 1
        if fault == 'nan':
            data[1, 3] = np.nan
        if fault == 'tile':
            tile['offset'][0] += 1
        if fault == 'ports':
            fields['field_E'][0][0] += 1
    info = dict(grid=tile['grid'], offset=tile['offset'], core=tile['core'],
                execution_mode=mode, input_fingerprint='synthetic',
                grid_identity={'count': len(X), 'xyz_i32le_sha256': GRID.sha256},
                port_rows=rows.tolist(), port_indices=(XYZ[rows]+2-[lo, 0, 0]).tolist(),
                A=fields['field_A'], E=fields['field_E'], local_A=fields['field_A'],
                local_E=fields['field_E'], work_history=work.tolist())
    buf = io.BytesIO()
    np.savez(buf, history=data[:, :10], material_history=data[:, 10:21],
             source_history=data[:, 21:26], balance_history=data[:, 26:])
    with ZipFile(path, 'x') as archive:
        archive.writestr('state.bin', b'no physical state')
        archive.writestr('input.json', '{}')
        archive.writestr('coupling.json', json.dumps(info))
        archive.writestr('checkpoint.json', json.dumps(dict(step_number=nt, mpi_tile=tile)))
        archive.writestr('observations.npz', buf.getvalue())


def bits(actual, expected):
    a = np.asarray(actual, dtype=np.float64)
    assert a.size == expected.size and a.tobytes() == expected.tobytes()


def transfer(comm, root, old, coordinate):
    rows = ports(comm.rank, comm.size)
    field = NS(_port_peers=(), current_rows=rows)
    checks, reads = {}, []

    def read(folder, donor):
        reads.append(donor)
        return cp._read_packed_index(folder, donor)

    result, assembled = cp._read_field_history(
        root, range(old), comm, field, rows, len(X), coordinate, NT,
        read_record=read, port_checks=checks)
    assert assembled and result['coupling_rows'] == result['field_port_rows'] == rows.tolist()
    hist = result['scheduler_history']
    assert hist['current_rows'] == rows.tolist() and hist['step'] == NT
    for k, key in enumerate(NAMES):
        bits((result if k < 4 else hist)[key], vector(rows, k))
    bits(hist['J_accepted'], vector(rows, 0))
    if coordinate:
        assert list(checks) == reads
        owner = object.__new__(CoordinateEHField)
        owner._comm, owner._tiled, owner._grid_map = comm, True, GRID
        owner._fdtd = NS(_local=NS(energy_balance_applicable=True))
        owner.calculation = NS(_coordinate_fingerprint=lambda: 'synthetic',
                               geometry=NS(grid=NS(counts=(NX, 5, 5))))
        owner.execution_mode = 'performance'
        names = [f'field-{i}.bin' for i in range(old)]
        grid, total, work = _distributed_tile_history(owner, root, names, NT, checks)
        assert grid == (old, 1, 1)
        ref, expected_work = observations(0)
        for i in range(1, old):
            h, w = observations(i)
            for j in range(1, 33):
                if j in (8, 9, 25, 32):
                    ref[:, j] = np.maximum(ref[:, j], h[:, j])
                else:
                    ref[:, j] += h[:, j]
            expected_work += w
        assert np.all(ref[:, 1:min(5, old-1)] == 1.)  # Only complete cancellation triples.
        bits(total, ref)
        bits(work, expected_work)
    return reads, rows.tolist()


REASONS = {
    'coverage': 'incomplete field history coverage',
    'duplicate': 'invalid field history shard',
    'shared': 'conflicting shared field history',
    'missing': 'invalid checkpoint rank range',
    'tile': 'coordinate donor ownership differs',
    'ports': 'coordinate donor A/E differs',
    'time': 'coordinate-grid update failed',
    'nan': 'invalid FDTD observation dimensions/values',
}


def main():
    _configure_cli_streams()
    world = MPI.COMM_WORLD
    if world.size != 16 or not __debug__:
        raise RuntimeError('requires 16 ranks with assertions')
    base = Path(world.bcast(tempfile.mkdtemp(dir='/tmp', prefix='history16-') if not world.rank else None))
    if not world.rank:
        print(base, flush=True)
    for old, new in ((16, 7), (7, 16), (16, 16)):
        # Reverse world ownership even when the number of field ranks is unchanged.
        comm = world.Split(0 if world.rank < new else MPI.UNDEFINED, -world.rank)
        for coordinate in (False, True):
            faults = ['ok', 'coverage', 'duplicate', 'shared', 'missing']
            if coordinate:
                faults += ['tile', 'ports', 'time', 'nan']
            for fault in faults:
                root = base/f'{old}-{new}-{coordinate}-{fault}'
                if not world.rank:
                    root.mkdir()
                world.Barrier()
                if world.rank < old:
                    save(root, world.rank, old, coordinate, fault)
                world.Barrier()
                error = None
                rows = reads = []
                if comm:
                    try:
                        reads, rows = transfer(comm, root, old, coordinate)
                    except (ValueError, OSError, RuntimeError, cp.InputError) as exc:
                        error = str(exc) or type(exc).__name__
                failure = None
                try:
                    cp._agree_checkpoint(world, world, error)
                except ValueError as exc:
                    failure = str(exc)
                reports = world.allgather((error, reads, rows))
                errors = [r[0] for r in reports[:new]]
                assert len(set(errors)) == 1 and bool(errors[0]) == (fault != 'ok'), errors
                assert len(set(world.allgather(failure))) == 1
                assert bool(failure) == bool(error or errors[0])
                if failure:
                    assert REASONS[fault] in errors[0] and errors[0] in failure, failure
                else:
                    assert sorted(i for _, ids, _ in reports for i in ids) == list(range(old))
                    owners = [r[2] for r in reports[:new]]
                    assert [] in owners and len(set(map(len, owners))) >= 3
                    for j, x in enumerate(X):
                        actual = [r for r, ids in enumerate(owners) if j in ids]
                        expected = [r for r in range(new) if NX*(new-1-r)//new-1 <= x <= NX*(new-r)//new]
                        assert actual == expected and actual
                    assert sum(map(len, owners)) > len(X)
                if not world.rank:
                    print('PASS', root.name, failure or f'bits OK, empty={owners.count([])}', flush=True)
        if comm:
            comm.Free()


if __name__ == '__main__':
    main()

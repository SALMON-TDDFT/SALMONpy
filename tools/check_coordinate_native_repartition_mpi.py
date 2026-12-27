"""Synthetic LD-only checkpoint test, without time stepping.

PYTHONPATH=. mpirun -np 16 python -m mpi4py tools/check_coordinate_native_repartition_mpi.py NEW_EMPTY_DIR"""
import json
import re
import shutil
import struct
import sys
from hashlib import sha256
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from mpi4py import MPI
from test_nonuniform_fdtd_mpi import fixture
from salmonpy.fdtd import CurrentSource, MPIFDTDState
from salmonpy.errors import InputError
from salmonpy._material_handles import default_kernel_api

world = MPI.COMM_WORLD
rank = world.rank


def calculation():
    calc = fixture(volume=True, material='mixed')
    mesh = calc.geometry.grid
    faces = tuple((*axis[:1], (axis[0]+axis[1])/2, *axis[1:]) for axis in mesh.cell_faces)
    mesh = replace(mesh, counts=tuple(n+1 for n in mesh.counts), cell_faces=faces)
    calc = replace(calc, geometry=replace(calc.geometry, grid=mesh), material_ids=None,
                   source=CurrentSource(np.zeros((3,*mesh.counts[::-1])), calc.source.samples))
    return calc


source = (Path(__file__).resolve().parents[1]/'native/nonuniform_vacuum.f90').read_text(encoding='utf-8')
layout = re.findall(r'call checkpoint_(\w+)_(\d)\(u,t%([\w%]+),writing,ios(.*?)\)',
                    source.split('write(u,iostat=ios)tail')[0])
old, new = (4, 2, 2), (2, 4, 2)
dynamic = 'charge f oldh ec1 electric magnetic previous u v us vs polarization current oldcurrent predictor x displacement'.split()


def arrays(path):
    data = bytearray(path.read_bytes())
    assert data[:32] == b'SALMONPY_COORDINATE_FDTD_STATE_1'
    pos = 984  # LD-only V1 scalar header, 32-bit integers/logicals
    result = {}
    for kind, ndim, name, scratch in layout:
        flag, = struct.unpack_from('=i', data, pos)
        pos += 4
        assert flag in (0, 1)
        if not flag:
            continue
        bounds = struct.unpack_from('='+'ii'*int(ndim), data, pos)
        pos += 8*int(ndim)
        if scratch:
            continue
        shape = tuple(b-a+1 for a,b in zip(bounds[::2],bounds[1::2]))
        a = np.ndarray(shape, 'f8' if kind == 'real' else 'i4', data, pos, order='F')
        pos += a.nbytes
        if '%' in name:
            key = name if name.startswith('boundary%') else name.split('%')[-1]
            assert key not in result
            result[key] = a
    assert data[pos:].rstrip() == b'SALMONPY_COORDINATE_FDTD_END_1'
    return data, result


def record(path):
    data = path.read_bytes()
    return dict(sha256=sha256(data).hexdigest(), size=len(data))


def verify(folder):
    meta = json.loads((folder/'checkpoint.json').read_bytes())
    grid = old if folder.name == 'old' else new
    assert tuple(meta['grid']) == grid
    for i, entry in enumerate(meta['ranks']):
        pos = np.array(np.unravel_index(i, grid))
        start = pos * mesh.counts // grid
        stop = (pos+1) * mesh.counts // grid
        assert entry['rank'] == i and entry['offset'] == start.tolist()
        assert entry['core'] == (stop-start).tolist()
    assert len(meta['ranks']) == 16
    assert meta['kernel_sha256'] == default_kernel_api().sha256
    for entry in meta['ranks']:
        child = folder/f"rank-{entry['rank']:06d}"
        assert record(child/'checkpoint.json') == entry['manifest']
        for name, item in json.loads((child/'checkpoint.json').read_bytes())['files'].items():
            assert record(child/name) == item
    for name, item in meta['files'].items():
        assert record(folder/name) == item
    return record(folder/'checkpoint.json')


def fill(a, rank):
    for i, name in enumerate(dynamic):
        v = a[name]
        v.flat[:] = ((rank*32+i+1)*2**20 + np.arange(v.size))*2.**-36
        v.flat[::113] = -0.


def seed():
    with calc.new_state(comm=world, grid=old) as s:
        s.save_checkpoint(root/'template')
    folder = root/'template'/tile
    data, a = arrays(folder/'state.bin')
    fill(a, rank)
    (folder/'state.bin').write_bytes(data)
    meta = json.loads((folder/'checkpoint.json').read_bytes())
    meta['files']['state.bin'] = record(folder/'state.bin')
    (folder/'checkpoint.json').write_text(json.dumps(meta), encoding='utf-8')
    records = world.gather(record(folder/'checkpoint.json'))
    if not rank:
        path = folder.parent/'checkpoint.json'
        meta = json.loads(path.read_bytes())
        for rec, item in zip(meta['ranks'], records):
            rec['manifest'] = item
        path.write_text(json.dumps(meta), encoding='utf-8')
    world.Barrier()
    with MPIFDTDState.from_checkpoint(folder.parent, comm=world) as s:
        s.save_checkpoint(root/'old')
    _, saved = arrays(root/'old'/tile/'state.bin')
    for name in dynamic:
        assert saved[name].tobytes() == a[name].tobytes(), name


def cells(a, name):
    if name in ('one','f','co','oldh','ec1','decay'):
        return a[1:-1,1:-1,1:-1]
    start = 2 if name == 'coefficient' else int(a.ndim > 3)
    return np.moveaxis(a, range(start,start+3), range(3))


def compare(state):
    _, dest = arrays(root/'new'/tile/'state.bin')
    records = json.loads((root/'old'/'checkpoint.json').read_bytes())['ranks']
    compare_tiles(state, dest, records, lambda i: arrays(root/'old'/f'rank-{i:06d}'/'state.bin')[1], world)


def compare_tiles(state, dest, records, read, comm):
    mesh = state.calculation.geometry.grid
    keys = dynamic + 'one co decay diag_bg diag_plus diag_minus coefficient weight diag volume owner'.split()
    axes = [(np.arange(n+2)+o-1)%g for n,o,g in zip(state.core,state.offset,mesh.counts)]
    coverage = np.zeros(tuple(n+2 for n in state.core), int)
    for rec in records:
        loc = [np.flatnonzero((v>=o)&(v<o+n)) for v,o,n in zip(axes,rec['offset'],rec['core'])]
        if not all(map(len,loc)):
            continue
        src = [v[l]-o+1 for v,l,o in zip(axes,loc,rec['offset'])]
        donor = read(rec['rank'])
        coverage[np.ix_(*loc)] += 1
        for key in ('background','plus','minus','factor','omega','gamma','a','b','c','model_matrix'):
            assert dest[key].tobytes() == donor[key].tobytes(), key
        for key in keys:
            left = cells(dest[key],key)[np.ix_(*loc)]
            right = cells(donor[key],key)[np.ix_(*src)]
            assert left.tobytes() == right.tobytes(), (rank,key)
        for key in ('boundary%factor','boundary%rate','boundary%decay'):
            for d in range(3):
                assert dest[key][loc[d]+1,d].tobytes() == donor[key][src[d]+1,d].tobytes(), key
    assert np.all(coverage == 1)
    assert comm.allreduce(bool(np.any(dest['boundary%rate'])), op=MPI.LOR)
    if not rank:
        print('PASS',len(keys)+3,'spatial arrays and 10 material tables',flush=True)


def reject(action, reason):
    message = ''
    try:
        action()
    except InputError as exc:
        message = str(exc)
    messages = world.allgather(message)
    assert message and len(set(messages)) == 1 and reason in message, messages[:2]
    if not rank:
        print('PASS 16 rejected:', message, flush=True)


def released(state):
    local, comm, halo = state._local, state._comm, getattr(state, '_tensor_halo', None)
    close(state)
    assert not comm and state._comm is None and not state._callbacks
    assert local is None or not local._handle
    assert halo is None or not halo.handle


def exercise():
    seed()
    previous = root/'old'
    proof = verify(previous)
    if not rank:
        for name in ('damaged', 'ownership'):
            folder = root/name
            shutil.copytree(previous, folder)
            if name == 'damaged':
                with (folder/'rank-000015'/'state.bin').open('r+b') as f:
                    f.seek(1500)
                    byte = f.read(1)[0]
                    f.seek(1500)
                    f.write(bytes([byte ^ 1]))
            else:
                path = folder/'checkpoint.json'
                meta = json.loads(path.read_bytes())
                meta['ranks'][-1]['offset'][0] -= 1
                path.write_text(json.dumps(meta), encoding='utf-8')
    world.Barrier()
    with calc.new_state(comm=world, grid=new) as s:
        s.save_checkpoint(root/'before')
        local, comm = s._local, s._comm
        before = record(root/'before'/tile/'state.bin')
        for name, reason in [('damaged','checksum'), ('ownership','ownership')]:
            reject(lambda: s.restore_checkpoint(root/name), reason)
            assert s._local is local and s._comm is comm and local._handle
            s.save_checkpoint(root/('after-'+name))
            assert record(root/('after-'+name)/tile/'state.bin') == before
        s.restore_checkpoint(previous)
        assert not local._handle and not comm
        assert s.restart['repartitioned'] and not s.restart['replayed_steps']
        s.save_checkpoint(root/'new')
        current = verify(root/'new')
        compare(s)
        native_save, load = s._local._checkpoint_functions()

        def fail_one(handle, path):
            return native_save(handle, path+b'/missing/file' if rank == 7 else path)

        with patch.object(s._local, '_checkpoint_functions', return_value=(fail_one,load)):
            reject(lambda: s.save_checkpoint(root/'failed'), 'checkpoint I/O failed')
        assert not (root/'failed').exists()
        assert verify(previous) == proof and verify(root/'new') == current
        s.save_checkpoint(root/'retry')
        assert record(root/'retry'/tile/'state.bin') == record(root/'new'/tile/'state.bin')
        verify(root/'retry')


if __name__ == '__main__':
    root = Path(sys.argv[1])
    if not __debug__ or world.size != 16:
        raise RuntimeError('requires assertions and 16 ranks')
    if not rank:
        assert not any(root.iterdir())
    world.Barrier()
    calc = calculation()
    mesh = calc.geometry.grid
    tile = f'rank-{rank:06d}'
    close = MPIFDTDState.close
    with patch.object(MPIFDTDState, 'close', released):
        exercise()
    world.Barrier()
    if not rank:
        print('PASS kernel', default_kernel_api().sha256)
        print('PASS', mesh.counts, old, new, 'SHA256, rollback, retry and release')

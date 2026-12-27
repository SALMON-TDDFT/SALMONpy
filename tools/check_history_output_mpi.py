"""Synthetic 12 field + 4 material MPI ranks. Only touch new test outputs."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from check_layout_coupled_mpi import WORLD, ParallelContext, ResponseSession, binding, direct
from check_window_coupled_mpi import FieldSubcycledStepper, crystal_default, synthetic_field
from salmonpy.distributed import ParallelPlan
from salmonpy.errors import InputError
from salmonpy.examples._field_history import FieldHistory, _copy_interval

COUNT = 13
BLOCK = 5


def frames_for(mode):
    plan = ParallelPlan.regular(field_ranks=12, material_groups=2, ranks_per_group=2,
                                points_per_group=24, first_point=1)
    ctx = ParallelContext.create(WORLD, plan)
    alpha = binding('alpha')
    session = ResponseSession(ctx, {p: alpha for p in plan.point_ids}, dt=.003, execution_mode=mode)
    for state in session.states.values():
        state.timing = crystal_default(session.dt)
    field = None
    if ctx.group.role == 'field':
        # Permute owners, leave one empty, include shared faces and a hot rank.
        cells = {}
        for p in plan.point_ids:
            owner = (7*p) % 11 if p <= 33 else 0
            cells[p] = (10*(owner % 4) + int(p % 3 != 0), 14*(owner//4)+1, 2)
        chosen = SimpleNamespace(parallel_plan=plan, points=cells, field_grid=(4, 3, 1))
        field = synthetic_field(ctx, chosen, mode)
    driver = FieldSubcycledStepper(session, field, field_steps=2, current_policy='hold-last-accepted')
    assert session._direct_enabled
    pairs = [(None, (lambda f: None) if i % 2 and WORLD.rank == 11 else None) for i in range(COUNT)]
    return driver, list(driver.step_window(pairs))


def digest(path):
    return {p.name: sha256(p.read_bytes()).digest() for p in path.iterdir() if p.is_file()}


def exercise(driver, frames, path, fault, reference):
    comm = driver.response.context.solver_comm
    if not comm.rank:
        path.mkdir()
    comm.Barrier()
    distributed = driver.current_rows is not None
    history = FieldHistory(driver, path, COUNT, interval=BLOCK, sharded=distributed)
    for frame in frames[:BLOCK]:
        history.append(frame)
    if not distributed:
        for frame in frames[BLOCK:]:
            history.append(frame)
        arrays = history.finish()
        if not comm.rank:
            reference.update({k: a.copy() for k, a in arrays.items()})
            reference['times'] = history.metadata
        return

    first = history._path(BLOCK)
    second = history._path(2*BLOCK)
    if not comm.rank:
        original = digest(first)
    comm.Barrier()
    append = direct._append_history

    def fail(archive, prefix, records):
        if prefix == 'field-2/':
            raise OSError('synthetic grouped write failure')
        append(archive, prefix, records)

    injection = patch.object(direct, '_append_history', fail) if fault == 'write' else nullcontext()
    reason = ''
    try:
        with injection:
            for frame in frames[BLOCK:]:
                history.append(frame)
        if fault in ('missing', 'truncated', 'crc'):
            comm.Barrier()
            if not comm.rank:
                member, = second.glob('*.npz')
                if fault == 'missing':
                    member.rename(path / 'withheld.npz')
                elif fault == 'crc':
                    # Flip one sample bit without changing the ZIP directory or length.
                    with ZipFile(member) as archive:
                        entry = next(e for e in archive.infolist() if e.filename.endswith('/J_charge.npy'))
                        with archive.open(entry) as stream:
                            offset = archive.fp.tell() + entry.compress_size - 1
                    with member.open('r+b') as stream:
                        stream.seek(offset)
                        byte = stream.read(1)
                        stream.seek(offset)
                        stream.write(bytes([byte[0] ^ 1]))
                else:
                    with member.open('r+b') as stream:
                        stream.truncate(member.stat().st_size-32)
            comm.Barrier()
        report = history.finish()
    except InputError as exc:
        reason = str(exc)
    reasons = comm.allgather(reason)
    assert all(bool(r) == bool(fault) for r in reasons), reasons
    if fault == 'missing':
        assert all('incomplete field output interval' in r for r in reasons), reasons
    if fault == 'truncated':
        assert all('BadZipFile' in r for r in reasons), reasons
    if fault == 'crc':
        assert all('CRC' in r for r in reasons)
    if fault == 'write':
        assert all('synthetic grouped write failure' in r for r in reasons)
        assert not (second/'manifest.json').exists()
    if comm.rank:
        return
    assert digest(first) == original
    if fault:
        print('PASS', fault, len(reasons), 'rejections', reason[:150], flush=True)
        return
    assert report['samples'] == COUNT and report['point_count'] == 48
    points = tuple(driver.field.point_ids)
    actual = {k: np.empty_like(reference[k]) for k in report['columns']}
    assert set(actual) == {'A_electronic_over_c', 'A_field_integral_over_c', 'E_at_points',
                           'J_charge', 'J_previous'}
    assert actual.keys() == reference.keys() - {'times'}
    times = []
    assert report['intervals'] == [history._path(stop).name for stop in (5, 10, 13)]
    for start, name in zip(range(0, COUNT, BLOCK), report['intervals']):
        folder = path/name
        assert len(list(folder.glob('group-*.npz'))) == 1
        times.extend(json.loads((folder/'manifest.json').read_text(encoding='utf-8'))['frames'])
        _copy_interval(folder, points, actual, start, min(start+BLOCK, COUNT))
    assert times == reference['times']
    assert [t['electronic_step'] for t in times] == list(range(1, COUNT+1))
    for key, array in actual.items():
        assert array.tobytes() == reference[key].tobytes(), key
    print('PASS checked vs distributed', COUNT, 'frames', len(points), 'points',
          len(actual), 'columns, 3 grouped files', flush=True)


if __name__ == '__main__':
    if WORLD.size != 16 or not __debug__:
        raise RuntimeError('requires 16 ranks with assertions enabled')
    if len(sys.argv) != 2:
        raise SystemExit('provide a new output directory under an existing parent')
    root = Path(sys.argv[1]).resolve()
    if not WORLD.rank:
        root.mkdir()
    WORLD.Barrier()
    reference = {}
    for mode in ('checked', 'performance'):
        driver, frames = frames_for(mode)
        if driver.field is not None:
            for fault in (('',) if mode == 'checked' else ('', 'missing', 'truncated', 'crc', 'write')):
                exercise(driver, frames, root/(fault or mode), fault, reference)
        driver.response.close()
        driver.response.context.close()

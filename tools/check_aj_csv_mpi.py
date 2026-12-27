"""Synthetic MPI endpoint test. Pass a fresh local scratch root on 16 ranks."""
import sys
import json
from pathlib import Path

import numpy as np
from check_window_coupled_mpi import (
    WORLD, ParallelContext, ResponseSession, FieldSubcycledStepper, NativeEHField,
    crystal_default, drive, layout, synthetic_field,
)
from salmonpy.coupled import CoordinateEHField
from salmonpy.aj_observations import CoupledObservations, _FILES


def run(root, kind, mode, case, segment):
    chosen, sizes = layout(case)
    ctx = ParallelContext.create(WORLD, chosen.parallel_plan)
    r = ResponseSession(ctx, chosen.bindings, dt=.003, execution_mode=mode)
    for state in r.states.values():
        state.timing = crystal_default(r.dt)
    field = synthetic_field(ctx, chosen, mode, kind) if ctx.group.role == 'field' else None
    driver = FieldSubcycledStepper(r, field, field_steps=2, current_policy='hold-last-accepted',
                                   sampling='dynamic')
    group = root / f'{kind.__name__}-{mode}-{case}'
    root = group / segment
    if WORLD.rank == 0:
        root.mkdir(parents=True)
    start = 0
    through = 0
    stop = 1 if segment == 'prefix' else 4
    checkpoint = group / f'history-{WORLD.rank}.json'
    if segment in ('direct', 'replay'):
        saved = json.loads(checkpoint.read_text(encoding='utf-8'))
        start = saved['step']
        if segment == 'direct':
            # Rehydrate synthetic field and material clocks, then restore scheduler history.
            r.step_index = start
            for state in r.states.values():
                state.count = start
            if field is not None:
                field.step_index = 2 * start
            driver.restore_history(saved)
        else:
            through = start

    def original(response, point, current):
        if segment == 'bad' and point == 1:
            return 1.0
        return current + [0., 0., 0.25]

    obs = CoupledObservations(driver, WORLD, root, stop, interval=2,
                              replay_through=through, raw_current=original)
    assert obs.writers[0] != obs.writers[1]
    try:
        for _ in range(driver.step_index, stop):
            driver.step()
            obs.record()
            if segment == 'replay' and driver.step_index == through:
                assert driver.export_history() == saved
        folder = obs.finish()
        assert segment != 'bad'
    except RuntimeError as exc:
        assert segment == 'bad' and 'Cartesian current' in str(exc), exc
        assert obs.closed
    if segment == 'prefix':
        checkpoint.write_text(json.dumps(driver.export_history()), encoding='utf-8')
    r.close()
    ctx.close()
    if segment == 'bad':
        assert not list(root.glob('aj-*/*.json'))
        return
    if WORLD.rank == 0:
        assert len(list(folder.iterdir())) == 3
        ref = [[], []]
        for step in range(start+1, stop+1):
            for p in chosen.parallel_plan.point_ids:
                a = drive(step-1, p)
                k = sizes['alpha']
                j = k*(p-a[::-1]) + k*(k-1)//2 if p <= 4 else a-p
                ref[0].append([step, p, *a, *a])
                ref[1].append([step, p, *(j + [0., 0., .25]), *j])
        for name, rows in zip(_FILES, ref):
            actual = np.loadtxt(folder/name, delimiter=',', skiprows=1)
            assert actual.tobytes() == np.asarray(rows).tobytes(), name
            if segment in ('replay', 'direct'):
                prefix = next((group/'prefix').glob('aj-*'))
                full = next((group/'full').glob('aj-*'))
                suffix = (folder/name).read_bytes().split(b'\n', 1)[1]
                assert (prefix/name).read_bytes() + suffix == (full/name).read_bytes()
        print(segment, kind.__name__, mode, case, 'OK', folder, flush=True)


if __name__ == '__main__':
    assert WORLD.size == 16
    root = Path(sys.argv[1])
    if '--fail-after-seal' in sys.argv:
        run(root, NativeEHField, 'checked', 'mixed', 'prefix')
        WORLD.Barrier()
        sys.exit(7)
    for grid in (NativeEHField, CoordinateEHField):
        for mode in ('checked', 'performance'):
            for case in ('mixed', 'explicit'):
                for segment in ('full', 'prefix', 'direct', 'replay'):
                    run(root, grid, mode, case, segment)
    run(root, CoordinateEHField, 'checked', 'mixed', 'bad')
    if WORLD.rank == 0:
        print('invalid current rejected collectively', flush=True)

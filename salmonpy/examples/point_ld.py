"""Two independent points of one synthetic LD material, with saved ID mapping."""
import argparse
from pathlib import Path
import numpy as np
from salmonpy.builtin_materials import builtin_material_registry, material_from_catalog
from salmonpy.config import resolve_materials
from salmonpy.point_runs import PointRun, open_point_arrays
from salmonpy.errors import SnapshotError
from salmonpy.examples._inputs import example_args,read_example


def run(directory,settings=None):
    cfg=read_example('point_ld')['parameters'] if settings is None else settings
    catalog=resolve_materials(cfg['recipe'],registry=builtin_material_registry(),base_directory=Path.cwd())
    model=material_from_catalog(catalog,cfg['material_id'],base_directory=Path.cwd())
    dt=cfg['time']['dt'];steps=cfg['time']['steps'];drive=cfg['drive']
    with PointRun({'right': model, 'left': model}) as calculation:
        right = calculation.new_state('right', dt=dt)
        left = calculation.new_state('left', dt=dt)
        current = [np.stack([right.current, left.current])]
        electric = [np.zeros((2, 3))]
        with model.new_state(dt=dt) as reference:
            for index in range(1,steps+1):
                field = drive['amplitude']*np.sin(index*drive['phase_per_step'])*np.asarray(drive['polarization'])
                before = left.current.copy()
                right.step(field)
                np.testing.assert_array_equal(before, left.current)
                reference.step(field)
                np.testing.assert_array_equal(right.current, reference.current)
                left.step(-field)
                current.append(np.stack([right.current, left.current]))
                electric.append(np.stack([field, -field]))
        if np.array_equal(right.current, left.current):
            raise AssertionError('opposite drives produced identical currents')
        saved = right.snapshot()
        before = left.current.copy()
        try:
            left.restore(saved)
        except SnapshotError:
            pass
        else:
            raise AssertionError('cross-point restore accepted')
        np.testing.assert_array_equal(left.current, before)
        probe=cfg['probe_A']
        right.step(probe)
        expected = right.current.copy()
        right.restore(saved)
        right.step(probe)
        np.testing.assert_array_equal(right.current, expected)
        right.restore(saved)  # Keep output at the last accepted step.
        calculation.save_arrays(directory, {'current': current, 'E': electric, 'time': np.arange(steps+1)*dt},
                                point_axes={'current': 1, 'E': 1},
                                metadata={'units': 'atomic_gaussian', 'drive': 'E',
                                          'scope': 'synthetic LD connection check',
                                          'snapshot_identity_checked': True, 'snapshot_continuation_exact': True,
                                          'direct_reference_exact': True, 'independent_states': True})
        record = calculation.record()
    loaded = open_point_arrays(directory)
    np.testing.assert_array_equal(loaded.array('current'), current)
    if loaded.metadata['point_run'] != record:
        raise AssertionError('identity roundtrip failed')
    return loaded


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    args,cfg=example_args(parser,'point_ld')
    result = run(args.directory,settings=cfg)
    print('Passed direct-reference, independence and ID roundtrip:', result.directory)


if __name__ == '__main__':
    main()

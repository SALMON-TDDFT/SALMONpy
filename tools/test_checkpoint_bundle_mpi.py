"""Manual synthetic checkpoint-index agreement test; no solver/GS is used."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from mpi4py import MPI
    from salmonpy.checkpointing import save_checkpoint_bundle, read_checkpoint_bundle
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new shared directory')
    args = parser.parse_args()
    world = MPI.COMM_WORLD
    root = args.output.resolve()
    error = None
    if world.rank == 0:
        try:
            root.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            error = str(exc)
    error = world.bcast(error, root=0)
    if error:
        raise RuntimeError(error)
    history = {
        'schema': 'salmonpy.field-substeps-history/1',
        'step': 1, 'field_dt': .01, 'electronic_dt': .02, 'field_steps': 2,
        'current_policy': 'linear-extrapolation', 'field_owner': world.rank == 0,
        'current_rows': None,
        'J_accepted': [[1., 0., 0.]] if world.rank == 0 else None,
        'J_preceding': [[0., 0., 0.]] if world.rank == 0 else None,
        'initial_E': [[0., 0., 0.]] if world.rank == 0 else None,
    }
    original = json.dumps(history, sort_keys=True)
    path = root / f'payload-{world.rank}.json'
    path.write_text('{"step":1,"tag":"A"}', encoding='utf-8')
    index = root / 'index'
    saved = save_checkpoint_bundle(index, history=history,
        checkpoints={'owned': path}, comm=world)
    loaded = read_checkpoint_bundle(index, comm=world,
        manifest_sha256=saved['manifest_sha256'])
    assert loaded['history'] == history
    assert loaded['field_step'] == 2
    assert loaded['state_modified'] is False
    checks = world.allgather(loaded['files_checked_on_rank'])
    assert sum(checks) == world.size
    if world.rank == world.size - 1:
        path.write_text('{"step":1,"tag":"B"}', encoding='utf-8')
    world.Barrier()
    rejected = False
    try:
        read_checkpoint_bundle(index, comm=world)
    except ValueError:
        rejected = True
    assert all(world.allgather(rejected))
    assert json.dumps(history, sort_keys=True) == original
    path.write_text('{"step":1,"tag":"A"}', encoding='utf-8')
    world.Barrier()
    retried = read_checkpoint_bundle(index, comm=world,
        manifest_sha256=saved['manifest_sha256'])
    assert retried['history'] == loaded['history']
    mismatch = dict(history, step=world.rank + 1)
    rejected_step = False
    try:
        save_checkpoint_bundle(root / 'mismatch', history=mismatch,
            checkpoints={'owned': path}, comm=world)
    except ValueError:
        rejected_step = True
    if world.size > 1:
        assert all(world.allgather(rejected_step))
        assert not (root / 'mismatch').exists()
    assert world.allreduce(1) == world.size
    if world.rank == 0:
        (root / 'validation.json').write_text(json.dumps({
            'ranks': world.size,
            'payloads_hashed_once_across_ranks': checks,
            'same_step_same_size_replacement_rejected_on_all_ranks': True,
            'history_unchanged_on_failure': True,
            'retry_after_file_repair_matches_original': True,
            'mismatched_steps_rejected': world.size > 1,
            'caller_MPI_still_live': True,
            'scope': 'synthetic index I/O; not physical-state restore or propagation',
        }, indent=2) + '\n', encoding='utf-8')
        print('PASS: collective checkpoint-index validation and retry')


if __name__ == '__main__':
    main()

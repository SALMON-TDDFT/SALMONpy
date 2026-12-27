"""Manual B3LYP E-worker isolation/restart check; including the public Python restart interface.

Use an audited existing build and its recorded runtime_executable_sha256.
The prepared namelist must reference an existing authorized GS. No SCF is run.
Numerical propagation is Fortran; comparisons here test byte identity only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

from isolated_worker_driver import IsolatedWorker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--fields', type=Path, required=True)
    parser.add_argument('--gs-restart', type=Path, required=True)
    parser.add_argument('--asset', nargs=2, action='append', default=[])
    args = parser.parse_args()
    # Source-checkout validation tool; no installation or build on import.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from salmonpy.preparation import _relative
    exe = args.build.resolve() / 'salmon'
    expected = json.loads(args.record.read_text(encoding='utf-8'))['runtime_executable_sha256']
    if hashlib.sha256(exe.read_bytes()).hexdigest() != expected:
        parser.error('runtime differs from its audited record')
    config = json.loads(args.fields.read_text(encoding='utf-8'))
    fields = config['fields_au']
    dt, split, threads = config['dt_au'], config['split'], config['threads']
    if not (type(split) is int and 0 < split < len(fields)):
        parser.error('split must be inside the field series')
    if any(not isinstance(row, list) or len(row) != 3 for row in fields):
        parser.error('each field sample must have three components')
    text = args.input.read_text(encoding='utf-8')
    args.output.mkdir(parents=True, exist_ok=False)
    assets = [(_relative(name), Path(source)) for name, source in args.asset]

    def worker(label):
        work = args.output / label
        work.mkdir()
        # The worker reads its fixed local restart path; reuse the authorized GS.
        (work / 'data_for_restart').symlink_to(args.gs_restart.resolve(), target_is_directory=True)
        for name, source in assets:
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, work / name)
        (work / 'input.inp').write_text(text, encoding='utf-8')
        return IsolatedWorker(exe, work, text, dt=dt, capacity=len(fields), threads=threads)

    def advance(state, samples):
        values = []
        for value in samples:
            values.append(state.step_fields(SimpleNamespace(E=SimpleNamespace(value=value))))
        return values

    def finish(state):
        state._send('CLOSE')
        state._proc.wait(timeout=30)
        if state._proc.returncode:
            raise RuntimeError('worker did not finish normally')

    def same(left, right):
        if len(left) != len(right) or any(a.tobytes() != b.tobytes() for a, b in zip(left, right)):
            raise AssertionError('molecular observations differ')

    with worker('reference') as state:
        initial = state.dipoles.copy()
        reference = advance(state, fields)
        finish(state)
    with worker('live-restore') as state:
        advance(state, fields[:split])
        saved = state.capture()
        first = advance(state, fields[split:])
        state.restore(saved)
        second = advance(state, fields[split:])
        same(first, second)
        same(reference[split:], second)
        finish(state)
    with worker('save') as state:
        prefix = advance(state, fields[:split])
        reply = state.control('SAVE_E')
        if reply[1:] != (0, split, split):
            raise AssertionError('save step/update counters differ')
        finish(state)
    saved_root = args.output / 'save'
    with worker('resume') as state:
        before = state.dipoles.copy()
        target = state.directory / 'isolated-state.bin'
        data = (saved_root / target.name).read_bytes()
        target.write_bytes(data[:20])
        reply = state.control('LOAD_E')
        if reply[1] == 0 or reply[2:] != (0, 0):
            raise AssertionError('truncated checkpoint was not rejected without propagation')
        state._send('OBSERVE_E')
        if state._receive(0).tobytes() != before.tobytes():
            raise AssertionError('failed import changed initial observations')
        target.write_bytes(data)
        reply = state.control('LOAD_E')
        if reply[1:] != (0, split, 0):
            raise AssertionError('restore replayed steps or loaded a different step')
        for stream in saved_root.glob('*.data'):
            shutil.copyfile(stream, state.directory / stream.name)
        reply = state.control('RELEASE_E')
        if reply[1:] != (0, split, 0):
            raise AssertionError('restored output connection differs')
        state.steps = split
        resumed = advance(state, fields[split:])
        same(reference, prefix + resumed)
        finish(state)
    for source in (args.output / 'reference').glob('*.data'):
        restored = args.output / 'resume' / source.name
        if restored.read_bytes() != source.read_bytes():
            raise AssertionError('restored output stream differs: ' + source.name)
    with (args.output / 'observations.dat').open('x', encoding='utf-8') as output:
        for value in [initial, *reference]:
            output.write(' '.join(f'{item:.17e}' for item in value) + '\n')
    from salmonpy.bands import _input_groups, _scalar
    functional = _scalar(_input_groups(text).get('functional', ''), 'xc', 'pz').lower()
    report = {'schema': 'salmonpy.molecular-hybrid-worker-validation/1',
              'functional': functional, 'runtime_sha256': expected, 'split': split, 'steps': len(fields),
              'threads': threads, 'independent_process_reference_exact': True,
              'live_restore_exact': True, 'direct_disk_restart_exact': True,
              'truncated_read_preserves_initial_observations': True,
              'retry_exact': True, 'output_streams_byte_identical': True,
              'restore_extra_evolutions': 0,
              'scope': 'single-rank scalar uniform-E worker; no near-field or internal-MPI claim'}
    (args.output / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    from salmonpy.isolated_tddft import load_isolated_runtime, IsolatedTDDFTInitialState
    runtime = load_isolated_runtime(exe, args.output / 'verification.json')
    bundle = args.output / 'public-input'
    bundle.mkdir()
    shutil.copytree(args.gs_restart, bundle / 'data_for_restart')
    (bundle / 'rt.inp').write_text(text, encoding='utf-8')
    for name, source in assets:
        (bundle / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, bundle / name)
    def observations(state, samples):
        records = []
        for value in samples:
            result = state.step(value)
            records.append((result.dipole.tobytes(), result.electronic_change.tobytes(),
                            result.electron_number, result.internal_energy))
        return records
    checkpoint = args.output / 'public-checkpoint'
    with IsolatedTDDFTInitialState.from_salmon(
            bundle, 'rt.inp', runtime=runtime, max_steps=len(fields), threads=threads) as model:
        with model.new_state(dt=dt) as continuous:
            expected_dipoles = observations(continuous, fields)
        with model.new_state(dt=dt) as saved:
            observations(saved, fields[:split])
            saved.save_direct_checkpoint(checkpoint)
    # Close the original loader and worker before opening a new loader.
    with IsolatedTDDFTInitialState.from_salmon(
            bundle, 'rt.inp', runtime=runtime, max_steps=len(fields), threads=threads) as model:
        with model.new_state(dt=dt) as restored:
            restored.restore_direct_checkpoint(checkpoint)
            if restored.worker_statistics()['updates'] != 0:
                raise AssertionError('public restore replayed propagation')
            if expected_dipoles[split:] != observations(restored, fields[split:]):
                raise AssertionError('public restored observables differ')
    (args.output / 'public-verification.json').write_text(json.dumps({
        'continuous_matches_direct_restart': True,
        'restore_extra_evolutions': 0,
        'original_loader_and_worker_closed': True,
        'runtime_sha256': expected,
    }, indent=2) + '\n', encoding='utf-8')
    print('MOLECULAR_HYBRID_WORKER_PASS')


if __name__ == '__main__':
    main()

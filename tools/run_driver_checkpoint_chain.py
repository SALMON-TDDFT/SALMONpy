"""Launch independent synthetic MPI jobs. Usage: python tools/run_driver_checkpoint_chain.py NEW_LOG_DIR."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT/'tools/check_driver_repartition_mpi.py'


def verify(directory):
    raw = (directory/'complete.json').read_bytes()
    files = json.loads(raw)['files']
    for name, digest in files.items():
        assert sha256((directory/name).read_bytes()).hexdigest() == digest, name
    return sha256(raw).hexdigest(), len(files)


def chain(logs, work, mode, driver):
    prefix = 'mixed_hse_models-' if driver == 'models' else 'mpi_mixed_native-'
    root = work/'driver'
    manual = root/(prefix+'manual')/('checkpoint' if driver == 'models' else 'direct-checkpoint')
    periodic = root/(prefix+'periodic')/'checkpoint-00000006'
    protected = root/(prefix+'fault')/'checkpoint-00000004'
    saved = {}
    for phase, ranks in (('baseline', 16), ('manual', 16), ('periodic', 12), ('final', 16),
                         ('layout', 12), ('fault', 12), ('recovery', 16)):
        path = logs/f'{mode}-{driver}-{phase}.log'
        command = ['mpirun', '-np', str(ranks), sys.executable, '-B', '-m', 'mpi4py',
                   str(TEST), str(work), '--job', phase, driver, mode]
        with path.open('xb') as stream:
            status = subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)),
                                    stdout=stream, stderr=subprocess.STDOUT, timeout=90).returncode
        text = path.read_text(encoding='utf-8', errors='replace')
        if phase in ('fault', 'layout'):
            assert status == 1 and 'MPI_ABORT' in text, path
            if phase == 'layout':
                assert 'UNANIMOUS layout' in text and not list((root/(prefix+phase)).rglob('complete.json')), path
            else:
                saved[protected] = verify(protected)
                assert 'UNANIMOUS fault 6 12' in text and 'synthetic step six index failure' in text, path
                assert 'PRIOR '+saved[protected][0] in text, path
                assert not (protected.parent/'checkpoint-00000006'/'complete.json').exists()
        else:
            assert status == 0 and f'PASS independent {phase} {ranks}' in text, path
            if phase == 'manual':
                assert 'PASS confirmation and budget' in text
                saved[manual] = verify(manual)
            elif phase == 'periodic':
                saved[periodic] = verify(periodic)
        for directory, original in saved.items():
            assert verify(directory) == original, directory
        print('PASS', mode, driver, phase, ranks, flush=True)
    return {str(p.relative_to(work)): proof for p, proof in saved.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path)
    args = parser.parse_args()
    if not __debug__ or any(k in os.environ for k in ('OMPI_COMM_WORLD_RANK', 'PMI_RANK')):
        parser.error('launch once outside MPI with assertions enabled')
    args.logs.mkdir(exist_ok=True)
    results = {}
    for mode in ('checked', 'performance'):
        for driver in ('models', 'native'):
            with tempfile.TemporaryDirectory(prefix='driver-chain-') as work:
                results[mode+'-'+driver] = chain(args.logs, Path(work), mode, driver)
    with (args.logs/'verified.json').open('x', encoding='utf-8') as stream:
        json.dump(results, stream, indent=2)


if __name__ == '__main__':
    main()

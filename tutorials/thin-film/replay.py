"""Recover a validated film input from a pinned record. Never start the solver."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import salmonpy
from salmonpy._preflight import film
from salmonpy.run_record import read


def prepare(directory, sha256, runtime, output, *, portable=False):
    if not sha256:
        raise ValueError('an independent SHA256 of run-input.json is required')
    record = read(directory, sha256=sha256)
    code = record['code']
    driver = Path(__file__).with_name('film.py')
    if (record['route'] != 'film' or code['salmonpy'] != salmonpy.__version__
            or code['driver_sha256'] != hashlib.sha256(driver.read_bytes()).hexdigest()):
        raise ValueError('expected a matching film driver and SALMONpy version')
    if record['parallel'] != dict(mpi_ranks=1, layout=None, omp_threads=1, blas_threads=1):
        raise ValueError('expected single-rank, single-thread tutorial')
    resolved = record['resolved_input']
    cfg = resolved['input']
    raw = (json.dumps(cfg, indent=2, allow_nan=False)+'\n').encode('utf-8')
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'film.json'
        path.write_bytes(raw)
        _, _, engine, _ = film(runtime, path)
    g, dt = cfg['grids_nm'], cfg['dt_fs']
    pairs = [(h, dt) for h in g] + [(g[-1], dt/2), (g[-1], dt/4)]
    cases = [dict(dx_nm=h, dt_fs=t, steps=round(cfg['duration_fs']/t)) for h,t in pairs]
    if (resolved['model'] != cfg['models'][cfg['material']] or resolved['cases'] != cases
            or resolved['vacuum_reference'] is not True or type(resolved['benchmark']) is not bool):
        raise ValueError('inconsistent resolved film inputs')
    original = record['runtime']['executable_sha256']
    if portable:
        from salmonpy.examples.si_intro import _assets
        entries = json.loads(_assets()['provenance.json'])['runtime_artifacts']
        pins = {row['executable_sha256'] for row in entries}
        if not {engine.sha256, original} <= pins:
            raise ValueError('portable mode requires registered runtime binaries')
    elif (engine.sha256 != original or code['python'] != platform.python_version()
          or code['numpy'] != np.__version__):
        raise ValueError('different runtime, Python or NumPy. Review before using --portable')
    with Path(output).open('xb') as stream:
        stream.write(raw)
    return dict(benchmark=resolved['benchmark'], input_sha256=record['input_sha256'],
                source_runtime=original, target_runtime=engine.sha256, portable=portable,
                python=platform.python_version(), numpy=np.__version__, solver_started=False)


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', help='directory containing run-input.json')
    parser.add_argument('runtime')
    parser.add_argument('output', help='new JSON input file')
    parser.add_argument('--sha256', required=True, help='trusted digest of the whole record file')
    parser.add_argument('--portable', action='store_true', help='allow registered platform variants')
    try:
        print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

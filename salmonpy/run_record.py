"""Immutable launch inputs. Completion and research approval are separate records."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from ._version import __version__
from .config import _read_json
from .errors import InputError

_SCHEMA = 'salmonpy.run-input/1'


def _bytes(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def _digest(data):
    return hashlib.sha256(_bytes(data)).hexdigest()


def _save(directory, route, resolved, engine, cpu, *, ranks=1, layout=None, pseudos=(),
          assets=None, diagnostics=None, driver=None):
    from .check import _report
    if diagnostics is None:
        diagnostics = _report(route, lambda: dict(cpu=cpu, executable_sha256=engine.sha256))
    if (diagnostics['decision'] not in ('allow', 'warn')
            or diagnostics['details']['executable_sha256'] != engine.sha256
            or diagnostics['details']['cpu'] != cpu):
        raise InputError('inconsistent preflight record')
    version = dict(salmonpy=__version__, python=platform.python_version(), numpy=np.__version__)
    if driver is not None:
        version['driver_sha256'] = hashlib.sha256(Path(driver).read_bytes()).hexdigest()
    runtime = dict(packaged_with=None, interface=None, executable_sha256=engine.sha256)
    runtime.update(getattr(engine, '_runtime_identity', ()))
    payload = dict(schema=_SCHEMA, route=route, code=version, runtime=runtime,
                   resolved_input=resolved, input_sha256=_digest(resolved),
                   pseudopotentials=list(pseudos), asset_sha256=assets or {},
                   parallel=dict(mpi_ranks=ranks, layout=layout, omp_threads=cpu['omp'],
                                 blas_threads=cpu['blas']), preflight=diagnostics)
    raw = _bytes(dict(payload, record_sha256=_digest(payload))) + b'\n'
    with (Path(directory)/'run-input.json').open('xb') as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def read(directory, *, sha256=None):
    """Check internal consistency and optionally an independent file digest."""
    path = Path(directory)/'run-input.json'
    raw = path.read_bytes()
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise InputError('run-input.json SHA256 differs')
    data = _read_json(path, raw)
    if not isinstance(data, dict) or data.get('schema') != _SCHEMA:
        raise InputError('unknown run input schema')
    required = {'schema', 'route', 'code', 'runtime', 'resolved_input', 'input_sha256',
                'pseudopotentials', 'asset_sha256', 'parallel', 'preflight', 'record_sha256'}
    if set(data) != required:
        raise InputError('incomplete run input record')
    saved = data.pop('record_sha256', None)
    if saved != _digest(data) or data.get('input_sha256') != _digest(data.get('resolved_input')):
        raise InputError('run input checksum mismatch')
    return dict(data, record_sha256=saved)

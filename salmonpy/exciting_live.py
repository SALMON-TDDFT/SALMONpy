"""Opt-in exciting sodium velocity-gauge endpoint A/J stream adapter."""

from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import dataclass
import math
from threading import Thread

from .external_response import (Completion, EndpointResponse, ExternalResponseState,
                                InitialResponse, ExternalResponseBackend, bind_external, _vector)


@dataclass(frozen=True)
class ExcitingTransport:
    """Connected worker; close unblocks/reaps it, finish(timeout) returns exit code."""

    send: object
    receive: object
    close: object
    finish: object


class _ExcitingWorker:
    """Translate exciting's wire protocol into the common external records."""

    def __init__(self, transport):
        self._transport = transport
        self._failed = False

    def initialize(self, timeout):
        fields = self._reply('READY', 6, timeout)
        worker_dt, self._c = map(float, fields[2:4])
        last_step = int(fields[4])
        if (fields[5] != '1' or not math.isfinite(self._c)
                or not math.isclose(self._c, 299792458. * 2.418884326509e-17 / 0.52917721067e-10, rel_tol=1e-12)):
            raise ValueError('exciting setup contract mismatch')
        fields = self._reply('J0', 6, timeout)
        return InitialResponse(worker_dt, last_step, float(fields[2]), _vector(fields[3:]))

    def _available(self):
        # A reader left behind by a timeout keeps consuming the stream; never start a second one.
        if self._failed:
            raise RuntimeError('exciting worker is unavailable after a failed response')

    def _reply(self, tag, count, timeout):
        self._available()
        future = Future()

        def read():
            try:
                for line in self._transport.receive:
                    fields = line.split()
                    if not fields or fields[0] != 'EXCITING_AJ':
                        continue
                    if len(fields) != count or fields[1] != tag:
                        raise ValueError(f'unexpected exciting response: {line.strip()}')
                    future.set_result(fields)
                    return
                raise RuntimeError('exciting output ended before response')
            except BaseException as error:
                future.set_exception(error)

        Thread(target=read, name='exciting-aj-reader', daemon=True).start()
        try:
            return future.result(timeout=timeout)
        except BaseException as error:
            self._failed = True
            if not isinstance(error, FutureTimeout):
                raise
            # Python 3.10 has a separate concurrent.futures.TimeoutError.
            if isinstance(error, TimeoutError):
                raise
            raise TimeoutError('exciting response timed out') from error

    def advance(self, request, timeout):
        self._available()
        wire = _vector(value * self._c for value in request.A_end)
        numbers = ' '.join(format(value, '.17g') for value in (request.start, request.end, *wire))
        self._transport.send.write(f'A {request.step} {numbers}\n')
        self._transport.send.flush()
        fields = self._reply('J', 8, timeout)
        return EndpointResponse(int(fields[2]), float(fields[3]), float(fields[4]), _vector(fields[5:]))

    def finish(self, timeout):
        done = self._reply('DONE', 3, timeout)
        return Completion(int(done[2]), self._transport.finish(timeout))

    def close(self):
        self._transport.close()


class ExcitingLiveState(ExternalResponseState):
    """SALMONpy A/c in, physical charge current density out (a.u.)."""

    def __init__(self, transport, *, dt, timeout=120.):
        super().__init__(_ExcitingWorker(transport), dt=dt, timeout=timeout,
                         integrator='exciting sodium endpoint charge current')


class ExcitingResponseBackend(ExternalResponseBackend):
    def __init__(self, timeout=120.):
        super().__init__('salmonpy.exciting.sodium.endpoint-charge/1', timeout,
                         'exciting sodium endpoint charge current')

    def create_state(self, initial, point_id, dt, context):
        if context is not None and context.solver_comm.size != 1:
            raise ValueError('exciting live worker requires a one-rank material group')
        return ExcitingLiveState(initial(point_id), dt=dt, timeout=self.timeout)


def bind_exciting(*, key, identity, transport_factory, timeout=120.):
    """Bind one independent caller-owned transport per material point."""
    if not callable(transport_factory):
        raise ValueError('transport factory required')
    return bind_external(key=key, identity=identity,
                         backend_identity='salmonpy.exciting.sodium.endpoint-charge/1',
                         worker_factory=lambda point: _ExcitingWorker(transport_factory(point)),
                         timeout=timeout, integrator='exciting sodium endpoint charge current')


def open_exciting_transport(*, executable, executable_sha256, directory, input_sha256, threads=4,
                            runtime_manifest=None, runtime_manifest_sha256=None,
                            gs_directory=None, gs_manifest_sha256=None, gs_conditions=None):
    """Open a reviewed worker in a dedicated directory after checking fixed files.

    The executable must already have passed the source/object prohibition audit.
    input_sha256 must cover every file read by the worker, including GS and species.
    The caller owns scientific approval, the prepared directory and its outputs.
    """
    import os
    from pathlib import Path
    import subprocess
    from .runtime import _hash

    def verify(path, expected):
        actual = _hash(path)
        if actual != expected:
            raise ValueError(f'exciting SHA256 mismatch: {path}')

    if type(threads) is not int or threads < 1:
        raise ValueError('positive integer thread count required')
    root = Path(directory).resolve(strict=True)
    program = Path(executable).resolve(strict=True)
    verify(program, executable_sha256)
    if not {'input.xml', 'STATE.OUT'} <= set(input_sha256):
        raise ValueError('fixed input.xml and STATE.OUT digests required')
    for name, digest in input_sha256.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('fixed inputs must be relative to the worker directory')
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError('fixed input is outside the worker directory')
        verify(path, digest)

    # Optional external inventories pin runtime dependencies and GS provenance.
    if (runtime_manifest is None) != (runtime_manifest_sha256 is None):
        raise ValueError('runtime manifest and digest must be provided together')
    runtime_report = None
    if runtime_manifest is not None:
        from .external_runtime import inspect_runtime
        from ._external_records import require_match
        runtime_report = inspect_runtime(runtime_manifest, runtime_manifest_sha256)
        require_match(runtime_report['files'])
        pinned = runtime_report['executable']
        if (pinned['path'] != str(program) or pinned['sha256'] != executable_sha256
                or not runtime_report['host_match'] or runtime_report['metadata']['solver'] != 'exciting'):
            raise ValueError('exciting external runtime identity differs')
        if (runtime_report['metadata']['dependency_status'] != 'declared'
                or runtime_report['metadata']['abi']['status'] != 'observed'):
            raise ValueError('exciting external runtime dependency or ABI record incomplete')
    if (gs_directory is None) != (gs_manifest_sha256 is None) or (gs_conditions is None) != (gs_directory is None):
        raise ValueError('GS directory, manifest digest and expected GS conditions must be provided together')
    if gs_directory is not None:
        from .external_gs import inspect_ground_state
        from ._external_records import require_match
        gs_report = inspect_ground_state(gs_directory, gs_manifest_sha256,
                                         expected_conditions=gs_conditions, expected_solver='exciting')
        require_match(gs_report['files'])
        metadata = gs_report['metadata']
        if not gs_report['conditions_match'] or not gs_report['solver_match']:
            raise ValueError('exciting external GS conditions or solver differ')
        if metadata['convergence']['status'] != 'converged':
            raise ValueError('exciting external GS convergence not established in record')
        if runtime_report is not None and metadata['version'] != runtime_report['metadata']['version']:
            raise ValueError('exciting GS and runtime solver versions differ')
        fixed = {entry['name']: entry['sha256'] for entry in metadata['files']
                 if entry['role'] in ('state', 'species')}
        if (not any(entry['name'] == 'STATE.OUT' and entry['role'] == 'state' for entry in metadata['files'])
                or any(input_sha256.get(name) != sha for name, sha in fixed.items())):
            raise ValueError('exciting external GS files differ from prepared worker inputs')

    env = dict(os.environ, EXCITING_SALMONPY_AJ='1', OMP_NUM_THREADS=str(threads),
               OMP_DYNAMIC='FALSE', OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    stdout_log = (root / 'salmonpy-aj.stdout.log').open('x', encoding='utf-8')
    try:
        stderr_log = (root / 'salmonpy-aj.stderr.log').open('x', encoding='utf-8')
        try:
            process = subprocess.Popen([str(program)], cwd=root, env=env, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=stderr_log, text=True,
                                       encoding='utf-8', errors='replace', bufsize=1)
        except BaseException:
            stderr_log.close()
            raise
    except BaseException:
        stdout_log.close()
        raise

    def receive():
        for line in process.stdout:
            stdout_log.write(line)
            stdout_log.flush()
            yield line

    lines = receive()

    def finish(timeout):
        process.stdin.close()
        result = Future()

        def drain():
            try:
                for _ in lines:
                    pass
                result.set_result(process.wait())
            except BaseException as error:
                result.set_exception(error)

        Thread(target=drain, name='exciting-aj-completion', daemon=True).start()
        return result.result(timeout=timeout)

    def close():
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5.)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        finally:
            process.stdin.close()
            process.stdout.close()
            stdout_log.close()
            stderr_log.close()

    return ExcitingTransport(process.stdin, lines, close, finish)

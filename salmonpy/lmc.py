"""Explicit external light/matter connections; importing never starts MPI/MDI.

The caller owns initialization, launch, human adoption records and teardown.
Protocol supplies the independently versioned framing and physical checks.
"""
from dataclasses import dataclass
from .errors import InputError
from ._lmc import (
    Declaration, PointMap, PreparedGroundState, PreparationGate,
    EndpointWireClient as EndpointConnection, EndpointCheckpoint,
    BrokerSlot, ProgramRootBroker, BrokerResponsePhase, BrokerEndpointBackend,
)
from ._lmc_checkpoint import LMCConnectionOwner, CoupledLMCCheckpoint

__all__ = (
    'Protocol', 'Declaration', 'PointMap', 'PreparedGroundState', 'PreparationGate',
    'EndpointConnection', 'EndpointCheckpoint', 'BrokerSlot', 'ProgramRootBroker',
    'BrokerResponsePhase', 'BrokerEndpointBackend', 'LMCConnectionOwner',
    'CoupledLMCCheckpoint', 'save_coupled_checkpoint', 'restore_coupled_checkpoint',
    'check_conformance_report', 'run_conformance',
)


@dataclass(frozen=True)
class Protocol:
    """Caller-supplied agreed Codec, MDI channel and report validators.

    Validators must describe the actual chosen engine and requested physics.
    Accepting a record is not physical convergence certification. No files,
    network connections, native kernels or MPI are accessed at construction.
    """
    codec_factory: object
    mdi_channel_factory: object
    validate: object
    check_actual: object
    check_setup: object
    check_drive: object

    def __post_init__(self):
        for name in ('codec_factory', 'mdi_channel_factory', 'validate',
                     'check_actual', 'check_setup', 'check_drive'):
            if not callable(getattr(self, name)):
                raise InputError('protocol requires a callable ' + name)

    def connection(self, channel, *, owner_comm):
        """Wrap an already connected channel; sends no protocol command."""
        if owner_comm is not None and owner_comm.rank != 0:
            raise InputError('only code-local rank 0 may construct the protocol connection')
        return EndpointConnection(
            self.codec_factory(channel), owner_comm=owner_comm,
            validate=self.validate, check_actual=self.check_actual,
            check_setup=self.check_setup, check_drive=self.check_drive,
        )

    def mdi_connection(self, mdi_module, handle, *, owner_comm):
        """Use a caller-accepted handle; never initialize/accept/finalize MPI."""
        if owner_comm is not None and owner_comm.rank != 0:
            raise InputError('only code-local rank 0 may own the MDI connection')
        if handle == mdi_module.MDI_COMM_NULL:
            raise InputError('an already accepted MDI handle is required')
        if mdi_module.MDI_Get_Role() != mdi_module.MDI_DRIVER:
            raise InputError('an initialized MDI DRIVER code is required')
        return self.connection(self.mdi_channel_factory(mdi_module, handle), owner_comm=owner_comm)


def save_coupled_checkpoint(stepper, *, comm, connections, storage_root, generation):
    """Collectively save fixed-layout field, LMC states and multirate history.

    connections belongs only to program rank 0; every host rank participates.
    Native uniform E/H with optional LD/PML, all response points LMC, and a new
    generation on shared storage are required by the first implementation.
    """
    from ._coupled_checkpoint import lmc_checkpoint
    return lmc_checkpoint(
        stepper, comm=comm, connections=connections, storage_root=storage_root,
        generation=generation,
    )


def restore_coupled_checkpoint(stepper, checkpoint, *, comm, connections, storage_root):
    """Collectively stage candidates and install only after all checks succeed.

    Use the same host layout and model/build. External clients must be opened
    independently by the supplied connection owners. No elapsed update is replayed.
    """
    from ._coupled_checkpoint import lmc_checkpoint
    return lmc_checkpoint(
        stepper, comm=comm, connections=connections, storage_root=storage_root,
        checkpoint=checkpoint,
    )


def check_conformance_report(document, exit_code):
    """Check checker identity/status boundary, without re-aggregating its tests.

    The independent checker owns result-schema validation and conformance
    aggregation. This checks the canonical-spec flag and status/exit consistency;
    it does not prove physical convergence or human adoption.
    """
    statuses = ('conforms', 'fails', 'incomplete', 'error')
    if type(exit_code) is not int or not 0 <= exit_code < len(statuses):
        raise InputError('conformance checker exit code must be an integer from 0 to 3')
    if not isinstance(document, dict) or document.get('format') != 'lmc-conformance-result-1':
        raise InputError('unknown or missing conformance result format')
    if document.get('spec_canonical') is not True:
        raise InputError('conformance report must use the canonical specification')
    verdict = document.get('verdict')
    if not isinstance(verdict, dict) or verdict.get('status') != statuses[exit_code]:
        raise InputError('conformance verdict.status does not match the checker exit code')
    if verdict.get('conforms') is not (exit_code == 0):
        raise InputError('conformance verdict.conforms does not match the checker exit code')
    from copy import deepcopy
    return deepcopy(document)


def run_conformance(checker, *, target, output, stage='Core', python=None):
    """Explicitly run an external checker and return (exit_code, checked report).

    Execution, not input auditing: the checker launches the target. Its initial
    fixtures support a reference Lorentz engine over MDI/TCP, not arbitrary
    TDDFT. The caller confirms the concrete target/fixture/resources first.
    No alternate-spec override, implicit MPI launch or verdict recomputation.
    The checker owns scenario deadlines, process cleanup and result publication.
    """
    from pathlib import Path
    import hashlib
    import json
    import subprocess
    import sys
    checker = Path(checker).expanduser().resolve(strict=True)
    target = Path(target).expanduser().resolve(strict=True)
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    target_sha = hashlib.sha256(target.read_bytes()).hexdigest()
    interpreter = str(python) if python is not None else sys.executable
    command = [
        interpreter, '-I', str(checker), 'run',
        '--target', str(target), '--stage', stage, '--out', str(output),
        '--python', interpreter,
    ]
    result = subprocess.run(
        command, cwd=target.parent, capture_output=True,
        text=True, encoding='utf-8', check=False,
    )
    if not output.is_file():
        from .errors import RuntimeFailure
        raise RuntimeFailure(
            'conformance checker produced no report; exit ' + str(result.returncode)
            + ': ' + result.stderr[-2000:]
        )
    with output.open(encoding='utf-8') as stream:
        document = check_conformance_report(json.load(stream), result.returncode)
    if (not isinstance(document.get('target'), dict)
            or document['target'].get('target_sha256') != target_sha
            or document.get('stage') != stage):
        raise InputError('conformance report does not match the requested target/stage')
    return result.returncode, document


def main(argv=None):
    """Explicit checker execution; importing this module never launches it."""
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    import argparse
    import json
    parser = argparse.ArgumentParser(description='Connect an external LMC conformance checker')
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('conformance', help='run target tests; not a read-only input audit')
    run.add_argument('--checker', required=True)
    run.add_argument('--target', required=True)
    run.add_argument('--out', required=True)
    run.add_argument('--stage', default='Core')
    run.add_argument('--python', help='Python interpreter with pymdi')
    args = parser.parse_args(argv)
    try:
        code, report = run_conformance(
            args.checker, target=args.target, output=args.out,
            stage=args.stage, python=args.python,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(3, str(exc) + '\n')
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    return code


if __name__ == '__main__':
    raise SystemExit(main())

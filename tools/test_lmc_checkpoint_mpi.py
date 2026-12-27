"""Manual MPMD checkpoint trial; launch host and three engines externally.

All codes share work-root. Engines are synthetic, root-only numerical models.
Extra ranks test MPI ownership, not numerical domain decomposition.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys


def run():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code', choices=('host', 'source', 'candidate', 'resumed'), required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--failure', choices=('current', 'step', 'symmetry', 'remote'), default='current')
    args = parser.parse_args()
    from mpi4py import MPI
    import mdi
    import numpy as np
    from salmonpy._lmc import EndpointWireClient, document_sha256
    if version('pymdi') != '1.4.40':
        raise ValueError('pymdi 1.4.40 required')
    world = MPI.COMM_WORLD
    role = 'DRIVER' if args.code == 'host' else 'ENGINE'
    mdi.MDI_Init(f'-role {role} -name {args.code} -method MPI')
    code = mdi.MDI_MPI_get_world_comm().Dup()
    reference = args.reference_root.resolve(strict=True)
    work = args.work_root.resolve(strict=True)
    sys.path.insert(0, str(reference / 'conformance'))
    from harness import Session, REQ, X, DT, prepare_doc, sites
    from lmc_ref.engine import ReferenceEngine
    from lmc_ref.driver import ReferenceDriver, check_prepare_report, check_setup_report
    from lmc_ref.wire import Codec, MDIChannel, COMMANDS
    import lmc_check
    local = None
    if role == 'ENGINE':
        mdi.MDI_Register_Node('@DEFAULT')
        for command in COMMANDS + ('EXIT',):
            mdi.MDI_Register_Command('@DEFAULT', command)
        state = None
        if code.rank == 0:
            handle = mdi.MDI_Accept_Communicator()
            assert mdi.MDI_Get_method(handle) == mdi.MDI_MPI
            state = ReferenceEngine(Codec(MDIChannel(mdi, handle)), str(work)).serve()
        state = code.bcast(state, root=0)
        assert state == 'CLOSED'
    elif code.rank == 0:
        validator = lmc_check.Validator(str(reference.parent / 'lmc-schema-draft'))
        def validate(doc, kind):
            return validator.validate(doc, kind) + lmc_check.semantic_errors(doc, kind)
        def actual(request, report):
            check_prepare_report(request, report, validator)
            return []
        def setup(request, report):
            check_setup_report(report, request['polarization_directions'], validator,
                               request['begin'].get('boundary_step', 0))
            return []
        def drive(request, report, values):
            return []  # Synthetic identity-symmetry reference only.
        class FaultCodec(Codec):
            def send_array(self, values, shape):
                self.array_count += 1
                return super().send_array(values, shape)
            def send_json(self, document):
                if self.fault == 'remote' and document.get('schema') == 'lmc-setup/1':
                    document = json.loads(json.dumps(document))
                    document['begin']['checkpoint_id'] = '0' * 64
                return super().send_json(document)
            def recv_json(self):
                document = super().recv_json()
                if document.get('schema') == 'lmc-setup-report/1':
                    if self.fault == 'current':
                        document['boundary_response']['charge_current_density'][0][0] = (42.).hex()
                    elif self.fault == 'step':
                        document['boundary_step'] += 1
                    elif self.fault == 'symmetry':
                        document['symmetry']['operations'][0]['translation_bohr'][0] = 1.
                return document
        clients = {}
        for _ in range(3):
            handle = mdi.MDI_Accept_Communicator()
            assert mdi.MDI_Get_method(handle) == mdi.MDI_MPI
            mdi.MDI_Send_Command('<NAME', handle)
            name = mdi.MDI_Recv(mdi.MDI_NAME_LENGTH, mdi.MDI_CHAR, handle).rstrip('\x00').strip()
            assert name in ('source', 'candidate', 'resumed') and name not in clients
            codec = FaultCodec(MDIChannel(mdi, handle))
            codec.fault = None
            codec.array_count = 0
            clients[name] = EndpointWireClient(codec, owner_comm=code, validate=validate,
                                              check_actual=actual, check_setup=setup, check_drive=drive)
        source = clients['source']
        source.declare(sites=2)
        reviewed = source.prepare(prepare_doc(str(work)))
        report = reviewed.report()
        review = dict(reviewer_label='synthetic MPI checkpoint test',
                      reviewed_at='2026-12-09T00:00:00+09:00',
                      ground_state_id=report['ground_state_id'],
                      reviewed_report_sha256=document_sha256(report), unconverged_accepted=False)
        envelope = source.accept(review, reviewed=reviewed)
        chosen = sites(2, report['ground_state_id'])
        builder = ReferenceDriver(None, str(work), REQ)
        builder.acceptance = envelope
        source.setup(builder._setup_doc(chosen, X, {
            'kind': 'start', 'initial_field': {'vector_potential': [[0., 0., 0.]] * 2},
        }, DT))
        load = {'ground_state_id': report['ground_state_id'], 'gs_files': report['gs_files']}
        control = Session(str(work))
        try:
            control.driver.declare()
            control.driver.prepare(prepare_doc(str(work), mode='load', load=load))
            control.driver.accept(review)
            control.driver.setup_start(chosen, X, DT)
            fields = [[[.001 * (step + 1), 0., 0.], [.002 * (step + 1), 0., 0.]] for step in range(8)]
            expected = [control.driver.advance(rows) for rows in fields]
            for step in range(4):
                assert np.asarray(source.advance(fields[step])).tobytes() == np.asarray(expected[step]).tobytes()
            checkpoint = source.save_checkpoint(work, 1)
            accepted = (source.next_step, json.dumps(source._last_A), json.dumps(source._last_J))
            for name in ('candidate', 'resumed'):
                target = clients[name]
                target.declare(sites=2)
                target.prepare(prepare_doc(str(work), mode='load', load=load))
                target.accept(review, reviewed=reviewed)
            failed = clients['candidate']
            failed.io.fault = args.failure
            try:
                failed.restore_checkpoint(checkpoint)
            except Exception:
                pass
            else:
                raise AssertionError('failed candidate was accepted')
            assert failed.state == 'INVALID'
            assert (source.next_step, json.dumps(source._last_A), json.dumps(source._last_J)) == accepted
            failed.status()
            failed.finalize()
            # The still-active source also continues correctly after the failed candidate.
            for step in range(4, 8):
                assert np.asarray(source.advance(fields[step])).tobytes() == np.asarray(expected[step]).tobytes()
            source.finalize()
            resumed = clients['resumed']
            resumed.restore_checkpoint(checkpoint)
            assert resumed.next_step == 4 and resumed.io.array_count == 0
            assert (json.dumps(resumed._last_A), json.dumps(resumed._last_J)) == accepted[1:]
            for step in range(4, 8):
                assert np.asarray(resumed.advance(fields[step])).tobytes() == np.asarray(expected[step]).tobytes()
            resumed.finalize()
            local = dict(failure=args.failure, checkpoint_id=checkpoint.checkpoint_id,
                         resumed_boundary=4, currents_bitwise_equal=True,
                         failed_candidate_preserves_active_state=True,
                         restore_issues_no_FIELD=True, host_world_root=world.rank)
        finally:
            control.close()
    assert not MPI.Is_finalized()
    assert code.allreduce(1, op=MPI.SUM) == code.size
    code.Free()
    assert world.allreduce(1, op=MPI.SUM) == world.size
    reports = world.gather(local, root=0)
    if world.rank == 0:
        report = dict(method='MPI', total_ranks=world.size,
                      caller_MPI_survives=True, host=next(value for value in reports if value is not None))
        (work / 'result.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(report, indent=2))
    return 0


def main():
    try:
        return run()
    except Exception:
        import traceback
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)  # Only this standalone, newly launched trial.
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

"""Manual MPI response test against root-owned queue reference engines.

Launch externally: mpiexec -n 5 python -m tools.test_lmc_response_mpi
  --reference-root PATH_TO_LMC_REFERENCE_DRAFT
Only synthetic oscillator files are used. --mdi-tcp adds real root-owned MDI
TCP engines; otherwise the reference engines use queues. No real GS runs.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile


def run():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--mdi-tcp', action='store_true', help='use installed pymdi 1.4.40 and local TCP reference children')
    args = parser.parse_args()
    from mpi4py import MPI
    import numpy as np
    from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup
    from salmonpy.material_response import MaterialBinding, ResponseSession
    from salmonpy._lmc import (BrokerSlot, ProgramRootBroker, BrokerResponsePhase,
                               BrokerEndpointBackend, PreparedGroundState, PreparationGate,
                               PointMap, LocalEndpointFactory, document_sha256)
    world = MPI.COMM_WORLD
    if world.size < 3:
        raise ValueError('launch with at least 3 MPI ranks')
    mdi = None
    port = None
    if args.mdi_tcp:
        from importlib.metadata import version
        import socket
        import mdi
        if version('pymdi') != '1.4.40':
            raise ValueError('MDI mode requires pymdi 1.4.40')
        if world.rank == 0:
            with socket.socket() as reserved:
                reserved.bind(('127.0.0.1', 0))
                port = reserved.getsockname()[1]
        port = world.bcast(port, root=0)
        # The caller already owns MPI. Every host rank initializes MDI; only its
        # code-local rank zero subsequently owns and uses external wire handles.
        mdi.MDI_Init(f'-role DRIVER -name salmonpy -method TCP -port {port}')
        code = mdi.MDI_MPI_get_world_comm().Dup()
    else:
        code = world.Split(0, key=world.size - 1 - world.rank)
    field_ranks = (0, 3) if code.size == 4 else (0,)
    left_ranks = tuple(range(1, code.size, 2)) if code.size >= 5 else (1,)
    right_ranks = tuple(range(2, code.size, 2)) if code.size >= 5 else (2,)
    plan = ParallelPlan((SolverGroup('field', field_ranks, role='field'),
                         SolverGroup('left', left_ranks, point_ids=(10, 30, 40)),
                         SolverGroup('right', right_ranks, point_ids=(20,))))
    slots = (BrokerSlot('left', 'a', left_ranks[0], (10, 30)),
             BrokerSlot('left', 'b', left_ranks[0], (40,)),
             BrokerSlot('right', 'c', right_ranks[0], (20,)))
    if code.rank == 0:
        sys.path.insert(0, str(args.reference_root.resolve() / 'conformance'))
        from harness import Session, PARAMS, REQ, prepare_doc, sites, X, DT
        from lmc_ref.driver import ReferenceDriver, check_prepare_report, check_setup_report
        import lmc_check
    class TCPReferenceSession:
        """Fixture facade: use the SALMONpy wire client, not ReferenceDriver IO."""
        def __init__(self, work, reviewed, count):
            import subprocess
            from lmc_ref.wire import Codec, MDIChannel
            from salmonpy._lmc import EndpointWireClient
            self.log = (work / 'tcp-engine.stderr.log').open('w', encoding='utf-8')
            self.process = subprocess.Popen(
                [sys.executable, '-m', 'lmc_ref.mdi_engine_main', '--workdir', str(work),
                 '-mdi', f'-role ENGINE -name reference -method TCP -hostname localhost -port {port}'],
                cwd=args.reference_root.resolve(), stdout=subprocess.DEVNULL, stderr=self.log,
            )
            comm = mdi.MDI_Accept_Communicator()
            channel = MDIChannel(mdi, comm)
            self.force_repeat = False
            self._replace_next = False
            send_command = channel.send_command
            send_ints = channel.send_ints
            def command(value):
                self._replace_next = self.force_repeat and value == '>LMC_FIELD'
                return send_command(value)
            def integers(values):
                if self._replace_next:
                    self._replace_next = False
                    return send_ints([0])
                return send_ints(values)
            channel.send_command = command
            channel.send_ints = integers
            self.validator = lmc_check.Validator(str(args.reference_root.resolve().parent / 'lmc-schema-draft'))
            def validate(doc, kind):
                return self.validator.validate(doc, kind) + lmc_check.semantic_errors(doc, kind)
            def actual(request, report):
                check_prepare_report(request, report, self.validator)
                return []
            def setup(request, report):
                check_setup_report(report, request['polarization_directions'], self.validator, 0)
                return []
            def drive(request, report, values):
                identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
                return [] if all(op['rotation'] == identity for op in report['symmetry']['operations']) else ['test requires identity rotations']
            self.endpoint = EndpointWireClient(Codec(channel), owner_comm=code, validate=validate,
                                               check_actual=actual, check_setup=setup, check_drive=drive)
            self.driver = self
            self.reviewed = reviewed
            self.count = count
            self.setup_doc = None
        def declare(self):
            self.endpoint.declare(sites=self.count)
        def prepare(self, request):
            return self.endpoint.prepare(request).report()
        def accept(self, review):
            return self.endpoint.accept(review, reviewed=self.reviewed)
        def setup_start(self, chosen, directions, dt):
            builder = ReferenceDriver(None, '', REQ)
            builder.acceptance = self.endpoint.gate.acceptance()
            self.setup_doc = builder._setup_doc(chosen, directions, {'kind': 'start', 'initial_field': {'vector_potential': [[0., 0., 0.]] * len(chosen)}}, dt)
            return self.endpoint.setup(self.setup_doc)
        def advance(self, values):
            return self.endpoint.advance(values)
        def status(self):
            return self.endpoint.status()
        def close(self):
            self.endpoint.finalize()
            assert self.process.wait(timeout=10) == 0
            self.log.close()

    dt = .02
    records = []
    cases = [('engine-error', 0), ('engine-error', 1), ('engine-error', 2), ('bad-metadata', 1)]
    if args.mdi_tcp:
        cases.append(('wire-step-error', 1))
    for mode in ('plain', 'coalesced'):
        for failure_kind, fail_slot in cases:
            context = ParallelContext.create(code, plan)
            remote = {}
            temporary = []
            calls = []
            def make_handler(index, slot):
                def handler(operation, step, points, payload):
                    if operation == 'setup':
                        temp = tempfile.TemporaryDirectory(prefix='salmonpy-lmc-mpi-reference-')
                        temporary.append(temp)
                        work = Path(temp.name)
                        parameters = dict(PARAMS, omega0=PARAMS['omega0'] + .01 * index)
                        (work / 'oscillator.json').write_text(json.dumps(parameters), encoding='utf-8')
                        def validated(client, request, report):
                            validator = client.driver.validator
                            def validate(doc, kind):
                                return validator.validate(doc, kind) + lmc_check.semantic_errors(doc, kind)
                            def actual(request, report):
                                check_prepare_report(request, report, validator)
                                return []
                            return PreparedGroundState.read(request, report, validate=validate, check_actual=actual)
                        prepare = Session(str(work))
                        prepare.driver.declare()
                        request = prepare_doc(str(work))
                        report = prepare.driver.prepare(request)
                        reviewed = validated(prepare, request, report)
                        review = prepare.driver.review_record(report, 'synthetic-test-operator', '2026-12-09T00:00:00+09:00')
                        prepare.close()
                        load = {'ground_state_id': report['ground_state_id'], 'gs_files': report['gs_files']}
                        client = TCPReferenceSession(work, reviewed, len(points)) if args.mdi_tcp else Session(str(work))
                        client.driver.declare()
                        request = prepare_doc(str(work), mode='load', load=load)
                        loaded = validated(client, request, client.driver.prepare(request))
                        gate = PreparationGate(loaded)
                        gate.accept(review, reviewed=reviewed,
                                    validate=lambda doc, kind: client.driver.validator.validate(doc, kind),
                                    send_accept=lambda envelope: client.driver.accept(envelope['review']))
                        chosen = sites(len(points), report['ground_state_id'])
                        gate.setup(client.driver.setup_start, chosen, X, dt)
                        mapping = PointMap.create(points, tuple(site['id'] for site in chosen),
                                                  cell_volumes=(report['actual']['cell_volume_bohr3'],) * len(points),
                                                  field_volumes=(8000.,) * len(points))
                        factory = LocalEndpointFactory(gate, mapping, dt=dt, advance=client.driver.advance,
                                                       setup_request=client.driver.setup_doc,
                                                       validate=lambda doc, kind: client.driver.validator.validate(doc, kind))
                        control = Session(str(work))
                        control.driver.declare()
                        control.driver.prepare(prepare_doc(str(work), mode='load', load=load))
                        control.driver.accept(review)
                        control.driver.setup_start(chosen, X, dt)
                        remote[slot.key] = (factory, client, control)
                        return dict(point_ids=points, dt=dt, step=0,
                                    current=factory._initial_current.tolist(),
                                    identity=document_sha256(gate.acceptance()))
                    factory, client, control = remote[slot.key]
                    if operation == 'advance':
                        calls.append((index, step))
                        if step == 4 and index == fail_slot and failure_kind == 'engine-error':
                            raise RuntimeError('injected reference engine failure')
                        if step == 4 and index == fail_slot and failure_kind == 'wire-step-error':
                            client.force_repeat = True
                        result = factory.step_group(points, payload['A_over_c'])
                        reported_step = step + 2 if step == 4 and index == fail_slot and failure_kind == 'bad-metadata' else step + 1
                        return dict(point_ids=points, step=reported_step, current=result.tolist())
                    if operation == 'status':
                        return client.driver.status()[1]
                    if operation == 'finalize':
                        factory.close()
                        client.close()
                        control.close()
                        assert (client.process.poll() is not None if args.mdi_tcp else not client.thread.is_alive())
                        assert not control.thread.is_alive()
                        return {'closed': True}
                    raise ValueError('unexpected test operation')
                return handler
            handlers = {slot.key: make_handler(i, slot) for i, slot in enumerate(slots)} if code.rank == 0 else None
            broker = ProgramRootBroker(code, slots, handlers=handlers)
            owned = {slot.key: {} for slot in slots if slot.owner == code.rank}
            initial = broker.exchange('setup', 0, owned)
            phase = BrokerResponsePhase.create(context, broker, dt=dt, setup_results=initial)
            bindings = {}
            for slot in slots:
                binding = MaterialBinding(slot.binding, phase.provider(slot.key), BrokerEndpointBackend())
                bindings.update({point: binding for point in slot.point_ids})
            response = ResponseSession(context, bindings, dt=dt, response_phase=phase,
                                       execution_mode='performance' if mode == 'coalesced' else 'checked')
            assert response.step_index == 0
            assert all(value == [0., 0., 0.] for value in response.initial_current.values())
            def advance(A):
                return response.step(A) if mode == 'plain' else response._step_from_field(A, None)
            for step in range(4):
                drive = np.array([[1e-5 * (point + 1) * (step + 1), 0., 0.] for point in plan.point_ids])
                result = advance(drive if context.group.role == 'field' and context.is_leader else None)
                if code.rank == 0:
                    expected = np.empty_like(drive)
                    for slot in slots:
                        factory, _, control = remote[slot.key]
                        indices = [plan.point_ids.index(point) for point in slot.point_ids]
                        expected[indices] = control.driver.advance((drive[indices] * factory.speed_of_light).tolist())
                    assert result.dtype == expected.dtype == np.dtype('float64')
                    assert result.tobytes() == expected.tobytes(), 'reference currents differ in float64 bytes'
                assert response.step_index == step + 1
            before_A = response._A.copy()
            before_J = {key: factory._current.copy() for key, factory in phase.factories.items()}
            rejected = False
            try:
                advance(drive if context.group.role == 'field' and context.is_leader else None)
            except ValueError:
                rejected = True
            assert all(code.allgather(rejected))
            assert response.failed and response.step_index == 4
            np.testing.assert_array_equal(response._A, before_A)
            for key, value in before_J.items():
                np.testing.assert_array_equal(phase.factories[key]._current, value)
            rejected = False
            try:
                advance(drive if context.group.role == 'field' and context.is_leader else None)
            except ValueError:
                rejected = True
            assert all(code.allgather(rejected))
            if code.rank == 0:
                expected_calls = list(range(fail_slot + 1)) if failure_kind in ('engine-error', 'wire-step-error') else list(range(len(slots)))
                assert [index for index, step in calls if step == 4] == expected_calls
            response.close()
            broker.exchange('status', 4, owned)
            broker.exchange('finalize', 4, owned)
            broker.close()
            context.close()
            if code.rank == 0:
                for temp in temporary:
                    temp.cleanup()
            assert code.allreduce(1, op=MPI.SUM) == code.size
            records.append(dict(mode=mode, failure_kind=failure_kind, failed_slot=fail_slot, currents_bitwise_equal=True,
                                accepted_local_state_preserved=True, all_ranks_rejected=True))
    code.Free()
    assert world.allreduce(1, op=MPI.SUM) == world.size
    if world.rank == 0:
        print(json.dumps(dict(ranks=world.size, scenarios=records, caller_MPI_survives=True,
                              field_ranks=field_ranks, left_ranks=left_ranks, right_ranks=right_ranks,
                              transport='MPI broker plus root-owned MDI TCP reference engines' if args.mdi_tcp else 'MPI broker plus root-owned queue reference engines', MDI_tested=args.mdi_tcp,
                              pymdi=version('pymdi') if args.mdi_tcp else None), indent=2))
    return 0


def main():
    try:
        return run()
    except Exception:
        import traceback
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)  # This standalone manual test job only.
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

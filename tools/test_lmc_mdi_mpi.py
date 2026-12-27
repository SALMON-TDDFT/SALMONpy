"""Manual MPMD MDI-MPI fixture. The external launcher starts every code.

Use three applications of this module with --code engine-a, host, engine-b.
All receive the same --reference-root/--work-root/mode/failure options.
The engine model is a root-only synthetic oscillator; extra engine ranks test
code ownership/lifetime, not a parallel electronic solver. No real GS runs.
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
    parser.add_argument('--code', choices=('host', 'engine-a', 'engine-b'), required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--mode', choices=('plain', 'coalesced'), default='coalesced')
    parser.add_argument('--failure', choices=('none', 'engine', 'nonfinite', 'wire-step', 'bad-metadata'), default='none')
    parser.add_argument('--failed-engine', choices=('engine-a', 'engine-b'), default='engine-b')
    args = parser.parse_args()
    reference = args.reference_root.resolve(strict=True)
    work = args.work_root.resolve(strict=True)
    if version('pymdi') != '1.4.40':
        raise ValueError('this manual binding test requires pymdi 1.4.40')
    # Every code owns MPI before MDI initialization. Never let MDI initialize or
    # finalize MPI implicitly, and never spawn another MPI launcher here.
    from mpi4py import MPI
    import mdi
    import numpy as np
    world = MPI.COMM_WORLD
    role = 'DRIVER' if args.code == 'host' else 'ENGINE'
    mdi.MDI_Init(f'-role {role} -name {args.code} -method MPI')
    code = mdi.MDI_MPI_get_world_comm().Dup()
    sys.path.insert(0, str(reference / 'conformance'))
    from harness import Session, REQ, X, prepare_doc, sites
    from lmc_ref.driver import ReferenceDriver, check_prepare_report, check_setup_report
    from lmc_ref.engine import ReferenceEngine
    from lmc_ref.wire import COMMANDS, Codec, MDIChannel
    import lmc_check
    local_report = None
    steps, dt = 4, .02

    if role == 'ENGINE':
        for node_command in ('@DEFAULT',):
            mdi.MDI_Register_Node(node_command)
        for command in COMMANDS + ('EXIT',):
            mdi.MDI_Register_Command('@DEFAULT', command)
        state = None
        if code.rank == 0:
            handle = mdi.MDI_Accept_Communicator()
            assert mdi.MDI_Get_method(handle) == mdi.MDI_MPI
            hooks = {}
            if args.code == args.failed_engine:
                if args.failure == 'engine':
                    hooks['fail_at_step'] = steps
                elif args.failure == 'nonfinite':
                    hooks['nan_response_at'] = steps
            engine = ReferenceEngine(Codec(MDIChannel(mdi, handle)), str(work / args.code), hooks)
            state = engine.serve()
        state = code.bcast(state, root=0)
        assert state == 'CLOSED'
        assert not MPI.Is_finalized()
        assert code.allreduce(1, op=MPI.SUM) == code.size
        if code.rank == 0:
            local_report = dict(code=args.code, ranks=code.size, final_state=state,
                                code_MPI_survives=True, numerical_model='root-only oscillator')
    else:
        from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup
        from salmonpy.material_response import MaterialBinding, ResponseSession
        from salmonpy._lmc import (BrokerSlot, ProgramRootBroker, BrokerResponsePhase,
                                   BrokerEndpointBackend, EndpointWireClient, PointMap,
                                   LocalEndpointFactory, document_sha256)
        if code.size < 3:
            raise ValueError('host requires at least 3 code-local ranks')
        field = (0, 3) if code.size == 4 else (0,)
        left = tuple(range(1, code.size, 2)) if code.size >= 5 else (1,)
        right = tuple(range(2, code.size, 2)) if code.size >= 5 else (2,)
        plan = ParallelPlan((SolverGroup('field', field, role='field'),
                             SolverGroup('left', left, point_ids=(10, 30)),
                             SolverGroup('right', right, point_ids=(20,))))
        slots = (BrokerSlot('left', 'engine-a', left[0], (10, 30)),
                 BrokerSlot('right', 'engine-b', right[0], (20,)))
        context = ParallelContext.create(code, plan)
        remote = {}
        channels = {}
        calls = []
        if code.rank == 0:
            # Bind by the MDI peer name, not by acceptance order or world rank.
            for _ in slots:
                handle = mdi.MDI_Accept_Communicator()
                if handle == mdi.MDI_COMM_NULL:
                    raise ValueError('missing externally launched engine')
                assert mdi.MDI_Get_method(handle) == mdi.MDI_MPI
                mdi.MDI_Send_Command('<NAME', handle)
                name = mdi.MDI_Recv(mdi.MDI_NAME_LENGTH, mdi.MDI_CHAR, handle).rstrip('\x00').strip()
                if name not in ('engine-a', 'engine-b') or name in channels:
                    raise ValueError('unexpected or duplicate MDI peer name')
                channels[name] = MDIChannel(mdi, handle)
            assert set(channels) == {'engine-a', 'engine-b'}

        def make_handler(slot):
            def handler(operation, step, point_ids, payload):
                name = slot.binding
                if operation == 'setup':
                    directory = work / name
                    validator = lmc_check.Validator(str(reference.parent / 'lmc-schema-draft'))
                    def validate(doc, kind):
                        return validator.validate(doc, kind) + lmc_check.semantic_errors(doc, kind)
                    def actual(request, report):
                        check_prepare_report(request, report, validator)
                        return []
                    def setup(request, report):
                        check_setup_report(report, request['polarization_directions'], validator, 0)
                        return []
                    def drive(request, report, values):
                        identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
                        return [] if all(op['rotation'] == identity for op in report['symmetry']['operations']) else ['test requires identity rotations']
                    client = EndpointWireClient(Codec(channels[name]), owner_comm=code,
                                                validate=validate, check_actual=actual,
                                                check_setup=setup, check_drive=drive)
                    client.declare(sites=len(point_ids))
                    reviewed = client.prepare(prepare_doc(str(directory)))
                    report = reviewed.report()
                    review = dict(reviewer_label='synthetic-MDI-MPI-operator',
                                  reviewed_at='2026-12-09T00:00:00+09:00',
                                  ground_state_id=report['ground_state_id'],
                                  reviewed_report_sha256=document_sha256(report), unconverged_accepted=False)
                    envelope = client.accept(review, reviewed=reviewed)
                    chosen = sites(len(point_ids), report['ground_state_id'])
                    builder = ReferenceDriver(None, str(directory), REQ)
                    builder.acceptance = envelope
                    request = builder._setup_doc(chosen, X, {'kind': 'start', 'initial_field': {'vector_potential': [[0., 0., 0.]] * len(point_ids)}}, dt)
                    client.setup(request)
                    mapping = PointMap.create(point_ids, tuple(site['id'] for site in chosen),
                                              cell_volumes=(report['actual']['cell_volume_bohr3'],) * len(point_ids),
                                              field_volumes=(8000.,) * len(point_ids))
                    factory = LocalEndpointFactory(client.gate, mapping, dt=dt, advance=client.advance,
                                                   setup_request=client.setup_request, validate=validate)
                    control = Session(str(directory))
                    control.driver.declare()
                    control.driver.prepare(prepare_doc(str(directory), mode='load', load={
                        'ground_state_id': report['ground_state_id'], 'gs_files': report['gs_files']}))
                    control.driver.accept(review)
                    control.driver.setup_start(chosen, X, dt)
                    remote[name] = (factory, client, control)
                    return dict(identity=document_sha256(envelope), dt=dt, step=0,
                                point_ids=point_ids, current=factory._initial_current.tolist())
                factory, client, control = remote[name]
                if operation == 'advance':
                    calls.append((name, step))
                    if args.failure == 'wire-step' and name == args.failed_engine and step == steps:
                        channel = channels[name]
                        send_command, send_ints = channel.send_command, channel.send_ints
                        pending = [False]
                        def command(value):
                            pending[0] = value == '>LMC_FIELD'
                            return send_command(value)
                        def integers(values):
                            if pending[0]:
                                pending[0] = False
                                return send_ints([0])
                            return send_ints(values)
                        channel.send_command, channel.send_ints = command, integers
                    current = factory.step_group(point_ids, payload['A_over_c'])
                    returned = step + 2 if args.failure == 'bad-metadata' and name == args.failed_engine and step == steps else step + 1
                    return dict(point_ids=point_ids, step=returned, current=current.tolist())
                if operation == 'status':
                    status, info = client.status()
                    return dict(code=status, state=info['state'], client_state=client.state,
                                client_step=client.next_step)
                if operation == 'finalize':
                    factory.close()
                    client.finalize()
                    control.close()
                    assert not control.thread.is_alive()
                    return {'closed': True}
                raise ValueError('unexpected fixture operation')
            return handler

        handlers = {slot.key: make_handler(slot) for slot in slots} if code.rank == 0 else None
        broker = ProgramRootBroker.from_mdi(mdi, slots, handlers=handlers)
        owned = {slot.key: {} for slot in slots if slot.owner == code.rank}
        initial = broker.exchange('setup', 0, owned)
        phase = BrokerResponsePhase.create(context, broker, dt=dt, setup_results=initial)
        bindings = {}
        for slot in slots:
            binding = MaterialBinding(slot.binding, phase.provider(slot.key), BrokerEndpointBackend())
            bindings.update({point: binding for point in slot.point_ids})
        response = ResponseSession(context, bindings, dt=dt, response_phase=phase,
                                   execution_mode='performance' if args.mode == 'coalesced' else 'checked')
        def advance(A):
            return response.step(A) if args.mode == 'plain' else response._step_from_field(A, None)
        for step in range(steps):
            A = np.array([[1e-5 * (point + 1) * (step + 1), 0., 0.] for point in plan.point_ids])
            result = advance(A if context.group.role == 'field' and context.is_leader else None)
            if code.rank == 0:
                expected = np.empty_like(A)
                for slot in slots:
                    factory, _, control = remote[slot.binding]
                    rows = [plan.point_ids.index(point) for point in slot.point_ids]
                    expected[rows] = control.driver.advance((A[rows] * factory.speed_of_light).tolist())
                assert result.tobytes() == expected.tobytes(), 'reference current bytes differ'
            assert response.step_index == step + 1
        preserved = None
        rejected_on_all = None
        if args.failure != 'none':
            old_A = response._A.copy()
            old_J = {key: factory._current.copy() for key, factory in phase.factories.items()}
            rejected = False
            try:
                advance(A if context.group.role == 'field' and context.is_leader else None)
            except ValueError:
                rejected = True
            rejected_on_all = all(code.allgather(rejected))
            assert rejected_on_all and response.failed and response.step_index == steps
            assert response._A.tobytes() == old_A.tobytes()
            for key, current in old_J.items():
                assert phase.factories[key]._current.tobytes() == current.tobytes()
            preserved = True
            if code.rank == 0:
                factory, client, _ = remote[args.failed_engine]
                if args.failure in ('engine', 'nonfinite', 'wire-step'):
                    assert client.state == 'INVALID' and client.next_step == steps
                    assert factory.step_index == steps
                issued = [name for name, step in calls if step == steps]
                expected = ['engine-a', 'engine-b'] if args.failure == 'bad-metadata' or args.failed_engine == 'engine-b' else ['engine-a']
                assert issued == expected
            rejected = False
            try:
                advance(A if context.group.role == 'field' and context.is_leader else None)
            except ValueError:
                rejected = True
            assert all(code.allgather(rejected))
            if code.rank == 0:
                assert [name for name, step in calls if step == steps] == expected
        response.close()
        statuses = broker.exchange('status', steps, owned)
        gathered = code.gather(statuses, root=0)  # Final diagnostics only.
        broker.exchange('finalize', steps, owned)
        broker.close()
        context.close()
        assert not MPI.Is_finalized()
        assert code.allreduce(1, op=MPI.SUM) == code.size
        if code.rank == 0:
            local_report = dict(code='host', ranks=code.size, world_root=world.rank,
                                mode=args.mode, failure=args.failure, failed_engine=args.failed_engine,
                                currents_bitwise_equal=True, accepted_local_state_preserved=preserved,
                                all_host_ranks_rejected=rejected_on_all, caller_MPI_survives=True,
                                peer_status={str(key): value for group in gathered for key, value in group.items()})
    code.Free()
    # Deliberately use the caller's full world only after every code has exited
    # its protocol loop. No driver computation uses it as a host communicator.
    assert not MPI.Is_finalized()
    assert world.allreduce(1, op=MPI.SUM) == world.size
    reports = world.gather(local_report, root=0)
    if world.rank == 0:
        print(json.dumps(dict(method='MPI', pymdi=version('pymdi'), total_ranks=world.size,
                              caller_world_MPI_survives=True,
                              codes=[item for item in reports if item is not None]), indent=2))
    return 0


def main():
    try:
        return run()
    except Exception:
        import traceback
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)  # Standalone manual fixture job only.
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

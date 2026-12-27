"""Manual native E/H + LD + two real MDI/TCP endpoint generation test.

Launch externally with 3 or 4 host MPI ranks; external synthetic reference child
processes use TCP, one thread each. No electronic GS or builds are performed.
"""
import argparse
import ctypes as c
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import socket
import subprocess
import sys


def run():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', required=True, type=Path)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--work-root', required=True, type=Path)
    parser.add_argument('--resume-only', action='store_true')
    args = parser.parse_args()
    from mpi4py import MPI
    import mdi
    import numpy as np
    from salmonpy._lmc import EndpointWireClient, document_sha256, BrokerSlot, ProgramRootBroker, BrokerResponsePhase, BrokerEndpointBackend
    from salmonpy._lmc_checkpoint import LMCConnectionOwner
    from salmonpy._coupled_checkpoint import lmc_checkpoint as coupled_checkpoint
    from salmonpy.distributed import ParallelPlan, SolverGroup, ParallelContext
    from salmonpy.material_response import ResponseSession, MaterialBinding
    from salmonpy.coupled import NativeEHField, FieldSubcycledStepper
    from salmonpy.fdtd import FDTD, PlaneWave
    from salmonpy.fields import AcosPulse
    from salmonpy.geometry import Grid, Geometry, Shape
    from salmonpy.ld import LorentzDrude
    world = MPI.COMM_WORLD
    if world.size not in (3, 4) or version('pymdi') != '1.4.40':
        raise ValueError('requires 3/4 host ranks and pymdi 1.4.40')
    work = args.work_root.resolve()
    if world.rank == 0 and not args.resume_only:
        work.mkdir(parents=True, exist_ok=False)
    world.bcast(str(work), root=0)
    reference = args.reference_root.resolve(strict=True)
    sys.path.insert(0, str(reference / 'conformance'))
    from harness import REQ, X, PARAMS, prepare_doc, sites
    from lmc_ref.driver import ReferenceDriver, check_prepare_report, check_setup_report
    from lmc_ref.wire import Codec, MDIChannel
    import lmc_check
    port = None
    if world.rank == 0:
        with socket.socket() as reserved:
            reserved.bind(('127.0.0.1', 0))
            port = reserved.getsockname()[1]
    port = world.bcast(port, root=0)
    mdi.MDI_Init(f'-role DRIVER -name coupled-test -method TCP -port {port}')
    code = mdi.MDI_MPI_get_world_comm().Dup()
    fields = world.size - 2
    plan = ParallelPlan((SolverGroup('field', tuple(range(fields)), role='field'),
                         SolverGroup('left', (fields,), point_ids=(10,)),
                         SolverGroup('right', (fields + 1,), point_ids=(20,))))
    slots = (BrokerSlot('left', 'a', fields, (10,)), BrokerSlot('right', 'b', fields + 1, (20,)))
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
        return []  # Reference fixture has identity symmetry only.
    children = []
    fault = None
    serial = 0
    dt = .008
    steps = 48
    split = 37
    field_steps = 4
    connections = {}
    def connect(directory, reviewed=None, review=None, fail=False):
        nonlocal serial
        serial += 1
        label = f'{directory.name}-' + ('fresh-job-' if args.resume_only else '') + str(serial)
        log = (directory / (label + '.stderr.log')).open('w', encoding='utf-8')
        child = subprocess.Popen([
            sys.executable, '-m', 'lmc_ref.mdi_engine_main', '--workdir', str(directory),
            '-mdi', f'-role ENGINE -name {label} -method TCP -hostname localhost -port {port}',
        ], cwd=reference, stdout=subprocess.DEVNULL, stderr=log)
        children.append((child, log))
        class FixtureCodec(Codec):
            def recv_json(self):
                document = super().recv_json()
                if fail and document.get('schema') == 'lmc-setup-report/1':
                    document['boundary_response']['charge_current_density'][0][0] = (42.).hex()
                return document
        handle = mdi.MDI_Accept_Communicator()
        client = EndpointWireClient(FixtureCodec(MDIChannel(mdi, handle)), owner_comm=code,
                                    validate=validate, check_actual=actual, check_setup=setup, check_drive=drive)
        try:
            client.declare(sites=1)
            if reviewed is None and args.resume_only:
                from salmonpy._lmc import PreparedGroundState
                admission = json.loads((directory / 'admission.json').read_text(encoding='utf-8'))
                reviewed = PreparedGroundState.read(admission['request'], admission['report'],
                                                     validate=validate, check_actual=actual)
                review = admission['review']
            if reviewed is None:
                reviewed = client.prepare(prepare_doc(str(directory)))
                review = dict(reviewer_label='synthetic coupled trial', reviewed_at='2026-12-09T00:00:00+09:00',
                              ground_state_id=reviewed.report()['ground_state_id'],
                              reviewed_report_sha256=document_sha256(reviewed.report()), unconverged_accepted=False)
            else:
                client.prepare(prepare_doc(str(directory), mode='load', load={
                    'ground_state_id': review['ground_state_id'], 'gs_files': reviewed.report()['gs_files'],
                }))
            if not args.resume_only and serial <= 2:
                (directory / 'admission.json').write_text(json.dumps(dict(
                    request=json.loads(reviewed._request_json), report=reviewed.report(), review=review,
                )), encoding='utf-8')
            client.accept(review, reviewed=reviewed)
            return client, reviewed, review
        except BaseException:
            client.finalize()
            raise
    if code.rank == 0:
        for index, slot in enumerate(slots):
            directory = work / slot.binding
            if not args.resume_only:
                directory.mkdir()
                (directory / 'oscillator.json').write_text(json.dumps(dict(PARAMS, omega0=.3 + .1 * index)), encoding='utf-8')
            client, reviewed, review = connect(directory)
            builder = ReferenceDriver(None, str(directory), REQ)
            builder.acceptance = client.gate.acceptance()
            chosen = sites(1, review['ground_state_id'])
            chosen[0]['representative_volume_bohr3'] = 8.
            chosen[0]['position_bohr'] = [-2. + 2. * index, 0., 0.]
            client.setup(builder._setup_doc(chosen, X, {
                'kind': 'start', 'initial_field': {'vector_potential': [[0., 0., 0.]]},
            }, dt))
            def opener(directory=directory, reviewed=reviewed, review=review, key=slot.key):
                return connect(directory, reviewed, review, fail=fault == 'remote' and key == slots[-1].key)[0]
            connections[slot.key] = LMCConnectionOwner(client, point_ids=slot.point_ids,
                                                       engine_root=directory, open_candidate=opener)
    context = ParallelContext.create(code, plan)
    field = response = broker = None
    frames = []
    try:
        handlers = None
        if code.rank == 0:
            handlers = {key: owner.response for key, owner in connections.items()}
        broker = ProgramRootBroker.from_mdi(mdi, slots, handlers=handlers)
        initial = broker.exchange('setup', 0, {slot.key: {} for slot in slots if slot.owner == code.rank})
        phase = BrokerResponsePhase.create(context, broker, dt=dt, setup_results=initial)
        bindings = {point: MaterialBinding(slot.binding, phase.provider(slot.key), BrokerEndpointBackend())
                    for slot in slots for point in slot.point_ids}
        response = ResponseSession(context, bindings, dt=dt, response_phase=phase)
        if context.group.role == 'field':
            calculation = FDTD(Geometry(Grid((40, 40, 40), (2., 2., 2.)),
                                        (Shape('box', (4., 6., 6.), (8., 0., 0.)),)),
                               (LorentzDrude(plasma_frequency=.4, strength=[1.], resonance=[.5], damping=[.01]),),
                               dt / field_steps, steps * field_steps,
                               source=PlaneWave(AcosPulse(1e-4, 5., .08), 0, -8.))
            field = NativeEHField(context, calculation, args.build, work / ('fresh-field' if args.resume_only else 'field'),
                                  points={10: (19, 20, 20), 20: (20, 20, 20)}, grid=(fields, 1, 1))
        coupled = FieldSubcycledStepper(response, field, field_steps=field_steps,
                                       initial_current=response.initial_current)
        diagnostic_index = 0
        def diagnostics():
            nonlocal diagnostic_index
            diagnostic_index += 1
            result = {
                'step': coupled.step_index,
                'A': response._A.tobytes().hex(),
                'history': coupled.export_history(),
                'factories': {str(key): [factory._A.tobytes().hex(), factory._current.tobytes().hex()]
                              for key, factory in phase.factories.items()},
            }
            if field is not None:
                from salmonpy.api import _bind_field_operations
                _bind_field_operations(field.lib, ('sp_eh_checkpoint',))
                path = work / (('fresh-' if args.resume_only else '') + f'diagnostic-{code.rank}-{diagnostic_index}.bin')
                assert field._call(field.lib.sp_eh_checkpoint, str(path).encode(), 0) == 0
                result['field_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                result['stream_sha256'] = {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(field.directory.glob('*.data'))
                }
            return json.dumps(result, sort_keys=True)
        if args.resume_only:
            from salmonpy._lmc_checkpoint import CoupledLMCCheckpoint
            assert coupled.step_index == response.step_index == 0
            saved = CoupledLMCCheckpoint(**json.loads((work / 'combined-checkpoint.json').read_text(encoding='utf-8')))
            coupled_checkpoint(coupled, comm=code, connections=connections,
                               storage_root=work, checkpoint=saved)
            assert coupled.step_index == response.step_index == split
            expected_frames = (json.loads((work / f'control-frames-rank-{code.rank}.json').read_text(encoding='utf-8'))
                               if field is not None else None)
            for index, frame in enumerate(coupled.iter_steps(steps - split)):
                if field is not None:
                    for key, value in frame.items():
                        expected = expected_frames[index][key]
                        if isinstance(value, np.ndarray):
                            assert value.tobytes() == np.asarray(expected, dtype=value.dtype).tobytes(), key
                        else:
                            assert value == expected, key
            expected = (work / f'expected-rank-{code.rank}.json').read_text(encoding='utf-8')
            assert diagnostics() == expected
            if code.rank == 0:
                report = dict(host_ranks=code.size, fresh_host_processes=True, GS_mode='load',
                              replay_steps=0, restored_boundary=split, continuous_bitwise_equal=True)
                (work / 'fresh-job-result.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
                print(json.dumps(report, indent=2), flush=True)
            return 0
        for _ in coupled.iter_steps(split):
            pass
        saved = coupled_checkpoint(coupled, comm=code, connections=connections, storage_root=work, generation=1)
        for frame in coupled.iter_steps(steps - split):
            if field is not None:
                frames.append(frame)
        if field is not None:
            assert any(np.any(frame['J_charge']) for frame in frames), 'fixture must drive nonzero material response'
        baseline = diagnostics()
        (work / f'expected-rank-{code.rank}.json').write_text(baseline, encoding='utf-8')
        if code.rank == 0:
            from dataclasses import asdict
            (work / 'combined-checkpoint.json').write_text(json.dumps(asdict(saved)), encoding='utf-8')
        if field is not None:
            (work / f'control-frames-rank-{code.rank}.json').write_text(json.dumps([
                {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in frame.items()}
                for frame in frames
            ]), encoding='utf-8')
        rejected = []
        for failure in ('remote', 'field', 'material'):
            fault = failure
            def inject():
                if ((failure == 'field' and code.rank == fields - 1)
                        or (failure == 'material' and code.rank == code.size - 1)):
                    raise ValueError('injected staged candidate failure')
            try:
                coupled_checkpoint(coupled, comm=code, connections=connections, storage_root=work,
                                   checkpoint=saved, after_stage=inject)
            except ValueError:
                pass
            else:
                raise AssertionError('injected restoration succeeded')
            assert diagnostics() == baseline
            assert not broker.failed and not response.failed
            rejected.append(failure)
        fault = None
        # An incomplete newer generation must not replace the completed one.
        def fail_publish():
            raise ValueError('injected before combined manifest publication')
        try:
            coupled_checkpoint(coupled, comm=code, connections=connections, storage_root=work,
                               generation=2, before_publish=fail_publish)
        except ValueError:
            pass
        else:
            raise AssertionError('injected save succeeded')
        assert not (work / 'coupled-gen-0002/manifest.json').exists()
        assert diagnostics() == baseline
        saved.read()
        restored = coupled_checkpoint(coupled, comm=code, connections=connections, storage_root=work,
                                      checkpoint=saved)
        assert restored == split and response.step_index == split and coupled.step_index == split
        if field is not None:
            assert field.step_index == split * field_steps
        for index, frame in enumerate(coupled.iter_steps(steps - split)):
            if field is not None:
                for key, value in frame.items():
                    expected = frames[index][key]
                    if isinstance(value, np.ndarray):
                        assert value.tobytes() == expected.tobytes(), key
                    else:
                        assert value == expected, key
        assert diagnostics() == baseline
        if code.rank == 0:
            report = dict(host_ranks=code.size, field_ranks=fields, sites=2, steps=steps,
                          resumed_boundary=split, field_steps=field_steps, continuous_bitwise_equal=True,
                          native_LD_field_bytes_equal=True, failed_restore_preserves_all_state=True,
                          rejected_stages=rejected, incomplete_generation_not_published=True,
                          previous_generation_usable=True, replay_steps=0, checkpoint_id=saved.checkpoint_id)
            (work / 'result.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            print(json.dumps(report, indent=2), flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        world.Abort(1)  # The bounded manual trial only; avoid mismatched cleanup after assertion.
        raise
    finally:
        if response is not None:
            response.close()
        if field is not None:
            field.close()
        if broker is not None:
            broker.exchange('finalize', 0, {slot.key: {} for slot in slots if slot.owner == code.rank})
            broker.close()
        context.close()
        code.Free()
        if world.rank == 0:
            for child, log in children:
                try:
                    assert child.wait(timeout=5) == 0
                finally:
                    if child.poll() is None:
                        child.terminate()
                    log.close()
        assert world.allreduce(1) == world.size
    return 0


def main():
    try:
        return run()
    except Exception:
        import traceback
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)  # Only the explicitly launched manual trial.
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

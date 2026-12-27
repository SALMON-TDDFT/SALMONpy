"""Manual real-MDI/TCP direct endpoint checkpoint and candidate-failure test.

Uses an explicit independent reference-kit path and installed pymdi==1.4.40.
Only synthetic oscillator files are created. No MPI launcher or real GS runs.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--work-root', required=True, type=Path)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error('steps must be at least 2 for the repeated-step fault')
    if version('pymdi') != '1.4.40':
        parser.error('this binding requires pymdi 1.4.40')
    reference = args.reference_root.resolve(strict=True)
    sys.path.insert(0, str(reference / 'conformance'))
    from harness import Session, PARAMS, DT, REQ, X, prepare_doc, sites
    from lmc_ref.driver import ReferenceDriver, check_prepare_report, check_setup_report
    from lmc_ref.wire import Codec, MDIChannel
    import lmc_check
    import mdi
    import numpy as np
    from salmonpy.lmc import EndpointConnection as EndpointWireClient, EndpointCheckpoint
    from salmonpy._lmc import document_sha256

    class FaultChannel:
        def __init__(self, channel):
            self.channel = channel
            self.enabled = False
            self.replace_next_step = False
            self.restore_fault = None
            self.in_setup = False
            self.field_commands = 0
        def __getattr__(self, name):
            return getattr(self.channel, name)
        def send_command(self, command):
            if command == '>LMC_FIELD':
                self.field_commands += 1
            self.replace_next_step = self.enabled and command == '>LMC_FIELD'
            return self.channel.send_command(command)
        def send_ints(self, values):
            if self.replace_next_step:
                self.replace_next_step = False
                return self.channel.send_ints([0])
            return self.channel.send_ints(values)

    with socket.socket() as reserved:
        reserved.bind(('127.0.0.1', 0))
        port = reserved.getsockname()[1]
    mdi.MDI_Init(f'-role DRIVER -name salmonpy -method TCP -port {port}')
    validator = lmc_check.Validator(str(reference.parent / 'lmc-schema-draft'))
    def validate(doc, kind):
        return validator.validate(doc, kind) + lmc_check.semantic_errors(doc, kind)
    def check_actual(request, report):
        check_prepare_report(request, report, validator)
        return []
    def check_setup(request, report):
        check_setup_report(report, request['polarization_directions'], validator, request['begin'].get('boundary_step', 0))
        return []
    def check_drive(request, report, values):
        # This fixture has identity rotations, so every field is in Fix(H).
        identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        return [] if all(op['rotation'] == identity for op in report['symmetry']['operations']) else ['test requires identity rotations']
    class FaultCodec(Codec):
        def send_json(self, document):
            if document.get('schema') == 'lmc-setup/1':
                self.ch.in_setup = True
                if self.ch.restore_fault == 'engine-restore':
                    document = json.loads(json.dumps(document))
                    document['begin']['checkpoint_id'] = '0' * 64
            return super().send_json(document)

        def recv_json(self):
            document = super().recv_json()
            if document.get('schema') == 'lmc-setup-report/1':
                fault = self.ch.restore_fault
                if fault == 'report-step':
                    document['boundary_step'] += 1
                elif fault == 'report-current':
                    document['boundary_response']['charge_current_density'][0][0] = (42.).hex()
                elif fault == 'report-symmetry':
                    document['symmetry']['operations'][0]['translation_bohr'][0] = 1.
            return document

    children = []
    control = None
    args.work_root.mkdir(parents=True, exist_ok=False)
    if True:
        work = args.work_root.resolve()
        (work / 'oscillator.json').write_text(json.dumps(PARAMS), encoding='utf-8')
        def connect(label):
            log = (work / (label + '.stderr.log')).open('w', encoding='utf-8')
            process = subprocess.Popen(
                [sys.executable, '-m', 'lmc_ref.mdi_engine_main', '--workdir', str(work),
                 '-mdi', f'-role ENGINE -name {label} -method TCP -hostname localhost -port {port}'],
                cwd=reference, stdout=subprocess.DEVNULL, stderr=log,
            )
            children.append((process, log))
            comm = mdi.MDI_Accept_Communicator()
            channel = FaultChannel(MDIChannel(mdi, comm))
            client = EndpointWireClient(FaultCodec(channel), owner_comm=None, validate=validate,
                                        check_actual=check_actual, check_setup=check_setup, check_drive=check_drive)
            client.declare(sites=2)
            return client, channel, process
        try:
            original, _, process = connect('prepare')
            reviewed = original.prepare(prepare_doc(str(work)))
            review = {
                'reviewer_label': '合成試験の採用記録', 'reviewed_at': '2026-12-09T00:00:00+09:00',
                'ground_state_id': reviewed.report()['ground_state_id'],
                'reviewed_report_sha256': document_sha256(reviewed.report()),
                'unconverged_accepted': False,
            }
            original.finalize()
            assert process.wait(timeout=10) == 0
            client, channel, process = connect('load')
            load = {'ground_state_id': review['ground_state_id'], 'gs_files': reviewed.report()['gs_files']}
            loaded = client.prepare(prepare_doc(str(work), mode='load', load=load))
            assert loaded.report()['ground_state_id'] == review['ground_state_id']
            assert document_sha256(loaded.report()) != review['reviewed_report_sha256']
            envelope = client.accept(review, reviewed=reviewed)
            chosen = sites(2, review['ground_state_id'])
            builder = ReferenceDriver(None, str(work), REQ)
            builder.acceptance = envelope
            request = builder._setup_doc(chosen, X, {'kind': 'start', 'initial_field': {'vector_potential': [[0., 0., 0.]] * 2}}, DT)
            client.setup(request)
            control = Session(str(work))
            control.driver.declare()
            control.driver.prepare(prepare_doc(str(work), mode='load', load=load))
            control.driver.accept(review)
            control.driver.setup_start(chosen, X, DT)
            split = args.steps // 2
            control_currents = []
            all_rows = []
            for step in range(args.steps + 1):
                rows = [[.001 * (step + 1), 0., 0.], [.002 * (step + 1), 0., 0.]]
                all_rows.append(rows)
                control_currents.append(control.driver.advance(rows))
            for step in range(split):
                assert np.asarray(client.advance(all_rows[step])).tobytes() == np.asarray(control_currents[step]).tobytes()
            checkpoint = client.save_checkpoint(work, 1)
            manifest, boundary = checkpoint.read(validate)
            # Reload descriptor bytes as a later driver process would.
            checkpoint = EndpointCheckpoint(str(work), checkpoint.manifest_path,
                                            (work / (checkpoint.manifest_path + '.sha256')).read_text(encoding='ascii').strip())
            saved_A = [row[:] for row in client._last_A]
            saved_J = [row[:] for row in client._last_J]
            client.finalize()
            assert process.wait(timeout=10) == 0

            def candidate(label, fault=None):
                candidate, candidate_channel, child = connect(label)
                candidate.prepare(prepare_doc(str(work), mode='load', load=load))
                candidate.accept(review, reviewed=reviewed)
                candidate_channel.restore_fault = fault
                return candidate, candidate_channel, child

            resumed, _, resumed_process = candidate('resumed')
            resumed.restore_checkpoint(checkpoint)
            assert resumed.next_step == split
            assert resumed._last_A == saved_A and resumed._last_J == saved_J
            # SETUP itself returns saved J_k. No FIELD or replay is issued here.
            assert resumed.io.ch.in_setup and resumed.io.ch.field_commands == 0
            accepted = (resumed.next_step, json.dumps(resumed._last_A), json.dumps(resumed._last_J))
            failures = []
            for fault in ('engine-restore', 'report-step', 'report-current', 'report-symmetry'):
                failed, _, child = candidate(fault, fault)
                try:
                    failed.restore_checkpoint(checkpoint)
                except Exception:
                    pass
                else:
                    raise AssertionError('restore fault was accepted: ' + fault)
                assert failed.state == 'INVALID'
                assert (resumed.next_step, json.dumps(resumed._last_A), json.dumps(resumed._last_J)) == accepted
                failed.status()
                failed.finalize()
                assert child.wait(timeout=10) == 0
                failures.append(fault)
            # A changed raw manifest hash fails locally before installing anything.
            failed, failed_channel, child = candidate('bad-hash')
            wrong = EndpointCheckpoint(checkpoint.root, checkpoint.manifest_path, '0' * 64)
            try:
                failed.restore_checkpoint(wrong)
            except ValueError:
                pass
            else:
                raise AssertionError('bad checkpoint hash accepted')
            assert failed.state == 'ACCEPTED' and not failed_channel.in_setup
            failed.finalize()
            assert child.wait(timeout=10) == 0
            for step in range(split, args.steps):
                assert np.asarray(resumed.advance(all_rows[step])).tobytes() == np.asarray(control_currents[step]).tobytes()
            # Save a resumed state and restore again, without replaying either segment.
            second = resumed.save_checkpoint(work, 2)
            second_client, _, second_process = candidate('second-resume')
            second_client.restore_checkpoint(second)
            assert second_client.next_step == args.steps and second_client.io.ch.field_commands == 0
            assert np.asarray(second_client.advance(all_rows[args.steps])).tobytes() == np.asarray(control_currents[args.steps]).tobytes()
            second_client.finalize()
            assert second_process.wait(timeout=10) == 0
            resumed.finalize()
            assert resumed_process.wait(timeout=10) == 0
            control.close()
            control = None
            result = dict(
                pymdi=version('pymdi'), sites=2, steps=args.steps,
                saved_boundary=split, new_process_restore=True,
                currents_bitwise_equal=True, chained_restore_bitwise_equal=True,
                failed_candidate_preserves_active_state=True,
                restore_failure_cases=failures + ['bad-hash'],
                original_review_preserved=True, replay_steps=0,
                checkpoint_id=checkpoint.checkpoint_id,
                second_checkpoint_id=second.checkpoint_id,
                scope='synthetic endpoint TCP, not a combined FDTD checkpoint',
            )
            (work / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
            print(json.dumps(result, indent=2))
        finally:
            if control is not None:
                control.close()
            for process, log in children:
                if process.poll() is None:
                    process.terminate()  # Only the local reference child created above.
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                log.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

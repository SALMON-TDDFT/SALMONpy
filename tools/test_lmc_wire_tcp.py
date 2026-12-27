"""Manual real-MDI/TCP test for SALMONpy's endpoint client.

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
    from salmonpy._lmc import EndpointWireClient, document_sha256

    class FaultChannel:
        def __init__(self, channel):
            self.channel = channel
            self.enabled = False
            self.replace_next_step = False
        def __getattr__(self, name):
            return getattr(self.channel, name)
        def send_command(self, command):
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
        check_setup_report(report, request['polarization_directions'], validator, 0)
        return []
    def check_drive(request, report, values):
        # This fixture has identity rotations, so every field is in Fix(H).
        identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        return [] if all(op['rotation'] == identity for op in report['symmetry']['operations']) else ['test requires identity rotations']
    children = []
    control = None
    with tempfile.TemporaryDirectory(prefix='salmonpy-lmc-real-mdi-') as tmp:
        work = Path(tmp)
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
            client = EndpointWireClient(Codec(channel), owner_comm=None, validate=validate,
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
            got = []
            expected = []
            for step in range(args.steps):
                rows = [[.001 * (step + 1), 0., 0.], [.002 * (step + 1), 0., 0.]]
                got.append(client.advance(rows))
                expected.append(control.driver.advance(rows))
            assert np.asarray(got, dtype=np.float64).tobytes() == np.asarray(expected, dtype=np.float64).tobytes()
            prior_A = [row[:] for row in client._last_A]
            prior_J = [row[:] for row in client._last_J]
            channel.enabled = True
            rejected = False
            try:
                client.advance([[0., 0., 0.]] * 2)
            except Exception:
                rejected = True
            assert rejected and client.state == 'INVALID'
            assert client.next_step == args.steps and client._last_A == prior_A and client._last_J == prior_J
            code, status = client.status()
            assert code == 3 and status['state'] == 'INVALID'
            client.finalize()
            assert process.wait(timeout=10) == 0
            control.close()
            control = None
            print(json.dumps(dict(pymdi=version('pymdi'), sites=2, steps=args.steps,
                                  currents_bitwise_equal=True, same_GS_load_accepted=True,
                                  original_review_preserved=envelope['review'] == review,
                                  repeated_step_rejected=True, accepted_local_state_preserved=True,
                                  status_after_error=[code, status['state']], engine_exit_code=0,
                                  integer_type='MDI_INT', json_type='MDI_BYTE', MPI_tested=False), indent=2))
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

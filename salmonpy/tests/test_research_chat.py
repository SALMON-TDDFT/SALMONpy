"""Synthetic, proposal-bound chat replies. No solver launch or real GS declaration."""
from contextlib import redirect_stdout, nullcontext
from io import StringIO
from pathlib import Path
import json
import os
from unittest.mock import patch

from salmonpy import research_attempts as attempts
from salmonpy.errors import InputError
from test_research import ResearchFixture, proposal


class ChatTests(ResearchFixture):
    def setUp(self):
        super().setUp()
        host = patch.dict(os.environ, CODEX_THREAD_ID='chat-test', CLAUDECODE='')
        host.start()
        self.addCleanup(host.stop)
        self.read_host = self.api._read_host_event
        self.events = {}
        for name, replacement in (('_chat_available', lambda: True),
                                  ('_read_host_event', self.events.get)):
            mock = patch.object(self.api, name, replacement)
            mock.start()
            self.addCleanup(mock.stop)
        self.new_plan(1)

    def new_plan(self, threads, *, strict=False):
        plan = proposal()
        if strict:
            plan['require_host_receipt'] = True
        plan['resources']['threads'] = threads
        plan['cases'] = ['reference', 'other']
        plan['execution_budget'] = {'resume_limit': 1, 'retry_limit': 0}
        staged = self.stage(plan)
        self.binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        self.api.inspect(self.project)

    def show(self):
        self.api.display(self.project)
        action = self.api.status(self.project)['summary']['next_actions'][0]
        self.assertEqual(action['action'], 'confirm_in_chat')
        self.bound = action['receipt_binding']
        self.publish()
        return action['reply']

    def publish(self, **changes):
        event = dict(kind='confirm_run', origin='human', binding=self.bound, event_id='event1')
        event.update(changes)
        name = self.api._digest(self.api._bytes(self.bound)) + '.json'
        self.events[name] = self.api._bytes(event)

    def reply(self, text):
        return self.api.record_chat(self.project, reply=text)

    def reserve(self, request, kind='initial', case='reference'):
        return attempts.reserve_planned_attempt(
            self.project, request_id=request, kind=kind, case_id=case,
            require_confirmation=True, **self.binding)

    def finish(self, request):
        for state in ('started', 'completed'):
            attempts.record_planned_transition(self.project, request_id=request,
                                              state=state, reference='mock', **self.binding)

    def prepare_stage(self, name, **fields):
        self.project = self.root / name
        self.api.prepare(self.project, task_id='research_gs_workflow', purpose='mock')
        plan = dict(proposal(), cases=['reference', 'other'], **fields)
        staged = self.stage(plan)
        self.binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        self.api.inspect(self.project)

    def test_response_aliases_continue_after_completion(self):
        for name, fields in [('upper', dict(stage='RT')), ('plural', dict(stages=['response']))]:
            with self.subTest(name=name):
                self.prepare_stage(name, **fields)
                self.reply(self.show())
                self.reserve('first')
                self.finish('first')
                from salmonpy import research_gs
                self.assertRaisesRegex(InputError, 'response attempt', research_gs.record_completion,
                                       self.project, request_id='first', converged=False,
                                       save_error='mock', **self.binding)
                self.reserve('second', case='other')

    def test_scheduler_confirmation_bound_until_handoff(self):
        from salmonpy import research_scheduler as jobs
        self.reply(self.show())
        self.reserve('trial')
        script = self.root / 'counter.py'
        script.write_text('# synthetic stub', encoding='utf-8')
        ticket = jobs.prepare_attempt(self.project, self.root, script=script, request_id='trial', **self.binding)
        self.api.display(self.project)  # same proposal, new challenge
        with patch.dict(os.environ, {'PBS_JOBID': '421.site'}, clear=True):
            self.assertEqual(jobs.begin(ticket, script), jobs.MISMATCH)
            self.assertFalse((Path(ticket['directory']) / 'started' / 'authorized.json').exists())
            self.assertNotEqual(jobs.begin(ticket, script), 0)

    def test_scheduler_recovers_bound_thread_only_on_compute_node(self):
        from salmonpy import research_scheduler as jobs
        self.reply(self.show())
        self.reserve('trial')
        ticket = jobs.prepare_attempt(self.project, self.root, script=self.source, request_id='trial', **self.binding)
        with patch.dict(os.environ, {'PBS_JOBID': '421.site'}, clear=True):
            self.assertEqual(jobs.begin(ticket, self.source), 0)
            self.assertIsNone(self.api._conversation_digest())
            self.assertEqual(jobs.begin(ticket, self.source), jobs.DUPLICATE)

    def test_scheduler_status_guides_receipt_import_only(self):
        import shlex
        from salmonpy import research_scheduler as jobs
        self.reply(self.show())
        self.reserve('trial')
        script = self.root / 'counter.py'
        script.write_text('# synthetic stub', encoding='utf-8')
        ticket = jobs.prepare_attempt(self.project, self.root, script=script, request_id='trial', **self.binding)

        def follow(expected):
            actions = self.api.status(self.project)['summary']['next_actions']
            self.assertEqual([a['action'] for a in actions], ['ingest-scheduler'])
            command = shlex.split(actions[0]['command'])[3:]
            with redirect_stdout(StringIO()) as out, patch('os.execvp') as launch:
                self.assertEqual(self.api.main(command), 0)
                launch.assert_not_called()
            self.assertEqual(json.loads(out.getvalue())['state'], expected)

        follow('reserved')
        with patch.dict(os.environ, SLURM_JOB_ID='101'):
            self.assertEqual(jobs.begin(ticket, script), 0)
            follow('started')
            token = jobs.record_execution(ticket)
            Path(ticket['directory'], 'result').write_bytes(b'result')
            jobs.finish(ticket, execution_token=token, exit_code=0, saved=True, artifacts=['result'])
            follow('completed')
            self.assertEqual(jobs.begin(ticket, script), jobs.DUPLICATE)

    def test_ld_fdtd_and_mixed_routes(self):
        from pathlib import Path
        from salmonpy import research_gs
        for name in ('ld_fit', 'optical_fit_selection', 'fdtd_layers', 'mpi_mixed_native'):
            with self.subTest(name=name):
                task = 'mixed' if name == 'mpi_mixed_native' else 'optical_fdtd'
                self.project = self.root / name
                self.api.prepare(self.project, task_id='research_' + task + '_workflow', purpose='mock')
                self.source = Path(self.api.__file__).parent / 'examples' / 'inputs' / (name + '.json')
                plan = dict(proposal(), cases=['reference', 'other'], stages=['fit', 'LD', 'FDTD', 'response'])
                plan['conditions']['case_parameters'] = {'reference': {'stage': 'GS'}}
                self.assertRaisesRegex(InputError, 'Conflicting', self.stage, plan)
                plan['conditions']['case_parameters']['reference']['stage'] = 'LD+FDTD'
                staged = self.stage(plan)
                self.binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
                self.api.inspect(self.project)
                if task == 'mixed':
                    self.assertIn('si-tddft', str(self.api.status(self.project)['summary']['attention']))
                    continue
                self.reply(self.show())
                self.reserve('first')
                self.finish('first')
                self.assertRaises(InputError, research_gs.record_completion, self.project, request_id='first',
                                  converged=False, save_error='mock', **self.binding)
                self.reserve('second', case='other')
                self.finish('second')
                summary = self.api.status(self.project)['summary']
                self.assertFalse(self.api._reservation_blocked(summary))

    def test_checkpoint_handoff(self):
        from salmonpy import research_gs, research_scheduler as jobs
        for route in ('direct', 'batch'):
            for fault in ('corrupt', 'missing', 'swap', None):
                with self.subTest(route=route, fault=fault):
                    self.project = self.root / (route + str(fault))
                    self.api.prepare(self.project, task_id='research_mixed_workflow', purpose='mock')
                    plan = dict(proposal(), stage='LD', execution_budget=dict(resume_limit=1))
                    plan['conditions']['tddft_ids'] = []
                    def confirm():
                        staged = self.stage(plan)
                        self.binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
                        self.api.inspect(self.project)
                        self.reply(self.show())
                    confirm()
                    self.reserve('source')
                    self.finish('source')
                    payload, spec = resume_fixture(self, self.binding['proposal_sha256'])
                    argv = ['mock', '--steps', '3', '--direct-resume', str(payload.parent.resolve())]
                    plan.update(checkpoint_resume=spec, launch_argv={'reference': {'resume': argv}})
                    with self.assertRaises(InputError):
                        self.stage(dict(plan, launch_argv={'reference': {'resume': argv[:-1]+['wrong']}}))
                    with self.assertRaises(InputError):
                        self.stage(dict(plan, launch_argv={'reference': {'resume': ['mock', '--', *argv[1:]]}}))
                    if not fault:
                        attempts._resume_spec(dict(plan, launch_argv={'reference': {
                            'initial': ['mock', '--d'], 'resume': ['mpiexec', '--', 'python', '-m',
                            'salmonpy.examples.mpi_mixed_native', *argv[1:]]}}), 'reference')
                        original = spec['reference']['source_request']
                        spec['reference']['source_request'] = 'other-source'
                        confirm()
                        with self.assertRaisesRegex(InputError, 'checkpoint source'):
                            self.reserve('wrong', 'resume')
                        spec['reference']['source_request'] = original
                        for extra in (['--steps=4'], ['--direct-save-at', '2'], argv[1:]):
                            with self.assertRaises(InputError):
                                self.stage(dict(plan, launch_argv={'reference': {'resume': argv + extra}}))
                    confirm()
                    if not fault:
                        data = payload.read_bytes()
                        damage(payload, 'corrupt')
                        with self.assertRaises(InputError):
                            self.reserve('next', 'resume')
                        payload.write_bytes(data)
                    self.reserve('next', 'resume')
                    args = dict(request_id='next', **self.binding)
                    if route == 'batch':
                        ticket = jobs.prepare_attempt(self.project, self.root, script=self.source, **args)
                    if fault:
                        damage(payload, fault)
                    if route == 'batch':
                        self.assertEqual(jobs.begin(ticket, self.source), jobs.MISMATCH if fault else 0)
                        self.assertNotEqual(jobs.begin(ticket, self.source), 0)
                    else:
                        with patch('subprocess.Popen') as child:
                            child.return_value.pid = 12
                            child.return_value.wait.return_value = 0
                            if not fault:
                                self.assertEqual(research_gs.launch_mixed(self.project, argv=argv, **args), 0)
                            with self.assertRaises(InputError):
                                research_gs.launch_mixed(self.project, argv=argv, **args)
                            self.assertEqual(child.call_count, int(not fault))

    def test_direct_mixed_process_evidence(self):
        import sys
        from salmonpy import research_gs
        for mode in ('success', 'spawn_error', 'save_error'):
            self.project = self.root / mode
            self.api.prepare(self.project, task_id='research_mixed_workflow', purpose='mock')
            marker = self.root / (mode + '.txt')
            argv = [sys.executable, '-c', 'import sys; open(sys.argv[1],"x").close()', str(marker)]
            plan = dict(proposal(), cases=['reference'], stage='LD',
                        launch_argv={'reference': {'initial': argv}})
            plan['conditions']['tddft_ids'] = []
            staged = self.stage(plan)
            self.binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
            self.api.inspect(self.project)
            self.reply(self.show())
            self.reserve('job')

            def launch():
                return research_gs.launch_mixed(self.project, request_id='job', argv=argv, **self.binding)

            if mode == 'success':
                self.assertEqual(launch(), 0)
                self.assertTrue(marker.exists())
            elif mode == 'spawn_error':
                with patch('subprocess.Popen', side_effect=OSError('spawn')):
                    self.assertRaises(OSError, launch)
            else:
                save = self.api._save

                def fail_start(root, project):
                    if project['attempts']['job']['state'] == 'started':
                        raise OSError('disk')
                    save(root, project)

                with patch.object(self.api, '_save', fail_start), patch('subprocess.Popen') as spawn:
                    spawn.return_value.pid = 123
                    self.assertRaises(OSError, launch)
                    self.assertEqual(spawn.call_count, 1)
                    spawn.return_value.wait.assert_called_once_with()
            state = self.api.status(self.project)
            self.assertEqual(state['attempts']['job']['state'], 'started' if mode=='success' else 'unknown')
            self.assertEqual(state['summary']['next_actions'][0]['action'],
                             'record_outcome' if mode=='success' else 'reconcile_attempt')
            with patch('subprocess.Popen') as duplicate:
                self.assertRaises(InputError, launch)
                duplicate.assert_not_called()

    def test_mixed_empty_inventory_cannot_hide_tddft(self):
        self.project = self.root / 'empty'
        self.api.prepare(self.project, task_id='research_mixed_workflow', purpose='mock')
        plan = proposal()
        plan['conditions']['tddft_ids'] = []

        def rejected(candidate, message):
            self.stage(candidate)
            summary = self.api.status(self.project)['summary']
            self.assertIn(message, str(summary['attention']))
            self.assertTrue(self.api._reservation_blocked(summary))

        rejected(dict(plan, case_parameters={'reference': {'stage': 'TDDFT'}}), 'nonempty')
        rejected(dict(plan, case_parameters={'reference': {'stage': 'hse-point'}}), 'requires hse-point')
        rejected(dict(plan, conditions=dict(plan['conditions'], case_parameters=[
            {'case_id': 'reference', 'conditions': {'stages': ['LD', 'tddft']}}])), 'nonempty')
        for ids in ('a', ['a', 'a'], [False]):
            rejected(dict(plan, conditions=dict(tddft_ids=ids)), 'unique TDDFT')
        for kind in ('initial', 'resume', 'retry'):
            for option in (['--tddft-materials', '/unlisted.json'], ['--tddft-materials=/unlisted.json']):
                argv = ['python', '-m', 'salmonpy.examples.mpi_mixed_native', '--input', str(self.source)] + option
                rejected(dict(plan, launch_argv={'reference': {kind: argv}}), 'catalog differs')
        self.source.write_text(json.dumps({'parameters': {'cli': {'tddft_materials': '/unlisted.json'}}}),
                               encoding='utf-8')
        rejected(plan, 'catalog differs')
        self.source.write_text('{}', encoding='utf-8')
        self.stage(dict(plan, stages=['LD', 'FDTD']))
        self.assertFalse(self.api._reservation_blocked(self.api.status(self.project)['summary']))

    def test_default_mixed_bundle_checked_for_each_kind(self):
        from salmonpy import research_gs
        from salmonpy.examples._inputs import read_example
        from salmonpy.examples._tddft_materials import MaterialInput
        data = read_example('mpi_mixed_native')
        bundle = (self.root / 'approved').resolve()
        specs = {'si-tddft': MaterialInput(bundle)}
        argv = ['python', '-m', 'salmonpy.examples.mpi_mixed_native', 'build', 'runtime', str(bundle), 'out']
        for kind in ('initial', 'resume', 'retry'):
            plan = dict(proposal(), launch_argv={'reference': {kind: list(argv)}})
            research_gs._mixed_launches({'plan': plan}, data, set(specs), {}, specs)
            wrapped = ['mpiexec', '-n', '4', '--'] + argv
            wrapped_plan = dict(plan, launch_argv={'reference': {kind: wrapped}})
            research_gs._mixed_launches({'plan': wrapped_plan}, data, set(specs), {}, specs)
            wrapped.append('--tddft-materials=/unreviewed')
            with self.assertRaisesRegex(InputError, 'catalog differs'):
                research_gs._mixed_launches({'plan': wrapped_plan}, data, set(specs), {}, specs)
            plan['launch_argv']['reference'][kind][5] = str(self.root / 'other')
            with self.assertRaisesRegex(InputError, 'bundle differs'):
                research_gs._mixed_launches({'plan': plan}, data, set(specs), {}, specs)

    def mock_gs(self, key, bundle):
        from test_gs_archive import fixture
        from salmonpy.gs_archive import save_ground_state
        from salmonpy import research_gs
        directory = self.root / ('project-' + key)
        self.api.prepare(directory, task_id='research_gs_workflow', purpose='mock')
        plan = dict(proposal(), stage='GS')
        plan['conditions']['material_id'] = key
        if key in ('hse-point', 'hse-reference'):
            plan['conditions'].update(material_id='hse-point', xc='hse06',
                                      hse_role='reference' if key == 'hse-reference' else 'primary')
        staged = self.api.propose(directory, plan, inputs=self.source)
        self.api.inspect(directory)
        scope = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'], request_id='mock')
        attempts.reserve_planned_attempt(directory, case_id='reference', kind='initial', **scope)
        for state in ('started', 'completed'):
            attempts.record_planned_transition(directory, state=state, reference='mock', **scope)
        archive = self.root / ('archive-' + key)
        save_ground_state(archive, orbital_block=3, **fixture())
        digest = self.api._digest((archive / 'manifest.json').read_bytes())
        from salmonpy.outputs import save_research_record
        report = self.root / (key + '-diagnostics.json')
        files = {'restart/' + f.name: f for f in (bundle / 'data_for_restart').iterdir()}
        save_research_record(report, material={'id': key}, conditions={}, results={}, cost={},
                             convergence={'status': 'not_assessed'}, outcome='prepared', artifacts=files)
        saved = research_gs.record_completion(directory, converged=True, archive=archive,
            archive_sha256=digest, diagnostics_record=report,
            diagnostics_sha256=self.api._digest(report.read_bytes()), **scope)
        return dict(scope, directory=str(directory), completion_id=saved['id'], manifest_sha256=digest)

    def mock_adopt(self, ref):
        from salmonpy import research_gs_review as review
        scope = {k: ref[k] for k in ('proposal_id', 'proposal_sha256', 'request_id', 'completion_id')}
        reply = review.display_chat_review(ref['directory'], **scope)['binding']['reply']
        review.record_chat_declaration(ref['directory'], reply=reply, **scope)

    def test_hse_point_and_standard_materials_share_launch_gate(self):
        from salmonpy.fast_hse import FastHSEMaterialProvider
        self.project = self.root / 'mixed-hse'
        self.api.prepare(self.project, task_id='research_mixed_workflow', purpose='mock HSE')
        source = self.project / 'inputs' / 'mpi_mixed_native.json'
        bundles, refs, pins = {}, {}, []
        text = ("&calculation theory='tddft_response'/\n&functional xc='hse06'/\n"
                "&propagation propagator='hse_taylor4', n_hamil=4/\n&tgrid dt=.003,nt=128/\n")
        for key in ('td-a', 'hse-point', 'hse-reference'):
            bundle = bundles[key] = (self.root / key).resolve()
            restart = bundle / 'data_for_restart'
            restart.mkdir(parents=True)
            for name in ('info.bin', 'occupation.bin', 'wfn.bin'):
                (restart / name).write_bytes((key + name).encode())
            (bundle / 'rt.inp').write_text(text if key != 'td-a' else 'mock', encoding='utf-8')
            pins.extend([bundle / 'rt.inp', *restart.iterdir()])
            refs[key] = self.mock_gs(key, bundle)
        hse = bundles['hse-point']
        reference = bundles['hse-reference']
        FastHSEMaterialProvider(hse).prepare(None)
        layout = dict(schema='salmonpy.native-layers/1', length_unit='bohr', axis=0,
                      origin_cell=[19, 20, 20], layers=[
                          dict(id=str(i), material_id=k, thickness=4., transverse_cells=[1, 1])
                          for i, k in enumerate(('td-a', 'hse-point', None, 'drude'))])
        layers = self.root / 'layout.json'
        layers.write_text(json.dumps(layout), encoding='utf-8')
        catalog = self.root / 'standard.json'
        catalog.write_text(json.dumps(dict(schema='salmonpy.native-tddft-materials/1',
            materials={'td-a': dict(bundle=str(bundles['td-a']))})), encoding='utf-8')
        pins.extend([layers, catalog])
        plan = dict(proposal(), stages=['FDTD', 'LD', 'TDDFT'],
                    execution_budget=dict(resume_limit=1, retry_limit=1))
        plan['conditions'] = dict(layout=layout, hse_bundle=str(hse), tddft_catalog=str(catalog),
                                  tddft_gs={k: refs[k] for k in ('td-a', 'hse-point')})
        base = ['python', '-m', 'salmonpy.examples.mpi_mixed_native', 'build', 'runtime', str(hse),
                'out', '--layers', str(layers), '--fast-hse-build', 'mock', '--tddft-materials', str(catalog)]
        args = base + ['--hse-bundle', str(hse)]

        def stage(argv):
            plan['launch_argv'] = {'reference': {kind: argv for kind in ('initial', 'resume', 'retry')}}
            staged = self.api.propose(self.project, plan, inputs=source, pins=pins)
            self.binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
            self.api.inspect(self.project)
            return errors()

        def errors():
            return self.api.status(self.project)['summary']['attention']

        self.mock_adopt(refs['td-a'])
        self.assertIn('hse-point: no current', str(stage(args)))
        self.assertRaises(InputError, self.reserve, 'blocked')
        self.mock_adopt(refs['hse-point'])
        self.assertFalse(errors())
        self.assertFalse(stage(base))
        self.assertIn('bundle differs', str(stage(base + ['--hse-bundle=' + str(bundles['td-a'])])))
        plan['conditions']['tddft_gs']['hse-point'] = refs['td-a']
        self.assertIn('material ID differs', str(stage(args)))
        plan['conditions']['tddft_gs']['hse-point'] = refs['hse-point']
        symmetric = args + ['--hse-symmetry', '--fast-hse-mpi-build', 'mock-mpi',
                            '--hse-reference-bundle', str(reference)]
        self.assertIn('reference GS evidence', str(stage(symmetric)))
        plan['conditions'].update(hse_reference_bundle=str(reference), hse_reference_gs=refs['hse-reference'])
        self.assertIn('hse-reference: no current', str(stage(symmetric)))
        self.mock_adopt(refs['hse-reference'])
        self.assertFalse(errors())
        self.assertIn('aliases', str(stage(symmetric[:-1] + [str(hse)])))
        conditions = plan['conditions']
        conditions.update(hse_bundle=str(reference), hse_reference_bundle=str(hse),
                          hse_reference_gs=refs['hse-point'])
        conditions['tddft_gs']['hse-point'] = refs['hse-reference']
        swapped = base + ['--hse-bundle', str(reference), '--hse-symmetry', '--fast-hse-mpi-build',
                          'mock-mpi', '--hse-reference-bundle', str(hse)]
        self.assertIn('role differs', str(stage(swapped)))
        conditions.update(hse_bundle=str(hse), hse_reference_bundle=str(reference),
                          hse_reference_gs=refs['hse-reference'])
        conditions['tddft_gs']['hse-point'] = refs['hse-point']
        (hse / 'rt.inp').write_text(text.replace('hse06', 'lda'), encoding='utf-8')
        self.assertIn('requires xc=hse06', str(stage(symmetric)))
        (hse / 'rt.inp').write_text(text, encoding='utf-8')
        self.assertFalse(stage(symmetric))
        self.reply(self.show())
        for target in (hse / 'data_for_restart/wfn.bin', reference / 'data_for_restart/occupation.bin',
                       hse / 'rt.inp', self.root / 'archive-hse-point/manifest.json'):
            with self.subTest(target=target):
                original = target.read_bytes()
                target.write_bytes(b'x' * len(original))
                self.assertRaises(InputError, self.reserve, 'trial')
                parked = target.rename(self.root / 'parked')
                self.assertRaises(InputError, self.reserve, 'trial')
                parked.rename(target)
                target.write_bytes(original)
                self.assertNotIn('trial', self.api.status(self.project)['attempts'])
        from salmonpy import research_gs, research_scheduler as jobs
        import shlex
        for kind, key in zip(('initial', 'resume', 'retry'), ('td-a', 'hse-point', 'hse-reference')):
            with self.subTest(kind=kind):
                if kind == 'resume':
                    self.assertRaisesRegex(InputError, 'checkpoint_resume', self.reserve, kind, kind)
                    payload, spec = resume_fixture(self, self.binding['proposal_sha256'], 'initial')
                    plan['checkpoint_resume'] = spec
                    plan['launch_argv']['reference']['resume'] = symmetric + ['--steps', '3', '--direct-resume', str(payload.parent.resolve())]
                    staged = self.api.propose(self.project, plan, inputs=source, pins=pins)
                    self.binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
                    self.api.inspect(self.project)
                    self.reply(self.show())
                self.reserve(kind, kind)
                action = self.api.status(self.project)['summary']['next_actions'][0]
                self.assertEqual(action['action'], 'launch_or_release')
                launch = shlex.split(action['launch_command'])[3:]
                self.assertEqual(launch[0], 'launch-mixed')
                command = shlex.split(action['preflight_command'])[3:]
                with redirect_stdout(StringIO()):
                    self.assertEqual(self.api.main(command), 0)
                def check():
                    return research_gs.check_mixed_launch(self.project, request_id=kind, **self.binding)
                record = self.root / ('project-' + key) / 'research.json'
                saved = record.read_bytes()
                record.write_text(json.dumps(dict(json.loads(saved), gs_chat_declarations={})), encoding='utf-8')
                self.assertRaisesRegex(InputError, 'no current', check)
                with patch('sys.stderr', StringIO()):
                    self.assertEqual(self.api.main(command), 2)
                    with patch('subprocess.Popen') as execute:
                        self.assertEqual(self.api.main(launch), 2)
                        execute.assert_not_called()
                record.write_bytes(saved)
                wave = bundles[key] / 'data_for_restart/wfn.bin'
                data = wave.read_bytes()
                wave.write_bytes(b'x' * len(data))
                self.assertRaises(InputError, check)
                wave.rename(self.root / 'missing')
                self.assertRaises(InputError, check)
                (self.root / 'missing').rename(wave)
                wave.write_bytes(data)
                self.assertEqual(check()['kind'], kind)
                with patch.dict(os.environ, CODEX_THREAD_ID=''):
                    self.assertRaises(InputError, check)
                if kind != 'retry':
                    with patch('subprocess.Popen') as execute, patch('sys.stderr', StringIO()):
                        self.assertEqual(self.api.main(launch + ['extra']), 2)
                        execute.assert_not_called()
                        execute.return_value.pid = 54321
                        def observe():
                            row = self.api.status(self.project)['attempts'][kind]
                            self.assertEqual(row['state'], 'started')
                            self.assertIn('pid=54321', row['history'][-1]['supplied_reference'])
                            return 0 if kind == 'initial' else 7
                        execute.return_value.wait.side_effect = observe
                        self.assertEqual(self.api.main(launch), 0 if kind == 'initial' else 7)
                        execute.assert_called_once_with(plan['launch_argv']['reference'][kind])
                        self.assertEqual(self.api.main(launch), 2)
                        self.assertEqual(execute.call_count, 1)
                    attempts.record_planned_transition(
                        self.project, request_id=kind, state='completed' if kind=='initial' else 'failed',
                        reference='checked output', **self.binding)
                    continue
                ticket = jobs.prepare_attempt(self.project, self.root, script=source,
                                              request_id=kind, **self.binding)
                self.assertRaisesRegex(InputError, 'scheduler-bound', check)
                record.write_text(json.dumps(dict(json.loads(saved), gs_chat_declarations={})), encoding='utf-8')
                self.assertEqual(jobs.begin(ticket, source), jobs.MISMATCH)
                record.write_bytes(saved)
                self.assertEqual(jobs.begin(ticket, source), jobs.DUPLICATE)

    def test_mixed_fdtd_two_ld_two_tddft(self):
        from hashlib import sha256
        from salmonpy.embedded_tddft import NativeTDDFTBackend, NativeTDDFTMaterialProvider
        from salmonpy.examples._tddft_materials import load_materials
        from salmonpy.examples.mpi_mixed_native import _sample_models
        from salmonpy.layers import assemble_native_layers
        from salmonpy.material_response import MaterialBinding

        self.project = self.root / 'mixed-layers'
        self.api.prepare(self.project, task_id='research_mixed_workflow', purpose='synthetic layers')
        source = self.project / 'inputs' / 'mpi_mixed_native.json'
        parameters = json.loads(source.read_text(encoding='utf-8'))['parameters']
        field, _, materials, _ = _sample_models(parameters, (40, 40, 40), .003, 128, without_ld=True)
        library = self.root / 'dummy-library'
        library.write_bytes(b'never loaded')
        build = self.root / 'build.json'
        build.write_text(json.dumps(dict(schema='salmonpy.embedded-tddft/1', library=str(library),
                                         sha256=sha256(library.read_bytes()).hexdigest())), encoding='utf-8')
        catalog = self.root / 'materials.json'
        entries = {}
        pins = [library, build, catalog]
        for key, ranks in [('td-a', 1), ('td-b', 2)]:
            root = self.root / key
            (root / 'data_for_restart').mkdir(parents=True)
            for name in ('info.bin', 'occupation.bin', 'wfn.bin'):
                asset = root / 'data_for_restart' / name
                asset.write_bytes((key + name).encode())
                pins.append(asset)
            (root / 'rt.inp').write_text('mock', encoding='utf-8')
            pins.append(root / 'rt.inp')
            entries[key] = dict(bundle=key, decomposition=[1, ranks, 1, 1, 1])
        catalog.write_text(json.dumps(dict(schema='salmonpy.native-tddft-materials/1', materials=entries)),
                           encoding='utf-8')
        specs = load_materials(catalog)
        for key, spec in specs.items():
            materials[key] = MaterialBinding(key, NativeTDDFTMaterialProvider(spec.bundle, spec.input_file),
                NativeTDDFTBackend(build, self.root, decomposition=spec.decomposition))
        layout = dict(schema='salmonpy.native-layers/1', length_unit='bohr', axis=0,
                      origin_cell=[19, 20, 20], layers=[
                          dict(id=k, material_id=k, thickness=2., transverse_cells=[1, 1])
                          for k in ('td-a', 'td-b', 'drude', 'lorentz')])
        options = dict(grid=field.geometry.grid, dt=.003, steps=128,
            source=field.source, field_grid=(1, 2, 1), rank_budget=5,
            ranks_per_point={key: spec.ranks for key, spec in specs.items()})
        self.assertRaisesRegex(InputError, 'LD-free', assemble_native_layers, layout, materials, **options)
        layout['layers'].insert(2, dict(id='gap', material_id=None, thickness=4., transverse_cells=[1, 1]))
        # Interior boxes only. Keep the native boundary rasterizer out of this control test.
        with patch('salmonpy.geometry.Geometry._material_grid', return_value=(False,)):
            assembly = assemble_native_layers(layout, materials, **options)
        assembly.parallel_plan.validate(5)
        self.assertRaises(ValueError, assembly.parallel_plan.validate, 4)
        self.assertEqual([assembly.bindings[i].key for i in (1, 2)], ['td-a', 'td-b'])
        plan = dict(proposal(), stages=['FDTD', 'LD', 'TDDFT'], cases=['reference', 'other', 'last'])
        plan['resources']['mpi_ranks'] = 5
        plan['conditions'] = dict(layout=layout, stage='response', field_grid=[1, 2, 1])
        refs = {k: self.mock_gs(k, spec.bundle) for k, spec in specs.items()}
        plan['conditions'].update(tddft_catalog=str(catalog), tddft_gs=refs)
        layers = self.root / 'layers.json'
        layers.write_text(json.dumps(layout), encoding='utf-8')
        pins.append(layers)
        argv = ['python', '-m', 'salmonpy.examples.mpi_mixed_native', 'build', 'runtime', 'unused', 'output',
                '--input', str(source), '--layers', str(layers), '--tddft-materials=' + str(catalog)]
        plan['launch_argv'] = {case: {'initial': argv} for case in plan['cases']}
        for changed, error in [(argv[:-1], 'launch bundle'), (argv + ['--layers', str(layers)], 'duplicate'),
                               (argv[:-1] + ['--tddft-materials=/other'], 'catalog differs'),
                               (argv[:8] + [str(catalog)] + argv[9:], 'launch input differs'),
                               (argv[:10] + [str(catalog)] + argv[11:], 'layer layout')]:
            candidate = dict(plan, launch_argv={'reference': {'initial': argv, 'retry': changed}})
            self.api.propose(self.project, candidate, inputs=source, pins=pins)
            self.assertIn(error, str(self.api.status(self.project)['summary']['attention']))
        override = dict(plan, case_parameters={'last': {'conditions': {'tddft_ids': []}}})
        self.api.propose(self.project, override, inputs=source, pins=pins)
        self.assertIn('separate proposals', str(self.api.status(self.project)['summary']['attention']))
        missing = dict(plan, conditions=dict(plan['conditions'], tddft_gs={'td-a': refs['td-a']}))
        self.api.propose(self.project, missing, inputs=source, pins=pins)
        self.assertIn('inventory differs for td-b', str(self.api.status(self.project)['summary']['attention']))
        swapped = dict(plan, conditions=dict(plan['conditions'], tddft_gs={'td-a': refs['td-b'], 'td-b': refs['td-a']}))
        self.api.propose(self.project, swapped, inputs=source, pins=pins)
        failures = self.api.status(self.project)['summary']['attention']
        for key in specs:
            self.assertIn(key + ': GS material ID differs', failures)
        self.mock_adopt(refs['td-a'])
        staged = self.api.propose(self.project, plan, inputs=source, pins=pins)
        self.binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        self.api.inspect(self.project)
        summary = self.api.status(self.project)['summary']
        self.assertIn('td-b: no current', str(summary['attention']))
        self.assertRaises(InputError, self.reserve, 'first')
        self.mock_adopt(refs['td-b'])
        self.reply(self.show())
        for request, case in [('first', 'reference'), ('second', 'other')]:
            self.reserve(request, case=case)
            self.finish(request)
        def blocked():
            summary = self.api.status(self.project)['summary']
            self.assertIn('td-b', str(summary['attention']))
            self.assertNotIn('plan-attempt', [a['action'] for a in summary['next_actions']])
            self.assertRaises(InputError, self.reserve, 'third', case='last')
            self.assertNotIn('third', self.api.status(self.project)['attempts'])

        record = self.root / 'project-td-b' / 'research.json'
        original = record.read_bytes()
        altered = json.loads(original)
        altered['gs_chat_declarations'] = {}
        record.write_text(json.dumps(altered), encoding='utf-8')
        blocked()
        record.write_bytes(original)
        archive = self.root / 'archive-td-b'
        chunk = next(f for f in archive.rglob('*') if f.is_file() and f.name != 'manifest.json')
        payload = chunk.read_bytes()
        chunk.write_bytes(b'changed')
        blocked()
        chunk.write_bytes(payload)
        manifest = archive / 'manifest.json'
        parked = manifest.rename(archive / 'missing')
        blocked()
        parked.rename(manifest)
        self.assertFalse(self.api._reservation_blocked(self.api.status(self.project)['summary']))
        wave = specs['td-b'].bundle / 'data_for_restart' / 'wfn.bin'
        pristine = wave.read_bytes()
        wave.write_bytes(b'changed')
        self.assertRaises(InputError, materials['td-b'].provider.prepare, None)
        materials['td-a'].provider.prepare(None)
        self.assertFalse(self.api.status(self.project)['current_confirmation'])
        self.assertRaises(InputError, self.reserve, 'third', case='last')
        wave.rename(wave.with_suffix('.missing'))
        self.assertRaisesRegex(InputError, 'missing GS record', NativeTDDFTMaterialProvider,
                               specs['td-b'].bundle, 'rt.inp')
        self.assertRaises(InputError, self.reserve, 'third', case='last')
        wave.with_suffix('.missing').rename(wave)
        wave.write_bytes(pristine)
        self.reserve('third', case='last')
        record.write_text(json.dumps(altered), encoding='utf-8')
        actions = self.api.status(self.project)['summary']['next_actions']
        self.assertNotIn('launch_or_release', [a['action'] for a in actions])
        from salmonpy import research_scheduler
        self.assertRaisesRegex(InputError, 'outstanding review', research_scheduler.prepare_attempt,
                               self.project, self.root, script=self.source, request_id='third', **self.binding)
        self.assertFalse(list(self.root.glob('trial-*')))
        record.write_bytes(original)
        ticket = research_scheduler.prepare_attempt(self.project, self.root, script=self.source,
                                                    request_id='third', **self.binding)
        from salmonpy import research_gs
        check = research_gs._check_locked

        publish = research_scheduler._publish

        def poll_during_publication(path, data, **kwargs):
            if path.name == 'start.json' and data['inputs'] == 'checking':
                pending = research_scheduler.ingest(self.project, request_id='third')
                self.assertEqual(pending['scheduler']['blockers'], ['incomplete_start'])
            publish(path, data, **kwargs)

            if path.name == 'start.json' and data['inputs'] == 'checking':
                row = research_scheduler.ingest(self.project, request_id='third')
                self.assertEqual(row['state'], 'unknown')
                self.assertEqual(row['scheduler']['blockers'], ['incomplete_start'])
                self.assertEqual(row['scheduler']['start']['inputs'], 'checking')

        def import_before_check(*args, **kwargs):
            with patch.dict(os.environ, CODEX_THREAD_ID='other-thread'):
                self.assertRaisesRegex(InputError, 'conversation changed', check, *args, **kwargs)
            with patch.dict(os.environ, PBS_JOBID='422.site'):
                self.assertRaisesRegex(InputError, 'receipt differs', check, *args, **kwargs)
            return check(*args, **kwargs)

        with patch.dict(os.environ, {'PBS_JOBID': '421.site'}, clear=True), patch.object(
                research_gs, '_check_locked', side_effect=import_before_check) as gate, patch.object(
                research_scheduler, '_publish', side_effect=poll_during_publication):
            self.assertEqual(research_scheduler.begin(ticket, self.source), 0)
            gate.assert_called_once()
            self.assertIsNone(self.api._conversation_digest())
            self.assertEqual(research_scheduler.begin(ticket, self.source), research_scheduler.DUPLICATE)

    def test_case_stage_coverage(self):
        plan = dict(cases=['a', 'b'], case_parameters={'a': {'stage': 'RT'}})
        self.assertFalse(self.api._response_only(plan))
        plan['case_parameters']['b'] = {'conditions': {'stages': ['response']}}
        self.assertTrue(self.api._response_only(plan))
        for alias in ('GS', 'ground-state', 'ground_state'):
            self.assertEqual(self.api._stage(dict(conditions=dict(stage=alias))), 'gs')

    def test_pending_gs_stops_other_case(self):
        self.prepare_stage('gs', stage='GS')
        self.reply(self.show())
        self.reserve('first')
        self.assertRaises(InputError, self.reserve, 'second', case='other')
        attempts.record_planned_transition(self.project, request_id='first', state='started',
                                           reference='mock', **self.binding)
        self.assertRaises(InputError, self.reserve, 'second', case='other')

    def test_mixed_case_rejected_and_legacy_record_readable(self):
        fields = dict(stage='response', conditions=dict(proposal()['conditions'], case_parameters=[{'stage': 'gs'}]))
        self.assertRaisesRegex(ValueError, 'Conflicting', self.prepare_stage, 'mixed', **fields)
        with patch.object(self.api, '_stage_error', return_value=None):
            self.prepare_stage('legacy', **fields)
        summary = self.api.status(self.project)['summary']
        self.assertTrue(self.api._reservation_blocked(summary))
        self.assertEqual(summary['next_actions'][0]['action'], 'propose')

    def test_cli_binding_no_launch_or_terminal_declaration(self):
        reply = self.show()
        out = StringIO()
        with patch('subprocess.Popen') as process, patch.object(self.api, '_manual_accept') as manual:
            with redirect_stdout(out):
                self.assertEqual(self.api.main(['record-chat', str(self.project), '--reply', reply]), 0)
            process.assert_not_called()
            manual.assert_not_called()
        status = self.api.status(self.project)
        record = json.loads(out.getvalue())
        for key in ('project_id', 'proposal_id', 'proposal_sha256', 'packet_sha256',
                    'audit_sha256', 'attempt_summary_sha256'):
            self.assertEqual(record[key], status['displayed'][key])
        self.assertTrue(status['current_chat_confirmation'])
        self.assertTrue(status['current_confirmation'])
        for key in ('human_approved', 'solver_started', 'current_manual_confirmation', 'confirmations'):
            self.assertFalse(status[key])
        self.assertFalse(record['execution_authorized'])
        self.assertFalse(record['human_identity_verified'])
        self.assertRaises(InputError, self.reply, reply)
        self.assertEqual(len(self.api.status(self.project)['chat_confirmations']), 1)

    def test_exact_reply_thread_and_redisplay(self):
        self.assertRaises(InputError, self.reply, 'OK')
        old = self.show()
        reply = self.show()
        for bad in ('OK', 'continue', 'gs-declare', old, reply + ' no', reply[:-1]):
            self.assertRaises(InputError, self.reply, bad)
        with patch.dict(os.environ, CODEX_THREAD_ID='another'):
            self.assertRaises(InputError, self.reply, reply)
        self.reply(reply)
        with patch.dict(os.environ, CODEX_THREAD_ID=''):
            self.assertFalse(self.api.status(self.project)['current_confirmation'])
            self.assertRaises(InputError, self.reserve, 'first')
        self.show()
        self.assertRaises(InputError, self.reserve, 'first')

    def test_conditions_and_changed_attempt_summary(self):
        reply = self.show()
        self.assertRaises(InputError, self.reserve, 'first')
        self.reply(reply)
        self.new_plan(2)
        self.assertFalse(self.api.status(self.project)['current_confirmation'])
        new = self.show()
        self.assertRaises(InputError, self.reply, reply)
        self.assertRaises(InputError, self.reserve, 'first')
        attempts.reserve_planned_attempt(self.project, request_id='preview', case_id='other',
                                         kind='initial', **self.binding)
        self.assertRaises(InputError, self.reply, new)
        self.assertEqual(self.api.status(self.project)['summary']['next_actions'][0]['action'], 'display')

    def test_idempotence_duplicate_and_budget_across_versions(self):
        self.reply(self.show())
        a = self.reserve('one')
        self.assertTrue(a.pop('reservation_created'))
        replay = self.reserve('one')
        self.assertFalse(replay.pop('reservation_created'))
        self.assertEqual(a, replay)
        self.assertRaises(InputError, self.reserve, 'dup')
        self.finish('one')
        self.assertRaises(InputError, self.reserve, 'retry', 'retry')
        self.reserve('two', 'resume')
        self.finish('two')
        self.new_plan(2)
        self.reply(self.show())
        self.assertRaises(InputError, self.reserve, 'again')
        self.reserve('three', case='other')
        self.finish('three')
        self.assertRaises(InputError, self.reserve, 'four', 'resume', 'other')

    def test_cli_rejects_unconfirmed_and_replay_is_not_a_new_start(self):
        from contextlib import redirect_stderr
        reply = self.show()
        args = ['plan-attempt', str(self.project), '--confirmed', '--case', 'reference',
                '--kind', 'initial', '--request', 'first', '--proposal', self.binding['proposal_id'],
                '--sha256', self.binding['proposal_sha256']]
        with redirect_stderr(StringIO()):
            self.assertEqual(self.api.main(args), 2)
        self.reply(reply)
        for expected in (True, False):
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(self.api.main(args), 0)
            self.assertIs(json.loads(out.getvalue())['reservation_created'], expected)
        attempts.record_planned_transition(self.project, request_id='first', state='unknown',
                                           reference='no receipt', **self.binding)
        self.assertRaises(InputError, self.reserve, 'unrelated', case='other')

    def test_pin_change_invalidates_scope(self):
        pin = self.root / 'runtime'
        pin.write_bytes(b'original')
        self.api.propose(self.project, proposal(), inputs=self.source, pins=[pin])
        self.api.inspect(self.project)
        self.reply(self.show())
        with patch.object(self.api, '_checker_identity', wraps=self.api._checker_identity) as check:
            self.assertTrue(self.api.status(self.project)['current_confirmation'])
            check.assert_called_once_with()
        pin.write_bytes(b'modified')
        for missing in (False, True):
            if missing:
                pin.unlink()
            self.assertRaisesRegex(InputError, 'pinned file', self.api.display, self.project)
            status = self.api.status(self.project)
            self.assertFalse(status['current_confirmation'])
            action = status['summary']['next_actions'][0]
            self.assertEqual(action['action'], 'propose')
            self.assertIn(str(pin.resolve()), action['reason'])

    def test_next_response_in_gs_folder_does_not_need_new_save(self):
        self.project = self.root / 'responses'
        self.api.prepare(self.project, task_id='research_gs_workflow', purpose='mock response')
        plan = dict(proposal(), stage='response', cases=['reference', 'half', 'dt', 'short', 'long'])
        staged = self.stage(plan)
        self.binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        self.api.inspect(self.project)
        self.reply(self.show())
        self.reserve('first')
        self.finish('first')
        with patch.dict(os.environ, CODEX_THREAD_ID='other'):
            self.assertRaises(InputError, self.reserve, 'second', case='half')
        for case in plan['cases'][1:]:
            self.assertTrue(self.reserve(case, case=case)['reservation_created'])
            self.finish(case)
        self.stage(dict(proposal(), stage='gs'))
        actions = self.api.status(self.project)['summary']['next_actions']
        self.assertNotIn('gs-record', [a['action'] for a in actions])

    def test_response_exemption_is_explicit(self):
        self.assertTrue(self.api._response_only({'stage': 'rt'}))
        for plan in ({}, {'stage':'gs'}, {'stage':'unknown'}, {'stage':'response','stages':['gs']},
                     {'stage':'rt','conditions':{'stage':'ground_state'}}):
            self.assertFalse(self.api._response_only(plan))

    def test_gs_review_blocks_chat_and_new_reservations(self):
        self.api.prepare(self.root / 'gs', task_id='research_gs_workflow', purpose='mock GS')
        self.project = self.root / 'gs'
        self.new_plan(1)
        self.reply(self.show())
        self.reserve('first')
        self.finish('first')
        self.assertRaises(InputError, self.reserve, 'blocked', case='other')
        self.api.display(self.project)
        state = self.api.status(self.project)
        self.assertEqual(state['summary']['next_actions'][0]['action'], 'gs-record')
        self.assertRaises(InputError, self.reply, 'RUN wrong')

    def test_later_response_cannot_hide_unrecorded_gs(self):
        self.project = self.root / 'previous-gs'
        self.api.prepare(self.project, task_id='research_gs_workflow', purpose='mock GS')
        staged = self.stage(dict(proposal(), stage='gs'))
        self.binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
        self.api.inspect(self.project)
        self.reply(self.show())
        self.reserve('original')
        self.finish('original')
        self.stage(dict(proposal(), stage='response'))
        action = self.api.status(self.project)['summary']['next_actions'][0]
        self.assertEqual(action['action'], 'gs-record')
        self.assertIn(staged['id'], action['command'])

    def test_plain_plan_never_becomes_a_chat_launch(self):
        self.reply(self.show())
        attempts.reserve_planned_attempt(self.project, request_id='preview', case_id='reference',
                                         kind='initial', **self.binding)
        summary = self.api.status(self.project)['summary']
        self.assertEqual([a['action'] for a in summary['next_actions']], ['reconcile_attempt'])
        self.assertRaises(InputError, self.reserve, 'preview')

    def test_reconfirmation_does_not_adopt_previous_reservation(self):
        record = self.reply(self.show())
        self.reserve('first')
        result = self.api.status(self.project)
        self.assertEqual(result['attempts']['first']['confirmation_id'], record['id'])
        self.assertEqual(result['summary']['next_actions'][0]['action'], 'launch_or_release')
        self.reply(self.show())
        summary = self.api.status(self.project)['summary']
        self.assertEqual([a['action'] for a in summary['next_actions']], ['reconcile_attempt'])

    def test_copying_challenge_or_forging_a_local_event_cannot_confirm(self):
        self.new_plan(1, strict=True)
        reply = self.show()
        name, data = self.events.popitem()
        (self.project / name).write_bytes(data)
        for invalid in (None, b'bad json', b'{}'):
            self.events[name] = invalid
            self.assertRaises(InputError, self.reply, reply)
        for changes in (dict(origin='assistant'), dict(kind='gs-declare'), dict(event_id=''),
                        dict(binding=dict(self.bound, conversation_sha256='other')),
                        dict(binding=dict(self.bound, presentation_id='old'))):
            self.publish(**changes)
            self.assertRaises(InputError, self.reply, reply)
        self.assertRaises(InputError, self.reserve, 'unauthorized')
        self.publish()
        self.reply(reply)
        self.publish(event_id='replacement')
        fallback = self.api.status(self.project)['summary']['next_actions'][0]
        self.assertEqual((fallback['actor'], fallback['action']), ('human', 'accept'))
        self.assertIn('research accept ', fallback['command'])
        self.assertFalse(self.api.status(self.project)['current_chat_confirmation'])
        self.assertRaises(InputError, self.reserve, 'changed')
        self.assertRaises(InputError, self.reply, reply)
        self.events.clear()
        self.assertRaises(InputError, self.reserve, 'missing')

    def test_empty_inbox_offers_terminal_without_confirming(self):
        self.new_plan(1, strict=True)
        reply = self.show()
        self.events.clear()
        action = self.api.status(self.project)['summary']['next_actions'][0]
        self.assertIn('research accept ', action['terminal_fallback'])
        self.assertRaises(InputError, self.reply, reply)
        self.assertFalse(self.api.status(self.project)['current_confirmation'])
        self.publish()
        self.assertNotIn('terminal_fallback', self.api.status(self.project)['summary']['next_actions'][0])

    def test_host_unavailable_requires_terminal(self):
        self.new_plan(1, strict=True)
        reply = self.show()
        with patch.object(self.api, '_chat_available', return_value=False):
            self.assertEqual(self.api.status(self.project)['summary']['next_actions'][0]['action'], 'accept')
            self.assertRaises(InputError, self.reply, reply)

    def test_unresolved_removed_case_survives_new_inputs(self):
        self.reply(self.show())
        self.reserve('past')
        for state in ('reserved', 'started', 'unknown'):
            if state != 'reserved':
                attempts.record_planned_transition(self.project, request_id='past', state=state,
                                                   reference='mock', **self.binding)
            plan = proposal()
            plan['cases'] = ['different']
            self.stage(plan)
            self.api.inspect(self.project)
            packet = self.api.display(self.project)
            self.assertEqual(packet['unresolved_attempts'][0]['state'], state)
            self.assertEqual(packet['attempt_budget']['initial']['used'], 0)
            self.assertEqual(self.api.status(self.project)['summary']['next_actions'][0]['action'],
                             'reconcile_attempt')

    def test_old_gs_completion_remains_pending_after_new_proposal(self):
        self.project = self.root / 'gs-old'
        self.api.prepare(self.project, task_id='research_gs_workflow', purpose='synthetic')
        self.new_plan(1)
        old = self.binding.copy()
        self.reply(self.show())
        self.reserve('past')
        self.finish('past')
        self.source.write_text('{"x": 3}', encoding='utf-8')
        self.new_plan(2)
        self.api.display(self.project)
        action, = self.api.status(self.project)['summary']['next_actions']
        self.assertEqual(action['action'], 'gs-record')
        self.assertIn(old['proposal_id'], action['command'])
        self.assertIn(old['proposal_sha256'], action['command'])
        self.assertRaises(InputError, self.reserve, 'blocked')

    def test_receipt_reader_rejects_local_files_links_and_wrong_size(self):
        from types import SimpleNamespace
        directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, directory)
        path = self.root / 'receipt.json'
        path.write_bytes(b'{}')
        link = self.root / 'alias.json'
        link.symlink_to(path)
        with patch.object(self.api, '_chat_inbox', return_value=nullcontext(directory)):
            if os.geteuid() != 0:
                self.assertIsNone(self.read_host(path.name))
            self.assertRaises(OSError, self.read_host, link.name)
            # Model publisher ownership without changing the real file permissions.
            info = SimpleNamespace(st_uid=0, st_mode=0o100644, st_nlink=1, st_size=2)
            with patch('os.fstat', return_value=info):
                self.assertEqual(self.read_host(path.name), b'{}')
                for key, value in (('st_uid', 501), ('st_nlink', 2), ('st_mode', 0o100664),
                                   ('st_size', 8193), ('st_size', 3)):
                    with self.subTest(key=key), patch.object(info, key, value):
                        self.assertIsNone(self.read_host(path.name))

    def test_default_needs_explicit_reply_but_no_inbox(self):
        with patch.object(self.api, '_chat_available', side_effect=AssertionError), \
                patch.object(self.api, '_host_receipt', side_effect=AssertionError):
            reply = self.show()
            self.events.clear()
            self.assertRaises(InputError, self.reply, 'OK')
            accepted = self.reply(reply)
            self.assertEqual(accepted['source'], 'transcribed_chat_reply')
            self.assertFalse(accepted['human_identity_verified'])
            self.reserve('standard')
            status = self.api.status(self.project)
            self.assertEqual(status['summary']['confirmation_id'], accepted['id'])
            self.assertEqual(status['attempts']['standard']['confirmation_method'], accepted['source'])

    def test_host_policy_is_bound_to_the_proposal(self):
        self.new_plan(1, strict=True)
        self.reply(self.show())
        self.reserve('strict')
        self.assertEqual(self.api.status(self.project)['attempts']['strict']['confirmation_method'],
                         'host_chat_receipt')
        invalid = proposal()
        invalid['require_host_receipt'] = 'false'
        self.assertRaises(InputError, self.stage, invalid)


def resume_fixture(case, source_sha, request='source'):
    from salmonpy.checkpointing import CheckpointCapability
    from salmonpy._coupled_checkpoint import digest
    root = case.root / (case.project.name + ' resume data')
    root.mkdir()
    cap = CheckpointCapability('synthetic/1', ('save', 'restore'), (1,)).to_dict()
    compatibility = dict(schema='salmonpy.direct-compatibility/1',
        groups=[dict(name='field', role='field', ranks=[0])],
        participants=[dict(rank=0, group='field', field=cap, states={})])
    signature = dict(steps=3, input='mock', library='mock', materials=[], field_grid=[1]*3)
    payload = root / 'rank-0.json'
    payload.write_bytes(b'{"step":1,"states":{}}')
    (root / 'frames.json').write_bytes(b'[]')
    manifest = root / 'complete.json'
    manifest.write_text(json.dumps(dict(schema='salmonpy.native-direct/4', ranks=1, step=1,
        signature=signature, compatibility=compatibility, files={p.name:digest(p) for p in root.iterdir()})),
        encoding='utf-8')
    result = case.api.review_checkpoint_resume(case.project, root, request_id=request,
        proposal_sha256=source_sha, manifest_sha256=digest(manifest), resume=dict(signature=signature,
        compatibility=compatibility, identity=None, step=1, field_step=1, stop_step=3))
    case.assertFalse(result['execution_authorized'])
    return payload, result['checkpoint_resume']


def damage(payload, fault):
    if fault == 'missing':
        payload.unlink()
    elif fault == 'swap':
        manifest = payload.parent / 'complete.json'
        manifest.write_bytes(manifest.read_bytes() + b' ')
    else:
        payload.write_bytes(payload.read_bytes().replace(b'1', b'2'))

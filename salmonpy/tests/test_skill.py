"""Export the installed version's complete research instructions without setup."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class SkillExportTests(unittest.TestCase):
    def test_export_matches_canonical_files_and_refuses_overwrite(self):
        from salmonpy.skill import export, _source
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'research'
            with patch('subprocess.Popen', side_effect=AssertionError('export launched a process')):
                export(output)
            source = _source()
            expected = {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()}
            actual = {p.relative_to(output): p.read_bytes() for p in output.rglob('*') if p.is_file()}
            self.assertEqual(actual, expected)
            self.assertIn(Path('SKILL.md'), actual)
            self.assertIn(Path('references/validation.md'), actual)
            with self.assertRaises(FileExistsError):
                export(output)
            (output / 'SKILL.md').write_text('caller edits', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                export(output)
            self.assertEqual((output / 'SKILL.md').read_text(encoding='utf-8'), 'caller edits')
            repository = Path(__file__).resolve().parents[2] / 'skills' / 'salmonpy-optics-research'
            if repository.is_dir():
                canonical = {p.relative_to(repository): p.read_bytes() for p in repository.rglob('*') if p.is_file()}
                self.assertEqual(expected, canonical)


class ResearchWorkflowRoutingTests(unittest.TestCase):
    def test_mixed_launch_guidance(self):
        from salmonpy.skill import _source
        root = _source()
        skill = (root / 'SKILL.md').read_text(encoding='utf-8')
        self.assertIn('launch-mixed', skill)
        self.assertIn('references/research-workflows.md#mixed-gs', skill)
        guidance = (root / 'references/research-workflows.md').read_text(encoding='utf-8')
        for term in ('## Mixed GS', 'tddft_gs', 'hse-point', 'hse_reference_gs',
                     'launch-mixed', 'ingest-scheduler', 'RUNNING', 'reconcile_attempt'):
            self.assertIn(term, guidance)

        self.assertIn('references/research-workflows.md#recovery', skill)
        self.assertIn('## Recovery', guidance)
        for name in ('RESEARCH_WORKFLOWS.md', 'RESEARCH_WORKFLOWS.en.md'):
            workflow = (Path(__file__).resolve().parents[1] / name).read_text(encoding='utf-8')
            for term in ('review_restart', 'retry_step', 'scope=coupled', 'review_checkpoint_resume'):
                self.assertIn(term, workflow)

    def test_five_workflows_are_discoverable_and_link_existing_routes(self):
        from salmonpy.manual import load, search, task_details
        expected = {
            'research_gs_workflow': ('GS研究手順', 'GS research workflow', 'dft', 'dft_si'),
            'research_crystal_workflow': ('結晶応答研究手順', 'crystal response research workflow', 'tddft', 'tddft_response'),
            'research_optical_fdtd_workflow': ('光学フィット研究手順', 'optical fit FDTD research workflow', 'optical_materials', 'optical_fit_selection'),
            'research_mixed_workflow': ('混在計算研究手順', 'mixed materials research workflow', 'mixed_fdtd_sample', 'mpi_mixed_native'),
            'research_molecular_workflow': ('分子近接場研究手順', 'molecular near field research workflow', 'near_field_molecule_sample', None),
        }
        catalog = {task['id']: task for task in load()['tasks']}
        for identifier, (ja, en, route, module) in expected.items():
            with self.subTest(workflow=identifier):
                task = catalog[identifier]
                self.assertIn(route, task['advisory']['related_tasks'])
                for related in task['advisory']['related_tasks']:
                    self.assertIn(related, catalog)
                for lang, query in [('ja', ja), ('en', en)]:
                    self.assertIn(identifier, [item['id'] for item in search(query, lang=lang)['tasks']])
                    details = task_details(identifier, lang=lang)
                    self.assertTrue(details['translation_available'])
                    self.assertEqual(details['instruction_document'], task['guides'][lang])
                    self.assertIn(task['guide_section'][lang], details['instructions'][0]['text'])
                if module:
                    self.assertIn('salmonpy.examples.' + module,
                                  [item.get('module') for item in task['sample_files'] if isinstance(item, dict)])
                self.assertEqual(task['contracts'], [])
                self.assertTrue(task['advisory']['notes'])


class PostSCFReviewGuidanceTests(unittest.TestCase):
    def test_specialist_routes_do_not_restore_the_scf_only_exception(self):
        from salmonpy.manual import load, task_details
        tasks = {task['id']: task for task in load()['tasks']}
        for name in ('dft', 'convergence'):
            notes = ' '.join(tasks[name]['advisory']['notes'])
            self.assertNotIn('After an SCF-only request', notes)
            self.assertIn('even if converged', notes)
        for lang in ('ja', 'en'):
            detail = task_details('ase_tddft', lang=lang)
            first_stage = detail['instructions'][0]['text']
            self.assertIn('model.run(', first_stage)
            self.assertNotIn('response = respond(', first_stage)
            self.assertNotIn('with tddft_from_atoms(', first_stage)

    def test_ase_first_stage_finishes_after_gs_and_reports_in_both_languages(self):
        import contextlib
        import io
        import re
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.manual import task_details
        from salmonpy.errors import SCFReviewRequired
        for lang in ('ja', 'en'):
            detail = task_details('ase_tddft', lang=lang)
            blocks = re.findall(r'```python\n(.*?)```', detail['instructions'][0]['text'], re.S)
            stage = next(block for block in blocks if 'model.run(' in block)
            for converged, existing_report in ((True, None), (False, None), (False, Path('saved-review'))):
                with self.subTest(language=lang, converged=converged, existing_report=existing_report):
                    gs = SimpleNamespace(
                        directory=Path('new-gs'), converged=converged,
                        write_scf_report=Mock(return_value=Path('new-gs-review')),
                        tddft_initial_state=Mock(side_effect=AssertionError('started TDDFT')),
                    )
                    model = Mock()
                    if converged:
                        model.run.return_value = gs
                    else:
                        model.run.side_effect = SCFReviewRequired(gs, existing_report)
                    namespace = {'atoms': object(), 'pseudo': object(), 'engine': object()}
                    with patch('salmonpy.ase.dft_from_atoms', return_value=model), \
                            patch('salmonpy.crystal.respond', side_effect=AssertionError('propagated')), \
                            contextlib.redirect_stdout(io.StringIO()):
                        exec(compile(stage, 'ASE first stage', 'exec'), namespace)
                    model.run.assert_called_once()
                    gs.tddft_initial_state.assert_not_called()
                    self.assertEqual(gs.write_scf_report.call_count, int(existing_report is None))


class DirectResearchGuidanceTests(unittest.TestCase):
    def test_every_direct_task_retains_common_review_guidance(self):
        from salmonpy.manual import load, task_details
        for task in load()['tasks']:
            for lang in ('ja', 'en'):
                with self.subTest(task=task['id'], language=lang):
                    detail = task_details(task['id'], lang=lang)
                    notes = ' '.join(detail['global_advisory']['notes'])
                    self.assertIn('human confirmation', notes)
                    self.assertIn('every newly computed or changed GS', notes)
                    self.assertIn('approved series', notes)
                    self.assertIn('not solver enforcement', notes)


class ResearchPreparationTests(unittest.TestCase):
    def test_unsupported_platform_refuses_before_creating_workspace(self):
        from salmonpy import research
        from salmonpy.errors import InputError

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'workspace'
            with patch.object(research, 'os', type('Platform', (), {'name': 'nt'})):
                with self.assertRaisesRegex(InputError, 'POSIX local filesystem'):
                    research.prepare(target, task_id='research_gs_workflow', purpose='test')
            self.assertFalse(target.exists())
            target.mkdir()
            with patch.object(research, 'os', type('Platform', (), {'name': 'nt'})):
                with self.assertRaises(FileExistsError):
                    research.prepare(target, task_id='research_gs_workflow', purpose='test')
            self.assertEqual(list(target.iterdir()), [])

    @unittest.skipUnless(os.name == 'posix', 'Research folder writes require POSIX locking and directory sync')
    def test_five_tasks_prepare_inputs_and_review_without_starting_processes(self):
        from salmonpy.research import prepare, _TEMPLATES
        from salmonpy.skill import _source
        import json
        from salmonpy.manual import load
        tasks = {task['id'] for task in load()['tasks']}
        self.assertEqual(set(_TEMPLATES), {
            'research_gs_workflow',
            'research_crystal_workflow',
            'research_optical_fdtd_workflow',
            'research_mixed_workflow',
            'research_molecular_workflow',
        })
        package = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            for task, (filename, _, _) in _TEMPLATES.items():
                for lang in ('ja', 'en'):
                    with self.subTest(task=task, lang=lang):
                        target = Path(folder) / (task + '-' + lang + '-研究')
                        with patch('subprocess.Popen', side_effect=AssertionError('preparation launched a process')):
                            result = prepare(target, task_id=task, purpose='question', lang=lang)
                        self.assertIn(task, tasks)
                        self.assertEqual(result['task_id'], task)
                        self.assertFalse(result['current_manual_confirmation'])
                        readme = (target / 'README.md').read_text(encoding='utf-8')
                        self.assertIn('--task ' + task, readme)
                        self.assertIn('--lang ' + lang, readme)
                        self.assertIn('salmonpy.research propose', readme)
                        self.assertIn('salmonpy.research record-chat', readme)
                        self.assertIn('salmonpy.research accept', readme)
                        self.assertIn('gs-declare', readme)
                        self.assertIn('Mandatory stops', readme)
                        self.assertIn('SCF', readme)
                        self.assertIn('human' if lang == 'en' else '人間', readme)
                        self.assertIn('template' if lang == 'en' else 'ひな型', readme)
                        self.assertEqual((target / 'inputs' / filename).read_bytes(),
                                         (package / 'examples' / 'inputs' / filename).read_bytes())
                        self.assertIsInstance(json.loads((target / 'inputs' / filename).read_text(encoding='utf-8')), dict)
                        guide = 'RESEARCH_WORKFLOWS.en.md' if lang == 'en' else 'RESEARCH_WORKFLOWS.md'
                        self.assertEqual((target / 'workflow.md').read_bytes(), (package / guide).read_bytes())
                        self.assertEqual((target / 'skill' / 'SKILL.md').read_bytes(),
                                         (_source() / 'SKILL.md').read_bytes())
                        for name in ('comparison-plan.md', 'progress.md', 'site.md', 'research.json'):
                            self.assertTrue((target / name).is_file())
                        self.assertFalse(any(p.suffix in ('.sh', '.py') for p in target.rglob('*')))

    def test_invalid_requests_and_existing_destinations_do_not_change_user_files(self):
        from salmonpy.research import prepare
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'research'
            for options in (
                {'task_id': 'unknown', 'purpose': 'question'},
                {'task_id': 'research_gs_workflow', 'purpose': 'question', 'lang': 'xx'},
                {'task_id': 'research_gs_workflow', 'purpose': ' '},
            ):
                with self.assertRaises(InputError):
                    prepare(target, **options)
                self.assertFalse(target.exists())
            target.mkdir()
            owned = target / 'README.md'
            owned.write_text('user changes', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                prepare(target, task_id='research_optical_fdtd_workflow', purpose='question')
            self.assertEqual(owned.read_text(encoding='utf-8'), 'user changes')
            self.assertEqual(list(target.iterdir()), [owned])


class SkillReceiptRecordTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'posix', 'Research folder writes require POSIX locking and directory sync')
    def test_progress_records_the_folder_skill_digest_that_hook_receipts_report(self):
        import hashlib
        import json
        from salmonpy.research import prepare
        from salmonpy.skill import hook_context
        from salmonpy._version import __version__
        context = hook_context({'hook_event_name': 'SessionStart'})['hookSpecificOutput']['additionalContext']
        receipt = json.loads(context.split('\n\n', 1)[0])
        with tempfile.TemporaryDirectory() as folder:
            for lang, heading in (('ja', '## Skillの受領'), ('en', '## Skill receipt')):
                with self.subTest(lang=lang):
                    target = Path(folder) / lang
                    prepare(target, task_id='research_gs_workflow', purpose='question', lang=lang)
                    digest = hashlib.sha256((target / 'skill' / 'SKILL.md').read_bytes()).hexdigest()
                    progress = (target / 'progress.md').read_text(encoding='utf-8')
                    self.assertIn(heading, progress)
                    self.assertIn('SALMONpy ' + __version__ + '、SHA256 `' + digest + '`'
                                  if lang == 'ja' else
                                  'SALMONpy ' + __version__ + ', SHA256 `' + digest + '`', progress)
                    self.assertNotIn('{skill_sha256}', progress)
                    record = json.loads((target / 'research.json').read_text(encoding='utf-8'))
                    self.assertEqual(record['skill_sha256'], digest)
                    # A session supplied by this installation reports the same version and digest.
                    self.assertEqual(receipt['sha256'], digest)
                    self.assertEqual(receipt['package_version'], __version__)

    def test_hook_config_keeps_json_on_stdout_and_advises_placement_on_stderr(self):
        import contextlib
        import io
        import json
        from salmonpy.skill import main
        output = io.StringIO()
        errors = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            main(['hook-config', '--host', 'claude'])
        self.assertIn('SessionStart', json.loads(output.getvalue())['hooks'])
        advice = errors.getvalue()
        self.assertIn('research folder', advice)
        self.assertIn('not in the SALMONpy development repository', advice)
        self.assertIn('not both', advice)
        self.assertIn('progress.md', advice)


class RemovedSkillPrepareTests(unittest.TestCase):
    def test_skill_prepare_is_removed_and_writes_nothing(self):
        import contextlib
        import io
        from salmonpy import skill
        self.assertFalse(hasattr(skill, 'prepare'))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'research'
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as stop:
                skill.main(['prepare', str(target), '--workflow', 'optical-fit'])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn('invalid choice', errors.getvalue())
            self.assertFalse(target.exists())


class SkillHookTests(unittest.TestCase):
    def test_context_contains_exact_body_and_digest_without_processes(self):
        import hashlib
        import json
        from salmonpy.skill import hook_context, _source
        with patch('subprocess.Popen', side_effect=AssertionError('hook launched process')):
            result = hook_context({'hook_event_name': 'SessionStart'}, full=True)
        context = result['hookSpecificOutput']['additionalContext']
        data = (_source() / 'SKILL.md').read_bytes()
        receipt, body = context.split('\n\n', 1)
        self.assertEqual(body, data.decode('utf-8'))
        self.assertEqual(json.loads(receipt)['sha256'], hashlib.sha256(data).hexdigest())
        self.assertEqual(result['hookSpecificOutput']['hookEventName'], 'SessionStart')
        self.assertNotIn('continue', result)

    def test_unsupported_event_is_not_a_permission_decision(self):
        from salmonpy.skill import hook_context
        with self.assertRaises(ValueError):
            hook_context({'hook_event_name': 'PreToolUse'})

    def test_config_roundtrip_from_unrelated_directory(self):
        import json
        import subprocess
        from salmonpy.skill import hook_config
        for host in ('codex', 'claude'):
            config = hook_config(host)
            handler = config['hooks']['SessionStart'][0]['hooks'][0]
            with tempfile.TemporaryDirectory(prefix='研究 hook ') as folder:
                completed = subprocess.run(handler['command'], shell=True, cwd=folder,
                    input=json.dumps({'hook_event_name': 'SessionStart'}),
                    text=True, encoding='utf-8', capture_output=True, timeout=10)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            context = json.loads(completed.stdout)['hookSpecificOutput']['additionalContext']
            receipt = json.loads(context.split('\n\n', 1)[0])
            # Codex has no preview threshold and receives the whole body.
            self.assertEqual(receipt['supplied'], 'full' if host == 'codex' else 'core')
            self.assertEqual(handler['command'].endswith('hook --full'), host == 'codex')
            if host == 'claude':
                self.assertLessEqual(len(context), 10000)


    def test_packaged_skill_resolves_references_from_its_own_directory(self):
        import hashlib
        import json
        from salmonpy.skill import hook_context, _source
        original = _source()
        with tempfile.TemporaryDirectory(prefix='導入版 ') as folder:
            installed = Path(folder) / 'salmonpy' / 'skills' / 'salmonpy-optics-research'
            import shutil
            shutil.copytree(original, installed)
            with patch('salmonpy.skill._source', return_value=installed):
                result = hook_context({'hook_event_name': 'SessionStart', 'source': 'compact'}, full=True)
            receipt, body = result['hookSpecificOutput']['additionalContext'].split('\n\n', 1)
            receipt = json.loads(receipt)
            self.assertEqual(Path(receipt['source']).parent, installed)
            self.assertTrue((Path(receipt['source']).parent / 'references/workflows.md').is_file())
            self.assertEqual(receipt['sha256'], hashlib.sha256(body.encode('utf-8')).hexdigest())

    def test_missing_or_oversized_body_does_not_supply_partial_context(self):
        from salmonpy.skill import hook_context
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            with patch('salmonpy.skill._source', return_value=source):
                with self.assertRaises(FileNotFoundError):
                    hook_context({'hook_event_name': 'SessionStart'})
                (source / 'SKILL.md').write_bytes(b'x' * 131073)
                with self.assertRaisesRegex(ValueError, '128 KiB'):
                    hook_context({'hook_event_name': 'SessionStart'})
                marker = '<!-- salmonpy-skill-core-end: core -->\n'
                cases = (
                    ('no marker', '# Skill\n\ntext\n', 'exactly once'),
                    ('two markers', '# Skill\n' + marker + marker, 'exactly once'),
                    ('marker before title', marker + '\n# Skill\n', 'precede'),
                    ('core over cap', '# Skill\n' + 'x' * 10000 + '\n' + marker, '10000-character'),
                )
                for name, text, message in cases:
                    with self.subTest(name):
                        (source / 'SKILL.md').write_bytes(('---\nname: s\n---\n' + text).encode('utf-8'))
                        with self.assertRaisesRegex(ValueError, message):
                            hook_context({'hook_event_name': 'SessionStart'})
                        # The whole body remains available to uncapped hosts.
                        context = hook_context({'hook_event_name': 'SessionStart'}, full=True)
                        self.assertIn(text, context['hookSpecificOutput']['additionalContext'])

    def test_bad_hook_json_returns_error_without_context_or_permission(self):
        import os
        import subprocess
        import sys
        root = Path(__file__).resolve().parents[2]
        env = dict(os.environ, PYTHONPATH=str(root))
        completed = subprocess.run([sys.executable, '-m', 'salmonpy.skill', 'hook'],
            input='{', capture_output=True, text=True, encoding='utf-8', env=env, timeout=10)
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stdout, '')
        self.assertNotIn('Traceback', completed.stderr)


    def test_full_context_requires_reading_before_any_research_answer(self):
        import json
        from salmonpy.skill import hook_context, _source
        context = hook_context({'hook_event_name': 'SessionStart'}, full=True)['hookSpecificOutput']['additionalContext']
        receipt_text, body = context.split('\n\n', 1)
        receipt = json.loads(receipt_text)
        self.assertLessEqual(len(receipt_text.encode('utf-8')), 2048)
        self.assertEqual(receipt['supplied'], 'full')
        instruction = receipt['read_before_research']
        self.assertIn('Read the entire Skill before any research answer or action', instruction)
        self.assertIn('complete saved Hook output', instruction)
        self.assertIn('source file', instruction)
        for guidance in ('grid → time step → k points', 'compare the full spectra'):
            self.assertIn(guidance, receipt['read_before_research'])
            self.assertIn(guidance, body.split('## Research stages', 1)[0])
        self.assertIn('If a research folder exists', instruction)
        self.assertIn('before answering even a brief question', instruction)
        self.assertIn('package_version and SHA256 in the Skill receipt section of progress.md', instruction)
        self.assertIn('"Hookで全文受領" for direct Hook context', instruction)
        self.assertIn('tool-results file for saved Hook output', instruction)
        self.assertIn('source for the Skill file. A receipt', instruction)
        self.assertIn('human review steps. For brief', instruction)
        self.assertEqual(receipt['body_bytes'], len((_source() / 'SKILL.md').read_bytes()))
        self.assertEqual(len(body.encode('utf-8')), receipt['body_bytes'])

    def test_default_context_is_the_complete_core_within_the_host_cap(self):
        import hashlib
        import json
        from salmonpy.skill import hook_context, _source
        context = hook_context({'hook_event_name': 'SessionStart'})['hookSpecificOutput']['additionalContext']
        # The Hook rejects core output above this cap.
        self.assertLessEqual(len(context), 10000)
        receipt_text, core = context.split('\n\n', 1)
        receipt = json.loads(receipt_text)
        data = (_source() / 'SKILL.md').read_bytes()
        text = data.decode('utf-8')
        self.assertEqual(receipt['supplied'], 'core')
        self.assertEqual(receipt['sha256'], hashlib.sha256(data).hexdigest())
        self.assertEqual(receipt['body_bytes'], len(data))
        self.assertEqual(receipt['supplied_chars'], len(core))
        instruction = receipt['read_before_research']
        self.assertIn('core only', instruction)
        self.assertIn('read the source file from the core-end marker to the end', instruction)
        # Field evaluation: without this, quick parameter questions were answered from the core alone.
        self.assertIn('including brief parameter, convergence or method questions', instruction)
        self.assertIn('quick parameter advice', core)
        self.assertIn('human review steps. For brief', instruction)
        for guidance in ('grid → time step → k points', 'compare the full spectra'):
            self.assertIn(guidance, instruction)
            self.assertIn(guidance, core.split('## Research stages', 1)[0])
        # The core is an exact slice of the file: title and mandatory stops, through the marker.
        # Every session receives it, so procedures stay in the rest of the file.
        self.assertTrue(core.startswith('# '))
        self.assertIn(core, text)
        self.assertIn('## Mandatory stops', core)
        self.assertIn('Only this section defines the mandatory stops.', core)
        self.assertIn('- Never act for the human.', core)
        self.assertIn('Never run gs-declare.', core)
        self.assertIn('read the rest of this file', core)
        self.assertIn('research stages, harness commands', instruction)
        self.assertTrue(core.endswith('-->'))
        self.assertIn('salmonpy-skill-core-end', core)
        self.assertLessEqual(len(context), 5000)
        rest = text.split(core, 1)[1]
        for heading in ('## Session notebook', '## Research stages go through the harness',
                        '### If the human declines the harness',
                        '## Establish the next useful action', '## Domain cautions'):
            self.assertNotIn(heading, core)
            self.assertIn(heading, rest)
        self.assertLess(rest.index('## Research stages go through the harness'),
                        rest.index('## Establish the next useful action'))

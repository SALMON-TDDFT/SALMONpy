from _subprocess import check_source_python_output
import unittest
import importlib
from salmonpy.manual import load, search, task_details

class ManualTest(unittest.TestCase):
    def test_tddft_dimension_guidance_is_advisory_and_point_cost_based(self):
        found = []
        def inspect(value):
            if isinstance(value, dict):
                if 'dimension_guidance' in value:
                    found.append(value['dimension_guidance'])
                for child in value.values():
                    inspect(child)
            elif isinstance(value, list):
                for child in value:
                    inspect(child)
        inspect(load())
        self.assertTrue(found)
        for guidance in found:
            self.assertNotIn('tddft_default_recommendation', guidance)
            self.assertNotIn('recommended_3d_electronic_backends', guidance)
            self.assertEqual(guidance['status'], 'advisory')
            self.assertIn('point', guidance['cost_guidance'].lower())
        for identifier in ('native_coupled', 'mixed_fdtd_sample', 'tddft'):
            for language in ('ja', 'en'):
                detail = task_details(identifier, lang=language)
                text = str(detail)
                self.assertNotIn('TDDFTはまず1次元を推奨', text)
                self.assertNotIn('TDDFT starts with 1D', text)

    def test_user_facing_hse_names_and_entry_guidance(self):
        from importlib.resources import files
        import json
        d=load()
        for task in d['tasks']:
            fields={k:task.get(k) for k in ('intent','intent_i18n','inputs','outputs','keywords','advisory')}
            text=json.dumps(fields,ensure_ascii=False).casefold()
            for internal_label in ('高速pr','fast-pr','fast pr'):
                self.assertNotIn(internal_label,text,task['id'])
        for name in ('README.md','README.en.md','AI_USAGE.md','FAST_HSE_SYMMETRY.md','FAST_HSE_SYMMETRY.en.md'):
            text=files('salmonpy').joinpath(name).read_text(encoding='utf-8').casefold()
            for internal_label in ('高速pr','fast-pr','fast pr'):
                self.assertNotIn(internal_label,text,name)
        for name in ('COUPLED.md', 'COUPLED.en.md'):
            text = files('salmonpy').joinpath(name).read_text(encoding='utf-8')
            self.assertIn('salmonpy.native-direct/4', text)
            self.assertNotIn('salmonpy.native-direct/2', text)
            self.assertNotIn('salmonpy.native-direct/3', text)
            self.assertNotIn('original compatible reader', text)
            self.assertNotIn('solver-direct/2', text)
            self.assertNotIn('旧保存データは対応する元の版', text)
        guide=files('salmonpy').joinpath('FAST_HSE_SYMMETRY.md').read_text(encoding='utf-8')
        self.assertIn('allow_symmetry=True',guide)
        self.assertIn('同じMPI分割',guide)
        self.assertIn('円偏光',guide)
        self.assertIn('docs/development/',guide)
        ja=files('salmonpy').joinpath('DFT.md').read_text(encoding='utf-8')
        self.assertNotIn('UPFのPAW、ultrasoft、SOCは拒否',ja)
        self.assertNotIn('擬ポテンシャルをダウンロードする処理はありません',ja)
        self.assertIn('spin_orbit=True',ja)
        self.assertIn('PSEUDOPOTENTIALS.md',ja)
        for name in ('README.md','README.en.md'):
            text=files('salmonpy').joinpath(name).read_text(encoding='utf-8')
            self.assertIn('mpi_mixed_native',text)
        self.assertIn('Configuration of this sample',files('salmonpy').joinpath('README.en.md').read_text(encoding='utf-8'))

        retained=next(t for t in d['tasks'] if t['id']=='retained_native_gs')
        constraints=' '.join(retained['advisory']['notes'])
        self.assertNotIn('Full SCF checkpoints, SOC/+U/DC GS',constraints)
        self.assertNotIn('legacy sources/default preparation',constraints)
        self.assertIn('save_scf',constraints)
        from salmonpy.native_gs import NativeGSState
        self.assertTrue(callable(NativeGSState.set_scf_spin_field))
        for id_ in ('checkpoint_compatibility','retained_native_gs','shared_standard_tddft','nickel_soc_smoke'):
            task=next(t for t in d['tasks'] if t['id']==id_)
            self.assertTrue(any('set_scf_spin_field([0., 0., 0.])' in c
                                and 'continue SCF at zero field' in c for c in task['advisory']['notes']))

        for name in ('GS_ARCHIVE.md','GS_ARCHIVE.en.md'):
            text=files('salmonpy').joinpath(name).read_text(encoding='utf-8')
            self.assertIn('SerialRestartConverter',text.split('```')[0])
        for name in ('CHECKPOINTING.md','CHECKPOINTING.en.md'):
            text=files('salmonpy').joinpath(name).read_text(encoding='utf-8')
            self.assertIn('execution_mode="checked"',text)
            self.assertIn('SOC',text)


    def test_reviewed_routes_and_example_scope(self):
        tasks = {task['id']: task for task in load()['tasks']}
        linked = {
            'runtime': ['salmonpy.runtimes/1', 'salmonpy.runtime/1'],
            'runtime_job_validation': ['salmonpy.runtime-job/1'],
            'point_runs': ['salmonpy.point-run/1', 'salmonpy.point-snapshot/1'],
            'point_checkpoint': ['salmonpy.point-checkpoint/1'],
            'structure_batch': ['salmonpy.structure-batch/1', 'salmonpy.structure-batch-results/1'],
            'gs_archive': ['salmonpy.gs/2'],
        }
        for task_id, schemas in linked.items():
            for schema in schemas:
                with self.subTest(task=task_id, schema=schema):
                    self.assertIn(schema, tasks[task_id]['contracts'])
                    self.assertTrue(tasks[task_id]['contract_bindings'][schema])
        coupled = tasks['native_coupled']
        self.assertNotIn('execution_contract', coupled)
        self.assertEqual(coupled['example_layout']['points_per_material_group'], 1)
        self.assertIn('shared_model=True', str(coupled['advisory']))
        self.assertIn('repartition=True', coupled['subcycled_persistence'])
        self.assertNotIn('no MPI, numerical conversion, restart,', tasks['point_runs']['environment']['scope'])
        self.assertEqual(tasks['structure_batch']['environment']['import_requires'], ['numpy'])

    def test_material_guides_are_packaged(self):
        from importlib.resources import files
        for name in ('FDTD_MATERIALS.md', 'FDTD_MATERIALS.en.md', 'DISTRIBUTED.md', 'DISTRIBUTED.en.md',
                     'FIELDS.md', 'FIELDS.en.md'):
            self.assertTrue(files('salmonpy').joinpath(name).is_file(), name)

    def test_representative_sample_preparation_and_resource_notes(self):
        tasks = {task['id']: task for task in load()['tasks']}
        for task_id in ('mixed_fdtd_sample', 'near_field_molecule_sample'):
            notes = ' '.join(tasks[task_id]['advisory']['notes']).casefold()
            self.assertNotIn('unmeasured', notes)
            self.assertNotIn('was not measured', notes)
            self.assertIn('rss', notes)
            self.assertIn('shared', notes)
        samples = tasks['mixed_fdtd_sample']['sample_files']
        paths = [item['path'] if isinstance(item, dict) else item for item in samples]
        self.assertIn('examples/inputs/mpi_mixed_native.json', paths)
        for language in ('ja', 'en'):
            detail = task_details('mixed_fdtd_sample', lang=language, full=True)
            text = detail['instructions'][0]['text']
            self.assertIn('--write-input NEW_CONDITIONS.json', text)
            self.assertIn('--input NEW_CONDITIONS.json', text)
        # Source and installed packages use their matching canonical Skill copy.
        source = __import__('salmonpy.skill', fromlist=['_source'])._source()
        text = (source / 'references/workflows.md').read_text(encoding='utf-8')
        self.assertIn('--write-input NEW_CONDITIONS.json', text)
        self.assertIn('far-field observation', text)
        for language in ('ja', 'en'):
            optical = task_details('optical_materials', lang=language, full=True)
            guidance = optical['instructions'][0]['text']
            self.assertIn('cp-epsilon-infinity-ge-1-im_rel', guidance)
            self.assertIn('FDTD_MATERIALS', guidance)
            self.assertIn('TiO2', guidance)
        skill = (source / 'SKILL.md').read_text(encoding='utf-8')
        self.assertIn('After every newly computed/changed GS', skill)
        self.assertIn('even if converged', skill)
        self.assertNotIn('A pre-authorized downstream workflow may', skill)
        self.assertIn('without changing them automatically', ' '.join(skill.split()))
        for task_id in ('dft', 'convergence'):
            notes = ' '.join(tasks[task_id]['advisory']['notes'])
            self.assertIn('The user decides on downstream use or further SCF', notes)
        convergence = tasks['convergence']
        modules = {item['module'] for item in convergence['sample_files']}
        self.assertIn('salmonpy.examples.convergence_plan', modules)
        self.assertIn('salmonpy.examples.tddft_convergence', modules)
        self.assertIn('allow_unconverged=True', ' '.join(convergence['advisory']['notes']))
        restart_notes = ' '.join(tasks['checkpoint_compatibility']['advisory']['notes'])
        self.assertIn('common checkpoint admission API', restart_notes)
        self.assertIn('backend-specific repartition', restart_notes)
        self.assertIn('Do not pass those options to the common API', restart_notes)
        for language in ('ja', 'en'):
            guide = task_details('checkpoint_compatibility', lang=language, full=True)
            text = guide['instructions'][0]['text']
            for entry in ('--direct-resume', 'repartition=True', 'feedback --resume'):
                self.assertIn(entry, text)

    def test_tasks_and_examples(self):
        d=load()
        self.assertEqual(len({t['id'] for t in d['tasks']}),len(d['tasks']))
        from importlib.resources import files
        for task in d['tasks']:
            for sample in task.get('sample_files', []):
                path = sample['path'] if isinstance(sample, dict) else sample
                if path.startswith('examples/'):
                    self.assertTrue(files('salmonpy').joinpath(path).is_file(), (task['id'], path))
                if isinstance(sample, dict) and 'module' in sample:
                    self.assertTrue(importlib.util.find_spec(sample['module']), sample['module'])
            self.assertTrue(task['instructions'])
            self.assertIn(task['external_input_source'],d['sources'])
            available=all(importlib.util.find_spec(name) is not None for name in task.get('environment',{}).get('import_requires',[]))
            for api in (task['api'] if available else []):
                requirements = task.get('environment', {}).get('api_import_requires', {}).get(api, [])
                if not all(importlib.util.find_spec(name) is not None for name in requirements):
                    continue
                parts=api.split('.')
                obj=importlib.import_module('.'.join(parts[:2]))
                for name in parts[2:]: obj=getattr(obj,name)
            for code in task['examples']: compile(code,task['id'],'exec')
        # A lightweight task must not inherit unrelated solver examples.
        import ast
        scopes = {'geometry': {'salmonpy.geometry'}, 'pulse': {'salmonpy.fields'},
                  'spectrum': {'salmonpy.analysis'},
                  'sbe': {'salmonpy.sbe', 'salmonpy.crystal', 'salmonpy.fields'}}
        for task in d['tasks']:
            if task['id'] not in scopes:
                continue
            imports = {node.module for code in task['examples']
                       for node in ast.walk(ast.parse(code))
                       if isinstance(node, ast.ImportFrom) and node.module
                       and node.module.startswith('salmonpy')}
            self.assertTrue(imports, task['id'])
            self.assertLessEqual(imports, scopes[task['id']], task['id'])
        for id_ in ('pulse', 'tddft', 'spectrum'):
            guide = task_details(id_, lang='en', full=True)['instructions'][0]['text']
            self.assertNotIn('One point per solver group and one solver initialization per process', guide)
            self.assertNotIn('Periodic structures, rotated geometry,', guide)
        for lang in ('ja', 'en'):
            guide = task_details('ld', lang=lang, full=True)['instructions'][0]['text']
            self.assertIn('optical_materials', guide)
            self.assertNotIn('光学定数表の同梱はしません', guide)
            self.assertNotIn('Experimental tables must be supplied by the user.', guide)

        radiation = next(task for task in d['tasks'] if task['id'] == 'dipole_radiation')
        selection = radiation['advisory']['purpose_selection']
        self.assertEqual(set(selection), {'spatial_near_field_excitation', 'far_field_radiation',
                                          'point_field_coupling', 'back_action'})
        self.assertIn('isolated_tddft', selection['spatial_near_field_excitation'])
        self.assertIn('higher multipoles', selection['far_field_radiation'])
        for lang, heading in (('ja', '励起と放射の目的で選ぶ'),
                              ('en', 'Choose by excitation and radiation goals')):
            guide = task_details('dipole_radiation', lang=lang, full=True)['instructions'][0]['text']
            self.assertIn(heading, guide)
            self.assertIn('select_molecular_field', guide)
            self.assertIn('MolecularFeedbackStepper', guide)
            self.assertIn('DipoleMap', guide)

    def test_tddft_current_sign_is_charge_current(self):
        task = next(t for t in load()['tasks'] if t['id'] == 'tddft')
        self.assertIn('physical charge-current density j', task['outputs'])
        self.assertIn('J = -j', task['outputs'])
        self.assertIn('do not negate again', task['outputs'])

    def test_search(self):
        for query,expected in [('バンド図を描きたい','bands'),('TDDFT','tddft'),('ドルーデ','ld'),('runtime','runtime'),
                               ('grid_file','structure_batch'),('格子場バッチ','structure_batch'),
                               ('FDTD 近接場 分子 一方向','isolated_tddft'),
                               ('FDTD molecular one-way excitation','isolated_tddft'),
                               ('分子 MPI 内部並列','isolated_tddft'),
                               ('molecular inner MPI','isolated_tddft'),
                               ('分子空間並列','isolated_tddft'),
                               ('molecular spatial decomposition','isolated_tddft'),
                               ('分子混合並列','isolated_tddft'),
                               ('molecular mixed MPI','isolated_tddft'),
                               ('分子MPI分割変更','isolated_tddft'),
                               ('molecular repartition','isolated_tddft'),
                               ('分子 半ステップ','isolated_tddft'),
                               ('molecular clock','isolated_tddft'),
                               ('方向別の格子幅','coordinate_fdtd_state'),
                               ('reference_grid','coordinate_fdtd_state'),
                               ('局所格子 分子 戻り場','local_molecular_feedback'),
                               ('local molecular feedback','local_molecular_feedback'),
                               ('保持GSから分子TDDFT','retained_native_gs'),
                               ('retained molecular GS','retained_native_gs'),
                               ('分子GS読み込み','retained_native_gs'),
                               ('molecular GS orbital import','retained_native_gs')]:
            self.assertEqual(search(query)['tasks'][0]['id'], expected, msg=query)
        for query in ('はじめて','初めて','最初の計算','first calculation','getting started'):
            self.assertEqual(search(query)['tasks'][0]['id'],'first_calculation')
        for query in ('金をフィット', '実験データをフィッティング', 'LD fit'):
            self.assertIn('ld_fit', {t['id'] for t in search(query)['tasks']})
        for query in ('automatic band path', 'バンド経路を自動設定'):
            self.assertTrue({'bands', 'ase'} & {t['id'] for t in search(query)['tasks']})
        self.assertEqual(search('unrecognizedxyz')['tasks'],[])
        with self.assertRaises(ValueError):search('')

    def test_search_routing_and_bounded_details(self):
        import json
        import subprocess
        import sys
        from salmonpy.manual import task_details
        for query in ('LDとSBEとTDDFTを混ぜて多層膜を計算',
                      'combine LD SBE TDDFT in a multilayer',
                      'TDDFTとFDTDをつなぎたい', 'connect TDDFT and FDTD', 'TDDFT FDTD'):
            result=search(query)
            self.assertEqual(result['tasks'][0]['id'],'native_coupled')
            self.assertLessEqual(len(result['tasks']),5)
            self.assertLess(len(json.dumps(result,ensure_ascii=False)),100000)
            self.assertTrue(all('instructions' not in t for t in result['tasks']))
        self.assertIn('retained_native_gs',{t['id'] for t in search('retain',lang='en')['tasks']})
        self.assertEqual(search('task_details')['tasks'][0]['id'],'public_api')
        detail=task_details('checkpoint_compatibility',lang='en',full=True)
        self.assertEqual([i['heading'] for i in detail['instructions']],['en'])
        self.assertIn('CheckpointSchedule',detail['instructions'][0]['text'])
        with self.assertRaises(ValueError):task_details('unknown-task')
        with self.assertRaises(ValueError):search('test',limit=0)
        from unittest.mock import patch
        # The CLI emits UTF-8 even when the parent uses a Windows code page.
        with patch('locale.getpreferredencoding', return_value='cp1252'), \
                patch('locale.getencoding', return_value='cp1252', create=True):
            out = check_source_python_output(
                [sys.executable, '-m', 'salmonpy.manual', '--lang', 'en',
                 '--task', 'checkpoint_compatibility'], text=True, encoding='utf-8',
            )
        self.assertEqual(json.loads(out)['id'],'checkpoint_compatibility')
        from salmonpy.manual import _guide_sections
        data=load()
        for task in data['tasks']:
            for lang in ('ja','en'):
                page=task_details(task['id'],lang=lang)
                whole=task_details(task['id'],lang=lang,full=True)
                text=whole['instructions'][0]['text']
                parts=_guide_sections(text)
                self.assertEqual(''.join(p['text'] for p in parts),text)
                chosen=next(p for p in parts if p['id']==page['selected_section'])
                self.assertEqual(page['instructions'][0]['text'],chosen['text'])
                self.assertLess(len(chosen['text']),12000,task['id'])
                self.assertTrue(chosen['text'].split('\n',1)[-1].strip(),task['id'])
                self.assertEqual(page['advisory'],task['advisory'])
                self.assertEqual(page['contracts'],task['contracts'])
                other=task_details(task['id'],lang=lang,section=parts[-1]['id'])
                self.assertEqual(other['instructions'][0]['text'],parts[-1]['text'])
                self.assertEqual(page['instruction_language'],whole['instruction_language'])
        text='# Title\n\n```python\n## not a section\n```\n\n## Real\nBody\n'
        self.assertEqual([p['title'] for p in _guide_sections(text)],['Title','Real'])
        with self.assertRaises(ValueError): task_details('ld',section='missing')
        with self.assertRaises(ValueError): task_details('ld',section='0',full=True)
        clock = next(task for task in load()['tasks'] if task['id'] == 'isolated_tddft')['half_step_contract']
        self.assertEqual(clock['electronic_step_n_field_tick'], '2*n+1')
        self.assertNotIn('electronic_local_step_n_tick', clock)
        detail=task_details('isolated_tddft',lang='en')
        section=detail['instruction_sections'][-1]['id']
        cmd=[sys.executable,'-m','salmonpy.manual','--lang','en','--task','isolated_tddft']
        selected=json.loads(check_source_python_output(cmd+['--section',section],text=True,encoding='utf-8'))
        self.assertEqual(selected['selected_section'],section)
        whole=json.loads(check_source_python_output(cmd+['--full'],text=True,encoding='utf-8'))
        self.assertEqual(whole['instruction_scope'],'full')
        self.assertGreater(len(whole['instructions'][0]['text']),len(selected['instructions'][0]['text']))
        import shlex
        english=task_details('first_calculation',lang='en')
        section=next(item['id'] for item in english['instruction_sections']
                     if item['title']=='Optical-science research with an AI assistant')
        command=shlex.split(english['section_command'].replace('SECTION_ID',section))
        selected=json.loads(check_source_python_output([sys.executable]+command[1:],text=True,encoding='utf-8'))
        self.assertEqual(selected['instruction_language'],'en')
        # Shared guides require a deliberate entry point for every task/language.
        owners={}
        for task in data['tasks']:
            for ref in task['instructions']:
                owners.setdefault(ref['document'],set()).add(task['id'])
        for task in data['tasks']:
            for ref in task['instructions']:
                if len(owners[ref['document']])>1:
                    self.assertIn(ref['heading'],task['guide_section'],task['id'])
        entries={
            'scf_resume': ('SCFの途中停止・メモリ内保存／再開','Active SCF pause and in-memory snapshots'),
            'molecular_feedback': ('分子の電気・軌道磁気応答を反復して戻す（実験的）','Iterated molecular electric/orbital-magnetic feedback (experimental)'),
            'local_molecular_feedback': ('入力ファイルを用意する','Prepare external inputs'),
            'runtime_job_validation': ('同じジョブ内で検証結果を再利用する','Reuse verification within one job'),
        }
        for id_,titles in entries.items():
            for lang,title in zip(('ja','en'),titles):
                page=task_details(id_,lang=lang)
                self.assertEqual(page['instructions'][0]['text'].splitlines()[0].lstrip('# '),title)

        self.assertIn('Optical-science research',selected['instructions'][0]['text'])
        japanese=task_details('first_calculation',lang='ja',section=section)
        self.assertNotEqual(selected['instructions'][0]['text'],japanese['instructions'][0]['text'])
        hse=task_details('shared_fast_hse',lang='en')
        self.assertIn('salmonpy.fast_hse_mpi.NativeFastHSEBackend.open_registry',hse['api'])
        constraints=' '.join(hse['advisory']['notes'])
        self.assertIn('sp_fast_hse_registry_protocol()==1',constraints)
        self.assertNotIn('Different inputs/symmetry groups, threaded entry and automatic rank-plan changes remain unsupported.',constraints)
        guide=task_details('shared_fast_hse',lang='en',full=True)['instructions'][0]['text']
        self.assertIn('open_registry',guide)



    def test_portable_guidance(self):
        d=load()
        self.assertIn('environment',search('バンド'))
        import json
        for task in d['tasks']:
            text=json.dumps(task,ensure_ascii=False)
            for host_path in ('/Users/', '/tmp/', '/opt/homebrew/', 'canonical calc2026'):
                self.assertNotIn(host_path,text)
            self.assertIn('environment',task)

    def test_beginner_resource_intake_is_always_returned(self):
        for query in ('DFT','LD','初めて','unrecognizedxyz'):
            intake=search(query)['beginner_intake']
            self.assertEqual([q['id'] for q in intake['questions']],['memory_budget','parallel_budget','intent'])
            self.assertTrue(intake['reuse_known_answers'])
            self.assertEqual(intake['implementation_status']['hard_memory_enforcement'],'not_implemented')
            self.assertIn('evidence',intake['capacity_report_fields'])

    def test_first_time_and_unknown_guidance(self):
        for query in ('初めて', '何ができる', 'unrecognizedxyz'):
            result = search(query)
            self.assertTrue(result['getting_started'])
            self.assertIn('dft', {t['id'] for t in result['task_catalog']})
        for query in ('既存の計算に機能を追加', 'extend existing workflow'):
            task=search(query)['tasks'][0]
            self.assertEqual(task['id'],'extend_workflow')
            detail=task_details(task['id'],lang='en',full=True)
            self.assertEqual(detail['instructions'][0]['heading'],'en')
            self.assertIn('TensorLorentzDrude',detail['instructions'][0]['text'])
            self.assertIn('CheckpointSchedule',detail['instructions'][0]['text'])
        self.assertIn('returning_user_action',search('TDDFT')['getting_started'])
        ids = {t['id'] for t in search('レーザーによる電子の動き')['tasks']}
        self.assertTrue({'sbe', 'tddft'}.issubset(ids))

    def test_english_intents_and_language(self):
        self.assertEqual(search('I want to run TDDFT')['tasks'][0]['id'], 'tddft')
        self.assertEqual(search('What can I do?')['tasks'], [])
        self.assertTrue({'sbe','tddft'} <= {t['id'] for t in search('laser induced current')['tasks']})
        self.assertEqual(search('初めて', lang='en')['language'], 'en')
        self.assertTrue(search('初めて', lang='en')['getting_started']['first_action'].isascii())

    def test_ase_optical_task_and_guides(self):
        from importlib.resources import files
        d = load()
        task = next(t for t in d['tasks'] if t['id'] == 'ase_tddft')
        self.assertIn('salmonpy.ase.tddft_from_atoms', task['api'])
        self.assertEqual(task['guides']['en'], 'ASE.en.md')
        self.assertIn('ase_tddft', {t['id'] for t in search('Atoms current')['tasks']})
        self.assertTrue(files('salmonpy').joinpath('examples/ase_tddft.py').is_file())
        for name in ('ASE.md', 'ASE.en.md', 'DFT.md', 'ASE_CALCULATOR.md', 'AI_USAGE.md'):
            self.assertEqual(d['documents'][name]['sections'][0]['text'],
                             files('salmonpy').joinpath(name).read_text(encoding='utf-8'))

    def test_all_guides_are_packaged_canonical_text(self):
        from importlib.resources import files
        d = load()
        for name, document in d['documents'].items():
            source = files('salmonpy').joinpath(*name.split('/'))
            self.assertTrue(source.is_file(), name)
            self.assertTrue(document['sections'][0]['text'], name)
            self.assertEqual(document['sections'][0]['text'], source.read_text(encoding='utf-8'), name)
        for task in d['tasks']:
            for ref in task['instructions']:
                self.assertNotIn('text', ref)  # shared guide text has one source
                self.assertIn(ref['document'], d['documents'])
        for query,id_ in [('snapshot restore','snapshots'),('公開API','public_api')]:
            self.assertIn(id_,{t['id'] for t in search(query)['tasks']})

    def test_common_checkpoint_api_is_searchable_and_packaged(self):
        from importlib.resources import files
        tasks=search('checkpoint compatibility')['tasks']
        self.assertEqual(tasks[0]['id'],'checkpoint_compatibility')
        import json
        task=task_details(tasks[0]['id'])
        text=json.dumps(task,ensure_ascii=False)
        for obsolete in ('salmonpy.native-direct/3','solver-direct/1','solver-direct/2',
                         '--unprotected-direct-restore','`protected=False`'):
            self.assertNotIn(obsolete,text)
        self.assertIn('stop_after_seconds',task['inputs'])
        self.assertIn('True',task['outputs'])
        for lang in ('ja','en'):
            text=task_details('runtime',lang=lang,full=True)['instructions'][0]['text']
            self.assertIn('mpi4py',text)
            self.assertNotIn('DFT, TDDFT, FDTD and bands need an additional',text)
            self.assertNotIn('DFT・TDDFT・FDTD・バンド計算には、',text)

        self.assertTrue(any('after_step' in example for example in task['examples']))
        for example in task['examples']:
            if 'CheckpointSchedule' in example:
                exec(compile(example,'timed-checkpoint-manual','exec'),{})
        self.assertIn('examples/mpi_mixed_native.py',task['sample_files'])
        for name in ('CHECKPOINTING.md','CHECKPOINTING.en.md'):
            guide=files('salmonpy').joinpath(name).read_text(encoding='utf-8')
            self.assertIn('salmonpy.native-direct/4',guide)
            self.assertIn('--stop-after-seconds',guide)
            self.assertIn('--direct-resume',guide)

        for name in ('CHECKPOINTING.md','CHECKPOINTING.en.md','examples/custom_checkpoint.py'):
            self.assertTrue(files('salmonpy').joinpath(name).is_file(),name)


class ManualContractTests(unittest.TestCase):
    def test_catalog_exposes_verified_contracts_and_advisory_without_old_fields(self):
        data = load()
        self.assertEqual(data['schema_version'], 'salmonpy.manual/3')
        for task in data['tasks']:
            self.assertNotIn('constraints', task)
            self.assertNotIn('units', task.get('environment', {}))
            self.assertIsInstance(task['contracts'], list)
            self.assertEqual(set(task['contracts']), set(task['contract_bindings']))
            self.assertTrue(task['advisory']['guides'])
            page = task_details(task['id'])
            self.assertEqual(page['contracts'], task['contracts'])
            self.assertEqual(page['advisory'], task['advisory'])
        coupled = next(task for task in data['tasks'] if task['id'] == 'native_coupled')
        self.assertIn('salmonpy.time/2', coupled['contracts'])
        fit = next(task for task in data['tasks'] if task['id'] == 'ld_fit')
        self.assertEqual(fit['contracts'], [])
        self.assertTrue(fit['advisory']['notes'])
        result = search('TDDFT FDTD')['tasks'][0]
        self.assertEqual(result['contracts'], coupled['contracts'])
        self.assertEqual(result['advisory'], coupled['advisory'])

    def test_invalid_contract_references_and_unverified_claims_are_rejected(self):
        from copy import deepcopy
        from importlib.resources import files
        import json
        from salmonpy.manual import _validate_catalog
        data = load()
        registry = json.loads(files('salmonpy').joinpath('contracts.json').read_text(encoding='utf-8'))
        for schema in ('salmonpy.missing/999', 'salmonpy.units/1'):
            bad = deepcopy(data)
            bad['tasks'][0]['contracts'] = [schema]
            bad['tasks'][0]['contract_bindings'] = {schema: []}
            with self.subTest(schema=schema), self.assertRaises(ValueError):
                _validate_catalog(bad, registry)
        task = next(task for task in data['tasks'] if task['id'] == 'macro_field')
        for mutation in ('check', 'api', 'guide', 'old-units', 'old-constraints'):
            bad = deepcopy(data)
            selected = next(item for item in bad['tasks'] if item['id'] == task['id'])
            if mutation == 'check':
                selected['contract_bindings']['salmonpy.time/2'][0]['checks'] = ['missing.py:check']
            elif mutation == 'api':
                selected['contract_bindings']['salmonpy.time/2'][0]['api'] = 'salmonpy.missing.run'
            elif mutation == 'guide':
                selected['advisory']['guides']['en'] = 'MISSING.md'
            elif mutation == 'old-units':
                selected['environment']['units'] = 'infer from OS'
            else:
                selected['constraints'] = ['unverified guarantee']
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                _validate_catalog(bad, registry)
        bad = deepcopy(data)
        bad['schema_version'] = 'salmonpy.manual/2'
        with self.assertRaises(ValueError):
            _validate_catalog(bad, registry)
        bad_registry = deepcopy(registry)
        bad_registry['contracts']['salmonpy.time/2']['evidence'] = []
        with self.assertRaises(ValueError):
            _validate_catalog(data, bad_registry)

    def test_unit_advice_preserves_input_and_presentation_values(self):
        import json
        from importlib.resources import files
        from salmonpy.api import unit_contract
        registry = json.loads(files('salmonpy').joinpath('contracts.json').read_text(encoding='utf-8'))
        record = registry['contracts']['salmonpy.units/1']
        self.assertEqual(record['enforcement'], 'declared')
        advice = record['advisory']
        current = unit_contract()
        self.assertEqual(advice['solver_input']['hartree_eV'], current['solver_input']['hartree_eV'])
        self.assertEqual(advice['python_presentation']['hartree_eV'], current['output']['hartree_eV'])
        self.assertNotEqual(advice['solver_input']['hartree_eV'], advice['python_presentation']['hartree_eV'])


class GroundStateBandLanguageTests(unittest.TestCase):
    def test_english_specialist_guides_do_not_fall_back_to_japanese(self):
        from salmonpy.manual import task_details
        for name in ('dft', 'bands'):
            with self.subTest(task=name):
                task = task_details(name, lang='en', full=True)
                self.assertTrue(task['translation_available'])
                self.assertEqual(task['instruction_language'], 'en')
                self.assertEqual(task['instruction_document'], name.upper() + '.en.md')
                self.assertIn('human review', ' '.join(task['instructions'][0]['text'].split()))
                self.assertIn('approved series', ' '.join(task['instructions'][0]['text'].split()))


class OpticalDefaultGuidanceTests(unittest.TestCase):
    def test_optical_guides_identify_current_catalog_defaults(self):
        import json
        from importlib.resources import files
        package = files('salmonpy')
        catalog = json.loads(package.joinpath('optical_data/catalog.json').read_text(encoding='utf-8'))
        materials = {row['id']: row for row in catalog['materials']}
        adopted = [materials[key]['recommended_response']['name'] for key in
                   ('tio2-siefke-2016', 'ag-johnson-1972', 'si-aspnes-1983')]
        for language in ('', '.en'):
            fdtd = package.joinpath('FDTD_MATERIALS' + language + '.md').read_text(encoding='utf-8')
            optical = package.joinpath('OPTICAL_DATA' + language + '.md').read_text(encoding='utf-8')
            for name in adopted:
                self.assertTrue(name in fdtd, f"FDTD guide {language}: missing adopted {name}")
                self.assertTrue(name in optical, f"Optical guide {language}: missing adopted {name}")
            self.assertNotIn('The default Lorentz–Drude `.model()` is unchanged.', fdtd)
            self.assertNotIn('既定のLorentz–Drude `.model()`は変わりません。', fdtd)
            self.assertNotIn('Siは最少極数の6極（4.65%）を既定とし', optical)


class FDTDObservationRouteGuidanceTests(unittest.TestCase):
    def test_direct_diagnostic_tasks_explain_observation_and_cp_scope(self):
        from importlib.resources import files
        task = task_details('fdtd_energy_balance', lang='en')
        notes = '\n'.join(task['advisory']['notes'])
        self.assertIn('coordinate-grid', notes)
        self.assertIn('PlaneMonitor', notes)
        self.assertIn('energy_balance_applicable', notes)
        self.assertIn('CP', notes)
        for suffix in ('', '.en'):
            guide = files('salmonpy').joinpath('API' + suffix + '.md').read_text(encoding='utf-8')
            self.assertIn('sample_fields', guide)
            self.assertIn('energy_balance_applicable', guide)


class MolecularFeedbackRouteGuidanceTests(unittest.TestCase):
    def test_dipole_and_iterated_examples_are_explicitly_separate(self):
        from importlib.resources import files
        from salmonpy.examples.molecular_feedback import feedback_steps
        from salmonpy.coupled import MolecularFeedbackStepper
        self.assertIs(feedback_steps.__globals__['MolecularFeedbackStepper'], MolecularFeedbackStepper)
        package = files('salmonpy')
        for suffix in ('', '.en'):
            guide = package.joinpath('DIPOLE_RADIATION' + suffix + '.md').read_text(encoding='utf-8')
            self.assertTrue('feedback_steps → MolecularFeedbackStepper' in guide, f'missing route distinction: {suffix}')
            self.assertIn('demo_local_molecular_feedback_mpi.py', guide)
            self.assertNotIn('fe404daed', guide)
        for name in ('dipole_radiation', 'molecular_feedback', 'near_field_molecule_sample'):
            details = task_details(name, lang='en')
            notes = '\n'.join(details['advisory']['notes'])
            self.assertIn('MolecularFeedbackStepper', notes)
            self.assertIn('MolecularFeedback', notes)
            self.assertIn('same', notes.lower())


class CheckpointRouteGuidanceTests(unittest.TestCase):
    def test_direct_checkpoint_task_names_metadata_limits_and_replay_route(self):
        details = task_details('checkpoint_compatibility', lang='en')
        notes = '\n'.join(details['advisory']['notes'])
        self.assertIn('names-only', notes)
        self.assertIn('PointState', notes)
        self.assertIn('MolecularFeedbackStepper', notes)
        from importlib.resources import files
        for suffix in ('', '.en'):
            text = files('salmonpy').joinpath('CHECKPOINTING' + suffix + '.md').read_text(encoding='utf-8')
            self.assertIn('PointState', text)
            self.assertIn('MolecularFeedbackStepper', text)
            self.assertIn('MolecularFeedback.save_checkpoint', text)


class DistributedOutputGuidanceTests(unittest.TestCase):
    def test_response_guidance_distinguishes_data_identity_and_restart(self):
        from importlib.resources import files
        from salmonpy.material_response import ResponseSession
        self.assertTrue(callable(ResponseSession.step))
        package = files('salmonpy')
        for suffix in ('', '.en'):
            guide = package.joinpath('DISTRIBUTED' + suffix + '.md').read_text(encoding='utf-8')
            self.assertTrue('PointState' in guide, f'missing PointState scope: {suffix}')
            self.assertIn('POINT_CHECKPOINTS', guide)
            self.assertIn('ResponseSession.step', guide)
            self.assertNotIn('PointRun itself remains serial; restart is not provided.', guide)
            self.assertNotIn('PointRun自体の直列専用という制約やrestart未対応は維持します。', guide)
        notes = '\n'.join(task_details('mpi_point_identity', lang='en')['advisory']['notes'])
        self.assertIn('point_axes', notes)
        self.assertIn('time', notes)
        self.assertIn('restart', notes)


class OpticalObservationGuidanceTests(unittest.TestCase):
    def test_optical_specialist_notes_cover_impulse_and_correction_scope(self):
        for name in ('spectrum', 'dielectric_tensor_fit', 'optical_trajectories'):
            notes = '\n'.join(task_details(name, lang='en')['advisory']['notes'])
            self.assertIn('Hann', notes)
            self.assertIn('impulse', notes)
        task = task_details('optical_a4', lang='en')
        self.assertEqual(task['external_input_source'], 'user-optical-data')
        notes = '\n'.join(task['advisory']['notes'])
        self.assertIn('observation', notes)
        self.assertIn('gapped_insulator', notes)
        self.assertIn('preserve', notes)

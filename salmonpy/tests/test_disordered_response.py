"""Thermal optical preparation contracts; never run QE/SCF/TDDFT."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    import ase
    import phonopy
except ImportError:
    ase = phonopy = None


@unittest.skipIf(ase is None or phonopy is None, 'optional phonons dependencies')
class DisorderedResponseTests(unittest.TestCase):
    def arguments(self):
        from salmonpy.thermal_disorder import PhononModel, harmonic_sample
        from salmonpy.dft import Pseudopotential, SCFSettings
        from phonopy import Phonopy
        from phonopy.structure.atoms import PhonopyAtoms
        cell = PhonopyAtoms(symbols=['Si', 'Si'], cell=np.eye(3)*5,
                            scaled_positions=[[0, 0, 0], [.4, 0, 0]])
        ph = Phonopy(cell, [1, 1, 1], primitive_matrix=np.eye(3), is_symmetry=False)
        spring = np.diag([1., 2., 3.])
        ph.force_constants = np.array([[spring, -spring], [-spring, spring]])
        data = (b'<UPF><PP_HEADER element="Si" pseudo_type="NC" functional="PBE" '
                b'has_so="F" z_valence="4"/></UPF>')
        potential = Pseudopotential(14, 0, '.upf', data)
        model = PhononModel.from_phonopy(ph, provenance={
            'xc': 'pbe', 'pseudopotentials': {'Si': {'sha256': potential.sha256}}})
        displacement = harmonic_sample(model, temperature_k=300, seed=21)
        return dict(model=model, displacements={'thermal-300K': displacement},
                    material_id='Si', pseudopotentials=[potential],
                    dft_settings={'states': 4, 'grid': [8, 8, 8], 'kmesh': [2, 2, 2],
                                  'xc': 'libxc_pbe'},
                    scf=SCFSettings(max_iterations=5), dt_au=.02,
                    response_steps=10, impulse_A_over_c=1e-4)

    def test_job_preparation_rejects_missing_libxc_before_writing_job(self):
        from salmonpy.disordered_response import prepare_disordered_response
        from salmonpy.examples.thermal_response_run import check_from_file, prepare_job_from_file
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = prepare_disordered_response(directory=root/'plan', **self.arguments())
            exe = root/'salmon'
            config = {
                'input_directory': str(plan), 'manifest_sha256': hashlib.sha256((plan/'structure-batch.json').read_bytes()).hexdigest(),
                'executable': {'path': str(exe), 'sha256': '0'*64},
                'threads': 4, 'scf_timeout': 600, 'response_timeout': 300,
                'existing_gs': {}, 'item_ids': None, 'stage': 'gs', 'response_axes': ['x', 'y', 'z'],
            }
            path = root/'run.json'
            for data in (b'Libxc: [disabled]', b'unknown build'):
                exe.write_bytes(data)
                config['executable']['sha256'] = hashlib.sha256(data).hexdigest()
                path.write_text(json.dumps(config), encoding='utf-8')
                with patch('subprocess.run') as process, patch('subprocess.Popen') as worker:
                    with self.assertRaisesRegex(InputError, 'Libxc'):
                        prepare_job_from_file(path, root/'job')
                    process.assert_not_called()
                    worker.assert_not_called()
                self.assertFalse((root/'job').exists())
            exe.write_bytes(b'Libxc: [enabled]')
            config['executable']['sha256'] = hashlib.sha256(exe.read_bytes()).hexdigest()
            path.write_text(json.dumps(config), encoding='utf-8')
            with patch('subprocess.run') as process, patch('subprocess.Popen') as worker:
                check = check_from_file(path)
                job = prepare_job_from_file(path, root/'job')
                process.assert_not_called()
                worker.assert_not_called()
            self.assertTrue(check['runtime_XC_checked'])
            self.assertEqual(check['status'], 'passed')
            self.assertTrue((job/'job.slurm').is_file())
            self.assertTrue((job/'check.json').is_file())
            self.assertEqual(json.loads((job/'execution.json').read_text(encoding='utf-8'))['executable']['sha256'], config['executable']['sha256'])
            with self.assertRaises(FileExistsError):
                prepare_job_from_file(path, job)

            from salmonpy.fdtd import SalmonExecutable
            original_check = SalmonExecutable.check_xc

            def edit_input_after_check(executable, xc):
                result = original_check(executable, xc)
                changed = json.loads(json.dumps(config))
                changed['threads'] = 0
                path.write_text(json.dumps(changed), encoding='utf-8')
                return result

            with patch.object(SalmonExecutable, 'check_xc', autospec=True,
                              side_effect=edit_input_after_check), patch(
                    'subprocess.Popen', side_effect=AssertionError('job preparation launched')):
                pinned = prepare_job_from_file(path, root/'pinned-job')
            written = json.loads((pinned/'execution.json').read_text(encoding='utf-8'))
            self.assertEqual(written['threads'], config['threads'])
            self.assertIn('--cpus-per-task=4', (pinned/'job.slurm').read_text(encoding='utf-8'))
            receipt = json.loads((pinned/'check.json').read_text(encoding='utf-8'))
            self.assertEqual(receipt['execution_config_sha256'],
                             hashlib.sha256((pinned/'execution.json').read_bytes()).hexdigest())

            bad = json.loads(json.dumps(config))
            bad['existing_gs'] = {'pristine': 17}
            bad['stage'] = 'response'
            bad['item_ids'] = ['pristine']
            path.write_text(json.dumps(bad), encoding='utf-8')
            with patch('subprocess.Popen', side_effect=AssertionError('invalid input launched')):
                with self.assertRaises(InputError):
                    check_from_file(path)
                with self.assertRaises(InputError):
                    prepare_job_from_file(path, root/'bad-path')
            self.assertFalse((root/'bad-path').exists())

    def test_prepares_exact_gs_bytes_and_three_independent_direction_requests(self):
        from salmonpy.disordered_response import prepare_disordered_response, verify_disordered_response
        from salmonpy.ase import dft_from_atoms
        args = self.arguments()
        positions = args['displacements']['thermal-300K'].atoms.positions.copy()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('subprocess.run', side_effect=AssertionError('preparation executed')):
                result = prepare_disordered_response(directory=root/'plan', **args)
            verified = verify_disordered_response(result)
            self.assertFalse(verified['calculation_started'])
            self.assertEqual(len(verified['record']['items']), 2)
            for item in verified['record']['items']:
                folder = result/Path(item['structure']).parent
                conditions = json.loads((result/item['conditions']).read_text(encoding='utf-8'))
                self.assertEqual(conditions['phonon_provenance'], args['model'].provenance)
                self.assertEqual([r['axis'] for r in conditions['responses']], ['x', 'y', 'z'])
                self.assertTrue(all(r['initial_A_over_c'] == [0., 0., 0.]
                                    for r in conditions['responses']))
                self.assertEqual(conditions['responses'][1]['endpoint_A_over_c'], [0., 1e-4, 0.])
                atoms = args['model'].atoms if item['id'] == 'pristine' else args['displacements'][item['id']].atoms
                expected = dft_from_atoms(atoms, pseudopotentials=args['pseudopotentials'],
                                          **args['dft_settings']).input_text(args['scf'])
                self.assertEqual((folder/'gs/gs.inp').read_text(encoding='utf-8'), expected)
                self.assertEqual((folder/'gs/pseudo1.upf').read_bytes(), args['pseudopotentials'][0].data)
            np.testing.assert_array_equal(positions, args['displacements']['thermal-300K'].atoms.positions)
            from dataclasses import asdict
            from importlib.resources import files
            from salmonpy.examples.thermal_response import prepare_from_file
            from salmonpy.thermal_disorder import PhononModel
            config = json.loads(files('salmonpy.examples').joinpath('inputs/thermal_response.json').read_text(encoding='utf-8'))
            config['pseudopotentials']['Si'] = {
                'path': 'Si.upf', 'sha256': args['pseudopotentials'][0].sha256, 'local_channel': 0}
            config['dft_settings'] = args['dft_settings']
            config['scf'] = asdict(args['scf'])
            config['response'] = {'dt_au': .02, 'response_steps': 10, 'impulse_A_over_c': 1e-4}
            config['sampling']['thermal-300K']['parameters']['seed'] = 21
            (root/'Si.upf').write_bytes(args['pseudopotentials'][0].data)
            (root/'conditions.json').write_text(json.dumps(config), encoding='utf-8')
            with patch.object(PhononModel, 'from_qe', return_value=args['model']):
                external = prepare_from_file(root/'conditions.json', root/'external-plan')
            for item in verify_disordered_response(external)['record']['items']:
                folder = external/Path(item['structure']).parent
                original = result/Path(item['structure']).parent
                self.assertEqual((folder/'gs/gs.inp').read_bytes(), (original/'gs/gs.inp').read_bytes())
            moved = root/'moved'
            shutil.move(result, moved)
            self.assertEqual(len(verify_disordered_response(moved)['record']['items']), 2)
            with self.assertRaises(FileExistsError):
                prepare_disordered_response(directory=moved, **args)

    def test_sampling_parameter_errors_precede_model_loading(self):
        from dataclasses import asdict
        from salmonpy.examples.thermal_response import prepare_from_file
        from salmonpy.thermal_disorder import PhononModel
        from salmonpy.errors import InputError

        args = self.arguments()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            potential = args['pseudopotentials'][0]
            (root/'Si.upf').write_bytes(potential.data)
            config = {
                'qe_result_directory': 'qe-result', 'frequency_tolerance_thz': .01,
                'material_id': 'Si', 'pseudopotentials': {'Si': {
                    'path': 'Si.upf', 'sha256': potential.sha256, 'local_channel': 0,
                }},
                'dft_settings': args['dft_settings'], 'scf': asdict(args['scf']),
                'response': {'dt_au': .02, 'response_steps': 10, 'impulse_A_over_c': 1e-4},
            }
            cases = [
                ('sdm', []), ('sdm', None), ('sdm', {}),
                ('sdm', {'temperature': 300}),
                ('sdm', {'temperature_k': 300, 'denominator_flor': 1}),
                ('harmonic', {'temperature_k': 300, 'denominator_floor': 1}),
            ]
            for index, (method, parameters) in enumerate(cases):
                config['sampling'] = {'sample': {'method': method, 'parameters': parameters}}
                path = root/'input.json'
                path.write_text(json.dumps(config), encoding='utf-8')
                output = root/f'bad-{index}'
                with self.subTest(method=method, parameters=parameters), patch.object(
                        PhononModel, 'from_qe', return_value=args['model']) as load_model, patch(
                        'subprocess.Popen', side_effect=AssertionError('preparation launched')):
                    with self.assertRaisesRegex(InputError, 'sampling parameters'):
                        prepare_from_file(path, output)
                    load_model.assert_not_called()
                self.assertFalse(output.exists())

    def test_external_snapshot_json_preserves_source_and_rejects_bad_references(self):
        from dataclasses import asdict
        from ase.io import write
        from salmonpy.examples.thermal_response import prepare_from_file
        from salmonpy.thermal_disorder import PhononModel
        from salmonpy.disordered_response import verify_disordered_response
        from salmonpy.errors import InputError
        args = self.arguments()
        model = args['model']
        original = model.atoms.positions.copy()
        snapshot = args['displacements']['thermal-300K'].atoms
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root/'snapshot.traj', snapshot, format='traj', parallel=False)
            data = (root/'snapshot.traj').read_bytes()
            identity = hashlib.sha256(data).hexdigest()
            (root/'Si.upf').write_bytes(args['pseudopotentials'][0].data)
            config = {
                'qe_result_directory': 'qe-result',
                'frequency_tolerance_thz': .01,
                'material_id': 'Si',
                'pseudopotentials': {'Si': {
                    'path': 'Si.upf', 'sha256': args['pseudopotentials'][0].sha256,
                    'local_channel': 0,
                }},
                'dft_settings': args['dft_settings'],
                'scf': asdict(args['scf']),
                'sampling': {
                    'harmonic': {'method': 'harmonic', 'parameters': {
                        'temperature_k': 300, 'seed': 21,
                    }},
                    'snapshot': {'method': 'external', 'parameters': {
                        'path': 'snapshot.traj', 'sha256': identity,
                        'source': {'program': 'external-phonons', 'version': '1',
                                   'inputs_sha256': 'a'*64, 'temperature_k': 300},
                    }},
                },
                'response': {'dt_au': .02, 'response_steps': 10,
                             'impulse_A_over_c': 1e-4},
            }
            path = root/'conditions.json'
            path.write_text(json.dumps(config), encoding='utf-8')
            with patch.object(PhononModel, 'from_qe', return_value=model), patch(
                    'subprocess.Popen', side_effect=AssertionError('preparation launched a solver')):
                output = prepare_from_file(path, root/'prepared')
            checked = verify_disordered_response(output)
            self.assertEqual(len(checked['record']['items']), 3)
            item = next(item for item in checked['record']['items'] if item['id'] == 'snapshot')
            conditions = json.loads((output/item['conditions']).read_text(encoding='utf-8'))
            report = conditions['displacement_report']
            self.assertEqual(report['method'], 'external-structure')
            self.assertEqual(report['structure_sha256'], identity)
            self.assertEqual(report['source'], config['sampling']['snapshot']['parameters']['source'])
            self.assertEqual((root/'snapshot.traj').read_bytes(), data)
            np.testing.assert_array_equal(model.atoms.positions, original)
            for label in ('changed-file', 'unknown-method', 'missing-source', 'missing-file', 'invalid-hash'):
                bad = json.loads(json.dumps(config))
                if label == 'changed-file':
                    bad['sampling']['snapshot']['parameters']['sha256'] = '0'*64
                elif label == 'unknown-method':
                    bad['sampling']['snapshot']['method'] = 'guess'
                elif label == 'missing-file':
                    bad['sampling']['snapshot']['parameters']['path'] = 'absent.traj'
                elif label == 'invalid-hash':
                    bad['sampling']['snapshot']['parameters']['sha256'] = 'not-a-hash'
                else:
                    del bad['sampling']['snapshot']['parameters']['source']
                path.write_text(json.dumps(bad), encoding='utf-8')
                with self.subTest(label=label), patch.object(
                        PhononModel, 'from_qe', return_value=model) as load_model, patch(
                        'subprocess.Popen', side_effect=AssertionError('invalid input launched a solver')):
                    with self.assertRaises(InputError):
                        prepare_from_file(path, root/label)
                    load_model.assert_not_called()
                self.assertFalse((root/label).exists())
            path.write_text(json.dumps(config), encoding='utf-8')

            def change_file_before_import(*unused_args, **unused_kwargs):
                altered = snapshot.copy()
                altered.positions[0, 0] += .01
                write(root/'snapshot.traj', altered, format='traj', parallel=False)
                return model

            with patch.object(PhononModel, 'from_qe', side_effect=change_file_before_import):
                with self.assertRaisesRegex(InputError, 'changed during preparation'):
                    prepare_from_file(path, root/'changed-during-import')
            self.assertFalse((root/'changed-during-import').exists())

    def test_mismatched_phonon_xc_potential_structure_and_settings_rejected(self):
        from salmonpy.disordered_response import prepare_disordered_response
        from salmonpy.dft import Pseudopotential
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for change in ('xc', 'potential', 'cell', 'provenance', 'dt', 'steps', 'zero-kick'):
                args = self.arguments()
                if change == 'xc':
                    args['dft_settings']['xc'] = 'pz'
                elif change == 'potential':
                    p = args['pseudopotentials'][0]
                    args['pseudopotentials'] = [Pseudopotential(14, 0, '.upf', p.data+b'\n')]
                elif change == 'cell':
                    args['displacements']['thermal-300K'].atoms.cell *= 2
                elif change == 'provenance':
                    args['displacements']['thermal-300K'].report['provenance']['force_constants_sha256'] = 'a'*64
                elif change == 'dt':
                    args['dt_au'] = np.nan
                elif change == 'steps':
                    args['response_steps'] = 0
                else:
                    args['impulse_A_over_c'] = 0
                with self.subTest(change=change), self.assertRaises(InputError):
                    prepare_disordered_response(directory=root/'bad', **args)
                self.assertFalse((root/'bad').exists())

    def test_changed_asset_or_direction_contract_rejected_without_execution(self):
        from salmonpy.disordered_response import prepare_disordered_response, verify_disordered_response
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root = prepare_disordered_response(directory=Path(tmp)/'plan', **self.arguments())
            manifest = root/'structure-batch.json'
            batch = json.loads(manifest.read_text(encoding='utf-8'))
            condition_path = root/batch['items'][0]['conditions']
            condition = json.loads(condition_path.read_text(encoding='utf-8'))
            condition['responses'][1]['axis'] = 'x'
            condition_path.write_text(json.dumps(condition), encoding='utf-8')
            with self.assertRaises(InputError):
                verify_disordered_response(root)
            entry = batch['files'][condition_path.relative_to(root).as_posix()]
            entry['sha256'] = hashlib.sha256(condition_path.read_bytes()).hexdigest()
            entry['size'] = condition_path.stat().st_size
            manifest.write_text(json.dumps(batch), encoding='utf-8')
            with patch('subprocess.run', side_effect=AssertionError('verification executed')):
                with self.assertRaisesRegex(InputError, 'response'):
                    verify_disordered_response(root)
            condition['responses'][1]['axis'] = 'y'
            condition['model_inputs']['states'] += 1
            condition_path.write_text(json.dumps(condition), encoding='utf-8')
            entry['sha256'] = hashlib.sha256(condition_path.read_bytes()).hexdigest()
            entry['size'] = condition_path.stat().st_size
            manifest.write_text(json.dumps(batch), encoding='utf-8')
            with self.assertRaisesRegex(InputError, 'prepared GS input'):
                verify_disordered_response(root)


    def test_explicit_runner_reuses_each_gs_for_three_fresh_direction_states(self):
        from types import SimpleNamespace
        from contextlib import contextmanager
        from salmonpy.disordered_response import prepare_disordered_response, run_disordered_response
        from salmonpy.dft import DFT
        from salmonpy.fdtd import SalmonExecutable
        from salmonpy.timing import crystal_default
        from salmonpy.outputs import OutputArchive
        from salmonpy.errors import InputError
        states = []
        loader_closures = []

        class State:
            def __init__(self, dt, time0, initial_A, *, execution_mode):
                self.execution_mode = execution_mode
                self.time = time0
                self.dt = dt
                self.current = np.zeros(3)
                self.timing = crystal_default(dt, time0)
                self.received = [initial_A.copy()]
                self.closed = False
                states.append(self)

            def step(self, A):
                self.time += self.dt
                self.received.append(A.copy())
                self.current = A.copy()
                return self.current

            def close(self):
                self.closed = True

        class GS:
            def __init__(self, directory):
                self.directory = directory
                self.converged = True
                self.restart_saved = True

            @contextmanager
            def tddft_initial_state(self, **kwargs):
                try:
                    yield SimpleNamespace(backend='synthetic-response', new_state=lambda **kw: State(**kw))
                finally:
                    loader_closures.append(self.directory)

            def research_record_data(self, report_directory=None):
                return {'results': {'GS': 'synthetic'}, 'convergence': {'status': 'scf-converged'}}

        calls = []
        def run_gs(calculation, executable, directory, **kwargs):
            calls.append(calculation)
            return GS(directory)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = prepare_disordered_response(directory=root/'plan', **self.arguments())
            binary = root/'fake-salmon'
            binary.write_bytes(b'not an executable; mocked entry only')
            executable = SalmonExecutable(binary, hashlib.sha256(binary.read_bytes()).hexdigest())
            with patch.object(DFT, 'run', autospec=True, side_effect=run_gs):
                report = run_disordered_response(plan, root/'run', executable=executable)
            self.assertEqual([x['outcome'] for x in report['items']], ['completed', 'completed'])
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(states), 6)
            self.assertEqual(len(loader_closures), 2)
            for index, state in enumerate(states):
                self.assertTrue(state.closed)
                np.testing.assert_array_equal(state.received[0], np.zeros(3))
                expected = np.zeros(3)
                expected[index % 3] = 1e-4
                np.testing.assert_array_equal(state.current, expected)
            # Stored output, not just returned mock values.
            archive = OutputArchive.open(root/'run/runs/000000/response-y')
            np.testing.assert_array_equal(archive.array('current')[0], np.zeros(3))
            np.testing.assert_array_equal(archive.array('current')[-1], [0., 1e-4, 0.])
            from salmonpy.dft import GroundStateResult
            batch = json.loads((plan/'structure-batch.json').read_text(encoding='utf-8'))
            first_item = batch['items'][0]
            prepared_gs = (plan/first_item['structure']).parent/'gs/gs.inp'
            saved = root/'saved-gs'
            (saved/'native').mkdir(parents=True)
            (saved/'native/gs.inp').write_text(prepared_gs.read_text(encoding='utf-8').replace('nscf=5,', 'nscf=25,'), encoding='utf-8')
            shutil.copyfile(prepared_gs.parent/'pseudo1.upf', saved/'native/pseudo1.upf')
            (saved/'ground-state.json').write_text(json.dumps({'executable_sha256': executable.sha256}), encoding='utf-8')
            with patch.object(GroundStateResult, 'open', return_value=GS(saved)):
                with patch.object(DFT, 'run', autospec=True, side_effect=run_gs):
                    reused = run_disordered_response(plan, root/'reused', executable=executable,
                                                      existing_gs={first_item['id']: saved})
                self.assertTrue(all(item['outcome'] == 'completed' for item in reused['items']))
                self.assertEqual(len(calls), 3)  # Only the displaced structure needed SCF.
                before = len(states)
                with patch.object(DFT, 'run', side_effect=AssertionError('response-only started SCF')):
                    response_only = run_disordered_response(
                        plan, root/'only-y', executable=executable, stage='response',
                        response_axes=['y'], item_ids=[first_item['id']],
                        existing_gs={first_item['id']: saved})
                self.assertEqual(response_only['items'][0]['outcome'], 'completed')
                self.assertEqual(len(states), before+1)
                actual = OutputArchive.open(root/'only-y/runs/000000/response-y').array('current')
                np.testing.assert_array_equal(actual, archive.array('current'))
                before = len(states)
                with patch.object(DFT, 'run', autospec=True, side_effect=run_gs):
                    gs_only = run_disordered_response(plan, root/'only-gs', executable=executable,
                                                      stage='gs', item_ids=[first_item['id']])
                self.assertEqual(gs_only['items'][0]['outcome'], 'completed')
                self.assertEqual(len(states), before)
                with self.assertRaisesRegex(InputError, 'existing_gs'):
                    run_disordered_response(plan, root/'missing-gs', executable=executable,
                                             stage='response', response_axes=['y'])
                self.assertFalse((root/'missing-gs').exists())
                for changes in ({'stage': 'unknown'}, {'response_axes': []},
                                {'response_axes': ['x', 'x']}, {'response_axes': ['q']}):
                    with self.assertRaises(InputError):
                        run_disordered_response(plan, root/'bad-selection', executable=executable, **changes)
                self.assertFalse((root/'bad-selection').exists())

                (saved/'native/gs.inp').write_text('mismatched saved input', encoding='utf-8')
                with self.assertRaisesRegex(InputError, 'saved GS input'):
                    run_disordered_response(plan, root/'bad-reuse', executable=executable,
                                             existing_gs={first_item['id']: saved})
                self.assertFalse((root/'bad-reuse').exists())
            # Bad executable fails before output reservation and before GS launch.
            binary.write_bytes(b'changed')
            from salmonpy.errors import InputError
            with patch.object(DFT, 'run', side_effect=AssertionError('unexpected SCF')):
                with self.assertRaises(InputError):
                    run_disordered_response(plan, root/'bad', executable=executable)
            self.assertFalse((root/'bad').exists())

    def test_unconverged_gs_retains_review_and_starts_no_response(self):
        from types import SimpleNamespace
        from salmonpy.disordered_response import prepare_disordered_response, run_disordered_response
        from salmonpy.dft import DFT
        from salmonpy.fdtd import SalmonExecutable
        from salmonpy.errors import SCFReviewRequired
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = prepare_disordered_response(directory=root/'plan', **self.arguments())
            binary = root/'fake-salmon'
            binary.write_bytes(b'mocked')
            executable = SalmonExecutable(binary, hashlib.sha256(binary.read_bytes()).hexdigest())
            def paused(calculation, executable, directory, **kwargs):
                review = directory.parent/'review'
                review.mkdir()
                (review/'residuals.csv').write_text('iteration,residual\n1,0.5\n', encoding='utf-8')
                gs = SimpleNamespace(directory=directory, converged=False,
                                     tddft_initial_state=lambda **kw: self.fail('response launched'))
                raise SCFReviewRequired(gs, review)
            with patch.object(DFT, 'run', autospec=True, side_effect=paused):
                report = run_disordered_response(plan, root/'run', executable=executable)
            self.assertEqual([x['outcome'] for x in report['items']], ['interrupted', 'interrupted'])
            self.assertTrue((root/'run/runs/000000/review/residuals.csv').is_file())
            self.assertFalse((root/'run/runs/000000/response-x').exists())

    def archived_job(self, root, plan, axis, *, tag=None, bad_units=False, other_gs=False, bad_time=False):
        from salmonpy.preparation import run_structure_batch
        from salmonpy.outputs import save_arrays
        tag = axis if tag is None else tag
        sigma = np.array([[2., .1, .2], [.1, 3., .3], [.2, .3, 4.]])
        def runner(structure, conditions, *, item_id, material_id, input_directory, output_directory):
            request = next(r for r in conditions['responses'] if r['axis'] == axis)
            count = request['steps']+1
            time = np.arange(count)*request['dt_au']
            if bad_time:
                time += .5*request['dt_au']
            A = np.tile(request['endpoint_A_over_c'], (count, 1))
            A[0] = 0
            current = np.tile([.1, .2, .3], (count, 1))
            current[1] += sigma[:, 'xyz'.index(axis)]*(-conditions['impulse_A_over_c']/request['dt_au'])
            target = output_directory/('response-'+axis)
            save_arrays(target, {'time': time, 'A': A, 'current': current}, metadata={
                'units': {'time': 'a.u.', 'A': 'Ac=A/c, a.u.',
                          'current': 'wrong' if bad_units else 'electric (charge) current density, a.u.'}})
            gs = root/('other-gs.json' if other_gs else 'synthetic-gs.json')
            if not gs.exists():
                gs.write_text('different synthetic GS' if other_gs else 'same synthetic GS', encoding='utf-8')
            return {'conditions': {'thermal_execution': {'stage': 'response', 'responses': [request]}},
                    'results': {'responses': {axis: {'samples': count}}},
                    'convergence': {'status': 'scf-converged'},
                    'artifacts': {'gs_manifest': gs, 'response_'+axis+'_manifest': target/'manifest.json'}}
        run_structure_batch(plan, root/tag, runner=runner, item_ids=['pristine'])
        return root/tag

    def test_collect_separate_directions_and_native_tensor_analysis(self):
        from salmonpy.disordered_response import (prepare_disordered_response,
            collect_disordered_response, thermal_dielectric, save_thermal_dielectric)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = prepare_disordered_response(directory=root/'plan', **self.arguments())
            runs = [self.archived_job(root, plan, axis) for axis in 'xyz']
            from salmonpy.analysis import dielectric_tensor as tensor_conversion
            with patch('subprocess.run', side_effect=AssertionError('collection executed solver')), patch(
                    'salmonpy.analysis.dielectric_tensor', wraps=tensor_conversion) as converted:
                archive = collect_disordered_response(plan, runs, root/'collection')
                result = thermal_dielectric(archive, 'pristine', field_kind='total')
                self.assertFalse(result.config['metadata']['subtract_initial_current'])
                default_current = converted.call_args.args[1].copy()
            self.assertEqual(archive.metadata['items']['pristine']['axes'], ['x', 'y', 'z'])
            self.assertEqual(archive.metadata['items']['thermal-300K']['axes'], [])
            self.assertEqual(len(archive.metadata['record_summaries']), 3)
            self.assertTrue(all(row['convergence']['status'] == 'scf-converged'
                                for row in archive.metadata['record_summaries']))
            self.assertTrue(all('elapsed_seconds' in row['cost'] for row in archive.metadata['record_summaries']))
            tensor = np.array([[2., .1, .2], [.1, 3., .3], [.2, .3, 4.]])
            for i in np.flatnonzero(result.valid[:, 0, 0]):
                expected = np.eye(3)+4j*np.pi*tensor/result.omega[i]
                np.testing.assert_allclose(result.values[i], expected, rtol=2e-12, atol=2e-12)
            self.assertTrue(result.valid[1:].all())
            # The original nonzero equilibrium current remains in the raw data.
            raw = archive.array(archive.metadata['items']['pristine']['current_array'])
            np.testing.assert_array_equal(raw[:, 0], np.tile([.1, .2, .3], (3, 1)))
            np.testing.assert_array_equal(default_current, raw[:, 1:])
            with patch('salmonpy.analysis.dielectric_tensor', wraps=tensor_conversion) as converted:
                explicit = thermal_dielectric(archive, 'pristine', field_kind='total',
                                                subtract_initial_current=True)
                self.assertTrue(explicit.config['metadata']['subtract_initial_current'])
                np.testing.assert_array_equal(converted.call_args.args[1], raw[:, 1:]-raw[:, :1])
            for run in runs:
                shutil.rmtree(run)
            shutil.rmtree(plan)
            reopened = thermal_dielectric(archive.directory, 'pristine', field_kind='total')
            np.testing.assert_allclose(reopened.values, result.values, equal_nan=True)
            from salmonpy.errors import InputError
            with self.assertRaises(InputError):
                thermal_dielectric(archive, 'pristine', field_kind='external', subtract_initial_current=True)
            with self.assertRaises(InputError):
                thermal_dielectric(archive, 'pristine', field_kind='total', subtract_initial_current='yes')

            saved = save_thermal_dielectric(archive, 'pristine', root/'spectrum', field_kind='total')
            valid = result.valid.all(axis=(1, 2))
            np.testing.assert_array_equal(saved.array('frequency_indices'), np.flatnonzero(valid))
            np.testing.assert_allclose(saved.array('epsilon'), result.values[valid])
            self.assertTrue(np.isfinite(saved.array('epsilon')).all())
            source = saved.metadata['source_collection']
            self.assertEqual(hashlib.sha256(source['text'].encode()).hexdigest(), source['sha256'])
            self.assertEqual(json.loads(source['text'])['metadata'], archive.metadata)
            self.assertFalse(saved.metadata['analysis']['metadata']['subtract_initial_current'])
            shutil.rmtree(archive.directory)
            from salmonpy.outputs import OutputArchive
            np.testing.assert_allclose(OutputArchive.open(saved.directory).array('epsilon'), result.values[valid])

    def test_synthetic_qe_to_saved_spectrum_retains_complete_source_records(self):
        from test_qe_phonon_import import QEPhononImportTests
        from salmonpy.qe_phonons import read_qe_phonons
        from salmonpy.thermal_disorder import harmonic_sample
        from salmonpy.disordered_response import prepare_disordered_response, collect_disordered_response, save_thermal_dielectric
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qe = root/'qe'
            qe.mkdir()
            reference = QEPhononImportTests().fixture(qe)
            args = self.arguments()
            potential = args['pseudopotentials'][0]
            (qe/'pseudopotentials/Si.upf').write_bytes(potential.data)
            plan_record = json.loads((qe/'source-plan.json').read_text(encoding='utf-8'))
            plan_record['pseudopotentials']['Si']['sha256'] = potential.sha256
            (qe/'source-plan.json').write_text(json.dumps(plan_record), encoding='utf-8')
            run = json.loads((qe/'run.json').read_text(encoding='utf-8'))
            run['pseudopotentials'] = plan_record['pseudopotentials']
            run['plan_manifest_sha256'] = hashlib.sha256((qe/'source-plan.json').read_bytes()).hexdigest()
            (qe/'run.json').write_text(json.dumps(run), encoding='utf-8')
            model = read_qe_phonons(qe, frequency_tolerance_thz=1e-5, reference=reference).to_model()
            args['model'] = model
            args['displacements'] = {'thermal-300K': harmonic_sample(model, temperature_k=300, seed=21)}
            args['dft_settings']['states'] = 8
            prepared = prepare_disordered_response(directory=root/'plan', **args)
            jobs = [self.archived_job(root, prepared, axis) for axis in 'xyz']
            archive = collect_disordered_response(prepared, jobs, root/'collection')
            saved = save_thermal_dielectric(archive, 'pristine', root/'spectrum', field_kind='total')
            source = json.loads(saved.metadata['source_collection']['text'])['metadata']
            provenance = source['items']['pristine']['conditions']['phonon_provenance']
            self.assertEqual(provenance['QE_records'], model.provenance['QE_records'])
            self.assertEqual(provenance['force_constants_file_sha256'], run['force_constants_sha256'])
            self.assertEqual(source['items']['thermal-300K']['conditions']['displacement_report']['provenance'], provenance)
            self.assertIsNotNone(source['items']['pristine']['GS_manifest_sha256'])
            self.assertTrue(source['source_files'])
            self.assertTrue(source['record_summaries'])

    def test_changed_embedded_phonon_provenance_rejected_before_analysis(self):
        from salmonpy.disordered_response import prepare_disordered_response, collect_disordered_response, save_thermal_dielectric
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = prepare_disordered_response(directory=root/'plan', **self.arguments())
            runs = [self.archived_job(root, plan, axis) for axis in 'xyz']
            archive = collect_disordered_response(plan, runs, root/'collection')
            manifest = archive.directory/'manifest.json'
            record = json.loads(manifest.read_text(encoding='utf-8'))
            record['metadata']['items']['pristine']['conditions']['phonon_provenance']['xc'] = 'pz'
            manifest.write_text(json.dumps(record), encoding='utf-8')
            with self.assertRaisesRegex(InputError, 'phonon provenance'):
                save_thermal_dielectric(archive, 'pristine', root/'bad-spectrum', field_kind='total')
            self.assertFalse((root/'bad-spectrum').exists())

    def test_collection_refuses_partial_tensor_duplicate_axes_bad_units_and_different_gs(self):
        from salmonpy.disordered_response import (prepare_disordered_response,
            collect_disordered_response, thermal_dielectric)
        from salmonpy.errors import InputError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = prepare_disordered_response(directory=root/'plan', **self.arguments())
            x = self.archived_job(root, plan, 'x')
            partial = collect_disordered_response(plan, [x], root/'partial')
            row = partial.metadata['items']['pristine']
            self.assertEqual(row['axes'], ['x'])
            self.assertEqual(partial.array(row['current_array']).shape, (1, 11, 3))
            with self.assertRaisesRegex(InputError, 'three'):
                thermal_dielectric(partial, 'pristine', field_kind='total', subtract_initial_current=True)
            cases = [([x, x], 'duplicate'),
                     ([x, self.archived_job(root, plan, 'y', tag='wrong-units', bad_units=True)], 'units'),
                     ([x, self.archived_job(root, plan, 'y', tag='wrong-gs', other_gs=True)], 'GS'),
                     ([x, self.archived_job(root, plan, 'y', tag='wrong-time', bad_time=True)], 'time')]
            for runs, label in cases:
                with self.subTest(label=label), self.assertRaises(InputError):
                    collect_disordered_response(plan, runs, root/('bad-'+label))
                self.assertFalse((root/('bad-'+label)).exists())
            manifest = partial.directory/'manifest.json'
            metadata = json.loads(manifest.read_text(encoding='utf-8'))
            metadata['metadata']['items']['pristine']['axes'] = ['x', 'y', 'z']
            manifest.write_text(json.dumps(metadata), encoding='utf-8')
            with self.assertRaisesRegex(InputError, 'shapes'):
                thermal_dielectric(partial, 'pristine', field_kind='total', subtract_initial_current=True)
            payload = x/'runs/000000/response-x/arrays.npz'
            payload.write_bytes(payload.read_bytes()+b'corrupt')
            with self.assertRaises(InputError):
                collect_disordered_response(plan, [x], root/'corrupt')
            self.assertFalse((root/'corrupt').exists())

"""Offline integration of external-runtime, ground-state and A/J research evidence."""
import copy
import json
from pathlib import Path

from . import external_gs, external_runtime, research, research_attempts, research_gs, research_gs_review
from . import research_report
from ._external_records import require_match, relative
from .errors import InputError
from .outputs import save_research_record
from .runtime import _hash


def _manifest(root, reference):
    if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}:
        raise InputError('external manifest reference requires path and SHA256')
    path = (root/relative(reference['path'])).resolve(strict=True)
    if not path.is_relative_to(root):
        raise InputError('external manifest outside the evidence directory')
    return path, reference['sha256']


def verify_records(root, solver):
    """Verify JSON-pinned live runtime, producer runtime, and GS native inventory.

    The producer and live executables may differ. All observations remain
    evidence of file bytes, not dynamic loader verification or human adoption.
    """
    root = Path(root).resolve(strict=True)
    binding = solver.get('records')
    if not isinstance(binding, dict) or set(binding) != {'runtime', 'gs_runtime', 'ground_state', 'gs_conditions'}:
        raise InputError('external records require live runtime, GS runtime, ground state and conditions')
    live_path, live_sha = _manifest(root, binding['runtime'])
    producer_path, producer_sha = _manifest(root, binding['gs_runtime'])
    gs_path, gs_sha = _manifest(root, binding['ground_state'])
    if gs_path.name != external_gs.MANIFEST:
        raise InputError('external GS manifest filename differs')
    live = external_runtime.inspect_runtime(live_path, live_sha)
    producer = live if (producer_path, producer_sha) == (live_path, live_sha) else external_runtime.inspect_runtime(producer_path, producer_sha)
    gs = external_gs.inspect_ground_state(gs_path.parent, gs_sha, expected_conditions=binding['gs_conditions'],
                                         expected_runtime_sha256=producer_sha, expected_solver=solver['solver'])
    for report in (live, producer, gs):
        require_match(report['files'])
        metadata = report['metadata']
        if metadata['solver'] != solver['solver'] or metadata['version'] != solver['version']:
            raise InputError('external solver/version identity differs')
    if not gs['conditions_match'] or not gs['runtime_match'] or not gs['solver_match']:
        raise InputError('external GS conditions or producer identity differs')
    if gs['metadata']['material_id'] != solver['material_id']:
        raise InputError('external GS material identity differs')
    # When a saved sample also has original executable/GS pins, bind them to
    # the respective manifests instead of accepting independent valid inventories.
    fixed = solver.get('fixed_files', {})
    if 'executable' in fixed and fixed['executable']['sha256'] != live['executable']['sha256']:
        raise InputError('live runtime differs from sample executable')
    state_entries = [entry for entry in gs['metadata']['files'] if entry['role'] == 'state']
    if 'gs_state' in fixed and fixed['gs_state']['sha256'] not in {entry['sha256'] for entry in state_entries}:
        raise InputError('external GS differs from sample saved state')
    for key, metadata, roles in (('library', live['metadata'], ('library',)),
                                 ('species', gs['metadata'], ('species',)),
                                 ('gs_fermi', gs['metadata'], ('state', 'auxiliary'))):
        if key in fixed and fixed[key]['sha256'] not in {entry['sha256'] for entry in metadata['files'] if entry['role'] in roles}:
            raise InputError('external inventory differs from sample ' + key)
    return {'runtime': live, 'gs_runtime': producer, 'ground_state': gs,
            'human_adopted': False, 'execution_authorized': False}


def _write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def _plan(case, conditions):
    comparison = {'status': 'not_applicable', 'reason': 'Synthetic protocol and file-identity fixture only.',
                  'applicability': 'No numerical or scientific comparison.', 'uncertainty': 'Physical validation pending.'}
    return {'conditions': {'basis': 'synthetic', **conditions}, 'cases': [case],
            'resources': {'mpi_ranks': 1, 'threads': 1, 'memory': 'unknown'},
            'endpoint': 'Save synthetic verification evidence; no solver launch or GS adoption.',
            'comparison': {'accuracy': comparison, 'lower_cost': dict(comparison)}}


def mock_harness(directory, documents):
    """Create a fresh synthetic study from the three JSONs, with no solver launch.

    Exercises GS-only review and the existing mixed research report separately.
    Mock adoption is never recorded; real validation stages remain pending.
    """
    from .examples.external_solver_sample import export_inputs, validate_inputs, mock_report
    from .coupling_energy import energy_balance

    documents = copy.deepcopy(documents)
    solver, validation, point = validate_inputs(documents)
    if solver['mode'] != 'mock' or solver.get('records'):
        raise InputError('mock harness needs unbound mock JSONs')
    root = Path(directory).expanduser().resolve()
    root.mkdir()
    fixture = root/'fixture'; fixture.mkdir()
    gs_dir = fixture/'gs'; gs_dir.mkdir()
    for name, data in [('program.stub', b'synthetic executable record; not executable'),
                       ('library.stub', b'synthetic shared library record'), ('abi.txt', b'synthetic ABI fixture only')]:
        (fixture/name).write_bytes(data)
    (gs_dir/'state.stub').write_bytes(b'synthetic native ground state')
    (gs_dir/'input.json').write_text(json.dumps({'model':solver['material_id'],'basis':'synthetic'}), encoding='utf-8')
    runtime_path = fixture/'runtime.json'
    runtime_sha = external_runtime.record_runtime(runtime_path, solver=solver['solver'], version=solver['version'],
        executable=fixture/'program.stub', libraries={'mock':fixture/'library.stub'},
        abi={'status':'observed','details':{'basis':'synthetic protocol fixture'}}, abi_evidence={'mock':fixture/'abi.txt'},
        dependency_status='declared')
    conditions = {'model':solver['material_id'], 'basis':'synthetic'}
    gs_sha = external_gs.record_ground_state(gs_dir, solver=solver['solver'], version=solver['version'],
        material_id=solver['material_id'], conditions=conditions, files={'state.stub':'state','input.json':'input'},
        runtime_manifest_sha256=runtime_sha, convergence={'status':'converged','basis':'synthetic fixture only'})
    solver['records'] = {'runtime':{'path':'fixture/runtime.json','sha256':runtime_sha},
        'gs_runtime':{'path':'fixture/runtime.json','sha256':runtime_sha},
        'ground_state':{'path':'fixture/gs/'+external_gs.MANIFEST,'sha256':gs_sha}, 'gs_conditions':conditions}
    reference = root/'synthetic-reference.json'
    expected_current = [[solver['mock_response_coefficient'] * value for value in row]
                        for row in point['field']['incident_A_over_c_au']]
    _write_json(reference, {'basis':'synthetic linear reference, not official regression',
                           'expected_current':expected_current,
                           'absolute_tolerance':validation['criteria']['absolute_AJ_au']})
    inputs = root/'inputs'; export_inputs(documents, inputs)
    checked = verify_records(root, solver)
    verification = root/'inventory-verification.json'; _write_json(verification,checked)
    pins = [runtime_path, gs_dir/external_gs.MANIFEST, reference]
    files = [inputs/'external_validation.json',inputs/'external_onepoint.json']
    gs_project = root/'gs-research'; research.prepare(gs_project,task_id='research_gs_workflow',purpose='Synthetic external GS storage and review only')
    gs_plan = research.propose(gs_project,_plan('mock-gs',conditions),inputs=inputs/'external_solver.json',files=files,pins=pins)
    gs_audit = research.inspect(gs_project)
    if gs_audit['status'] != 'passed': raise InputError('mock GS proposal audit failed')
    gs_binding = {'proposal_id':gs_plan['id'],'proposal_sha256':gs_plan['sha256'],'request_id':'mock-gs'}
    research_attempts.reserve_planned_attempt(gs_project,case_id='mock-gs',kind='initial',**gs_binding)
    completion = research_gs.record_completion(gs_project,converged=True,archive=gs_dir,
        archive_sha256=gs_sha,archive_format='external',**gs_binding)
    if completion['state'] != 'gs_adoption_pending' or completion['human_adopted']:
        raise InputError('synthetic GS review stop was not established')
    review = research_gs_review.prepare_review(gs_project,**gs_binding)
    research_attempts.record_planned_transition(gs_project,state='not_started',reference='Synthetic fixture; no solver was started.',**gs_binding)
    gs_review = root/'gs-review.json'; _write_json(gs_review,review)
    coupling_project = root/'coupling-research'; research.prepare(coupling_project,task_id='research_mixed_workflow',purpose='Synthetic external A/J exchange only')
    coupling_plan = research.propose(coupling_project,_plan('mock-coupling',{'solver':solver,'parameters':point}),
        inputs=inputs/'external_solver.json',files=files,pins=pins)
    audit = research.inspect(coupling_project)
    if audit['status'] != 'passed': raise InputError('mock coupling proposal audit failed')
    response = mock_report(solver, validation, point)
    import numpy as np
    observed = np.asarray(response['prescribed_J_charge_au'], dtype=float)
    expected = np.asarray(expected_current, dtype=float)
    if observed.shape != expected.shape or not np.isfinite(observed).all() or not np.isfinite(expected).all():
        raise InputError('synthetic reference shape or finite-value check failed')
    difference = float(np.max(np.abs(observed-expected)))
    if not np.isfinite(difference) or difference > validation['criteria']['absolute_AJ_au']:
        raise InputError('synthetic reference comparison failed')
    response['synthetic_reference'] = {'status':'passed','max_error':difference,'sha256':_hash(reference)}
    response['stages']['official_regression'] = 'not_executed'
    response['stages']['ground_state'] = 'synthetic_record_verified'
    response['energy_fixture'] = energy_balance(10.,1.,7.,2.,xc_name=solver['physical']['xc'],electronic_kind='unknown')
    response['stages']['energy'] = 'synthetic_accounting_fixture'
    response_path = root/'mock-response.json'; _write_json(response_path,response)
    evidence = root/'research-record.json'
    save_research_record(evidence,material={'id':solver['material_id']},conditions={'basis':'synthetic','solver':solver},
        results=response,convergence={'status':'not_assessed'},cost={'solver_runs':0},outcome='completed',
        scientific_assessment='Synthetic workflow only; scientific validation and human GS adoption pending.',
        artifacts={'runtime_manifest':runtime_path,'gs_manifest':gs_dir/external_gs.MANIFEST,'gs_review':gs_review,
                   'inventory_verification':verification,'mock_response':response_path,'synthetic_reference':reference,
                   **{name:inputs/(name+'.json') for name in ('external_solver','external_validation','external_onepoint')}})
    report = research_report.report(coupling_project,evidence,proposal_id=coupling_plan['id'],
        proposal_sha256=coupling_plan['sha256'],manifest_sha256=_hash(evidence),figure_artifacts={})
    summary = {'schema':'salmonpy.external-mock-harness/1','basis':'synthetic','solver_started':False,
        'gs_adopted':False,'execution_authorized':False,'gs_completion':completion,'gs_review':review,
        'response':response,'report':report,'evidence_sha256':_hash(evidence)}
    _write_json(root/'summary.json',summary)
    return summary

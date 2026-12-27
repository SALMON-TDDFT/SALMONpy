"""Prepare and verify the saved exciting sodium Si demonstration; no solver launch."""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .external_solver_sample import (load_inputs, export_inputs, validate_inputs,
                                    verify_files, digest)

PREFIX = 'exciting-sodium-'
ARCHIVES = {
    'official': 'si-official-regression-01', 'gs': 'si8-unshifted-gs-01',
    'zero': 'si8-zero20-01', 'weak': 'si8-weak20-01',
    'mock': 'live-interface-01', 'live': 'live-accelerate-build-01',
    'point': 'si-onepoint-multiscale-01',
}


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def saved_inputs(root):
    """Build standard JSONs from the original archived SHA256 manifests."""
    root = Path(root).resolve(strict=True)
    docs = load_inputs()
    solver, validation, point = validate_inputs(docs)
    manifests = {}
    for key, folder in ARCHIVES.items():
        manifest = root/(PREFIX+folder)/'SHA256SUMS'
        entries = {}
        for line in manifest.read_text(encoding='utf-8').splitlines():
            sha, name = line.split(maxsplit=1)
            if name in entries:
                raise ValueError(f'duplicate manifest entry: {name}')
            entries[name] = sha
        manifests[key] = entries

    def pin(archive, name):
        return {'path':f'{PREFIX+ARCHIVES[archive]}/{name}',
                'sha256':manifests[archive][name]}

    fixed = {'executable':pin('live','runtime/exciting_smp'),
             'library':pin('live','runtime/libexcitingLib.dylib'),
             'gs_state':pin('gs','run/STATE.OUT'),
             'gs_fermi':pin('gs','run/EFERMI.OUT'),
             'species':pin('gs','run/Si.xml'),
             'adapter_source':pin('mock','salmonpy/exciting_live.py'),
             'point_input':pin('point','run/worker/input.xml'),
             'point_fixed_input':pin('point','fixed-input.json')}
    files = verify_files(fixed, root)
    cfg = _json(files['point_fixed_input'])
    solver.update(mode='saved',solver='exciting',version='sodium-230',
                  adapter='exciting-sodium-live',material_id='Si',dt_au=cfg['dt_au'],steps=cfg['steps'],
                  resources={'field_ranks':1,'matter_ranks':1,'threads':cfg['threads']},
                  fixed_files=fixed)
    solver.pop('mock_response_coefficient')
    solver['physical'].update(xc='LDA_PW',cell_volume_bohr3=270.01139400000005,
                              k_grid=[8,8,8],k_offset=[0,0,0],k_points=512,
                              rgkmax=6,gmaxvr=12,basis='FP-LAPW/APW+lo')
    validation['evidence']={
        'official':pin('official','comparison.json'), 'official_reference_current':pin('official','ref/CURRENT.OUT'),
        'official_current':pin('official','run/CURRENT.OUT'), 'ground_state':pin('gs','gs-analysis.json'),
        'zero':pin('zero','zero-analysis.json'), 'zero_current':pin('zero','run/CURRENT.OUT'),
        'zero_J0':pin('zero','pmat-j0.json'), 'weak':pin('weak','weak-analysis.json'),
        'mock':pin('mock','validation.json'), 'prescribed_live_plan':pin('live','proposal/execution-proposal.json')}
    for case in ('plus','half','minus'):
        validation['evidence'][case+'_current']=pin('weak',f'{case}/run/CURRENT.OUT')
        validation['evidence'][case+'_state']=pin('weak',f'{case}/run/STATE.OUT')
    point['point_id']=cfg['vacuum_cells'][0]
    point['field']={'kind':'uniform_1d_saved','spacing_bohr':cfg['spacing_bohr'],
                    'vacuum_cells':cfg['vacuum_cells'],'pulse':cfg['pulse'],
                    'uses_J0':False, 'boundary':'Mur'}
    point['evidence']={key:pin('point',name) for key,name in {
        'accepted':'run/accepted.npz','exchange':'run/exchange.jsonl',
        'coupled_field':'run/coupled-field.npz','replay_field':'run/replay-field.npz',
        'vacuum_field':'run/vacuum-field.npz','worker_current':'run/worker/CURRENT.OUT',
        'worker_A':'run/worker/VECTOR_POTENTIAL.OUT','worker_state':'run/worker/STATE.OUT',
        'result':'run/result.json','completion':'completion.json','energy':'run/analysis.json'}.items()}
    validate_inputs(docs)
    return docs


def _verify_metadata(solver, point, cfg, input_path):
    """Match the editable claims to original fixed configuration and XML."""
    if solver['version'] != 'sodium-230' or solver['material_id'] != 'Si':
        raise ValueError('saved solver version or material identity differs')
    if solver['resources'] != {'field_ranks':1,'matter_ranks':1,'threads':cfg['threads']}:
        raise ValueError('saved resource declaration differs')
    field=point['field']
    if (solver['dt_au'] != cfg['dt_au'] or solver['steps'] != cfg['steps']
            or point['point_id'] != cfg['vacuum_cells'][0]
            or field['spacing_bohr'] != cfg['spacing_bohr']
            or field['pulse'] != cfg['pulse'] or field['vacuum_cells'] != cfg['vacuum_cells']
            or field['boundary'] != 'Mur' or field['uses_J0'] is not False):
        raise ValueError('saved field or time configuration differs')
    xml=ET.parse(input_path).getroot()
    gs=xml.find('groundstate')
    xs=xml.find('xs')
    rt=xs.find('realTimeTDDFT')
    crystal=xml.find('structure/crystal')
    grid=[int(value) for value in gs.attrib['ngridk'].split()]
    offset=[float(value) for value in gs.attrib['vkloff'].split()]
    basis=np.asarray([[float(value) for value in element.text.split()]
                      for element in crystal.findall('basevect')])
    volume=abs(np.linalg.det(basis))*float(crystal.attrib['scale'])**3
    fixed={'xc':gs.attrib['xctype'],'k_grid':grid,'k_offset':offset,
           'k_points':int(np.prod(grid)),'rgkmax':float(gs.attrib['rgkmax']),
           'gmaxvr':float(gs.attrib['gmaxvr']),'basis':'FP-LAPW/APW+lo'}
    physics=solver['physical']
    if any(physics[key]!=value for key,value in fixed.items()) or not np.isclose(physics['cell_volume_bohr3'],volume,rtol=1e-12,atol=0):
        raise ValueError('saved electronic conditions differ')
    if (xs.attrib['ngridk']!=gs.attrib['ngridk'] or xs.attrib['vkloff']!=gs.attrib['vkloff']
            or gs.attrib['reducek']!='false' or xs.attrib['reducek']!='false'
            or rt.attrib['fieldCoupling']!='velocityGauge' or rt.attrib['subtractJ0']!='false'
            or float(rt.attrib['timeStep'])!=solver['dt_au']
            or not np.isclose(float(rt.attrib['endTime']),solver['dt_au']*solver['steps'],rtol=0,atol=1e-12)):
        raise ValueError('saved TD initialization or clock differs')


def saved_report(solver, validation, point, root):
    if solver['solver'] != 'exciting' or solver['adapter'] != 'exciting-sodium-live' or point['field']['kind'] != 'uniform_1d_saved':
        raise ValueError('saved sample requires exciting Si archive format')
    fixed = verify_files(solver['fixed_files'], root)
    inventory = {'status':'missing','reason':'historical sample has fixed file pins but no common GS/runtime manifests'}
    if solver.get('records'):
        from ..research_external import verify_records
        inventory = verify_records(root, solver)
    ve = verify_files(validation['evidence'], root)
    pe = verify_files(point['evidence'], root)
    cfg = _json(fixed['point_fixed_input'])
    dt, n = solver['dt_au'], solver['steps']
    for role,pin in (('executable','exciting_executable'),('library','exciting_library'),
                     ('gs_state','STATE.OUT'),('gs_fermi','EFERMI.OUT'),
                     ('species','Si.xml'),('adapter_source','adapter'),('point_input','input.xml')):
        if solver['fixed_files'][role]['sha256'] != cfg['pins'][pin]['sha256']:
            raise ValueError(f'original fixed input identity differs: {role}')
    _verify_metadata(solver, point, cfg, fixed['point_input'])
    for name in ('plus_state','half_state','minus_state'):
        if digest(ve[name]) != digest(fixed['gs_state']):
            raise ValueError('weak field GS differs')
    if digest(pe['worker_state']) != digest(fixed['gs_state']):
        raise ValueError('coupled GS differs')
    t = np.arange(n+1)*dt
    tolerance = validation['criteria']['absolute_AJ_au']

    def current(path):
        a=np.loadtxt(path)
        if a.shape != (n+1,4) or not np.isfinite(a).all():
            raise ValueError('missing or nonfinite current samples')
        np.testing.assert_allclose(a[:,0],t,atol=1e-12,rtol=0)
        return a[:,1:]

    official = _json(ve['official'])
    passing = sum(row['official_pass'] for row in official.values())
    if set(official)!=set(('atoms.xml','CURRENT.OUT','eigval.xml','evalcore.xml','N_EXCITATIONS.OUT','POLARIZATION_RTTDDFT.OUT','TOTENERGY_RTTDDFT.OUT')):
        raise ValueError('official comparison coverage differs')
    reference=np.loadtxt(ve['official_reference_current'])
    observed=np.loadtxt(ve['official_current'])
    np.testing.assert_array_equal(reference[:,0],observed[:,0])
    official_error=float(np.max(np.abs(reference[:,1:]-observed[:,1:])))
    g=_json(ve['ground_state'])
    z=_json(ve['zero'])
    weak=_json(ve['weak'])
    j0=np.asarray(_json(ve['zero_J0'])['raw_J0_au'],dtype=float)
    if j0.shape!=(3,) or not np.isfinite(j0).all():
        raise ValueError('invalid independent initial current')
    zero=current(ve['zero_current'])
    plus=current(ve['plus_current'])-zero
    half=current(ve['half_current'])-zero
    minus=current(ve['minus_current'])-zero
    norm=np.linalg.norm(plus[:,2])
    if norm<=0 or any(np.max(np.abs(case[:,2]))<=0 for case in (half,minus)):
        raise ValueError('missing driven current response')
    half_error=float(np.linalg.norm(2*half[:,2]-plus[:,2])/norm)
    minus_error=float(np.linalg.norm(-minus[:,2]-plus[:,2])/norm)
    transverse=float(max(np.max(np.abs(case[:,:2]))/np.max(np.abs(case[:,2]))
                         for case in (plus,half,minus)))
    np.testing.assert_allclose([half_error,minus_error],
        [weak['contrasts']['half']['parallel_normalized_L2'],weak['contrasts']['minus']['parallel_normalized_L2']],rtol=1e-10,atol=1e-14)
    plan=_json(ve['prescribed_live_plan'])
    if not plan['status'].startswith('PREPARED_ONLY'):
        raise ValueError('expected pending prescribed replay proposal')
    with np.load(pe['accepted'],allow_pickle=False) as data:
        np.testing.assert_allclose(data['time_au'],t,atol=1e-12,rtol=0)
        A=data['A_over_c'][:,0]; J=data['J_charge'][:,0]
        np.testing.assert_array_equal(data['A_over_c'],data['A_replayed'])
    if A.shape != (n+1,3) or J.shape != A.shape or not np.isfinite(A).all() or not np.isfinite(J).all():
        raise ValueError('invalid accepted A/J history')
    records=[json.loads(line) for line in pe['exchange'].read_text(encoding='utf-8').splitlines()]
    if len(records)!=2*n+1:
        raise ValueError('exchange record count differs')
    for step in range(n+1):
        accepted=records[2*step]
        if (accepted['stage'],accepted['step'],accepted['time_au'])!=('accepted',step,t[step]):
            raise ValueError('accepted exchange clock differs')
        np.testing.assert_array_equal(accepted['A_over_c_au'],A[step])
        np.testing.assert_array_equal(accepted['J_charge_au'],J[step])
        if step:
            requested=records[2*step-1]
            if (requested['stage'],requested['step'],requested['time_au'])!=('requested',step,t[step]):
                raise ValueError('requested exchange clock differs')
            np.testing.assert_array_equal(requested['A_over_c_au'],A[step])
    with np.load(pe['coupled_field'],allow_pickle=False) as field,np.load(pe['replay_field'],allow_pickle=False) as replay,np.load(pe['vacuum_field'],allow_pickle=False) as vacuum:
        for key in ('time_A_au','time_E_au','x_bohr','A_over_c','E'):
            np.testing.assert_array_equal(field[key],replay[key])
        for key in ('time_A_au','time_E_au','x_bohr'):
            np.testing.assert_array_equal(field[key],vacuum[key])
        np.testing.assert_allclose(field['time_A_au'],t,rtol=0,atol=1e-12)
        np.testing.assert_allclose(field['time_E_au'],t-dt,rtol=0,atol=1e-12)
        np.testing.assert_allclose(np.diff(field['x_bohr']),point['field']['spacing_bohr'],rtol=1e-12,atol=0)
        expected_shape=(n+1,sum(point['field']['vacuum_cells'])+1,3)
        for grid in (field,replay,vacuum):
            for name in ('A_over_c','E'):
                if grid[name].shape!=expected_shape or not np.isfinite(grid[name]).all():
                    raise ValueError('incomplete or nonfinite field observation')
        np.testing.assert_array_equal(field['A_over_c'][:,point['point_id'],:],A)
        feedback=float(np.max(np.abs(field['A_over_c'][:,point['point_id'],:]-vacuum['A_over_c'][:,point['point_id'],:])))
    av=np.loadtxt(pe['worker_A'])
    np.testing.assert_allclose(av[:,0],t,atol=1e-12,rtol=0)
    c=299792458.*2.418884326509e-17/.52917721067e-10
    a_error=float(np.max(np.abs(av[:,[2,4,6]]-c*A)))
    j_error=float(np.max(np.abs(current(pe['worker_current'])-J)))
    result=_json(pe['result']); energy=_json(pe['energy'])
    completion=_json(pe['completion'])
    gates=cfg['gates']
    if (result['timing']['field']['inputs']['j']['uses_t0'] is not point['field']['uses_J0']
            or result['accepted_intervals']!=n or result['status']!='completed'
            or completion['exit_code']!=0 or completion['timed_out']
            or max(a_error,j_error)>tolerance
            or result['vacuum_relative_error']>gates['vacuum_relative_error_max']
            or feedback<gates['feedback_A_over_c_min']
            or np.max(np.abs(J[0]-j0))>gates['J0_diff_max_au']
            or abs(result['occupation_drift_e'])>gates['occupation_drift_max_e']):
        raise ValueError('saved coupled acceptance differs')
    zero_ok=z['absolute_checks_pass'] and z['J0_pass'] and np.max(np.abs(j0))<=tolerance and z['strict_zero_A_E'] and np.max(np.abs(zero))<=tolerance
    weak_ok=(weak['all_requested_completed'] and weak['all_linearity_pass'] and weak['all_transverse_pass']
             and max(half_error,minus_error)<=validation['criteria']['linearity_relative_L2']
             and transverse<=validation['criteria']['transverse_relative'])
    gs_stage = 'passed' if g['GS_acceptance_pass'] else 'partial'
    if solver.get('records') and inventory['ground_state']['metadata']['convergence']['status'] != 'converged':
        gs_stage = 'partial'
        inventory['gs_stage_reason'] = 'external GS manifest does not report convergence'
    return {'schema':'salmonpy.external-sample-report/1','basis':'saved exciting Si observations',
            'calculation_started':False,'accepted_intervals':n,'verified_files':len(fixed)+len(ve)+len(pe),
            'external_records':inventory,
            'stages':{'official_regression':'passed' if passing==7 else 'failed',
                      'ground_state':gs_stage,
                      'zero_field':'passed' if zero_ok else 'failed',
                      'weak_field':'passed' if weak_ok else 'failed','prescribed_live':'pending',
                      'bidirectional':'passed','energy':'partial'},
            'metrics':{'official_pass_count':passing,'official_total':len(official),'official_J_max_error':official_error,
                       'zero_current_max':float(np.max(np.abs(zero))),'raw_J0_max':float(np.max(np.abs(j0))),
                       'half_relative_L2':half_error,'reverse_relative_L2':minus_error,'transverse_relative':transverse,
                       'A_stream_max_error':a_error,'J_stream_max_error':j_error,'feedback_A_over_c_max':feedback,
                       'R':energy['R_finite_window'],'T':energy['T_finite_window'],
                       'work_fraction':energy['work_fraction_of_incident'],
                       'electronic_fraction':energy['electronic_energy_fraction_of_incident']},
            'mock_protocol_status':_json(ve['mock'])['status'],
            'pending_reason':plan['status'],'energy_reason':'electronic-work difference and complete field budget unresolved'}


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path,help='existing demonstration archive root')
    parser.add_argument('--write-inputs',type=Path,help='new directory for three pinned JSON documents')
    parser.add_argument('--output',type=Path,help='new report file')
    args=parser.parse_args(argv)
    docs=saved_inputs(args.archive)
    report=saved_report(*validate_inputs(docs),args.archive.resolve(strict=True))
    if args.write_inputs:
        export_inputs(docs,args.write_inputs)
    text=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x',encoding='utf-8') as stream:
            stream.write(text)
    else:
        print(text,end='')
    return 0


if __name__=='__main__':
    raise SystemExit(main())

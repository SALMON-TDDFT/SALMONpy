"""Source-sample input preparation. No solver, MPI, download or build on import."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import warnings


def read_json(path):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('duplicate JSON key: '+key)
            result[key]=value
        return result
    def invalid(value):raise ValueError('nonfinite JSON value: '+value)
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=pairs,parse_constant=invalid)


def _integer(value,name,minimum=1):
    if type(value) is not int or value<minimum:raise ValueError(name+' must be an integer >= '+str(minimum))
    return value


def _axis(value):
    if isinstance(value,str):value={'x':0,'y':1,'z':2}.get(value)
    if type(value) is not int or value not in (0,1,2):raise ValueError('axis must be x, y or z')
    return value


def read_runtime(path):
    path=Path(path).resolve();data=read_json(path)
    allowed={'field_library','molecular_build','analysis_record','bundle','serial_worker','serial_validation',
             'threads_per_rank','worker_timeout_seconds'}
    if set(data)-allowed:raise ValueError('unknown runtime keys: '+str(sorted(set(data)-allowed)))
    threads=_integer(data['threads_per_rank'],'threads_per_rank')
    result=dict(data,threads_per_rank=threads)
    for key in ('field_library','molecular_build','analysis_record','bundle','serial_worker','serial_validation'):
        if data.get(key) is not None:result[key]=str((path.parent/Path(data[key])).resolve())
    return result


def apply_runtime(args,mode):
    runtime=read_runtime(args.runtime)
    os.environ['OMP_NUM_THREADS']=str(runtime['threads_per_rank'])
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key]='1'
    names={'kernels':'field_library','molecular_build':'molecular_build','analysis':'analysis_record',
           'bundle':'bundle','worker':'serial_worker','validation':'serial_validation'}
    required=['field_library']
    if args.stage=='feedback':required+=['bundle','analysis_record', 'molecular_build' if mode=='mpi' else 'serial_worker']
    if args.stage=='feedback' and mode=='serial':required+=['serial_validation','worker_timeout_seconds']
    if args.stage=='render':required+=['analysis_record']
    for key in required:
        if runtime.get(key) is None:raise ValueError('runtime JSON needs '+key+' for '+args.stage)
    for dest,key in names.items():setattr(args,dest,Path(runtime[key]) if runtime.get(key) is not None else None)
    args.threads_per_rank=runtime['threads_per_rank'];args.worker_timeout=runtime.get('worker_timeout_seconds')
    import salmonpy._material_handles as handles
    library=args.kernels
    if hashlib.sha256(library.read_bytes()).hexdigest()!=Path(str(library)+'.sha256').read_text(encoding='utf-8').strip():
        raise ValueError('field library checksum differs')
    handles._library_path=lambda:library
    return runtime


def prepare_input(path,output):
    """Resolve explicit user conditions, prepare coordinates, and stage referenced JSON."""
    import numpy as np
    from salmonpy.geometry import plan_local_grid,Shape,vector
    from salmonpy.fdtd import Boundaries,PlaneWave
    from salmonpy.fields import AcosPulse
    path=Path(path).resolve();raw=read_json(path)
    if raw['schema']!='salmonpy.molecular-feedback-input/1' or raw['units']!='atomic_gaussian':
        raise ValueError('molecular-feedback-input/1 with atomic_gaussian units required')
    allowed={'schema','units','grid','time','source','materials_file','geometry_file','molecule_file','render_file',
             'parallel','near','plane','boundaries','observations','radiation_control','retry_step','labels','feedback','execution_mode'}
    if set(raw)-allowed:raise ValueError('unknown input keys: '+str(sorted(set(raw)-allowed)))
    documents={};sources=[];staged=copy.deepcopy(raw)
    for name in ('materials','geometry','molecule','render'):
        source=(path.parent/raw[name+'_file']).resolve();documents[name]=read_json(source)
        sources.append(dict(kind=name,path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        staged[name+'_file']='inputs/'+name+'.json'
    time=raw['time'];dt=float(time['field_dt']);de=float(time['electron_dt'])
    if not math.isfinite(dt) or not math.isfinite(de) or min(dt,de)<=0:raise ValueError('positive finite time steps required')
    ratio=de/dt;q=round(ratio)
    if q<1 or not math.isclose(ratio,q,rel_tol=1e-12,abs_tol=1e-12):
        raise ValueError('electron_dt/field_dt must be a positive integer')
    steps=_integer(time['electron_steps'],'electron_steps')
    observation=raw['observations'];stride=_integer(observation['every_electron_steps'],'every_electron_steps')
    _integer(observation['log_every_electron_steps'],'log interval')
    _integer(observation['log_every_field_steps'],'log interval')
    parallel=raw['parallel'];fg=parallel['field_grid'];md=parallel['molecular_decomposition']
    if len(fg)!=3 or len(md)!=5 or md[0]!=1:raise ValueError('field grid (3) and isolated molecular decomposition (5, k=1) required')
    for value in (*fg,*md):_integer(value,'MPI division')
    pulse=copy.deepcopy(raw['source']['pulse'])
    if 'wavelength_nm' in raw['source']:
        if 'omega' in pulse:raise ValueError('choose wavelength_nm or pulse omega, not both')
        from salmonpy.optical_materials import wavelength_to_frequency
        w,_=wavelength_to_frequency([float(raw['source']['wavelength_nm'])/1000.]);pulse['omega']=float(w[0])
    source_axis=_axis(raw['source']['axis']);source_position=float(raw['source']['position'])
    wave=PlaneWave(AcosPulse(**pulse),source_axis,source_position)
    pulse['polarization']=list(wave.pulse.polarization)
    materials=documents['materials']
    if not materials:raise ValueError('at least one material record required')
    ids=[m['id'] for m in materials]
    if len(set(ids))!=len(ids):raise ValueError('material IDs must be unique')
    for material in materials:material_model(material)
    shapes=copy.deepcopy(documents['geometry'])
    for shape in shapes:
        if isinstance(shape['material'],str):
            if shape['material'] not in ids:raise ValueError('shape refers to a missing material ID')
            shape['material']=ids.index(shape['material'])+1
    for shape in shapes:
        obj=Shape(**shape)
        if obj.material>len(materials):raise ValueError('shape refers to a missing material')
    molecule=documents['molecule'];position=list(vector(molecule['position'],'molecule position'))
    if not molecule['assets'] or not molecule['input_file']:raise ValueError('molecule input and assets required')
    for value in [molecule['input_file'],molecule['restart_directory'],molecule['restart_alias'],*molecule['assets']]:
        p=Path(value)
        if p.is_absolute() or '..' in p.parts:raise ValueError('molecular asset names must be bundle-relative')
    for atom in molecule['atoms']:vector(atom['position_bohr'],'atom position')
    for bond in molecule['bonds']:
        if len(bond)!=2 or any(type(i) is not int or not 0<=i<len(molecule['atoms']) for i in bond):raise ValueError('invalid bond atom indices')
    near=copy.deepcopy(raw['near']);counts=near['counts'];spacing=near['spacing']
    if len(counts)!=3:raise ValueError('three near-field counts required')
    for n in counts:_integer(n,'near-field count',2)
    spacing=vector(spacing,'near-field spacing',True);offset=vector(near['center_offset'],'near-field center offset')
    near['origin']=(np.asarray(position)+offset-.5*(np.asarray(counts)-1)*spacing).tolist()
    plane=copy.deepcopy(raw['plane']);axes=[_axis(a) for a in plane['axes']]
    if len(axes)!=2 or len(set(axes))!=2:raise ValueError('two distinct plane axes required')
    normal=next(a for a in range(3) if a not in axes)
    plane['axes']=axes;plane['normal_axis']=normal
    if plane['normal_position']=='molecule':plane['normal_position']=position[normal]
    if len(plane['bounds'])!=2 or any(len(pair)!=2 or not math.isfinite(pair[0]) or not math.isfinite(pair[1]) or pair[0]>=pair[1] for pair in plane['bounds']):raise ValueError('increasing finite plane bounds required')
    _integer(plane['marker_stride'],'marker_stride')
    boundaries=copy.deepcopy(raw['boundaries']);Boundaries(tuple(boundaries['faces']))
    if np.asarray(boundaries['pml_thickness']).shape!=(3,2):raise ValueError('PML thickness needs two faces for each of three axes')
    render=documents['render'];_integer(render['fps'],'fps');_integer(render['dpi'],'dpi')
    if not 0<render['upper_percentile']<=100:raise ValueError('upper_percentile must be in (0,100]')
    plan=plan_local_grid(**raw['grid'])
    for k,axis in enumerate(axes):
        if plane['bounds'][k][0]<plan['coordinates'][axis][0] or plane['bounds'][k][1]>plan['coordinates'][axis][-1]:raise ValueError('observation plane lies outside grid')
    if type(raw['feedback']) is not bool:raise ValueError('feedback must be true or false')
    if raw['execution_mode'] not in ('checked','performance'):raise ValueError('execution_mode must be checked or performance')
    cfg=dict(schema='salmonpy.molecular-feedback-resolved/1',nonuniform=True,feedback=raw['feedback'],execution_mode=raw['execution_mode'],
        local_grid=plan,counts=plan['cell_counts'],spacing=plan['minimum_spacing'],
        dt_light=dt,dt_electron=de,electron_steps=steps,optical_steps=q,field_time_origin=q*dt,
        frame_stride=stride*q,observations=observation,field_grid=fg,molecular_decomposition=md,
        pulse=pulse,source_axis=source_axis,source_position=source_position,
        materials=materials,geometry=shapes,molecule=molecule,molecule_position=position,near=near,plane=plane,
        boundaries=boundaries,render=render,radiation_control=raw['radiation_control'],retry_step=raw['retry_step'],
        labels=raw['labels'],one_way_control=False,
        input_provenance=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),references=sources))
    if cfg['radiation_control'] not in ('difference','independent'):raise ValueError('radiation_control must be difference or independent')
    if cfg['retry_step'] is not None and not 1<=_integer(cfg['retry_step'],'retry_step')<=steps:raise ValueError('retry step outside electronic range')
    if dt>plan['vacuum_cfl_dt_au']:warnings.warn('field_dt exceeds vacuum CFL bound; inspect before executing',RuntimeWarning)
    output=Path(output);output.mkdir(parents=True,exist_ok=False);(output/'inputs').mkdir()
    (output/'input.json').write_text(json.dumps(staged,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    for name,data in documents.items():(output/'inputs'/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    (output/'configuration.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    from salmonpy.preparation import incident_preflight
    print(json.dumps(dict(incident_reference=incident_preflight(boundaries["faces"],source_axis),calculation_started=False,cell_counts=cfg['counts'],field_ranks=math.prod(fg),
        molecular_ranks=math.prod(md),optical_steps_per_electron=q,vacuum_cfl_dt_au=plan['vacuum_cfl_dt_au']),indent=2))
    return cfg


def read_configuration(directory):
    cfg=read_json(Path(directory)/'configuration.json')
    if cfg['schema']!='salmonpy.molecular-feedback-resolved/1':raise ValueError('prepare the external input before running this sample')
    if not math.isclose(cfg['dt_electron'],cfg['dt_light']*cfg['optical_steps'],rel_tol=1e-12,abs_tol=1e-15):
        raise ValueError('electron and field time steps disagree; regenerate prepared input')
    return cfg


def verify_molecule_input(molecule,bundle):
    """Check the displayed Cartesian structure against the authoritative saved-GS input."""
    import re,shlex
    import numpy as np
    from salmonpy.bands import _input_groups
    from salmonpy.ase import BOHR_ANGSTROM
    bundle=Path(bundle);groups=_input_groups((bundle/molecule['input_file']).read_text(encoding='utf-8'))
    body=groups.get('atomic_coor')
    if body is None:
        match=re.search(r"file_atom_coor\s*=\s*['\"]([^'\"]+)['\"]",groups.get('system',''),re.I)
        if match:body=(bundle/match[1]).read_text(encoding='utf-8')
    if body is None:
        warnings.warn('Cartesian GS atom list unavailable; external display structure was not verified',RuntimeWarning)
        return
    match=re.search(r"unit_system\s*=\s*['\"]([^'\"]+)['\"]",groups.get('units',''),re.I)
    units=match[1] if match else 'au'
    if units not in ('au','a.u.','A_eV_fs'):
        warnings.warn('GS coordinate units unavailable for display comparison',RuntimeWarning);return
    actual=[]
    for line in body.splitlines():
        lexer=shlex.shlex(line,posix=True);lexer.whitespace_split=True;lexer.commenters='!';row=list(lexer)
        if not row:continue
        if len(row)!=5:raise ValueError('invalid Cartesian GS atom record')
        position=[float(v.replace('D','e').replace('d','e')) for v in row[1:4]]
        if units=='A_eV_fs':position=[v/BOHR_ANGSTROM for v in position]
        actual.append((row[0],position))
    expected=molecule['atoms']
    if [s for s,_ in actual]!=[a['symbol'] for a in expected] or not np.allclose(
            [p for _,p in actual],[a['position_bohr'] for a in expected],rtol=0,atol=1e-8):
        raise ValueError('external molecular structure differs from the saved-GS input')


def material_model(record):
    from salmonpy.ld import LorentzDrude,LDTensorModelConfig
    from salmonpy.fdtd import Dielectric
    kind=record['type'];parameters=record['parameters']
    if kind=='lorentz_drude':return LorentzDrude(**parameters)
    if kind=='lorentz_drude_tensor':return LorentzDrude.from_config(LDTensorModelConfig(**parameters))
    if kind=='dielectric':return Dielectric(**parameters)
    raise ValueError('unknown material model: '+str(kind))


def checked_record(path):
    data=read_json(path)
    if hashlib.sha256(Path(data['library']).read_bytes()).hexdigest()!=data['sha256']:
        raise ValueError('calculation library checksum differs')
    return data


def write_json(path,value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n')

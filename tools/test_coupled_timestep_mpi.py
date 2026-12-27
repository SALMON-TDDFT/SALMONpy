"""Explicit TDDFT+E/H timestep study; never run as required physics CI.

build-analysis NEW_DIRECTORY: compile/audit the small Fortran analysis module.
run BUILD EXISTING_PZ_FIXTURE NEW_OUTPUT --dt .003 --steps 5334:
launch one existing MPI job with --field-ranks2 plus two electronic k ranks.
--dt/--steps refer to ELECTRONIC updates. --field-steps M gives field dt=dt/M.
Compare field-only and electronic-only refinement at identical duration. Existing GS is
referenced through symlinks, not copied or calculated. No electronic checkpoint.
compare COARSE FINE ANALYSIS_BUILD NEW_JSON: read completed runs, never start MPI.
"""
import argparse
import ctypes as c
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

NAMES=('incoming_energy','outgoing_energy','field_modified_change','field_physical_change',
       'field_current_work','midpoint_electronic_work','electronic_energy_at_field_end',
       'field_modified_residual','field_physical_residual','total_modified_residual','total_physical_residual',
       'coupling_work_defect','electronic_work_defect','electron_loss_fraction','electron_gain_fraction',
       'current_peak','electric_peak','initial_cell_energy','electronic_energy_at_endpoint','late_current_peak',
       'field_modified_relative_incident','field_physical_relative_incident',
       'total_modified_relative_incident','total_physical_relative_incident',
       'coupling_defect_relative_work','electronic_defect_relative_work','max_step_field_residual','net_outward_energy','staggered_point_work','field_point_work_mismatch','staggered_work_endpoint_term','staggered_work_identity_residual','held_current_work_term')


def package_root():
    root=Path(__file__).resolve().parents[1]
    return root


def build_analysis(output):
    output=output.resolve();output.mkdir(exist_ok=False)
    root=package_root();source=root/'tests/native/test_coupled_timestep.f90'
    checker=root/'tools/check_forbidden_eigensolvers.py'
    subprocess.run([sys.executable,str(checker),'--source-root',str(source.parent)],check=True)
    obj=output/'analysis.o'
    subprocess.run(['gfortran','-std=f2008','-O2','-fPIC','-J'+str(output),'-c',str(source),'-o',str(obj)],check=True)
    subprocess.run([sys.executable,str(checker),'--object-tree',str(output)],check=True)
    library=output/('analysis.dylib' if sys.platform=='darwin' else 'analysis.so')
    subprocess.run(['gfortran','-dynamiclib' if sys.platform=='darwin' else '-shared',str(obj),'-o',str(library)],check=True)
    lib=c.CDLL(str(library));lib.study_self_test.restype=c.c_int
    assert lib.study_self_test()==0,'Fortran timestep/energy self-test failed'
    (output/'build.json').write_text(json.dumps({'schema':'salmonpy.coupled-timestep-analysis/3','library':str(library),
        'sha256':hashlib.sha256(library.read_bytes()).hexdigest(),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_object_audits':'passed','finite_NaN_Inf_and_clock_tests':'passed'},indent=2)+'\n', encoding='utf-8')


class ExistingGSProvider:
    def __init__(self,fixture,output,steps,dt,n_hamil,predictor_corrector):
        self.fixture=fixture.resolve();self.output=output.resolve();self.steps=steps;self.dt=dt;self.n_hamil=n_hamil
        self.predictor_corrector=predictor_corrector
        self.identity='existing-PZ-Si/'+hashlib.sha256((self.fixture/'rt.inp').read_bytes()).hexdigest()
    def prepare(self,context):
        from salmonpy.bands import _input_groups
        from salmonpy._hse_geometry import _numeric
        groups=_input_groups((self.fixture/'rt.inp').read_text(encoding='utf-8'))
        # This is deliberately a fixed Si regression, not a general material runner.
        for axis in range(3):
            expected=[0.,0.,0.];expected[axis]=10.26
            if not np.array_equal(_numeric(groups['system'],'al_vec'+str(axis+1),3),expected):
                raise ValueError('this fixed Si audit requires explicit10.26bohr cubic cell vectors')
        work=self.output/'electrons';comm=context.solver_comm
        if comm.rank==0:
            work.mkdir(exist_ok=False)
            groups=_input_groups((self.fixture/'rt.inp').read_text(encoding='utf-8'))
            assert "xc='pz'" in groups['functional'].replace(' ','')
            groups['tgrid']=f'\n dt={self.dt:.17g}, nt={self.steps}\n'
            groups['analysis']='\n out_rt_energy_step=1\n'
            body=groups.get('propagation','')
            # This tool stages a fixed midpoint Si fixture, not arbitrary namelists.
            body=re.sub(r"\byn_predictor_corrector\s*=\s*(['\"])[yn]\1",'',body,flags=re.I)
            groups['propagation']=body+f"\n n_hamil={self.n_hamil}, yn_predictor_corrector='{self.predictor_corrector}'\n"
            (work/'rt.inp').write_text('\n'.join('&'+k+v+'/' for k,v in groups.items())+'\n', encoding='utf-8')
            for name in ('data_for_restart','pseudo1_rps.dat'):
                (work/name).symlink_to(self.fixture/name,target_is_directory=name=='data_for_restart')
        comm.Barrier();return work


class ExistingGSBackend:
    """Manual fixture using real shared state handles without GS work copies."""
    execution='collective';reduction='leader'
    def __init__(self,build,steps):
        self.record=json.loads(build.read_text(encoding='utf-8'));self.steps=steps
        self.identity='shared-PZ/'+self.record['sha256']
    def open_group(self,work,dt,context):
        from types import SimpleNamespace
        from salmonpy.distributed import NativeParallelContext
        from salmonpy._shared_tddft import NativeTDDFTModel,_configure
        owner=SimpleNamespace(solver_comm=context.solver_comm,closed=False,_dependents=0)
        native=NativeParallelContext(owner,self.record['library'],self.record['sha256'])
        lib=c.CDLL(self.record['library']);_configure(lib)
        return NativeTDDFTModel(native,lib,work,
            SimpleNamespace(max_steps=self.steps,manifest=(),input_file='rt.inp'),dt,
            getattr(self,'decomposition',(context.solver_comm.size,1,1,1,1)),self.identity,Path('.'))


def _observation_callbacks(stepper, observer, backup, history, local_feedback):
    response = stepper.response
    context = response.context
    token = None
    fast = False

    def before_field(field):
        nonlocal token, fast
        fast = (response.execution_mode == field.execution_mode == 'performance'
                and not getattr(response, '_protected_step', False))
        try:
            token = backup.capture(fast_observation=fast)
        except Exception as exc:
            if fast:
                response._abort_step(exc)
            raise

    def after_field(field):
        try:
            budget = observer.sample_step()
            local_feedback.append({'J_previous': stepper.field_current.copy(),
                                   'E_at_points': stepper._sample(field.E)})
            error = None
            if context.is_leader:
                try:
                    if not budget['available']:
                        raise RuntimeError(budget)
                    history.append({'budget': [budget[name] for name in observer._names]})
                except Exception as exc:
                    if fast:
                        raise
                    error = str(exc) or type(exc).__name__
            if not fast:
                errors = context.solver_comm.allgather(error)
                if any(errors):
                    raise RuntimeError(str(errors))
            backup.release(token, fast_observation=fast)
        except Exception as exc:
            if fast:
                response._abort_step(exc)
            raise

    return before_field, after_field


def run(a):
    from mpi4py import MPI
    from salmonpy.distributed import ParallelPlan,SolverGroup,ParallelContext
    from salmonpy.material_response import ResponseSession,MaterialBinding
    from salmonpy.coupled import NativeEHField,FieldSubcycledStepper
    from salmonpy.fdtd import FDTD,PlaneWave,Boundaries
    from salmonpy.fields import AcosPulse
    from salmonpy.geometry import Grid,Geometry
    from salmonpy.native_steps import _NativeBackup
    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
    world=MPI.COMM_WORLD;out=a.output.resolve();start=time.perf_counter()
    if world.size!=a.field_ranks+2:raise ValueError('field ranks plus two TDDFT k ranks required')
    if a.steps<2 or a.dt<=0:raise ValueError('positive dt and at least two updates required')
    if world.rank==0:out.mkdir(exist_ok=False)
    world.Barrier()
    plan=ParallelPlan((SolverGroup('field',tuple(range(a.field_ranks)),role='field'),
                       SolverGroup('si',(a.field_ranks,a.field_ranks+1),point_ids=(10,))))
    provider=ExistingGSProvider(a.fixture,out,a.steps,a.dt,a.n_hamil,a.predictor_corrector)
    binding=MaterialBinding('si',provider,ExistingGSBackend(a.build,a.steps))
    history=[];norms=[];initial_current=None;quantum_current=[];local_feedback=[]
    field_dt=a.dt/a.field_steps;field_count=a.steps*a.field_steps
    with ParallelContext.create(world,plan) as context,abort_on_error(world):
        field=None;response=None
        try:
            if context.group.role=='field':
                calculation=FDTD(Geometry(Grid((40,40,40),(a.spacing,)*3)),(),field_dt,field_count,
                    boundaries=Boundaries(('pml','pml','periodic','periodic','periodic','periodic')),
                    source=PlaneWave(AcosPulse(a.amplitude,a.omega,a.pulse_duration),0,-8*a.spacing))
                field=NativeEHField(context,calculation,a.build,out/'field',points={10:(20,20,20)},grid=(a.field_ranks,1,1))
                observer=field.energy_observer((13,13,13),(27,27,27))
                backup=_NativeBackup(field,context.solver_comm,'sp_eh_step_transaction',field.directory,
                                     ('A','E','step_index','failed','closed'))
            response=ResponseSession(context,{10:binding},dt=a.dt)
            stepper=FieldSubcycledStepper(response,field,field_steps=a.field_steps,current_policy=a.current_policy)
            if context.group.role!='field':
                state=response.states[10];norms.append(state.electron_number)
                initial_current=state.initial_current.tolist()
            before_field=after_field=None
            if field is not None:
                before_field,after_field=_observation_callbacks(stepper,observer,backup,history,local_feedback)
            updates=stepper.iter_steps(a.steps,before_field_step=before_field,after_field_step=after_field)
            for n,frame in enumerate(updates):
                if field is not None:quantum_current.append({'J_charge':frame['J_charge']})
                if field is None:norms.append(state.electron_number)
                if world.rank==0 and (n+1)%512==0:print(f'accepted electronic {n+1}/{a.steps}; field {(n+1)*a.field_steps}/{field_count}',flush=True)
            if field is not None:
                feedback=stepper.gather_history(local_feedback)
                quantum=stepper.gather_history(quantum_current)
                if context.is_leader:
                    for entry,used in zip(history,feedback):
                        entry['J_used']=used['J_previous'][0].tolist()
                        entry['E']=used['E_at_points'][0].tolist()
                    quantum_current=[f['J_charge'][0].tolist() for f in quantum]
        except BaseException:
            # Abort before collective cleanup if a rank-local observation failed.
            import traceback
            traceback.print_exc();world.Abort(1)
            raise
        finally:
            if response:response.close()
            if field:field.close()
    records=world.gather({'norms':norms,'initial_current':initial_current} if world.rank==a.field_ranks else None,root=0)
    if world.rank==0:
        q=records[a.field_ranks]
        table=np.loadtxt(next((out/'electrons').glob('*_rt_energy.data')))
        assert len(table)==a.steps+1
        np.savez(out/'history.npz',E=np.array([v['E'] for v in history]),
            J=np.array([q['initial_current']]+quantum_current),
            J_used=np.array([v['J_used'] for v in history]),
            budget=np.array([v['budget'] for v in history]),
            quantum_energy=table[:,1],electron_number=np.array(q['norms']))
        parsed=re.search(r'(?im)^\s*#?\s*yn_predictor_corrector\s*=\s*([yn])\b',
                         (out/'electrons/variables.log').read_text(encoding='utf-8'))
        if parsed is None or parsed.group(1)!=a.predictor_corrector:
            raise RuntimeError('solver predictor-corrector setting differs from requested input')
        (out/'run.json').write_text(json.dumps({'dt':field_dt,'steps':field_count,'field_dt':field_dt,'electronic_dt':a.dt,
            'electronic_steps':a.steps,'field_steps_per_electronic_step':a.field_steps,
            'current_policy':a.current_policy,'n_hamil':a.n_hamil,
            'predictor_corrector':a.predictor_corrector,'solver_parsed_predictor_corrector':parsed.group(1),
            'electronic_time_origin':stepper.timing['electronic_time_origin_au'],'field_end_time':a.dt*a.steps,
            'pulse_duration':a.pulse_duration,'omega':a.omega,'amplitude':a.amplitude,
            'field_counts':[40]*3,'field_spacing':[a.spacing]*3,'point':[20]*3,'box':[[13]*3,[27]*3],
            'macro_volume':a.spacing**3,'cell_volume':10.26**3,'field_ranks':a.field_ranks,'electronic_ranks':2,
            'wall_seconds':time.perf_counter()-start,'GS_copied':False,'SCF_runs':0,
            'scheduler_history':stepper.export_history(),
            'library_sha256':json.loads(a.build.read_text(encoding='utf-8'))['sha256'],
            'MPI_alive':not MPI.Is_finalized(),'fixture':str(a.fixture.resolve())},indent=2)+'\n', encoding='utf-8')
        print('RUN COMPLETE',out,flush=True)


def compare(a):
    rec=json.loads((a.analysis/'build.json').read_text(encoding='utf-8'));path=Path(rec['library'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['sha256']
    if rec.get('schema')!='salmonpy.coupled-timestep-analysis/3':raise ValueError('rebuild matching analysis protocol3 explicitly')
    lib=c.CDLL(str(path));ptr=c.c_void_p
    lib.study_reduce_at_origin.argtypes=[c.c_int,c.c_int]+[c.c_double]*4+[ptr]*7
    lib.study_reduce_at_origin.restype=c.c_int
    lib.study_compare_at_origins.argtypes=[c.c_int]*4+[c.c_double]*6+[ptr]*5;lib.study_compare_at_origins.restype=c.c_int
    runs=[]
    for directory in (a.coarse,a.fine):
        meta=json.loads((directory/'run.json').read_text(encoding='utf-8'));data=dict(np.load(directory/'history.npz'))
        from salmonpy.bands import _input_groups,_scalar
        from salmonpy._hse_geometry import _numeric
        actual=_input_groups((directory/'electrons/rt.inp').read_text(encoding='utf-8'))
        meta['actual_n_hamil']=int(_numeric(actual['propagation'],'n_hamil',1,True,default=4)[0])
        meta['actual_predictor_corrector']=_scalar(actual['propagation'],'yn_predictor_corrector')
        if meta['actual_predictor_corrector'] not in ('n','y'):raise ValueError('explicit predictor-corrector input required for this comparison')
        arrays=[np.ascontiguousarray(data[k]) for k in ('budget','E','J_used','J','quantum_energy','electron_number')]
        summary=np.empty(33)
        assert lib.study_reduce_at_origin(meta['electronic_steps'],meta['field_steps_per_electronic_step'],meta['electronic_dt'],meta['macro_volume']/meta['cell_volume'],meta['macro_volume'],meta['electronic_time_origin'],
            *(v.ctypes.data for v in arrays),summary.ctypes.data)==0
        values=dict(zip(NAMES,map(float,summary)))
        if meta['current_policy']=='linear-extrapolation':
            for key in ('staggered_work_endpoint_term','staggered_work_identity_residual','held_current_work_term'):
                values[key]=None  # Held-current algebra is not an identity for extrapolated sources.
        runs.append((meta,data,values))
    coarse,fine=runs
    assert coarse[0]['field_end_time']==fine[0]['field_end_time']
    for k in ('pulse_duration','omega','amplitude','field_counts','field_spacing','point','box','macro_volume','cell_volume','library_sha256','fixture','actual_n_hamil','actual_predictor_corrector'):
        assert coarse[0][k]==fine[0][k],k
    arrays=[np.ascontiguousarray(d[k]) for d,k in ((coarse[1],'J'),(fine[1],'J'),(coarse[1],'E'),(fine[1],'E'))]
    stats=np.empty(6)
    assert lib.study_compare_at_origins(coarse[0]['electronic_steps'],fine[0]['electronic_steps'],coarse[0]['steps'],fine[0]['steps'],
        coarse[0]['electronic_dt'],fine[0]['electronic_dt'],coarse[0]['field_dt'],fine[0]['field_dt'],
        coarse[0]['electronic_time_origin'],fine[0]['electronic_time_origin'],
        *(v.ctypes.data for v in arrays),stats.ctypes.data)==0
    lib.study_difference.argtypes=[c.c_double,c.c_double,ptr];lib.study_difference.restype=c.c_int
    energy_comparison={}
    for key in ('field_current_work','electronic_energy_at_field_end'):
        pair=np.empty(2);status=lib.study_difference(coarse[2][key],fine[2][key],pair.ctypes.data)
        if status==1:energy_comparison[key]={'available':False,'reason':'zero fine reference'}
        else:
            assert status==0
            energy_comparison[key]={'absolute_difference':float(pair[0]),'relative_difference':float(pair[1])}
    result={'coarse':coarse[2],'fine':fine[2],'energy_comparison':energy_comparison,
        'comparison':dict(zip(('current_rms_abs','current_rms_relative','current_max_abs','E_rms_abs','E_rms_relative','E_max_abs'),map(float,stats))),
        'time_alignment':'E at common field times; electronic J uses the recorded physical origin, interpolated in Fortran with no extrapolation; current RMS excludes the last endpoint',
        'timesteps':{'coarse':{k:coarse[0][k] for k in ('field_dt','electronic_dt','field_steps_per_electronic_step','actual_n_hamil','actual_predictor_corrector','electronic_time_origin','current_policy')},
                     'fine':{k:fine[0][k] for k in ('field_dt','electronic_dt','field_steps_per_electronic_step','actual_n_hamil','actual_predictor_corrector')}},
        'field_end_time':coarse[0]['field_end_time'],
        'advisory':{'current_relative_RMS_target':.05,'electron_loss_fraction_target':1e-5,
            'current_below_target':float(stats[1])<=.05,
            'both_norms_below_target':all(run[2]['electron_loss_fraction']<=1e-5 for run in runs),
            'current_has_signal':fine[2]['current_peak']>0.,
            'note':'targets report diagnostics, never stop valid propagation'},
        'order_claim':'two levels measure a difference, not an observed convergence order',
        'scope':'fixed Si seed, temporal coupling check; spatial/k/physical convergence not certified'}
    with a.output.open('x', encoding='utf-8') as f:f.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


def order(a):
    """Compare completed equal-duration runs; all arithmetic remains in Fortran."""
    from types import SimpleNamespace
    if len(a.runs)<3:raise ValueError('at least three completed refinement levels required')
    rec=json.loads((a.analysis/'build.json').read_text(encoding='utf-8'))
    if rec['schema']!='salmonpy.coupled-timestep-analysis/3':raise ValueError('analysis protocol differs')
    path=Path(rec['library'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=rec['sha256']:raise ValueError('analysis checksum differs')
    lib=c.CDLL(str(path));ptr=c.c_void_p
    lib.study_order.argtypes=[c.c_double]*6+[ptr];lib.study_order.restype=c.c_int
    lib.study_error_order.argtypes=[c.c_double]*4+[ptr];lib.study_error_order.restype=c.c_int
    pairs=[];metas=[]
    for i,(coarse,fine) in enumerate(zip(a.runs,a.runs[1:])):
        target=a.output.with_name(a.output.stem+'-pair'+str(i)+'.json')
        compare(SimpleNamespace(coarse=coarse,fine=fine,analysis=a.analysis,output=target))
        pairs.append(json.loads(target.read_text(encoding='utf-8')))
    for directory in a.runs:metas.append(json.loads((directory/'run.json').read_text(encoding='utf-8')))
    policy=metas[0]['current_policy']
    if any(m['current_policy']!=policy for m in metas):raise ValueError('compare one current policy per campaign')
    key='field_dt' if a.axis=='field' else 'electronic_dt'
    invariant='electronic_dt' if a.axis=='field' else 'field_steps_per_electronic_step'
    if any(m[invariant]!=metas[0][invariant] for m in metas):raise ValueError('refine only the requested axis')
    summaries=[pairs[0]['coarse']]+[p['fine'] for p in pairs]
    triples=[]
    for i in range(len(metas)-2):
        values=np.empty(4)
        code=lib.study_order(*(s['field_current_work'] for s in summaries[i:i+3]),
                             *(m[key] for m in metas[i:i+3]),values.ctypes.data)
        if code not in (0,1):raise ValueError('invalid refinement series')
        triples.append(dict(levels=[i,i+1,i+2],absorption_adjacent_differences=values[:2].tolist(),
                            observed_order=float(values[2]) if code==0 else None,
                            differences_same_sign=bool(values[3]>0) if code==0 else None))
    defect_orders=[]
    for i in range(len(metas)-1):
        value=np.empty(1)
        code=lib.study_error_order(summaries[i]['coupling_work_defect'],summaries[i+1]['coupling_work_defect'],
                                  metas[i][key],metas[i+1][key],value.ctypes.data)
        if code not in (0,1):raise ValueError('invalid defect refinement')
        defect_orders.append(float(value[0]) if code==0 else None)
    current_orders=[]
    for i in range(len(pairs)-1):
        value=np.empty(1)
        code=lib.study_error_order(pairs[i]['comparison']['current_rms_abs'],pairs[i+1]['comparison']['current_rms_abs'],
                                  metas[i][key],metas[i+1][key],value.ctypes.data)
        if code not in (0,1):raise ValueError('invalid current difference refinement')
        current_orders.append(float(value[0]) if code==0 else None)
    result=dict(axis=a.axis,current_policy=policy,predictor_corrector=pairs[0]['timesteps']['coarse']['actual_predictor_corrector'],levels=[dict(directory=str(d),step=m[key],
                electron_loss_fraction=s['electron_loss_fraction'],field_work=s['field_current_work'],
                electronic_energy_change=s['electronic_energy_at_field_end'],work_energy_defect=s['coupling_work_defect'])
                for d,m,s in zip(a.runs,metas,summaries)],absorption_orders=triples,
                work_energy_defect_orders=defect_orders,current_difference_orders=current_orders,current_RMS=[p['comparison'] for p in pairs],
                scope='Measured orders only; spatial sampling, propagation and observation errors may set a nonzero floor. No automatic second-order claim.')
    with a.output.open('x', encoding='utf-8') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result,indent=2))


def field_sampling(a):
    """Small synthetic MPI transport test, no GS or electronic propagation."""
    from mpi4py import MPI
    from salmonpy.distributed import ParallelPlan, SolverGroup, ParallelContext
    from salmonpy.coupled import NativeEHField
    from salmonpy.fdtd import FDTD, PlaneWave, Boundaries
    from salmonpy.fields import AcosPulse
    from salmonpy.geometry import Grid, Geometry, Shape
    from salmonpy.ld import TensorLorentzDrude
    from salmonpy._material_handles import kernel_function
    from salmonpy.api import _bind_field_operations
    from salmonpy.examples.molecular_fdtd_mpi_response import abort_on_error
    world = MPI.COMM_WORLD
    out = a.output.resolve()
    if world.size != a.field_ranks + 1:
        raise ValueError('field ranks plus one idle material rank required')
    if a.field_steps < 1 or a.cycles < 2:
        raise ValueError('positive field steps and at least two cycles required')
    if a.inject_fault and (a.sampling != 'block' or a.execution_mode != 'checked' or a.cycles < 4):
        raise ValueError('fault injection requires checked block sampling and at least four cycles')
    if world.rank == 0:
        out.mkdir(exist_ok=False)
    plan = ParallelPlan((
        SolverGroup('field', tuple(range(a.field_ranks)), role='field'),
        SolverGroup('points', (a.field_ranks,), point_ids=(10, 20, 30, 40)),
    ))
    result = None
    with ParallelContext.create(world, plan) as context, abort_on_error(world):
        if context.group.role == 'field':
            dt = 0.01
            electronic_dt = dt * a.field_steps
            structures = ()
            materials = ()
            if a.material == 'tensor-ld':
                structures = (Shape('box', (40.0, 80.0, 80.0), (170.0, 0.0, 0.0), material=1),)
                materials = (TensorLorentzDrude(
                    plasma_frequency=0.2,
                    strength=[[[1.0, 0.1, 0.0], [0.1, 1.1, 0.0], [0.0, 0.0, 1.2]]],
                    resonance=[0.1],
                    damping=[0.05],
                    epsilon_infinity=[[1.5, 0.02, 0.0], [0.02, 1.7, 0.0], [0.0, 0.0, 1.6]],
                ),)
            calc = FDTD(
                Geometry(Grid((40, 40, 40), (20.0,) * 3), structures),
                materials,
                dt,
                a.cycles * a.field_steps,
                boundaries=Boundaries(('pml', 'pml', 'periodic', 'periodic', 'periodic', 'periodic')),
                source=PlaneWave(AcosPulse(0.001, 0.5, 8.0), 0, -160.0),
            )
            points = {
                10: (15, 20, 20),
                20: (19, 20, 20),
                30: (20, 20, 20),
                40: (25, 20, 20),
            }
            field = NativeEHField(
                context,
                calc,
                a.build,
                out / 'field',
                points=points,
                grid=(a.field_ranks, 1, 1),
                execution_mode=a.execution_mode,
            )
            mix = kernel_function('sp_field_history_mix', [c.c_int, c.c_double, c.c_int] + [c.c_void_p] * 4)
            pulse = AcosPulse(1e-06, 0.5, 8.0, polarization=a.current_polarization).sample(np.arange(a.cycles + 1) * electronic_dt).values
            history = []
            fault_verified = False
            try:
                for n in range(a.cycles):
                    now = np.repeat(pulse[n:n + 1], 4, axis=0)
                    previous = None if n == 0 else np.repeat(pulse[n - 1:n], 4, axis=0)
                    if a.sampling == 'block':
                        if a.inject_fault and n == 3:
                            from salmonpy.errors import NumericalError
                            from salmonpy.runtime import _hash
                            _bind_field_operations(field.lib, ('sp_eh_checkpoint',))
                            shard = out / ('before-fault-rank' + str(context.solver_comm.rank) + '.bin')
                            if field._call(field.lib.sp_eh_checkpoint, str(shard).encode(), 0):
                                raise RuntimeError('before-fault save failed')
                            inject = field.lib.sp_eh_test_fault
                            inject.argtypes = [c.c_int, c.c_int]
                            inject.restype = c.c_int
                            if inject(23, 1):
                                raise RuntimeError('fault hook failed')
                            saved_A = field.A.copy()
                            saved_E = field.E.copy()
                            saved_step = field.step_index
                            try:
                                field.advance_substeps(
                                    now,
                                    previous,
                                    field_steps=a.field_steps,
                                    current_policy='linear-extrapolation',
                                )
                            except NumericalError:
                                pass
                            else:
                                raise AssertionError('fault did not reject the optical update')
                            np.testing.assert_array_equal(field.A, saved_A)
                            np.testing.assert_array_equal(field.E, saved_E)
                            assert field.step_index == saved_step and (not field.failed)
                            after = out / ('after-fault-rank' + str(context.solver_comm.rank) + '.bin')
                            if field._call(field.lib.sp_eh_checkpoint, str(after).encode(), 0):
                                raise RuntimeError('after-fault save failed')
                            assert _hash(shard) == _hash(after)
                            fault_verified = True
                        field.advance_substeps(
                            now,
                            previous,
                            field_steps=a.field_steps,
                            current_policy='linear-extrapolation',
                        )
                    else:
                        for sub in range(a.field_steps):
                            used = now.copy()
                            if previous is not None:
                                code = mix(
                                    4,
                                    (sub + 0.5) / a.field_steps,
                                    1,
                                    now.ctypes.data,
                                    now.ctypes.data,
                                    previous.ctypes.data,
                                    used.ctypes.data,
                                )
                                if code:
                                    raise ValueError('invalid synthetic current')
                            field.advance_owned(used)
                    history.append((field.A.copy(), field.E.copy()))
                counts = field.point_sampling_counts()
                _bind_field_operations(field.lib, ('sp_eh_checkpoint',))
                shard = out / ('field-rank' + str(context.solver_comm.rank) + '.bin')
                code = field._call(field.lib.sp_eh_checkpoint, str(shard).encode(), 0)
                if code:
                    raise RuntimeError('field checkpoint failed: ' + str(code))
                if context.is_leader:
                    np.savez(
                        out / 'samples.npz',
                        A_field_integral=np.array([v[0] for v in history]),
                        E=np.array([v[1] for v in history]),
                    )
                    result = dict(
                        sampling=a.sampling,
                        execution_mode=a.execution_mode,
                        material=a.material,
                        current_polarization=a.current_polarization,
                        cycles=a.cycles,
                        field_steps=a.field_steps,
                        field_ranks=a.field_ranks,
                        point_collectives=counts,
                        scope='point-value reductions only; status agreements and halo exchanges excluded',
                        GS_runs=0,
                        fault_retry_checked=fault_verified,
                    )
            finally:
                field.close()
        reports = world.gather(result, root=0)
        if world.rank == 0:
            (out / 'result.json').write_text(json.dumps(reports[0], indent=2) + '\n', encoding='utf-8')
            print(json.dumps(reports[0], indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    q=sub.add_parser('build-analysis');q.add_argument('output',type=Path)
    q=sub.add_parser('run')
    for k in ('build','fixture','output'):q.add_argument(k,type=Path)
    q.add_argument('--dt',type=float,default=.003,help='electronic time step');q.add_argument('--steps',type=int,default=5334,help='electronic updates')
    q.add_argument('--field-steps',type=int,default=1,help='field updates per electronic update; field dt=dt/field-steps')
    q.add_argument('--current-policy',choices=['linear-extrapolation','hold-last-accepted'],default='linear-extrapolation',help='optical-step charge current policy (default: %(default)s)')
    q.add_argument('--n-hamil',type=int,default=4,help='Taylor expansion order in this fixed PZ midpoint fixture')
    q.add_argument('--predictor-corrector',choices=['n','y'],default='n',help='local-potential predictor/corrector in the fixed Si study (default: %(default)s)')
    q.add_argument('--amplitude',type=float,default=.001,help='pulse amplitude;0 is an unforced electronic stability control')
    q.add_argument('--spacing',type=float,default=2.,help='Maxwell grid spacing in bohr; does not change electronic grid')
    q.add_argument('--field-ranks',type=int,default=2);q.add_argument('--omega',type=float,default=.5)
    q.add_argument('--pulse-duration',type=float,default=8.)
    q=sub.add_parser('compare')
    for k in ('coarse','fine','analysis','output'):q.add_argument(k,type=Path)
    q=sub.add_parser('order');q.add_argument('analysis',type=Path);q.add_argument('output',type=Path)
    q.add_argument('runs',type=Path,nargs='+');q.add_argument('--axis',choices=['field','electronic'],required=True)
    q=sub.add_parser('field-sampling',help='synthetic MPI point-value collection check, no GS')
    q.add_argument('build',type=Path);q.add_argument('output',type=Path)
    q.add_argument('--field-ranks',type=int,default=2);q.add_argument('--field-steps',type=int,default=20)
    q.add_argument('--cycles',type=int,default=10)
    q.add_argument('--sampling',choices=['block','each-step'],required=True)
    q.add_argument('--material',choices=['vacuum','tensor-ld'],default='vacuum')
    q.add_argument('--current-polarization',type=float,nargs=3,default=(0.,0.,1.))
    q.add_argument('--inject-fault',action='store_true',help='test-only runtime required; reject and retry the first optical update of block4')
    q.add_argument('--execution-mode',choices=['checked','performance'],default='checked')
    a=p.parse_args()
    if a.mode=='field-sampling':field_sampling(a)
    elif a.mode=='run':run(a)
    elif a.mode=='compare':compare(a)
    elif a.mode=='order':order(a)
    else:build_analysis(a.output)


if __name__=='__main__':main()

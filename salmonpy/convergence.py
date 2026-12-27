"""Explicit SALMON grid/dt campaigns; no native execution on import or planning.

Norm conservation is the primary dt diagnostic. It does not certify phase or
response accuracy; optional adjacent-current comparisons are reported separately.
"""
import ctypes as c
from functools import lru_cache
from copy import deepcopy
from dataclasses import replace
from contextlib import contextmanager
import math
import time
import warnings
import numpy as np
from .errors import InputError, NumericalError, RuntimeFailure
from .structure import grid_from_spacing

__all__ = ['write_convergence_report', 'gs_response_evaluator', 'plan_k_scan', 'run_current_k_scan', 'plan_grid_scan','run_grid_scan','plan_dt_scan','run_dt_scan','run_current_grid_scan','run_vacuum_grid_check','run_dielectric_grid_check','run_ld_grid_check','run_tensor_grid_check']
_AU_TIME_FS = .02418884326505  # SALMON input convention.


@lru_cache(maxsize=1)
def _kernel():
    # Existing checksum-verified bundled library; no compilation or fallback.
    from ._material_handles import default_kernel_api as default_api
    lib=default_api().library
    try:
        lib.sp_convergence_check.argtypes=[c.c_int,c.c_void_p,c.c_int]
        lib.sp_convergence_norm.argtypes=[c.c_int,c.c_void_p,c.c_double,c.c_double,c.c_double,c.c_void_p,c.POINTER(c.c_int)]
        lib.sp_convergence_compare.argtypes=[c.c_int,c.c_void_p,c.c_void_p,c.c_double,c.c_double,c.c_void_p,c.POINTER(c.c_int)]
        lib.sp_convergence_waveforms.argtypes=lib.sp_convergence_compare.argtypes
        lib.sp_convergence_waveforms.restype=c.c_int
        for name in ('sp_convergence_check','sp_convergence_norm','sp_convergence_compare'):
            getattr(lib,name).restype=c.c_int
    except AttributeError as exc:
        raise RuntimeFailure('native convergence ABI unavailable; install a matching wheel or explicitly rebuild kernels') from exc
    return lib


def _checked(values,positive=False):
    array=np.ascontiguousarray(values,dtype=np.float64)
    if _kernel().sp_convergence_check(array.size,array.ctypes.data,int(positive)):
        raise NumericalError('nonfinite or invalid numerical sample')
    return array


def _comparison(coarse,fine,atol,rtol):
    a=np.ascontiguousarray(coarse,dtype=np.float64);b=np.ascontiguousarray(fine,dtype=np.float64)
    if a.shape!=b.shape:raise InputError('comparison sampling shapes differ')
    stats=np.empty(2);accepted=c.c_int()
    if _kernel().sp_convergence_compare(a.size,a.ctypes.data,b.ctypes.data,atol,rtol,stats.ctypes.data,c.byref(accepted)):
        raise NumericalError('native comparison rejected nonfinite arithmetic')
    return {'absolute_error':float(stats[0]),'relative_error':float(stats[1]),'within_tolerance':bool(accepted.value)}


def _norm_report(values,reference,atol,rtol):
    array=np.ascontiguousarray(values,dtype=np.float64);stats=np.empty(6);accepted=c.c_int()
    if _kernel().sp_convergence_norm(array.size,array.ctypes.data,reference,atol,rtol,stats.ctypes.data,c.byref(accepted)):
        raise NumericalError('native norm diagnostics rejected nonfinite arithmetic')
    return dict(zip(('norm_max_loss','norm_max_gain','norm_max_loss_fraction','norm_max_gain_fraction',
                     'norm_max_absolute_error','norm_max_relative_error'),map(float,stats)),
                norm_within_tolerance=bool(accepted.value))


def _number(value, name, *, positive=False):
    if isinstance(value,(bool,np.bool_)):
        raise InputError(name+' must be a finite number')
    try:
        result=float(value)
    except (TypeError,ValueError) as exc:
        raise InputError(name+' must be a finite number') from exc
    if not math.isfinite(result) or (result<=0 if positive else result<0):
        raise InputError(name+' must be finite and '+('positive' if positive else 'nonnegative'))
    return result


def _identity(material_id,metadata):
    if not isinstance(material_id,str) or not material_id.strip():
        raise InputError('nonempty material_id required')
    return {'material_id':material_id,'metadata':deepcopy(metadata or {})}


def plan_grid_scan(cell_angstrom, *, radii, material_id, lower_spacing=.1,
                   factor=.8, minimum=8, multiples=(1,1,1), metadata=None,
                   refinement="spacing-ratio", refine_axes=(True, True, True)):
    """PP radius/3 to lower_spacing in angstrom, with explicit radius provenance.

    radii maps species to radius_angstrom, definition and pp_sha256. The caller
    selects the physical cutoff channel/radius; radial-table extents are not cutoffs.
    Finer than0.1 angstrom is allowed. Fixed low-k settings belong in metadata.
    refinement='count-increment' starts on even counts and adds two in selected
    directions until their widths reach lower_spacing. Planning loads no solver.
    spacing-ratio retains the independently useful multiplicative-width scan.
    """
    identity=_identity(material_id,metadata)
    if not isinstance(radii,dict) or not radii:
        raise InputError('explicit species radii required')
    records=deepcopy(radii)
    for species,record in records.items():
        if not isinstance(species,str) or not isinstance(record,dict):
            raise InputError('species radius records required')
        record['radius_angstrom']=_number(record.get('radius_angstrom'),'radius',positive=True)
        digest=record.get('pp_sha256','')
        if not isinstance(record.get('definition'),str) or not record['definition'].strip():
            raise InputError('explicit radius definition required; do not infer a table extent')
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise InputError('pseudopotential SHA256 required for each species')
    lower=_number(lower_spacing,'lower_spacing',positive=True)
    if refinement not in ('spacing-ratio', 'count-increment'):
        raise InputError('refinement must be spacing-ratio or count-increment')
    if (not isinstance(refine_axes, (tuple, list)) or len(refine_axes) != 3
            or any(type(value) is not bool for value in refine_axes)
            or not any(refine_axes)):
        raise InputError('refine_axes must contain three booleans with a selected direction')
    initial = min(value['radius_angstrom'] for value in records.values()) / 3
    if refinement == 'count-increment':
        # Reuse geometry/alignment validation before resolving even counts.
        grid_from_spacing(cell_angstrom, spacing=initial, unit='angstrom',
                          minimum=minimum, multiples=multiples)
        if any(selected and 2 % multiple for selected, multiple
               in zip(refine_axes, multiples)):
            raise InputError('selected MPI/grid multiples conflict with a +2 sequence; choose a compatible layout')
        alignment = tuple(math.lcm(2, multiple) for multiple in multiples)
        grid = grid_from_spacing(cell_angstrom, spacing=initial, unit='angstrom',
                                 minimum=minimum, multiples=alignment)
        lengths = np.diag(np.asarray(cell_angstrom, dtype=float)).tolist()
        # Validate the requested endpoint against the existing per-axis limits.
        grid_from_spacing(cell_angstrom, spacing=[min(initial, lower) if selected else initial
                          for selected in refine_axes], unit='angstrom',
                          minimum=minimum, multiples=alignment)
        counts = list(grid.counts)
        trials = []
        while True:
            selection = grid.as_dict()
            widths = [length / count for length, count in zip(lengths, counts)]
            selection.update(counts=list(counts), actual_spacing_angstrom=widths,
                             total_points=math.prod(counts))
            trials.append({'index': len(trials), 'grid': selection,
                           **deepcopy(identity)})
            pending = [selected and width > lower
                       for selected, width in zip(refine_axes, widths)]
            if not any(pending):
                break
            counts = [count + (2 if selected else 0)
                      for count, selected in zip(counts, pending)]
        return {
            'schema': 'salmonpy.grid-scan/1',
            **identity,
            'radii': records,
            'cell_angstrom': np.asarray(cell_angstrom, dtype=float).tolist(),
            'initial_spacing_angstrom': initial,
            'lower_spacing_angstrom': lower,
            'refinement': refinement,
            'refine_axes': list(refine_axes),
            'count_increment': 2,
            'trials': trials,
        }
    factor=_number(factor,'factor',positive=True)
    if factor>=1:raise InputError('refinement factor must be below1')
    initial=min(v['radius_angstrom'] for v in records.values())/3
    widths=[initial]
    while widths[-1]>lower:
        next_width=max(lower,widths[-1]*factor)
        if next_width==widths[-1]:raise InputError('refinement factor cannot reduce spacing')
        widths.append(next_width)
    trials=[];seen=set()
    for width in widths:
        grid=grid_from_spacing(cell_angstrom,spacing=width,unit='angstrom',minimum=minimum,multiples=multiples)
        if grid.counts not in seen:
            trials.append({'index':len(trials),'grid':grid.as_dict(),**deepcopy(identity)})
            seen.add(grid.counts)
    return {'schema':'salmonpy.grid-scan/1',**identity,'radii':records,
            'cell_angstrom':np.asarray(cell_angstrom,dtype=float).tolist(),
            'initial_spacing_angstrom':initial,'lower_spacing_angstrom':lower,'trials':trials}



def plan_k_scan(kmeshes, *, material_id, directions=(True, True, True),
                fixed_settings, single_k_axes=(False, False, False), metadata=None):
    """Plan explicit even k meshes without constructing points or running GS/RT.

    The caller selects the meshes/directions and declares fixed settings.
    single_k_axes explicitly permits a fixed single-k vacuum direction.
    SALMON remains responsible for its native shifted k-point generation.
    """
    identity = _identity(material_id, metadata)
    for name, axes in (('directions', directions), ('single_k_axes', single_k_axes)):
        if (not isinstance(axes, (list, tuple)) or len(axes) != 3
                or any(type(value) is not bool for value in axes)):
            raise InputError(name + ' must contain three booleans')
    if not any(directions) or any(a and b for a, b in zip(directions, single_k_axes)):
        raise InputError('select refinement directions; single-k axes must remain fixed')
    if not isinstance(fixed_settings, dict) or not fixed_settings:
        raise InputError('declare fixed grid, dt, material and excitation settings')
    if not isinstance(kmeshes, (tuple, list)) or len(kmeshes) < 2:
        raise InputError('at least two explicit k meshes required')
    trials = []
    previous = None
    for mesh in kmeshes:
        if (not isinstance(mesh, (tuple, list)) or len(mesh) != 3
                or any(type(n) is not int or not 1 <= n <= 2**20 for n in mesh)):
            raise InputError('each k mesh must contain three positive integers <= 2**20')
        if any((n != 1 if single else n % 2 != 0)
               for n, single in zip(mesh, single_k_axes)):
            raise InputError('use even Nk; explicitly selected single-k axes must equal one')
        if previous is not None:
            if (any(n < old if selected else n != old
                    for n, old, selected in zip(mesh, previous, directions))
                    or list(mesh) == previous):
                raise InputError('refine selected directions monotonically; keep other directions fixed')
        trials.append({
            'index': len(trials),
            'kmesh': list(mesh),
            'fixed_settings': deepcopy(fixed_settings),
            **deepcopy(identity),
        })
        previous = list(mesh)
    return {
        'schema': 'salmonpy.k-scan/1',
        **identity,
        'directions': list(directions),
        'single_k_axes': list(single_k_axes),
        'fixed_settings': deepcopy(fixed_settings),
        'kpoint_generator': 'SALMON-native',
        'trials': trials,
    }

def _tolerances(atol,rtol):
    return _number(atol,'atol'),_number(rtol,'rtol')


def run_grid_scan(plan, evaluate, *, atol, rtol, stop_when_converged=True):
    """Evaluate a fixed scalar observable (e.g. GS Hartree/atom) on each grid.

    evaluate(trial) returns value and scf_converged; nonconvergence warns and
    retains provisional evidence. Units, k points and SCF conditions are caller-owned.
    """
    atol,rtol=_tolerances(atol,rtol)
    if plan.get('schema')!='salmonpy.grid-scan/1':raise InputError('grid scan plan required')
    if type(stop_when_converged) is not bool:raise InputError('stop_when_converged must be boolean')
    _kernel()
    rows=[];selected=None;provisional=False;selected_provisional=False
    for trial in deepcopy(plan['trials']):
        row={**trial,'status':'complete','comparison':None}
        try:
            result=evaluate(deepcopy(trial));value=float(result['value'])
            _checked([value])
            if type(result.get('scf_converged')) is not bool:raise InputError('explicit scf_converged boolean required')
            row.update(value=value,scf_converged=result['scf_converged'],result_metadata=deepcopy(result.get('metadata',{})))
            if not row['scf_converged']:
                provisional=True;warnings.warn('SCF not converged; grid evidence is provisional',UserWarning,stacklevel=2)
            if rows and rows[-1]['status']=='complete':
                coarse=rows[-1]
                row['comparison']={**_comparison([coarse['value']],[value],atol,rtol),
                    'coarse_index':coarse['index'],'provisional':not (coarse['scf_converged'] and row['scf_converged'])}
                if row['comparison']['within_tolerance'] and (selected is None or
                        (selected_provisional and not row['comparison']['provisional'])):
                    selected=max(coarse['grid']['actual_spacing_angstrom'])
                    selected_provisional=row['comparison']['provisional']
        except (NumericalError,FloatingPointError) as exc:
            row.update(status='numerical_failure',value=None,error=str(exc))
        except (RuntimeFailure,OSError) as exc:
            row.update(status='runtime_failure',value=None,error=str(exc))
        rows.append(row)
        if (stop_when_converged and row.get('comparison')
                and row['comparison']['within_tolerance'] and not row['comparison']['provisional']):
            break
    return {'schema':'salmonpy.grid-scan-report/1','plan':deepcopy(plan),'material_id':plan['material_id'],
            'atol':atol,'rtol':rtol,'trials':rows,'selected_spacing_angstrom':selected,
            'provisional':provisional,'kpoint_convergence_established':False,
            'stopped_early':len(rows)<len(plan['trials']),'selected_provisional':selected_provisional}


def plan_dt_scan(*, duration_fs=3., levels=7, initial_dt=.2, material_id,
                 impulse=(0.,0.,1e-4), expected_electrons=None, metadata=None):
    """Halved dt, same physical duration and same A/c impulse on every trial.

    Initial A/c is zero. Every endpoint step receives the same post-impulse A/c;
    the integrated E is -impulse, independent of dt. End time is rounded up to a
    coarse step and then identical across trials. All quantities except fs are au.
    """
    identity=_identity(material_id,metadata)
    duration=_number(duration_fs,'duration_fs',positive=True)
    dt=_number(initial_dt,'initial_dt',positive=True)
    if type(levels) is not int or levels<1:raise InputError('positive integer levels required')
    A=np.asarray(impulse,dtype=float)
    if A.shape!=(3,) or not np.isfinite(A).all():raise InputError('finite three-component impulse required')
    if expected_electrons is not None:expected_electrons=_number(expected_electrons,'expected_electrons',positive=True)
    steps=math.ceil(duration/_AU_TIME_FS/dt)
    trials=[]
    for i in range(levels):
        value=dt/(2**i)
        if value==0:raise InputError('dt underflow in refinement plan')
        trials.append({'index':i,'dt_au':value,'steps':steps*(2**i)})
    return {'schema':'salmonpy.dt-scan/1',**identity,'trials':trials,
            'requested_duration_fs':duration,'duration_au':steps*dt,
            'duration_fs':steps*dt*_AU_TIME_FS,'impulse_A_over_c':A.tolist(),
            'expected_electrons':expected_electrons,'time_unit_fs':_AU_TIME_FS}



def _trial_resources(started):
    from .memory import process_memory
    peak, basis = process_memory()
    return {
        'elapsed_seconds': time.perf_counter() - started,
        'process_peak_rss_bytes': peak,
        'memory_basis': basis,
        'memory_scope': 'Process lifetime high-water RSS, not trial-only or simultaneous aggregate memory; children excluded.',
    }

def run_dt_scan(plan, new_state, *, electron_number=None, atol=0., rtol=1e-5,
                current_atol=None,current_rtol=None):
    """Stream independent states and stop a nonfinite trial at its first bad step.

    new_state(dt) starts at t=0,A=0. electron_number(state) must measure the actual
    occupied-wavefunction/density norm, not return the configured nelec. It is
    sampled at t=0 and after every step. Norm and optional current tolerances are
    independent; neither is a material-independent physical accuracy certificate.
    Default relative norm tolerance is 1e-5. Exceeding it records a result and
    continues the trial; only numerical breakdown ends a trial immediately.
    """
    atol,rtol=_tolerances(atol,rtol)
    compare=current_atol is not None or current_rtol is not None
    if compare:
        if current_atol is None or current_rtol is None:raise InputError('both current tolerances required')
        current_atol,current_rtol=_tolerances(current_atol,current_rtol)
    if plan.get('schema')!='salmonpy.dt-scan/1':raise InputError('dt scan plan required')
    _kernel()
    A=np.asarray(plan['impulse_A_over_c'],dtype=float);A.setflags(write=False)
    rows=[];nonbreaking=None;acceptable=None;current_choice=None
    def measured(state):
        value=float(state.electron_number if electron_number is None else electron_number(state))
        _checked([value],positive=True)
        return value
    for trial in deepcopy(plan['trials']):
        started = time.perf_counter()
        state=None;row={**trial,'status':'complete','current':None,'electron_number':None,'cleanup_error':None,'completed_steps':0,'attempted_step':0,'current_comparison':None}
        currents=[];norms=[]
        try:
            state=new_state(trial['dt_au']);norms=[measured(state)]
            reference=norms[0] if plan['expected_electrons'] is None else plan['expected_electrons']
            initial=np.asarray(state.current,dtype=float)
            if initial.shape!=(3,):raise RuntimeFailure('three-component current required')
            _checked(initial)
            currents=[initial.copy()]
            for step in range(1,trial['steps']+1):
                row['attempted_step']=step
                value=np.asarray(state.step(A),dtype=float)
                if value.shape!=(3,):raise RuntimeFailure('three-component current required')
                _checked(value)
                norms.append(measured(state));currents.append(value.copy());row['completed_steps']=step
            row.update(current=np.asarray(currents).tolist(),electron_number=norms,reference_electrons=reference,
                       **_norm_report(norms,reference,atol,rtol))
            nonbreaking=trial['dt_au'] if nonbreaking is None else max(nonbreaking,trial['dt_au'])
            if row['norm_within_tolerance']:acceptable=trial['dt_au'] if acceptable is None else max(acceptable,trial['dt_au'])
            if compare and rows and rows[-1]['status']=='complete':
                coarse=rows[-1];fine=np.asarray(currents)[::2];previous=np.asarray(coarse['current'])
                comparison=_comparison(previous,fine,current_atol,current_rtol)
                within=comparison['within_tolerance']
                row['current_comparison']={'coarse_index':coarse['index'],
                    'max_absolute_error':comparison['absolute_error'],
                    'relative_error':comparison['relative_error'],'within_tolerance':within}
                if within and current_choice is None:current_choice=coarse['dt_au']
        except (NumericalError,FloatingPointError) as exc:
            row.update(status='numerical_failure',error=str(exc),failed_step=row['attempted_step'],current=None,electron_number=None)
        except (RuntimeFailure,OSError) as exc:
            row.update(status='runtime_failure',error=str(exc),current=None,electron_number=None)
        finally:
            if state is not None:
                try:state.close()
                except Exception as exc:row['cleanup_error']=str(exc)
        row['resources'] = _trial_resources(started)
        rows.append(row)
    return {'schema':'salmonpy.dt-scan-report/1','plan':deepcopy(plan),'material_id':plan['material_id'],
            'metadata':deepcopy(plan['metadata']),'duration_au':plan['duration_au'],
            'impulse_A_over_c':plan['impulse_A_over_c'].copy(),'atol':atol,'rtol':rtol,
            'current_atol':current_atol,'current_rtol':current_rtol,'trials':rows,
            'nonbreaking_dt_au':nonbreaking,'norm_acceptable_dt_au':acceptable,
            'current_converged_dt_au':current_choice,'physical_accuracy_certified':False}




def _verify_gs_source(gs, calculation, material_id, scf):
    if gs.material_id != material_id:
        raise InputError('selected GS material ID differs from the trial')
    source_model = getattr(gs, 'calculation', None)
    if source_model is not None:
        def signature(model):
            return dict(model._restart_signature(),
                        fractional_positions=model.fractional_positions.tolist())
        if signature(source_model) != signature(calculation):
            raise InputError('selected GS model differs from the trial; do not reuse across grids or meshes')
        return
    from .gs_input import describe_gs_input
    if scf is None:
        from .dft import SCFSettings
        scf = SCFSettings()
    expected = describe_gs_input(calculation.input_text(scf), assets=calculation.input_assets,
                                 material_id=material_id)
    actual = gs.input_metadata()
    def normalized(metadata):
        record = metadata.as_dict()
        settings = deepcopy(record['settings'])
        # Ignore filenames and radial spacings only when explicit grid counts
        # and the normalized geometry are available in both declarations.
        for key in ('cell_bohr', 'atomic_numbers', 'fractional_positions',
                    'grid_counts', 'k_sampling', 'electrons', 'states'):
            if settings.get(key) is None:
                raise InputError('selected GS declaration cannot verify ' + key)
        settings.pop('grid_spacing_bohr', None)
        settings['pseudopotentials'] = sorted(
            [(item['atomic_number'], item['local_channel'], item['sha256'])
             for item in settings['pseudopotentials']], key=lambda item: item[0])
        return settings, sorted(record['assets_sha256'].values())
    if normalized(actual) != normalized(expected):
        raise InputError('selected GS input/assets differ from the requested model')


def gs_response_evaluator(session, calculation, dt_plan, *, scf=None,
                          allow_unconverged=False, norm_atol=0., norm_rtol=1e-5,
                          current_atol=None, current_rtol=None, gs_source=None):
    """Construct a grid/Nk evaluator using a caller-owned GS session.

    Construction is preparation only. Calling the returned function computes a
    new GS for that trial, creates independent RT states per dt, and closes its
    states/models/GS. It never closes the caller's session or changes calculation.
    This explicit recomputation route does not implicitly import saved GS data.
    gs_source(trial, model_input) may return a context manager yielding an
    existing GS instead. It owns loading/closing; nullcontext borrows a live GS.
    Model identity is checked before RT; there is no implicit SCF fallback.
    """
    if dt_plan.get('schema') != 'salmonpy.dt-scan/1':
        raise InputError('dt plan required')
    if type(allow_unconverged) is not bool:
        raise InputError('allow_unconverged must be boolean')
    norm_atol, norm_rtol = _tolerances(norm_atol, norm_rtol)
    if gs_source is not None and not callable(gs_source):
        raise InputError('gs_source must be a context-manager factory')

    @contextmanager
    def computed_source(trial, model_input):
        gs = session.run(model_input, scf=scf, material_id=template['material_id'],
                         allow_unconverged=allow_unconverged)
        try:
            yield gs
        finally:
            gs.close()

    template = deepcopy(dt_plan)
    counts = {row['dt_au']: row['steps'] for row in template['trials']}

    def evaluate(trial):
        if trial.get('material_id') != template['material_id']:
            raise InputError('trial and dt-plan material IDs differ')
        if ('grid' in trial) == ('kmesh' in trial):
            raise InputError('trial must select either grid counts or a k mesh')
        updates = ({'grid': tuple(trial['grid']['counts'])} if 'grid' in trial
                   else {'kmesh': tuple(trial['kmesh'])})
        model_input = replace(calculation, **updates)
        hashes = [potential.sha256 for potential in model_input.pseudopotentials]
        actual = {
            'grid': list(model_input.grid),
            'kmesh': list(model_input.kmesh),
            'xc': model_input.xc,
            'pp_sha256': hashes[0] if len(hashes) == 1 else hashes,
            'duration_au': template['duration_au'],
            'impulse_A_over_c': deepcopy(template['impulse_A_over_c']),
            'dt_au': next(iter(counts)) if len(counts) == 1 else None,
        }
        fixed = trial.get('fixed_settings')
        if fixed is not None:
            if not isinstance(fixed, dict) or not fixed:
                raise InputError('explicit fixed_settings required')
            if any(key not in actual or actual[key] != value for key, value in fixed.items()):
                raise InputError('declared fixed settings differ from the actual DFT/dt input')
            if len(counts) != 1:
                raise InputError('Nk comparisons require a single fixed-dt trial')
        trial_plan = deepcopy(template)
        trial_plan['metadata'].update(actual)
        started = time.perf_counter()
        resources = {'evaluator_started_scf': gs_source is None}
        source = computed_source if gs_source is None else gs_source
        try:
            with source(deepcopy(trial), model_input) as gs:
                preparation = time.perf_counter() - started
                resources['gs_preparation_seconds'] = preparation
                resources['gs_elapsed_seconds'] = preparation if gs_source is None else None
                if gs_source is not None:
                    error = None
                    try:
                        _verify_gs_source(gs, model_input, template['material_id'], scf)
                    except Exception as exc:
                        error = type(exc).__name__ + ': ' + str(exc)
                    comm = getattr(getattr(gs, 'session', None), 'comm', None)
                    errors = comm.allgather(error) if comm is not None else [error]
                    if any(errors):
                        raise InputError('GS source compatibility: ' + str(errors))
                info = gs.info
                if gs_source is not None and info.converged is not True and not allow_unconverged:
                    raise InputError('review unknown/unconverged GS before provisional response use')
                def new_state(dt):
                    model = gs.tddft_model(dt=dt, max_steps=counts[dt])
                    try:
                        state = model.new_state('convergence-trial')
                    except BaseException:
                        model.close()
                        raise

                    class OwnedTrial:
                        @property
                        def current(self):
                            return state.current

                        @property
                        def electron_number(self):
                            return state.electron_number

                        def step(self, A):
                            return state.step(A)

                        def close(self):
                            try:
                                state.close()
                            finally:
                                model.close()

                    return OwnedTrial()

                report = run_dt_scan(trial_plan, new_state, atol=norm_atol, rtol=norm_rtol,
                                     current_atol=current_atol, current_rtol=current_rtol)
                return {
                    'scf_converged': bool(info.converged),
                    'kmesh': list(model_input.kmesh),
                    'fixed_settings': ({key: deepcopy(actual[key]) for key in fixed}
                                       if fixed is not None else deepcopy(actual)),
                    'actual_settings': actual,
                    'dt_report': report,
                    'resources': resources,
                }
        finally:
            resources.update(_trial_resources(started))

    return evaluate

def _waveform_comparison(coarse, fine, atol, rtol):
    a=np.ascontiguousarray(coarse,dtype=np.float64)
    b=np.ascontiguousarray(fine,dtype=np.float64)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or not len(a):
        raise InputError('current traces must share shape (time,3)')
    stats=np.empty(4);accepted=c.c_int()
    code=_kernel().sp_convergence_waveforms(a.size,a.ctypes.data,b.ctypes.data,
                                           atol,rtol,stats.ctypes.data,c.byref(accepted))
    if code:raise NumericalError('native current comparison rejected nonfinite arithmetic')
    return {'absolute_rms_error':float(stats[0]),
            'relative_rms_error':float(stats[1]) if stats[2]>0 else None,
            'reference_rms':float(stats[2]),'maximum_absolute_error':float(stats[3]),
            'within_tolerance':bool(accepted.value)}


def run_current_grid_scan(plan, evaluate, *, rtol=.05, atol=0., stop_when_converged=True):
    """Screen grid currents at norm-qualified dt; default relative RMS is 5%.

    This screening default does not certify dielectric or high-harmonic spectra.
    Select tighter observable-specific tolerances and verify spectral convergence
    when the scientific target requires them.

    evaluate(trial) returns scf_converged and dt_report from run_dt_scan. Hold
    material, excitation, k sampling and physical duration fixed. Nested endpoint
    grids are aligned by subsampling; no interpolation changes the observables.
    """
    return _run_current_sampling_scan(plan, evaluate, rtol=rtol, atol=atol,
                                      stop_when_converged=stop_when_converged, kind='grid')


def run_current_k_scan(plan, evaluate, *, rtol, atol=0., stop_when_converged=True):
    """Compare explicitly planned k meshes through caller-supplied GS/RT work.

    evaluate returns kmesh, fixed_settings, scf_converged and a run_dt_scan
    dt_report. Use identical dt across meshes. The current tolerance is explicit;
    acceptance is numerical evidence for this trace, not spectral certification.
    """
    return _run_current_sampling_scan(plan, evaluate, rtol=rtol, atol=atol,
                                      stop_when_converged=stop_when_converged, kind='k')


def _run_current_sampling_scan(plan, evaluate, *, rtol, atol, stop_when_converged, kind):
    atol,rtol=_tolerances(atol,rtol)
    if plan.get('schema') != f'salmonpy.{kind}-scan/1':
        raise InputError(kind + ' scan plan required')
    if type(stop_when_converged) is not bool:raise InputError('stop_when_converged must be boolean')
    _kernel()
    rows=[];selected=None;selected_provisional=False;provisional=False
    for trial in deepcopy(plan['trials']):
        row={**trial,'status':'complete','comparison':None}
        try:
            value=evaluate(deepcopy(trial))
            if kind == 'k' and (value.get('kmesh') != trial['kmesh']
                                or value.get('fixed_settings') != plan['fixed_settings']):
                raise InputError('k-mesh evaluator must attest the planned mesh and fixed settings')
            if type(value.get('scf_converged')) is not bool:raise InputError('explicit scf_converged boolean required')
            report=deepcopy(value['dt_report'])
            if report['material_id']!=plan['material_id']:raise InputError('grid and dt material IDs differ')
            row.update(scf_converged=value['scf_converged'],dt_report=report)
            if 'resources' in value:
                row['resources'] = deepcopy(value['resources'])
            if not row['scf_converged']:
                provisional=True
                warnings.warn('SCF not converged; current-grid evidence is provisional',UserWarning,stacklevel=2)
            dt=report.get('norm_acceptable_dt_au')
            if (kind == 'k' and dt is not None and
                    'dt_au' in plan['fixed_settings'] and dt != plan['fixed_settings']['dt_au']):
                raise InputError('k comparison must use the declared fixed dt')
            eligible=[t for t in report['trials'] if t['dt_au']==dt and t['status']=='complete' and t.get('norm_within_tolerance')]
            if not eligible:
                row['status']='dt_unresolved'
            else:
                row['selected_dt_au']=dt
                trace=np.asarray(eligible[0]['current'],dtype=float)
                if trace.ndim!=2 or trace.shape[1]!=3 or len(trace)<2:raise InputError('current trace must include initial and final three-component samples')
                if not math.isclose((len(trace)-1)*dt,report['duration_au'],rel_tol=1e-12):raise InputError('current samples do not span the declared duration')
                row['current']=_checked(trace).tolist()
                if rows and rows[-1]['status']=='complete':
                    coarse=rows[-1];previous=coarse['dt_report']
                    if (report['material_id']!=previous['material_id'] or
                        report['impulse_A_over_c']!=previous['impulse_A_over_c'] or
                        report['atol']!=previous['atol'] or report['rtol']!=previous['rtol'] or
                        report['duration_au']!=previous['duration_au']):
                        raise InputError('current grid comparison requires matching material, impulse, norm target and duration')
                    if kind == 'k' and coarse['selected_dt_au'] != dt:
                        raise InputError('k comparison requires identical electronic dt')
                    a=np.asarray(coarse['current'],dtype=float);b=np.asarray(row['current'],dtype=float)
                    if coarse['selected_dt_au']>=dt:
                        ratio=coarse['selected_dt_au']/dt;stride=round(ratio)
                        if stride<1 or not math.isclose(ratio,stride,rel_tol=1e-12):raise InputError('nested current sample times required')
                        b=b[::stride]
                    else:
                        ratio=dt/coarse['selected_dt_au'];stride=round(ratio)
                        if stride<1 or not math.isclose(ratio,stride,rel_tol=1e-12):raise InputError('nested current sample times required')
                        a=a[::stride]
                    row['comparison']={**_waveform_comparison(a,b,atol,rtol),
                        'coarse_index':coarse['index'],'sample_count':len(a),
                        'provisional':not (coarse['scf_converged'] and row['scf_converged'])}
                    comparison=row['comparison']
                    if comparison['within_tolerance'] and (selected is None or
                        (selected_provisional and not comparison['provisional'])):
                        selected=(max(coarse['grid']['actual_spacing_angstrom']) if kind == 'grid'
                                  else list(coarse['kmesh']))
                        selected_provisional=comparison['provisional']
        except (NumericalError,FloatingPointError) as exc:
            row.update(status='numerical_failure',error=str(exc))
        except (RuntimeFailure,OSError) as exc:
            row.update(status='runtime_failure',error=str(exc))
        rows.append(row)
        if (stop_when_converged and row.get('comparison') and
            row['comparison']['within_tolerance'] and not row['comparison']['provisional']):break
    return {'schema':f'salmonpy.current-{kind}-report/1','plan':deepcopy(plan),'material_id':plan['material_id'],
            'metric':'current relative RMS at common physical times','rtol':rtol,'atol':atol,
            'trials':rows,('selected_spacing_angstrom' if kind == 'grid' else 'selected_kmesh'):selected,'selected_provisional':selected_provisional,
            'provisional':provisional,'stopped_early':len(rows)<len(plan['trials']),
            'kpoint_convergence_established':False, 'physical_accuracy_certified':False}



def write_convergence_report(report, directory, *, spectrum_window='hann',
                             spectrum_time_range_au=None, spectrum_frequency_range_au=None):
    """Save existing numerical evidence and optional figures; start no calculation.

    Figures visualize stored samples/statistics without recomputing a convergence
    criterion. Missing plotting dependencies warn and preserve JSON/CSV evidence.
    Only the reporting MPI rank should call this function with a new directory.
    """
    import csv
    import json
    from pathlib import Path

    schemas = ('salmonpy.current-grid-report/1', 'salmonpy.current-k-report/1',
               'salmonpy.dt-scan-report/1')
    if report.get('schema') not in schemas or not isinstance(report.get('trials'), list):
        raise InputError('current grid/k or dt scan report required')
    from ._convergence_spectra import spectrum_options
    spectral_options = spectrum_options(spectrum_window, spectrum_time_range_au, spectrum_frequency_range_au)
    evidence = deepcopy(report)
    serialized = json.dumps(evidence, indent=2, allow_nan=False) + '\n'
    rows = []
    traces = []
    for trial in evidence['trials']:
        if 'kmesh' in trial:
            label = 'Nk=' + 'x'.join(map(str, trial['kmesh']))
        elif 'grid' in trial:
            label = 'Nr=' + 'x'.join(map(str, trial['grid']['counts']))
        else:
            label = 'dt=' + str(trial.get('dt_au')) + ' au'
        comparison = trial.get('comparison') or trial.get('current_comparison') or {}
        norm_trial = trial
        if 'dt_report' in trial:
            norm_trial = next((item for item in trial['dt_report']['trials']
                               if item.get('dt_au') == trial.get('selected_dt_au')), {})
        rows.append({
            'index': trial['index'],
            'label': label,
            'status': trial['status'],
            'scf_converged': trial.get('scf_converged'),
            'provisional': comparison.get('provisional'),
            'relative_current_error': comparison.get('relative_rms_error', comparison.get('relative_error')),
            'within_tolerance': comparison.get('within_tolerance'),
            'max_electron_loss_fraction': norm_trial.get('norm_max_loss_fraction'),
            'elapsed_seconds': (trial.get('resources') or {}).get('elapsed_seconds'),
            'gs_elapsed_seconds': (trial.get('resources') or {}).get('gs_elapsed_seconds'),
            'process_peak_rss_bytes': (trial.get('resources') or {}).get('process_peak_rss_bytes'),
            'error': trial.get('error'),
        })
        if trial['status'] == 'complete':
            traces.append((label, trial.get('selected_dt_au', trial.get('dt_au')),
                           trial.get('current'), norm_trial.get('electron_number'),
                           norm_trial.get('reference_electrons')))
    output = Path(directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'report.json').write_text(serialized, encoding='utf-8')
    columns = ['index', 'label', 'status', 'scf_converged', 'provisional',
               'relative_current_error', 'within_tolerance',
               'max_electron_loss_fraction', 'elapsed_seconds', 'gs_elapsed_seconds',
               'process_peak_rss_bytes', 'error']
    with (output / 'trials.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        'schema': 'salmonpy.convergence-figures/1',
        'material_id': evidence.get('material_id'),
        'trials': rows,
        'plot_status': 'unavailable',
        'physical_accuracy_certified': False,
        'notes': ['Unknown values remain null; failed/unresolved traces are excluded.',
                  'Plots use stored samples and errors; no numerical acceptance is recomputed.',
                  'Compare the original report and requested observable; the user makes the physical judgment.'],
    }
    figures = []
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        current_figure = Figure(figsize=(9, 8))
        figures.append(current_figure)
        FigureCanvasAgg(current_figure)
        current_axes = current_figure.subplots(3, 1, sharex=True)
        norm_figure = Figure(figsize=(9, 4))
        figures.append(norm_figure)
        FigureCanvasAgg(norm_figure)
        norm_axis = norm_figure.subplots()
        for label, dt, currents, norms, reference in traces:
            if dt is None:
                continue
            if currents is not None:
                times = [index * dt for index in range(len(currents))]
                for component, axis in enumerate(current_axes):
                    axis.plot(times, [sample[component] for sample in currents], label=label)
            if norms is not None:
                norm_axis.plot([index * dt for index in range(len(norms))], norms, label=label)
                if reference is not None:
                    norm_axis.axhline(reference, color='grey', linestyle=':', alpha=.5)
        for component, axis in zip('xyz', current_axes):
            axis.set_ylabel('j_' + component + ' (a.u.)')
            axis.grid(alpha=.25)
            if axis.lines:
                axis.legend(fontsize='small')
        current_axes[-1].set_xlabel('Time (a.u.)')
        current_axes[0].set_title('Stored current traces; inspect failures and unresolved trials in trials.csv')
        norm_axis.set(xlabel='Time (a.u.)', ylabel='Measured electron number',
                      title='Stored electron-number histories (dotted: reference)')
        norm_axis.grid(alpha=.25)
        if norm_axis.lines:
            norm_axis.legend(fontsize='small')
        error_figure = Figure(figsize=(9, 4))
        figures.append(error_figure)
        FigureCanvasAgg(error_figure)
        error_axis = error_figure.subplots()
        measured = [row for row in rows if row['relative_current_error'] is not None]
        error_axis.plot([row['index'] for row in measured],
                        [row['relative_current_error'] for row in measured], 'o-')
        tolerance = evidence.get('current_rtol') if evidence['schema'] == schemas[2] else evidence.get('rtol')
        if tolerance is not None and evidence['schema'] != schemas[2]:
            error_axis.axhline(tolerance, linestyle='--', label='Declared relative tolerance')
            error_axis.legend()
        error_axis.set(xlabel='Trial index (see trials.csv)', ylabel='Reported relative current error',
                       title='Adjacent-trial differences; missing/zero-reference errors are not plotted')
        if evidence['schema'] == schemas[2]:
            error_axis.set(ylabel='Peak-normalized maximum current error',
                           title='Adjacent dt differences; pointwise acceptance is recorded in trials.csv')
            summary['notes'].append(
                'dt current acceptance is pointwise atol+rtol*abs(reference); the plotted peak-normalized maximum is a different statistic.')
        error_axis.grid(alpha=.25)
        for figure, name in zip(figures, ('currents.png', 'electron-number.png', 'current-errors.png')):
            figure.suptitle(str(evidence.get('material_id', 'Material not specified')), fontsize=10)
            figure.tight_layout(rect=(0, 0, 1, .96))
            figure.savefig(output / name, dpi=150)
        summary['plot_status'] = 'saved'
    except Exception as exc:
        summary['plot_error'] = str(exc)
        warnings.warn('Convergence JSON/CSV saved; figures unavailable: ' + str(exc),
                      UserWarning, stacklevel=2)
    finally:
        for figure in figures:
            figure.clear()
    summary['spectrum'] = {'status': 'not_requested'}
    if evidence['schema'] == 'salmonpy.current-k-report/1':
        try:
            from ._convergence_spectra import write_k_spectra
            summary['spectrum'] = write_k_spectra(traces, output, *spectral_options,
                                                       material_id=evidence.get('material_id'))
        except Exception as exc:
            summary['spectrum'] = {
                'status': 'unavailable',
                'error': str(exc),
                'arrays_saved': (output/'current-spectra.npz').is_file(),
            }
            warnings.warn('Current traces saved; k spectrum figure unavailable: '+str(exc),
                          UserWarning, stacklevel=2)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n',
                                         encoding='utf-8')
    return output

def run_vacuum_grid_check(plan, *, dt, steps, mode_numbers=(1, 0, 0),
                          seed_axis=2, packet_axis=None, packet_center=(0, 0, 0),
                          packet_width=1., probe_index=None, reference_uniform=False,
                          retain_fields=False, source_profile=None, source_samples=None,
                          initial_amplitude=1., pml_thickness=None, pml_order=4.,
                          pml_reflection=1e-7):
    """Run a 3-D vacuum check using SALMON's E/H curl updates.

    source_profile optionally specifies physical J on E edges, shaped (3,) or
    (3,nz,ny,nx); source_samples has exactly steps entries at n+1/2. Their product
    drives E[n] -> E[n+1]. Set initial_amplitude=0 for an initially dark box.
    The source is a prescribed current, not an imposed incident E wave or a
    transverse-field correction. Its continuity charge, midpoint J.E work and
    energy/Gauss defects are computed in Fortran. Source work and injected
    energy have opposite signs. The charge starts at zero.

    Optional pml_thickness is (3,2), in bohr: lower/upper layers for x,y,z.
    An axis with either layer uses PEC outer faces; a zero-width opposite
    face is bare PEC. Axes with both widths zero remain periodic. Layer
    coefficients use physical E/H positions, polynomial pml_order and nominal
    continuum round-trip amplitude target pml_reflection. That target is not
    a guarantee of discrete-grid reflection. With PML, stored field change
    plus source work includes absorption and is not a conservation error.
    Gauss charge diagnostics then cover interior nodes only. Place sources
    inside the vacuum interior; overlap with PML or walls warns and continues.
    Prefer initial_amplitude=0 with a current pulse for boundary measurements.

    This explicit calculation does not enable materials or MPI on the
    proposed grid. E[n] and time-centered H[n] probes have distinct Yee spatial
    positions, returned in component_positions. Energy is the conserved discrete
    staggered energy, without the common Gaussian-unit factor 1/(4*pi).
    """
    return _run_grid_check(plan, dt=dt, steps=steps, mode_numbers=mode_numbers,
                           seed_axis=seed_axis, packet_axis=packet_axis,
                           packet_center=packet_center, packet_width=packet_width,
                           probe_index=probe_index, reference_uniform=reference_uniform,
                           retain_fields=retain_fields, source_inputs=(source_profile, source_samples, initial_amplitude),
                           boundary_inputs=None if pml_thickness is None else (pml_thickness,pml_order,pml_reflection))


def run_dielectric_grid_check(plan, *, epsilon, dt, steps, mode_numbers=(1, 0, 0),
                              seed_axis=2, packet_axis=None, packet_center=(0, 0, 0),
                              packet_width=1., probe_index=None, reference_uniform=False,
                              retain_fields=False, source_profile=None, source_samples=None, initial_amplitude=1.,
                              pml_thickness=None, pml_order=4., pml_reflection=1e-7):
    """Explicit periodic E/H calculation with positive nondispersive permittivity.

    epsilon is an isotropic scalar, three uniform diagonal components, or an
    array shaped (3,nz,ny,nx) at the individual E-component Yee positions. There
    is no implicit interface averaging, rotated-tensor or LD support here.
    Initial D is a discrete curl, so divergence D vanishes even across materials.
    History column 8 reports divergence D. Probe H is centered at step n.
    Source/PML options follow run_vacuum_grid_check; keep the PML layer vacuum.
    balance_history reports the independently accumulated field/source/boundary budget.
    """
    if epsilon is None or np.iscomplexobj(epsilon):
        raise InputError('epsilon must contain real positive values')
    return _run_grid_check(plan, dt=dt, steps=steps, epsilon=epsilon,
                           mode_numbers=mode_numbers, seed_axis=seed_axis,
                           packet_axis=packet_axis, packet_center=packet_center,
                           packet_width=packet_width, probe_index=probe_index,
                           reference_uniform=reference_uniform, retain_fields=retain_fields,
                            source_inputs=(source_profile,source_samples,initial_amplitude),
                            boundary_inputs=None if pml_thickness is None else (pml_thickness,pml_order,pml_reflection))


def run_ld_grid_check(plan, *, materials, material_ids=1, dt, steps,
                      mode_numbers=(1, 0, 0), seed_axis=2, packet_axis=None,
                      packet_center=(0, 0, 0), packet_width=1., probe_index=None,
                      reference_uniform=False, retain_fields=False,
                      solve_rtol=1e-12, max_iterations=200, source_profile=None, source_samples=None, initial_amplitude=1.,
                              pml_thickness=None, pml_order=4., pml_reflection=1e-7):
    """Explicit periodic LD/E/H verification on the supplied coordinates.

    materials contains reciprocal LorentzDrude models; IDs 1..N
    select them at each E-component Yee position, and ID 0 selects vacuum.
    material_ids is an integer scalar, diagonal triple or (3,nz,ny,nx) array.
    Off-diagonal poles use positive auxiliary oscillators and volume adjoints.
    Optional source and PML settings are the same as run_vacuum_grid_check.
    The absorbing layer must be vacuum, including tensor interpolation support.
    Source work uses the final corrected E midpoint. balance_history includes
    independently accumulated boundary work, material energy and material heat.
    Material work and heat are physical Gaussian atomic-unit energies;
    field energy uses the discrete staggered invariant divided by 4*pi.
    """
    from .ld import LorentzDrude, LDModelConfig
    try:
        models = tuple(materials)
    except TypeError as exc:
        raise InputError('materials must be a nonempty sequence of LorentzDrude models') from exc
    if not models or any(not isinstance(model, LorentzDrude) for model in models):
        raise InputError('materials must be a nonempty sequence of LorentzDrude models')
    configs = [model.config for model in models]
    full_tensor = any(not isinstance(config, LDModelConfig) and
                      config.representation == 'reciprocal_tensor' for config in configs)
    solve_rtol, max_iterations = _solver_parameters(solve_rtol, max_iterations)
    poles = max(len(config.strength) for config in configs)
    nm = len(configs)
    if nm >= 2**31-1 or poles >= 2**31:
        raise InputError('LD material dimensions exceed the calculation interface')
    wp = np.empty(nm, dtype=np.float64)
    strengths = np.zeros((nm, 3, 3, poles) if full_tensor else (nm, 3, poles), dtype=np.float64)
    omega = np.zeros((nm, poles), dtype=np.float64)
    gamma = np.zeros((nm, poles), dtype=np.float64)
    eps = np.zeros((nm, 3, 3) if full_tensor else (nm, 3), dtype=np.float64)
    for index, config in enumerate(configs):
        count = len(config.strength)
        wp[index] = config.plasma_frequency
        omega[index, :count] = config.resonance
        gamma[index, :count] = config.damping
        if full_tensor:
            for axis in range(3):
                if isinstance(config, LDModelConfig):
                    strengths[index, axis, axis, :count] = config.strength
                    eps[index, axis, axis] = config.epsilon_infinity
                else:
                    for other in range(3):
                        strengths[index, axis, other, :count] = np.asarray(config.strength)[:, axis, other]
                    eps[index, axis, :] = config.epsilon_infinity[axis]
        elif isinstance(config, LDModelConfig):
            strengths[index, :, :count] = config.strength
            eps[index, :] = config.epsilon_infinity
        else:
            for axis in range(3):
                strengths[index, axis, :count] = np.asarray(config.strength)[:, axis, axis]
                eps[index, axis] = config.epsilon_infinity[axis][axis]
    try:
        raw_ids = np.asarray(material_ids)
        if not np.issubdtype(raw_ids.dtype, np.integer):
            raise InputError('material_ids must contain integers')
        ids = np.array(raw_ids, dtype=np.int64, order='C', copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError('material_ids must contain integers') from exc
    inputs = (ids, wp, strengths, omega, gamma, eps)
    result = _run_grid_check(plan, dt=dt, steps=steps, mode_numbers=mode_numbers,
                           seed_axis=seed_axis, packet_axis=packet_axis,
                           packet_center=packet_center, packet_width=packet_width,
                           probe_index=probe_index, reference_uniform=reference_uniform,
                           retain_fields=retain_fields,
                           ld_inputs=None if full_tensor else inputs,
                           ld_tensor_inputs=(*inputs, solve_rtol, max_iterations) if full_tensor else None,
                            source_inputs=(source_profile,source_samples,initial_amplitude),
                            boundary_inputs=None if pml_thickness is None else (pml_thickness,pml_order,pml_reflection))
    if full_tensor:
        _warn_grid_solve(result)
    return result


def run_tensor_grid_check(plan, *, epsilon, dt, steps, mode_numbers=(1, 0, 0),
                          seed_axis=2, packet_axis=None, packet_center=(0, 0, 0),
                          packet_width=1., probe_index=None, reference_uniform=False,
                          retain_fields=False, solve_rtol=1e-12, max_iterations=200, source_profile=None, source_samples=None, initial_amplitude=1.,
                              pml_thickness=None, pml_order=4., pml_reflection=1e-7):
    """Periodic nonuniform E/H with a positive symmetric nondispersive tensor.

    epsilon is a constant3x3 matrix or primal-node (nz,ny,nx,3,3) matrices.
    Volume-weighted two-edge averaging and its adjoint preserve work. Constant
    diagonal tensors reduce to the existing dielectric update. This is not an
    LD tensor entry point. Iteration-budget exhaustion warns; inspect residual,
    energy and Gauss diagnostics before using a result. Source/PML options follow
    run_vacuum_grid_check. Keep constitutive contrast and its two-edge tensor
    support outside the vacuum PML; balance_history includes boundary work.
    """
    if np.iscomplexobj(epsilon):
        raise InputError('epsilon must be a real symmetric positive-definite tensor')
    try:
        coefficients = np.array(epsilon, dtype=np.float64, order='C', copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError('epsilon must contain real tensor coefficients') from exc
    solve_rtol, max_iterations = _solver_parameters(solve_rtol, max_iterations)
    result = _run_grid_check(plan, dt=dt, steps=steps, mode_numbers=mode_numbers,
                            seed_axis=seed_axis, packet_axis=packet_axis,
                            packet_center=packet_center, packet_width=packet_width,
                            probe_index=probe_index, reference_uniform=reference_uniform,
                            retain_fields=retain_fields,
                            tensor_inputs=(coefficients, solve_rtol, int(max_iterations)),
                            source_inputs=(source_profile,source_samples,initial_amplitude),
                            boundary_inputs=None if pml_thickness is None else (pml_thickness,pml_order,pml_reflection))
    _warn_grid_solve(result)
    return result


def _solver_parameters(solve_rtol, max_iterations):
    solve_rtol = _number(solve_rtol, 'solve_rtol', positive=True)
    if (isinstance(max_iterations, (bool, np.bool_)) or
            not isinstance(max_iterations, (int, np.integer)) or
            not 0 <= max_iterations < 2**31):
        raise InputError('max_iterations must be a nonnegative integer')
    return solve_rtol, int(max_iterations)


def _warn_grid_solve(result):
    if result['tensor_iteration_budget_hits']:
        warnings.warn('Tensor E solve reached its iteration budget; maximum relative residual '
                      f"{result['tensor_max_relative_residual']:.3g}. Inspect energy and Gauss diagnostics.",
                      RuntimeWarning, stacklevel=3)


def _run_grid_check(plan, *, dt, steps, mode_numbers, seed_axis, packet_axis,
                    packet_center, packet_width, probe_index, reference_uniform,
                    retain_fields, epsilon=None, ld_inputs=None, tensor_inputs=None, ld_tensor_inputs=None, source_inputs=None, boundary_inputs=None):
    def integer(value, name, minimum, maximum):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise InputError(name + ' must be an integer')
        if not minimum <= value <= maximum:
            raise InputError(name + ' is outside the supported range')
        return int(value)

    if not isinstance(plan, dict) or plan.get('schema') != 'salmonpy.local-grid-plan/1':
        raise InputError('a local-grid plan is required')
    try:
        coords = [np.array(v, dtype=np.float64, order='C', copy=True)
                  for v in plan['coordinates']]
    except (KeyError, TypeError, ValueError) as exc:
        raise InputError('three coordinate vectors are required') from exc
    if len(coords) != 3 or any(v.ndim != 1 or len(v) < 3 for v in coords):
        raise InputError('each coordinate vector needs at least two cells')
    counts = [integer(len(v)-1, 'cell count', 2, 2**31-3) for v in coords]
    steps = integer(steps, 'steps', 0, 2**31-2)
    dt = _number(dt, 'dt', positive=True)
    seed_axis = integer(seed_axis, 'seed_axis', 0, 2)
    axis = 0 if packet_axis is None else integer(packet_axis, 'packet_axis', 0, 2)+1
    try:
        modes_list = list(mode_numbers)
        probe_list = list(probe_index) if probe_index is not None else [n//2 for n in counts]
        center = np.array(packet_center, dtype=np.float64, order='C', copy=True)
    except (TypeError, ValueError) as exc:
        raise InputError('invalid mode, probe or packet coordinates') from exc
    if len(modes_list) != 3 or len(probe_list) != 3 or center.shape != (3,):
        raise InputError('modes, probe and packet center must have three components')
    modes = np.array([integer(v, 'mode', -2**31+1, 2**31-1) for v in modes_list], dtype=np.int32)
    probe = np.array([integer(v, 'probe', 0, n-1)+1 for v, n in zip(probe_list, counts)], dtype=np.int32)
    width = _number(packet_width, 'packet_width', positive=True)
    if not isinstance(reference_uniform, bool) or not isinstance(retain_fields, bool):
        raise InputError('reference_uniform and retain_fields must be boolean')
    dielectric = epsilon is not None
    permittivity = None
    if dielectric:
        try:
            permittivity = np.array(epsilon, dtype=np.float64, order='C', copy=True)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InputError('epsilon must contain real positive values') from exc
        if permittivity.shape not in ((), (3,), (3, *counts[::-1])):
            raise InputError('epsilon must be scalar, three diagonal components, or (3,nz,ny,nx)')
    material_inputs = ld_inputs if ld_inputs is not None else ld_tensor_inputs
    if material_inputs is not None:
        if material_inputs[0].shape not in ((), (3,), (3, *counts[::-1])):
            raise InputError('material_ids must be scalar, a triple or (3,nz,ny,nx)')
        material_history = np.empty((steps+1, 11), dtype=np.float64)
        material_stats = np.empty(4, dtype=np.float64)
    if tensor_inputs is not None:
        if tensor_inputs[0].shape not in ((3, 3), (*counts[::-1], 3, 3)):
            raise InputError('epsilon must be (3,3) or primal-node (nz,ny,nx,3,3)')
        tensor_stats = np.empty(8, dtype=np.float64)
    if ld_tensor_inputs is not None:
        tensor_stats = np.empty(9, dtype=np.float64)
    if boundary_inputs is not None:
        thickness_value, order_value, reflection_value = boundary_inputs
        if np.iscomplexobj(thickness_value):
            raise InputError('pml_thickness must be real')
        try:
            thickness = np.array(thickness_value, dtype=np.float64, order='C', copy=True)
            order, reflection = float(order_value), float(reflection_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InputError('invalid PML thickness, order or reflection target') from exc
        if thickness.shape != (3, 2):
            raise InputError('pml_thickness must be (3,2): lower/upper thicknesses for x,y,z')
        boundary_stats = np.empty(3, dtype=np.float64)
    source = False
    if source_inputs is not None:
        profile_value, samples_value, amplitude_value = source_inputs
        if isinstance(amplitude_value, (bool, np.bool_)):
            raise InputError('initial_amplitude must be real')
        try:
            amplitude = float(amplitude_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise InputError('initial_amplitude must be real') from exc
        if (profile_value is None) != (samples_value is None):
            raise InputError('source_profile and source_samples must be provided together')
        source = profile_value is not None or amplitude != 1. or boundary_inputs is not None
        if source:
            if profile_value is None:
                profile_value, samples_value = (0., 0., 0.), np.zeros(steps)
            if np.iscomplexobj(profile_value) or np.iscomplexobj(samples_value):
                raise InputError('source profile and samples must be real')
            try:
                profile = np.array(profile_value, dtype=np.float64, order='C', copy=True)
                samples = np.array(samples_value, dtype=np.float64, order='C', copy=True)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InputError('invalid source profile or samples') from exc
            if profile.shape not in ((3,), (3, *counts[::-1])) or samples.shape != (steps,):
                raise InputError('source_profile needs (3,) or (3,nz,ny,nx); source_samples needs (steps,)')
            source_history = np.empty((steps+1, 5), dtype=np.float64)
            charge = np.empty(tuple(counts[::-1]), dtype=np.float64)
    material_entry = dielectric or material_inputs is not None or tensor_inputs is not None
    budget = source
    balance_history = np.empty((steps+1, 7) if budget else (1,), dtype=np.float64)
    balance_stats = np.zeros(3, dtype=np.float64)
    if boundary_inputs is None:
        thickness = np.zeros((3,2), dtype=np.float64)
        order, reflection = 4., 1e-7
        boundary_stats = np.zeros(3, dtype=np.float64)
    if not source:
        profile = np.zeros(3, dtype=np.float64)
        samples = np.zeros(1, dtype=np.float64)
        amplitude = 1.
        source_history = np.empty(1, dtype=np.float64)
        charge = np.empty(1, dtype=np.float64)
    history = np.empty((steps+1, 10), dtype=np.float64)
    stats = np.empty(24, dtype=np.float64)
    final = np.empty((12, *counts[::-1]) if retain_fields else (1,), dtype=np.float64)
    lib = _kernel()
    try:
        fn = (lib.sp_tensor_ld_grid_response if ld_tensor_inputs is not None else
              lib.sp_tensor_grid_response if tensor_inputs is not None else
              lib.sp_ld_grid_response if ld_inputs is not None else
              lib.sp_dielectric_grid_response if dielectric else
              lib.sp_absorbing_grid_response if source else lib.sp_vacuum_grid_check)
    except AttributeError as exc:
        raise RuntimeFailure('grid check requires a matching calculation library') from exc
    fn.argtypes = ([c.c_int]*4 + [c.c_double]*2 + [c.c_void_p]*4 +
                   [c.c_int]*2 + [c.c_void_p, c.c_double, c.c_void_p, c.c_int,
                                 c.c_int64, c.c_void_p, c.c_void_p, c.c_void_p])
    if dielectric:
        fn.argtypes += [c.c_int64, c.c_void_p]
    extra = (permittivity.size, permittivity.ctypes.data) if dielectric else ()
    if ld_inputs is not None:
        ids, wp, strengths, omega, gamma, eps = ld_inputs
        fn.argtypes += [c.c_int, c.c_int, c.c_int64] + [c.c_void_p]*8
        extra = (len(wp), strengths.shape[-1], ids.size,
                 *(v.ctypes.data for v in (ids, wp, strengths, omega, gamma, eps,
                                          material_history, material_stats)))
    if ld_tensor_inputs is not None:
        ids, wp, strengths, omega, gamma, eps, tolerance, iterations = ld_tensor_inputs
        fn.argtypes += [c.c_int, c.c_int, c.c_int64] + [c.c_void_p]*8 + [c.c_double, c.c_int, c.c_void_p]
        extra = (len(wp), strengths.shape[-1], ids.size,
                 *(v.ctypes.data for v in (ids, wp, strengths, omega, gamma, eps, material_history, material_stats)),
                 tolerance, iterations, tensor_stats.ctypes.data)
    if tensor_inputs is not None:
        coefficients, tolerance, iterations = tensor_inputs
        fn.argtypes += [c.c_int64, c.c_void_p, c.c_double, c.c_int, c.c_void_p]
        extra = (coefficients.size, coefficients.ctypes.data, tolerance, iterations, tensor_stats.ctypes.data)
    if material_entry:
        fn.argtypes += [c.c_int, c.c_int64, c.c_void_p, c.c_void_p, c.c_double,
                        c.c_void_p, c.c_void_p, c.c_void_p, c.c_double, c.c_double,
                        c.c_void_p, c.c_void_p, c.c_void_p]
        extra += (int(source), profile.size, profile.ctypes.data, samples.ctypes.data, amplitude,
                  source_history.ctypes.data, charge.ctypes.data, thickness.ctypes.data, order, reflection,
                  boundary_stats.ctypes.data, balance_history.ctypes.data, balance_stats.ctypes.data)
    elif source:
        fn.argtypes += [c.c_int64, c.c_void_p, c.c_void_p, c.c_double, c.c_void_p, c.c_void_p]
        extra = (profile.size, profile.ctypes.data, samples.ctypes.data, amplitude,
                 source_history.ctypes.data, charge.ctypes.data)
        fn.argtypes += [c.c_void_p, c.c_double, c.c_double, c.c_void_p, c.c_void_p, c.c_void_p]
        extra += (thickness.ctypes.data, order, reflection, boundary_stats.ctypes.data,
                  balance_history.ctypes.data, balance_stats.ctypes.data)
    fn.restype = c.c_int
    status = fn(*counts, steps, dt, 137.035999084,
                *(v.ctypes.data for v in coords), modes.ctypes.data,
                seed_axis+1, axis, center.ctypes.data, width, probe.ctypes.data,
                int(reference_uniform), final.size if retain_fields else 0,
                history.ctypes.data, stats.ctypes.data, final.ctypes.data, *extra)
    if status == 1:
        raise InputError('invalid coordinates, material/source coefficients, IDs, uniform reference or CFL timestep')
    if status == 2:
        raise RuntimeFailure('unable to allocate grid work arrays')
    if status == 5:
        raise InputError('PML must have a vacuum collar: move material contrast and tensor support out of the absorbing layers/walls')
    if status:
        raise NumericalError('grid check encountered invalid numerical arithmetic')
    result = dict(zip(('initial_energy', 'max_relative_energy_drift',
                       'maximum_divergence_E', 'maximum_divergence_H',
                       'vacuum_cfl_dt_au', 'max_absolute_energy_drift'), map(float, stats[:6])))
    history.flags.writeable = False
    result.update(history=history, component_positions=stats[6:].reshape(2, 3, 3).copy(),
                  scope='periodic vacuum only',
                  history_columns=('time_au', 'discrete_energy', 'Ex', 'Ey', 'Ez',
                                   'Hx_centered', 'Hy_centered', 'Hz_centered', 'divE', 'divH'))
    if dielectric:
        result['cfl_dt_au'] = result.pop('vacuum_cfl_dt_au')
        result['maximum_divergence_D'] = result.pop('maximum_divergence_E')
        result['scope'] = 'periodic nondispersive diagonal dielectric only'
        result['history_columns'] = result['history_columns'][:8] + ('divD', 'divH')
    if material_inputs is not None:
        result['initial_discrete_energy'] = result.pop('initial_energy')
        result['initial_field_energy'] = float(material_history[0, 0])
        result['cfl_dt_au'] = result.pop('vacuum_cfl_dt_au')
        result['maximum_divergence_D'] = result.pop('maximum_divergence_E')
        result['max_relative_energy_balance_error'] = result.pop('max_relative_energy_drift')
        result['max_absolute_energy_balance_error'] = result.pop('max_absolute_energy_drift')
        result['scope'] = 'periodic isotropic/diagonal LD only'
        result['history_columns'] = ('time_au', 'stored_discrete_energy') + result['history_columns'][2:8] + ('divD', 'divH')
        material_history.flags.writeable = False
        result['material_history'] = material_history
        result['material_history_columns'] = ('field_energy', 'material_energy', 'dissipated_heat',
                                              'material_work', 'energy_balance_error',
                                              'Px', 'Py', 'Pz', 'Jx', 'Jy', 'Jz')
        result['max_absolute_material_work_error'] = float(material_stats[0])
        result['max_relative_material_work_error'] = float(material_stats[1])
        result['material_work_error_normalization'] = 'initial physical field energy'
    if ld_tensor_inputs is not None:
        result['scope'] = 'periodic reciprocal tensor LD'
        result['tensor_factor_relative_error'] = float(tensor_stats[8])
    if tensor_inputs is not None:
        result['cfl_dt_au'] = result.pop('vacuum_cfl_dt_au')
        result['maximum_divergence_D'] = result.pop('maximum_divergence_E')
        result['scope'] = 'periodic positive nondispersive tensor only'
        result['history_columns'] = result['history_columns'][:8] + ('divD', 'divH')
    if tensor_inputs is not None or ld_tensor_inputs is not None:
        result.update(zip(('tensor_max_iterations', 'tensor_max_relative_residual',
                           'tensor_iteration_budget_hits', 'adjoint_work_absolute_error',
                           'adjoint_work_relative_error', 'gather_constant_error',
                           'return_constant_error', 'permittivity_lower_bound'), map(float, tensor_stats[:8])))
        result['tensor_max_iterations'] = int(result['tensor_max_iterations'])
        result['tensor_iteration_budget_hits'] = int(result['tensor_iteration_budget_hits'])
    if source:
        source_history.flags.writeable = False
        charge.flags.writeable = False
        result.update(source_history=source_history, source_charge_density=charge,
                      source_history_columns=('source_work', 'injected_energy', 'energy_balance_without_boundary_work',
                                              'total_source_charge', 'gauss_charge_error'),
                      injected_energy=float(source_history[-1, 1]),
                      source_sample_steps='sample[n] is J at optical step n+1/2; E[n] -> E[n+1]',
                      maximum_gauss_charge_error=float(source_history[-1, 4]))
        if not material_entry:
            result['scope'] = 'periodic vacuum with prescribed electric current'
            result.pop('max_relative_energy_drift')
            result.pop('max_absolute_energy_drift')
    if budget:
        balance_history.flags.writeable = False
        result.update(balance_history=balance_history,
                      balance_history_columns=('field_energy','material_energy','material_heat',
                                               'source_work','boundary_work','energy_balance_error','gauss_charge_error'),
                      max_absolute_energy_balance_error=float(balance_stats[0]),
                      max_relative_energy_balance_error=float(balance_stats[1]),
                      energy_balance_normalization='peak measured stored energy or absolute source/heat/boundary work',
                      boundary_work_definition='independent split-field electric and staggered magnetic loss work; not material heat')
        if material_inputs is not None:
            result['material_work_error_normalization'] = 'peak measured stored energy or absolute source/heat/boundary work'
    if boundary_inputs is not None:
        result.update(pml_thickness=thickness.tolist(), pml_order=order, pml_reflection=reflection,
                      pml_max_rate_dt=float(boundary_stats[0]), pml_source_profile_overlap=float(boundary_stats[1]),
                      boundary='PEC-terminated vacuum PML on selected axes; periodic on other axes')
        if boundary_stats[2] > 0:
            result['scope'] = result['scope'].replace('periodic ', '') + ' with vacuum PML'
            if tensor_inputs is not None or ld_tensor_inputs is not None:
                result['tensor_port_scope'] = 'interior nodes outside PML and PEC walls'
            result['maximum_interior_gauss_charge_error'] = result.pop('maximum_gauss_charge_error')
            result['source_history_columns'] = ('source_work', 'injected_energy', 'energy_balance_without_boundary_work',
                                                'total_source_charge', 'interior_gauss_charge_error')
            if boundary_stats[1] > 0:
                warnings.warn('source overlaps PML or its outer wall; physical source/work diagnostics there are not validated. '
                              'Place the source in the interior vacuum region.', RuntimeWarning, stacklevel=3)
        else:
            result['boundary'] = 'periodic (all PML thicknesses are zero)'
    if retain_fields:
        final.flags.writeable = False
        result['fields_split'] = final
    return result

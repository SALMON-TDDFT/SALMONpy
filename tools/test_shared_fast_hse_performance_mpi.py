"""Interleaved shared/registered HSE modes vs independent previous-runtime controls.

mpiexec -n 6 python tools/test_shared_fast_hse_performance_mpi.py BUILD BASELINE FIXTURE NEW_OUT
Use --symmetry for a reduced first model. --second-fixture/--second-symmetry
register a different model on the same attachment. Existing GS is linked, never
calculated/copied. No electronic disk checkpoint. Use OMP/BLAS=1 and MPI timeout.
"""
import argparse,ctypes as c,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mpi4py import MPI
from shared_hse_probe_checks import configure_group, verify_pseudos, load_verified, stage, attach, create_models, create_states, require, managed, run_rounds
from salmonpy.distributed import NativeParallelContext
from salmonpy.fast_hse_mpi import _configure,_history_info
from salmonpy.fast_hse import _input_text
from salmonpy._shared_hse import NativeFastHSEModel,_configure_handles
from salmonpy._hse_registry import NativeFastHSERegistry,_ModelLease,_ModelLibrary,_RegisteredModel
from salmonpy._hse_registry import _configure as configure_registry
p=argparse.ArgumentParser(description=__doc__)
for name in ('build','baseline','fixture','output'):p.add_argument(name)
p.add_argument('--symmetry',action='store_true');p.add_argument('--second-fixture');p.add_argument('--second-symmetry',action='store_true')
a=p.parse_args();world=MPI.COMM_WORLD
if world.size<3 or world.size%3:raise ValueError('three equally sized solver groups required')
n=world.size//3;g=world.rank//n;comm=world.Split(g,world.rank)
record, lib = load_verified(world, a.build if g == 0 else a.baseline, c.CDLL, _configure, group=g)
configure_group(world, lib, _configure_handles, g, a.symmetry, a.second_fixture is not None, a.second_symmetry)
register = g == 0 and a.second_fixture is not None
stage(world, 'registry protocol', lambda: configure_registry(lib) if register else None)
native = attach(world, comm, record, NativeParallelContext)
root=Path(a.output)/str(g);models=[];prepared=[];preparation_errors=[]
def model_for(tag,fixture,symmetry):
    work=root/tag
    packet = None
    if comm.rank == 0:
        try:
            fixture = Path(fixture).resolve()
            groups, propagator = _input_text((fixture/'inputfile').read_text(encoding='utf-8'))
            groups['parallel'] = groups.get('parallel', '') + f'\n nproc_k={n}, nproc_ob=1, nproc_rgrid=1,1,1\n'
            raw = ('\n'.join('&'+k+v+'/' for k,v in groups.items())+'\n').encode('utf-8')
            assets = {'inputfile': raw}
            for name in ('pseudo1_rps.dat', 'sym.dat'):
                if name != 'sym.dat' or symmetry or (fixture/name).exists():
                    assets[name] = (fixture/name).read_bytes()
            manifest = tuple((name, hashlib.sha256(data).hexdigest())
                             for name, data in assets.items())
            work.mkdir(parents=True, exist_ok=False)
            for name, data in assets.items():
                (work/name).write_bytes(data)
            (work/'data_for_restart').symlink_to(fixture/'data_for_restart', target_is_directory=True)
            packet = (propagator, manifest, None)
        except Exception as exc:
            packet = (None, None, f'{type(exc).__name__}: {exc}')
    propagator, manifest, error = comm.bcast(packet, root=0)
    if error is not None:
        preparation_errors.append(error)
        return None
    prepared.append((work, manifest))
    args=(work,.001,16,propagator,tag,manifest)
    if registry is None:
        model=NativeFastHSEModel(native,lib,*args,symmetry=symmetry,execution_mode='performance' if g==0 else 'checked')
    else:
        lease=_ModelLease(registry)
        model=_RegisteredModel(lease,_ModelLibrary(registry),*args,symmetry=symmetry,execution_mode='performance')
        lease.model=model;model._registry_id=len(models);registry._models.add(model)
    models.append(model)
    if registry is None:
        owners.clear()  # Standalone model now owns the native attachment.
    return model

def drive(i,k):
    symmetric=a.second_symmetry if k==2 and a.second_fixture else a.symmetry
    return (np.array([0.,0.,.001*np.sin(.17*i)]) if symmetric else np.array([.001*np.sin(.2*i),.0007*(np.cos(.13*i)-1),.0009*np.sin(.17*i)]))*(1. if k==1 else -.7)

def exercise():
    if g == 0:
        require(states[1].execution_mode == 'performance' and states[0].execution_mode == 'checked',
                "initial modes")
    for i in range(1, 17):
        for index, (state, (_, k, _)) in enumerate(zip(states, specs)):
            before = [(s.A.copy(), s.current.copy(), s.steps, s.energy) for s in states]
            field = drive(i, k)
            def advance():
                current = state.step(field)
                traces[index].append((current.copy(), state.energy))
            yield "step", advance
            def record():
                history = state._call(lambda: _history_info(state.lib))
                traces[index][-1] += (history.copy(),)
            yield "history", record
            for other, sibling in enumerate(states):
                if other != index:
                    a0, j0, steps, energy = before[other]
                    np.testing.assert_array_equal(sibling.A, a0)
                    np.testing.assert_array_equal(sibling.current, j0)
                    require(sibling.steps == steps and sibling.energy == energy, "sibling state")
            if i == 8:
                yield "save", lambda: transaction(state, 0)
                saved.append((state.energy, state.execution_mode))
    for index, (state, (_, k, _)) in enumerate(zip(states, specs)):
        yield "restore", lambda: transaction(state, 1)
        step = c.c_int()
        A, j = np.zeros(3), np.zeros(3)
        yield "state query", lambda: require(
            state._call(state.lib.sp_fast_hse_info, c.byref(step), A, j) == 0, "state query")
        state.steps, state.A, state.current, state.energy = step.value, A, j, saved[index][0]
        require(state.steps == 8 and state.execution_mode == saved[index][1], "restored step and mode")
        yield "resume", lambda: transaction(state, 3)
        for i in range(9, 17):
            current, energy, history = traces[index][i-1]
            field = drive(i, k)
            yield "replay", lambda: np.testing.assert_array_equal(state.step(field), current)
            require(state.energy == energy, "replay energy")
            yield "replay history", lambda: np.testing.assert_array_equal(
                state._call(lambda: _history_info(state.lib)), history)
        yield "release", lambda: transaction(state, 2)


def transaction(state, action):
    require(state._call(state.lib.sp_fast_hse_step_transaction, action) == 0, "transaction")


def reuse():
    if g != 0:
        return
    yield "generation reuse", lambda: fresh.append(
        models[0].new_state('generation-reuse', execution_mode='performance'))
    require(fresh[0].handle != old_token, "handle reuse")
    vector = np.ctypeslib.ndpointer(dtype=np.float64, shape=(3,), flags='C_CONTIGUOUS')
    fn = lib.sp_fast_hse_handle_step_performance
    fn.argtypes = [c.c_int64, vector, vector, vector, c.POINTER(c.c_double)]
    fn.restype = c.c_int
    yield "stale handle", lambda: require(
        models[0]._call(fn, old_token, np.zeros(3), np.zeros(3), np.zeros(3),
                        c.byref(c.c_double())) == 12, "stale handle")
    yield "fresh step", lambda: np.testing.assert_array_equal(fresh[0].step(drive(1,1)), traces[0][0][0])


owners = [native]
with managed(world, g, "attachment", owners), managed(world, g, "model", models):
    registry = stage(world, 'registry creation',
                     lambda: NativeFastHSERegistry(SimpleNamespace(), native, lib) if register else None)
    if registry is not None:
        owners[0] = registry
    first, second = create_models(world, g, model_for, (a.fixture, a.symmetry),
                                  (a.second_fixture, a.second_symmetry) if a.second_fixture else None)
    if g == 0:
        specs = [(first, 1, 'checked'), (first, 1, None), (second, 2, 'performance')]
        if a.second_fixture:
            specs.append((second, 2, 'checked'))
    else:
        specs = [(first, g, 'checked')]
    verify_pseudos(world, prepared, preparation_errors)
    states = create_states(world, g, specs)
    with managed(world, g, "state", states):
        traces = [[] for _ in states]
        saved = []
        old_token = states[0].handle
        run_rounds(world, g, exercise())
    fresh = []
    with managed(world, g, "fresh state", fresh):
        run_rounds(world, g, reuse())
rows=world.gather((g,comm.rank,[k for _,k,_ in specs],traces),root=0)
if world.rank==0:
    controls={k:row[3][index] for row in rows if row[0] in (1,2) for index,k in enumerate(row[2])}
    for group,rank,keys,streams in rows:
        for index,k in enumerate(keys):
            for step,(current,energy,history) in enumerate(streams[index]):
                expected=controls[k][step]
                np.testing.assert_array_equal(current,expected[0]);require(energy==expected[1], "control energy")
                np.testing.assert_array_equal(history,expected[2])
    arrays={}
    for k,stream in controls.items():
        arrays[f'current{k}']=np.array([x[0] for x in stream]);arrays[f'energy{k}']=np.array([x[1] for x in stream]);arrays[f'history{k}']=np.array([x[2] for x in stream])
    np.savez(Path(a.output)/'traces.npz',**arrays)
    report={'ranks_per_group':n,'registered':bool(a.second_fixture),'symmetry':a.symmetry,'second_symmetry':a.second_symmetry,'steps':16,
        'interleaved_modes_vs_independent_previous_array_equal':True,'siblings_unchanged':True,
        'explicit_memory_restore_array_equal':True,'mode_preserved':True,'stale_generation_rejected':True,
        'GS':'existing read links only; no new GS/copies/electronic disk saves'}
    (Path(a.output)/'summary.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8');print(json.dumps(report))

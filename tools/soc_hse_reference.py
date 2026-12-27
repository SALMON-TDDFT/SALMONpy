"""Reference for check_soc_hse_init_mpi.py --verify-ace. Unit volume per grid point."""
import ctypes as ct
import hashlib
import json

import numpy as np


def direct(k, mesh, waves, spins, occupations=None):
    # Plane waves select exactly one G per source/target pair. No production FFT,
    # phase arrays, exchange cache, eigenvectors or ACE factors enter this sum.
    q = (mesh[k] - mesh[:, None, None, :] +
         waves[None, :, None, :] - waves[None, None, :, :]) * (2*np.pi/8)
    assert np.max(np.abs(q)) < np.pi
    q2 = np.sum(q*q, axis=-1)
    kernel = np.full_like(q2, np.pi/.11**2)
    np.divide(-4*np.pi*np.expm1(-q2/(4*.11**2)), q2, out=kernel, where=q2 != 0)
    kernel /= 512*18
    if occupations is not None:
        # Weight each source projector once, independently of the ACE packing.
        kernel *= occupations[:,None,:]
    blocks = -np.einsum('dij,djs,djt->ist', kernel, spins, spins.conj())
    overlaps = np.einsum('djs,is->dij', spins.conj(), spins[k])
    targets = 1. if occupations is None else occupations[k][None,:,None]
    energy = -.5*.25*np.sum(targets*kernel*abs(overlaps)**2)/18
    return blocks, energy


def verify(state, comm, *, report=True, occupations=None):
    get = state.lib.sp_fast_hse_soc_columns_v1
    get.argtypes = [ct.c_int]*3 + [ct.c_void_p]*6
    get.restype = ct.c_int
    span = np.zeros(2, dtype=np.int32)
    kv = np.empty((2,3))
    energy = np.empty(1)
    source, factors, action = [np.empty((2,18,1024), complex) for _ in range(3)]
    args = [a.ctypes.data for a in (span,kv,energy,source,factors,action)]
    assert get(1024,18,2,*args)==0
    first, count = map(int,span)
    ownership = comm.allgather((first,count))
    assert sorted(n for _,n in ownership)==[1]*14+[2]*2
    assert sorted(k for i,n in ownership for k in range(i,i+n))==list(range(1,19))
    mesh = (np.indices((2,3,3)).reshape(3,-1).T[:,::-1]+.5)/[3,3,2]-.5
    waves = np.array([(b%3-1, b//3%3-1, b//9) for b in range(18)])
    waves[1] = waves[0]
    xyz = np.indices((8,8,8)).reshape(3,-1)[::-1]
    basis = np.exp((2j*np.pi/8)*(waves@xyz)).T/np.sqrt(512.)
    spins = np.ones((18,18,2), complex)/np.sqrt(2.)
    spins[:,:,1] *= np.exp(1j*np.add.outer(np.arange(18),np.arange(18)))
    spins[:,1,1] = -spins[:,0,1]
    errors = {}
    absolute = {}
    scales = {}
    fingerprints = {}
    def compare(name, observed, expected):
        scale = np.max(abs(expected))
        assert scale > 1.e-9, (name,scale)
        delta = float(np.max(abs(observed-expected)))
        rel = delta/float(scale)
        absolute[name] = max(absolute.get(name,0.),delta)
        scales[name] = min(scales.get(name,np.inf),float(scale))
        assert rel < 1.e-10, (name, rel)
        errors[name] = max(errors.get(name,0.),rel)

    ref_energy = 0.
    for j in range(count):
        k = first-1+j
        np.testing.assert_allclose(kv[j], mesh[k]*(2*np.pi/8), atol=1.e-14, rtol=0.)
        u,b,y = source[j].T, factors[j].T, action[j].T
        blocks, term = direct(k,mesh,waves,spins,occupations)
        ref_energy += term
        ref_u = np.vstack([basis*spins[k,:,s] for s in range(2)])
        compare('source',u,ref_u)
        out = np.einsum('ist,it->is',blocks,spins[k])
        w = np.vstack([basis*out[:,s] for s in range(2)])
        compare('action',y,w)
        compare('factor_action',-b@(b.conj().T@ref_u),w)
        # Cholesky gives a different factor gauge. Compare the entire operator.
        metric = -ref_u.conj().T@w
        chol = np.linalg.cholesky(metric)
        ref_b = np.linalg.solve(chol,w.conj().T).conj().T
        compare('factor_operator',b@b.conj().T,ref_b@ref_b.conj().T)
        # Columns 0 and 1 span both pure spins for the same spatial frequency.
        for t in range(2):
            target = np.zeros(1024, complex)
            target[512*t:512*(t+1)] = basis[:,0]
            result = y[:,:2]@(ref_u[:,:2].conj().T@target)
            for s in range(2):
                compare('spin_%d_from_%d'%(s,t),result[512*s:512*(s+1)],basis[:,0]*blocks[0,s,t])
        fingerprints[k] = [hashlib.sha256(a.tobytes()).hexdigest() for a in (u,b,y)]
    ref_energy = comm.allreduce(ref_energy)
    compare('energy',energy[0],ref_energy)
    assert len(set(comm.allgather(energy.tobytes())))==1
    reports = comm.gather((errors,fingerprints,absolute,scales))
    if report and not comm.rank:
        print('SOC_REPORT',json.dumps(dict(
            maximum={key:max(r[0][key] for r in reports) for key in errors},
            absolute={key:max(r[2][key] for r in reports) for key in errors},
            min_scale={key:min(r[3][key] for r in reports) for key in errors},
            energy=float(energy[0]),reference=float(ref_energy),ownership=ownership,
            hashes={k:v for _,items,_,_ in reports for k,v in items.items()}),sort_keys=True),flush=True)
    return first,count,action,spins,fingerprints


def control_reference(spins, first, count, occupations=None, energies=None):
    """Independent Fourier-space projection for each of the two ACE endpoints."""
    mesh = (np.indices((2,3,3)).reshape(3,-1).T[:,::-1]+.5)/[3,3,2]-.5
    waves = np.array([(b%3-1, b//3%3-1, b//9) for b in range(18)])
    waves[1] = waves[0]
    xyz = np.indices((8,8,8)).reshape(3,-1)[::-1]
    basis = np.exp((2j*np.pi/8)*(waves@xyz)).T/np.sqrt(512.)
    same = np.all(waves[:,None,:] == waves[None,:,:], axis=-1)

    def endpoint(k, src):
        blocks, _ = direct(k, mesh, waves, src, occupations)
        w = np.einsum('ist,it->is', blocks, src[k])
        metric = -(src[k].conj() @ w.T)*same
        def apply(x):
            return -.25*np.linalg.solve(metric, (w.conj() @ x.T)*same).T @ w
        return apply

    def polynomial(x, op):
        y = x.copy()
        terms = []
        for c in (.125,.03125,.0078125,.00390625):
            x = op(x)
            terms.append(x)
            y += c*x
        return y, terms

    initial = [endpoint(k, spins) for k in range(18)]
    predictions = [polynomial(x, op) for x,op in zip(spins, initial)]
    trial = np.array([p for p,_ in predictions])
    if energies is not None:
        for src in (spins,trial):
            energies.append(sum(direct(k,mesh,waves,src,occupations)[1] for k in range(18)))
    for j in range(count):
        k = first-1+j
        new = endpoint(k, trial)
        corrected, terms = polynomial(spins[k], lambda x: .5*(initial[k](x)+new(x)))
        pred, earlier = predictions[k]
        for i,x in enumerate(earlier+terms+[pred,corrected]):
            yield i,j,np.vstack([basis*x[:,s] for s in range(2)]).T


def verify_taylor(state, comm, mode, fatal=False):
    """Check direct ACE feedback and the separate scalar polynomial probe."""
    fn = state.lib.sp_soc_stage_test_v2
    fn.argtypes = [ct.c_int] + [ct.c_void_p]*4
    trace = np.empty((10,2,18,1024), complex)
    fn.restype = ct.c_int
    actions = np.empty((4,2,18,1024), complex)
    density = np.empty((4,2,2,512), complex)
    obs = np.empty((4,6))
    before = verify(state,comm)
    first,count,y,spins,digests = before
    code = fn(-1 if fatal else int(mode=='checked'),actions.ctypes.data,density.ctypes.data,obs.ctypes.data,trace.ctypes.data)
    assert code == 0 and not fatal
    assert all(np.isfinite(a).all() for a in (actions,density,obs))
    assert state.steps==0
    # Grid spacing is one. All Fourier modes have uniform modulus.
    matrix = np.einsum('kbs,kbt->st',spins,spins.conj())/(18*512)
    m = 512*np.array([matrix[0,1].real,matrix[0,1].imag,
                      (matrix[0,0].real-matrix[1,1].real)/2])
    current = state.initial_current
    assert np.linalg.norm(m)>1.e-6 and np.linalg.norm(current)>1.e-6
    errors = {}
    assert np.isfinite(trace).all()
    for i,j,expected in control_reference(spins, first, count):
        key = 'control_'+str(i)
        delta = np.max(abs(trace[i,j]-expected))/np.max(abs(expected))
        assert np.isfinite(delta), (i,j,delta)
        errors[key] = max(errors.get(key,0.),float(delta))
    for i,scale in enumerate((1.,.875**2,1.5**2,1.)):
        # Compare the initial and averaged operators on the SAME initial orbitals.
        expected = .25*(1.,.5*(1+.875**2),.875**2,1.)[i]*y[:count]
        errors['action_'+str(i)] = float(np.max(abs(actions[i,:count]-expected))/np.max(abs(expected)))
        errors['density_'+str(i)] = float(np.max(abs(density[i]-scale*matrix.T[:,:,None])))
        errors['magnetization_'+str(i)] = float(np.max(abs(obs[i,3:]-scale*m)))
        errors['current_'+str(i)] = float(np.max(abs(obs[i,:3]-scale*current)))
    assert max(errors.values())<1e-11, errors
    for array in (actions,density,obs):
        assert array[0].tobytes()==array[3].tobytes()
    after = verify(state,comm,report=False)
    assert after[:2]==before[:2] and after[-1]==digests
    hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in (actions,density,obs,trace)]
    results = comm.gather((errors,hashes))
    if not comm.rank:
        assert len({tuple(row[1][1:3]) for row in results})==1
        print('TAYLOR_REPORT',json.dumps(dict(
            maximum={k:max(r[0][k] for r in results) for k in errors},
            hashes=[r[1] for r in results], observations=obs.tolist())),flush=True)


def verify_thermal_taylor(state, comm, mode, occupations, fatal=False):
    # Only the staged library exports this fixed-size synthetic test interface.
    fn = state.lib.sp_soc_thermal_test
    fn.argtypes = [ct.c_int] + [ct.c_void_p]*3
    fn.restype = ct.c_int
    f = np.ascontiguousarray(occupations,dtype=np.float64)
    assert f.shape==(18,18)
    first,count,_,spins,initial = verify(state,comm,occupations=f)
    trace = np.full((10,2,18,1024),np.nan,complex)
    energies = np.full(3,np.nan)
    rc = fn(-1 if fatal else int(mode=='checked'),f.ctypes.data,trace.ctypes.data,energies.ctypes.data)
    assert rc==0 and not fatal and state.steps==0
    assert np.isfinite(trace).all() and np.isfinite(energies).all()
    assert len(set(comm.allgather(energies.tobytes())))==1
    reference = []
    errors = np.zeros(10)
    for i,j,expected in control_reference(spins,first,count,f,reference):
        relative = np.max(abs(trace[i,j]-expected))/np.max(abs(expected))
        assert np.isfinite(relative) and relative<1e-11,(i,j,relative)
        errors[i] = max(errors[i],relative)
    assert abs(reference[0]-reference[1])>1e-6
    assert energies[0]==energies[2]
    np.testing.assert_allclose(energies[:2],reference,atol=0,rtol=1e-11)
    after = verify(state,comm,report=False,occupations=f)
    assert after[:2]==(first,count) and after[-1]==initial
    hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in (trace,energies,f)]
    reports = comm.gather((errors,hashes))
    if not comm.rank:
        print('THERMAL_REPORT',json.dumps(dict(
            relative=np.max([r[0] for r in reports],axis=0).tolist(),
            energies=energies.tolist(),reference=reference,
            hashes=[r[1] for r in reports])),flush=True)

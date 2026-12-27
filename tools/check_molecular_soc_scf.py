"""One-rank synthetic molecular SOC SCF. No external potential or saved GS."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from mpi4py import MPI
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salmonpy.dft import DFT, Pseudopotential, SCFSettings
from salmonpy.native_gs import NativeGSBackend
from salmonpy.errors import SCFReviewRequired

def pseudo(soc=True):
    r = np.arange(401)*.025
    def block(name, a, attr=''):
        return f'<{name} size="{len(a)}" {attr}>\n' + '\n'.join(map(str,a)) + f'\n</{name}>\n'
    data = """<UPF version="2.0.1">
<PP_HEADER pseudo_type="NC" is_paw="F" is_ultrasoft="F" relativistic="full" has_so="T"
 z_valence="2" mesh_size="401" number_of_proj="3" functional="PBE"/>
<PP_MESH>
"""
    data += block('PP_R',r)+block('PP_RAB',np.full_like(r,.025))+'</PP_MESH>\n'
    data += block('PP_LOCAL',-4/np.sqrt(r*r+.8))+'<PP_NONLOCAL>\n'
    for j,l in enumerate([0,1,1],1):
        data += block(f'PP_BETA.{j}',r**(l+1)*np.exp(-2*r*r),f'angular_momentum="{l}"')
    data += block('PP_DIJ',np.diag([.5,.6,.4]).ravel(),'columns="1"')+'</PP_NONLOCAL>\n'
    data += block('PP_RHOATOM',8/np.sqrt(np.pi)*r*r*np.exp(-r*r))
    data += '<PP_SPIN_ORB>\n<PP_RELBETA.1/>\n<PP_RELBETA.2/>\n<PP_RELBETA.3/>\n</PP_SPIN_ORB>\n</UPF>\n'
    if not soc:
        data = data.replace('relativistic="full" has_so="T"', 'relativistic="scalar" has_so="F"')
        data = data.replace('number_of_proj="3"', 'number_of_proj="2"')
        data = data[:data.index('<PP_BETA.3')] + block(
            'PP_DIJ', np.diag([.5,.6]).ravel(), 'columns="1"') + data[data.index('</PP_NONLOCAL>'):]
        data = data[:data.index('<PP_SPIN_ORB>')] + '</UPF>\n'
    return Pseudopotential(2,1,'.upf',data.encode())

def verify(trace, count, fraction, cam=None):
    f = trace.open('rb')
    def read(shape, dtype='c16'):
        a = np.fromfile(f, dtype, int(np.prod(shape))).reshape(shape, order='F')
        assert np.isfinite(a).all()
        return a
    dv = read(1,'f8')[0]
    kernel = read((24,)*3,'f8')
    if cam is not None:
        from scipy.special import erf
        coords = np.fft.fftfreq(24)*24*dv**(1/3)
        r = np.sqrt(sum(x*x for x in np.meshgrid(coords,coords,coords,indexing='ij')))
        if len(cam)==3:
            lr = np.full_like(r,cam[2])
            np.divide(-np.expm1(-cam[2]*r),r,out=lr,where=r!=0)
        else:
            lr = np.full_like(r,2*.33/np.sqrt(np.pi))
            np.divide(erf(.33*r),r,out=lr,where=r!=0)
        kernel = cam[0]*kernel + (cam[1]-cam[0])*dv*np.fft.fftn(lr).real
        fraction = 1.
    errors = []
    switched = False
    for step in range(1, count+1):
        it, pre = read(2,'i4')
        assert not (pre and switched)
        switched |= not pre
        alpha = read(1,'f8')[0]
        assert it == step and pre in (0,1)
        old, new = [read((1728,2,4)) for _ in range(2)]
        before, after = [read((1728,2,2)) for _ in range(2)]
        raw = np.einsum('ria,rja->rij',new[:,:,:2],new[:,:,:2].conj())
        mixed = raw if it == 1 else (1-alpha)*before+alpha*raw
        e = np.max(abs(mixed-after))
        delta = np.max(abs(new-old))
        charge = np.trace(after,axis1=1,axis2=2).real.sum()*dv
        res = abs(after-before).sum()*dv/alpha/charge
        ace = energy = cache = 0.
        if not pre:
            src, fac = [read((3456,4)) for _ in range(2)]
            ex = read(1,'f8')[0]
            u = new.reshape((3456,4),order='F')
            cache = np.max(abs(src-u))
            applied = -dv*fac@(fac.conj().T@u)
            direct = np.zeros_like(new)
            for j in range(2):
                pair = np.einsum('ri,rik->rk',new[:,:,j].conj(),new)
                pair = pair.reshape((12,12,12,4),order='F')
                fft = np.fft.fftn(pair,s=(24,)*3,axes=(0,1,2))
                v = np.fft.ifftn(fft*kernel[...,None],axes=(0,1,2))[:12,:12,:12]
                direct -= fraction*new[:,:,j,None]*v.reshape((1728,1,4),order='F')
            ace = np.max(abs(direct.reshape(u.shape,order='F')-applied))
            energy = abs(.5*dv*np.vdot(new[:,:,:2],direct[:,:,:2]).real-ex)
        errors.append([e,delta,charge,res,cache,ace,energy])
    if cam is not None:
        raw = np.fromfile('action.trace','c16').reshape(new.shape,order='F')
        error = np.max(abs(raw-direct))
        print('Final exchange action error',error,flush=True)
        assert error<2e-12
    assert not f.read(1)
    f.close()
    a = np.array(errors)
    assert switched and np.isfinite(a).all()
    assert a[:,0].max()<1e-12 and a[:,1].max()>1e-4
    assert abs(a[:,2]-2).max()<1e-11 and a[:,4].max()==0
    assert a[:,5:].max()<2e-12
    return a

def compare_halos(root):
    """Compare four sibling runs made with the --halo probe, named 0 through 3."""
    results = []
    for mode in range(4):
        folder = root/str(mode)
        with (folder/'initial.bin').open('rb') as stream:
            bounds = np.fromfile(stream, 'i4', 20)
            lo, hi = bounds[:3], bounds[3:6]
            start, end = bounds[6:13], bounds[13:20]
            initial = np.fromfile(stream, 'c16').reshape(tuple(end-start+1), order='F')
        if mode == 0:
            original = initial
            layout = bounds
            indices = np.indices(initial.shape[:3]) + start[:3,None,None,None]
            outside = ((indices < lo[:,None,None,None]) | (indices > hi[:,None,None,None])).sum(axis=0)
            assert np.isfinite(original).all()
            assert np.any(original[outside==1]) and np.any(original[outside>=2])
        np.testing.assert_array_equal(bounds, layout)
        expected = original.copy()
        mask = (outside==1) & bool(mode & 1) | (outside>=2) & bool(mode & 2)
        expected[mask] = 0
        assert expected.tobytes()==initial.tobytes(), 'initial spinors differ outside requested intervention'
        final = np.load(folder/'orbitals.npy')
        assert final.shape==initial.shape and np.isfinite(final).all()
        assert np.array_equal(initial[outside>0],final[outside>0])
        log = (root/f'{mode}.log').read_text(encoding='utf-8')
        assert 'PASS random' in log
        residuals = [float(line.split()[-1]) for line in log.splitlines()
                     if 'SOC full-spin-density residual:' in line]
        assert residuals and np.isfinite(residuals).all()
        converged = 'converged=True' in log
        assert converged == bool(mode & 1)
        results.append(residuals)
        print(mode, len(residuals), residuals[0], residuals[-1], converged)
        if mode>=2:
            assert residuals==results[mode-2]
            for q in ('density','occupations','eigenvalues','orbitals'):
                a = np.load(root/str(mode-2)/(q+'.npy'))
                b = np.load(folder/(q+'.npy'))
                if q=='orbitals':
                    a,b = a[outside==0],b[outside==0]
                assert a.tobytes()==b.tobytes(), q
    print('PASS identical initial interior and paired SCF histories and interior results')


def main():
    build, case = sys.argv[1:3]
    soc = case not in ('scalar-random','scalar-baseline')
    if not soc:
        case = case.removeprefix('scalar-')
    halo = sys.argv[3:]
    xc = 'pbe0' if halo[-1:] == ['--pbe0'] else 'b3lyp'
    if xc == 'pbe0':
        halo = halo[:-1]
    if halo[-1:] == ['--lc']:
        xc = 'hyb_gga_xc_lc_blyp'
        halo = halo[:-1]
    if halo[-1:] == ['--cam']:
        xc = 'hyb_gga_xc_cam_b3lyp'
        halo = halo[:-1]
    if halo[-1:] in (['--camy'],['--lcy']):
        xc = 'hyb_gga_xc_camy_b3lyp' if halo[-1]=='--camy' else 'hyb_gga_xc_lcy_pbe'
        halo = halo[:-1]
    if halo[-1:] in (['--vv10'], ['--wb97x-v']):
        xc = 'hyb_gga_xc_lc_vv10' if halo[-1] == '--vv10' else 'hyb_gga_xc_wb97x_v'
        halo = halo[:-1]
    if halo[-1:] == ['--bhandhlyp']:
        xc = 'hyb_gga_xc_bhandhlyp'
        halo = halo[:-1]
    if halo and (not soc or case!='random' or halo not in (['0'],['1'],['2'],['3'])):
        raise ValueError('random probe modes: 0 unchanged, 1 zero faces, 2 zero edges/corners, 3 zero all')

    if MPI.COMM_WORLD.size != 1 or case not in ('baseline','limit','trace','invalid','random'):
        raise ValueError('one rank and a known case required')
    if any(Path.cwd().iterdir()):
        raise ValueError('run in a fresh empty directory with logs outside')
    if halo:
        Path('halo.mode').write_text(halo[0]+'\n',encoding='ascii')
    if case=='invalid':
        Path('inject.invalid').touch()
    model=DFT.molecule([2],[[0,0,0]],[10]*3,[pseudo(soc)],electrons=2,states=4,grid=[12]*3,spin_orbit=soc,xc=xc)
    backend=NativeGSBackend(build,Path.cwd())
    context=SimpleNamespace(solver_comm=MPI.COMM_WORLD,closed=False,_dependents=0,
                            group=SimpleNamespace(role="material"))
    limit = {'limit':55 if xc=='pbe0' else 45,'random':250}.get(case,100)
    scf=SCFSettings(max_iterations=limit,tolerance=1e-6,mixing_method=None if soc else 'simple',
                    initial_wavefunction='random' if case=='random' else 'gauss',random_seed=42)
    with backend.open(context) as session:
        try:
            state=session.run(model,scf=scf,save_restart=False)
        except SCFReviewRequired as exc:
            state=exc.result
        with state:
            if case=='invalid':
                raise AssertionError('invalid occupation returned a state')
            info=state.info
            assert np.isfinite([info.energy_hartree,info.residual]).all()
            assert info.converged == (info.residual < info.tolerance)
            if not info.converged:
                assert info.iterations==limit
            if not halo:
                assert info.converged == (case!='limit')
            print('STATUS',info,flush=True)
            for q in ('orbitals','occupations','density','eigenvalues'):
                x=state.array(q).values
                if q=='density':
                    assert abs(x.sum()*(10/12)**3-2)<1e-11
                if q=='orbitals':
                    if not halo:
                        exterior=x.copy()
                        exterior[4:16,4:16,4:16]=0
                        assert not np.any(exterior)
                    u=x[4:16,4:16,4:16,:,:,0,0].reshape(-1,4)
                    np.testing.assert_allclose((u.conj().T@u)*(10/12)**3,np.eye(4),atol=1e-10,rtol=0)
                if case=='trace':
                    baseline=np.load('../baseline/'+q+'.npy')
                    assert baseline.shape==x.shape and baseline.dtype==x.dtype and baseline.tobytes()==x.tobytes()
                np.save(q,x)
            if case=='trace':
                cam = {'hyb_gga_xc_cam_b3lyp':(.19,.65),'hyb_gga_xc_lc_blyp':(0.,1.),
                       'hyb_gga_xc_camy_b3lyp':(.19,.65,.34),'hyb_gga_xc_lcy_pbe':(0.,1.,.75)}.get(xc)
                fraction = {'b3lyp':.2, 'pbe0':.25, 'hyb_gga_xc_bhandhlyp':.5}.get(xc)
                errors=verify(Path('spin.trace'),info.iterations,fraction,cam)
                np.testing.assert_allclose(errors[-1,3],info.residual,rtol=1e-10,atol=1e-13)
                print('MAX DM, orbital change, charge, residual, cache, ACE, energy',errors.max(0))
                np.savetxt('errors.txt',errors)
    assert state.closed and session.closed and not context._dependents
    print('PASS',case,flush=True)

if __name__=='__main__':
    if sys.argv[1:2] == ['--compare-halos']:
        compare_halos(Path(sys.argv[2]))
    else:
        main()

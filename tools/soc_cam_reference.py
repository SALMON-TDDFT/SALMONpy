"""Independent k-pair FFT reference for the synthetic periodic hybrid probe."""
from pathlib import Path
import numpy as np


def verify(folder, length, xc='hyb_gga_xc_cam_b3lyp', *, cell=None):
    weights = {'hyb_gga_xc_cam_b3lyp':(.19,.65),'hyb_gga_xc_lc_blyp':(0.,1.)}
    yukawa = {'hyb_gga_xc_camy_b3lyp':(.34,.19,.65),'hyb_gga_xc_lcy_pbe':(.75,0.,1.),
              'hyb_gga_xc_camy_blyp':(.44,.2,1.),'hyb_gga_xc_lcy_blyp':(.75,0.,1.)}
    scale = 1. if xc in weights or xc in yukawa else {
        'pbe0':.25,'hyb_gga_xc_pbeh':.25,'hyb_gga_xc_pbe38':.375,'hyb_gga_xc_bhandhlyp':.5}[xc]
    n, nk = 8, 24
    cell = np.eye(3)*length if cell is None else np.asarray(cell)
    dv = np.linalg.det(cell)/n**3
    reciprocal = 2*np.pi*np.linalg.inv(cell).T
    mesh = np.array([4,3,2])
    radius = np.min(np.pi*mesh/np.linalg.norm(reciprocal,axis=1))
    data = np.empty((3,nk,2,2,n,n,n), complex)
    seen = set()
    for rank in range(16):
        with (Path(folder)/f'cam.trace.{rank}').open('rb') as f:
            first, count = map(int,np.fromfile(f,'i4',2))
            indices = range(first-1,first-1+count)
            assert not seen.intersection(indices) and count in (1,2)
            seen.update(indices)
            k = np.fromfile(f,'f8',3*nk).reshape(nk,3)
            data[:,indices] = np.fromfile(f,'c16',3*count*2048).reshape(3,count,2,2,n,n,n)
            energy = np.fromfile(f,'f8',1)[0]
            assert not f.read(1)
            if rank == 0:
                vectors,expected_energy = k,energy
            assert np.array_equal(k,vectors) and energy == expected_energy
    assert seen == set(range(nk))
    u,w,factors = data
    g = np.array(np.meshgrid(*([np.fft.fftfreq(n)*n]*3),indexing='ij'))[::-1]
    direct = np.zeros_like(w)
    scaled = (vectors-vectors[0])@cell.T/(2*np.pi)*mesh
    indices = np.rint(scaled).astype(int)
    assert np.max(abs(indices-scaled)) < 1e-11
    assert len(np.unique(indices%mesh,axis=0)) == nk
    m = mesh[:,None,None,None]
    size = n*m

    def spectrum(index):
        freq = ((index+size//2)%size-size//2)/m
        q2 = np.sum(np.einsum('ij,i...->j...',reciprocal,freq)**2,axis=0)
        full = np.full_like(q2,2*np.pi*radius**2)
        np.divide(4*np.pi*(1-np.cos(radius*np.sqrt(q2))),q2,out=full,where=q2>1e-22)
        if xc in yukawa:
            omega,sr,lr = yukawa[xc]
            return (sr*4*np.pi+lr*full*omega**2)/(omega**2+q2)
        if xc not in weights:
            return full
        sr,lr = weights[xc]
        damping = np.exp(-q2/(4*.33**2))
        short = np.full_like(q2,np.pi/.33**2)
        np.divide(4*np.pi*(1-damping),q2,out=short,where=q2>1e-22)
        return sr*short+lr*full*damping

    for i in range(nk):
        for j in range(nk):
            # A real spatial kernel averages opposite modes even on Nyquist planes.
            index = g*m+(indices[i]-indices[j])[:,None,None,None]
            kernel = .5*(spectrum(index)+spectrum(-index))
            pairs = np.einsum('as...,bs...->ab...',u[i],u[j].conj())
            axes=(-3,-2,-1)
            v=np.fft.ifftn(np.fft.fftn(pairs,axes=axes)*kernel,axes=axes)
            direct[i] -= np.einsum('ab...,bs...->as...',v,u[j])/nk
    a=factors.reshape(nk,2,-1)
    ace=-dv*((u.reshape(nk,2,-1)@a.conj().transpose(0,2,1))@a)
    errors = [np.max(abs(w-direct)),abs(.5*scale*dv*np.vdot(u,direct).real/nk-energy),
              np.max(abs(ace.reshape(u.shape)-direct))]
    print('exchange, energy, ACE errors',errors,flush=True)
    assert np.isfinite(errors).all() and max(errors)<2e-12
    return errors


if __name__ == '__main__':
    import sys
    verify(sys.argv[1],float(sys.argv[2]),*sys.argv[3:])

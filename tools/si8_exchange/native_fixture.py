"""Prepare independent synthetic Si8 fixtures for native_compare.f90."""
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parents[2]
cell = 10.26


def synthetic(i, grid, point, polar, occupied):
    # Four bonds per fcc site, with their centers at one eighth of <111>.
    fcc = np.array([[0,0,0], [0,1,1], [1,0,1], [1,1,0]])/2
    bonds = np.array([[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]])/8
    centers = ((fcc[:, None] + bonds) % 1).reshape(-1, 3)
    if occupied == 8:
        centers = np.vstack((fcc, fcc+.25))
    elif occupied not in (16,32,64):
        raise ValueError('Unsupported occupied subspace')
    d = np.indices((grid,)*3).reshape(3,-1).T[:,None]/grid - centers
    d -= np.rint(d)
    # The support radius is below half the box, so only the nearest image contributes.
    d2 = (d*d).sum(-1)
    # Centers are multiples of 1/8. Compare with radius 9/20 exactly,
    # including when an entire shell lies on the cutoff (grid=20).
    tick = np.rint(d*(8*grid)).astype(np.int64)
    mask = 400*(tick*tick).sum(-1) < (9*8*grid)**2
    if np.ptp(mask.sum(axis=0)) != 0:
        raise ValueError('Symmetry-related centers have unequal support')
    u = np.zeros((grid**3,len(centers)), complex)
    x = d[mask]
    u[mask] = np.exp(-75*d2[mask] - 2j*np.pi*(x@point))
    if polar:
        u[mask] *= 1 + (.7+.3j)*x[:,0]
    # Complete site orbits and complete angular shells preserve the projector.
    if occupied == 32:
        u = np.hstack((u, u*(75*d2)))
    elif occupied == 64:
        u = np.hstack([u] + [u*(10*d[:,:,axis]) for axis in range(3)])
    rng = np.random.default_rng(1200+i)
    z = rng.normal(size=(2,occupied,occupied))
    basis, triangular = np.linalg.qr(u)
    if np.linalg.cond(triangular)>1e6:
        raise ValueError('Ill-conditioned synthetic subspace')
    return basis @ np.linalg.qr(z[0]+1j*z[1])[0]


def representatives(maps):
    # map each point to its representative index and a generator from that rep
    roots = maps.min(axis=0)
    reps, slots = np.unique(roots, return_inverse=True)
    ops = (maps[:, roots] == np.arange(len(roots))).argmax(axis=0)
    assert np.array_equal(maps[ops, roots], np.arange(len(roots)))
    return reps, slots, ops


def prepare(out, n, m, polar, nb=16, *, diagonal=False):
    sym = np.loadtxt(root/'salmonpy/symmetry_data/diamond.dat').reshape(-1,3,4)
    if polar:
        sym = sym[(sym[:,:,2] == [0,0,1]).all(1)]
    if diagonal:
        sym = sym[abs(sym[:,0,0]) == 1]
    mesh = np.indices((m,)*3).reshape(3,-1).T
    k = (mesh-(m-1)/2)/m
    images = (sym[:,:,:3].astype(int)@(2*mesh-m+1).T + m-1)//2
    stars = np.unique(np.einsum('a,gai->gi',[m*m,m,1],images),axis=0)
    reps, slots, _ = representatives(stars)
    keys = np.full((m**3,m**3),m**6)
    for s in stars:
        np.minimum(keys,s[:,None]*m**3+s[None,:],out=keys)
    jobs = len(np.unique(np.minimum(keys, keys.T)))
    nr = len(reps)
    counts = np.bincount(slots)
    out.mkdir()
    (out/'bands.txt').write_text(f'{nb}\n',encoding='ascii')
    np.savetxt(out/'diamond.dat',sym.reshape(-1,4),fmt='%.17g')
    (out/'case.txt').write_text(f'{n} {m} {nr} {len(sym)} {jobs}\n',encoding='ascii')
    with (out/'in.bin').open('xb') as f:
        for r,i in enumerate(reps):
            np.array([*k[i],counts[r]/m**3],dtype='=f8').tofile(f)
            u = synthetic(i, grid=n, point=k[i,::-1], polar=polar, occupied=nb)
            (u.T/(cell/n)**1.5).astype('=c16').tofile(f)


if __name__ == '__main__':
    base = Path(sys.argv[1])
    for name in ('cubic', 'polar', 'broken'):
        prepare(base/name, 12, 4, name == 'polar')
    (base/'broken'/'broken').touch()

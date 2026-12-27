"""Validate little-group closure at the 20^3 synthetic cutoff regression."""
from pathlib import Path
from tempfile import TemporaryDirectory
from native_fixture import prepare
import numpy as np


def defect(folder):
    n, m, reps, order, jobs = map(int,(folder/'case.txt').read_text(encoding='ascii').split())
    if (n,m,order)!=(20,4,192):
        raise ValueError('Expected the cubic 20-4 case')
    sym = np.loadtxt(folder/'diamond.dat').reshape(-1,3,4)
    k = np.fromfile(folder/'in.bin',dtype='=f8',count=3)
    u = np.fromfile(folder/'in.bin',dtype='=c16',offset=32,count=n**3*8).reshape(8,-1).T
    # Convert the physical normalization back to Euclidean orthonormal columns.
    q = np.linalg.qr(u)[0]
    xyz = np.indices((n,)*3).reshape(3,-1)[::-1]
    errors = []
    for op in sym:
        if not np.allclose(op[:,:3]@k,k,rtol=0,atol=1e-14):
            continue
        image = np.rint(op[:,:3]@xyz+n*op[:,3,None]).astype(int)%n
        v = q[np.ravel_multi_index(tuple(image[::-1]),(n,)*3)]
        errors.append(np.max(np.abs(v-q@(q.conj().T@v))))
    if len(errors)!=24:
        raise ValueError('Incomplete little group')
    return float(max(errors))


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/'cubic'
        prepare(folder, 20, 4, False, nb=8)
        val = defect(folder)
    print('maximum closure defect:',val)
    if not val<1e-11:
        raise SystemExit(1)

"""Compare two-rank random_halo outputs from pre-fix and fixed builds."""
import sys
from pathlib import Path
import numpy as np

def read(stream):
    h = np.fromfile(stream,'i4',21).reshape(7,3)
    state = np.fromfile(stream,'f8',8)
    c = h[0,2]
    shape = (*list(h[6]-h[5]+1),max(c,1),2)
    data = np.fromfile(stream,'c16' if c else 'f8',np.prod(shape)).reshape(shape,order='F')
    assert np.isfinite(data).all()
    return h,state,data

def compare(old,new):
    for rank in range(2):
        name = f'rank{rank}.bin'
        with (old/name).open('rb') as a, (new/name).open('rb') as b:
            for p in range(2):
                for axis in range(1,4):
                    for c in range(3):
                        h,seed,x = read(a)
                        j,after,y = read(b)
                        assert np.array_equal(h,j) and tuple(h[0])==(p,axis,c)
                        assert seed.tobytes()==after.tobytes()
                        xyz = np.moveaxis(np.indices(x.shape[:3]),0,-1)+h[5]
                        outside = ((xyz<h[1]) | (xyz>h[2])).any(axis=-1)
                        local = ((xyz>=h[3]) & (xyz<=h[4])).all(axis=-1)
                        internal = ~outside & ~local
                        assert internal.any() and outside.any()
                        assert x[local].tobytes()==y[local].tobytes()
                        assert x[internal].tobytes()==y[internal].tobytes()
                        if p:
                            assert x.tobytes()==y.tobytes()
                        else:
                            assert np.any(x[outside]) and not np.any(y[outside])
            assert not a.read(1) and not b.read(1)
    print('PASS 2 ranks, 3 axes, isolated/periodic, real/complex scalar and SOC, subsequent RNG')

if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))

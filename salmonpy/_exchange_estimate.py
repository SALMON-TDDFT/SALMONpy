"""Offline scalar cubic exchange estimate. No MPI initialization or solver imports."""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(32)
def geometry(n, m, symmetry):
    if isinstance(symmetry, bytes):
        ops = np.frombuffer(symmetry, dtype=np.float64).reshape(-1, 3, 4)
    elif symmetry == 'identity':
        ops = np.eye(3,4)[None]
    else:
        file = (Path(__file__).with_name('symmetry_data')/'diamond.dat'
                if symmetry in ('cubic','z') else Path(symmetry))
        ops = np.loadtxt(file).reshape(-1,3,4)
        if symmetry == 'z':
            ops = ops[(ops[:,:,2] == [0,0,1]).all(1)]
    rot = ops[:,:,:3]
    trans = ops[:,:,3]*n
    if (not 1 <= len(ops) <= 384 or not np.isfinite(ops).all()
            or not np.allclose(rot, np.rint(rot), rtol=0, atol=1e-10)
            or not np.all(np.rint(rot) @ np.rint(rot).transpose(0,2,1) == np.eye(3))
            or not np.allclose(trans,np.rint(trans),rtol=0,atol=1e-8)):
        raise ValueError('Need grid-compatible cubic rotations and translations')
    trans = np.rint(trans % n).astype(int)%n
    rot = np.rint(rot).astype(int)
    def keys(r,t):
        return {tuple(row) for row in np.column_stack((r.reshape(-1,9),t))}
    group = keys(rot,trans)
    if len(group)!=len(ops):
        raise ValueError('Duplicate operations')
    mesh = np.indices((m,)*3).reshape(3,-1)
    ids = np.arange(m**3)
    roots = np.arange(m**3)
    pairs = fixed = 0
    for r,t in zip(rot,trans):
        if not keys(r@rot,(trans@r.T+t)%n)<=group:
            raise ValueError('Incomplete space group')
        # Signed permutations preserve the half-shifted k mesh.
        image = (r@(2*mesh-m+1)+m-1)//2
        perm = np.ravel_multi_index(image,(m,)*3)
        roots = np.minimum(roots,perm)
        pairs += int((perm==ids).sum())**2 + int((perm[perm]==ids).sum())
        # Count fixed grid points cycle by cycle, without allocating n^3.
        seen = set()
        ways = 1
        for i in range(3):
            if i in seen:
                continue
            j,sign,shift = i,1,0
            while j not in seen:
                seen.add(j)
                k = int(abs(r[j]).argmax())
                shift += sign*int(t[j])
                sign *= int(r[j,k])
                j = k
            divisor = math.gcd(1-sign,n)
            ways *= divisor if shift%divisor==0 else 0
        fixed += ways
    return len(group),fixed//len(group),pairs//(2*len(group)),np.unique(roots,return_counts=True)[1]


def layout(n,m,b,symmetry,p,*,column_groups=1):
    if any(type(x)!=int or x<1 for x in (n,m,b,p)) or m>64 or p>65536 or b>n**3:
        raise ValueError('Invalid grid, occupied count or MPI size')
    order,rows,jobs,sizes = geometry(n,m,symmetry)
    g,q,reps = n**3,m**3,len(sizes)
    counts = [int(a.sum()) for a in np.array_split(sizes,p)]
    width = max(1,min(g,16,64//p))
    if type(column_groups) is not int or column_groups < 1:
        raise ValueError('Expected a positive column group count')
    groups = min(column_groups,p,g)
    chunk = math.ceil(g/groups)
    groups = math.ceil(g/chunk)
    full,tail = divmod(math.ceil(rows/width),p//groups)
    def remote(blocks):
        peers = blocks*groups
        return peers*q-sum(counts[:peers])
    kbytes = 32*width*chunk*(full*remote(p//groups)+remote(tail))
    return dict(n=n,m=m,nb=b,ranks=p,column_groups=groups,group=order,stars=reps,jobs=jobs,
                largest_star_load=max(counts),
                load16=max(int(a.sum()) for a in np.array_split(sizes,16)),
                custom=symmetry not in ("cubic","z"),kfft_fft=g*rows,
                pair_fft=jobs*b*b-reps*b*(b-1)//2,
                kfft_traffic_MiB=kbytes/2**20,pair_traffic_MiB=32*g*b*reps*(p-1)/2**20)


def features(r,metric):
    g,q,b,p = r['n']**3,r['m']**3,r['nb'],r['ranks']
    if metric=='pair_ms':
        v = [r['pair_fft']*g/16,g,b]
    elif metric=='kfft_ms':
        v = [r['kfft_fft']*q/16,g,q,b,r['group'],r['load16']]
    elif metric=='kfft_peak_MiB':
        v = [g*q,g*r['largest_star_load'],g*b*math.ceil(r['stars']/p),g*r['group']]
    else:
        v = [g*r['stars']*b,g*b*b,g*math.ceil(r['jobs']/p)]
    if metric.endswith('_ms'):
        return [1,*map(math.log,v)]
    return [1,*(x/65536 for x in v)]


def decision(k,p,method='auto'):
    if not all(math.isfinite(x) and x>0 for x in (k,p)) or method not in ('auto','pair','kfft'):
        raise ValueError('Invalid estimate or method')
    if method!='auto':
        return method,'explicit'
    if max(k,p) / min(k,p) <= 1.10:
        return None,'ask_user'
    return ('kfft' if k<p else 'pair'),'recommended'



# Scalar Si8, default representative rows and native crystal_pair on 16 ranks.
# Key: symmetry order, Nr, Nk, occupied. Values: median ms then peak MiB
# for kFFT and crystal_pair respectively. Other combinations use separable
# ratios about (12,4,16); do not infer new hardware or rank scaling from them.
_ROW_METRICS = ('kfft_ms', 'pair_ms', 'kfft_peak_MiB', 'pair_peak_MiB')
_ROW_DATA = {
    (192, 12, 6, 16): (165.957, 303.995, 171.4531, 61.8438),
    (192, 16, 4, 16): (614.448, 144.761, 268.4688, 80.4375),
    (192, 20, 4, 16): (1933.152, 298.552, 588.4844, 140.3594),
    (32, 12, 6, 16): (282.48, 1458.854, 181.7188, 101.4375),
    (32, 16, 4, 16): (533.581, 358.919, 160.4688, 105.875),
    (32, 20, 4, 16): (2023.772, 823.347, 260.4219, 186.4688),
    (192, 12, 4, 16): (104.194, 52.424, 92.3281, 53.8438),
    (192, 12, 4, 32): (195.729, 179.242, 105.1719, 84.1406),
    (192, 12, 4, 8): (82.871, 20.854, 86.5625, 41.6875),
    (32, 12, 4, 16): (83.979, 125.873, 87.5469, 55.5156),
    (32, 12, 4, 32): (156.976, 494.948, 94.5312, 102.2188),
    (32, 12, 4, 8): (62.598, 36.154, 86.7656, 41.7188),
}


def _row_estimate(r):
    group,n,m,b = (r[key] for key in ('group','n','m','nb'))
    if (r.get('column_groups') != 1 or r['ranks'] != 16 or group not in (32,192)
            or n % 4 != 0 or not (12 <= n <= 20 and m in (4,6) and 8 <= b <= 32)):
        return None
    # A file supplied by the caller must also match the measured workload.
    if r['custom']:
        ref = layout(n,m,b,'z' if group == 32 else 'cubic',16)
        if any(r[key] != ref[key] for key in ('stars','jobs','largest_star_load','kfft_fft','kfft_traffic_MiB')):
            return None
    if (group,n,m,b) in _ROW_DATA:
        return dict(zip(_ROW_METRICS, _ROW_DATA[group,n,m,b], strict=True))
    anchor = _ROW_DATA[group,12,4,16]
    lo,hi = (12,16) if n <= 16 else (16,20)
    bl,bh = (8,16) if b <= 16 else (16,32)

    def interpolate(x,left,right,a,z):
        return a * (z/a)**(math.log(x/left)/math.log(right/left))

    values = {}
    for i,metric in enumerate(_ROW_METRICS):
        grid = interpolate(n,lo,hi,_ROW_DATA[group,lo,4,16][i],_ROW_DATA[group,hi,4,16][i])
        bands = interpolate(b,bl,bh,_ROW_DATA[group,12,4,bl][i],_ROW_DATA[group,12,4,bh][i])
        values[metric] = grid * (bands/anchor[i]) * (_ROW_DATA[group,12,m,16][i]/anchor[i])
    return values


def estimate(r,model,method='auto'):
    result = r.copy()
    for metric,coef in model.items():
        y = sum(a*b for a,b in zip(features(r,metric),coef,strict=True))
        result[metric] = math.exp(y) if metric.endswith('_ms') else y
        if not math.isfinite(result[metric]) or result[metric] <= 0:
            raise ValueError('Outside memory model range')
    # Only 16-rank timings exist. Scale by the limiting work partition.
    if r['ranks']!=16:
        for route,work in [('pair',r['jobs']),('kfft',r['kfft_fft']//r['n']**3)]:
            scale = math.ceil(work/r['ranks'])/math.ceil(work/16)
            if route=='kfft':
                scale = max(scale,r['largest_star_load']/r['load16'])
            result[route+'_ms'] *= scale
    result['scope'] = 'Si8 synthetic, 16 MPI, one thread per rank, exchange only; timing and RSS fitted with 3 column groups'
    result['extrapolated'] = (r.get('column_groups',3)!=3 or r['custom'] or r['ranks']!=16 or r['group'] not in (32,192)
                              or r['n'] not in (12,16,20) or r['m'] not in (4,6,8)
                              or r['nb'] not in (8,16,32,64) or (r['m']==8 and r['nb']!=16))
    row = _row_estimate(r) if model is PROFILE else None
    if row is not None:
        result.update(row)
        result['scope'] = 'Si8 synthetic, 16 MPI, one thread per rank, groups=1, native crystal_pair, exchange only'
        result['extrapolated'] = (r['group'],r['n'],r['m'],r['nb']) not in _ROW_DATA
    result['method'],result['decision'] = decision(result['kfft_ms'],result['pair_ms'],method)
    return result


# Si8 synthetic 16-rank profile from tools/si8_exchange/validate_estimate.py
PROFILE = {
  "kfft_ms": [
    -5.538492749937933,
    2.0237205246932786,
    -1.8004136613067236,
    -2.441765124535656,
    0.7357166480866566,
    0.508120047639796,
    1.6050022785983644
  ],
  "pair_ms": [
    -12.133042920310142,
    0.9733584337870728,
    0.23382862899872306,
    -0.030946018814392247
  ],
  "kfft_peak_MiB": [
    35.68644698172452,
    1.2913907362603103,
    84.79203563642707,
    18.009630014944765,
    0.0
  ],
  "pair_peak_MiB": [
    30.02776499049262,
    3.992037555676745,
    1.1697501302133724,
    0.0
  ]
}

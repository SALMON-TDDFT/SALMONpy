"""Synthetic scalar Si8 HSE06 benchmark. Run each method in a fresh 16-rank job.

mpirun -np 16 python3 tools/si8_exchange/reference_mpi.py full NEW_TMP_DIR
Then run hermitian, crystal and kfft with that directory (reference only).
No solver, restart or physical input. Periodic parts use Euclidean normalization.
"""
import argparse
import json
from pathlib import Path
import resource
import sys
import numpy as np
from native_fixture import cell, representatives, synthetic

n, m, bands = 12, 4, 16
ng, nk = n**3, m**3
omega = .11
xyz = np.indices((n,)*3).reshape(3, -1).T
mesh = np.indices((m,)*3).reshape(3, -1).T
k = (mesh - 1.5)/m
axes = (-3, -2, -1)


def spectrum():
    q = np.fft.fftfreq(n*m)*n*2*np.pi/cell
    a = sum(v*v for v in np.ix_(q,q,q))
    v = np.full_like(a, np.pi/omega**2)
    np.divide(-4*np.pi*np.expm1(-a/(4*omega**2)), a, out=v, where=a>0)
    return v


def mappings():
    path = Path(__file__).resolve().parents[2]/'salmonpy/symmetry_data/diamond.dat'
    ops = np.loadtxt(path).reshape(-1,3,4)
    r = ops[:,:,:3].astype(int)
    t = np.rint(n*ops[:,:,3]).astype(int)
    points = (r@xyz.T + t[:,:,None]) % n
    stars = (r@(2*mesh-3).T + 3)//2
    return (np.einsum('a,gai->gi', [n*n,n,1], points),
            np.einsum('a,gai->gi', [m*m,m,1], stars))


def pairs(i, j, u, weight, triangular):
    # rho = conj(source) * target. Reverse contribution uses conj(potential).
    a, b = np.triu_indices(bands) if triangular and i == j else np.indices(
        (bands,bands)).reshape(2,-1)
    left, right = u[i].T, u[j].T
    rho = right[b].conj()*left[a]
    pot = np.fft.ifftn(np.fft.fftn(rho.reshape(-1,n,n,n), axes=axes)*weight,
                       axes=axes).reshape(-1,ng)
    if triangular and i == j:
        block = np.empty((bands,bands,ng),complex)
        block[a,b] = pot
        off = a != b
        block[b[off],a[off]] = pot[off].conj()
    else:
        block = pot.reshape(bands,bands,ng)
    forward = np.einsum('abx,bx->xa',block,right)
    reverse = None
    if triangular and i != j:
        reverse = np.einsum('abx,ax->xb',block.conj(),left)
    return forward, reverse, len(a)


def plan(method, u):
    w = spectrum()
    if method in ('full','hermitian','crystal'):
        # Signed offsets, sampled on the same 48^3 reciprocal grid as kfft.
        weights = {}
        rows, stars = mappings()
        reps, slot, gen = representatives(stars)
        jobs = []
        count = 0
        seen = set()
        for i in range(nk):
            for j in range(nk):
                if method == 'full':
                    if i//(nk//size) == rank:
                        jobs.append((i,j,None))
                elif method == 'hermitian':
                    if j>=i and (i*(2*nk-i+1)//2+j-i)%size == rank:
                        jobs.append((i,j,None))
                elif (i,j) not in seen:
                    images = {}
                    for g,(x,y) in enumerate(zip(stars[:,i],stars[:,j])):
                        images.setdefault((x,y),(g,False))
                        images.setdefault((y,x),(g,True))
                    if seen.intersection(images):
                        raise ValueError("Overlapping pair orbits")
                    if count%size == rank:
                        jobs.append((i,j,[(slot[x],g,rev) for (x,y),(g,rev) in images.items()
                                          if x == reps[slot[x]]]))
                    seen.update(images)
                    count += 1
        if method == 'crystal':
            if len(seen) != nk**2 or count != 74:
                raise ValueError("Unexpected Si8 pair coverage")
        for i,j,_ in jobs:
            delta = tuple(mesh[i]-mesh[j])
            if delta not in weights:
                weights[delta] = w[np.ix_(*(np.arange(n)*m+d for d in delta))]
        return jobs, weights, rows, stars, reps, slot, gen
    rows, stars = mappings()
    reps, slot, gen = representatives(rows)
    kernel = np.fft.ifftn(w).real
    return reps, slot, gen, rows, stars, kernel


def exchange(method, u, setup):
    start = rank*(nk//size)
    local = slice(start,start+nk//size)
    rotations = {}
    defect = 0.
    def sewing(g,i):
        nonlocal defect
        if (g,i) not in rotations:
            v = u[stars[g,i], rows[g]]
            c = u[i].conj().T @ v
            defect = max(defect,float(np.max(abs(u[i]@c-v))))
            rotations[g,i] = c
        return rotations[g,i]
    calls = 0
    if method != 'kfft':
        jobs, weights, rows, stars, reps, slot, gen = setup
        length = {'full':nk//size,'hermitian':nk,'crystal':len(reps)}[method]
        partial = np.zeros((length,ng,bands),complex)
        for i,j,images in jobs:
            f,b,num = pairs(i,j,u,weights[tuple(mesh[i]-mesh[j])],method!='full')
            calls += num
            if method=='full':
                partial[i-start] += f
            elif method=='hermitian':
                partial[i] += f
                if i!=j:
                    partial[j] += b
            else:
                for dest,g,rev in images:
                    reverse = rev and i!=j
                    partial[dest,rows[g]] += (b if reverse else f) @ sewing(g,j if reverse else i)
        if method=='full':
            return partial/nk,calls,0,defect,len(jobs)
        out = np.empty_like(u[local])
        if method=='hermitian':
            comm.Reduce_scatter_block(partial,out)
            return out/nk,calls,partial.nbytes*(size-1),defect,len(jobs)
        comm.Allreduce(MPI.IN_PLACE,partial)
        for t in range(start,local.stop):
            g = gen[t]
            out[t-start,rows[g]] = partial[slot[t]] @ sewing(g,reps[slot[t]])
        return out/nk,calls,2*partial.nbytes*(size-1),defect,len(jobs)

    # k-point FFT on inequivalent r rows. The supercell kernel already
    # contains 1/Nk. The cell index L is Fourier conjugate to mesh index.
    reps, slot, gen, rows, stars, kernel = setup
    partial = np.zeros((len(reps),nk,bands),complex)
    for p in range(rank,len(reps),size):
        r = reps[p]
        delta = xyz[r]-xyz
        phase = np.exp(2j*np.pi*(mesh@delta.T)/(m*n))
        rho = np.einsum('ka,kxa->kx',u[:,r].conj(),u,optimize=False).conj()
        image = (delta[None]+n*mesh[:,None])%(n*m)
        h = kernel[tuple(image.transpose(2,0,1))]
        transformed = np.fft.ifftn((rho*phase).reshape(m,m,m,ng),axes=(0,1,2))
        density = np.fft.fftn((transformed.reshape(nk,ng)*h).reshape(m,m,m,ng),
                               axes=(0,1,2)).reshape(nk,ng)*phase.conj()
        partial[p] = np.einsum('kx,kxa->ka',density,u)
        calls += ng
    comm.Allreduce(MPI.IN_PLACE,partial)
    out = np.empty_like(u[local])
    for g in np.unique(gen):
        where = np.flatnonzero(gen == g)
        for t in range(start,local.stop):
            i = int(np.argmax(stars[g]==t))
            out[t-start,where] = partial[slot[where],i] @ sewing(g,i)
    return out,calls,2*partial.nbytes*(size-1),defect,len(range(rank,len(reps),size))


def ace(phi, action):
    gram = -phi.conj().transpose(0,2,1) @ action
    herm = float(np.max(abs(gram-gram.conj().transpose(0,2,1))))
    chol = np.linalg.cholesky((gram+gram.conj().transpose(0,2,1))/2)
    factors = action @ np.linalg.inv(chol).conj().transpose(0,2,1)
    return -factors @ (factors.conj().transpose(0,2,1) @ phi), herm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=['full','hermitian','crystal','kfft'])
    parser.add_argument('directory',type=Path)
    parser.add_argument('--repeat',type=int,default=3)
    args = parser.parse_args()
    if size!=16 or args.repeat<1:
        parser.error('Use 16 ranks and at least one trial')
    method = args.method
    local = np.array([synthetic(i, n, k[i], False, bands) for i in range(rank*4,rank*4+4)])
    u = np.empty((nk,ng,bands),complex)
    comm.Barrier()
    t = MPI.Wtime()
    comm.Allgather(local,u)
    gather = comm.allreduce(MPI.Wtime()-t,op=MPI.MAX)
    comm.Barrier()
    t = MPI.Wtime()
    setup = plan(method,u)
    init = comm.allreduce(MPI.Wtime()-t,op=MPI.MAX)
    timings = []
    for trial in range(args.repeat):
        comm.Barrier()
        t = MPI.Wtime()
        w, calls, payload, defect, jobs = exchange(method,u,setup)
        w *= -.25 * ng/cell**3
        timings.append(comm.allreduce(MPI.Wtime()-t,op=MPI.MAX))
    value = comm.allreduce(np.vdot(local,w).real)/nk
    fitted, herm = ace(local,w)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = peak/(2**20 if sys.platform=='darwin' else 1024)
    path = args.directory/f'full-{rank}.npy'
    if method=='full':
        with path.open('xb') as stream:
            np.save(stream,w)
    ref = np.load(path,allow_pickle=False)
    if ref.shape != w.shape or ref.dtype != w.dtype or not np.isfinite(ref).all():
        raise ValueError(f'Invalid reference array: {path}')
    energy = comm.allreduce(np.vdot(local,ref).real)/nk
    def maximum(x):
        peak = float(np.max(abs(x)))
        return comm.allreduce(peak if np.isfinite(peak) else float('inf'), op=MPI.MAX)
    error = maximum(w-ref)
    rel = (comm.allreduce(float(np.vdot(w-ref,w-ref).real))/
           comm.allreduce(float(np.vdot(ref,ref).real)))**.5
    report = dict(method=method, mpi=size, fft_forward=comm.allreduce(calls),
                  fft_inverse=comm.allreduce(calls), jobs=comm.allreduce(jobs),
                  grid=n if method!='kfft' else m, max_rank_jobs=maximum(jobs),
                  gather_s=gather, plan_s=init, exchange_s=timings,
                  median_s=float(np.median(timings)), gather_bytes=u.nbytes*(size-1),
                  result_bytes=payload, peak_rank_MiB=maximum(mib),
                  energy_Ha=float(value), energy_error_Ha=float(abs(value-energy)),
                  action_max=error, action_rel=rel, ace_ref_max=maximum(fitted-ref),
                  ace_fit_max=maximum(fitted-w), gram_skew=maximum(herm),
                  sewing_max=maximum(defect))
    for key in ('energy_error_Ha','action_rel','action_max','ace_fit_max','ace_ref_max',
                'gram_skew','sewing_max'):
        if not report[key]<1e-10:
            raise ArithmeticError(f'{key}={report[key]}')
    if rank == 0:
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__=='__main__':
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.rank, comm.size
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        comm.Abort(1)

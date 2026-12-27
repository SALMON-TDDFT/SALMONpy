"""Synthetic row-distributed ACE diagnostics. Run with 16 ranks via python -m mpi4py."""
import csv
import sys

import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.rank
if comm.size != 16 or not __debug__:
    raise RuntimeError('requires 16 ranks with assertions enabled')


def fixture(n, case):
    # Two blocks per rank, dv=1. M=-U^H W=I for all unperturbed cases.
    m = n // comm.size
    eye = np.eye(n, dtype=np.complex128)[rank*m:(rank+1)*m]
    u = np.vstack((eye, np.zeros_like(eye)))
    w = -u.copy()
    if case.startswith(('aligned', 'rotated')):
        if rank < comm.size // 2:
            w[m:] = 1j * 2**int(case.split('_')[1]) * eye
    f = w.copy()
    if case.startswith('rotated'):
        # Non-neighboring columns, exact same action in exact arithmetic.
        for col in range(n//2):
            cols = [col, col+n//2]
            f[:, cols] = f[:, cols] @ (np.array([[1, 1], [1, -1]]) / np.sqrt(2))
    elif case == 'blind_fault' and rank == 0:
        f[m, [0, n//2]] = [1j, -1j]
    elif case == 'missing':
        f[:, -1] = 0
    elif case == 'adjacent' and rank == 0:
        f[m, :2] = [1j, 1j]
    return f, u, w


def ratio(a, b):
    return np.linalg.norm(a) / np.linalg.norm(b)


def correlation(entry, diag, i, j):
    denom = np.sqrt(diag[i] * diag[j])
    return np.max(np.divide(abs(entry), denom, out=np.zeros_like(denom), where=denom > 0))


def diagnose(f, u, w, method):
    n = f.shape[1]
    if method == 'gather':
        # Reference only. Replicate all three synthetic arrays.
        buf = np.stack((f, u, w))
        all_rows = np.empty((comm.size, *buf.shape), dtype=buf.dtype)
        comm.Allgather(buf, all_rows)
        F, U, W = all_rows.transpose(1, 0, 2, 3).reshape(3, -1, n)
        gram = F.conj().T @ F
        i, j = np.triu_indices(n, 1)
        corr = correlation(gram[i, j], gram.diagonal().real, i, j)
        return 1, buf.nbytes, corr, np.linalg.cond(F), ratio(F @ (F.conj().T @ U) + W, W)

    if method == 'gram':
        i, j = np.triu_indices(n)
        g = (f.conj().T @ f)[i, j]
        rhs = f.conj().T @ u
        payload = np.concatenate((g, rhs.ravel()))
        target = w
    else:
        i = np.arange(n)
        j = (i + 1) % n
        if method == 'fixed':
            probes = np.column_stack((np.ones(n), (-1.)**i))
        else:
            rng = np.random.default_rng(20261217)
            probes = rng.standard_normal((n, 2)) + 1j*rng.standard_normal((n, 2))
        rhs = f.conj().T @ (u @ probes)
        target = w @ probes
        norms = np.sum(abs(f)**2, axis=0)
        if method == 'sketch':
            # Estimate ||offdiag(F^H F)||_F / ||diag(F^H F)||_F with two probes.
            sample = (f.conj().T @ (f @ probes)).ravel()
        else:
            sample = np.sum(f.conj() * f[:, j], axis=0)
        payload = np.concatenate((norms.view(np.complex128), sample, rhs.ravel()))
    comm.Allreduce(MPI.IN_PLACE, payload, op=MPI.SUM)
    overlap = payload[-rhs.size:].reshape(rhs.shape)
    totals = np.array([np.linalg.norm(f @ overlap + target)**2, np.linalg.norm(target)**2])
    comm.Allreduce(MPI.IN_PLACE, totals, op=MPI.SUM)
    if method == 'gram':
        gram = np.empty((n, n), dtype=payload.dtype)
        gram[i, j] = payload[:len(i)]
        gram[j, i] = payload[:len(i)].conj()
        i, j = np.triu_indices(n, 1)
        corr = correlation(gram[i, j], gram.diagonal().real, i, j)
        eig = np.linalg.eigvalsh(gram)
        cond = np.sqrt(eig[-1]/eig[0]) if eig[0] > 0 else np.inf
    else:
        diag = payload[:n//2].view(np.float64)
        if method == 'sketch':
            projected = payload[n//2:n//2+2*n].reshape(n, 2)
            diagonal = diag[:, None] * probes
            corr = ratio(projected - diagonal, diagonal)
        else:
            corr = correlation(payload[n//2:n//2+n], diag, i, j)
        cond = np.sqrt(diag.max()/diag.min()) if diag.min() else np.inf
    return 2, payload.nbytes + totals.nbytes, corr, cond, np.sqrt(totals[0]/totals[1])


writer = csv.writer(sys.stdout, lineterminator='\n')
if rank == 0:
    writer.writerow(['n', 'case', 'method', 'calls', 'input_bytes_per_rank', 'correlation_or_sketch_ratio',
                     'condition_estimate', 'relative_residual'])
for n in (16, 64):
    for case in ('identity', 'aligned_20', 'rotated_20', 'aligned_32', 'rotated_32',
                 'aligned_44', 'rotated_44', 'adjacent', 'blind_fault', 'missing'):
        values = {}
        for method in ('gather', 'gram', 'fixed', 'random', 'sketch'):
            result = diagnose(*fixture(n, case), method)
            values[method] = result[2:]
            if rank == 0:
                writer.writerow([n, case, method, *result])
        ref, full, fixed, random, sketch = values.values()
        assert np.isclose(full[0], ref[0], atol=1e-14)
        assert np.isclose(full[2], ref[2], atol=1e-14)
        if case.startswith(('aligned', 'rotated')):
            assert np.isclose(ref[1], np.hypot(1., 2**int(case.split('_')[1])), rtol=0.02)
            assert ref[2] < 1e-14
        assert np.isclose(random[2], sketch[2], atol=1e-14)
        if case.startswith('aligned') or case == 'identity':
            assert sketch[0] < 1e-14
        if case.startswith('rotated'):
            assert sketch[0] > 0.9
            assert fixed[1] == 1 and fixed[0] == 0
        if case == 'blind_fault':
            assert sketch[0] > 0
            assert fixed[2] == 0 and random[2] > 0 and ref[2] > 0
        if case == 'missing':
            assert all(np.isinf(v[1]) and v[2] > 0 for v in values.values())

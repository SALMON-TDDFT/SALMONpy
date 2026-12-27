"""Synthetic single-Gamma HSE06 with two shared material groups.

Use a new empty directory per mode and orbital count. Launch each phase
separately with the same arguments except PHASE, in this order:

    mpirun -np 16 python -B -m mpi4py tools/check_gamma_multi_mpi.py BUILD_JSON DIR MODE NO PHASE

Use checked or performance and 18 or 56 orbitals. Start with save to create
the five synthetic donors. Use run for A/J, session for interleaved saves,
and pack then move for group archives and redistribution. The optional
performance-only abort phase must terminate via MPI_Abort on step nine.
Use save, entry-save, entry-read for protected publication and resumed synthetic A/J.
For joint redistribution use save, regular-save, regular-read or save,
coordinate-save, coordinate-read in separate fresh directories.
For two successive moves add --chain to every command, then run
regular-final or coordinate-final with --chain after the corresponding read.
Add --schedule steps, --schedule seconds or --schedule none to every
--chain phase for automatic saves. Use a fresh directory per policy. The
seconds policy uses a synthetic monotonic clock. Only test generations created
in the current writer session are retired. The final failed save is intentional.
Coordinate tests require an audited native library with sp_grid_crystal_history_add.
For native E/H and two ACE groups use checked or performance, 18 orbitals, save, regular-save,
regular-read, adding --native-eh to the last two phases. Use a matching audited
combined library. For coordinate tiles substitute coordinate-save and coordinate-read
and add --coordinate-library PATH to both coordinate phases for an audited LD library. The field payload and A/J clocks are synthetic. Native ACE stays at step zero.
For native chains add --chain throughout and --native-eh to each grid phase
including final. Use --coordinate-library on the coordinate final phase too.
Compare the two fresh directories with cmp for each PHASE.bits.json file
(save/read/final with the grid prefix). The synthetic clock advances without propagating fields.
For independent 16 -> 12 -> 16 jobs add --resize to all --chain phases.
Run save and GRID-save at 16, GRID-read at 12, GRID-final at 16.
For scheduled native chains repeat --schedule on all four invocations.
Steps and none save at 2/4 and 6/8, seconds at 1/4 and 5/8. The read job
injects an index failure at 10 (9 for seconds). Final resumes at 8.
For scheduled native grid phases add --field-steps 3 for three field steps per
electronic step (omit on donor save). Use --current-policy hold-last-accepted
or --current-policy linear-extrapolation (default) consistently. A single field
rank perturbs the decoded clock before admission when samples are present.
Inode samples exclude the writer root and other jobs.
Never use these test archives for physical restart.
"""
import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from mpi4py import MPI
from check_gamma_coupled_mpi import run_transport
from check_gamma_native_mpi import (FastHSEMaterialProvider, NativeFastHSEBackend,
                                    check_exchange, exchange_strengths, fixture, wave_numbers)
from check_gamma_repartition_mpi import reference, save
from check_gamma_shared_mpi import diagnostics
from salmonpy._native_checkpoint import NativeRestoreCandidate
from salmonpy.distributed import SolverGroup


def modes(no, point):
    q = np.roll(wave_numbers(no), point+1, axis=0)
    q[0] = (3, point-2, 0)
    return q


def initialize(args, comm, work, points, shared):
    bundle = work/'initial'
    if not comm.rank:
        work.mkdir()
        fixture(bundle, args.no)
        grid = np.indices((12,)*3).reshape(3, -1, order='F').T
        with (bundle/'data_for_restart'/'wfn.bin').open('wb') as stream:
            for q in modes(args.no, points[0]):
                (np.exp(2j*np.pi/12*(grid @ q))/12**1.5).tofile(stream)
    comm.Barrier()
    context = NS(solver_comm=comm, point_ids=points)
    provider = FastHSEMaterialProvider(bundle, max_steps=13 if args.chain else 3)
    initial = provider.prepare(context)
    engine = NativeFastHSEBackend(args.record, work, decomposition=(1, comm.size, 1, 1, 1),
                                  execution_mode=args.mode, shared_model=shared)
    if shared:
        return engine.open_model(initial, .01, context), provider, engine
    return engine.create_state(initial, points[0], .01, context)


def run_group(args, comm, exchange):
    moving = args.phase == 'move' or args.phase.endswith(('-read', '-final'))
    first_size = 7 if moving else 5
    if args.phase.startswith(('regular-', 'coordinate-')) and moving:
        first_size = 3 if args.phase.endswith('-final') else 4
    points = (0, 1) if comm.size == first_size else (2, 3, 4)
    # Start each receiver with the next point's payload to detect skipped publication.
    sources = points[1:] + points[:1] if moving else points
    work = args.root/f'{args.phase}-{comm.size}'
    bounds = np.arange(comm.size+1)*args.no//comm.size
    counts = np.diff(bounds).tolist()
    start, local = int(bounds[comm.rank]), counts[comm.rank]
    model, provider, engine = initialize(args, comm, work, points, True)
    require, live, read = diagnostics(model, comm, args.no, start, local)
    states, baseline = [], []

    def verify(state, p):
        snap = read(state)
        if not check_exchange(comm, state, args.no, counts, None, snapshot=snap, modes=modes(args.no, p)):
            raise RuntimeError('point exchange mismatch')
        return tuple(sha256(x.tobytes()).digest() for x in snap[1:])

    try:
        for point, p in zip(points, sources):
            state = model.new_state(point)
            states.append(state)
            donor = args.root/f'donor-{p}'
            peers = 4 if p == 4 else 3
            paths = [donor/f'rank-{i}.bin' for i in range(peers)]
            columns, metric, _ = reference(donor, paths, args.no)
            index = work/f'list-{p}-{comm.rank}'
            index.write_text(f'{peers} 1 {peers} 1 1 1\n'+''.join(f'{path}\n' for path in paths), encoding='utf-8')
            candidate = NativeRestoreCandidate(state, 'sp_fast_hse_repartition_checkpoint', index)
            try:
                candidate.stage()
            except Exception:
                candidate.discard()
                raise
            candidate.publish()
            snap = read(state)
            require(snap[2].tobytes(order='F') == b''.join(w for _, w in columns[start:start+local])
                    and snap[3].tobytes(order='F') == metric, 'wrong point payload')
            baseline.append(verify(state, p))
        peak = live()
        require(peak > 0 and len(set(baseline)) == len(points), 'indistinguishable states')
        if args.phase.startswith(('entry-', 'regular-', 'coordinate-')):
            exchange(states, read, baseline, provider, engine)
        else:
            exchange(states, read, baseline)
        for state, expected in zip(states, baseline[-1:]+baseline[:-1] if moving else baseline):
            require(verify(state, state.point_id) == expected, 'state changed after transport')
        for state in reversed(states):
            state.close()
        require(live() == 0 and not model._states, 'retained children')
    finally:
        for state in reversed(states):
            state.close()
        model.close()
    require(model._native.closed and all(s.closed for s in states), 'detach')
    if not comm.rank:
        print('PASS points', points, counts, 'children', peak, '-> 0', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=('checked', 'performance'))
    parser.add_argument('no', type=int, choices=(18, 56))
    parser.add_argument('phase', choices=('save', 'run', 'abort', 'pack', 'move', 'session', 'entry-save', 'entry-read',
                                          'regular-save', 'regular-read', 'coordinate-save', 'coordinate-read',
                                          'regular-final', 'coordinate-final'))
    parser.add_argument('--resize', action='store_true')
    parser.add_argument('--chain', action='store_true')
    parser.add_argument('--schedule', choices=('steps', 'seconds', 'none'))
    parser.add_argument('--native-eh', action='store_true')
    parser.add_argument('--coordinate-library', type=Path)
    parser.add_argument('--current-policy', choices=('hold-last-accepted', 'linear-extrapolation'))
    parser.add_argument('--field-steps', type=int, choices=(1, 3), default=1)
    args = parser.parse_args()
    if (args.current_policy or args.field_steps != 1) and not (args.schedule and args.native_eh):
        parser.error('subcycling requires a scheduled native grid phase')
    if args.native_eh and args.phase not in (
            'regular-save', 'regular-read', 'coordinate-save', 'coordinate-read',
            'regular-final', 'coordinate-final'):
        parser.error('--native-eh requires regular or coordinate save/read/final')
    if args.schedule and not args.chain:
        parser.error('--schedule requires --chain')
    if args.chain and args.phase != 'save' and not args.phase.startswith(('regular-', 'coordinate-')):
        parser.error('--chain requires save or a joint redistribution phase')
    if args.phase.endswith('-final') and not args.chain:
        parser.error('final requires --chain')
    args.root = args.root.resolve()
    world = MPI.COMM_WORLD
    if args.resize and (not args.chain or (args.phase != 'save' and not args.native_eh)):
        parser.error('--resize requires --chain and native grid phases')
    expected = 12 if args.resize and args.phase.endswith('-read') else 16
    if world.size != expected or (args.phase == 'abort' and args.mode != 'performance'):
        raise ValueError(f'expected {expected} ranks and performance for abort')
    if args.phase == 'save':
        p = min(4, world.rank//3)
        comm = world.Split(p, world.rank)
        work = args.root/f'donor-{p}'
        state = initialize(args, comm, work, (p,), False)
        try:
            local = (comm.rank+1)*args.no//comm.size - comm.rank*args.no//comm.size
            save(comm, state, work, args.no, local)
        finally:
            state.close()
        comm.Free()
        return
    groups = (SolverGroup('field', tuple(range(4)), role='field'),
              SolverGroup('gamma1', tuple(range(4, 9)), (0, 1)),
              SolverGroup('gamma2', tuple(range(9, 16)), (2, 3, 4)))
    if args.phase.startswith(('entry-', 'regular-', 'coordinate-')):
        from check_gamma_entry_mpi import entry
        from contextlib import nullcontext
        from unittest.mock import patch
        from salmonpy import _material_handles
        scope = nullcontext()
        if args.coordinate_library is not None:
            if not args.native_eh or not args.phase.startswith('coordinate-'):
                parser.error('--coordinate-library requires --native-eh and coordinate phase')
            path = args.coordinate_library.resolve(strict=True)
            if _material_handles._Library(path).sha256 != sha256(path.read_bytes()).hexdigest():
                raise RuntimeError('coordinate library digest changed')
            if not world.rank:
                print('coordinate library', sha256(path.read_bytes()).hexdigest(), flush=True)
            scope = patch.object(_material_handles, '_library_path', return_value=path)
        with scope:
            entry(args, groups, run_group, np.array([exchange_strengths(modes(args.no, p), 1728) for p in range(5)]))
        return
    if args.phase == 'pack':
        from check_gamma_pack_mpi import pack_groups
        pack_groups(args, groups, run_group)
        return
    if args.phase == 'move':
        from check_gamma_move_mpi import move_groups
        receivers = (groups[0], SolverGroup('gamma1', tuple(range(4, 11)), (0, 1)),
                     SolverGroup('gamma2', tuple(range(11, 16)), (2, 3, 4)))
        move_groups(args, receivers, {g.name: g.ranks for g in groups[1:]}, run_group)
        return
    strengths = np.array([exchange_strengths(modes(args.no, p), 1728) for p in range(5)])
    if len(set(strengths[:, 0])) != 5:
        raise RuntimeError('ambiguous J reference')
    run_transport(args, groups, [3, 0, 2, 0, 1], strengths, run_group, args.phase == 'abort',
                  checkpoint=args.phase == 'session')


if __name__ == '__main__':
    main()

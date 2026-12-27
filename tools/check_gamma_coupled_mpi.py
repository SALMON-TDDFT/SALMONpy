"""After a fresh 11-donor synthetic save, use check_gamma_shared_mpi.py arguments.

Run 4 field and 12 orbital ranks. J is a synthetic projection of the actual
step-zero ACE action, with no physical time propagation.
"""
from contextlib import ExitStack
import hashlib
from unittest.mock import patch
from types import SimpleNamespace as NS

import numpy as np
from mpi4py import MPI
from check_gamma_shared_mpi import arguments, run_model
from check_gamma_native_mpi import exchange_strengths, wave_numbers
from salmonpy import _direct_response as direct
from salmonpy.distributed import ParallelPlan, SolverGroup
from salmonpy.material_response import ResponseSession, _Measurements


def main():
    args = arguments()
    groups = (SolverGroup('field', tuple(range(4)), role='field'),
              SolverGroup('gamma', tuple(range(4, 16)), (0, 1)))
    modes = wave_numbers(args.no)
    other = np.roll(modes, 1, axis=0)
    other[0] = (3, 0, 0)
    reference = np.array([exchange_strengths(x, 1728) for x in (other, modes)])
    run_transport(args, groups, [3, 0], reference, run_model)


def drive(n, step):
    values = np.arange(1., 3*n+1).reshape(n, 3)/8 + step/16
    if step % 4 < 3:
        values[1:] = values[0]
    values[:, 1] = -0.
    return values


def run_transport(args, groups, owners, reference, model_runner, abort=False, *, checkpoint=False, resume=None,
                  field_rows=None, start=0, length=8, capture=None, after_step=None, trace=None):
    world = MPI.COMM_WORLD
    rank = world.rank
    gid = next(i for i, g in enumerate(groups) if rank in g.ranks)
    material = gid != 0
    n = len(owners)
    ids = {p: i for i, g in enumerate(groups) for p in g.point_ids}
    plan = ParallelPlan(groups)
    plan.validate(world.size)
    group = groups[gid]
    rows = np.flatnonzero(np.array(owners) == rank)
    if field_rows is not None and not material:
        rows = field_rows
    if resume is None:
        comm = world.Split(gid, rank)
        leaders = world.Split(0 if not comm.rank else MPI.UNDEFINED, rank)
        r = object.__new__(ResponseSession)
        r.context = NS(plan=plan, group=group, solver_comm=comm, leaders=leaders,
                       is_leader=not comm.rank, field_group=0, _error_comm=world, closed=False)
        r.closed = r.failed = False
        r.step_index = 0
        r._A = np.zeros((len(group.point_ids) if material else n, 3))
        r._local_rows = list(group.point_ids)
    else:
        coupled, reader, published = resume
        r = coupled.response
        comm = r.context.solver_comm
        if r.context.group != group or r.failed or r.closed or r.step_index != start or tuple(r.states) != group.point_ids:
            raise RuntimeError('invalid resumed session')
    r._execution_mode = args.mode
    r._measurements = _Measurements()
    r._field_contracts = r._response_phase = None
    if not material:
        r._field_local_rows = tuple(map(int, rows))
        r._route_groups = [ids[p] for p in range(rank, n, len(groups[0].ranks))]
    if checkpoint:
        from check_gamma_session_mpi import SessionAudit
        audit = SessionAudit(args, r, groups)
    direct.configure(r)
    if not r._direct_enabled:
        raise RuntimeError('direct routes unavailable')
    checked = args.mode == 'checked'
    if field_rows is not None and not material:
        routes = r._direct_routes

        def targets(edges):
            return sorted((peer, int(k if checked else rows[k])) for peer, offsets in edges for k in offsets)

        want = [(groups[ids[p]].ranks[0], int(p)) for p in rows]
        if (targets(routes.currents) != sorted(want)
                or targets(routes.drives) != sorted(edge for edge in want if owners[edge[1]] == rank)):
            raise RuntimeError('incorrect A source or J destination')
    errors = [0.]

    def exchange(states=(), read=None, baseline=()):
        def adapter(p):
            def emit(a):
                if a.tobytes() != drives[p].tobytes():
                    raise RuntimeError('A changed in transit')
                seen.append(p)
                i = group.point_ids.index(p)
                state = states[i]
                if not checkpoint and step == 8 and p == n-1:
                    read(state, states[0].handle if comm.rank == 3 else state.handle)
                    raise RuntimeError('Gamma token mismatch rejected')
                snap = read(state)
                if tuple(hashlib.sha256(x.tobytes()).digest() for x in snap[1:]) != baseline[i]:
                    raise RuntimeError('Gamma state changed')
                strength = -np.vdot(snap[1][:, 0], snap[4][:, 0]).real
                expected = reference[p, snap[0]-1]
                errors.append(abs(strength/expected-1))
                current = strength*a[::-1]
                if field_rows is not None:
                    # Use a layout-independent synthetic response after checking
                    # the native projection above. Give zero a stable SUM sign.
                    current = reference[p, 0]*a[::-1] + 0.
                    if capture is not None or after_step is not None:
                        # Only save-side mock counters advance with the frames.
                        state.steps = start+step+1
                        state.A, state.current = a.copy(), current.copy()
                if checkpoint:
                    audit.local[i] = current
                return current
            return NS(step=emit)

        if resume is None:
            r._adapters = {p: adapter(p) for p in group.point_ids}
            r.bindings = {p: NS(backend=NS(reduction='leader')) for p in group.point_ids}
        else:
            # Preserve the restored adapters and their accepted A. Substitute
            # only the physical step with the synthetic projection.
            for p in group.point_ids:
                overrides.enter_context(patch.object(r.states[p], 'step', adapter(p).step))
        if field_rows is not None:
            audit.drained()
            audit.local = np.empty((len(states), 3))
        elif checkpoint:
            audit.attach(states, read, baseline, coupled if resume is not None else None)
        for step in range(length + int((checked or abort) and not checkpoint)):
            drives = drive(n, start+step)
            seen = []
            try:
                j = r._step_from_field(None if material else drives if checked else drives[rows], None)
            except ValueError as exc:
                if (not checked or step != 8 or not r.failed or r.step_index != 8
                        or 'Gamma token mismatch rejected' not in str(exc)):
                    raise
                break
            if abort and step == 8:
                # Independent routes may complete before the other group aborts.
                # Do not let a test assertion race the actual MPI_Abort.
                world.Barrier()
                raise RuntimeError('expected MPI_Abort did not occur')
            if step == 8 or r.step_index != start+step+1 or r.failed:
                raise RuntimeError('wrong step status')
            if material:
                if resume is not None and any(r._adapters[p].A.tobytes() != drives[p].tobytes()
                                              for p in group.point_ids):
                    raise RuntimeError('adapter A mismatch')
                if seen != list(r._local_rows) or r._A.tobytes() != drives[r._local_rows].tobytes():
                    raise RuntimeError('point order or A mismatch')
            else:
                expected = reference[:, :1]*drives[:, ::-1]
                got = j[rows] if checked else j
                if trace is not None:
                    trace.append([r.step_index, drives[rows].tobytes().hex(), got.tobytes().hex()])
                if capture is not None:
                    capture.append((drives[rows].copy(), got.copy()))
                if len(rows):
                    errors.append(np.max(abs(got-expected[rows]))/np.max(abs(expected[rows])))
                if checked and not rank:
                    np.testing.assert_allclose(j, expected, rtol=1e-12, atol=0)

            if field_rows is not None:
                if not material:
                    np.testing.assert_array_equal(got, expected[rows])
                if after_step is not None:
                    after_step(r.step_index, None if material else (drives[rows], got))
                if step == length-1:
                    audit.drained(transport=True)
            elif checkpoint:
                audit.after_step(j)

    if resume is not None:
        try:
            with ExitStack() as overrides:
                exchange(tuple(r.states.values()), reader, published)
        finally:
            r.context._error_comm = audit.world
    else:
        if material:
            model_runner(args, comm, exchange)
        else:
            exchange()
        comm.Free()
        if leaders:
            leaders.Free()
    local_error = max(errors) if np.isfinite(errors).all() else np.inf
    worst = world.allreduce(local_error, op=MPI.MAX)
    if not worst < 1e-12:
        raise RuntimeError(worst)
    if not rank:
        print('PASS coupled Gamma', args.mode, args.no, 'steps', r.step_index,
              'rejected', r.failed, 'max relative error', worst, flush=True)


if __name__ == '__main__':
    main()

"""Synthetic 16-rank recovery. Run with a launcher timeout and single-thread BLAS.

mpiexec --timeout 120 -n 16 python -m mpi4py tools/test_research_recovery_mpi.py
No solver, real approval, or external research directory is used.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI
from salmonpy import checkpointing as cp, research, research_attempts as attempts
from salmonpy._coupled_checkpoint import digest
from salmonpy.coupled import CoupledStepper
from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup
from salmonpy.errors import InputError, failure_info
from salmonpy.material_response import MaterialBinding, ResponseSession
from salmonpy.stepping import StepRecoveryError, StepTarget

world = MPI.COMM_WORLD
rank = world.rank
groups = [dict(name='field', role='field', ranks=[0]),
          dict(name='ld', ranks=list(range(1, 6)), point_ids=[10]),
          dict(name='td', ranks=list(range(6, 16)), point_ids=[20])]
plan = ParallelPlan(tuple(SolverGroup(**g) for g in groups))


def agree(value):
    rows = world.allgather(value)
    assert all(row == rows[0] for row in rows), rows
    return rows[0]


class Model:
    identity = 'synthetic-recovery/1'
    execution = 'collective'
    reduction = 'leader'

    def prepare(self, context):
        return None

    def create_state(self, initial, point_id, dt, context):
        class State:
            fault = False
            current = np.zeros(3)

            def step(self, A):
                self.current = self.current * .5 + A * point_id
                if self.fault:
                    raise ValueError('single TDDFT failure')
                return self.current

            def close(self):
                pass
        return State()


@contextmanager
def session(ctx, mode, saved=None):
    model = Model()
    r = ResponseSession(ctx, {p: MaterialBinding(str(p), model, model) for p in plan.point_ids},
                        dt=.01, execution_mode=mode)
    try:
        # Substitute only the field kernel and its timing declaration.
        d = object.__new__(CoupledStepper)
        d.response, d.field, d.step_index = r, None, 0
        d._merge_response_admission = False
        d.timing = dict(electronic_clock_offset=0)
        d.J = np.zeros((2 if not rank else 1, 3))
        if not rank:
            f = d.field = SimpleNamespace(dt=.01, step_index=0, failed=False, closed=False,
                                          E=np.zeros_like(d.J), A=np.zeros_like(d.J))
            def advance(j):
                f.step_index += 1
                f.A = .001 * f.step_index + j * .02
                return f.A
            f.advance = advance
        if saved is not None:
            r.step_index = d.step_index = saved['step']
            r._A[:] = saved['A']
            d.J[:] = saved['J']
            if not rank:
                f.step_index, f.A = d.step_index, np.array(saved['field'])
            for p, state in r.states.items():
                state.current = np.array(saved['states'][str(p)])
                r._adapters[p].A = np.array(saved['adapter'])
        yield d
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        r.close()
        assert ctx._dependents == 0


def snapshot(d):
    r = d.response
    assert d.step_index == r.step_index and (rank or d.field.step_index == d.step_index)
    return dict(step=d.step_index, A=r._A.tolist(), J=d.J.tolist(),
                field=None if rank else d.field.A.tolist(),
                adapter=next((a.A.tolist() for a in r._adapters.values()), None),
                states={str(p): s.current.tolist() for p, s in r.states.items()})


def update(d, fault=None):
    targets = []
    if not rank:
        f = d.field
        def restore(token):
            f.step_index, f.A = token
        targets.append(StepTarget('field', f, lambda: (f.step_index, f.A.copy()), restore))
    for p, state in d.response.states.items():
        state.fault = rank == 15 and fault in ('operation', 'rollback')
        def rollback(token, s=state):
            if fault == 'rollback' and rank == 3:
                raise ValueError('single LD rollback failure')
            s.current = token
        def release(token):
            if fault == 'release' and rank == 8:
                raise RuntimeError('single token release failure')
        targets.append(StepTarget(str(p), state, lambda s=state: s.current.copy(), rollback, release))
    try:
        d.step_protected(targets)
    except StepRecoveryError as exc:
        info = failure_info(exc)
        assert not info['retry_authorized']
        return agree((info, exc.errors, exc.rollback_errors))[0]
    return agree(None)


def checkpoint(root, d):
    data = snapshot(d)
    cap = cp.CheckpointCapability('synthetic/1', ('save', 'restore'), (d.response.context.solver_comm.size,))
    args = dict(states={str(p): cap for p in d.response.states}) if rank else dict(field=cap)
    compat = cp.check_checkpoint_compatibility(world, groups, **args)
    path = root / f'rank-{rank}.json'
    path.write_text(json.dumps(data, allow_nan=False), encoding='utf-8')
    files = dict(world.allgather((path.name, digest(path))))
    signature = dict(input='simulation', materials=['ld','td'], library='mock', field_grid=[1]*3, steps=4)
    if not rank:
        (root/'frames.json').write_text('[]', encoding='utf-8')
        files['frames.json'] = digest(root/'frames.json')
        manifest = dict(schema='salmonpy.native-direct/4', ranks=16, files=files, step=d.step_index,
                        compatibility=compat, signature=signature)
        (root/'complete.json').write_text(json.dumps(manifest), encoding='utf-8')
    world.Barrier()
    return dict(signature=signature, compatibility=compat, identity=None, step=2, field_step=2, stop_step=4), cap


def load(root, resume, cap, reject):
    key = '10' if rank < 6 else '20'
    live = cp.CheckpointState(states={key: {}}) if rank else cp.CheckpointState(field={})
    def stage():
        data = json.loads((root/f'rank-{rank}.json').read_text(encoding='utf-8'))
        if reject and rank == 12:
            raise ValueError('one bad candidate')
        return data
    target = cp.CheckpointTarget(cap, stage_restore=stage)
    args = dict(states={key: target}) if rank else dict(field=target)
    try:
        cp.restore_checkpoint(world, groups, live=live, saved=resume['compatibility'], **args)
    except cp.AtomicRestoreError as exc:
        info = failure_info(exc)
        assert (live.states[key] if rank else live.field) == {}
        assert agree(info)['state_preserved'] and not info['retry_authorized']
        return None
    agree('published')
    return live.states[key] if rank else live.field


def review(root, resume):
    from salmonpy.tests.test_research import proposal
    from unittest import TestCase
    project = root.parent/'research'
    research.prepare(project, task_id='research_gs_workflow', purpose='Synthetic recovery only')
    inputs = root.parent/'input.json'
    inputs.write_text('{}', encoding='utf-8')
    spec = proposal()
    spec['conditions'].update(stage='response', stage_purpose='Synthetic restart')
    spec['resources']['mpi_ranks'] = world.size
    spec['execution_budget'] = dict(resume_limit=1, retry_limit=1)
    staged = research.propose(project, spec, inputs=inputs)
    research.inspect(project)
    binding = dict(proposal_id=staged['id'], proposal_sha256=staged['sha256'])
    def reserve(name, kind, confirmed=False):
        attempts.reserve_planned_attempt(project, **binding, request_id=name, kind=kind,
                                         case_id='reference', require_confirmation=confirmed)
    def record(state):
        attempts.record_planned_transition(project, **binding, request_id='first',
                                           state=state, reference='simulation')
    def inspect(**changes):
        return research.review_checkpoint_resume(project, root, request_id='first',
            proposal_sha256=staged['sha256'], manifest_sha256=pin, resume=dict(resume, **changes))
    refused = TestCase().assertRaises
    pin = digest(root/'complete.json')
    reserve('first', 'initial')
    record('started')
    record('unknown')
    with refused(InputError):
        inspect()
    with refused(InputError):
        reserve('duplicate', 'resume')
    record('failed')
    damaged = root/'rank-12.json'
    original = damaged.read_bytes()
    damaged.write_bytes(original + b' ')
    with refused(InputError):
        inspect()
    damaged.write_bytes(original)
    for changes in (dict(step=1), dict(field_step=3), dict(stop_step=2),
                    dict(signature=dict(resume['signature'], input='different'))):
        with refused(InputError):
            inspect(**changes)
    candidate = inspect()
    assert candidate['resume_remaining'] == 1 and not candidate['execution_authorized']
    with refused(InputError):
        reserve('second', 'resume', True)
    reserve('second', 'resume')
    reserve('second', 'resume')
    with refused(InputError):
        reserve('duplicate', 'retry')
    status = research.status(project)
    assert status['attempt_budget']['resume']['used'] == 1 and not status['solver_started']
    return candidate['next_step']


def check_protocol():
    """Even with the same error code, one failed protocol query forbids retry."""
    from salmonpy.embedded_tddft import _checked_step_failure
    from salmonpy.errors import RuntimeFailure

    def query():
        if rank == 15:
            raise RuntimeError('synthetic protocol unavailable')
        return 1

    for hse in (False, True):
        state = SimpleNamespace(failed=False, lib=SimpleNamespace(
            sp_tddft_recovery_protocol=query, sp_fast_hse_recovery_protocol=query))
        try:
            _checked_step_failure(state, world, [(23, True)] * world.size, hse=hse)
        except RuntimeFailure as exc:
            assert agree((state.failed, failure_info(exc)['recovery'])) == (True, 'stop')
        else:
            raise AssertionError('missing collective refusal')


def run(ctx, mode, root):
    with session(ctx, mode) as baseline:
        expected = []
        for _ in range(4):
            assert update(baseline) is None
            expected.append(snapshot(baseline))
    assert any(expected[-1]['J'][0]) if not rank else any(next(iter(expected[-1]['states'].values())))
    with session(ctx, mode) as retired:
        info = update(retired, 'release')
        assert info['failure_class'] == 'coupled_release_failed' and retired.response.failed
    with session(ctx, mode) as d:
        assert update(d) is None
        info = update(d, 'operation')
        assert info['recovery'] == 'retry_step' and info['state_preserved'] and info['mpi_consistent']
        assert snapshot(d) == expected[0] and not d.response.failed
        assert update(d) is None
        assert snapshot(d) == expected[1]
        resume, cap = checkpoint(root, d)
        info = update(d, 'rollback')
        assert info['recovery'] == 'stop' and not info['state_preserved'] and d.response.failed
        try:
            update(d)
        except InputError:
            blocked = True
        else:
            blocked = False
        assert agree(blocked)
    # Avoid spinning 15 cores during single-writer ledger checks.
    import time
    verdict = None
    if rank == 0:
        try:
            verdict = review(root, resume)
        except Exception as exc:
            verdict = repr(exc)
    ready = world.Ibarrier()
    while not ready.Test():
        time.sleep(.02)
    verdict = world.bcast(verdict, root=0)
    assert verdict == 3, verdict
    assert load(root, resume, cap, True) is None
    with session(ctx, mode, load(root, resume, cap, False)) as restarted:
        for index in (2, 3):
            assert update(restarted) is None
            assert snapshot(restarted) == expected[index]
            assert restarted.J.tobytes() == np.array(expected[index]['J']).tobytes()
    world.Barrier()
    assert not world.Iprobe()
    if not rank:
        print(mode, 'PASS: 16 ranks, retry, rollback failure, ledger, staged restore, restart', flush=True)
    return expected


if __name__ == '__main__':
    if world.size != 16 or not __debug__:
        raise RuntimeError('requires 16 ranks and enabled assertions')
    import faulthandler
    if rank in (0, 3, 15):
        faulthandler.dump_traceback_later(70)
    check_protocol()
    with ParallelContext.create(world, plan) as context:
        traces = []
        for mode in ('checked', 'performance'):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(world.bcast(folder if not rank else None, root=0))/'checkpoint'
                if not rank:
                    root.mkdir()
                world.Barrier()
                traces.append(run(context, mode, root))
        assert json.dumps(traces[0], allow_nan=False) == json.dumps(traces[1], allow_nan=False)
    world.Barrier()
    if not rank:
        print('recovery MPI PASS: checked and performance equal', flush=True)

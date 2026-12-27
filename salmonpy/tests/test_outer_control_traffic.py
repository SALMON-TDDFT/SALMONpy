"""Communication schedule only. No MPI, solver, restore or checkpoint I/O."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from salmonpy.checkpointing import CheckpointSchedule
from salmonpy.stepping import StepRecoveryError, StepTarget, guarded_step, _vote


if __package__:
    from .test_direct_response import Domain
else:
    from test_direct_response import Domain


class ControlTraffic(unittest.TestCase):
    def test_loop_timing_only_on_report_writer(self):
        from concurrent.futures import ThreadPoolExecutor
        import numpy as np
        from salmonpy.examples.mpi_mixed_native import _loop_timing

        for seconds in ([0.], [0., 5.5, 2., 1.], [1., None, 0.], [None, None]):
            domain = Domain(len(seconds))
            calls = []
            def worker(rank):
                comm = domain.endpoint(rank)
                def gather(send, recv, root):
                    self.assertEqual(root, 0)
                    self.assertEqual((send.shape, send.dtype), ((1,), np.float64))
                    self.assertEqual(recv is None, rank != 0)
                    calls.append(rank)
                    domain.values[rank] = send[0]
                    domain.sync.wait()
                    if not rank:
                        recv[:] = domain.values
                comm.Gather = gather
                comm.allgather = comm.bcast = self.fail
                return _loop_timing(comm, seconds[rank], distributed_output=False)
            with ThreadPoolExecutor(domain.size) as pool:
                results = list(pool.map(worker, range(domain.size)))
            self.assertCountEqual(calls, range(domain.size))
            self.assertEqual(results[1:], [None]*(domain.size-1))
            self.assertEqual(results[0], dict(coupled_loop_seconds_by_rank=seconds,
                             coupled_loop_seconds_max=None if None in seconds else max(seconds)))

    def test_distributed_output_skips_loop_timing(self):
        from salmonpy.examples.mpi_mixed_native import _loop_timing
        for rank in (0, 1, 639999):
            comm = NS(rank=rank, size=640000, Gather=self.fail, allgather=self.fail, bcast=self.fail)
            self.assertIsNone(_loop_timing(comm, 1., distributed_output=True))

    def test_plan_blocks_drain_on_mismatch(self):
        from concurrent.futures import ThreadPoolExecutor
        from salmonpy.distributed import ParallelPlan, SolverGroup, _plan_blocks, _plan_differs

        def plan(ids):
            return ParallelPlan((SolverGroup('field', ids, role='field'),))

        ranks = tuple(i ^ 1 for i in range(70000))
        root = plan(ranks)
        self.assertEqual(len(list(_plan_blocks(root))), 2)
        self.assertEqual(len(list(_plan_blocks(plan(range(70000))))), 1)
        domain = Domain(4)
        plans = [root, plan(ranks), plan((0,)), plan(ranks[:-2] + ranks[-2:][::-1])]
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda i: _plan_differs(domain.endpoint(i), plans[i], None), range(4)))
        self.assertEqual(results, [False, False, True, True])

    def test_plan_location_in_late_block_and_compressed_range(self):
        from salmonpy.distributed import ParallelPlan, SolverGroup, _plan_blocks, _plan_differs
        from unittest.mock import Mock
        ranks = tuple(i ^ 1 for i in range(65536)) + tuple(range(65536, 70000))
        plan = ParallelPlan((SolverGroup('field', ranks, role='field'),))
        world = Mock(rank=69999)
        world.bcast.side_effect = _plan_blocks(plan)
        location = {}
        self.assertFalse(_plan_differs(world, plan, None, location))
        self.assertEqual(location, dict(field=0, writer=0, group=0, key=69999))
        other = ParallelPlan((SolverGroup('field', ranks[:-2] + ranks[-2:][::-1], role='field'),))
        world.bcast.side_effect = _plan_blocks(plan)
        self.assertTrue(_plan_differs(world, other, None))

    def test_plan_validation_and_encoding_only_on_root(self):
        from concurrent.futures import ThreadPoolExecutor
        from salmonpy import distributed as d

        groups = (d.SolverGroup('a', (3, 0), (9, 55)),
                  d.SolverGroup('b', (2,), (4,)),
                  d.SolverGroup('field', (4, 1), role='field'))
        mpi = NS(MAX='max', COMM_NULL=None, UNDEFINED=-1, Is_finalized=lambda: False)
        main = NS(current_thread=lambda: 1, main_thread=lambda: 1)
        for fault in (None, 'rank', 'point', 'malformed', 'reordered'):
            domain = Domain(5)
            splits = []
            plans = [d.ParallelPlan(groups) for _ in range(5)]
            if fault == 'rank':
                plans[0] = d.ParallelPlan((groups[0], d.SolverGroup('b', (0,), (4,)), groups[2]))
            if fault == 'point':
                plans[2] = d.ParallelPlan((groups[0], d.SolverGroup('b', (2,), (55,)), groups[2]))
            if fault == 'malformed':
                plans[3] = d.ParallelPlan((groups[0], None, groups[2]))
            if fault == 'reordered':
                plans[1] = d.ParallelPlan(groups[::-1])

            def worker(rank):
                world = domain.endpoint(rank)
                world.Is_inter = lambda: False
                world.Dup = lambda: world
                def split(color, key):
                    splits.append((rank, color, key))
                    return NS(rank=key)
                world.Split = split
                if fault:
                    reason = 'plans differ' if fault == 'reordered' else 'invalid parallel plan'
                    with self.assertRaisesRegex(ValueError, reason):
                        d.ParallelContext.create(world, plans[rank])
                    return
                context = d.ParallelContext.create(world, plans[rank])
                from salmonpy.checkpointing import _SaveTopology
                context.solver_comm.size = len(context.group.ranks)
                topology = _SaveTopology(context, world)
                self.assertEqual((topology.layout.points, topology.layout.slots), (3, 2))
                self.assertEqual(len(topology.rows), 3 if rank == 0 else 1)
                self.assertEqual(topology.owner['name'], context.group.name)
                return context.group_id, context.solver_comm.rank, context.field_group, context._writer_group

            with patch.dict('sys.modules', {'mpi4py': NS(MPI=mpi)}), patch.object(d, 'threading', main), \
                    patch.object(d.ParallelPlan, 'validate', autospec=True, side_effect=d.ParallelPlan.validate) as validate, \
                    patch.object(d, '_plan_blocks', wraps=d._plan_blocks) as encode, ThreadPoolExecutor(5) as pool:
                results = list(pool.map(worker, range(5)))
            if fault:
                self.assertFalse(splits)
            else:
                validate.assert_called_once_with(plans[0], 5)
                self.assertEqual(encode.call_count, 1)
                self.assertEqual(results, [(0, 1, 2, 0), (2, 1, 2, 0), (1, 0, 2, 0),
                                           (0, 0, 2, 0), (2, 0, 2, 0)])

    def test_common_and_mixed_timing(self):
        from concurrent.futures import ThreadPoolExecutor
        from salmonpy.distributed import ParallelPlan, SolverGroup
        from dataclasses import replace
        from salmonpy.material_response import ResponseSession
        from salmonpy.timing import crystal_default
        from salmonpy.coupled import CoupledStepper, NativeEHField, CoordinateEHField
        from salmonpy._point_timing import PointTiming

        plan = ParallelPlan((SolverGroup('a', (2, 0), (10, 90)),
                             SolverGroup('field', (1,), role='field'),
                             SolverGroup('b', (3,), (20, 40, 80))))
        for mixed in (False, True):
            leaders = Domain(3)
            solvers = [Domain(len(g.ranks)) for g in plan.groups]
            calls = {}
            expected = {p: (replace(crystal_default(.01), integrator='other') if mixed and p == 40 else crystal_default(.01)) for p in plan.point_ids}

            def collect(pair):
                gid, k = pair
                group = plan.groups[gid]
                comm = leaders.endpoint(gid)

                def gather(value):
                    calls[gid] = value
                    return comm.allgather(value)

                session = object.__new__(ResponseSession)
                session.context = NS(plan=plan, group=group, is_leader=k == 0,
                                     leaders=NS(Allreduce=comm.Allreduce, bcast=comm.bcast, allgather=gather),
                                     solver_comm=solvers[gid].endpoint(k))
                session.dt = .01
                session._field_contracts = None
                session.states = {p: NS(timing=expected[p]) for p in reversed(group.point_ids)}
                public = session.timing_records()
                session.context.field_group = 1
                field = object.__new__(NativeEHField) if gid == 1 else None
                if field is not None:
                    field.dt = .01
                return public, CoupledStepper._check_timing(session, field)

            with patch.dict('sys.modules', {'mpi4py': NS(MPI=NS(MAX='max'))}), ThreadPoolExecutor(4) as pool:
                results = list(pool.map(collect, [(0, 0), (0, 1), (1, 0), (2, 0)]))
            for result, timing in results:
                self.assertEqual(result, {p: spec.to_dict() for p, spec in expected.items()})
                compact = timing['matter']
                self.assertIsInstance(compact, PointTiming)
                self.assertEqual(compact.groups is None, not mixed)
                stepper = object.__new__(CoupledStepper)
                stepper.timing = timing
                for cls in (NativeEHField, CoordinateEHField):
                    field = object.__new__(cls)
                    field.manifest = {'time_coupling': timing}
                    output = field._output_manifest()
                    self.assertEqual(output['time_coupling']['matter'], result)
                    self.assertIs(timing['matter'], compact)
                self.assertIs(field.manifest['time_coupling'], stepper.timing)
                self.assertEqual(stepper.timing['matter'], result)
                stepper.timing['matter'][10]['inputs']['A']['lag'] = 77
                self.assertNotEqual(stepper.timing['matter'][90]['inputs']['A']['lag'], 77)
                self.assertEqual(compact.expand(), result)
                self.assertIsNot(result[10], result[90])
            if mixed:
                self.assertIsNone(calls[0])
                self.assertIsNone(calls[1])
                self.assertEqual(calls[2][1], [0, 1, 0])
            else:
                self.assertEqual(calls, {})

    def schedule(self, **kwargs):
        comm = Mock(spec=["rank", "allgather", "bcast"], rank=0)
        comm.allgather.side_effect = lambda item: [item, item]
        comm.bcast.side_effect = lambda item, root: item
        schedule = CheckpointSchedule(comm=comm, interval_steps=3, **kwargs)
        comm.reset_mock()
        return schedule, comm

    def test_mixed_default_schedule(self):
        from salmonpy.examples._field_history import checkpoint_schedule
        def make(total, replay=False, **options):
            comm = Mock(spec=["rank", "allgather", "bcast"], rank=0)
            comm.allgather.side_effect = lambda value: [value]*4
            comm.bcast.side_effect = lambda value, root: value
            args = NS(steps=total, checkpoint_interval_steps=None, checkpoint_interval_seconds=None,
                      stop_after_seconds=None, save_at=None, no_default_checkpoint=False, no_checkpoint_history=False)
            vars(args).update(options)
            schedule = checkpoint_schedule(args, comm, None, replay=replay)
            comm.reset_mock()
            return schedule

        for total, start, expected in ((1, 0, [1]), (3, 0, [1,2,3]), (100, 0, [25,50,75,100]),
                                       (101, 0, [25,50,75,100]), (101, 47, [50,75,100]),
                                       (7, 0, [1,2,3,4,5,6,7]), (11, 0, [2,4,6,8,10]),
                                       (100, 47, [50,75,100]),
                                       (100, 50, [75,100])):
            schedule = make(total, quarter_checkpoint=True)
            if start:
                schedule._align_accepted_steps(start)
            saves = []
            for step in range(start+1, total+1):
                schedule._after_synchronized_step(step, saves.append)
                self.assertEqual(schedule.comm.bcast.call_count, len(saves))
                self.assertEqual(schedule.comm.allgather.call_count, 2*len(saves))
            self.assertEqual(saves, expected)
        from salmonpy.examples._field_history import periodic_checkpoint
        disabled = make(100)
        self.assertFalse(periodic_checkpoint(disabled))
        save = Mock()
        for step in range(1, 101):
            self.assertFalse(disabled._after_synchronized_step(step, save))
        save.assert_not_called()
        disabled.comm.allgather.assert_not_called()
        disabled.comm.bcast.assert_not_called()
        self.assertFalse(periodic_checkpoint(make(100, no_checkpoint_history=True)))
        self.assertTrue(periodic_checkpoint(make(100, stop_after_seconds=10)))
        self.assertTrue(periodic_checkpoint(make(100, checkpoint_interval_steps=8)))
        state_only = make(100, no_checkpoint_history=True, quarter_checkpoint=True)
        self.assertFalse(state_only.record_history)
        self.assertEqual(state_only.interval_steps, 25)
        self.assertTrue(make(100).record_history)
        for option in (dict(save_at=30), dict(direct_save_at=30), dict(replay=True),
                       dict(no_default_checkpoint=True), dict(checkpoint_interval_seconds=12),
                       dict(stop_after_seconds=30)):
            self.assertIsNone(make(100, **option).interval_steps)
        self.assertEqual(make(100, checkpoint_interval_steps=7).interval_steps, 7)
        both = make(100, checkpoint_interval_steps=9, checkpoint_interval_seconds=20,
                    no_default_checkpoint=True)
        self.assertEqual((both.interval_steps, both.interval_seconds), (9, 20))
        with self.assertRaises(ValueError):
            make(100, checkpoint_interval_steps=0)

    def test_explicit_checkpoint_answers(self):
        import argparse
        import contextlib
        import io
        from salmonpy.examples.checkpoint_preflight import add_confirmation, prompt, validate_confirmation

        parser = argparse.ArgumentParser()
        add_confirmation(parser)
        parser.set_defaults(save_at=None, quarter_checkpoint=False)
        parser.add_argument('--checkpoint-interval-steps', type=int)
        parser.add_argument('--checkpoint-interval-seconds', type=float)
        parser.add_argument('--stop-after-seconds', type=float)
        # JSON defaults cannot supply required command-line confirmations.
        parser.set_defaults(confirm_checkpoint='no', confirm_timed_checkpoint='no')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args([])

        def answers(*entries):
            values = iter(entries)
            return parser.parse_args(prompt(lambda question: next(values), non_pjm=True))

        disabled = answers('no', 'no')
        validate_confirmation(disabled)
        disabled.direct_save_at = 5
        with self.assertRaisesRegex(ValueError, 'confirm-checkpoint'):
            validate_confirmation(disabled)
        steps = answers('yes', 'no', '10', '3600', '200', '100')
        validate_confirmation(steps)
        steps.job_limit_seconds = None
        with self.assertRaisesRegex(ValueError, 'job-limit'):
            validate_confirmation(steps)
        steps.checkpoint_interval_seconds = 60
        with self.assertRaisesRegex(ValueError, 'confirm-timed'):
            validate_confirmation(steps)
        for mode in ('yes', 'no'):
            args = answers('yes', 'yes', mode, '3299', '3600', '200', '100')
            validate_confirmation(args)
            self.assertEqual(args.stop_after_seconds is not None, mode == 'yes')
            for limit in (None, 3599, 3300, float('inf')):
                args.job_limit_seconds = limit
                with self.assertRaises(ValueError):
                    validate_confirmation(args)
        for invalid in (('',), ('no', 'yes'), ('yes', 'no', '0'),
                        ('yes', 'yes', 'no', '3300', '3600', '200', '100'),
                        ('yes', 'yes', 'yes', '100', '3600', '200', 'nan')):
            with self.assertRaises(ValueError):
                answers(*invalid)

    def test_direct_repartition_requires_opt_in_and_unchanged_budget(self):
        from salmonpy.examples.checkpoint_preflight import validate_confirmation
        options = NS(checkpoint_repartition=True, save_at=None, resume=None,
                     checkpoint_interval_seconds=None, stop_after_seconds=None,
                     quarter_checkpoint=False, checkpoint_interval_steps=None,
                     confirm_checkpoint='no', confirm_timed_checkpoint='no')
        with self.assertRaisesRegex(ValueError, 'requires direct'):
            validate_confirmation(options)
        options.resume = 'direct'
        validate_confirmation(options)
        options.direct_resume = None
        with self.assertRaisesRegex(ValueError, 'replay'):
            validate_confirmation(options, replay=True)
        options.resume = None
        options.direct_resume = 'direct'
        validate_confirmation(options)
        options.direct_save_at = 5
        with self.assertRaisesRegex(ValueError, 'confirm-checkpoint'):
            validate_confirmation(options)
        options.confirm_checkpoint = 'yes'
        options.non_pjm, options.job_script = True, None
        options.job_limit_seconds = 60
        options.checkpoint_margin_seconds = options.checkpoint_save_seconds = 10
        validate_confirmation(options)
        options.checkpoint_interval_seconds = 40
        options.confirm_timed_checkpoint = 'yes'
        with self.assertRaises(ValueError):
            validate_confirmation(options)
        options.checkpoint_interval_seconds = 39
        validate_confirmation(options)

    def test_repartition_policy_must_match(self):
        comm = NS(allgather=lambda item: [item, (item[0][:-1], None)])
        with self.assertRaisesRegex(ValueError, 'must match'):
            CheckpointSchedule(comm=comm, repartition=True)

    def test_driver_signature_is_layout_independent_and_binds_assets(self):
        from salmonpy.examples._direct_checkpoint import DirectCheckpoints
        from salmonpy import _coupled_checkpoint as cp
        coupled = NS(_timing={'dt': 1})
        signature = dict(field_grid=[1, 1, 1], steps=7, assets={'a': 'sha'})
        legacy = DirectCheckpoints(None, coupled, signature, False)
        self.assertIs(legacy._signature(True), signature)
        direct = DirectCheckpoints(None, coupled, signature, True)
        with patch.object(cp, 'subcycled_signature', side_effect=lambda w, c, **kw: c._timing):
            before = direct._signature(True)
            signature['field_grid'] = [2, 1, 1]
            self.assertEqual(before, direct._signature(False))
            signature['assets']['a'] = 'changed'
            self.assertNotEqual(before, direct._signature(False))
        self.assertEqual(coupled._timing, {'dt': 1})

    def test_single_step_driver_history(self):
        import numpy as np
        from salmonpy.examples._direct_checkpoint import RepartitionStepper
        from salmonpy.coupled import NativeEHField
        context = NS(group=NS(role='field'), plan=NS(point_ids=(1, 2)))
        for rows in (None, np.array([1]), np.array([], dtype=int)):
            field = object.__new__(NativeEHField)
            field.context, field.current_rows = context, rows
            field.closed = field.failed = False
            field.dt, field.step_index = 1., 0
            field.point_ids = context.plan.point_ids
            field.E = np.arange(6.).reshape(2, 3)
            response = NS(context=context, _owned_rows=rows, dt=1., step_index=0,
                          closed=False, failed=False, agree=self.assertIsNone)
            with patch.object(RepartitionStepper, '_check_timing', return_value={'dt': 1.}), patch(
                    'salmonpy.coupled._setup_current_routing', return_value=False):
                driver = RepartitionStepper(response, field)
            driver.step_index = 2
            driver.J[:] = -0.
            data = driver.export_history()
            def prepare():
                return driver._prepare_history(data, response_step=2, field_step=2)
            _, j, previous, e = prepare()
            self.assertEqual(j.tobytes(), driver.J.tobytes())
            self.assertIsNone(previous)
            np.testing.assert_array_equal(e, field.E if rows is None else field.E[rows])
            data['initial_E'] = [[float('nan'), 0., 0.]]
            with self.assertRaisesRegex(ValueError, 'invalid checkpoint vector'):
                prepare()

    def test_json_cannot_supply_job_confirmation(self):
        import argparse
        from salmonpy.examples import _inputs
        from salmonpy.examples.checkpoint_preflight import add_confirmation
        for key in ('checkpoint_repartition', 'non_pjm', 'job_script', 'job_limit_seconds', 'checkpoint_save_seconds',
                    'checkpoint_margin_seconds', 'confirm_checkpoint', 'confirm_timed_checkpoint',
                    'checkpoint_interval_seconds', 'stop_after_seconds', 'checkpoint_clock_steps'):
            parser = argparse.ArgumentParser()
            add_confirmation(parser)
            for name in ('checkpoint-interval-seconds', 'stop-after-seconds', 'checkpoint-clock-steps'):
                parser.add_argument('--' + name)
            document = {'parameters': {'cli': {key: True}}}
            with patch.object(_inputs, 'read_example', return_value=document), self.assertRaisesRegex(
                    ValueError, 'explicit CLI'):
                _inputs.example_args(parser, 'mpi_mixed_native', [])

    def test_pjm_checkpoint_preflight(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from salmonpy.examples.checkpoint_preflight import pjm_limit, prompt
        with TemporaryDirectory() as folder:
            script = Path(folder) / 'job.sh'
            header = '#!/bin/sh\n#PJM -L "node=4"\n'
            directive = '#PJM -L "elapse={}" # limit\n'
            for value, expected in [('30', 30), ('10:00', 600), ('1:00:00', 3600)]:
                script.write_text(header + directive.format(value) + 'exit 99\n', encoding='utf-8')
                self.assertEqual(pjm_limit(script), expected)
            def timed(limit, seconds):
                answers = iter(['yes', 'yes', 'yes', seconds, limit, '200', '100'])
                return prompt(lambda _: next(answers), job_script=script)
            self.assertIn('--stop-after-seconds', timed('3600', '3299'))
            with self.assertRaisesRegex(ValueError, 'job-script'):
                prompt(lambda _: 'yes')
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                timed('7200', '3299')
            with self.assertRaisesRegex(ValueError, 'below'):
                timed('3600', '3300')
            for invalid in ('', directive.format('0'), directive.format('1:60'),
                            directive.format('$LIMIT'), directive.format('10') * 2,
                            'echo start\n' + directive.format('20'),
                            '#SBATCH --time=01:00:00\n' + directive.format('10')):
                script.write_text(header + invalid, encoding='utf-8')
                with self.assertRaises(ValueError):
                    pjm_limit(script)
            with self.assertRaises(FileNotFoundError):
                timed_path = Path(folder) / 'absent'
                pjm_limit(timed_path)

    def test_scaling_forwards_explicit_answers(self):
        from tempfile import TemporaryDirectory
        from tools import test_mixed_scaling as scaling
        with TemporaryDirectory() as tmp:
            argv = ['scaling', 'build', 'runtime', 'bundle', tmp + '/output',
                    '--launcher', 'stub', '--rank-budget', '4', '--memory-budget-gib', '1',
                    '--confirm-checkpoint', 'no', '--confirm-timed-checkpoint', 'no']
            with patch.object(scaling.sys, 'argv', argv), patch.object(
                    scaling.subprocess, 'run', side_effect=RuntimeError('mock launch')) as run:
                with self.assertRaisesRegex(RuntimeError, 'mock launch'):
                    scaling.main()
            command = run.call_args.args[0]
            for option in ('--confirm-checkpoint', '--confirm-timed-checkpoint'):
                self.assertEqual(command[command.index(option)+1], 'no')

    def test_checkpoint_advice(self):
        import io
        from salmonpy.distributed import ParallelPlan
        from salmonpy.examples._field_history import checkpoint_advice
        with patch('sys.stderr', new_callable=io.StringIO) as output:
            checkpoint_advice(NS(rank=0), None, enabled=False)
            checkpoint_advice(NS(rank=1), None, enabled=True)
            self.assertEqual(output.getvalue(), '')
            for ranks in (4000, 12000, 40000):
                fields = 1024 if ranks == 40000 else 96 if ranks == 4000 else 288
                plan = ParallelPlan.regular(field_ranks=fields, material_groups=(ranks-fields)//64,
                                            ranks_per_group=64, points_per_group=8)
                checkpoint_advice(NS(rank=0, size=ranks), plan, enabled=True)
                line = output.getvalue().splitlines()[-1]
                self.assertEqual('WARNING' in line, ranks >= 12000)
                self.assertIn(f'{ranks//4} nodes', line)
                self.assertIn('verification', line)
            self.assertIn('335.708 GB', line)
            self.assertIn('782 pack inodes', line)

    def test_schedule_initialization_agreement(self):
        from concurrent.futures import ThreadPoolExecutor
        from salmonpy.errors import InputError
        base = dict(interval_steps=10, interval_seconds=2, stop_after_seconds=60,
                    initial_step=0, record_history=True, clock_check_steps=3, final_step=100)

        def worker(rank):
            endpoint = domain.endpoint(rank)
            comm = NS(rank=rank, size=domain.size, bcast=endpoint.bcast,
                      Allreduce=endpoint.Allreduce, allgather=self.fail)
            options = dict(base, **changes.get(rank, {}))
            try:
                CheckpointSchedule(comm=comm, **options)
            except InputError as exc:
                return str(exc)

        with ThreadPoolExecutor(7) as pool:
            cases = [({6: {key: value}}, 'schedules must match') for key, value in
                     zip(base, (11, 2.25, 61, 1, False, 4, 101))]
            cases.extend([
                ({1: dict(interval_seconds=2.0), 4: dict(started_at=-1)}, None),
                ({0: dict(interval_steps=0)}, 'rank=0: interval_steps'),
                ({r: dict(job_limit_seconds=90, checkpoint_margin_seconds=10,
                          job_limit_reader=(lambda: 89) if r == 0 else self.fail)
                  for r in range(7)}, 'rank=0: PJM elapse differs'),
                ({3: dict(job_limit_seconds=90, checkpoint_margin_seconds=10)}, 'schedules must match'),
                ({r: dict(job_limit_seconds=90 + int(r == 3), checkpoint_margin_seconds=10)
                  for r in range(7)}, 'schedules must match'),
                ({1: dict(final_step=99), 5: dict(clock_check_steps=0)}, 'rank=5: clock_check_steps'),
                ({2: dict(record_history=1), 6: dict(interval_seconds=float('nan'))}, 'rank=2: record_history'),
            ])
            for changes, expected in cases:
                domain = Domain(7)
                reasons = list(pool.map(worker, range(domain.size)))
                self.assertEqual(len(set(reasons)), 1)
                self.assertEqual(domain.trace.count('schedule-init'), domain.size)
                if expected is None:
                    self.assertEqual(reasons, [None]*domain.size)
                    self.assertEqual(domain.trace.count('collective'), domain.size)
                else:
                    self.assertIn(expected, reasons[0])

    def test_schedule_initialization_scale(self):
        sizes = []
        def reduce(local, total):
            sizes.append(local.itemsize*len(local))
            total[:] = local
        comm = NS(rank=0, size=640000, Allreduce=reduce, allgather=self.fail,
                  bcast=Mock(side_effect=lambda value, root: value))
        CheckpointSchedule(comm=comm, interval_steps=10)
        self.assertEqual(sizes, [24])
        self.assertEqual(comm.bcast.call_count, 1)
        self.assertEqual(len(comm.bcast.call_args.args[0]), 7)

    def test_fixed_size_save_votes(self):
        from concurrent.futures import ThreadPoolExecutor
        from salmonpy.errors import InputError, RuntimeFailure

        for failures in ((), (0,), (6,), (4, 6), (2, 5, 6), tuple(range(7))):
            domain = Domain(7)
            def worker(rank):
                endpoint = domain.endpoint(rank)
                # The mock broadcast uses its own allgather internally.
                comm = NS(rank=rank, size=7, bcast=endpoint.bcast, Allreduce=endpoint.Allreduce,
                          allgather=endpoint.allgather)
                schedule = CheckpointSchedule(comm=comm, interval_steps=2)
                comm.allgather = lambda *_: self.fail('per-save allgather')
                saved = []
                def save(step):
                    if rank in failures:
                        raise OSError(f'disk {rank}')
                self.assertFalse(schedule._after_synchronized_step(1, self.fail))
                broadcast = comm.bcast
                def checked_bcast(value, root):
                    import pickle
                    pickle.dumps(value)
                    return broadcast(value, root=root)
                comm.bcast = checked_bcast
                with self.assertRaisesRegex(InputError, 'nondecreasing integer'):
                    schedule.after_step((lambda: None) if rank == 0 else 2, self.fail)
                with self.assertRaisesRegex(InputError, 'step differs'):
                    schedule.after_step(3 if rank == 5 else 2, self.fail)
                self.assertIsNone(schedule.last_saved_step)
                if failures:
                    with self.assertRaisesRegex(RuntimeFailure, f'rank={failures[0]}: OSError: disk {failures[0]}'):
                        schedule.after_step(2, save)
                    self.assertIsNone(schedule.last_saved_step)
                self.assertFalse(schedule.after_step(2, saved.append))
                self.assertEqual(saved, [2])
                self.assertEqual(schedule.last_saved_step, 2)

            with ThreadPoolExecutor(domain.size) as pool:
                list(pool.map(worker, range(domain.size)))
            votes = domain.trace.count('schedule-sum')
            if not failures:
                self.assertEqual(votes, 3*domain.size)
            elif len(failures) in (1, domain.size):
                self.assertEqual(votes, 5*domain.size)
            else:
                self.assertLessEqual(votes, 8*domain.size)

    def test_no_world_calls_between_saves(self):
        schedule, comm = self.schedule()
        saved = []
        for i in range(1, 8):
            self.assertFalse(schedule._after_synchronized_step(i, saved.append))
            self.assertEqual(comm.bcast.call_count, i // 3)
            self.assertEqual(comm.allgather.call_count, 2 * (i // 3))
        self.assertEqual(saved, [3, 6])

    def test_clock_still_consults_root(self):
        for mode in ("interval_seconds", "stop_after_seconds"):
            schedule, comm = self.schedule(**{mode: 10000})
            self.assertFalse(schedule._after_synchronized_step(1, self.fail))
            self.assertEqual(comm.bcast.call_count, 1)

    def test_sparse_clock_on_mock_ranks(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import local
        from salmonpy.examples._field_history import checkpoint_schedule
        domain = Domain(4)
        clock = local()
        def now():
            self.assertEqual(clock.rank, 0)
            return float(clock.step)
        def worker(rank):
            clock.rank, clock.step = rank, 0
            comm = domain.endpoint(rank)
            polls, saved = [], []
            broadcast = comm.bcast
            def poll(value, root):
                polls.append((clock.step, root))
                return broadcast(value, root)
            comm.bcast = poll
            args = NS(steps=10, checkpoint_interval_steps=None, checkpoint_interval_seconds=3.5,
                      stop_after_seconds=9, checkpoint_clock_steps=4, no_checkpoint_history=False,
                      save_at=None)
            schedule = checkpoint_schedule(args, comm, 0.)
            def save(step):
                if rank == 2 and step == 4:
                    raise OSError('synthetic failure')
            for step in range(1, 11):
                clock.step = step
                if step == 4:
                    with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
                        schedule._after_synchronized_step(step, save)
                    self.assertIsNone(schedule.last_saved_step)
                stopped = schedule._after_synchronized_step(step, saved.append)
                self.assertEqual(stopped, step == 10)
            return polls, saved
        with patch('salmonpy.checkpointing.time', NS(monotonic=now)), ThreadPoolExecutor(4) as pool:
            results = list(pool.map(worker, range(4)))
        self.assertEqual(results, [([(0, 0), (1, 0), (4, 0), (4, 2), (4, 0), (8, 0), (10, 0)], [4, 8, 10])]*4)

    def test_remaining_checkpoint_budget_on_mock_ranks(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import local
        from salmonpy.examples._field_history import checkpoint_schedule
        clock = local()

        def now():
            self.assertEqual(clock.rank, 0)
            return clock.seconds

        def worker(rank):
            clock.rank, clock.seconds = rank, 0.
            comm = domain.endpoint(rank)
            broadcasts, saves = [], []
            broadcast = comm.bcast

            def poll(value, root):
                broadcasts.append(root)
                return broadcast(value, root)

            def save(step):
                saves.append(step)
                clock.seconds += 12.

            comm.bcast = poll
            args = NS(steps=4, checkpoint_interval_steps=None, checkpoint_interval_seconds=20.,
                      stop_after_seconds=55., checkpoint_clock_steps=1, no_checkpoint_history=False,
                      save_at=None, job_limit_seconds=65., checkpoint_margin_seconds=5.)
            schedule = checkpoint_schedule(args, comm, 0.)
            for step, seconds in ((1, 20.), (2, 33.), (3, 53.)):
                clock.seconds = seconds
                self.assertFalse(schedule._after_synchronized_step(step, save))
            self.assertEqual(saves, [1])
            if rank == 0:
                self.assertIn('remaining=12.000s required>17.000s', schedule.skipped_save_reason)
            clock.seconds = 56.
            with self.assertRaisesRegex(ValueError, 'insufficient time for final checkpoint'):
                schedule._after_synchronized_step(4, save)
            self.assertEqual(saves, [1])
            self.assertEqual(schedule.last_saved_step, 1)
            self.assertFalse(schedule.stopped)
            self.assertEqual(broadcasts, [0]*5)  # setup and four clock polls

        domain = Domain(4)
        with patch('salmonpy.checkpointing.time', NS(monotonic=now)), ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))

    def test_no_step_votes_after_budget_exhaustion(self):
        from concurrent.futures import ThreadPoolExecutor
        domain = Domain(4)

        def worker(rank):
            comm = domain.endpoint(rank)
            comm.bcast = Mock(wraps=comm.bcast)
            schedule = CheckpointSchedule(comm=comm, started_at=0., interval_steps=10,
                interval_seconds=80., clock_check_steps=100, job_limit_seconds=100.,
                checkpoint_margin_seconds=3., checkpoint_save_seconds=2.)
            for step in range(1, 31):
                schedule._after_synchronized_step(step, self.fail)
            self.assertIsNone(schedule.last_saved_step)
            self.assertEqual(comm.bcast.call_count, 3)  # setup, first step, step 10

        ticks = iter([0., 1., 96.])
        with patch('salmonpy.checkpointing.time', NS(monotonic=lambda: next(ticks))), ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))

    def test_protect_final_save_window(self):
        from concurrent.futures import ThreadPoolExecutor
        domain = Domain(4)

        def worker(rank):
            schedule = CheckpointSchedule(comm=domain.endpoint(rank), interval_seconds=80.,
                stop_after_seconds=85., job_limit_seconds=100., checkpoint_margin_seconds=4.,
                checkpoint_save_seconds=10.)
            saves = []
            self.assertFalse(schedule._after_synchronized_step(1, saves.append))
            self.assertTrue(schedule._after_synchronized_step(2, saves.append))
            self.assertEqual(saves, [2])

        ticks = iter([0., 80., 85., 95.])
        with patch('salmonpy.checkpointing.time', NS(monotonic=lambda: next(ticks))), ThreadPoolExecutor(4) as pool:
            list(pool.map(worker, range(4)))

    def test_step_only_budget(self):
        from salmonpy.examples._field_history import checkpoint_schedule
        for options in (dict(quarter_checkpoint=True), dict(checkpoint_interval_steps=10),
                        dict(direct_save_at=10), dict(save_at=10),
                        dict(checkpoint_interval_steps=7, direct_save_at=10)):
            args = NS(steps=40, checkpoint_interval_steps=None, checkpoint_interval_seconds=None,
                      stop_after_seconds=None, save_at=None, no_checkpoint_history=False,
                      job_limit_seconds=100., checkpoint_save_seconds=10., checkpoint_margin_seconds=4.)
            vars(args).update(options)
            ticks = iter([0., 86.])
            with patch('salmonpy.checkpointing.time', NS(monotonic=lambda: next(ticks))):
                schedule = checkpoint_schedule(args, None, None)
                if schedule._final_save:
                    with self.assertRaisesRegex(ValueError, 'insufficient time'):
                        schedule._after_synchronized_step(10, self.fail)
                else:
                    self.assertFalse(schedule._after_synchronized_step(10, self.fail))
                    self.assertTrue(schedule._periodic_disabled)

    def test_final_checkpoint_takes_priority(self):
        for remaining in (5, 6, 10, 11):
            ticks = iter([0., 100. - remaining, 100. - remaining])
            with patch('salmonpy.checkpointing.time', NS(monotonic=lambda: next(ticks))):
                schedule = CheckpointSchedule(interval_seconds=20., final_step=2, final_save=True,
                                              job_limit_seconds=100., checkpoint_margin_seconds=5.)
                if remaining == 5:
                    with self.assertRaisesRegex(ValueError, 'insufficient time'):
                        schedule._after_synchronized_step(2, self.fail)
                else:
                    saves = []
                    self.assertFalse(schedule._after_synchronized_step(2, saves.append))
                    self.assertEqual(saves, [])

    def test_clock_stride_boundaries(self):
        schedule, comm = self.schedule(interval_seconds=1e9, clock_check_steps=4, final_step=11)
        schedule._align_accepted_steps(4)
        saves, polls = [], []
        for step in range(5, 12):
            schedule._after_synchronized_step(step, saves.append)
            if len(polls) < comm.bcast.call_count:
                polls.append(step)
        self.assertEqual(saves, [6, 9])
        self.assertEqual(polls, [5, 6, 8, 9, 11])
        for stride in (True, 0, -1, 2.5):
            with self.assertRaisesRegex(ValueError, 'clock_check_steps'):
                self.schedule(clock_check_steps=stride)
        comm = Mock(spec=["rank", "allgather", "bcast"], rank=0)
        comm.allgather.side_effect = lambda item: [item, (item[0][:-2]+(5, 11), None)]
        with self.assertRaisesRegex(ValueError, 'must match'):
            CheckpointSchedule(comm=comm, interval_seconds=1, clock_check_steps=4, final_step=11)

    def test_clock_stride_scale(self):
        for stride, expected in ((1, 10000), (10, 1001), (100, 101)):
            comm = Mock(spec=["rank", "allgather", "bcast"], rank=0)
            comm.allgather.side_effect = lambda value: [value]
            comm.bcast.side_effect = lambda value, root: value
            schedule = CheckpointSchedule(comm=comm, interval_seconds=1e9,
                                          clock_check_steps=stride, final_step=10000)
            for step in range(1, 10001):
                schedule._after_synchronized_step(step, self.fail)
            self.assertEqual(comm.bcast.call_count, expected)
            self.assertEqual(comm.allgather.call_count, 1)

    def test_failed_save_is_retryable(self):
        schedule, comm = self.schedule(initial_step=47)
        schedule._after_synchronized_step(49, self.fail)
        comm.bcast.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "failed"):
            schedule._after_synchronized_step(50, Mock(side_effect=OSError("failed")))
        saved = []
        schedule._after_synchronized_step(50, saved.append)
        self.assertEqual(saved, [50])
        self.assertEqual(comm.bcast.call_count, 2)

    def context(self):
        solver = Mock()
        solver.gather.side_effect = lambda row, root: [row, row]
        solver.bcast.side_effect = lambda row, root: row
        leaders = Mock(spec=["allgather"])
        leaders.allgather.side_effect = lambda row: [row]
        return NS(solver_comm=solver, leaders=leaders, is_leader=True)

    def test_one_admission_round_and_sparse_votes(self):
        ctx = self.context()
        target = StepTarget("test", object(), lambda: None, self.fail)
        self.assertEqual(guarded_step(lambda: 7, [target], context=ctx), 7)
        calls = ctx.leaders.allgather.call_args_list
        self.assertEqual(len(calls), 4)  # admission, capture, operation, release
        self.assertEqual(calls[0].args[0], ((), False, 2, 1))
        self.assertEqual([c.args[0] for c in calls[1:]], [(), (), ()])
        ctx.solver_comm.allgather.assert_not_called()

    def test_remote_order_mismatch_stops_before_capture(self):
        ctx = self.context()
        ctx.leaders.allgather.side_effect = lambda row: [row, ((), True, 3, 2)]
        target = StepTarget("test", object(), self.fail, self.fail)
        with self.assertRaises(StepRecoveryError) as exc:
            guarded_step(self.fail, [target], context=ctx)
        self.assertEqual(exc.exception.phase, "admission")
        self.assertEqual(len(exc.exception.errors), 3)

    def test_slot_padding_and_failure_order(self):
        ctx = self.context()
        ctx.leaders.allgather.side_effect = lambda row: [row, ((), False, 1, 2)] if row else [(), ()]
        guarded_step(lambda: None, [], context=ctx)
        self.assertEqual(ctx.leaders.allgather.call_count, 6)
        ctx.solver_comm.gather.side_effect = lambda row, root: [None, row]
        ctx.leaders.allgather.side_effect = lambda row: [("first",), row, ("last",)]
        self.assertEqual(_vote(ctx, "middle"), ("first", "middle", "last"))

    def test_nonleader_never_joins_outer_vote(self):
        ctx = self.context()
        ctx.is_leader = False
        ctx.solver_comm.bcast.side_effect = [((), 1), (), (), ()]
        guarded_step(lambda: None, [], context=ctx)
        ctx.leaders.allgather.assert_not_called()

    def test_typed_leaders_only_request_details_on_failure(self):
        from salmonpy.material_response import ResponseSession
        ctx = self.context()
        ctx.solver_comm.allgather.side_effect = lambda x: [x]
        ctx.leaders = Mock()
        session = object.__new__(ResponseSession)
        session.context = ctx
        summaries = []

        def reduce(local, result, op):
            summaries.append(tuple(local))
            result[:] = local
            self.assertEqual(op, "max")

        ctx.leaders.Allreduce.side_effect = reduce
        with patch.dict("sys.modules", {"mpi4py": NS(MPI=NS(MAX="max"))}):
            session.agree(None)
            guarded_step(lambda: None, [StepTarget("test", object(), lambda: None, self.fail)],
                         context=ctx)
            self.assertEqual(summaries, [(0, 0), (0, 1), (0, 0), (0, 0), (0, 0)])
            ctx.leaders.allgather.assert_not_called()
            ctx.leaders.allgather.return_value = [None, "failure"]
            with self.assertRaisesRegex(ValueError, "failure"):
                session.agree("failure")
            self.assertEqual(summaries[-1], (1, 0))

    def test_typed_remote_failure_and_larger_group(self):
        ctx = self.context()
        ctx.leaders = Mock()
        def reduce(local, result, op):
            result[0] = 1
            result[1] = 4
        ctx.leaders.Allreduce.side_effect = reduce
        ctx.leaders.allgather.return_value = [((), False, 2, 0), (("invalid",), False, 1, 4)]
        with patch.dict("sys.modules", {"mpi4py": NS(MPI=NS(MAX="max"))}):
            with self.assertRaises(StepRecoveryError) as exc:
                guarded_step(self.fail, [], context=ctx)
        self.assertEqual(exc.exception.errors, ("invalid",))

    def test_single_plan_broadcast_and_collective_rejection(self):
        from salmonpy.distributed import ParallelContext, ParallelPlan, SolverGroup, _plan_blocks
        plan = ParallelPlan((SolverGroup("field", (1,), role="field"),
                             SolverGroup("mat", (0, 2), (10,))))
        other = ParallelPlan((plan.groups[0], SolverGroup("mat", (2, 0), (10,))))
        world = Mock(rank=2, size=3)
        world.Is_inter.return_value = False
        world.bcast.return_value = next(_plan_blocks(plan))
        mpi = NS(MAX="max", COMM_NULL=None, UNDEFINED=-1, Is_finalized=lambda: False)

        def reduce(local, result, op):
            result[:] = local

        world.Allreduce.side_effect = reduce
        with patch.dict("sys.modules", {"mpi4py": NS(MPI=mpi)}):
            context = ParallelContext.create(world, plan)
            self.assertFalse(context.is_leader)
            world.bcast.assert_called_once_with(None, root=0)
            world.allgather.assert_not_called()
            world.Split.reset_mock()
            world.allgather.side_effect = lambda row: [(None, False)] * 2 + [row]
            with self.assertRaisesRegex(ValueError, "plans differ"):
                ParallelContext.create(world, other)
            with self.assertRaisesRegex(ValueError, "invalid parallel plan"):
                ParallelContext.create(world, ParallelPlan((plan.groups[0],)))
            world.Split.assert_not_called()

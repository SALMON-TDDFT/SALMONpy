"""Manual synthetic MPI broker checks. Launch externally with at least 3 ranks.

Example: mpiexec -n 4 python -m tools.test_lmc_broker_mpi
No engine, real GS, MDI, native build, or numerical physics is required.
"""
import json


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    from mpi4py import MPI
    from salmonpy._lmc import BrokerSlot, ProgramRootBroker
    from salmonpy.errors import InputError

    class CountedComm:
        def __init__(self, comm, counts=None):
            self.comm = comm
            self.counts = counts if counts is not None else dict(collectives=0, sent=0, received=0)
        @property
        def rank(self):
            return self.comm.rank
        @property
        def size(self):
            return self.comm.size
        def allgather(self, value):
            self.counts['collectives'] += 1
            return self.comm.allgather(value)
        def Dup(self):
            return CountedComm(self.comm.Dup(), self.counts)
        def Free(self):
            self.comm.Free()
        def isend(self, value, *, dest, tag):
            assert dest != self.rank, 'send to self'
            self.counts['sent'] += 1
            return self.comm.isend(value, dest=dest, tag=tag)
        def recv(self, *, source, tag):
            assert source != self.rank, 'receive from self'
            self.counts['received'] += 1
            return self.comm.recv(source=source, tag=tag)

    world = MPI.COMM_WORLD
    if world.size < 3:
        raise SystemExit('launch with at least 3 MPI ranks')
    # Program rank zero deliberately differs from COMM_WORLD rank zero.
    code = world.Split(0, key=world.size - 1 - world.rank)
    root_world_rank = code.bcast(world.rank if code.rank == 0 else None, root=0)
    slots = (
        BrokerSlot('left', 'first', 1, (10, 30)),
        BrokerSlot('local', 'host', 0, (99,)),
        BrokerSlot('right', 'second', code.size - 1, (20,)),
        BrokerSlot('left', 'last', 1, (40,)),
    )
    active = {0, 1, code.size - 1}
    cases = [('normal', None)] + [('engine-failure', i) for i in range(len(slots))]
    cases += [('cancel', None), ('step-mismatch', None), ('bad-keys', None), ('bad-result', 1)]
    reports = []
    for kind, fail_index in cases:
        calls = []
        def make_handler(index):
            def handler(operation, step, points, payload):
                calls.append((operation, index))
                if operation == 'advance' and index == fail_index:
                    if kind == 'bad-result':
                        return lambda: None
                    raise RuntimeError('synthetic engine failure')
                return dict(operation=operation, step=step, points=points, payload=payload)
            return handler
        handlers = {slot.key: make_handler(i) for i, slot in enumerate(slots)} if code.rank == 0 else None
        counted = CountedComm(code)
        broker = ProgramRootBroker(counted, slots, handlers=handlers)
        requests = {slot.key: {'source': code.rank, 'points': slot.point_ids}
                    for slot in slots if slot.owner == code.rank}
        broker.exchange('setup', 0, requests)
        baseline = dict(counted.counts)
        local_error = 'invalid local input' if kind == 'cancel' and code.rank == 1 else None
        step = 1 if kind == 'step-mismatch' and code.rank == code.size - 1 else 0
        submitted = {} if kind == 'bad-keys' and code.rank == 1 else requests
        caught = False
        result = None
        try:
            result = broker.exchange('advance', step, submitted, error=local_error)
        except InputError:
            caught = True
        delta = {key: counted.counts[key] - baseline[key] for key in baseline}
        assert delta['collectives'] == 0
        if code.rank == 0:
            assert delta['sent'] == delta['received'] == len(active) - 1
        elif code.rank in active:
            assert delta['sent'] == delta['received'] == 1
        else:
            assert delta['sent'] == delta['received'] == 0
        outcome = code.allgather((caught, result))  # Test assertion only, outside the broker.
        if kind == 'normal':
            assert not any(value[0] for value in outcome)
            for rank, (_, returned) in enumerate(outcome):
                assert set(returned) == {slot.key for slot in slots if slot.owner == rank}
                for slot in slots:
                    if slot.owner == rank:
                        assert returned[slot.key]['points'] == slot.point_ids
                        assert returned[slot.key]['payload']['source'] == rank
        else:
            assert {rank for rank, (failed, _) in enumerate(outcome) if failed} == active
            before = len(calls)
            try:
                broker.exchange('advance', 0, requests)
            except InputError:
                pass
            assert len(calls) == before  # No unissued ADVANCE after invalidation.
        if code.rank == 0:
            advances = [index for op, index in calls if op == 'advance']
            expected = list(range(len(slots))) if kind == 'normal' else (
                list(range(fail_index + 1)) if kind in ('engine-failure', 'bad-result') else []
            )
            assert advances == expected, (kind, advances, expected)
        broker.exchange('status', 0, requests)
        broker.exchange('finalize', 0, requests)
        broker.close()
        assert code.allreduce(1, op=MPI.SUM) == code.size
        reports.append(dict(case=kind, failed_slot=fail_index, passed=True,
                            phase_collectives=delta['collectives']))
    # Registration mismatch is rejected consistently before communicator Dup.
    changed = list(slots)
    if code.rank == code.size - 1:
        changed[-1] = BrokerSlot('left', 'different', 1, (40,))
    caught = False
    try:
        ProgramRootBroker(code, changed, handlers={slot.key: lambda *args: None for slot in slots}
                          if code.rank == 0 else None)
    except InputError:
        caught = True
    assert all(code.allgather(caught))
    code.Free()
    assert world.allreduce(1, op=MPI.SUM) == world.size
    if world.rank == 0:
        print(json.dumps(dict(ranks=world.size, program_root_world_rank=root_world_rank,
                              cases=reports, registration_mismatch_rejected=True,
                              caller_MPI_survives=True, MDI_tested=False), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Explicit two-level MPI ownership. Importing this module does not initialize MPI.

All create/response calls are collective at their documented scope. Native MPI
process failure is not recoverable here; use a launcher timeout/job cancellation.
"""
from .runtime import _hash
from .errors import InputError, RuntimeFailure
from dataclasses import dataclass
import threading


def _vote_summary(comm, failed, slots=0):
    """Constant-size flags on live MPI. Object-only doubles use explicit reports."""
    if not hasattr(comm, "Allreduce"):
        return True, None
    from array import array
    from mpi4py import MPI
    local = array("q", (int(bool(failed)), slots))
    result = array("q", (0, 0))
    comm.Allreduce(local, result, op=MPI.MAX)
    return bool(result[0]), result[1]


def _ids(values, name):
    values=tuple(values)
    if any(type(i) is not int or i<0 for i in values) or len(set(values))!=len(values):
        raise InputError(name+' must contain distinct nonnegative integers')
    return values


def _compact_ids(ids):
    """Retain an exact arithmetic run, never infer it from endpoints alone."""
    if len(ids) >= 3 and type(ids[0]) is int and type(ids[1]) is int:
        stride = ids[1] - ids[0]
        if stride and ids[-1] == ids[0] + stride * (len(ids) - 1):
            run = range(ids[0], ids[0] + stride * len(ids), stride)
            if all(type(x) is int and x == y for x, y in zip(ids, run)):
                return run
    return ids


def _rank_ids(group):
    return group._rank_ids if isinstance(group, SolverGroup) else group.ranks


def _point_ids(group):
    # Keep singleton IDs unboxed from their tuple in the retained group.
    if not isinstance(group, SolverGroup):
        return group.point_ids
    ids = group._points
    return (ids,) if type(ids) is int else ids


@dataclass(frozen=True, init=False)
class SolverGroup:
    """Keep the public tuple fields for asdict, replace and plan signatures."""
    __slots__ = ('name', '_rank_ids', '_points', 'role')
    name: str
    ranks: tuple
    point_ids: tuple
    role: str

    def __init__(self, name, ranks, point_ids=(), role='material'):
        if not isinstance(name,str) or not name: raise InputError('group name required')
        # A range is unique by construction. Keep long field spans unexpanded.
        if not (isinstance(ranks, range) and len(ranks) >= 3 and min(ranks[0], ranks[-1]) >= 0):
            ranks = _compact_ids(_ids(ranks, 'ranks'))
        points = tuple(sorted(_ids(point_ids, 'point_ids')))
        if not ranks or role not in ('field','material'): raise InputError('invalid group')
        if role=='field' and points: raise InputError('field group cannot own material points')
        if role=='material' and not points: raise InputError('material points required')
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, '_rank_ids', ranks)
        object.__setattr__(self, '_points', points[0] if len(points) == 1 else _compact_ids(points))
        object.__setattr__(self, 'role', role)

    @property
    def ranks(self):
        return tuple(self._rank_ids)

    @property
    def point_ids(self):
        return tuple(_point_ids(self))

    def __reduce__(self):
        return type(self), (self.name, self._rank_ids, _point_ids(self), self.role)


@dataclass(frozen=True, slots=True)
class _RegularGroups:
    """Equal-size material layout with one field group at any position."""
    field_index: int
    field: SolverGroup
    count: int
    prefix: str
    first: int
    width: int
    ranks: range
    points: range
    pinned: dict
    name_step: int = 1
    group_by_stripe: bool = False
    pair_mask: bytes = b''

    def pair_ordinal(self, offset):
        first = (offset // len(self.points)) & ~1
        return first + ((self.pair_mask[offset // 8] >> (offset % 8)) & 1)

    def stripe_points(self, ordinal):
        fields = len(_rank_ids(self.field))
        k = len(self.points)
        q, extra = divmod((self.count - 1) * k, fields)
        split = extra * (q + 1)
        for slot in range(ordinal * k, (ordinal + 1) * k):
            if slot < split:
                owner, row = divmod(slot, q + 1)
            else:
                owner, row = divmod(slot - split, q)
                owner += extra
            yield self.points.start + row * fields + owner

    def __len__(self):
        return self.count

    def __getitem__(self, gid):
        if not 0 <= gid < self.count:
            raise IndexError(gid)
        if gid == self.field_index:
            return self.field
        if gid in self.pinned:
            return self.pinned[gid]
        i = gid - (gid > self.field_index)
        name = self.prefix + str(self.first + i * self.name_step).zfill(self.width)
        # Validated parameters or an exact match against supplied groups.
        group = object.__new__(SolverGroup)
        object.__setattr__(group, 'name', name)
        object.__setattr__(group, 'role', 'material')
        for attr, run in (('_rank_ids', self.ranks), ('_points', self.points)):
            start = run.start + i * len(run)
            object.__setattr__(group, attr, range(start, start + len(run)))
        if self.pair_mask:
            k = len(self.points)
            begin = (i & ~1) * k
            ids = tuple(self.points.start + j for j in range(begin, min(begin+2*k, (self.count-1)*k))
                        if self.pair_ordinal(j) == i)
            object.__setattr__(group, '_points', _compact_ids(ids))
        elif self.group_by_stripe:
            object.__setattr__(group, '_points', _compact_ids(tuple(sorted(self.stripe_points(i)))))
        return group


def _compact_groups(groups):
    # Small or nonuniform plans keep their original tuple and object identities.
    if len(groups) < 16 or any(type(g) is not SolverGroup or type(g.name) is not str for g in groups):
        return groups
    fields = [i for i, g in enumerate(groups) if g.role == 'field']
    if len(fields) != 1:
        return groups
    field = fields[0]
    first = groups[int(field == 0)]
    prefix = first.name.rstrip('0123456789')
    suffix = first.name[len(prefix):]
    if not 0 < len(suffix) <= 18:
        return groups
    ranks, points = _rank_ids(first), _point_ids(first)
    run = _RegularGroups(field, groups[field], len(groups), prefix, int(suffix),
                         len(suffix), range(ranks[0], ranks[0] + len(ranks)),
                         range(points[0], points[0] + len(points)), {})
    for gid, actual in enumerate(groups):
        if gid == field:
            continue
        expected = run[gid]
        if (actual.name == run.field.name or actual.name != expected.name or actual.role != expected.role
                or actual.ranks != expected.ranks or actual.point_ids != expected.point_ids):
            return groups
    return run


def _prefer_stripe(before, after):
    # Fewer calls, without increasing peak calls or split groups.
    return after[0] < before[0] and after[1] <= before[1] and after[2] <= before[2]


def _plan_groups(plan):
    return plan._entries if isinstance(plan, ParallelPlan) else plan.groups


@dataclass(frozen=True, init=False)
class ParallelPlan:
    groups: tuple

    def __init__(self, groups):
        object.__setattr__(self, '_entries', _compact_groups(tuple(groups)))

    @classmethod
    def regular(cls, *, field_ranks, material_groups, ranks_per_group, points_per_group,
                prefix='m', first_group=0, first_point=0, name_step=1, group_by_stripe=False):
        """Field ranks first, followed by equal-size material groups.

        For new independent, interchangeable material points owned by field
        rank (point_id-first_point) % field_ranks, group_by_stripe packs
        each owner's points together. This changes material membership.
        """
        if type(group_by_stripe) is not bool:
            raise InputError('group_by_stripe must be boolean')
        from sys import maxsize
        sizes = (field_ranks, material_groups, ranks_per_group, points_per_group, name_step)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise InputError('regular layout sizes and name_step must be positive integers')
        if (type(prefix) is not str or
                any(type(n) is not int or n < 0 for n in (first_group, first_point))):
            raise InputError('invalid regular layout name or starting ID')
        if (field_ranks + material_groups * ranks_per_group > maxsize
                or material_groups * points_per_group > maxsize):
            raise InputError('regular layout exceeds addressable size')
        field = SolverGroup('field', range(field_ranks), role='field')
        entries = _RegularGroups(0, field, material_groups + 1, prefix, first_group, 1,
                                 range(field_ranks, field_ranks + ranks_per_group),
                                 range(first_point, first_point + points_per_group), {}, name_step, group_by_stripe)
        plan = object.__new__(cls)
        object.__setattr__(plan, '_entries', entries)
        return plan

    def _paired(self, mask):
        from dataclasses import replace
        groups = self._entries
        n = (groups.count - 1) * len(groups.points)
        if (type(mask) is not bytes or len(mask) != (n+7)//8 or groups.group_by_stripe
                or groups.pinned or (n%8 and mask[-1] >> (n%8))):
            raise InputError('invalid pair assignment')
        plan = object.__new__(type(self))
        object.__setattr__(plan, '_entries', replace(groups, pair_mask=mask))
        return plan

    @classmethod
    def for_field_grid(cls, *, points=None, shape=None, grid=None, coordinate=False, world=None, **layout):
        """Choose contiguous or stripe-packed groups before communicator creation.

        Use only for interchangeable independent points on a fixed field grid.
        points maps each regular point ID to its grid cell. With world this is
        collective: only rank zero supplies the geometry and regular layout.
        Other ranks call for_field_grid(world=world) and use the root's plan.
        Without world the comparison is local.
        """
        if world is not None:
            # Share only the validated generator parameters. Even a malformed
            # root layout must reach the broadcast before any rank raises.
            packet = None
            if world.rank == 0:
                try:
                    plan = cls.for_field_grid(points=points, shape=shape, grid=grid,
                                              coordinate=coordinate, **layout)
                    plan.validate(world.size)
                    packet = (None, dict(layout, group_by_stripe=plan._entries.group_by_stripe))
                except Exception as exc:
                    packet = (f'{type(exc).__name__}: {exc}'[:512], None)
            error, chosen = world.bcast(packet, root=0)
            if error is not None:
                raise InputError(error)
            return cls.regular(**chosen)
        from ._direct_response import _grouping_costs
        if type(coordinate) is not bool or 'group_by_stripe' in layout:
            raise InputError('automatic grouping requires a grid type and no fixed grouping')
        baseline = cls.regular(**layout)
        if layout['points_per_group'] == 1 or layout['material_groups'] == 1:
            return baseline
        before, after = _grouping_costs(baseline._entries, points, shape, grid, coordinate)
        if _prefer_stripe(before, after):
            return cls.regular(**layout, group_by_stripe=True)
        return baseline

    @property
    def groups(self):
        """Explicit public access expands the tuple, preserving pinned groups."""
        return tuple(self._entries)

    @property
    def point_ids(self):
        return tuple(sorted(p for g in self._entries for p in _point_ids(g)))

    def validate(self, world_size):
        if isinstance(self._entries, _RegularGroups):
            # Construction proved distinct material names and disjoint contiguous
            # ranks/points. Check the field against that interval without a bitmap.
            run = self._entries
            _check_regular_pins(run)
            if run.pair_mask:
                # Only the validating root scans the assignment. Each pair
                # partitions its own interval by construction.
                k = len(run.points)
                for first in range(0, run.count-1, 2):
                    end = min(first+2, run.count-1)*k
                    if sum(run.pair_ordinal(j) == first for j in range(first*k, end)) != k:
                        raise InputError('unbalanced pair assignment')
            field = _rank_ids(run.field)
            begin = run.ranks.start
            end = begin + (run.count - 1) * len(run.ranks)
            if (len(field) + end - begin != world_size or end > world_size
                    or any(r >= world_size or begin <= r < end for r in field)):
                raise InputError('each world rank must belong to exactly one group')
            return
        if not self._entries or any(not isinstance(g,SolverGroup) for g in self._entries):
            raise InputError('SolverGroup entries required')
        if len({g.name for g in self._entries})!=len(self._entries): raise InputError('duplicate group name')
        if sum(g.role=='field' for g in self._entries)!=1: raise InputError('exactly one field group required')
        if sum(len(_rank_ids(g)) for g in self._entries) != world_size:
            raise InputError('each world rank must belong to exactly one group')
        seen = bytearray(world_size)
        for group in self._entries:
            for rank in _rank_ids(group):
                if rank >= world_size or seen[rank]:
                    raise InputError('each world rank must belong to exactly one group')
                seen[rank] = 1
        del seen
        points = set()
        for group in self._entries:
            if not points.isdisjoint(_point_ids(group)):
                raise InputError('each point must have exactly one owner')
            points.update(_point_ids(group))


def _plan_entries(plan, rank, location):
    """Read one ordered ID slice at a time and locate communicator keys."""
    for gid, group in enumerate(_plan_groups(plan)):
        if not isinstance(group, SolverGroup):
            raise InputError('SolverGroup entries required')
        if group.role == 'field':
            location['field'] = gid
        points = len(_point_ids(group))
        if 'save_counts' in location:
            total, slots = location['save_counts']
            location['shared_slots'] = max(location.get('shared_slots', 1), min(slots, points))
            location['save_counts'] = total + points, max(slots, points)
        yield True, (group.name, group.role, len(_rank_ids(group)), points)
        for is_rank, values in ((True, _rank_ids(group)), (False, _point_ids(group))):
            for start in range(0, len(values), 1024):
                ids = tuple(values[start:start + 1024])
                if is_rank:
                    if 'writer' not in location and 0 in ids:
                        location['writer'] = gid
                    if 'group' not in location and rank in ids:
                        location['group'] = gid
                        location['key'] = start + ids.index(rank)
                yield False, ids


def _check_regular_pins(groups):
    if groups.pinned:
        from dataclasses import replace
        canonical = replace(groups, pinned={})
        for gid, group in groups.pinned.items():
            if (type(gid) is not int or not 0 <= gid < groups.count or gid == groups.field_index
                    or type(group) is not SolverGroup or group != canonical[gid]):
                raise InputError('pinned group differs from regular layout')


def _regular_description(groups):
    """Lossless generator parameters, independent of local identity pins."""
    return (groups.field_index, groups.field.name, _rank_ids(groups.field), groups.count,
            groups.prefix, groups.first, groups.width, groups.ranks, groups.points, groups.name_step, groups.group_by_stripe, groups.pair_mask)


def _regular_location(groups, rank, location):
    field = _rank_ids(groups.field)
    if 'save_counts' in location:
        k = len(groups.points)
        location['save_counts'] = (groups.count-1)*k, max(1, k)
        location['shared_slots'] = max(1, k) if groups.count > 2 else 1
    location['field'] = groups.field_index
    for value in (0, rank):
        if value in field:
            gid, key = groups.field_index, field.index(value)
        else:
            ordinal, key = divmod(value - groups.ranks.start, len(groups.ranks))
            if not 0 <= ordinal < groups.count-1:
                raise InputError('rank outside regular layout')
            gid = ordinal + (ordinal >= groups.field_index)
        if value == 0:
            location['writer'] = gid
        if value == rank:
            location.update(group=gid, key=key)


def _matches_regular(plan, description, rank, location):
    groups = _plan_groups(plan)
    if isinstance(groups, _RegularGroups) and _regular_description(groups) == description:
        _check_regular_pins(groups)
        _regular_location(groups, rank, location)
        return True
    # Different generators (including zero padding) can name identical groups.
    # Compare the exact local sequence without expanding a global tuple.
    index, name, ids, count, prefix, first, width, ranks, points, stride, striped, mask = description
    if len(groups) != count:
        return False
    reference = _RegularGroups(index, SolverGroup(name, ids, role='field'), count,
                               prefix, first, width, ranks, points, {}, stride, striped, mask)
    if any(groups[i] != reference[i] for i in range(count)):
        return False
    _regular_location(reference, rank, location)
    return True


def _plan_blocks(plan, location=None):
    """Only rank zero constructs and compresses the reference blocks."""
    groups = _plan_groups(plan)
    if isinstance(groups, _RegularGroups):
        field = _rank_ids(groups.field)
        if isinstance(field, range) or len(field) <= 1024:
            if location is not None:
                _regular_location(groups, 0, location)
            yield True, _regular_description(groups)
            return
    block = []
    budget = 0
    for header, ids in _plan_entries(plan, 0, {} if location is None else location):
        if header:
            budget += 4
            block.append(ids)
            continue
        ids = _compact_ids(ids)
        block.append(ids)
        budget += 3 if isinstance(ids, range) else len(ids)
        if budget >= 65536:
            budget = 0
            yield False, block
            block = []
    yield True, block


def _plan_differs(world, plan, error, location=None):
    """Compare exactly and drain the broadcast even on malformed local input."""
    if location is None:
        location = {}
    if world.rank == 0:
        if error is not None:
            world.bcast(None, root=0)
            return True
        for block in _plan_blocks(plan, location):
            world.bcast(block, root=0)
        return False

    entries = _plan_entries(plan, world.rank, location)
    mismatch = error is not None
    while True:
        reference = world.bcast(None, root=0)
        if reference is None:
            return True
        final, block = reference
        if not mismatch:
            try:
                if final and isinstance(block, tuple):
                    return not _matches_regular(plan, block, world.rank, location)
                for expected in block:
                    _, actual = next(entries)
                    if isinstance(expected, range):
                        mismatch = len(actual) != len(expected) or any(
                            a != b for a, b in zip(actual, expected))
                    else:
                        mismatch = actual != expected
                    if mismatch:
                        break
                if final and next(entries, None) is not None:
                    mismatch = True
            except Exception:
                mismatch = True
        if final:
            return mismatch
        del block, reference


@dataclass(frozen=True, slots=True)
class _CheckpointLayout:
    """Facts established by the existing exact communicator agreement."""
    plan: ParallelPlan
    group: SolverGroup
    group_id: int
    writer: int
    size: int
    points: int
    slots: int
    shared_slots: int | None = None  # second largest schedule, including field


class ParallelContext:
    @classmethod
    def create(cls, world, plan):
        """Collective on world. Validate agreement before creating communicators."""
        from mpi4py import MPI
        if threading.current_thread() is not threading.main_thread(): raise RuntimeFailure('MPI calls require main thread')
        if MPI.Is_finalized() or world==MPI.COMM_NULL or world.Is_inter(): raise InputError('live intracommunicator required')
        # Compare exactly against one plan, never P copies of a P-rank map.
        error = None
        # Exact agreement transfers the root validation to all peers.
        # Only diagnose invalid non-root ownership on the failure path.
        location = {'save_counts': (0, 1)}
        if world.rank == 0:
            try:
                plan.validate(world.size)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
        mismatch = _plan_differs(world, plan, error, location)
        if _vote_summary(world, error or mismatch)[0]:
            if mismatch and world.rank != 0:
                try:
                    plan.validate(world.size)
                except Exception as exc:
                    error = str(exc) or type(exc).__name__
            failures = world.allgather((error, mismatch))
            reasons = [message for message, _ in failures if message]
            if reasons:
                raise InputError('invalid parallel plan: ' + str(reasons))
            if any(differs for _, differs in failures):
                raise InputError('parallel plans differ across ranks')
        self=cls();self.plan=plan
        # Frozen topology agreed above. Keep routing independent of later attribute replacement.
        self._validated_plan=plan
        self._writer_group=location['writer']
        self._error_comm=world.Dup()  # Private domain for failure details and sparse owner traffic.
        self.group_id=location['group']
        groups = _plan_groups(plan)
        self.group = groups[self.group_id]
        if isinstance(groups, _RegularGroups) and self.group.role == 'material':
            # Checkpoint admission requires the very same local object.
            self.group = groups.pinned.setdefault(self.group_id, self.group)
        self.solver_comm=world.Split(self.group_id,location['key'])
        self.is_leader=self.solver_comm.rank==0
        self.leaders=world.Split(0 if self.is_leader else MPI.UNDEFINED,self.group_id)
        self.field_group=location['field']
        self._checkpoint_layout = _CheckpointLayout(
            plan, self.group, self.group_id, self._writer_group, world.size, *location['save_counts'],
            shared_slots=location['shared_slots'])
        self.closed=False;self._dependents=0
        return self

    def close(self):
        """Call after native detach, collectively in all groups; no MPI_Finalize."""
        if self.closed: return
        if threading.current_thread() is not threading.main_thread(): raise RuntimeFailure('MPI calls require main thread')
        busy=any(self.solver_comm.allgather(self._dependents))
        if self.is_leader: busy=any(self.leaders.allgather(busy))
        busy=self.solver_comm.bcast(busy,root=0)
        if busy:
            raise RuntimeFailure('close response sessions and detach native contexts first')
        if self.is_leader: self.leaders.Free()
        self.solver_comm.Free();self._error_comm.Free();self.closed=True

    def __enter__(self): return self
    def __exit__(self,*args): self.close()


class NativeParallelContext:
    """Attach the external SALMON communication layer to this solver group.

    A host-MPI bridge must be built explicitly. This attaches communication only;
    it does not make TDDFT globals reentrant or expose a full solver library.
    One attached native context per process/library is supported.
    """
    def __init__(self, context, library, sha256):
        import ctypes as c
        from pathlib import Path
        from mpi4py import MPI
        self.context=context;self.closed=True
        error=None
        try:
            if context.closed: raise InputError('closed Python context')
            if threading.current_thread() is not threading.main_thread(): raise RuntimeFailure('main thread required')
            path=Path(library).resolve()
            if _hash(path)!=sha256: raise InputError('bridge checksum mismatch')
            lib=c.CDLL(str(path))
            from .api import query_host_abi, _bind_host_operations
            self.host_abi=query_host_abi(lib)
            _bind_host_operations(lib)
            text=c.create_string_buffer(8192);active=c.c_int()
            lib.sp_library(text,len(text),c.byref(active))
            if not active.value or text.value.decode().strip()!=MPI.Get_library_version().rstrip('\x00').strip():
                raise InputError('bridge and mpi4py must use the same initialized MPI runtime')
            self._lib=lib
        except Exception as exc: error=str(exc) or type(exc).__name__
        if context.group.role == 'field':
            from ._direct_response import agree_field_status
            agree_field_status(context.solver_comm, 'native attachment rejected: ' + error if error else None)
        else:
            errors=context.solver_comm.allgather(error)
            if any(errors): raise InputError('native attachment rejected: '+str(errors))
        code=self._lib.sp_attach(context.solver_comm.py2f())
        if code: raise RuntimeFailure('native attachment failed: '+str(code))
        self.closed=False
        context._dependents+=1

    def _live(self):
        if self.closed or self.context.closed: raise RuntimeFailure('native context is closed')
        if threading.current_thread() is not threading.main_thread(): raise RuntimeFailure('main thread required')

    def info(self):
        import ctypes as c
        self._live();rank=c.c_int();size=c.c_int()
        self._lib.sp_info(c.byref(rank),c.byref(size));return rank.value,size.value

    def sum(self,value):
        """Collective sum within the native solver group (attachment diagnostic)."""
        self._live();return self._lib.sp_sum(float(value))

    def barrier(self):
        self._live();self._lib.sp_barrier()

    def close(self):
        if self.closed: return
        self._live()
        code=self._lib.sp_detach()
        if code: raise RuntimeFailure('native detach failed: '+str(code))
        self.closed=True
        self.context._dependents-=1

    def __enter__(self): return self
    def __exit__(self,*args): self.close()

"""Synthetic direct A/J traffic and observation/history I/O. Run from the repository with python3 -m tools.model_two_level_mpi.
No solver, MPI initialization, checkpoint operations or system configuration.
"""
import json
import pickle
import sys
from collections import Counter

from salmonpy.distributed import ParallelPlan, SolverGroup, _plan_blocks, _rank_ids, _plan_groups, _RegularGroups
from salmonpy._direct_response import compare_field_grids, _yee_tiles, _SEND_WINDOW, _payload_window
from salmonpy.material_response import _CURRENT_SUM_ROWS, ResponseSession, _binding_description

WORLD = 640000
FIELD = 16384
LAYOUTS = ('grouped', 'striped', 'hot', 'shared')


def owners(g, k, fields, layout):
    """Synthetic owner tuples, primary first. Shared quartets never wrap."""
    if layout == 'striped_empty_root':
        return [(max(1, (g*k+i) % fields),) for i in range(k)]
    if layout == 'grouped_striped_root':
        return [(0 if (g*k+i) % fields == 0 else 1+g % (fields-1),) for i in range(k)]
    if layout == 'striped':
        return [((g*k + i) % fields,) for i in range(k)]
    if layout in ('multi_hot', 'uneven_hot'):
        stride = 2 if layout == 'multi_hot' else 4
        return [((8*int(g//8 % stride == 1)) % fields if g % 8 == 0 else g % fields,)] * k
    if layout == 'multi_spare':
        return [((g % 32) % fields if g % 16 == 0 else g % fields,)] * k
    if layout == 'spare':
        return [(0 if g % 16 == 0 else g % fields,)] * k
    if layout == 'hot' and g % 8 == 0:
        return [(0,)] * k
    if layout == 'shared' and g % 8 == 0:
        first = 4 * ((g // 8) % (fields // 4))
        return [tuple(range(first, first+4))] * k
    if layout not in LAYOUTS:
        raise ValueError(layout)
    return [(g % fields,)] * k


def _window_metrics(edges, links, staging):
    """Field maxima for one A/J step, excluding blocking calls from Wait counts."""
    def waits(n, width=_SEND_WINDOW):
        if n <= 1:
            return 0, 0
        return (n + width - 1)//width, 1 + max(0, n - width)

    best = worst = fifo = serial_best = serial_worst = buffer = 0
    for rank, directions in enumerate(edges):
        relay = links.get(rank, ())
        rb, rw = waits(len(relay))
        low = high = ordered = 0
        separate_low, separate_high = 2*rb, 2*rw
        for direction, sizes in enumerate(directions):
            db, dw = waits(len(sizes))
            separate_low += db
            separate_high += dw
            count = len(sizes)+len(relay)
            width = _payload_window(count, sum(sizes.values()) + sum(relay))
            b, w = waits(count, width)
            low += b
            high += w
            # The second stream is direct A or relayed J. A full FIFO
            # streak needs W refills before the final W packets are posted.
            secondary = len(sizes) if direction == 0 else len(relay)
            batch = (relay and sizes and len(sizes)+len(relay) >= 3*width
                     and secondary >= width + width//2)
            ordered += w - (width-1 if batch else 0)
            # Bound the active payloads independently of completion order.
            largest = sorted([*sizes.values(), *relay], reverse=True)[:width]
            buffer = max(buffer, 24*(staging.get(rank, 0)+sum(largest)))
        best, worst = max(best, low), max(worst, high)
        fifo = max(fifo, ordered)
        serial_best = max(serial_best, separate_low)
        serial_worst = max(serial_worst, separate_high)
    return dict(best_peak_waits=best, worst_peak_waits=worst, fifo_peak_waits=fifo,
                serial_best_peak_waits=serial_best, serial_worst_peak_waits=serial_worst,
                peak_payload_buffer_bound=buffer)


def traffic(world, fields, r, k, layout, *, ownership=None, material_plan=None):
    """One performance step. All material rows use SUM."""
    groups, rest = divmod(world-fields, r)
    if rest or groups < 1 or fields < 4 or k < 1 or r < 2:
        raise ValueError('invalid synthetic layout')
    drive_edges = [0]*fields
    messages = [0]*fields
    rows = [0]*fields
    owned = [0]*fields
    edges = [({}, {}) for _ in range(fields)]
    pairs = Counter()
    packed = None
    if ownership is not None:
        if len(ownership) != groups*k or material_plan is None:
            raise ValueError('need one owner list per point and a matching plan')
        packed = _plan_groups(material_plan)
        if len(packed) != groups+1 or len(_rank_ids(packed[0])) != fields:
            raise ValueError('expected field-first plan')
    elif layout == 'striped_packed':
        packed = _plan_groups(ParallelPlan.regular(field_ranks=fields, material_groups=groups,
            ranks_per_group=r, points_per_group=k, group_by_stripe=True))
    for g in range(groups):
        if ownership is not None:
            group = packed[g+1]
            if len(group.point_ids) != k or len(_rank_ids(group)) != r:
                raise ValueError('material group shape mismatch')
            notice = [ownership[p] for p in group.point_ids]
        else:
            notice = ([(p % fields,) for p in packed[g+1].point_ids] if packed is not None
                      else owners(g, k, fields, layout))
        primary = Counter(entry[0] for entry in notice)
        incoming = Counter(rank for entry in notice for rank in entry)
        for rank, n in primary.items():
            edges[rank][0][g] = n
            drive_edges[rank] += 1
            messages[rank] += 1
            rows[rank] += n
        for rank, n in incoming.items():
            messages[rank] += 1
            rows[rank] += n
            edges[rank][1][g] = n
            owned[rank] += n
        for entry in notice:
            for peer in entry[1:]:
                pairs[entry[0], peer] += 1
    points = groups*k
    rounds = (k+_CURRENT_SUM_ROWS-1)//_CURRENT_SUM_ROWS
    total = sum(messages)
    node_peak = max(sum(messages[i:i+4]) for i in range(0, fields, 4))
    # A and J drain separately. Single-peer blocking calls have no explicit wait.
    def peak_waits(cost):
        return max(cost(a)+cost(total-a) for a, total in zip(drive_edges, messages))

    from salmonpy._direct_response import (_VECTOR_ROWS, _relay_assignment, _relay_owners,
                                            _relay_candidates, _idle_candidates, _idle_pool, _idle_samples,
                                            _model_budgets, _RELAY_VOLUME_DIVISOR, _place_helpers,
                                            _relay_saves_latency, _mark_busy, _node_status, _hot,
                                            _spread_recovered, _NODE_BINS)
    selected = _relay_owners(messages)
    budgets = _model_budgets(selected, [24*n for n in rows]) if selected else {}
    counts = messages.copy()
    links, staging = {}, {}
    base = volume = 24*sum(rows)
    grouped_extra = helpers = 0
    probes = plans = 0
    head = next((i for i, n in enumerate(messages) if n), 0)
    tail = next((i for i, n in enumerate(reversed(messages)) if n), 0)
    span = fields-tail, head+tail
    pool = _idle_pool(fields, selected, span, _idle_samples(messages)) if selected else ()
    busy = []
    if len(selected) > 1:
        total = sum(messages)
        busy = [65535]*_NODE_BINS
        for rank, value in enumerate(messages):
            if _hot(value, total, fields):
                _mark_busy(busy, rank//4)
    for owner in selected:
        idle = _idle_candidates(owner, selected, fields, span, pool)
        if idle is None:
            candidates = list(_relay_candidates(owner, selected, fields))
            probes += len(candidates)
            plans += len(candidates)
            idle = [r for r in candidates if not messages[r]]
        else:
            plans += len(idle)
        recovered = {}
        if busy:
            status = {r: _node_status(busy, r//4) for r in idle}
            recovered = {r: r//4 for r in idle if status[r] == 1}
            idle = [r for r in idle if not status[r]]
        drives, currents = edges[owner]
        # The primary rows are a subset of all current rows for this peer.
        sizes = {g: n for g, n in drives.items() if currents[g] == n}
        single = len(selected) == 1
        budget = base//_RELAY_VOLUME_DIVISOR if single else budgets[owner]
        plan, parents = _relay_assignment(list(sizes.items()), idle, messages[owner],
                                           budget, len(currents))
        nodes = {p: p//4 for p in idle}
        plan, parents = _place_helpers(plan, parents, nodes, owner//4,
                                        messages[owner], rows[owner], sizes)
        if not _relay_saves_latency(plan, parents, nodes, owner//4, messages[owner]):
            continue
        plan, parents = _spread_recovered(plan, parents, nodes, recovered)
        counts[owner] -= 2*(sum(map(len, plan.values()))-len(plan)+len(parents))
        for helper, peers in plan.items():
            children = [child for child, parent in parents.items() if parent == helper]
            counts[helper] = 2*(len(peers)+len(children)+1)
            forwarded = peers + [p for child in children for p in plan[child]]
            n = sum(sizes[p] for p in forwarded)
            links.setdefault(parents.get(helper, owner), []).append(n)
            staging[helper] = n
            for peer in peers:
                edges[helper][0][peer] = drives.pop(peer)
                edges[helper][1][peer] = currents.pop(peer)
            volume += 48*n
            grouped_extra += 16*min(3*n, 4*len(forwarded))
        helpers += len(plan)
    # An owner receives one J per direct peer and per helper. A helper
    # receives one A from its owner before collecting its peers' J.
    peak_receives = max(len(currents)+len(links.get(rank, ()))+int(rank in staging)
                        for rank, (_, currents) in enumerate(edges))
    relay = dict(setup_probes=probes, setup_plans=plans, setup_node_reports=plans-probes,
                 helpers=helpers, peak_messages=max(counts), peak_receives=peak_receives,
                 uniform_bytes=base+48*helpers, group_uniform_bytes=base+grouped_extra,
                 uniform_a_only_bytes=base+(volume-base)//2+24*helpers,
                 aj_messages=total+2*helpers, aj_bytes=volume,
                 node_peak_messages=max(sum(counts[i:i+4]) for i in range(0,fields,4)))
    # Count field endpoint bytes, including both endpoints of each relay link.
    field_bytes = [24*(sum(a.values())+sum(j.values()))+48*(sum(links.get(i, ()))+staging.get(i, 0))
                   for i, (a,j) in enumerate(edges)]
    relay.update(peak_bytes=max(field_bytes),
                 node_peak_bytes=max(sum(field_bytes[i:i+4]) for i in range(0, fields, 4)))
    relay.update(_window_metrics(edges, links, staging))
    relay['peak_over_mean'] = round(max(counts)*fields/sum(counts), 2)
    relay['idle'] = counts.count(0)
    return dict(relay=relay, previous_peak_waits=peak_waits(lambda n: n if n > 1 else 0),
                best_peak_waits=peak_waits(lambda n: (n+_SEND_WINDOW-1)//_SEND_WINDOW if n > 1 else 0),
                worst_peak_waits=peak_waits(lambda n: 1+max(0, n-_SEND_WINDOW) if n > 1 else 0),
                layout=layout, groups=groups, points=points, owned=sum(owned),
                aj_messages=total, aj_bytes=24*sum(rows),
                peak_messages=max(messages), peak_bytes=24*max(rows),
                peak_over_mean=round(max(messages)*fields/total, 2),
                idle=messages.count(0), node_peak_messages=node_peak,
                node_peak_bytes=24*max(sum(rows[i:i+4]) for i in range(0, fields, 4)),
                bcast=groups*rounds, reduce=groups*rounds,
                subgroup_bytes_each_way=24*points*(r-1),
                uniform_drive_bytes=(32 if 2 <= k <= _VECTOR_ROWS else 24*k)*groups*(r-1),
                transition_drive_bytes=24*k*groups*(r-1),
                unpredicted_transition_bcast=groups*(2 if 2 <= k <= _VECTOR_ROWS else rounds),
                leader_current_reduce_bytes=0,
                coordinate_messages=2*len(pairs), coordinate_bytes=96*sum(pairs.values()),
                native_messages=len(pairs), native_bytes=48*sum(pairs.values()),
                peak_owned=max(owned), direct_A_E_bytes=48*sum(owned),
                peak_direct_A_E_bytes=48*max(owned), scratch_bytes_per_step=96*sum(owned)+64*fields,
                peak_scratch_bytes_per_step=96*max(owned)+64)


class _PreviousGroup:
    """Four instance attributes retained by the previous unslotted representation."""
    def __init__(self, g):
        self.name, self._rank_ids = g.name, g._rank_ids
        self.point_ids, self.role = g.point_ids, g.role


def construction_peaks(world, fields, r, k):
    """Python allocation peaks for building and validating one plan, excluding MPI."""
    import tracemalloc
    groups, remainder = divmod(world-fields, r)
    if remainder or groups < 1 or tracemalloc.is_tracing():
        raise ValueError('expected integral groups and an idle allocation tracer')

    def measure(explicit):
        tracemalloc.start()
        try:
            if explicit:
                supplied = (SolverGroup('field', range(fields), role='field'),) + tuple(
                    SolverGroup(f'm{i}', range(fields+i*r, fields+(i+1)*r), range(i*k, (i+1)*k))
                    for i in range(groups))
                plan = ParallelPlan(supplied)
            else:
                plan = ParallelPlan.regular(field_ranks=fields, material_groups=groups,
                                            ranks_per_group=r, points_per_group=k)
            plan.validate(world)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return plan, peak

    explicit, before = measure(True)
    direct, after = measure(False)
    blocks = 0
    for a, b in zip(_plan_blocks(explicit), _plan_blocks(direct), strict=True):
        if a != b:
            raise AssertionError('regular plan changed the broadcast')
        blocks += 1
    return dict(r=r, k=k, explicit_peak_bytes=before, direct_peak_bytes=after, blocks=blocks)


def metadata(world, fields, r, k):
    """One real Python plan replica. Count unique integer IDs above the small-int cache."""
    groups = (world-fields)//r
    supplied = (SolverGroup('field', range(fields), role='field'),) + tuple(
        SolverGroup('m%d' % i, range(fields+i*r, fields+(i+1)*r), range(i*k, (i+1)*k))
        for i in range(groups))
    plan = ParallelPlan(supplied)
    plan.validate(world)
    sz = sys.getsizeof
    entries = _plan_groups(plan)
    header = sz(plan) + sz(vars(plan))
    base = header + sz(supplied)
    def id_bytes(values):
        # Include the retained start/stop/step and cached length of a range.
        ints = (values.start, values.stop, values.step, len(values)) if isinstance(values, range) else values
        return sz(values) + sum(sz(i) for i in ints if i > 256 or i < -5)
    # Warm shared instance keys before estimating the previous per-group layout.
    for _ in range(64):
        _PreviousGroup(entries[1])
    previous = original = base
    for g in supplied:
        old = _PreviousGroup(g)
        common = sz(old) + sz(vars(old)) + sz(g.name) + sz(old.point_ids)
        original += common + sz(g.ranks)
        previous += common + id_bytes(_rank_ids(g))
        base += sz(g) + sz(g.name) + id_bytes(_rank_ids(g))
        if type(g._points) is int:
            if g._points > 256:
                base += sz(g._points)
        elif g._points:
            base += id_bytes(g._points)
    del supplied, old, g
    ids = plan.point_ids
    previous += max(0, len(ids)-257)*sz(257)
    original += (max(0, world-257) + max(0, len(ids)-257))*sz(257)
    bindings = dict.fromkeys(ids, None)
    plan_sizes = [len(pickle.dumps(b, protocol=5)) for b in _plan_blocks(plan)]
    attr = ('model', 'provider', 'backend', 'collective', 'sum', 0.01, None, False, 'performance')
    legacy = (ids, [attr]*len(ids), None, None, 'performance', None)
    old_descriptor_size = len(pickle.dumps(legacy, protocol=5))
    descriptors = (*_binding_description(*legacy[:2]), *legacy[2:])
    descriptor_size = len(pickle.dumps(descriptors, protocol=5))
    del legacy
    binding_bytes = sz(dict(bindings))
    def session_bytes(points):
        session = object.__new__(ResponseSession)
        session._store_bindings(bindings, points)
        keys, _, uniform = session._binding_snapshot
        assert uniform
        return sz(session._local_bindings) + sz(session._binding_snapshot) + id_bytes(keys)
    field_bytes = session_bytes(())
    material_bytes = session_bytes(entries[1].point_ids)
    slotted = base
    field_base = base
    if isinstance(entries, _RegularGroups):
        def group_bytes(g):
            return sz(g) + sz(g.name) + id_bytes(g._rank_ids) + id_bytes(g._points)

        # Account for a single local material group, including its pin table.
        # Use the final group to include non-cached IDs in the estimate.
        local = entries[len(entries)-1]
        shared = (header + sz(entries) + sz(entries.prefix) + sz(entries.count)
                  + id_bytes(entries.ranks) + id_bytes(entries.points)
                  + group_bytes(entries.field))
        field_base = shared + sz(entries.pinned)
        base = shared + sz({groups: local}) + sz(groups) + group_bytes(local)
        # Local binding keys are kept independently of the compact point range.
        material_bytes += sum(sz(p) for p in local.point_ids if p > 256)
    replica = base + material_bytes
    return dict(r=r, k=k, plan_bytes=base, binding_copy_bytes=material_bytes,
                slotted_replica_mib=round((slotted+material_bytes)/2**20, 2),
                replica_bytes=replica, field_replica_bytes=field_base+field_bytes,
                previous_replica_mib=round((previous+material_bytes)/2**20, 2),
                old_replica_mib=round((original+binding_bytes)/2**20, 2),
                field_replica_mib=round((field_base+field_bytes)/2**20, 6),
                replica_mib=round(replica/2**20, 6), four_rank_mib=round(4*replica/2**20, 6),
                all_replicas_tib=round(((world-fields)*replica+fields*(field_base+field_bytes))/2**40, 6),
                dense_field_A_bytes=24*len(ids), plan_blocks=len(plan_sizes),
                plan_receiver_bytes=sum(plan_sizes)*(world-1),
                plan_pickle_bytes=sum(plan_sizes), descriptor_pickle_bytes=descriptor_size,
                previous_descriptor_pickle_bytes=old_descriptor_size,
                descriptor_receiver_bytes=descriptor_size*(world-1))


def layer_admission_peak(groups=9744, per_group=8):
    """Python allocation peaks for one synthetic material rank, excluding inputs."""
    import tracemalloc
    from types import SimpleNamespace as NS
    from salmonpy.distributed import _plan_groups
    from salmonpy.material_response import _BindingRuns, MaterialBinding, _point_owners

    class LocalSession(ResponseSession):
        def _initial_current_records(self):
            return None

    plan = ParallelPlan.regular(field_ranks=FIELD, material_groups=groups,
                                ranks_per_group=64, points_per_group=per_group, first_point=1)
    comm = NS(allgather=lambda value: [value], bcast=lambda value, root: value)
    ctx = NS(group=_plan_groups(plan)[groups], plan=plan, is_leader=True,
             leaders=comm, solver_comm=comm, _dependents=0)
    binding = MaterialBinding('model', NS(identity='init', prepare=lambda c: None),
                              NS(identity='model', execution='collective', reduction='sum',
                                 create_state=lambda *args: NS(close=lambda: None)))
    runs = _BindingRuns((groups*per_group,), (binding,))
    if tracemalloc.is_tracing():
        raise RuntimeError('independent allocation measurement required')
    tracemalloc.start()
    try:
        ids = plan.point_ids
        owners = _point_owners(plan, ids)
        old_peak = tracemalloc.get_traced_memory()[1]
        del ids, owners
    finally:
        tracemalloc.stop()
    tracemalloc.start()
    try:
        session = LocalSession(ctx, runs, dt=.01)
        peak = tracemalloc.get_traced_memory()[1]
        session.close()
    finally:
        tracemalloc.stop()
    return dict(points=groups*per_group, local_points=per_group,
                old_ids_and_owners_peak_bytes=old_peak, layer_session_peak_bytes=peak)


def admission_payloads(groups=9744, per_group=8):
    """Independent protocol-5 payloads for optional point and packet declarations."""
    from salmonpy.material_response import _point_metadata, _point_description, _contract_description
    from salmonpy.timing import TimeSpec, InputPort, OutputPort
    from salmonpy.field_input import FieldContract
    plan = ParallelPlan.regular(field_ranks=FIELD, material_groups=groups,
                                ranks_per_group=64, points_per_group=per_group)
    ids = plan.point_ids
    identity = dict(material_id='model', definition_digest='a'*64,
                    initial_state_id='initial', initial_state_digest='b'*64)
    mapping = {i: f'p{i}' for i in ids}
    record = dict(schema='salmonpy.point-run/1', run_id='synthetic',
                  points=[dict(identity, point_id=mapping[i]) for i in ids])
    metadata = _point_metadata(plan, record, mapping)
    def size(value):
        return len(pickle.dumps(value, protocol=5))
    old_points = size(metadata)
    new_points = size(_point_description(metadata, {'model': identity}))
    del metadata, record, mapping
    timing = TimeSpec(.01, (InputPort('A'),), (OutputPort('j'),))
    contracts = {i: FieldContract(timing, {'A': 'A/c:au'}, (i, 0, 0), 'velocity') for i in ids}
    old_contracts = size([(i, c.timing.to_dict(), dict(c.units), c.position.tolist(),
                           c.position_unit, c.gauge) for i, c in contracts.items()])
    new_contracts = size(_contract_description(ids, contracts, .01))
    return dict(points=len(ids), old_point_bytes=old_points, point_bytes=new_points,
                old_contract_bytes=old_contracts, contract_bytes=new_contracts)


def field_initialization(fields=FIELD, ranks_per_domain=4):
    """Regular two-layer fixture. Logical receiver bytes, not network counters."""
    from time import perf_counter
    from salmonpy._direct_response import _MAP_BLOCK_ROWS
    from salmonpy._point_timing import _GridMap
    from types import SimpleNamespace
    from salmonpy.coupled import _field_indices, _field_input_digest, _field_init_arguments
    from salmonpy.fdtd import _GridObservations, _namelist_chunks
    from salmonpy.geometry import Grid
    from salmonpy.layers import _LayerCells

    if fields < 1 or ranks_per_domain < 1:
        raise ValueError('positive field rank count and domain size required')
    domains = (fields+ranks_per_domain-1)//ranks_per_domain
    grid = Grid((101, 80, 128), (.3, .125, .7))
    cells = _LayerCells((38976, 77952), ((10, 20, 30), (60, 21, 50)),
                        ((29*64, 64), (21*64, 64)))
    n = len(cells)
    ids = range(1, n+1)
    rows = _GridObservations(grid, cells, ids)
    start = perf_counter()
    lib = SimpleNamespace(sp_eh_init_layers=SimpleNamespace())
    view, layers, _, args = _field_init_arguments(lib, cells, ids)
    mapped = _GridMap(view, layer_cells=cells)
    indexed = perf_counter()
    _field_input_digest(('', rows, ''))
    hashed = perf_counter()
    text_bytes = sum(len(line.encode()) for line in _namelist_chunks('', rows, ''))
    rendered = perf_counter()
    indices = _field_indices(cells, ids)
    layer_bytes = len(pickle.dumps(layers, protocol=5))
    # Match the native point-shard block and default four-byte integers.
    blocks = (n+16383)//16384
    return dict(points=n, fields=fields, explicit_index_map_bytes=_GridMap(indices).codes.nbytes,
                index_map_bytes=0 if mapped.codes is None else mapped.codes.nbytes,
                explicit_indices_bytes=indices.nbytes, layer_argument_bytes=args[1].nbytes,
                checkpoint_buffer_bytes=12*min(4096,n), dense_A_E_bytes=48*n,
                explicit_map_blocks=(n+_MAP_BLOCK_ROWS-1)//_MAP_BLOCK_ROWS,
                layer_descriptor_bytes=layer_bytes, layer_receiver_bytes=layer_bytes*(fields-1),
                explicit_map_receiver_bytes=indices.nbytes*(fields-1),
                probe_lines_bytes=text_bytes, dense_probe_read_bytes=text_bytes*fields,
                shared_domains=domains, probe_read_bytes=text_bytes*domains,
                probe_blocks=blocks, probe_count_receiver_bytes=4*(2+blocks+(fields+63)//64)*(fields-1),
                probe_count_scatters=2+blocks, probe_file_count_bcasts=1, probe_scatterv_calls=blocks,
                probe_status_bcasts=1, probe_init_max_votes=3,
                probe_root_counts_offsets_bytes=8*fields,
                probe_send_buffer_bytes=16*min(n,16384), root_site_bytes=4*n,
                index_seconds=indexed-start, digest_seconds=hashed-indexed,
                render_seconds=rendered-hashed)


def output_load(counts, samples, units='au'):
    """Grouped native probes, one unique owner per ordinal. Successful writes only."""
    if not counts or min(counts) < 0 or samples < 0:
        raise ValueError('invalid observation layout')
    header = len(('# probe time Ex Ey Ez Hx Hy Hz unit_system=' + units + '\n').encode())
    reads = [0]*len(counts)
    totals = [sum(counts[i:i+64]) for i in range(0, len(counts), 64)]
    files = len(totals)-totals.count(0)
    points = sum(counts)
    spare = len(counts)-files
    start = prefix = previous_peak = 0
    for group, total in enumerate(totals):
        if not total:
            continue
        width = 1 + (prefix+total)*spare//points - prefix*spare//points
        rows = total*samples
        old_width = min(64, len(counts)-64*group)
        whole, extra = divmod(rows, old_width)
        previous_peak = max(previous_peak, whole*172+header, (whole+bool(extra))*172)
        for slot in range(width):
            span = rows*(slot+1)//width - rows*slot//width
            reads[start+slot] = span*172 + (header if slot == 0 else 0)
        start += width
        prefix += total
    size = sum(counts)*172*samples + files*header
    assert sum(reads) == size
    batch = 16384  # probe_block in salmonpy_point_shards
    writes = [(n+batch-1)//batch for n in counts]
    old_writes = [(n+255)//256 for n in counts]
    return dict(previous_verify_peak_bytes=previous_peak,
                previous_writes_per_sample=sum(old_writes), previous_peak_writes_per_sample=max(old_writes),
                peak_format_chunks=(min(batch, max(counts))+255)//256 if max(counts)>=1024 else int(any(counts)),
                files=files, active_writers=len(counts)-counts.count(0),
                writes_per_sample=sum(writes), peak_writes_per_sample=max(writes),
                data_bytes_per_sample=172*sum(counts), peak_data_bytes_per_sample=172*max(counts),
                samples=samples, total_writes=files+samples*sum(writes), file_bytes=size,
                verify_bytes=sum(reads), verify_peak_bytes=max(reads),
                verify_peak_over_mean=round(max(reads)*len(reads)/size, 2) if size else 0,
                verify_readers=sum(x > 0 for x in reads), close_max_votes=3,
                row_buffer_bytes=172*min(batch,max(counts)),
                total_row_buffer_bytes=172*sum(min(batch,n) for n in counts),
                probe_table_peak_bytes=16*max(counts))


def frame_load(points, fields, previous=259, step=260, columns=4, *, prior_files=None, available=True):
    """Binary history only. Default to a fresh layout at the previous save."""
    from salmonpy._checkpoint_frames import _TARGET, _PART_BYTES, _range
    if min(points, fields, columns, step) < 1 or not 0 <= previous < step:
        raise ValueError('invalid frame layout')
    stride = 24*columns
    def writers(t):
        size = points*t*stride
        return min(points, fields, max(2, (fields+127)//128, (size+_TARGET-1)//_TARGET))
    fresh = writers(step)
    prior = (writers(previous) if previous else 0) if prior_files is None else prior_files
    if not 0 <= prior <= min(points, fields) or bool(prior) != bool(previous):
        raise ValueError('invalid previous writer count')
    begin = previous if available else 0
    count = prior if begin else fresh
    prefix = points*begin*stride
    full = points*step*stride
    delta = full-prefix
    spans = [b-a for a, b in (_range(i, points, count) for i in range(count))]
    return dict(files=count, previous_files=prior, fresh_files=fresh,
                append_from=begin, step=step, columns=columns,
                frame_bytes=full, prefix_bytes=prefix, new_bytes=delta,
                clone_hash_read_bytes=delta, copy_hash_read_bytes=full,
                portable_copy_read_bytes=prefix+full, copy_write_bytes=full,
                full_save_bytes=full, peak_writer_bytes=max(spans)*step*stride,
                payload_files=sum((span*step*stride+_PART_BYTES-1)//_PART_BYTES for span in spans),
                peak_file_bytes=min(_PART_BYTES, max(spans)*step*stride),
                peak_append_bytes=max(spans)*(step-begin)*stride,
                writer_peak_over_mean=round(max(spans)*count/points, 4),
                progress_peak_bytes=8*max(spans))


def sampled_frame_load(points, fields, previous, step, interval):
    """Fresh run with step-only checkpoints at consecutive interval boundaries."""
    if interval < 1 or previous % interval or step != previous + interval:
        raise ValueError('expected consecutive scheduled saves')
    result = frame_load(points, fields, previous//interval, step//interval)
    result.update(accepted_step=step, sample_interval=interval, samples=result.pop('step'))
    return result


def io_profile(world, fields, r, k, layout, samples=260, *, relay_values=None, ownership=None):
    """Use the primary A owner for probes. Optional synthetic values model one repeated save."""
    from salmonpy._checkpoint_frames import (_PACKET, CheckpointHistory, _RELAY_SIZE, _RELAY_ROWS,
                                             _relay_row, _route_vote, _relay_mask, _via_relay,
                                             _RELAY_BUCKETS, _pack_relay_values)
    groups, rest = divmod(world-fields, r)
    if rest or groups < 1 or fields < 4 or k < 1:
        raise ValueError('invalid synthetic layout')
    points = groups*k
    frames = frame_load(points, fields, columns=len(CheckpointHistory.keys))
    # The temporary history includes shared rows, four clocks and SHA-256.
    # Only primary rows enter the persistent frame files.
    owned = [0]*fields
    # One new frame. Mirror _packets batching and suppress local deliveries.
    width = max(1, _PACKET//(24*frames['columns']))
    counts = [0]*fields
    destinations = [Counter() for _ in range(fields)]
    last = [-1]*fields
    packets = [0]*frames['files']
    local_ids = [[] for _ in range(fields)]
    remote = 0
    root_striped = True
    # Frame writers and probes use transport IDs, never material-group order.
    if ownership is not None and len(ownership) != points:
        raise ValueError('expected one owner list per point')
    for g in range(groups):
        block = (ownership[g*k:(g+1)*k] if ownership is not None
                 else owners(g, k, fields, layout))
        for j, entry in enumerate(block):
            for owner in entry:
                owned[owner] += 1
            rank = entry[0]
            dest = (g*k+j)*frames['files']//points
            if rank == 0 and g*k+j != counts[rank]*fields:
                root_striped = False
            if counts[rank] < _RELAY_ROWS:
                local_ids[rank].append(g*k+j)
            destinations[rank][dest] += 1
            if rank != dest:
                remote += 1
                if counts[rank] % width == 0 or last[rank] != dest:
                    packets[dest] += 1
            last[rank] = dest
            counts[rank] += 1
    spool = [n*24*frames['columns'] + CheckpointHistory._times.size + 32 for n in owned]
    frames.update(spool_bytes_per_frame=sum(spool), peak_spool_bytes_per_frame=max(spool),
                  spool_bytes=sum(spool)*frames['step'],
                  spool_read_bytes=sum(spool)*(frames['step']-frames['append_from']))
    if frames['append_from'] == frames['step']-1:
        frames.update(remote_packets=sum(packets), peak_incoming_packets=max(packets),
                      remote_values_bytes=remote*24*frames['columns'], remote_index_bytes=8*remote)
    # One appended sample. Count both legs, including local relay deliveries
    # that never enter MPI. Keep the direct counters for the packet replay.
    def scattered(rank):
        return counts[rank] <= _RELAY_ROWS and len(destinations[rank]) >= 4
    possible = fields >= _RELAY_SIZE and width >= _RELAY_SIZE*_RELAY_ROWS
    if relay_values is not None:
        import numpy as np
        relay_values = np.asarray(relay_values, dtype='<f8')
        if relay_values.shape != (points, 1, frames['columns'], 3):
            raise ValueError('invalid synthetic relay values')
    totals = [0]*(8+2*_RELAY_BUCKETS)
    if possible:
        for rank, dest in enumerate(destinations):
            ballot = [0]*len(totals)
            ids = local_ids[rank]
            implicit = False
            uniform = False
            if scattered(rank):
                implicit = ids == list(range(rank, points, fields))
                if relay_values is not None:
                    block = relay_values[ids].view('<u8')
                    uniform = np.all(block == block[0])
            _route_vote(ballot, rank, fields, points, frames['files'], dest,
                        24*frames['columns'], implicit, uniform)
            totals = [a+b for a,b in zip(totals, ballot)]
    relay = _relay_mask(fields, totals) if possible else 0
    frames['relay_selected'] = bool(relay)
    frames['relay_mask'] = relay
    frames['previous_root_relay'] = (possible and fields <= points <= fields*_RELAY_ROWS
                                     and scattered(0) and root_striped and counts[0] == (points+fields-1)//fields)
    reduced = packets.copy()
    relay_incoming = [0]*len(packets)
    extra = saved_indices = saved_values = 0
    if relay:
        for start in range(0, fields, _RELAY_SIZE):
            if not _via_relay(relay, start, fields, points):
                continue
            leader = _relay_row(start, fields, points)*frames['files']//points
            merged = {}
            for rank in range(start, min(start+_RELAY_SIZE, fields)):
                relay_incoming[leader] += int(rank != leader)
                if not scattered(rank):
                    continue
                if rank != leader:
                    extra += counts[rank]
                    if relay_values is not None:
                        block = relay_values[local_ids[rank]]
                        encoded = _pack_relay_values(block)
                        if isinstance(encoded, bytes):
                            saved_values += block.nbytes-len(encoded)
                    if local_ids[rank] == list(range(rank, points, fields)):
                        saved_indices += counts[rank]
                for row in local_ids[rank]:
                    merged.setdefault(row*frames['files']//points, []).append(row)
                for dest, n in destinations[rank].items():
                    if rank != dest:
                        reduced[dest] -= 1
                        extra -= n
            for dest, ids in merged.items():
                if dest != leader:
                    n = len(ids)
                    if relay_values is not None:
                        block = relay_values[ids]
                        encoded = _pack_relay_values(block)
                        if isinstance(encoded, bytes):
                            saved_values += block.nbytes-len(encoded)
                    if all(b == a+1 for a, b in zip(ids, ids[1:])):
                        saved_indices += n-1
                    reduced[dest] += 1
                    extra += n
    frames.update(routed_packets=sum(relay_incoming)+sum(reduced), routed_peak_writer=max(reduced),
                  total_peak_writer=max(a+b for a, b in zip(relay_incoming, reduced)),
                  relay_bytes=extra*(24*frames['columns']+8)-8*saved_indices-saved_values,
                  saved_value_bytes=saved_values,
                  saved_index_bytes=8*saved_indices, relay_barriers=0)
    return dict(layout=layout, field_ranks=fields, probe_scatterv_receiver_bytes=16*(points-counts[0]),
                probes=output_load(counts, samples), frames=frames,
                distributed_export_10000=distributed_export_load(fields, max(owned), counts, 10000))


def distributed_export_load(fields, owned_peak, primary_counts, steps, columns=4):
    """Logical interval and file counts for the mixed native output path."""
    import numpy as np
    from salmonpy._direct_response import (_history_vote, _history_peaks, _history_layout,
                                            _history_group_size, _history_marker_reader)
    from salmonpy.examples._field_history import _export_interval
    if len(primary_counts) != fields or steps < 1 or not sum(primary_counts):
        raise ValueError('invalid export layout')
    peak = max(primary_counts)
    points = sum(primary_counts)
    digits = len(str(points))
    hot = primary_counts.index(peak)
    largest = _history_vote(0, fields, points, primary_counts[0], hot)
    for rank in range(1, fields):
        np.maximum(largest, _history_vote(rank, fields, points, primary_counts[rank], hot), out=largest)
    peaks, remaining = _history_peaks(largest, fields, points)
    other = int(largest[1])
    def profile(interval, isolate=False):
        full, tail = divmod(steps, interval)
        files = peak_part = transferred = 0
        reads = 0
        for frames, times in ((interval, full), (tail, int(bool(tail)))):
            if times:
                if isolate:
                    width, split = _history_layout(fields, points, peak, hot, other, peaks, remaining,
                                                   frames, columns, digits)
                else:
                    width = _history_group_size(fields, peak, frames, columns, digits)
                    split = {}
                isolated = tuple(split)
                spans = []
                start = 0
                for rank in isolated:
                    spans.append((start, rank))
                    start = rank+1
                spans.append((start, fields))
                repeats = times
                if not reads:  # First publication checks every field rank.
                    reads = fields
                    repeats -= 1
                if repeats:
                    readers = (sum(_history_marker_reader(rank, fields, width, isolated)
                                   for rank in range(fields)) if isolate else fields)
                    reads += repeats*readers
                files += times*sum(split.values())
                for rank, parts in (split or {hot: 1}).items():
                    rows = primary_counts[rank]
                    peak_part = max(peak_part, ((rows+parts-1)//parts)*frames*columns*24)
                    transferred += times*(rows-rows//parts)*frames*columns*24
                files += times*sum(any(primary_counts[i:min(i+width, stop)])
                                   for start, stop in spans for i in range(start, stop, width))
        intervals = full + int(bool(tail))
        return dict(interval=interval, directories=intervals, npz_files=files,
                    marker_reads=reads, ownership_scans=intervals,
                    peak_async_peers=0, peak_packet_budget_bytes=0,
                    peak_owner_part_bytes=peak_part, peak_owner_sent_bytes=0,
                    avoided_split_bytes=transferred,
                    peak_array_bytes=min(steps, interval)*owned_peak*columns*24)
    return dict(previous=profile(128), adaptive=profile(
        _export_interval(fields, owned_peak, peak, columns, digits), isolate=True))


def scheduled_load(profile, steps, interval=None, *, record=True):
    """Fresh step-only run. Compatible prefixes, one new sample per save.
    Counts array payloads, excluding state, JSON, checksums and protocol overhead.
    """
    from types import SimpleNamespace
    from salmonpy.examples._field_history import checkpoint_schedule
    if type(steps) is not int or steps < 1:
        raise ValueError('invalid accepted steps')
    args = SimpleNamespace(steps=steps, checkpoint_interval_steps=interval,
                           checkpoint_interval_seconds=None, stop_after_seconds=None,
                           quarter_checkpoint=interval is None, no_checkpoint_history=not record, save_at=None)
    policy = checkpoint_schedule(args, None, None)
    saves = steps // policy.interval_steps
    n = saves if policy.record_history else 0
    f = profile['frames']
    stride = f['frame_bytes']//f['step']
    # io_profile supplies the routing for a one-frame append with pinned writers.
    from salmonpy._checkpoint_frames import _fresh_writer_count
    initial = _fresh_writer_count(stride//(24*f['columns']), profile['field_ranks'], 1, f['columns'])
    if f['files'] != initial or f['files'] != f['previous_files'] or 'remote_packets' not in f:
        raise ValueError('need stable one-frame routing')
    return dict(interval=policy.interval_steps, saves=saves, samples=n,
                schedule_init_bcasts=1, schedule_init_allreduces=1, schedule_init_allgathers=0,
                schedule_init_vote_bytes=24, schedule_bcasts=saves, schedule_allgathers=0,
                schedule_allreduces=2*saves,
                spool_write_bytes=n*f['spool_bytes_per_frame'],
                peak_rank_spool_bytes=n*f['peak_spool_bytes_per_frame'],
                direct_packets=n*f['remote_packets'], remote_packets=n*f['routed_packets'],
                saved_index_bytes=n*f['saved_index_bytes'], saved_value_bytes=n*f['saved_value_bytes'],
                relay_barriers=n*f['relay_barriers'], extra_bytes=n*f['relay_bytes'],
                remote_bytes=n*(f['remote_values_bytes']+f['remote_index_bytes']+f['relay_bytes']),
                peak_writer_packets=n*f['routed_peak_writer'],
                peak_writer_with_relay=n*f['total_peak_writer'],
                last_payload_bytes=n*stride, total_copy_write_bytes=stride*n*(n+1)//2,
                total_clone_append_bytes=n*stride,
                final_export_array_bytes=steps*stride,
                peak_export_batch_bytes=min(128, steps)*(f['peak_spool_bytes_per_frame']-64))


def fixed_plane(*, automatic=False, coordinate=False):
    """Same 9,744 groups of eight contiguous z sites for every decomposition."""
    plan = ParallelPlan.regular(field_ranks=FIELD, material_groups=(WORLD-FIELD)//64,
                                ranks_per_group=64, points_per_group=8)
    points = {8*g+i: (31, 12*(g//112)+5, 12*(g%112)+2+i)
              for g in range((WORLD-FIELD)//64) for i in range(8)}
    from salmonpy._direct_response import _field_grid_alternatives
    shape, baseline = (64, 1536, 1536), (16, 32, 32)
    alternatives = (_field_grid_alternatives(shape, baseline, coordinate=coordinate) if automatic else
                    [(4,64,64), (2,64,128), (1,128,128), (1,64,256)])
    return compare_field_grids(plan, points, shape, [baseline, *alternatives], coordinate=coordinate)


def joint_profile(world, fields, r, k, points, shape, grid, *, coordinate=False):
    """Replay joint selection, direct/relay routes and common I/O by zero-based ID.

    The coordinate case uses the same synthetic probe and history policies for
    comparison. No coordinate-specific file format or solver state is priced.
    """
    from salmonpy._direct_response import (_coordinate_tiles, _field_grid_alternatives,
                                            _joint_layer_grids)
    groups, rest = divmod(world-fields, r)
    if rest or len(points) != groups*k:
        raise ValueError('layout size mismatch')
    options = dict(field_ranks=fields, material_groups=groups, ranks_per_group=r, points_per_group=k)
    plain = ParallelPlan.regular(**options)
    masks = {}
    grids = [grid, *_field_grid_alternatives(shape, grid, coordinate=coordinate)]
    report = _joint_layer_grids(plain, points, shape, grids, coordinate=coordinate, masks=masks)
    selected = report['selected']
    mask = masks[selected] if report['paired'] else b''
    plan = plain._paired(mask) if mask else ParallelPlan.regular(
        **options, group_by_stripe=report['group_by_stripe'])
    plan.validate(world)
    best = next(c for c in report['candidates'] if c['grid'] == selected
                and c['paired'] == report['paired'] and c['group_by_stripe'] == report['group_by_stripe'])
    owner = (_coordinate_tiles if coordinate else _yee_tiles)(shape, selected, fields)
    ownership = [owner(points[p]) for p in range(groups*k)]
    name = 'coordinate' if coordinate else 'uniform'
    step = traffic(world, fields, r, k, name, ownership=ownership, material_plan=plan)
    for key in ('aj_messages', 'aj_bytes', 'peak_messages', 'peak_bytes', 'peak_owned'):
        if best[key] != step[key]:
            raise AssertionError('route replay differs: '+key)
    io = io_profile(world, fields, r, k, name, ownership=ownership)
    # A/J and shared-port messages have different scopes. Count one
    # exchange of each, not FDTD halo sweeps or internal solver collectives.
    port = 'coordinate' if coordinate else 'native'
    step['link_messages'] = step['relay']['aj_messages'] + step[port+'_messages']
    step['link_bytes'] = step['relay']['aj_bytes'] + step[port+'_bytes']
    step['subgroup_calls'] = step['bcast']+step['reduce']
    step['subgroup_variable_bytes'] = 2*step['subgroup_bytes_each_way']
    step['subgroup_uniform_bytes'] = step['uniform_drive_bytes']+step['subgroup_bytes_each_way']
    # Raw mask bytes, excluding object framing. Two existing broadcasts
    # carry the mask: the selection and the exact plan agreement.
    init = dict(valid_grids=len(masks), point_visits=len(masks)*len(points),
                candidate_masks_bytes=sum(map(len, masks.values())),
                selected_mask_bytes=len(mask), mask_receiver_bytes=2*(world-1)*len(mask),
                plan_pickle_bytes=sum(len(pickle.dumps(block, protocol=5)) for block in _plan_blocks(plan)),
                # Three group-width arrays plus one reference and five field counters.
                counter_bound_bytes=8*(12*groups+5*fields),
                coordinate_index_bytes_per_field=12*len(points) if coordinate else 0)
    if coordinate:
        # Logical payloads during construction, not retained RSS. Dense
        # vectors are compacted to owned rows when performance ports attach.
        from salmonpy._point_timing import _GridMap
        import numpy as np
        raw = np.asarray([points[i] for i in range(len(points))], dtype=np.int64)
        init.update(coordinate_map_code_bytes=_GridMap(raw).codes.nbytes,
                    raw_i64_bytes_per_field=raw.nbytes,
                    dense_local_and_total_A_E_bytes_per_field=96*len(points),
                    packed_local_and_total_A_E_peak_bytes=96*step['peak_owned'],
                    volume_copy_upper_bytes_per_field=8*len(points))
    return dict(baseline=report['candidates'][0], sequential=report['sequential'],
                selected=best, initialization=init, step=step, probes=io['probes'],
                checkpoint=scheduled_load(io, 10000), export=io['distributed_export_10000']['adaptive'])


def joint_summary():
    """Keep the same plane cells while changing only the transport ordering."""
    result = {}
    cells = [(31,12*(g//112)+5,12*(g%112)+2+i)
             for g in range((WORLD-FIELD)//64) for i in range(8)]
    # Interleave neighbors within each pair; transpose all groups for a
    # long-range permutation. Neither permutation changes the physical plane.
    for order, points in (
            ('plane', cells),
            ('interleaved', [cells[i//16*16+i%2*8+i%16//2] for i in range(len(cells))]),
            ('transposed', [cell for j in range(8) for cell in cells[j::8]])):
        for coordinate in (False, True):
            result[order+('_coordinate' if coordinate else '_uniform')] = joint_profile(
                WORLD, FIELD, 64, 8, points, (64,1536,1536), (16,32,32), coordinate=coordinate)
    return result


def material_tree(nodes, algorithm):
    """Synthetic Bcast stages. Reverse stages and edges for Reduce to rank 0."""
    def doubling(ranks, high_first=False):
        size = len(ranks)
        for bit in range((size-1).bit_length()):
            stride = 1 << (((size-1).bit_length()-1-bit) if high_first else bit)
            sources = range(0, size-stride, 2*stride) if high_first else range(min(stride, size-stride))
            yield [(ranks[i], ranks[i+stride]) for i in sources]

    if not nodes:
        raise ValueError('empty material group')
    if algorithm == 'serial':
        return [[(0, i)] for i in range(1, len(nodes))]
    if algorithm in ('low_first', 'high_first'):
        return list(doubling(range(len(nodes)), algorithm == 'high_first'))
    if algorithm != 'hierarchical':
        raise ValueError('unknown material tree')
    local = {}
    for rank, node in enumerate(nodes):
        local.setdefault(node, []).append(rank)
    stages = list(doubling([ranks[0] for ranks in local.values()]))
    # Local trees on distinct nodes progress concurrently.
    from itertools import zip_longest
    for parts in zip_longest(*(doubling(ranks) for ranks in local.values()), fillvalue=()):
        stages.append([edge for part in parts for edge in part])
    return stages


def material_cost(nodes, algorithm, groups, a_packets, j_packets):
    """Logical payloads and synchronous stages, not MPI implementation timings.

    Each packet follows a complete tree. Collective calls are counted once
    per group, while stages describe one group on the step's dependency path.
    """
    stages = material_tree(nodes, algorithm)
    remote = network_rounds = serial_network = local_rounds = 0
    for stage in stages:
        endpoints = Counter()
        crossing = 0
        for src, dst in stage:
            if nodes[src] != nodes[dst]:
                crossing += 1
                endpoints.update((nodes[src], nodes[dst]))
        remote += crossing
        network_rounds += bool(crossing)
        local_rounds += crossing < len(stage)
        # Hypothetical one endpoint slot per node and lockstep round.
        serial_network += max(endpoints.values(), default=0)
    local = len(nodes)-1-remote

    def direction(packets):
        size = sum(packets)*groups
        n = len(packets)
        return dict(calls=n*groups, intra_messages=local*n*groups, inter_messages=remote*n*groups,
                    intra_bytes=local*size, inter_bytes=remote*size,
                    stages=len(stages)*n, inter_stages=network_rounds*n, intra_stages=local_rounds*n,
                    one_slot_inter_stages=serial_network*n)
    return dict(A=direction(a_packets), J=direction(j_packets),
                combined=direction((*a_packets, *j_packets)))


def drive_tree_cost(nodes, solver_tree, groups, a_packets, j_packets):
    """Default performance path: shared-domain A and unchanged solver SUM."""
    flat = material_cost(nodes, solver_tree, groups, a_packets, j_packets)
    counts = Counter(nodes)
    if len(counts) in (1, len(nodes)):
        return flat
    drive = material_cost(nodes, 'hierarchical', groups, a_packets, [])['A']
    # One representative Bcast and one Bcast in each multi-rank domain.
    drive['calls'] *= 1 + sum(n > 1 for n in counts.values())
    current = flat['J']
    return dict(A=drive, J=current, combined={k: drive[k]+current[k] for k in drive})


def material_summary():
    """Four ranks per node, aligned groups, fixed 77,952 points, all rows SUM."""
    from salmonpy._direct_response import _VECTOR_ROWS
    rows = []
    for r in (8, 16, 32, 64, 128, 256, 512):
        k = r//8
        groups, rest = divmod(WORLD-FIELD, r)
        assert not rest and FIELD % 4 == 0 and k <= min(_VECTOR_ROWS, _CURRENT_SUM_ROWS)
        drives = dict(variable=[24*k], uniform=[32] if k > 1 else [24])
        if k > 1:
            drives['unexpected_transition'] = [32, 24*k-32]
        for placement in ('contiguous', 'cyclic'):
            nodes = [i//4 if placement == 'contiguous' else i%(r//4) for i in range(r)]
            for algorithm in ('serial', 'low_first', 'high_first', 'hierarchical'):
                rows.append(dict(r=r, k=k, groups=groups, nodes_per_group=r//4,
                                 placement=placement, algorithm=algorithm,
                                 drive_only={name: drive_tree_cost(nodes, algorithm, groups, packets, [24*k])
                                             for name, packets in drives.items()},
                                 cases={name: material_cost(nodes, algorithm, groups, packets, [24*k])
                                        for name, packets in drives.items()}))
    return rows


def cumulative_load(report, *, checkpoint=False):
    """Full-machine baseline keeps observation export but omits checkpoint saves.

    The optional scheduled case uses the same layout and final observation
    arrays. These are logical volumes, not a prediction of elapsed time.
    """
    steps = report['steps']
    io = report['checkpoint_io']['default']
    control = report['checkpoint_io']['save_control']
    schedule = report['policies']['default']
    saves = schedule['saves'] if checkpoint else 0
    if checkpoint and saves != io['saves']:
        raise ValueError('checkpoint count differs from schedule')
    material = {}
    for row in report['material_trees']:
        if (row['r'] != io['r'] or row['placement'] != 'contiguous'
                or row['algorithm'] not in ('low_first', 'high_first')):
            continue
        # Reference trees for unchanged J SUM. No assumption about vendor selection.
        material[row['algorithm']] = {
            case: {direction: {key: steps*value for key, value in costs.items()}
                   for direction, costs in directions.items()}
            for case, directions in row['drive_only'].items()
            if case in ('uniform', 'variable')}
    layouts = {}
    for name, layout in report['layouts'].items():
        relay, export = layout['relay'], layout['export']
        layouts[name] = dict(aj_messages=steps*relay['aj_messages'],
                             aj_bytes=steps*relay['aj_bytes'],
                             peak_messages_per_step=relay['peak_messages'],
                             peak_over_mean=relay['peak_over_mean'],
                             export_files=export['npz_files'],
                             export_collectives=export['publication_allreduces']+export['publication_reduces']
                             +export['publication_bcasts'])
    return dict(material=material, layouts=layouts, checkpoint_saves=saves,
                callback_world_votes=saves*control['callback_allreduces'],
                callback_leader_votes=saves*control['callback_leader_allreduces'],
                callback_bytes=saves*control['callback_tree_bytes'],
                callback_stages=saves*control['callback_tree_stages'],
                pack_write_bytes=saves*io['pack_write_bytes'],
                verification_read_bytes=io['verification_read_all'] if checkpoint else 0,
                sha_input_bytes=io['sha_bytes_all'] if checkpoint else 0,
                checkpoint_peak_inodes=io['peak'] if checkpoint else 0,
                export_array_bytes=schedule['final_export_array_bytes'])


def relay_tree(peers, budget, helpers, depth):
    from salmonpy._direct_response import _relay_tree
    return _relay_tree(peers, budget, helpers, depth)


def relay_tree_cost(tree, rows=8):
    """A and J combined. Node peaks count field endpoints, four ranks per node."""
    compact = Counter()
    leaves = [0]*len(tree)
    hops = [0]*len(tree)
    for rank in reversed(range(len(tree))):
        compact[rank//4] += 2*(len(tree[rank])+int(rank != 0))
        for child in tree[rank]:
            leaves[rank] += leaves[child] if child < len(tree) else 1
            hops[rank] = max(hops[rank], 1+(hops[child] if child < len(tree) else 0))
    peak = 2*max(len(edges)+int(i != 0) for i, edges in enumerate(tree))
    return dict(helpers=len(tree)-1, peak_messages=peak, messages=2*(leaves[0]+len(tree)-1),
                extra_bytes=48*rows*sum(leaves[1:]), stages=2*hops[0],
                compact_node_peak=max(compact.values()), distinct_node_peak=peak)


def relay_depth_summary():
    """Independent owner trees under the production budget, without MPI."""
    from salmonpy._direct_response import _model_budgets, _RELAY_MAX_HELPERS
    groups = (WORLD-FIELD)//64
    cases = {}
    for name, counts in (('hot', (1218,)), ('multi_hot', (609, 609)),
                         ('uneven_hot', (913, 305)), ('spare', (609,)),
                         ('multi_spare', (305, 304))):
        volumes = [0]*FIELD
        ranks = tuple((16 if name == 'multi_spare' else 8)*i for i in range(len(counts)))
        for rank, count in zip(ranks, counts):
            volumes[rank] = count*384
        for i in range(groups-sum(counts)):
            volumes[32+i] = 384
        budgets = _model_budgets(ranks, volumes)
        # One owner has no competing claim. A second hop can use the
        # remainder beyond the one-hop cap without exceeding 1/8 globally.
        if len(ranks) == 1:
            budgets[ranks[0]] = sum(volumes)//8
        cases[name] = []
        for depth in (1, 2):
            costs = [relay_tree_cost(relay_tree(n, budgets[r]//384, _RELAY_MAX_HELPERS, depth))
                     for r, n in zip(ranks, counts)]
            cases[name].append(dict(owners=costs, peak=max(c['peak_messages'] for c in costs),
                                    extra_bytes=sum(c['extra_bytes'] for c in costs),
                                    base_bytes=sum(volumes)))
    return cases


def scale_summary():
    """Fixed 77,952 sites, four consecutive field ranks per node, logical bytes."""
    def select(data, names):
        return {name: data[name] for name in names.split()}

    sweep = []
    for r in (8, 16, 32, 64, 128, 256, 512):
        k = r//8
        t = traffic(WORLD, FIELD, r, k, 'grouped')
        sweep.append(dict(r=r, k=k, **select(t, 'groups points aj_messages aj_bytes peak_messages '
                          'node_peak_messages bcast reduce subgroup_bytes_each_way '
                          'uniform_drive_bytes transition_drive_bytes unpredicted_transition_bcast leader_current_reduce_bytes'),
                          material_A_J_bytes=48*k))
    layouts = {}
    for layout in (*LAYOUTS, 'multi_hot', 'uneven_hot', 'spare', 'multi_spare'):
        t = traffic(WORLD, FIELD, 64, 8, layout)
        io = io_profile(WORLD, FIELD, 64, 8, layout)
        layouts[layout] = dict(
            step=select(t, 'previous_peak_waits best_peak_waits worst_peak_waits '
                        'aj_messages aj_bytes peak_messages peak_bytes node_peak_messages '
                        'node_peak_bytes peak_over_mean idle peak_direct_A_E_bytes '
                        'peak_scratch_bytes_per_step coordinate_messages coordinate_bytes'),
            relay=t['relay'], probes=io['probes'],
            export=io['distributed_export_10000']['adaptive'],
            checkpoint=select(scheduled_load(io, 10000), 'direct_packets remote_packets remote_bytes peak_writer_packets peak_writer_with_relay extra_bytes saved_index_bytes relay_barriers'))
        # Successful interval publication with one stable coverage generation.
        # Exclude initial sparse routing and final distributed validation.
        export = layouts[layout]['export']
        export['previous_publication_collectives'] = 8*export['directories']+2
        export['publication_allreduces'] = 2*export['directories']+3
        export['publication_reduces'] = export['directories']
        export['publication_bcasts'] = 2*export['directories']
        # Typed setup and publication codes, excluding MPI protocol overhead.
        export['status_bcast_payload_bytes_per_receiver'] = (1+8)*export['directories']
        export['admission_vote_bytes_per_rank_per_interval'] = 15*8
        export['reference_bcasts_saved'] = export['directories']
        if layout == 'grouped':
            policies = dict(default=scheduled_load(io, 10000), every100=scheduled_load(io, 10000, 100),
                            state_only=scheduled_load(io, 10000, record=False))
    grids = {}
    for coordinate in (False, True):
        report = fixed_plane(automatic=True, coordinate=coordinate)
        base = report['candidates'][0]
        best = next(c for c in report['candidates'] if c['grid'] == report['selected'])
        keys = 'grid aj_messages aj_bytes peak_messages peak_bytes'
        grids['coordinate' if coordinate else 'uniform'] = [select(c, keys) for c in (base, best)]
    # Float64 equivalents for the elapsed-time report, excluding self and
    # the previous object collective's serialization overhead.
    report = dict(world=WORLD, field=FIELD, nodes=WORLD//4, steps=10000, probe_samples=260,
                sweep=sweep, layouts=layouts, policies=policies, grids=grids, joint=joint_summary(),
                material_trees=material_summary(), checkpoint_io=checkpoint_summary(),
                plan=metadata(WORLD, FIELD, 64, 8), construction=construction_peaks(WORLD, FIELD, 64, 8),
                admission=layer_admission_peak(), initialization=field_initialization(),
                elapsed_list_bytes=sys.getsizeof([None]*WORLD)+WORLD*sys.getsizeof(0.0),
                previous_elapsed_logical_bytes=8*WORLD*(WORLD-1),
                elapsed_logical_bytes=8*(WORLD-1), elapsed_root_buffer_bytes=8*WORLD,
                distributed_elapsed_logical_bytes=0)
    report['relay_depth'] = relay_depth_summary()
    report['cumulative'] = cumulative_load(report)
    report['cumulative_with_checkpoint'] = cumulative_load(report, checkpoint=True)
    return report


def relay_samples(rows, batches=16):
    """Synthetic four-column vector records, never solver or checkpoint data."""
    import numpy as np

    shape = (batches, rows, 1, 4, 3)
    phase = np.linspace(0.01, 9.5, batches*rows).reshape(batches, rows, 1, 1, 1)
    angle = phase + np.arange(4).reshape(1, 1, 1, 4, 1)*0.17
    wave = np.sin(angle + np.array([0., .3, .8])) * np.array([1., .4, .02, .021]).reshape(1, 1, 1, 4, 1)
    yield 'zero', np.zeros(shape, dtype='<f8')
    yield 'uniform', np.repeat(wave[:, :1], rows, axis=1).astype('<f8')
    yield 'polarized', (wave * [1., 0., 0.]).astype('<f8')
    yield 'smooth', wave.astype('<f8')
    yield 'noise', np.random.default_rng(42).standard_normal(shape).astype('<f8')


def relay_benchmark():
    """Codec-only, serial cost per message. Decimal MB/s. No transport or file I/O."""
    import platform
    import tracemalloc
    from statistics import median
    from time import perf_counter_ns
    import numpy as np
    from salmonpy._checkpoint_frames import _pack_relay_values, _unpack_relay_values

    def measure(fn, items):
        repeats = max(1, 131072 // sum(x.nbytes if isinstance(x, np.ndarray) else len(x) for x in items))
        samples = []
        for _ in range(7):
            start = perf_counter_ns()
            for _ in range(repeats):
                for item in items:
                    fn(item)
            samples.append((perf_counter_ns()-start)/(repeats*len(items)*1000))
        # Trace separately so allocation instrumentation cannot skew the timing.
        tracemalloc.start()
        try:
            for item in items:
                fn(item)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return median(samples), peak

    def unpack(item):
        return _unpack_relay_values(item, 4) if isinstance(item, bytes) else item

    results = []
    for rows in (16, 32, 128, 1024):
        for name, samples in relay_samples(rows):
            blocks = list(samples)
            packets = [_pack_relay_values(x) for x in blocks]
            if any(unpack(p).tobytes() != x.tobytes() for x, p in zip(blocks, packets)):
                raise ValueError('relay byte mismatch')
            encoded = [p for p in packets if isinstance(p, bytes)]
            saving = sum(blocks[0].nbytes-len(p) for p in encoded)/len(blocks)
            pack_us, pack_peak = measure(_pack_relay_values, blocks)
            unpack_us, unpack_peak = measure(unpack, packets) if encoded else (0., 0)
            cost = pack_us + unpack_us
            results.append(dict(rows=rows, sample=name, accepted=len(encoded), batches=len(blocks),
                                saved_percent=round(100*saving/blocks[0].nbytes, 2),
                                pack_us=round(pack_us, 3), unpack_us=round(unpack_us, 3),
                                pack_peak_bytes=pack_peak, unpack_peak_bytes=unpack_peak,
                                break_even_MB_s=round(saving/cost, 2),
                                net_us={rate: round(saving/rate-cost, 3) for rate in (100, 1000, 10000)}))
    return dict(machine=platform.machine(), python=platform.python_version(), numpy=np.__version__,
                encoding="representative-row", results=results)


def electronic_forecast(weights, previous=None):
    """One observed group in communicator order, including record headers."""
    from salmonpy._coupled_checkpoint import _cut_score
    from itertools import accumulate
    total = sum(weights)
    count = len(weights)
    if count < 2 or min(weights) <= 0:
        raise ValueError('expected at least two positive rank sizes')
    best, _, cut = min(_cut_score(prefix, total, i, count)
                       for i, prefix in enumerate(accumulate(weights[:-1]), 1))
    def peak(at):
        left = sum(weights[:at])
        return max(left, total-left)
    return dict(used_cut=previous, next_cut=cut, peak_bytes=peak(previous) if previous else total,
                equal_rank_bytes=peak(count//2), best_bytes=best)


def electronic_budget(hot):
    """Stable skew after an accepted save. Compare two-way and bounded multi-way packing."""
    from itertools import accumulate
    from salmonpy._checkpoint_inventory import _RECORD
    from salmonpy._coupled_checkpoint import _ELECTRONIC_EXTRA_FILES, _electronic_refinements
    groups = (WORLD-FIELD)//64
    if not 1 <= hot <= groups:
        raise ValueError('expected at least one hot group')
    weights = tuple(8*((64 if i < 8 else 1)*(1 << 20)+_RECORD.size) for i in range(64))
    prefix = tuple(accumulate(weights, initial=0))
    selected = min(hot, _ELECTRONIC_EXTRA_FILES)
    offsets = dict.fromkeys(range(selected), prefix)
    refined = _electronic_refinements(offsets, dict.fromkeys(offsets, prefix[-1]),
                                      _ELECTRONIC_EXTRA_FILES, prefix[-1] if hot > selected else 0)
    baseline = electronic_forecast(weights)
    peak = prefix[-1] if hot > selected else 0
    extra = 0
    for i in offsets:
        cuts = (refined[i] or (baseline['next_cut'],)) if i in refined else ()
        extra += len(cuts)
        for start, stop in zip((0, *cuts), (*cuts, len(weights))):
            peak = max(peak, prefix[stop]-prefix[start])
    return dict(hot=hot, two_way_peak=prefix[-1] if hot > selected else baseline['best_bytes'],
                peak_pack_bytes=peak, previous_files=groups+selected, electronic_files=groups+extra,
                added_files=extra, forecast_header_bytes=(0 if hot > selected else selected*64*8*_RECORD.size))


def electronic_replay(reversals=(False, False, True, True)):
    """Two-way baseline comparing scheduled cuts with the last observed optimum."""
    from salmonpy._coupled_checkpoint import _predict_cut
    from salmonpy._checkpoint_inventory import _RECORD
    from salmonpy._coupled_checkpoint import _ELECTRONIC_SPLIT_BYTES, _ELECTRONIC_EXTRA_FILES
    base = checkpoint_io()
    r, k = base['r'], base['k']
    weights = tuple(k*((64 if i < 8 else 1)*(1 << 20)+_RECORD.size) for i in range(r))
    count = min(16, _ELECTRONIC_EXTRA_FILES) if sum(weights) > _ELECTRONIC_SPLIT_BYTES else 0
    previous = last = None
    history = ()
    rows = []
    for step, reverse in enumerate(reversals, 1):
        sizes = weights[::-1] if reverse else weights
        row = electronic_forecast(sizes, previous)
        baseline = electronic_forecast(sizes, last)
        last = row['next_cut']
        row['next_cut'], history = _predict_cut(history, last)
        row.update(save=step, observed_cut=last, lagged_bytes=baseline['peak_bytes'],
                   split_groups=count if previous else 0,
                   header_reads=count*(2 if previous else 1),
                   header_bytes=count*r*k*_RECORD.size,
                   electronic_files=base['packs']['electronic']+(count if previous else 0))
        rows.append(row)
        previous = row['next_cut'] if count else None
    return rows


def checkpoint_io(world=WORLD, fields=FIELD, r=64, k=8, saves=4, record=True,
                  electronic=1 << 20, field=8 << 20, metadata=4096, direct=True, field_width=None):
    """Scheduled packed saves, field ranks first, equal bodies, no shared sites.

    Counts logical bytes, not device traffic. Excludes filenames, variable
    manifests and filesystem overhead. Only successful rotations are bounded.
    """
    from salmonpy._checkpoint_inventory import RANK_WIDTH, RANGE_WIDTH, _RECORD, _LENGTH, _parallel_hash, _reuse_pass
    from salmonpy._coupled_checkpoint import (
        _FIELD_SAVE_WIDTH, _FIELD_WIDTH as block_width, _WRITE_GROUP, _BATCH_BYTES, _BATCH_MEMBERS,
        _ELECTRONIC_SPLIT_BYTES, _ELECTRONIC_EXTRA_FILES)
    from salmonpy._checkpoint_frames import _fresh_writer_count, _PART_BYTES

    _FIELD_WIDTH = _FIELD_SAVE_WIDTH if field_width is None else field_width
    if type(_FIELD_WIDTH) is not int or _FIELD_WIDTH < 1 or block_width % _FIELD_WIDTH:
        raise ValueError('field save width must divide the field block')

    def blocks(n, width):
        return (n + width - 1) // width

    matter = world - fields
    if min(fields, matter, r, k, saves, electronic, field, metadata) < 1 or matter % r:
        raise ValueError('expected complete, positive groups and saves')
    groups = matter // r
    points = groups * k
    writers = _fresh_writer_count(points, fields, 1, 4) if record else 0
    # Only a successful earlier publication can supply a layout.
    # Equal-size groups tie for the peak. If one must remain whole, the
    # planner skips both header reads and splits for all of them.
    selected = (groups if groups <= _ELECTRONIC_EXTRA_FILES and r > 1
                and r*k*(electronic+_RECORD.size) > _ELECTRONIC_SPLIT_BYTES else 0)
    extra = selected if saves > 1 else 0
    forecast_bytes = selected*r*k*_RECORD.size if r > 2 else 0
    packs = dict(electronic=groups+extra, field=blocks(fields, _FIELD_WIDTH),
                 ranks=blocks(world, RANK_WIDTH))
    records = dict(electronic=matter*k, field=fields, ranks=world)
    scratch = fields if record else 0
    sample = points*96 if record else 0

    def generation(i):
        if not i:
            return 0
        frames = 0
        if writers:
            q, remainder = divmod(points, writers)
            frames = ((writers-remainder)*blocks(q*i*96, _PART_BYTES)
                      + remainder*blocks((q+1)*i*96, _PART_BYTES))
        return sum(packs.values()) - (extra if i == 1 else 0) + frames + 3  # directory and two JSON files

    last, old = generation(saves), generation(saves-1)
    # Path-only producers have one live binary each in slot zero. All slots vote before
    # rank records. complete.tmp is renamed, not copied.
    staging = old + 1 + groups + extra + packs['field'] + (0 if direct else world) + scratch
    publication = old + last + int(bool(old)) + scratch
    removed = sum(generation(i)-1 for i in range(1, saves))
    current = removed + last - generation(1)
    state = matter*k*electronic + fields*field
    staged = 0 if direct else state
    body = state + world*metadata
    header = _RECORD.size*(matter*k + fields + packs['ranks']*RANK_WIDTH)
    # Initial ordered file digest per pack. Each nonleader also reads
    # its own bodies and slot descriptors. No peer reads the format tag.
    remote_e = (matter-packs['electronic'])*k
    remote_f = fields-packs['field']
    extra_reads = remote_e*(electronic+_RECORD.size) + remote_f*(field+_RECORD.size)
    # Nonleader directory reads per save, excluding filesystem retries.
    old_directory_reads = 2*remote_e + 3*remote_f
    directory_reads = remote_e//k + 2*remote_f
    # The first generation precedes adaptive splitting.
    extra_all = saves*extra_reads + extra*k*(electronic+_RECORD.size)
    # A paired peer reads one additional directory slice, but can omit
    # its body when the leader can compare its own retained bytes instead.
    def paired_savings(splits):
        e = ((groups-splits)*int(r >= 3) + splits*(int(r//2 >= 3)+int((r+1)//2 >= 3)))
        f = fields//_FIELD_WIDTH*int(_FIELD_WIDTH >= 3) + int(fields%_FIELD_WIDTH >= 3)
        directory = (e*k+f)*_RECORD.size
        reused = (e*k*electronic*int(_reuse_pass(k*electronic, k*electronic))
                  + f*field*int(_reuse_pass(field, field)))
        return reused, directory

    reused, directory = paired_savings(extra)
    first_reused, first_directory = paired_savings(0)
    extra_reads += directory-reused
    extra_all += first_directory-first_reused+(saves-1)*(directory-reused)
    # After the rendezvous only multi-rank packs are reread. The final
    # pass hashes the entire file and each member body, without reusing
    # producer bytes. Exclude singleton tails and singleton split pieces.
    def final_pass(splits):
        full, tail = divmod(fields, _FIELD_WIDTH)
        widths = ((full, _FIELD_WIDTH, 1, field), (1, tail, 1, field),
                  (groups-splits, r, k, electronic), (splits, r//2, k, electronic),
                  (splits, r-r//2, k, electronic))
        files = read = hashed = 0
        for number, width, members, size in widths:
            if width > 1:
                files += number
                slots = number*width*members
                read += slots*(size+_RECORD.size)
                hashed += slots*(2*size+_RECORD.size)
        return files, read, hashed

    final_files, final_read, final_sha = final_pass(extra)
    _, first_read, first_sha = final_pass(0)
    final_all = first_read+(saves-1)*final_read
    sha = 3*body+header-reused+final_sha
    # Include possible overlap with rank-pack verification at the same rank.
    def leader(i, count, size, own):
        n = min(world-i, RANK_WIDTH) if i % RANK_WIDTH == 0 else 0
        total = (2*own + metadata + count*(size + _RECORD.size)
                 + 2*n*metadata + (RANK_WIDTH*_RECORD.size if n else 0))
        helper = count*size if _parallel_hash(count*size, count) else 0
        if count*size > own:
            total += count*(2*size+_RECORD.size)
            helper *= 2
        if n and _parallel_hash(n*metadata, n):
            helper += n*metadata
        return total, total-helper, helper

    # Compare the aligned leaders, including partial field and JSON packs.
    def leader_loads():
        for i in range(0, fields, _FIELD_WIDTH):
            yield leader(i, min(fields-i, _FIELD_WIDTH), field, field)
        for i in range(fields, world, r):
            if i-fields < extra*r:
                cut = r//2
                yield leader(i, cut*k, electronic, k*electronic)
                yield leader(i+cut, (r-cut)*k, electronic, k*electronic)
            else:
                yield leader(i, r*k, electronic, k*electronic)
        for i in range(fields + (-fields % RANK_WIDTH), world, RANK_WIDTH):
            if (i-fields) % r:
                yield leader(i, 0, 0, k*electronic)

    peak = caller = helper = 0
    for total, main, offloaded in leader_loads():
        peak = max(peak, total)
        caller = max(caller, main)
        helper = max(helper, offloaded)
    # Ascending point slots and equal-size electronic members.
    batch = min(k, _BATCH_MEMBERS, max(1, _BATCH_BYTES//electronic)) if direct else 1
    batches = blocks(k, batch)
    buffered = batch + int(batch < k and batch < _BATCH_MEMBERS and batch*electronic < _BATCH_BYTES)
    def prefix_slots(n, width):
        full, tail = divmod(n, width)
        return (full*width*(width+1) + tail*(tail+1))//2

    entries = prefix_slots(fields, _FIELD_WIDTH) + prefix_slots(world, RANK_WIDTH)
    prefix = _LENGTH.size*entries
    max_writers = (r+1)//2 if extra == groups else r
    return dict(world=world, fields=fields, r=r, k=k, saves=saves, record=record,
                field_width=_FIELD_WIDTH,
                split_groups=extra, forecast_header_bytes_all=forecast_bytes*saves,
                forecast_header_reads_all=selected*(2*saves-1) if r > 2 else 0,
                layout_pairs_all=selected*(saves-1),
                bytes_per_record=[electronic, field, metadata], packs=packs,
                records=records, reservations=matter*batches+fields+world,
                electronic_batch=batch, unbatched_reservations=sum(records.values()),
                contenders=[max_writers, 1, 1], shared_cursor_locks=matter*batches,
                slot_locks=fields+world, prefix_read_bytes=prefix,
                interleaved_prefix_read_bytes=_RECORD.size*entries,
                file_reservations=[max_writers*batches, min(fields, _FIELD_WIDTH), min(world, RANK_WIDTH)],
                serial_reservations=[max_writers*batches, 1, 1],
                manifest_writers=blocks(world, _WRITE_GROUP), frame_writers=writers,
                direct=direct, temporary_creates=0 if direct else matter*k+fields,
                buffered_body_per_rank=max(buffered*electronic, field) if direct else 0,
                scratch=scratch, latest=last,
                staging_peak=staging, publication_peak=publication,
                peak=max(staging, publication), pack_bytes=body+header,
                final_pass_files=final_files, final_pass_bytes=final_read,
                final_pass_bytes_all=final_all, sha_bytes=sha, max_rank_sha=peak,
                sha_bytes_all=3*body+header-first_reused+first_sha+(saves-1)*sha,
                paired_body_saved=reused, paired_header_bytes=directory,
                max_caller_sha=caller, max_helper_sha=helper,
                sha_max_over_mean=peak*world/sha,
                state_staging_read_bytes=staged, state_staging_write_bytes=staged,
                pack_write_bytes=body+header+_RECORD.size*matter*k,
                verification_read_bytes=body+header+extra_reads+final_read,
                verification_read_all=saves*(body+header)+extra_all+final_all,
                member_reread_bytes=extra_reads,
                member_directory_reads=directory_reads,
                previous_member_directory_reads=old_directory_reads,
                repeated_tag_bytes_saved=(remote_e+remote_f)*_LENGTH.size,
                history_copy_write_all=sample*saves*(saves+1)//2,
                history_clone_append_all=sample*saves,
                history_spool_write_all=(sample+64*scratch)*saves,
                capture_member_checks=saves if world > 1 else removed+last-1,
                reused_extent_stamps=removed+last-1-saves if world > 1 else 0,
                capture_range_bytes_avoided=saves*world*RANGE_WIDTH,
                state_and_pack_io_all=extra_all+final_all+saves*(forecast_bytes+prefix+2*staged+2*(body+header)
                                            + _RECORD.size*matter*k),
                rotations=dict(unlinks=removed, member_checks=2*removed+2*current+(saves-1),
                               directory_lists=4*(saves-1),
                               manifest_reads=2*(saves-1),
                               manifest_read_floor=2*(saves-1)*world*RANGE_WIDTH))


def publication_traffic():
    """Synthetic first save, three control tags, pickle protocol 5, no MPI framing."""
    import pickle
    from salmonpy import _coupled_checkpoint as cp
    from salmonpy._checkpoint_inventory import RANK_WIDTH, rank_pack
    layout = checkpoint_io()
    size, fields = layout['world'], layout['fields']
    width = cp._WRITE_GROUP
    stamps = {}
    def add(rank, name):
        stamps.setdefault(rank//width, {})[name] = cp._STAMP.pack(1, rank, 100, 0, 0)
    for i in range(0, size, RANK_WIDTH):
        add(i, rank_pack(i))
    for i in range(0, fields, cp._FIELD_SAVE_WIDTH):
        add(i, cp._field_pack_name(i))
    for i in range(fields, size, layout['r']):
        add(i, cp._group_file(i))
    # Consecutive history owners, one part each.
    for i in range(layout['frame_writers']):
        add(i, f'frames-{i}.bin')
    add(0, 'frames.json')
    # One tab and newline per rank plus a synthetic name + hex digest entry.
    def length(entries):
        return sum(len(name)+72 for name in entries)
    base = len(cp.BLOCK_PREFIX) + 2*size + sum(map(length, stamps.values())) + len(cp.RANGE_PREFIX)+3
    def wire(packet):
        return len(pickle.dumps(packet, protocol=5))
    def verify(entries):
        return (None, len(entries), int('frames.json' in entries), entries) if entries else (None, 0, 0)
    flat = tree = root = writers = 0
    start = len(cp.BLOCK_PREFIX)
    _, branches = cp._publication_route(size, 0)
    for leader, begin, end in branches:
        parent, children = cp._publication_route(size, leader)
        assert parent == 0
        combined = {}
        left = start
        for writer, first, last in ((leader, begin, leader), *children):
            entries = stamps.get(first//width, {})
            stop = start + 2*(last-first+1) + length(entries)
            report = (None, first, last, start, stop)
            remaining = wire((None, base)) + wire(verify(entries))
            flat += wire(report+(bytes(32),)) + remaining
            if writer != leader:
                tree += wire(report) + remaining
            combined.update(entries)
            start = stop
            writers += 1
        root += wire((None, begin, end, left, start)) + wire((None, base)) + wire(verify(combined))
    return dict(writers=writers, messages=3*writers, root_messages=3*len(branches),
                root_bytes=root, flat_bytes=flat, tree_bytes=tree+root,
                stamps=sum(map(len, stamps.values())))


def save_control(world=WORLD, fields=FIELD, r=64, k=8, saves=4):
    """Successful native saves. Count logical bytes, excluding MPI framing and solver state.

    Serialize just the compatibility and ranks envelope with the actual writer.
    Tree depths are reference algorithms, not predictions of MPI vendor choices.
    """
    from salmonpy import checkpointing as ck, _coupled_checkpoint as cp
    from salmonpy._checkpoint_inventory import RANGE_WIDTH
    if min(fields, world-fields, r, k, saves) < 1 or (world-fields) % r:
        raise ValueError('expected positive complete groups and saves')
    matter = (world-fields)//r
    plan = ParallelPlan.regular(field_ranks=fields, material_groups=matter,
                                ranks_per_group=r, points_per_group=k)
    groups = ck._SaveGroupRows(plan)

    def report(g):
        cap = ck.CheckpointCapability('mock/1', ('save', 'restore'), (len(g['ranks']),)).to_dict()
        body = dict(rank=g['ranks'][0], group=g['name'], field=cap if g['role']=='field' else None,
                    states={str(p): cap for p in g['point_ids']})
        return None, None, body

    rows = ck._ParticipantRows(world, groups, map(report, groups))
    record = dict(schema='salmonpy.direct-compatibility/1', groups=groups, participants=rows)
    disk = ck._disk_compatibility(record)

    def length(value):
        return sum(len(chunk.encode('utf-8')) for chunk in cp._completion_chunks(
            dict(compatibility=value, ranks=world)))

    before, after = length(record), length(disk)
    # Replace the envelope braces with the fixed range table as a conservative
    # lower bound. File entries, signature, timing and other headers are extra.
    floor = world*RANGE_WIDTH + after - 2
    depth = (world-1).bit_length()
    world_votes = min(k, 2)
    middle = k - world_votes
    # Active material groups reduce locally and broadcast the decision.
    # The field leader votes, but its peers wait for the terminal world vote.
    local_edges = matter*(r-1)
    # A single material group decides the middle slots locally.
    leader_edges = matter if matter > 1 else 0
    middle_depth = (r-1).bit_length() + leader_edges.bit_length()
    return dict(declarations=len(disk.get('group_declarations', rows)),
                compatibility_bytes=after, previous_compatibility_bytes=before,
                manifest_floor=floor, rotation_read_floor=2*(saves-1)*floor,
                compatibility_write_saved=saves*(before-after),
                rotation_read_saved=2*(saves-1)*(before-after),
                full_admission_hashes_if_unchanged=1, previous_full_admission_hashes=2,
                callback_allgathers=0, previous_callback_allgathers=k+1,
                callback_allreduces=world_votes, callback_leader_allreduces=middle if leader_edges else 0,
                callback_group_reduces=middle*matter if r > 1 else 0,
                callback_group_bcasts=middle*matter if r > 1 else 0,
                callback_vote_buffer_bytes=16, callback_world_input_bytes_per_rank=8*world_votes,
                previous_callback_tree_bytes=2*(world-1)*8*k,
                callback_tree_bytes=16*((world-1)*world_votes+(local_edges+leader_edges)*middle),
                callback_tree_stages=2*(depth*world_votes+middle_depth*middle),
                previous_callback_tree_stages=2*depth*k, failure_tree_depth=depth,
                group_vote_depth=max(fields-1, r-1).bit_length())


def field_replay(sizes):
    """Compare accepted-width predictions with one-generation lag, in bytes per field rank."""
    from salmonpy._checkpoint_inventory import _RECORD
    from salmonpy._coupled_checkpoint import _field_width_for_bytes, _predict_field_width
    previous = previous_files = 0
    history = ()
    rows = []
    for generation, size in enumerate(sizes, 1):
        lagged = _field_width_for_bytes(FIELD, previous)
        width, history = _predict_field_width(FIELD, previous, history)
        profile = checkpoint_io(field=size, field_width=width, saves=generation)
        baseline = profile if lagged == width else checkpoint_io(field=size, field_width=lagged, saves=generation)
        files = profile['packs']['field']
        # The fixed-width model counts both generations at the new width.
        delta = previous_files - files if generation > 1 else 0
        rows.append(dict(width=width, field_bytes=size, files=files,
                         lagged_width=lagged, lagged_max_rank_sha=baseline['max_rank_sha'],
                         max_rank_sha=profile['max_rank_sha'],
                         sha_max_over_mean=profile['sha_max_over_mean'],
                         peak=profile['peak']+delta))
        previous = FIELD*(size+_RECORD.size)
        previous_files = files
    return rows


def checkpoint_summary():
    return dict(default=checkpoint_io(), save_control=save_control(),
                adaptive_field=field_replay([mb << 20 for mb in (8, 64, 64, 2, 2, 8, 8)]),
                alternating_field=field_replay([mb << 20 for mb in (64, 2)*4 + (2, 2)]),
                publication=publication_traffic(), electronic_replay=electronic_replay(),
                electronic_budget=[electronic_budget(hot) for hot in (1, 16, 32, 64, 100)],
                alternating=electronic_replay((False, True)*4 + (True, True)), staged=checkpoint_io(direct=False), frequent=checkpoint_io(saves=100),
                state_only=checkpoint_io(record=False),
                sweep=[checkpoint_io(r=r, k=r//8) for r in (32, 64, 128, 256)],
                field_sweep=[checkpoint_io(field_width=w, field=mb << 20)
                             for mb in (8, 64) for w in (128, 64, 32, 16)],
                large_field=checkpoint_io(field=64 << 20))


def verification_cuts(weights, limit, *, reverse_risk=False):
    """Exclusive ends for the fewest consecutive packs under a byte ceiling."""
    ends = []
    used = other = 0
    for index, weight in enumerate(weights):
        if type(weight) is not int or not 0 < weight <= limit:
            raise ValueError('invalid or indivisible rank payload')
        alternate = weights[-1-index] if reverse_risk else 0
        if used + weight > limit or other + alternate > limit:
            ends.append(index)
            used = other = 0
        used += weight
        other += alternate
    if not used:
        raise ValueError('empty payload group')
    return tuple(ends + [len(weights)])


def verification_plan(patterns, extra, *, reverse_risk=False):
    """Minimize peak verification reads, then file count, without crossing groups.

    patterns maps rank-size tuples (including directory bytes) to multiplicities.
    Rank order and each rank's members are indivisible. Positive weights make
    the longest fitting prefix optimal for feasibility at a fixed threshold.
    reverse_risk enforces the same ceiling under reversed per-rank sizes.
    """
    if (type(extra) is not int or extra < 0 or not patterns
            or any(not row or type(n) is not int or n < 1 for row, n in patterns.items())):
        raise ValueError('invalid checkpoint budget or group')
    if any(type(w) is not int or w <= 0 for row in patterns for w in row):
        raise ValueError('invalid rank capacity')
    low = max(map(max, patterns))
    high = max(map(sum, patterns))
    while low < high:
        mid = (low + high)//2
        cost = sum((len(verification_cuts(row, mid, reverse_risk=reverse_risk))-1)*n for row, n in patterns.items())
        if cost <= extra:
            high = mid
        else:
            low = mid+1
    return {row: verification_cuts(row, low, reverse_risk=reverse_risk) for row in patterns}


def verification_summary():
    """Synthetic capacity forecasts, not a change to the saved manifest."""
    from salmonpy._checkpoint_inventory import _RECORD
    from salmonpy._coupled_checkpoint import _FIELD_WIDTH
    base = checkpoint_io()
    mib = 1 << 20
    groups = base['packs']['electronic']
    # Forecast budgets relative to the unsplit format.
    blocks = (base['fields'] + _FIELD_WIDTH - 1)//_FIELD_WIDTH
    field_extra = base['packs']['field'] - blocks
    unsplit_peak = base['peak'] - 2*field_extra
    r, k = base['r'], base['k']
    electronic = ((mib+_RECORD.size)*k,)*r
    field = (8*mib+_RECORD.size,)*_FIELD_WIDTH
    # Concentrate large ranks at the front of a small subset of the packs.
    hot_e = ((64*mib+_RECORD.size)*k,)*8 + electronic[8:]
    hot_f = (128*mib+_RECORD.size,)*32 + field[32:]
    spike = (4096*mib+_RECORD.size,) + field[1:]
    layouts = dict(uniform=[(electronic, groups), (field, blocks)],
                   skew=[(electronic, groups-16), (hot_e, 16), (field, blocks-4), (hot_f, 4)],
                   indivisible=[(electronic, groups), (field, blocks-1), (spike, 1)])
    result = {}
    for name, cases in layouts.items():
        rows = []
        for budget in (0, 32, 64, 128, 192, 256, 512, 1024):
            plan = verification_plan(dict(cases), budget)
            robust = verification_plan(dict(cases), budget, reverse_risk=True)
            robust_peak = robust_extra = 0
            extra = peak = total = equal = shifted = 0
            for weights, n in cases:
                safe = robust[weights]
                robust_extra += (len(safe)-1)*n
                for a, b in zip((0, *safe), safe):
                    robust_peak = max(robust_peak, sum(weights[a:b]),
                                      sum(weights[len(weights)-b:len(weights)-a]))
                cuts = plan[weights]
                extra += (len(cuts)-1)*n
                total += sum(weights)*n
                # Compare the same number of files per parent with even
                # rank counts, and replay a reversed capacity forecast.
                start = 0
                for j, end in enumerate(cuts):
                    peak = max(peak, sum(weights[start:end]))
                    shifted = max(shifted, sum(weights[len(weights)-end:len(weights)-start]))
                    a, b = j*len(weights)//len(cuts), (j+1)*len(weights)//len(cuts)
                    equal = max(equal, sum(weights[a:b]))
                    start = end
            rows.append(dict(budget=budget, extra=extra, latest=base['latest']-field_extra+extra,
                             peak_inodes=unsplit_peak+2*extra, read_bytes=total,
                             peak_read=peak, equal_rank_peak=equal, reversed_peak=shifted,
                             robust_extra=robust_extra, robust_peak=robust_peak,
                             files_per_parent=[len(plan[w]) for w, _ in cases],
                             # Four saves, three successful retirements.
                             extra_rotation_checks=12*extra, extra_unlinks=3*extra))
        result[name] = rows
    return result


def field_step(fields, side=16, iterations=10, mask=5):
    """Replay one periodic coordinate E/H pair and one confirmed tensor solve."""
    import ctypes as ct
    from types import SimpleNamespace as NS
    import numpy as np
    from salmonpy.fdtd import MPIFDTDState

    if not 0 < mask <= 7 or iterations < 1 or side < 2:
        raise ValueError('expected coupled mask and positive iteration count')
    tile = object.__new__(MPIFDTDState)
    tile.rank = 0
    tile.grid = {96: (4, 4, 6), 480: (6, 8, 10), 1024: (8, 8, 16), 16384: (16, 32, 32)}[fields]
    tile._coordinate_stop = lambda message: None
    tile._exchange_workspace = None
    tile.communication = dict(halo_calls=0, halo_bytes_sent=0)
    waits = []

    def finish(requests):
        waits.append(len(requests)//2)
        for i in range(0, len(requests), 4):
            for j in (i, i+1):
                requests[j][:] = requests[j+2]

    tile._comm = NS(Shift=lambda d, step: (1, 2), Irecv=lambda buf, **kw: buf,
                    Isend=lambda buf, **kw: buf)
    tile._MPI = NS(Request=NS(Waitall=finish))
    n = side+2
    data = np.zeros(12*(n+2)**3)
    # One auxiliary channel, no critical-point faces. Synchronized old E.
    aux = [np.zeros(3*n**3) for _ in range(4)]
    pointers = (ct.c_void_p*4)(*(a.ctypes.data for a in aux))
    # Both the old-field product and post-H diagnostic reuse input E
    # (layout 13), but tensor_apply still exchanges their output (layout 0).
    for phase in [13, 0]+[16+mask]*(iterations+2)+[13, 0, 3, 4, 9, 10, 13, 0]:
        args = (n, n, n, 12 if phase in (9, 10) else 3)
        address = ct.addressof(pointers) if phase in (3, 4) else data.ctypes.data
        if tile._exchange(*args, phase, address):
            raise RuntimeError(tile._callback_error)
        if (phase in (9, 10) or phase >= 16) and tile._exchange(
                *args, phase+2 if phase < 16 else 15, address):
            raise RuntimeError('mock completion failed')
    calls = 2+2*iterations
    return dict(halo_bytes=fields*tile.communication['halo_bytes_sent'],
                sends=fields*sum(waits), waits=len(waits), serial_waits=sum(waits)//2,
                reductions=calls, tree_stages=2*calls*(fields-1).bit_length(),
                tree_bytes=2*(fields-1)*(32+24*iterations),
                workspace=tile._exchange_workspace.nbytes,
                tensor_arrays=(9*3+7)*8*n**3+24*(side-1)**2,
                auxiliary_ports=21*8*n**3, split_fields=12*8*(n+2)**3,
                fused_visits=(iterations+1)*side**3)


def orbital_exchange(groups, inner, bands=8, rows=8192, *, counts=None):
    """Core projections, contiguous inputs, logical ownership changes only."""
    from tools.model_ptcn_routes import compare

    counts = [bands]*64 if counts is None else list(counts)
    report = compare(counts, rows)
    ranks = len(counts)
    width = report['descriptor_width']
    block = report['block']
    same = width is not None and (ranks == 1 or (
        (report['grid'][0] == 1 or rows <= block) and width == block))
    if rows*max(max(counts), (sum(counts)+ranks-1)//ranks) > 2**31-1:
        raise ValueError('native or cyclic count rejected by PT-CN')
    projections = 8*(inner+2)
    legs = projections*3
    scratch = allocations = 0
    if same:
        route = 'local'
    elif width is not None:
        route = 'pzgemr2d'
        if not min(counts):
            scratch = 16*rows
            allocations = legs
    elif report['alltoallv_count_safe']:
        route = 'packed'
        scratch = report['packed_scratch']+4*ranks
        # Shared u/Hu buffers, then separate reverse buffers.
        allocations = 6*projections
    else:
        raise ValueError('oversized two-stage fallback outside direct model')
    direct = report['direct']
    peak = max(direct['peak_send'], direct['peak_receive'])
    return {
        'route': route,
        'ranks': ranks,
        'calls': 0 if same else legs,
        'messages': legs*groups*direct['pairs'],
        'bytes': legs*groups*direct['remote'],
        'inter_bytes': legs*groups*direct['inter'],
        'legacy_bytes': legs*groups*report['legacy_bytes'],
        # Hybrid adds two Gram inputs, a Lowdin round trip and one
        # post-retraction projection per site. Initial RHS is shared.
        'hybrid_calls': 0 if same else legs+8*7,
        'hybrid_bytes': (legs+8*7)*groups*direct['remote'],
        'hybrid_saved_bytes': 8*3*groups*direct['remote'],
        'peak_peers': direct['peak_peers'],
        'peak_send_per_leg': peak,
        'peak_over_mean': peak*ranks/direct['remote'] if direct['remote'] else None,
        'peak_scratch': scratch,
        'peak_array_allocations': allocations,
        'peak_core_arrays': 24*16*rows*max(counts),
    }


def fugaku_profile(nodes, inner=6, iterations=10, mask=5):
    """Weak scaling, logical payloads. No MPI or simulation data access."""
    fields = {1000: 96, 5000: 480, 10000: 1024, 160000: FIELD}[nodes]
    world = nodes*4
    groups, remainder = divmod(world-fields, 64)
    if remainder or not 1 <= inner <= 150:
        raise ValueError('incomplete groups or invalid PT-CN inner count')
    links = {}
    for layout in ('grouped', 'hot', 'striped'):
        t = traffic(world, fields, 64, 8, layout)
        links[layout] = dict(t['relay'], scratch=t['peak_scratch_bytes_per_step'],
                             peak_owned=t['peak_owned'], direct=t['aj_bytes'])
    tree = drive_tree_cost([i//4 for i in range(64)], 'low_first', groups, [192], [192])
    # One outer pass, last inner converges. Norm(u), inner and rebuilt norms,
    # and one complex Gram per unsuccessful inner. Eight sequential sites.
    widths = [8]*(inner+2)+[16*min(i, 10)**2 for i in range(1, inner)]
    pt = dict(calls=8*len(widths), tree_stages=8*len(widths)*12,
              tree_bytes=groups*8*sum(widths)*126, work_arrays=24*(1 << 20),
              actions_per_group=8*(inner+2))
    # Hybrid adds only the two post-retraction numerators per site.
    # The core has already reduced the unchanged input denominator.
    pt['hybrid_norm_and_mixing'] = {
        'calls': pt['calls']+16,
        'tree_stages': pt['tree_stages']+16*12,
        'tree_bytes': pt['tree_bytes']+groups*16*8*126,
        'saved_calls': 16,
        'saved_tree_stages': 16*12,
        'saved_tree_bytes': groups*16*8*126,
    }
    pt['projection'] = orbital_exchange(groups, inner)
    pt['alternatives'] = {
        'uneven': orbital_exchange(groups, inner, counts=[7, 9]*32),
        'empty': orbital_exchange(groups, inner, counts=[0, 16]*32),
    }
    # A matching grid needs a different group shape. Do not scale this
    # control by the number of 64-rank groups in the job.
    pt['matching_control'] = orbital_exchange(1, inner, counts=[8]*61)
    profile = io_profile(world, fields, 64, 8, 'grouped')
    probe = profile['probes']
    no_save = dict(io=probe['file_bytes']+probe['verify_bytes'], inodes=probe['files'],
                   peak_verify=probe['verify_peak_bytes'], imbalance=probe['verify_peak_over_mean'])
    export = profile['distributed_export_10000']['adaptive']
    optional_history = dict(array_bytes=groups*8*10000*96, **export)
    cp = checkpoint_io(world, fields)
    control = save_control(world, fields)
    schedule = scheduled_load(profile, 10000)
    extra_io = cp['state_and_pack_io_all']+cp['history_spool_write_all']+cp['history_clone_append_all']
    saved = dict(io=no_save['io']+extra_io, inodes=no_save['inodes']+cp['peak'],
                 latest=cp['latest'], packs=cp['packs'], peak_sha=cp['max_rank_sha'],
                 sha_skew=cp['sha_max_over_mean'], writers=cp['contenders'],
                 electronic_write=4*(world-fields)*8*(1 << 20), field_write=4*fields*(8 << 20),
                 verification=cp['verification_read_all'], scratch=cp['scratch'],
                 callback_stages=4*control['callback_tree_stages'],
                 callback_bytes=4*control['callback_tree_bytes'],
                 history_bytes=schedule['remote_bytes'])
    return dict(nodes=nodes, fields=fields, groups=groups, sites=8*groups, links=links,
                material=tree['combined'], ptcn=pt, field=field_step(fields, iterations=iterations, mask=mask),
                optional_history=optional_history, no_save=no_save, four_saves=saved)


def main():
    if sys.argv[1:] == ['--fugaku-profile']:
        print(json.dumps([fugaku_profile(n) for n in (1000, 5000, 10000, 160000)], indent=2))
        return
    if sys.argv[1:] == ['--verification-summary']:
        print(json.dumps(verification_summary(), indent=2))
        return
    if sys.argv[1:] == ['--checkpoint-summary']:
        print(json.dumps(checkpoint_summary(), indent=2))
        return
    if sys.argv[1:] == ['--relay-benchmark']:
        print(json.dumps(relay_benchmark(), indent=2))
        return
    if sys.argv[1:] == ['--material-summary']:
        print(json.dumps(material_summary(), indent=2))
        return
    if sys.argv[1:] == ['--joint-summary']:
        print(json.dumps(joint_summary(), indent=2))
        return
    if sys.argv[1:] == ['--summary']:
        print(json.dumps(scale_summary(), indent=2))
        return
    print(sys.version.split()[0])
    print(json.dumps(traffic(WORLD, FIELD, 64, 8, 'striped_packed')))
    print(json.dumps(field_initialization()))
    print(json.dumps(admission_payloads()))
    print(json.dumps(layer_admission_peak()))
    print(json.dumps(fixed_plane()))
    # Independent boundary probes and an example of scheduled 100-step saves.
    for previous, step in ((1147, 1148), (1100, 1200), (1200, 1300), (9900, 10000)):
        print(json.dumps(frame_load((WORLD-FIELD)//64*8, FIELD, previous, step, prior_files=128)))
    print(json.dumps(sampled_frame_load((WORLD-FIELD)//64*8, FIELD, 1100, 1200, 100)))
    for r, k in ((4, 1), (4, 8), (8, 1), (64, 1), (64, 8), (256, 8), (256, 32)):
        print(json.dumps(construction_peaks(WORLD, FIELD, r, k)))
        print(json.dumps(metadata(WORLD, FIELD, r, k)))
        for layout in (LAYOUTS if (r, k) == (64, 8) else ('grouped',)):
            print(json.dumps(traffic(WORLD, FIELD, r, k, layout)))
            if (r, k) == (64, 8):
                profile = io_profile(WORLD, FIELD, r, k, layout)
                print(json.dumps(profile))
                print(json.dumps(dict(layout=layout, default=scheduled_load(profile, 10000),
                                      every100=scheduled_load(profile, 10000, 100),
                                      state_only=scheduled_load(profile, 10000, record=False))))


if __name__ == '__main__':
    main()

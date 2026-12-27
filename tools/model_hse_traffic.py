"""Synthetic scalar EXX traffic. No MPI, solver imports, FFTs or file I/O."""
import json
import math
import struct

COMPLEX = 16
SCALES = {1000: 96, 5000: 480, 10000: 1024, 160000: 16384}


def k_tiles(counts, grid=8192, block=None, bands=8, *, pairs=False):
    """One full-q CPU cache miss. Exclude self edges and control messages."""
    if block is None:
        block = max(1, min(16, 64//max(1, len(counts))))
    if not counts or min(counts) < 0 or min(sum(counts), grid, block, bands) < 1:
        raise ValueError('invalid k layout')
    p = len(counts)
    batch = min(block, grid)*grid
    cells = grid*(grid+1)//2 if pairs else grid*grid
    rounds, tail = divmod(cells, p*batch)
    owned = [rounds*batch+min(batch, max(0, tail-i*batch)) for i in range(p)]
    calls = 2*(rounds+bool(tail))
    slots = batch*max(counts)
    if slots*p > 2**31-1:
        raise ValueError('tile buffer exceeds default integer indexing')
    remote = calls*p*(p-1)*slots*COMPLEX
    useful = 2*sum(n*(cells-owned[i]) for i, n in enumerate(counts))*COMPLEX
    return {
        'block': min(block, grid),
        'tile_calls': calls,
        'remote_bytes': useful,
        'fixed_bytes': remote,
        'saved_bytes': remote-useful,
        'count_and_offset_bytes_per_rank': (3 if pairs else 4)*4*p,
        'buffer_pair_per_rank': 2*p*slots*COMPLEX,
        'fft_work_per_rank': batch*sum(counts)*COMPLEX,
        'phased_inputs_peak': 2*grid*bands*max(counts)*COMPLEX,
        'ace_factors_peak': grid*bands*max(counts)*COMPLEX,
        'pair_extra_per_rank': batch*(COMPLEX+8*p) if pairs else 0,
        'active_cells_peak': max(owned),
        'active_cells_mean': cells/p,
    }


def dense_apply(counts, grid=8192, spatial=1):
    """One dense endpoint at one k. Targets have the same counts as factors."""
    if not counts or min(counts) < 0 or min(sum(counts), grid, spatial) < 1 or grid % spatial:
        raise ValueError('invalid orbital layout')
    p = len(counts)
    width = min(32, max(counts))
    panels = sum((n+31)//32 for n in counts)
    rows = grid//spatial
    columns = panels*width
    bcast = (p-1)*grid*COMPLEX
    reduce = 2*(spatial-1)*sum(counts)*COMPLEX
    sum_columns = sum(counts) if spatial <= 2 else panels*32
    return {
        'panel_calls_per_rank': panels,
        'layout_scalar_calls_per_rank': 4*p,
        'factor_bytes': sum(counts)*bcast,
        'fixed_factor_bytes': columns*bcast,
        'overlap_bytes': sum_columns*reduce,
        'fixed_overlap_bytes': panels*32*reduce,
        'saved_overlap_bytes': (panels*32-sum_columns)*reduce,
        'unused_factor_bytes': 0,
        'saved_factor_bytes': (columns-sum(counts))*bcast,
        'unused_overlap_bytes': (sum_columns-sum(counts))*reduce,
        'scratch_peak': COMPLEX*(rows*width+2*32*max(counts)),
        'factor_peak': COMPLEX*rows*max(counts),
    }


def refresh_bridge(k_ranks, orbital_ranks, local_k, grid=8192, bands=64):
    """One allocated full-width gather in refresh_kspace, no spatial split."""
    full = COMPLEX*grid*bands*local_k
    return {
        'sum_bytes': 2*(orbital_ranks-1)*full*k_ranks,
        'disjoint_gather_bytes': (orbital_ranks-1)*full*k_ranks,
        'part_and_full_per_rank': 2*full,
        'direct_full_per_rank': full,
        'offset_bytes_per_rank': 4*orbital_ranks,
        'collectives_per_array': 1,
    }


def isolated(owners=64, grid=8192, bands=512, threads=1):
    """Scalar isolated B3LYP, single spatial rank, excluding FFT work."""
    full = COMPLEX*grid*bands
    return {
        'source_bytes': (owners-1)*full,
        'action_and_error_bytes': 2*(owners-1)*(full+COMPLEX),
        'source_per_rank': full,
        'source_send_candidate_workers_per_rank': (3+threads)*full+COMPLEX,
        'compression_source_send_copies_factors_per_rank': 5*full+COMPLEX,
    }


def packed_spatial_overlap(counts, bands, grids):
    """Per spatial communicator, with the existing layout vote for pair capacity."""
    if not counts or min(counts) < 0 or not grids or min(grids) < 0 or bands < 1:
        raise ValueError('invalid spatial layout')
    targets = sum(counts)
    paired = len(grids) == 2 and 2*bands <= min(grids) and max(grids) <= (2**31-1)//2
    calls = sum((n+1)//2 for n in counts) if paired else targets
    return {'calls': calls if len(grids) > 1 else 0,
            'bytes': 2*(len(grids)-1)*COMPLEX*bands*targets}


def orbital_reference(owners=64, grid=8192, bands=512):
    """Separate nonzero orbital-only kernels, one spatial rank, one k."""
    column = grid*COMPLEX
    vector = bands*COMPLEX
    gather = owners > 1 and 4*owners <= vector
    edges = owners-1
    counts = [(i+1)*bands//owners-i*bands//owners for i in range(owners)]
    width = max(1, min(8, max(counts), 65536//grid))
    stride = width if bands*width <= 65536 else 1
    broadcasts = sum((n+1)//2 for n in counts) if grid <= (2**31-1)//2 else bands
    return {
        'distributed_build_column_calls_before': 2*bands,
        'distributed_build_column_calls': 2*sum((n+width-1)//width for n in counts),
        'distributed_build_panel_bytes_per_rank': width*column,
        'distributed_build_column_bytes': 2*edges*column*bands,
        'distributed_build_vector_bytes': 4*edges*vector*bands,
        'distributed_build_vector_sums': 2*sum((n+stride-1)//stride for n in counts),
        'distributed_build_sum_buffers_per_rank': 2*vector*stride,
        'replicated_build_metric_sum_bytes': 2*edges*vector*bands,
        'replicated_metric_per_rank': bands*vector,
        'packed_apply_column_calls_before': bands,
        'packed_apply_column_calls': broadcasts,
        'packed_apply_orbital_overlap_calls': broadcasts if gather and 2*bands <= grid else bands,
        'packed_apply_spatial_overlap_calls': packed_spatial_overlap(counts, bands, [grid])['calls'],
        'packed_apply_column_bytes': edges*column*bands,
        'packed_apply_overlap_bytes_before': 2*edges*vector*bands,
        'packed_apply_overlap_bytes': (1 if gather else 2)*edges*vector*bands,
        'packed_apply_allgatherv': gather,
        'packed_apply_action_bytes': 2*edges*column*bands,
        'packed_apply_owner_reduce_bytes': edges*column*bands,
        'packed_apply_distributed_metric_extra_bytes': 4*edges*vector*bands,
        'packed_apply_scratch_per_rank_before': 3*column+5*vector,
        'packed_apply_scratch_per_rank': 3*column+4*vector+(4*owners if gather else 0),
    }


def packed_action_tree(parts, owner=None):
    """One synthetic row. Adjacent pairs, rotating rank order for Reduce."""
    p = len(parts)
    if not p or (owner is not None and not 0 <= owner < p):
        raise ValueError('invalid orbital communicator or owner')
    root = 0 if owner is None else owner
    level = [(root+i) % p for i in range(p)]
    values = list(parts)
    edges = []
    while len(level) > 1:
        for dst, src in zip(level[::2], level[1::2]):
            values[dst] += values[src]
            edges.append((src, dst))
        level = level[::2]
    if owner is None:
        for src, dst in reversed(edges):
            values[src] = values[dst]
        return dict(enumerate(values)), 2*len(edges)
    return {root: values[root]}, len(edges)


def packed_action_comparison(owners, grid=8192, bands=512):
    """One spatial rank. Rotate through all possible roots for each precision probe."""
    if min(owners, grid, bands) < 1:
        raise ValueError('positive sizes required')
    cost = orbital_reference(owners, grid, bands)
    before = cost['packed_apply_action_bytes']
    after = cost['packed_apply_owner_reduce_bytes']
    other = cost['packed_apply_column_bytes'] + cost['packed_apply_overlap_bytes']
    extra = cost['packed_apply_distributed_metric_extra_bytes']
    probes = {}
    for name, seed in (
        ('ordinary', [0.1, 0.2, 0.3]),
        ('cancellation', [2.0**54, 1.0, -2.0**54]),
        ('cancel_first', [2.0**54, -2.0**54, 1.0]),
        ('sparse', [0.0, -0.25, 0.0]),
    ):
        parts = [complex(x, -x) for x in (seed+[0.0]*owners)[:owners]]
        exact = math.fsum(x.real for x in parts)
        all_values, _ = packed_action_tree(parts)
        ref = all_values[0]
        changes = 0
        worst = 0.0
        for owner in range(owners):
            received, _ = packed_action_tree(parts, owner)
            value = received[owner]
            changes += struct.pack('dd', value.real, value.imag) != struct.pack('dd', ref.real, ref.imag)
            worst = max(worst, abs(value.real-exact), abs(value.imag+exact))
        probes[name] = dict(changed_roots=changes, allreduce_real=ref.real,
                            reference_real=exact, max_reduce_component_error=worst)
    return {
        'action_calls_per_rank': bands,
        'action_bytes': [before, after],
        'replicated_metric_path_bytes': [other+before, other+after],
        'distributed_metric_path_bytes': [other+extra+before, other+extra+after],
        'owner_reduce_enabled': owners == 2,
        'selected_action_bytes': after if owners == 2 else before,
        'probes': probes,
    }


def taylor_routes(counts, orbitals, grid=8192, *, pairs=True, inputs=1, outputs=1):
    """Cold scalar refresh. Count full-width arrays crossing each ownership boundary."""
    if not counts or not orbitals or min(*counts, *orbitals, inputs, outputs) < 1:
        raise ValueError('positive k and band ownership required')
    p = len(orbitals)
    bands = sum(orbitals)
    column = COMPLEX*grid
    result = {}
    for route in ('current', 'representative', 'shared'):
        if route == 'shared' and min(counts) < p:
            result[route] = None  # Do not assume support for empty k owners.
            continue
        width = p if route == 'shared' else 1
        layout = [n*(i+1)//width - n*i//width for n in counts for i in range(width)]
        copies = p if route == 'current' else 1
        tiles = k_tiles(layout, grid, bands=bands, pairs=pairs)
        if route == 'current':
            incoming = sum(counts)*bands*column*(p-1)
            outgoing = 0
        else:
            # Representative is orbital rank zero in every original k group.
            edge = sum(n*(bands-orbitals[i % width]) for i, n in enumerate(layout))*column
            incoming, outgoing = edge, edge*outputs
        tile = copies*tiles['remote_bytes']
        result[route] = {
            'active': copies*len(layout), 'copies': copies,
            'k_peak': max(layout), 'block': tiles['block'],
            'cell_peak': tiles['active_cells_peak'],
            'calls_per_active_rank': tiles['tile_calls'],
            'tile_bytes': tile, 'input_bytes': incoming*inputs, 'output_bytes': outgoing,
            'total_bytes': tile+incoming*inputs+outgoing,
            'full_array_peak': tiles['ace_factors_peak'],
            'tile_buffers_per_active_rank': tiles['buffer_pair_per_rank'],
        }
    return result


def profile():
    tiles = {
        'regular': k_tiles([1]*64),
        'uneven': k_tiles([2]*16+[1]*48),
        'pairs': k_tiles([1]*64, pairs=True),
        'pairs_uneven': k_tiles([2]*16+[1]*48, pairs=True),
    }
    scales = {}
    for nodes, fields in SCALES.items():
        groups = (4*nodes-fields)//64
        scales[nodes] = {
            'groups': groups,
            'one_refresh_bytes': {key: groups*case['remote_bytes'] for key, case in tiles.items()},
            'eight_sites_three_misses_bytes': 24*groups*tiles['regular']['remote_bytes'],
            'pairs_eight_sites_three_misses_bytes': 24*groups*tiles['pairs']['remote_bytes'],
        }
    return {
        'tiles': tiles,
        'taylor': {name: taylor_routes(k, [8]*8, pairs=pairs)
                   for name, k, pairs in [('pairs', [8]*8, True), ('full', [8]*8, False),
                                          ('uneven', [10]*8, True), ('small', [4]*8, True)]},
        'scales': scales,
        'dense_regular': dense_apply([8]*64),
        'dense_uneven': dense_apply([7, 9]*32),
        'dense_spatial': dense_apply([8]*2, spatial=2),
        'block8_reference': k_tiles([1]*64, block=8),
        'bridge_per_array': refresh_bridge(8, 8, 8),
        'bridge_pairs_all_replicas': 8*k_tiles([8]*8, bands=64, pairs=True)['remote_bytes'],
        'bridge_tile_bytes_all_replicas': 8*k_tiles([8]*8, bands=64)['remote_bytes'],
        'isolated_reference': isolated(),
        'orbital_reference': orbital_reference(),
        'metric_routes': {name: metric_comparison(counts) for name, counts in (
            ('balanced', [8]*64), ('uneven', [9, 0, 2, 17]), ('empty', [0, 1, 0, 0, 2]))},
        'packed_action': {p: packed_action_comparison(p) for p in (1, 2, 3, 4, 8, 64)},
    }


def metric_routes(counts, grid=8192):
    """One spatial rank. Yield (phase, [(column, index, source, consumer), ...])."""
    p, n = len(counts), sum(counts)
    if not p or min(counts) < 0 or min(n, grid) < 1:
        raise ValueError('invalid metric layout')
    rows = math.isqrt(p)
    while p % rows:
        rows -= 1
    cols = p // rows
    block = min(32, max(1, n // max(rows, cols)))
    width = max(1, min(8, max(counts), 65536 // grid))
    if n*width > 65536:
        width = 1
    orbital = [rank for rank, count in enumerate(counts) for _ in range(count)]

    def tile(i, j):
        return (i//block % rows)*cols + j//block % cols

    for phase in ('build', 'rotate'):
        first = 0
        for count in counts:
            for start in range(first, first+count, width):
                panel = []
                for k in range(start, min(start+width, first+count)):
                    for i, owner in enumerate(orbital):
                        if phase == 'build':
                            panel.append((k, i, owner, tile(i, k)))
                        else:
                            panel.append((k, i, tile(k, i), owner))
                yield phase, panel
            first += count


def metric_comparison(counts, grid=8192):
    """Logical payload, packed workspace and calls, excluding W and MPI internals."""
    p = len(counts)
    result = {}
    for phase, panel in metric_routes(counts, grid):
        stats = result.setdefault(phase, dict(calls=0, allreduce=0, scatter=0,
                                             direct=0, peak_receive=0,
                                             allreduce_work=0, scatter_work=0, direct_work=0))
        sent, received = [0]*p, [0]*p
        for _, _, source, dest in panel:
            sent[source] += COMPLEX
            received[dest] += COMPLEX
            if source != dest:
                stats['direct'] += COMPLEX
        size = len(panel)*COMPLEX
        stats['calls'] += 1
        stats['allreduce'] += 2*(p-1)*size
        stats['scatter'] += (p-1)*size
        stats['peak_receive'] = max(stats['peak_receive'], max(received))
        # Separate buffers sized for each panel. Include int32 counts/displacements.
        stats['allreduce_work'] = max(stats['allreduce_work'], 2*size)
        stats['scatter_work'] = max(stats['scatter_work'], size+max(received)+4*p)
        stats['direct_work'] = max(stats['direct_work'], 16*p+max(a+b for a,b in zip(sent,received)))
    # Production preserves a full indexed buffer for ordered consumption.
    n = sum(counts)
    rows = math.isqrt(p)
    while p % rows:
        rows -= 1
    block = min(32, max(1, n // (p // rows)))
    for stats in result.values():
        stride = stats['allreduce_work']//(2*n*COMPLEX)
        cap = stride*max(max(counts), ((n-1)//(rows*block)+1)*block)
        workspace = (n*stride+cap)*COMPLEX + 16*p
        direct = p > 1 and workspace <= stats['allreduce_work']
        stats['selected'] = 'direct' if direct else 'allreduce'
        stats['selected_work'] = workspace if direct else stats['allreduce_work']
        stats['selected_bytes'] = stats[stats['selected']]
    return result


if __name__ == '__main__':
    print(json.dumps(profile(), indent=2))

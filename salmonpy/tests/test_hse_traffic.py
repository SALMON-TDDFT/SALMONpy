"""Replay EXX data ownership with synthetic mailboxes and no MPI imports."""
from pathlib import Path
import struct
import unittest

from tools.model_hse_traffic import dense_apply, packed_spatial_overlap, isolated, k_tiles, orbital_reference, profile, refresh_bridge


from tools.model_hse_traffic import packed_action_comparison, packed_action_tree, taylor_routes


def replay_taylor(route, counts, bands, cache, fail=None):
    """Mock one refresh with opaque complex128 columns and a staged return."""
    import struct
    width = len(bands)
    grid = 5
    source = {}
    owners = {}
    for group, n in enumerate(counts):
        for k in range(n):
            worker = 0
            if route == 'shared':
                while (worker+1)*n//width <= k:
                    worker += 1
            for rank, size in enumerate(bands):
                for b in range(size):
                    key = (group, k, rank, b)
                    source[key] = struct.pack('dd', float(len(source)), -0.0)*grid
                    owners[key] = (group, worker)
    if cache.get('physical') and cache.get('source') == source and cache.get('ace'):
        return 0, []
    inbox = {}
    sent = 0
    for key, data in source.items():
        dst = owners[key]
        inbox.setdefault(dst, {})[key] = data
        if dst[1] != key[2]:
            sent += len(data)
    staged = {}
    energy_order = []
    for dst, packet in reversed(list(inbox.items())):
        if dst == fail:
            raise RuntimeError('exchange rejected before publication')
        for group, k in sorted({key[:2] for key in packet}):
            columns = [key for key in packet if key[:2] == (group, k)]
            if len(columns) != sum(bands):
                raise RuntimeError('incomplete k')
            energy_order.append((group, k))
            for key in columns:
                staged[key] = packet[key]  # identity stands in for ACE
                if dst[1] != key[2]:
                    sent += len(packet[key])
    if staged != source:
        raise RuntimeError('bad return')
    cache.update(source=source, ace=staged, physical=True)
    return sent, sorted(energy_order)


class Traffic(unittest.TestCase):
    def test_taylor_routes(self):
        for counts, bands in [([3, 5], [1, 3, 2]), ([4, 4], [2, 2]), ([2], [1])]:
            rows = taylor_routes(counts, bands, grid=5)
            for route in ('shared', 'representative'):
                cache = {}
                sent, order = replay_taylor(route, counts, bands, cache)
                self.assertEqual(order, [(g, k) for g, n in enumerate(counts) for k in range(n)])
                self.assertEqual(sent, rows[route]['input_bytes']+rows[route]['output_bytes'])
                self.assertEqual(replay_taylor(route, counts, bands, cache), (0, []))
                cache['physical'] = False
                with self.assertRaisesRegex(RuntimeError, 'exchange rejected'):
                    replay_taylor(route, counts, bands, cache, fail=(0, 0))
                self.assertFalse(cache['physical'])
                self.assertEqual(replay_taylor(route, counts, bands, cache), (sent, order))
                cache['source'][0, 0, 0, 0] = b'stale'
                self.assertEqual(replay_taylor(route, counts, bands, cache), (sent, order))

    def test_taylor_scale(self):
        rows = profile()['taylor']
        self.assertIsNone(rows['small']['shared'])
        for case in rows.values():
            rep = case['representative']
            self.assertEqual(case['current']['tile_bytes'], 8*rep['tile_bytes'])
            if case['shared']:
                shared = case['shared']
                self.assertEqual(shared['active'], 64)
                self.assertLess(rep['total_bytes'], shared['total_bytes'])
                self.assertLess(shared['total_bytes'], case['current']['total_bytes'])
        self.assertEqual(rows['full']['shared']['tile_bytes'], 126*2**30)
        self.assertEqual(rows['pairs']['shared']['tile_buffers_per_active_rank'], 16*2**20)
        self.assertEqual(rows['uneven']['shared']['k_peak'], 2)

    def test_transpose_round_trip(self):
        # Enumerate actual cell IDs independently of the analytical tail formula.
        for counts in ([1], [2, 1, 0], [1, 1, 1, 1], [1, 3, 2, 1]):
            for pairs in (False, True):
                for grid in (3, 8, 13):
                    cells = [(i, j) for i in range(grid) for j in range(grid)
                             if not pairs or j >= i]
                    p = len(counts)
                    batch = 2*grid
                    sent = padding = calls = 0
                    seen = set()
                    while cells:
                        inbox = {}
                        for dst in range(p):
                            tile = cells[:batch]
                            cells = cells[batch:]
                            for src, n in enumerate(counts):
                                packet = [(src, k, cell) for k in range(n) for cell in tile]
                                inbox[dst, src] = packet + [None]*(batch*max(counts)-len(packet))
                        calls += 2
                        for (dst, src), packet in inbox.items():
                            # Same sizes on return. Ignore inactive slots in both directions.
                            if src != dst:
                                sent += 2*16*len(packet)
                                padding += 2*16*packet.count(None)
                            for item in packet:
                                if item is not None:
                                    self.assertEqual(item[0], src)
                                    self.assertNotIn(item, seen)
                                    seen.add(item)
                    expected = grid*(grid+1)//2 if pairs else grid**2
                    self.assertEqual(len(seen), expected*sum(counts))
                    cost = k_tiles(counts, grid, 2, pairs=pairs)
                    self.assertEqual((sent, padding, calls),
                                     (cost['fixed_bytes'], cost['saved_bytes'], cost['tile_calls']))
                    self.assertEqual(cost['remote_bytes'], sent-padding)

    def test_dense_panels(self):
        for counts in ([8]*64, [7, 9]*32, [33, 0, 34], [1]):
            cost = dense_apply(counts, grid=16, spatial=2)
            sent = unused = reductions = fixed = 0
            for owner, count in enumerate(counts):
                for start in range(0, count, 32):
                    width = min(32, count-start)
                    allocated = min(32, max(counts))
                    for peer, targets in enumerate(counts):
                        if peer != owner:
                            sent += 16*16*width
                            unused += 16*16*(allocated-width)
                        fixed += 2*targets*32*16
                        reductions += 2*targets*width*16
            self.assertEqual(sent, cost['factor_bytes'])
            self.assertEqual(sent+unused, cost['fixed_factor_bytes'])
            self.assertEqual(unused, cost['saved_factor_bytes'])
            self.assertEqual(0, cost['unused_factor_bytes'])
            self.assertEqual(reductions, cost['overlap_bytes'])
            self.assertEqual(fixed, cost['fixed_overlap_bytes'])
            self.assertEqual(fixed-reductions, cost['saved_overlap_bytes'])
            self.assertEqual(0, cost['unused_overlap_bytes'])
            large = dense_apply(counts, grid=16, spatial=4)
            self.assertEqual(3*fixed, large['overlap_bytes'])
            self.assertEqual(0, large['saved_overlap_bytes'])
            self.assertEqual(3*(fixed-reductions), large['unused_overlap_bytes'])

    def test_disjoint_gather(self):
        # Existing SUM of zero-filled arrays versus reconstruction by ownership.
        pieces = [[0, 1], [2], [3, 4, 5]]
        partial = [[j+1 if j in part else 0 for j in range(6)] for part in pieces]
        self.assertEqual([sum(col) for col in zip(*partial)],
                         [j+1 for part in pieces for j in part])
        bridge = refresh_bridge(1, 3, 1, 1, 6)
        self.assertEqual(bridge['disjoint_gather_bytes'], 2*6*16)
        self.assertEqual(bridge['sum_bytes'], 2*bridge['disjoint_gather_bytes'])
        profile_bridge = refresh_bridge(8, 8, 8)
        self.assertEqual(profile_bridge['disjoint_gather_bytes'], 7 << 29)
        self.assertEqual(profile_bridge['direct_full_per_rank'], 64 << 20)
        self.assertEqual(profile_bridge['offset_bytes_per_rank'], 32)
        self.assertEqual(profile_bridge['collectives_per_array'], 1)

    def test_metric_panel_cost(self):
        cost = orbital_reference()
        self.assertEqual(cost['distributed_build_column_calls_before'], 1024)
        self.assertEqual(cost['distributed_build_column_calls'], 128)
        self.assertEqual(cost['distributed_build_column_bytes'], 8064 << 20)
        self.assertEqual(cost['distributed_build_vector_sums'], 128)
        self.assertEqual(cost['distributed_build_sum_buffers_per_rank'], 128 << 10)
        self.assertEqual(cost['distributed_build_vector_bytes'], 1008 << 20)
        self.assertEqual(cost['distributed_build_panel_bytes_per_rank'], 1 << 20)
        for p, grid, bands in [(4, 8192, 35), (4, 16384, 35), (4, 65537, 35), (7, 8, 3)]:
            model = orbital_reference(p, grid, bands)
            calls = columns = 0
            for r in range(p):
                left = bands*(r+1)//p-bands*r//p
                while left:
                    w = min(left, 8, max(1, 65536//grid))
                    calls += 2
                    columns += 2*w
                    left -= w
            self.assertEqual(model['distributed_build_column_calls'], calls)
            self.assertEqual(model['distributed_build_column_bytes'], columns*grid*16*(p-1))

    def test_packed_action_mailboxes(self):
        # Targets and local factor counts are independent. Empty target owners
        # still contribute their partial action to every other owner's call.
        for targets in ([1], [2, 3], [0, 2, 1], [3, 0, 1, 2], [1]*64):
            p = len(targets)
            edges = [0, 0]
            for rank, count in enumerate(targets):
                for col in range(count):
                    parts = [complex(2*i+col, rank-i) for i in range(p)]
                    everyone, a = packed_action_tree(parts)
                    only, b = packed_action_tree(parts, rank)
                    self.assertEqual(everyone, dict.fromkeys(range(p), sum(parts)))
                    self.assertEqual(only, {rank: everyone[rank]})
                    edges[0] += a
                    edges[1] += b
            model = packed_action_comparison(p, grid=7, bands=sum(targets))
            self.assertEqual(model['action_calls_per_rank'], sum(targets))
            self.assertEqual(model['action_bytes'], [x*7*16 for x in edges])
        with self.assertRaises(ValueError):
            packed_action_tree([1j, 2j], 2)

    def test_packed_action_rounding(self):
        samples = [complex(x, -x) for x in (0., -0., 1., -1., 0.1, 2.**-1022, 2.**54, -2.**54)]
        for left in samples:
            for right in samples:
                expected = left+right
                for owner in (0, 1):
                    boxes, _ = packed_action_tree([left, right], owner)
                    value = boxes[owner]
                    self.assertEqual(struct.pack('dd', value.real, value.imag),
                                     struct.pack('dd', expected.real, expected.imag))
        cases = profile()['packed_action']
        for p, case in cases.items():
            self.assertEqual(case['owner_reduce_enabled'], p == 2)
            self.assertEqual(case['selected_action_bytes'], case['action_bytes'][int(p == 2)])
            self.assertEqual(case['probes']['sparse']['changed_roots'], 0)
            if p > 2:
                self.assertGreater(case['probes']['ordinary']['changed_roots'], 0)
            else:
                self.assertFalse(any(t['changed_roots'] for t in case['probes'].values()))
        # The owner tree can lose a unit or recover one lost by the other tree.
        self.assertEqual(cases[3]['probes']['cancellation']['allreduce_real'], 0.)
        self.assertEqual(cases[3]['probes']['cancellation']['changed_roots'], 1)
        probe = cases[64]['probes']['cancel_first']
        self.assertEqual(probe['reference_real'], probe['allreduce_real'])
        self.assertEqual(probe['max_reduce_component_error'], 1.)
        self.assertEqual(cases[64]['replicated_metric_path_bytes'], [12348 << 20, 8316 << 20])
        self.assertEqual(cases[64]['distributed_metric_path_bytes'], [13356 << 20, 9324 << 20])

    def test_packed_target_pairs(self):
        case = orbital_reference()
        self.assertEqual(case['packed_apply_column_calls_before'], 512)
        self.assertEqual(case['packed_apply_column_calls'], 256)
        self.assertEqual(case['packed_apply_column_bytes'], 4032 << 20)
        self.assertEqual(case['packed_apply_scratch_per_rank'], 416*1024+256)
        for p, grid, n, calls in ((3, 5, 10, 6), (5, 5, 2, 2),
                                   (2, 2**30-1, 4, 2), (2, 2**30, 4, 4)):
            cost = orbital_reference(p, grid, n)
            self.assertEqual(cost['packed_apply_column_calls'], calls)
            self.assertEqual(cost['packed_apply_column_bytes'], (p-1)*grid*n*16)

    def test_packed_overlap_pairs(self):
        for p, grid, n, expected in ((64, 8192, 512, 256), (3, 20, 10, 6),
                                     (3, 19, 10, 10), (5, 4, 2, 2), (1, 16, 8, 8)):
            cost = orbital_reference(p, grid, n)
            self.assertEqual(cost['packed_apply_orbital_overlap_calls'], expected)
            self.assertEqual(cost['packed_apply_spatial_overlap_calls'], 0)
            self.assertEqual(cost['packed_apply_overlap_bytes'], (p-1)*n*n*16)

    def test_packed_spatial_overlap(self):
        for grids, calls in (([8], 0), ([8, 9], 4), ([7, 8], 6), ([8, 7], 6),
                             ([8, 2**30], 6), ([8, 9, 10], 6)):
            cost = packed_spatial_overlap([3, 0, 1, 2], 4, grids)
            self.assertEqual(cost['calls'], calls)
            self.assertEqual(cost['bytes'], 2*(len(grids)-1)*16*4*6)
        self.assertEqual(packed_spatial_overlap([8]*64, 512, [8192]*2),
                         {'calls': 256, 'bytes': 8 << 20})

    def test_packed_overlap_budget(self):
        case = orbital_reference()
        self.assertEqual(case['packed_apply_overlap_bytes_before'], 504 << 20)
        self.assertEqual(case['packed_apply_overlap_bytes'], 252 << 20)
        self.assertEqual(case['packed_apply_scratch_per_rank'], (416 << 10)+256)
        for p in (1, 2, 3, 4, 5, 16, 64):
            for n in (1, 2, 4, 15, 16, 512):
                cost = orbital_reference(p, 8192, n)
                self.assertEqual(cost['packed_apply_allgatherv'], 1 < p <= 4*n)
                for key in ('packed_apply_scratch_per_rank', 'packed_apply_overlap_bytes'):
                    self.assertLessEqual(cost[key], cost[key+'_before'])

    def test_owner_only_results(self):
        parts = [[complex(rank, col) for col in range(6)] for rank in range(3)]
        full = [sum(col) for col in zip(*parts)]
        for owner in range(3):
            reduced = [sum(part[j] for part in parts) for j in range(2*owner, 2*owner+2)]
            self.assertEqual(reduced, full[2*owner:2*owner+2])
        cost = orbital_reference(3, 4, 6)
        self.assertEqual(cost['packed_apply_owner_reduce_bytes'], 2*4*6*16)
        self.assertEqual(isolated(3, 4, 6)['action_and_error_bytes'], 4*25*16)

    def test_scale(self):
        report = profile()
        regular = report['tiles']['regular']
        self.assertEqual(regular['remote_bytes'], 126 << 30)
        self.assertEqual(regular['buffer_pair_per_rank'], 16 << 20)
        self.assertEqual(regular['tile_calls'], 256)
        self.assertEqual(report['tiles']['pairs']['tile_calls'], 130)
        self.assertEqual(report['tiles']['pairs']['fixed_bytes'], 4095 << 24)
        self.assertEqual(report['tiles']['pairs_uneven']['fixed_bytes'], 4095 << 25)
        self.assertEqual(report['bridge_pairs_all_replicas'], 8*2*7*16*8192*8193//2*8)
        self.assertEqual(report['block8_reference']['remote_bytes'], regular['remote_bytes'])
        self.assertEqual(report['block8_reference']['tile_calls'], 32)
        self.assertEqual(report['bridge_tile_bytes_all_replicas'], 896 << 30)
        self.assertEqual(report['tiles']['uneven']['saved_bytes'], 189 << 29)
        for nodes, case in report['scales'].items():
            fields = {1000: 96, 5000: 480, 10000: 1024, 160000: 16384}[nodes]
            self.assertEqual(case['groups']*64+fields, 4*nodes)
            self.assertEqual(case['eight_sites_three_misses_bytes'], case['groups']*24*(126 << 30))
        with self.assertRaises(ValueError):
            k_tiles([0, 0])

    def test_adapter_scope(self):
        from salmonpy.errors import InputError
        from salmonpy.fast_hse_mpi import _orbital_profile
        groups = {
            'system': 'nstate=64',
            'functional': "xc='hse06', exx_factor_mode='off'",
            'kgrid': 'num_kgrid=4,4,4',
        }
        _orbital_profile(groups, 'hse_ptcn', (64, 1, 1, 1, 1), False)
        _orbital_profile(groups, 'hse_taylor4', (8, 8, 1, 1, 1), False)
        with self.assertRaises(InputError):
            _orbital_profile(groups, 'hse_ptcn', (8, 8, 1, 1, 1), False)

    def test_source_contract(self):
        src = Path(__file__).resolve().parents[2] / 'runtime/sources/solver/src/xc'
        markers = {
            'exx_k_exchange.f90': ('nmsg=b*ng*km', 'do base=1,ng,np*b'),
            'exx_k_pairs.f90': ('batch=op%block*ng;nmsg=batch*km', 'do base=1_int64,total_pairs,stride'),
            'exx_orbitals.f90': ('panel_width=32', 'call comm_bcast(panel(:,:width),comm_o,owner)',
                                 'call comm_summation(overlap(:,:sum_width),total(:,:sum_width),size(target,2)*sum_width,comm_r)'),
            'exx_native.f90': ('max(1,min(16,64/info%isize_k))', 'call comm_summation(part,full,size(part),info%icomm_ro)',
                               'call MPI_Reduce_scatter(action,local_action'),
        }
        for name, tokens in markers.items():
            text = (src / name).read_text(encoding='utf-8')
            for token in tokens:
                self.assertIn(token, text)

"""Input-only checks for the manual multirate restart probe; no MPI or GS."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from test_subcycled_checkpoint_mpi import electronic_decomposition


class ProbeInputs(unittest.TestCase):
    def test_prepared_input_digest_survives_replacement(self):
        from concurrent.futures import ThreadPoolExecutor
        from test_ace_production_agreement import Gather
        from hashlib import sha256
        from types import SimpleNamespace
        from unittest.mock import Mock
        from test_subcycled_checkpoint_mpi import prepare_hse_input
        from salmonpy._shared_hse import NativeFastHSEModel
        from salmonpy.errors import InputError

        packets = []
        def broadcast(value, root):
            if value is not None:
                packets.append(value)
            return packets[-1]

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / 'work'
            args = (work, Path(tmp), {'functional': " xc='hse06' "}, (2, 1, 1, 1, 1), .01, 8, '')
            group = Gather(2)
            ranks = [SimpleNamespace(rank=i, size=2, bcast=broadcast, allgather=group.endpoint(i))
                     for i in range(2)]
            prepared = prepare_hse_input(ranks[0], *args)
            path = work / 'inputfile'
            original = path.read_bytes()
            self.assertEqual(prepared, (work, sha256(original).hexdigest()))
            path.write_bytes(original + b'! changed after preparation\n')
            self.assertEqual(prepare_hse_input(ranks[1], *args), prepared)
            def check_rank(comm):
                owner = SimpleNamespace(context=SimpleNamespace(solver_comm=comm), _live=lambda: None)
                lib = Mock()
                model = NativeFastHSEModel(owner, lib, work, .01, 8, 'hse_taylor4', 'id', (),
                                           execution_mode='checked', prepared_input_sha256=prepared[1])
                with self.assertRaisesRegex(InputError, 'prepared final input'):
                    model.new_state()
                self.assertFalse(model._attempted)
                lib.sp_fast_hse_handle_init.assert_not_called()
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(check_rank, ranks))
            # A pre-existing directory fails on rank zero and is reported to both ranks.
            for comm in ranks:
                with self.assertRaisesRegex(ValueError, 'FileExistsError'):
                    prepare_hse_input(comm, *args)
            self.assertEqual(path.read_bytes(), original + b'! changed after preparation\n')

    def test_existing_hse_default(self):
        self.assertEqual(electronic_decomposition({'material': 'hse', 'material_ranks': 2}), (2, 1, 1, 1, 1))

    def test_tddft_orbital_and_spatial(self):
        for layout in ([1, 2, 1, 1, 1], [1, 1, 2, 1, 1]):
            cfg = {'material': 'tddft', 'material_ranks': 2, 'electronic_decomposition': layout}
            self.assertEqual(electronic_decomposition(cfg), tuple(layout))

    def test_hse_layout_is_not_silently_ignored(self):
        for layout in ([1, 2, 1, 1, 1], [1, 1, 2, 1, 1]):
            with self.assertRaisesRegex(ValueError, 'k-only'):
                electronic_decomposition({'material': 'hse', 'material_ranks': 2, 'electronic_decomposition': layout})

    def test_malformed_or_wrong_size(self):
        for layout in ([2], [1, 0, 2, 1, 1], [True, 2, 1, 1, 1], [1., 2, 1, 1, 1], [1, 1, 1, 1, 1]):
            with self.assertRaises(ValueError):
                electronic_decomposition({'material': 'tddft', 'material_ranks': 2, 'electronic_decomposition': layout})

    def test_cli_rejects_layout_before_importing_mpi_or_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'mpi4py.py').write_text(
                "raise AssertionError('MPI imported before input rejection')\n", encoding='utf-8'
            )
            input_file = root / 'input.json'
            input_file.write_text(json.dumps({
                'material': 'hse',
                'material_ranks': 2,
                'field_ranks': 1,
                'steps': 64,
                'electronic_decomposition': [1, 2, 1, 1, 1],
            }), encoding='utf-8')
            output = root / 'output'
            env = dict(os.environ)
            env['PYTHONPATH'] = str(root)
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name('test_subcycled_checkpoint_mpi.py')),
                 str(input_file), str(output)],
                env=env, capture_output=True, text=True, encoding='utf-8', timeout=20,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('k-only', result.stderr)
            self.assertNotIn('MPI imported', result.stderr)
            self.assertFalse(output.exists())

    def test_development_orbital_probe_requires_explicit_factor_mode(self):
        cfg = {
            'material': 'hse', 'material_ranks': 2,
            'electronic_decomposition': [1, 2, 1, 1, 1],
            'hse_orbital_probe': True, 'hse_factor_mode': 'off',
        }
        self.assertEqual(electronic_decomposition(cfg), (1, 2, 1, 1, 1))
        self.assertEqual(electronic_decomposition(dict(cfg, hse_factor_mode='learned')), (1, 2, 1, 1, 1))
        for changes in ({'hse_factor_mode': 'invalid'}, {'symmetry': True},
                        {'electronic_decomposition': [1, 1, 2, 1, 1]}):
            with self.assertRaises(ValueError):
                electronic_decomposition(dict(cfg, **changes))

    def test_electronic_performance_probe_is_explicit_and_forwarded(self):
        from unittest.mock import patch
        import test_subcycled_checkpoint_mpi as probe
        self.assertEqual(probe.electronic_execution_mode({'material': 'hse'}), 'checked')
        self.assertEqual(probe.electronic_execution_mode(
            {'material': 'hse', 'electronic_execution_mode': 'performance'}), 'performance')
        for value in ('fast', None, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                probe.electronic_execution_mode({'material': 'hse', 'electronic_execution_mode': value})
        with self.assertRaises(ValueError):
            probe.electronic_execution_mode({'material': 'sbe', 'electronic_execution_mode': 'performance'})
        groups = {
            'functional': " xc='hse06', exx_factor_mode='learned' ",
            'system': ' nstate=2, al_vec1=8,0,0, al_vec2=0,8,0, al_vec3=0,0,8 ',
            'kgrid': ' num_kgrid=2,2,2 ',
        }
        with patch('salmonpy._shared_hse.NativeFastHSEModel') as model:
            probe.readonly_hse_model(None, None, None, .01, 64, 'hse_taylor4',
                                     'fixed-test', [], groups=groups, symmetry=False,
                                     decomposition=(1,1,1,1,1), orbital_probe=False,
                                     execution_mode='performance')
            self.assertEqual(model.call_args.kwargs['execution_mode'], 'performance')

    def test_readonly_model_checks_profile_and_enables_orbital_restart(self):
        from unittest.mock import patch
        import test_subcycled_checkpoint_mpi as probe
        from salmonpy.errors import InputError
        groups = {
            'functional': " xc='hse06', exx_factor_mode='learned' ",
            'system': ' nstate=2, al_vec1=8,0,0, al_vec2=0,8,0, al_vec3=0,0,8 ',
            'kgrid': ' num_kgrid=2,2,2 ',
        }
        for layout in ((1,1,1,1,1), (1,2,1,1,1)):
            with patch('salmonpy._shared_hse.NativeFastHSEModel') as model:
                probe.readonly_hse_model(None, None, None, .01, 64, 'hse_taylor4',
                                         'fixed-test', [], groups=groups, symmetry=False,
                                         decomposition=layout, orbital_probe=True)
                self.assertIs(model.call_args.kwargs['orbital_repartition'], True)
                self.assertEqual(model.call_args.kwargs['decomposition'], layout)
        with patch('salmonpy._shared_hse.NativeFastHSEModel') as model:
            with self.assertRaises(InputError):
                probe.readonly_hse_model(None, None, None, .01, 64, 'hse_taylor4',
                                         'fixed-test', [], groups=groups, symmetry=True,
                                         decomposition=(1,2,1,1,1), orbital_probe=True)
            model.assert_not_called()

    def test_readonly_spatial_model_requires_production_profile_and_protocol(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import test_subcycled_checkpoint_mpi as probe
        from salmonpy.errors import InputError
        groups = {
            'functional': " xc='hse06', exx_factor_mode='learned' ",
            'system': ' nstate=2, al_vec1=8,0,0, al_vec2=0,8,0, al_vec3=0,0,8 ',
            'kgrid': ' num_kgrid=2,2,2 ',
        }
        with patch('salmonpy._shared_hse.NativeFastHSEModel') as model:
            probe.readonly_hse_model(None, None, None, .01, 64, 'hse_taylor4',
                                     'fixed-test', [], groups=groups, symmetry=False,
                                     decomposition=(1,1,1,1,1), orbital_probe=False)
            self.assertIs(model.call_args.kwargs['orbital_repartition'], True)
        for protocol, symmetry in ((1, False), (0, False), (1, True)):
            lib = SimpleNamespace(sp_fast_hse_spatial_ace_protocol=Mock(return_value=protocol))
            with patch('salmonpy._shared_hse.NativeFastHSEModel') as model:
                if protocol == 1 and not symmetry:
                    probe.readonly_hse_model(None, lib, None, .01, 64, 'hse_taylor4',
                                             'fixed-test', [], groups=groups, symmetry=symmetry,
                                             decomposition=(1,1,2,1,1), orbital_probe=False)
                    self.assertIs(model.call_args.kwargs['orbital_repartition'], False)
                else:
                    with self.assertRaises(InputError):
                        probe.readonly_hse_model(None, lib, None, .01, 64, 'hse_taylor4',
                                                 'fixed-test', [], groups=groups, symmetry=symmetry,
                                                 decomposition=(1,1,2,1,1), orbital_probe=False)
                    model.assert_not_called()

    def test_readonly_mixed_model_requires_production_protocol(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import test_subcycled_checkpoint_mpi as probe
        from salmonpy.errors import InputError
        groups = {
            'functional': " xc='hse06', exx_factor_mode='learned' ",
            'system': ' nstate=2, al_vec1=8,0,0, al_vec2=0,8,0, al_vec3=0,0,8 ',
            'kgrid': ' num_kgrid=2,2,2 ',
        }
        for version in (1, 0):
            lib = SimpleNamespace(sp_fast_hse_spatial_ace_protocol=Mock(return_value=1),
                                  sp_fast_hse_mixed_ace_protocol=Mock(return_value=version))
            with patch('salmonpy._shared_hse.NativeFastHSEModel') as model:
                if version == 1:
                    probe.readonly_hse_model(None, lib, None, .01, 64, 'hse_taylor4',
                                             'fixed-test', [], groups=groups, symmetry=False,
                                             decomposition=(1,2,2,1,1), orbital_probe=False)
                    self.assertIs(model.call_args.kwargs['orbital_repartition'], False)
                else:
                    with self.assertRaises(InputError):
                        probe.readonly_hse_model(None, lib, None, .01, 64, 'hse_taylor4',
                                                 'fixed-test', [], groups=groups, symmetry=False,
                                                 decomposition=(1,2,2,1,1), orbital_probe=False)
                    model.assert_not_called()

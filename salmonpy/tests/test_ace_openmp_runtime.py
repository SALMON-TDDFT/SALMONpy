"""Process-wide OpenMP identity checks, independent of host libraries."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

tool = Path(__file__).resolve().parents[2] / 'tools' / 'build_fast_hse_mpi.py'
spec = importlib.util.spec_from_file_location('ace_builder', tool)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class RuntimeTests(unittest.TestCase):
    def test_alias_and_mpi_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'libgomp.so.1'
            path.touch()
            alias = Path(tmp) / 'libgomp.so'
            try:
                alias.symlink_to(path)
            except OSError:
                self.skipTest('symlink unavailable')
            self.assertEqual(builder.openmp_images([alias, path, 'libompitrace.so']), path.resolve())

    def test_mixed_or_duplicate(self):
        for extra in ('libomp.so.5', 'libiomp5.so', 'libgomp.so.1',
                      'libgomp-abcdef.so.1.0.0', 'libomp.dylib'):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                builder.openmp_images(['/one/libgomp.so.1', '/two/' + extra])

    def test_elf_conflict_before_load(self):
        for listing in ('libomp.so => /a/libomp.so (0x123)', 'libomp.so => not found'):
            with patch.object(builder.subprocess, 'check_output', side_effect=[
                    'libgomp.so.1 => /b/libgomp.so.1 (0x456)', listing]), \
                    patch('ctypes.CDLL') as load, self.assertRaises(ValueError):
                try:
                    builder.audit_linux_openmp('solver', 'library')
                finally:
                    load.assert_not_called()


class SequentialOpenBLASTests(unittest.TestCase):
    def test_locked_lp64_required(self):
        # Do not load an external library in this contract test.
        good = b'OpenBLAS 0.3.33 USE_LOCKING VORTEX SINGLE_THREADED'
        with patch('ctypes.CDLL') as load:
            blas = load.return_value
            blas.openblas_get_num_threads.return_value = 1
            blas.openblas_get_parallel.return_value = 0
            blas.openblas_get_config.return_value = good
            self.assertEqual(builder.locked_openblas(tool)['config'], good.decode())
            for invalid in (good.replace(b'USE_LOCKING', b''), good + b' USE64BITINT',
                            good + b' USE_OPENMP', good.replace(b'SINGLE_THREADED', b'')):
                blas.openblas_get_config.return_value = invalid
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    builder.locked_openblas(tool)
            blas.openblas_get_config.return_value = good
            for mode, count in ((1, 1), (2, 1), (0, 2)):
                blas.openblas_get_num_threads.return_value = count
                blas.openblas_get_parallel.return_value = mode
                with self.subTest(mode=mode, count=count), self.assertRaises(ValueError):
                    builder.locked_openblas(tool)

    def test_prefix_preference_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(builder.os.environ, clear=True), \
                patch.object(builder.subprocess,'run') as probe:
            candidate=Path(tmp)/'lib'/('libopenblas.dylib' if builder.sys.platform=='darwin' else 'libopenblas.so')
            candidate.parent.mkdir()
            candidate.touch()
            prefix=['-DCMAKE_PREFIX_PATH='+tmp]
            self.assertIsNone(builder.preferred_openblas(prefix+['-DBLA_VENDOR=Other']))
            probe.assert_not_called()
            probe.return_value.returncode=0
            self.assertEqual(builder.preferred_openblas(prefix),candidate)
            probe.return_value.returncode=1
            self.assertIsNone(builder.preferred_openblas(prefix))

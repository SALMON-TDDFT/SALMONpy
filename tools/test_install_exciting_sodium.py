"""No solver execution or network access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import install_exciting_sodium as sodium


class OptionalWorkerTests(unittest.TestCase):
    def test_patch_pins(self):
        for name, pin in [('live', sodium.PATCH), ('radial', sodium.RADIAL)]:
            sodium.require(sodium.TOOLS / f'exciting_sodium_{name}.patch', pin)

    def test_no_unverified_extraction(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            archive = root / 'wrong'
            archive.write_bytes(b'not sodium')
            with patch.object(sodium.subprocess, 'run') as run:
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    sodium.prepare(root, archive, Path('unused'))
                run.assert_not_called()

    def test_inventory(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            build = root / 'build'
            program = build / 'src/exciting_smp'
            program.parent.mkdir(parents=True)
            program.write_bytes(b'worker')
            with patch.object(sodium, 'audit'), patch.object(sodium, 'output', return_value='test'), \
                    patch.object(sodium, 'dependencies', return_value={'lib': 'original'}) as libs:
                sodium.finalize(root, build, Path(__file__))
                pin = sodium.digest(root / 'sodium.json')
                self.assertEqual(sodium.verify(root, pin), program)
                libs.return_value = {'lib': 'changed'}
                with self.assertRaisesRegex(ValueError, 'inventory'):
                    sodium.verify(root, pin)
                program.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    sodium.verify(root, pin)
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    sodium.verify(root, 'wrong')

    def test_failed_finalize_keeps_original_error(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(sodium, 'audit', side_effect=ValueError('audit failed')):
                with self.assertRaisesRegex(ValueError, 'audit failed'):
                    sodium.finalize(root, root / 'build', Path(__file__))

    def test_missing_library(self):
        with patch.object(sodium, 'output', return_value='libx.so => not found'):
            with self.assertRaises(ValueError):
                sodium.dependencies('worker')


if __name__ == '__main__':
    unittest.main()

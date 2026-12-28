"""Offline film replay guards. No solver invocation."""
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from salmonpy.run_record import _save


class ReplayTest(unittest.TestCase):
    def test_restore_and_rejections(self):
        root = Path(__file__).resolve().parents[2]/'tutorials'/'thin-film'
        if not root.is_dir():
            root = Path(__file__).resolve().parents[1]/'tutorials'/'thin-film'
        spec = importlib.util.spec_from_file_location('film_replay', root/'replay.py')
        replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(replay)
        cfg = json.loads((root/'film.json').read_bytes())
        cfg.update(material='weak', thickness_nm=160, wavelength_nm=700, pulse_fs=10)
        cases = [dict(dx_nm=h, dt_fs=t, steps=round(cfg['duration_fs']/t))
                 for h,t in [(20,.008),(10,.008),(5,.008),(5,.004),(5,.002)]]
        resolved = dict(input=cfg, model=cfg['models']['weak'], cases=cases,
                        benchmark=False, vacuum_reference=True)
        engine = SimpleNamespace(sha256='1'*64)
        cpu = dict(omp=1, blas=1)
        with TemporaryDirectory() as tmp, patch('salmonpy._preflight.team', return_value=cpu), \
                patch('salmonpy._preflight.load_runtime', return_value=engine):
            target = Path(tmp)/'input.json'
            pin = _save(tmp, 'film', resolved, engine, cpu, driver=root/'film.py')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                replay.prepare(tmp, '0'*64, tmp, target)
            with self.assertRaisesRegex(ValueError, 'registered'):
                replay.prepare(tmp, pin, tmp, target, portable=True)
            with patch.object(replay.platform, 'python_version', return_value='other'):
                with self.assertRaisesRegex(ValueError, 'different'):
                    replay.prepare(tmp, pin, tmp, target)
            self.assertFalse(target.exists())
            result = replay.prepare(tmp, pin, tmp, target)
            self.assertFalse(result['solver_started'])
            self.assertEqual(json.loads(target.read_bytes()), cfg)
            with self.assertRaises(FileExistsError):
                replay.prepare(tmp, pin, tmp, target)
            path = Path(tmp)/'run-input.json'
            path.write_bytes(path.read_bytes().replace(b'160', b'161'))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                replay.prepare(tmp, hashlib.sha256(path.read_bytes()).hexdigest(), tmp, target)

"""Synthetic checkpoint history parts only. No MPI or solver initialization."""
from contextlib import closing
import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from salmonpy import _checkpoint_frames as cf
from salmonpy.examples._field_history import _ScheduledSave


class SealedHistory(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old = self.root/'checkpoint-00000001'
        self.new = self.root/'checkpoint-00000002'
        self.old.mkdir()
        self.new.mkdir()
        self.name = 'frames-0.bin'
        self.source = self.old/self.name
        self.target = self.new/self.name
        self.source.write_bytes(b'abcdef')
        self.evidence = cf.FrameFiles()
        self.evidence.seed(self.source, None)
        self.evidence.checksum(self.source)
        self.written = cf.FrameFiles()
        self.written.links = []

    @skipUnless(hasattr(os, 'O_DIRECTORY'), 'link cleanup requires directory descriptors')
    def test_alias_is_read_only_and_candidate_cleanup_is_scoped(self):
        with closing(cf._PartStream(self.target, 8, self.written, self.evidence.verified, cut=6)) as stream:
            self.assertTrue(self.source.samefile(self.target))
            with self.assertRaisesRegex(ValueError, 'sealed'):
                stream.write(np.array([1], dtype='u1'))
            stream.seek(6)
            stream.write(np.array([103, 104], dtype='u1'))
        with closing(cf._PartStream(self.target, 8, cut=6)) as stream:
            self.assertEqual(stream.read(8), b'abcdefgh')
        self.written.abandon_links()
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source.read_bytes(), b'abcdef')
        self.assertEqual(self.source.stat().st_nlink, 1)

    def test_independent_save_after_sealed_generation(self):
        independent = cf.FrameFiles()
        with closing(cf._PartStream(self.target, 8, independent, self.evidence.verified, cut=6)) as out:
            out.seek(6)
            out.write(np.array([103, 104], dtype='u1'))
        self.assertFalse(self.source.samefile(self.target))
        with closing(cf._PartStream(self.target, 8, cut=6)) as stream:
            self.assertEqual(stream.read(8), b'abcdefgh')

    @skipUnless(hasattr(os, 'O_DIRECTORY'), 'link cleanup requires directory descriptors')
    def test_cleanup_rejects_replaced_directory(self):
        with closing(cf._PartStream(self.target, 8, self.written, self.evidence.verified, cut=6)):
            pass
        self.new.rename(self.root/'original')
        self.new.mkdir()
        (self.root/'original'/self.name).rename(self.target)
        self.written.abandon_links()
        self.assertTrue(self.target.samefile(self.source))

    @skipUnless(hasattr(os, 'O_DIRECTORY'), 'link cleanup requires directory descriptors')
    def test_cleanup_preserves_published_links(self):
        with closing(cf._PartStream(self.target, 8, self.written, self.evidence.verified, cut=6)):
            pass
        (self.new/'complete.json').touch()
        self.written.abandon_links()
        self.assertTrue(self.target.samefile(self.source))

    @skipUnless(hasattr(os, 'O_DIRECTORY'), 'link cleanup requires directory descriptors')
    def test_unrelated_alias_rejected(self):
        stamp = self.evidence.verified.stamp
        writer = _ScheduledSave(NS(rank=0), None, self.root, {}, [])
        writer.latest = NS(run=writer.run, step=1, files=[(self.name, stamp)],
                           directory_id=(self.old.stat().st_dev, self.old.stat().st_ino))
        writer.created_id = (self.new.stat().st_dev, self.new.stat().st_ino)
        other = self.root/'unrelated'
        other.write_bytes(b'abcdef')
        os.link(other, self.target)
        with self.assertRaises(ValueError):
            writer.bind_history(self.new, {self.name: cf._frame_stamp(self.target)})
        self.assertEqual(other.read_bytes(), b'abcdef')

    def test_link_unavailable_uses_private_copy(self):
        with patch.object(os, 'link', side_effect=OSError(errno.ENOTSUP, 'no link')):
            with closing(cf._PartStream(self.target, 8, self.written, self.evidence.verified, cut=6)):
                self.assertFalse(self.source.samefile(self.target))
                self.assertEqual(self.target.read_bytes(), b'abcdef')
                self.assertEqual(self.written.links, [])

    def test_split_after_short_initial_part(self):
        with patch.object(cf, '_PART_BYTES', 8):
            with closing(cf._PartStream(self.target, 25, self.written, self.evidence.verified, cut=6)) as out:
                out.seek(6)
                out.write(np.arange(19, dtype='u1'))
            self.assertEqual([p.stat().st_size for p in self.written.parts], [6, 8, 8, 3])
            with closing(cf._PartStream(self.target, 25, cut=6)) as stream:
                stream.seek(5)
                self.assertEqual(stream.read(20), b'f'+bytes(range(19)))

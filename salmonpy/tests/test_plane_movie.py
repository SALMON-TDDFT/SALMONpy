"""Synthetic nonuniform slices only. No solver or MPI."""
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from salmonpy._coordinate_planes import PlaneWriter, read_coordinate_planes, read_coordinate_plane_geometry
from salmonpy.plane_movie import render, _edges, _interfaces


def synthetic(directory, count, *, start=1, dt=.05, stride=1, shift=0., medium=1, pml=.15):
    a = np.linspace(-1, 1, 101)
    faces = (a+.3*a**3+shift, np.linspace(-1, 1, 81), np.arange(3.))
    mesh = NS(counts=(100, 80, 2), cell_faces=faces)
    ids = np.zeros((3, 2, 80, 100), dtype=int)
    ids[:, :, 25:55, 35:65] = medium
    ids[1, :, 24, 35:65] = medium
    field = NS(_comm=NS(rank=0, size=1), _tiled=False, directory=directory,
               dt=dt, checkpoint_decomposition=(1, 1, 1),
               calculation=NS(geometry=NS(grid=mesh), materials=(1, 2), material_ids=ids,
                              pml_thickness=((pml, pml), (pml, pml), (0., 0.))))
    writer = PlaneWriter(field, ((2, 0), (1, 2)), stride)
    raw = np.zeros((12, 2, 80, 100))
    x, y = (faces[0][1:]+faces[0][:-1])/2, faces[1][:-1, None]
    for step in range(start, start+count):
        for c in (0, 8):
            phase = 2*np.pi*(step-1+c/16)/count
            r = np.hypot(x-.48*np.cos(phase), y-.36*np.sin(phase))
            raw[c] = np.cos(17*r-2*phase)*np.exp(-3*r*r)
        writer.capture(step, raw)
    writer.close()
    return writer.stream_path


class PlaneMovie(unittest.TestCase):
    def test_restart_segments(self):
        with TemporaryDirectory() as tmp:
            def part(name, count, **kw):
                folder = Path(tmp)/name
                folder.mkdir()
                return synthetic(folder, count, **kw)

            a = part('a', 2)
            b = part('b', 1, start=3)
            c = part('c', 2, start=4)
            empty = part('empty', 0)
            frames = list(read_coordinate_planes([a, empty, b, c]))
            self.assertEqual([row[0] for row in frames], [1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
            for sources, reason in (([a, c], 'gap'), ([a, b, b], 'overlap'),
                                    ([c, a], 'reversed'), ([], 'no coordinate')):
                with self.assertRaisesRegex(ValueError, reason):
                    list(read_coordinate_planes(sources))
            for key, value in [('dt', .051), ('stride', 2), ('shift', 1e-9), ('medium', 2), ('pml', .2)]:
                bad = part(key, 2, start=3, **{key: value})
                with self.assertRaisesRegex(ValueError, 'incompatible'):
                    list(read_coordinate_planes([a, bad]))

    def test_static_geometry(self):
        with TemporaryDirectory() as tmp:
            path = synthetic(Path(tmp), 3)
            ids, thickness = read_coordinate_plane_geometry(path, 2, 0)
            self.assertEqual(ids.shape, (3, 80, 100))
            self.assertEqual(ids[:, 24, 35].tolist(), [0, 1, 0])
            self.assertEqual(ids[:, 25, 35].tolist(), [1, 1, 1])
            self.assertEqual(thickness[0].tolist(), [.15, .15])
            data = bytearray(path.read_bytes())
            data[data.index(b'\n')+1+32] ^= 1
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, 'damaged'):
                list(read_coordinate_planes(path))

    def test_boundary_positions(self):
        # Include a material/material interface and nonuniform cell widths.
        ids = np.array([[0, 1, 2], [0, 1, 1]])
        lines = _interfaces(ids, np.array([-3., -1., 0., 4.]), np.array([-2., 1., 3.]))
        np.testing.assert_array_equal(lines, [
            [[-1, -2], [-1, 1]], [[0, -2], [0, 1]], [[-1, 1], [-1, 3]], [[0, 1], [4, 1]]])

    def test_spacing(self):
        faces = np.array([0., 1., 4.])
        np.testing.assert_array_equal(_edges(faces, False), [-.5, .5, 2.5])
        np.testing.assert_array_equal(_edges(faces, True), faces)

    @unittest.skipUnless(find_spec('matplotlib') and shutil.which('ffmpeg')
                         and shutil.which('ffprobe'), 'optional video tools')
    def test_encode(self):
        with TemporaryDirectory() as tmp:
            path = synthetic(Path(tmp), 3)
            output = Path(tmp)/'sample.mp4'
            with self.assertRaises(ValueError):
                render(path, output, axis='x', index=0)
            self.assertFalse(output.exists())
            with self.assertRaisesRegex(ValueError, 'overlap'):
                render([path, path], output, axis='z', index=0)
            self.assertFalse(output.exists())
            from matplotlib.animation import FFMpegWriter
            grab = FFMpegWriter.grab_frame
            clocks = []

            def capture(writer, **kwargs):
                fig = writer.fig
                clocks.append([(t.get_text(), t.get_position(), t.get_ha(), t.get_family())
                               for t in fig.texts if t.get_text()[:1].isdigit()])
                for ax in fig.axes[:2]:
                    self.assertLess(ax.get_xlim()[0], 0)
                    self.assertEqual(len(ax.patches), 4)
                    self.assertGreaterEqual(len(ax.collections), 3)
                grab(writer, **kwargs)

            # Cross a decimal digit boundary and a restart in one movie.
            first, second = Path(tmp)/'first', Path(tmp)/'second'
            first.mkdir()
            second.mkdir()
            sources = [synthetic(first, 1, start=199), synthetic(second, 2, start=200)]
            with patch.object(FFMpegWriter, 'grab_frame', capture):
                self.assertEqual(render(sources, output, axis='z', index=0), 3)
            for i, pair in enumerate(clocks):
                self.assertEqual([t[0] for t in pair],
                                 [f'{(199+i+offset)*.05:.6f}' for offset in (0, .5)])
                for j, (_, position, align, family) in enumerate(pair):
                    self.assertEqual(position, clocks[0][j][1])
                    self.assertEqual((align, family), ('right', ['monospace']))
            frames = subprocess.check_output([
                'ffprobe', '-v', 'error', '-count_frames', '-show_entries',
                'stream=nb_read_frames', '-of', 'csv=p=0', str(output)])
            self.assertEqual(int(frames), 3)
            with self.assertRaises(FileExistsError):
                render(path, output, axis='z', index=0)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                render(path, Path(tmp)/'bad.mp4', axis='z', index=0)
            self.assertFalse((Path(tmp)/'bad.mp4').exists())

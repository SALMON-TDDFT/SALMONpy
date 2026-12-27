"""Stream a coordinate-grid E/H slice to MP4 without starting a solver."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._coordinate_planes import read_coordinate_planes, read_coordinate_plane_geometry


def _position(faces, centered):
    if centered:
        return faces[:-1] + np.diff(faces)*.5
    return faces[:-1]


def _edges(faces, centered):
    if centered:
        return faces
    # Midpoints between adjacent face samples, extrapolated at the ends.
    mid = faces[:-1] + np.diff(faces)*.5
    return np.r_[faces[0] - .5*(faces[1]-faces[0]), mid]


def _interfaces(ids, u, v):
    """Draw exact sample-cell edges, including interfaces between distinct IDs."""
    j, i = np.nonzero(ids[:, 1:] != ids[:, :-1])
    vertical = np.stack((u[i+1], v[j], u[i+1], v[j+1]), axis=1)
    j, i = np.nonzero(ids[1:] != ids[:-1])
    horizontal = np.stack((u[i], v[j+1], u[i+1], v[j+1]), axis=1)
    return np.concatenate((vertical, horizontal)).reshape(-1, 2, 2)


def _overlay(ax, lines, faces, thickness, normal, pos, x, y):
    from matplotlib.collections import LineCollection
    ax.set_autoscale_on(False)
    style = dict(color='#364458', alpha=.24, linewidth=0, zorder=2)
    low, high = thickness[normal]
    if ((low and pos <= faces[normal][0]+low) or
            (high and pos >= faces[normal][-1]-high)):
        ax.axvspan(*ax.get_xlim(), **style)
    else:
        for d, span, limits in ((x, ax.axvspan, ax.get_xlim()), (y, ax.axhspan, ax.get_ylim())):
            low, high = thickness[d]
            if low:
                span(limits[0], faces[d][0]+low, **style)
            if high:
                span(faces[d][-1]-high, limits[1], **style)
    for color, width in (('white', 2.6), ('#172235', 1.3)):
        ax.add_collection(LineCollection(lines, colors=color, linewidths=width, zorder=3),
                          autolim=False)


def render(source, output, *, axis, index, electric='x', magnetic='y', fps=12):
    """Render a path or ordered list of paths and return the frame count."""
    from matplotlib.animation import FFMpegWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output = Path(output)
    if output.suffix.lower() != '.mp4' or type(fps) is not int or fps <= 0:
        raise ValueError('expected an MP4 path and positive integer fps')
    if output.exists():
        raise FileExistsError(output)
    xyz = tuple('xyz')
    normal, e, h = map(xyz.index, (axis, electric, magnetic))
    x, y = [i for i in range(3) if i != normal]

    def frames():
        for step, te, th, a, k, E, H, faces in read_coordinate_planes(source):
            if (a, k) == (normal, index):
                yield step, (te, th), (E[e], H[h]), faces

    # Validate the complete input before encoding. Keep only frame-sized arrays.
    peaks = [0., 0.]
    count = 0
    for step, times, fields, faces in frames():
        if not count:
            half_dt = times[0] / step / 2
        count += 1
        for i, values in enumerate(fields):
            peak = np.max(np.abs(values))
            if not np.isfinite(peak):
                raise ValueError('nonfinite field sample')
            peaks[i] = max(peaks[i], peak)
    if not count:
        raise ValueError('no recorded frames for this plane')

    fig = Figure(figsize=(12.8, 6.4), dpi=100, facecolor='#f4f7fa')
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=.075, right=.965, bottom=.12, top=.78, wspace=.28)
    fig.text(.045, .9, f'Yee grid   /   {axis.upper()} slice  {index}',
             fontsize=19, weight='bold', color='#16324a')
    counter = fig.text(.95, .9, '', ha='right', fontsize=16, family='monospace')
    # Keep the decimal point and every static label at fixed pixel coordinates.
    precision = max(6, 2 - int(np.floor(np.log10(half_dt))))
    time_format = f'.{precision}f' if precision <= 10 and times[1] < 1e8 else '.10e'
    first = source[0] if isinstance(source, (list, tuple)) else source
    geometry = read_coordinate_plane_geometry(first, normal, index)
    if geometry is not None:
        ids, thickness = geometry
        lines = _interfaces(ids[e], _edges(faces[x], x == e), _edges(faces[y], y == e))
        note = f'Black line: material boundary (E{electric} grid)'
        if np.any(thickness):
            note += '      Gray: PML'
        fig.text(.5, .023, note, ha='center', color='#16324a', fontsize=11)
    panels = []
    for i, (ax, component) in enumerate(zip(fig.subplots(1, 2), (e, h))):
        centered = [(j == component) != bool(i) for j in range(3)]
        u, v = (_edges(faces[j], centered[j]) for j in (x, y))
        pos = _position(faces[normal], centered[normal])[index]
        limit = peaks[i] or 1.
        mesh = ax.pcolormesh(u, v, np.zeros((len(v)-1, len(u)-1)),
                             cmap='RdBu_r', vmin=-limit, vmax=limit, shading='flat')
        ax.set_xlim(u[0], u[-1])
        ax.set_ylim(v[0], v[-1])
        if geometry is not None:
            _overlay(ax, lines, faces, thickness, normal, pos, x, y)
        ax.set(xlabel=xyz[x], ylabel=xyz[y], aspect='equal')
        fig.colorbar(mesh, ax=ax, orientation='horizontal', pad=.18, fraction=.06)
        label = 'EH'[i]+xyz[component]
        box = ax.get_position(original=True)
        fig.text(box.x0, .82, f'{label}    {axis}={pos:.6g}', fontsize=13, weight='bold')
        fig.text(box.x1-.21, .82, 't (a.u.)', fontsize=12)
        clock = fig.text(box.x1, .82, '', ha='right', family='monospace', fontsize=12)
        panels.append((mesh, clock))

    writer = FFMpegWriter(fps=fps, codec='libx264',
                          extra_args=['-pix_fmt', 'yuv420p', '-movflags', '+faststart'])
    with TemporaryDirectory(dir=output.parent) as tmp:
        movie = Path(tmp)/'frames.mp4'
        written = 0
        with writer.saving(fig, str(movie), dpi=100):
            for step, times, fields, _ in frames():
                counter.set_text(f'Step {step}')
                for (mesh, clock), time, values in zip(panels, times, fields):
                    mesh.set_array(values.ravel())
                    clock.set_text(format(time, time_format))
                writer.grab_frame(facecolor=fig.get_facecolor())
                written += 1
        if written != count:
            raise ValueError('input changed during encoding')
        os.link(movie, output)
    return count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='+', help='plane files in chronological order')
    parser.add_argument('output')
    parser.add_argument('--axis', choices=list('xyz'), required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--electric', choices=list('xyz'), default='x')
    parser.add_argument('--magnetic', choices=list('xyz'), default='y')
    parser.add_argument('--fps', type=int, default=12)
    print(render(**vars(parser.parse_args())), 'frames')

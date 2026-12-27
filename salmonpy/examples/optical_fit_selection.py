"""Propose fit families, then explicitly compare candidates; never starts FDTD."""
import argparse
import json
from pathlib import Path
from ._inputs import example_args


def _plot(result, windows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from salmonpy.bands import HARTREE_EV
    measured = result['measurements']
    reference = result['interpolation_reference']
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout='constrained')
    energy = measured['omega'] * HARTREE_EV
    axes[0, 0].plot(energy, measured['epsilon'].real, 'k.', label='Measurements')
    for axis in (axes[0, 1], axes[1, 0]):
        axis.plot(energy, measured['epsilon'].imag, 'k.', label='Measurements')
    for curve in result['curves']:
        x = curve['omega'] * HARTREE_EV
        value = curve['epsilon']
        axes[0, 0].plot(x, value.real, label=curve['id'])
        for axis in (axes[0, 1], axes[1, 0]):
            axis.plot(x, value.imag, label=curve['id'])
        delta = value - reference['epsilon']
        axes[1, 1].plot(x, delta.imag, label=curve['id'])
        if 'fdtd_epsilon' in curve:
            conversion = curve['fdtd_epsilon'] - value
            axes[2, 0].plot(x, conversion.real, label=curve['id'])
            axes[2, 1].plot(x, conversion.imag, label=curve['id'])
    if windows:
        axes[1, 0].set_xlim(*next(iter(windows.values())))
    axes[1, 0].set_yscale('symlog', linthresh=1e-10)
    titles = [
        'Re epsilon', 'Im epsilon', 'First reporting window: Im epsilon',
        'Im error against PCHIP reference (not new measurements)',
        'FDTD conversion: Re additional error', 'FDTD conversion: Im additional error',
    ]
    for axis, title in zip(axes.flat, titles):
        axis.set(title=title, xlabel='Photon energy (eV)')
        axis.grid(alpha=.25)
        if axis.lines:
            axis.legend(fontsize=9)
        else:
            axis.text(.5, .5, 'No conversion requested or available',
                      transform=axis.transAxes, ha='center')
    fig.savefig(output / 'comparison.png', dpi=160)
    fig.savefig(output / 'comparison.pdf')
    plt.close(fig)


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    from salmonpy.optical_fit import plan_optical_fit, fit_optical_candidates, _case_advisories
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args, cfg = example_args(parser, 'optical_fit_selection')
    plan = plan_optical_fit(**cfg['plan'])
    if not args.run:
        review = dict(plan)
        review['material'] = cfg['material']
        review['windows_ev'] = cfg['windows_ev']
        review['plots'] = cfg['plots']
        review['transparent_max_ev'] = cfg.get('transparent_max_ev')
        review['cases'] = [
            dict(case, advisories=_case_advisories(plan, case)) for case in cfg['cases']
        ]
        print(json.dumps(review, ensure_ascii=False, indent=2))
        return
    if args.output is None:
        parser.error('explicit --run --output NEW_DIRECTORY required for fitting')
    from salmonpy.optical_materials import load_material
    data = load_material(cfg['material'])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'conditions.json').write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    result = fit_optical_candidates(data.omega, data.epsilon, plan=plan,
                                    cases=cfg['cases'], windows_ev=cfg['windows_ev'],
                                    transparent_max_ev=cfg.get('transparent_max_ev'))
    result['source_sha256'] = data.metadata['source_sha256']
    result['material'] = cfg['material']
    if cfg['plots']:
        _plot(result, cfg['windows_ev'], args.output)
    import numpy as np
    for index, curve in enumerate(result.pop('curves')):
        filename = 'candidate_' + str(index) + '.npz'
        row = next(item for item in result['candidates'] if item['id'] == curve['id'])
        row['curve_file'] = filename
        np.savez(args.output / filename,
                 **{key: value for key, value in curve.items() if key != 'id'})
    for name in ('measurements', 'interpolation_reference'):
        np.savez(args.output / (name + '.npz'), **result.pop(name))
    (args.output / 'comparison.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8'
    )
    print('Comparison saved; no model adopted and no FDTD started:', args.output)


if __name__ == '__main__':
    main()

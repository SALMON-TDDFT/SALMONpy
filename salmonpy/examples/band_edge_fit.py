"""Explicit continuous-frequency TL/CL fitting; no FDTD or MPI execution."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from ._inputs import example_args


def _case(request):
    cfg, case = request
    from salmonpy.band_edge import BandEdge, BandOscillator, fit_band_edge, reference_diagnostics
    from salmonpy.optical_materials import load_material
    from salmonpy.bands import HARTREE_EV
    data = load_material(cfg['material'])
    lo, hi = cfg['band_ev']
    use = (data.energy_eV >= lo) & (data.energy_eV <= hi)
    w, target = data.omega[use], data.epsilon[use]
    initial_values = dict(case['initial'])
    initial_values['oscillators'] = tuple(BandOscillator(**p) for p in initial_values['oscillators'])
    initial = BandEdge(**initial_values)
    model, report = fit_band_edge(w, target, initial=initial, **case['fit'])
    fine = BandEdge.from_config(model.config, quadrature_order=cfg['check_quadrature_order'])
    values, checked = model.permittivity(w), fine.permittivity(w)
    cutoff = cfg['transparent_max_ev']/HARTREE_EV
    diagnostics = reference_diagnostics(w,target,values,transparent_max_energy=cutoff)
    refinement = reference_diagnostics(w,checked,values,transparent_max_energy=cutoff)
    return {'id':case['id'], 'parameters':asdict(model.config), 'fit':report,
            'diagnostics':diagnostics, 'quadrature_check':refinement,
            'tail_join_au':model.tail_join,
            'omega':w, 'measured':target, 'fitted':values,
            'source_sha256':hashlib.sha256(data.source_path.read_bytes()).hexdigest()}


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path)
    args,cfg = example_args(parser,'band_edge_fit')
    if not args.run or args.output is None:
        parser.error('export/edit input first; explicit --run --output NEW_DIRECTORY starts fitting')
    workers = cfg['workers']
    if type(workers) is not int or workers < 1:
        parser.error('workers must be a positive integer')
    names = [case['id'] for case in cfg['cases']]
    if len(set(names)) != len(names) or any(Path(name).name != name for name in names):
        parser.error('case IDs must be distinct single path components')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'conditions.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    requests = [(cfg,case) for case in cfg['cases']]
    if workers == 1:
        results = list(map(_case,requests))
    else:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
            results = list(pool.map(_case,requests))
    import numpy as np
    records = []
    for result in results:
        arrays = {key:result.pop(key) for key in ('omega','measured','fitted')}
        np.savez(args.output/(result['id']+'.npz'),**arrays)
        (args.output/(result['id']+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
        records.append(result)
        print(result['id'],result['fit']['converged'],result['diagnostics'],flush=True)
    (args.output/'comparison.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    if cfg['plots']:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from salmonpy.bands import HARTREE_EV
        fig,axes = plt.subplots(2,2,figsize=(13,10),layout='constrained')
        for i,result in enumerate(records):
            with np.load(args.output/(result['id']+'.npz')) as z:
                e,target,value = z['omega']*HARTREE_EV,z['measured'],z['fitted']
                if i==0:
                    axes[0,0].plot(e,target.real,'k.',label='table')
                    axes[0,1].plot(e,target.imag,'k.',label='table')
                    axes[1,0].plot(e,target.imag,'k.',label='table')
                axes[0,0].plot(e,value.real,label=result['id'])
                axes[0,1].plot(e,value.imag,label=result['id'])
                axes[1,0].plot(e,value.imag,label=result['id'])
                axes[1,1].plot(e,(value-target).imag,label=result['id'])
        axes[1,0].set_xlim(cfg['band_ev'][0],cfg['transparent_max_ev']+.3)
        axes[1,0].set_yscale('symlog',linthresh=cfg['plot_log_threshold'])
        axes[1,1].set_xlim(cfg['transparent_max_ev'],cfg['band_ev'][1])
        for ax,label in zip(axes.flat,['Re epsilon','Im epsilon','Im epsilon: low energy','Im epsilon error']):
            ax.set(xlabel='Photon energy (eV)',ylabel=label)
            ax.grid(alpha=.25)
            ax.legend(fontsize=9)
        fig.savefig(args.output/'reference-models.png',dpi=160)
        fig.savefig(args.output/'reference-models.pdf')
        plt.close(fig)


if __name__ == '__main__':
    main()

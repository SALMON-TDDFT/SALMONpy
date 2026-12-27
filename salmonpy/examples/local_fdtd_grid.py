"""Prepare a local-resolution coordinate plan; never run FDTD or initialize MPI.

python -m salmonpy.examples.local_fdtd_grid NEW_DIRECTORY [--input SETTINGS.json] [--plot]
All lengths are bohr. fine_spacing and coarse_spacing are independent [x,y,z]
arrays in SETTINGS.json. Use Grid.from_local_plan for explicit serial FDTD states.
"""
import argparse
import json
from pathlib import Path
from salmonpy.geometry import plan_local_grid


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--write-input',type=Path)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args(argv)
    source=args.input if args.input else Path(__file__).with_name('inputs')/'local_fdtd_grid.json'
    settings=json.loads(source.read_text(encoding='utf-8'))
    if args.write_input is not None:
        with args.write_input.open('x', encoding='utf-8') as stream:json.dump(settings,stream,indent=2);stream.write('\n')
        print('Input written; no calculation started:',args.write_input);return
    if args.output is None:parser.error('output is required unless --write-input is used')
    result=plan_local_grid(**settings)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'grid.json').open('x', encoding='utf-8') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    with (args.output/'settings.json').open('x', encoding='utf-8') as stream:json.dump(settings,stream,indent=2);stream.write('\n')
    preview='not_requested';preview_error=None
    if args.plot:
        try:
            import matplotlib.pyplot as plt
            figure,axes=plt.subplots(3,1,figsize=(8,7),sharex=True)
            try:
                for d,axis in enumerate(axes):
                    axis.plot(result['cell_centers'][d],result['cell_widths'][d],'.-',markersize=3)
                    axis.axvspan(result['fine_bounds'][0][d],result['fine_bounds'][1][d],alpha=.15,color='green')
                    axis.set_ylabel('xyz'[d]+' width (bohr)');axis.grid(alpha=.2)
                axes[-1].set_xlabel('Position (bohr)')
                figure.suptitle('Local grid preparation only; no calculation started')
                figure.tight_layout();figure.savefig(args.output/'grid.png',dpi=150)
                preview='saved'
            finally:plt.close(figure)
        except (ImportError,OSError,RuntimeError) as exc:
            import warnings
            preview='unavailable';preview_error=f'{type(exc).__name__}: {exc}'
            warnings.warn('Grid plan saved; preview unavailable: '+preview_error,UserWarning,stacklevel=2)
    report=dict(status='prepared',calculation_started=False,mpi_initialized_by_example=False,
                cell_counts=result['cell_counts'],vacuum_cfl_dt_au=result['vacuum_cfl_dt_au'],
                uniform_solver_namelist_ready=False,fdtd_state_ready=True,preview_status=preview,preview_error=preview_error,output=str(args.output))
    with (args.output/'report.json').open('x', encoding='utf-8') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(report,indent=2))
    return result


if __name__=='__main__':main()

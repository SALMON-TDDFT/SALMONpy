"""8原子立方Siの保存済みGSをASEの経路とバンド図に接続。"""
import argparse
from pathlib import Path
from salmonpy.dft import GroundStateResult
from salmonpy.fdtd import SalmonExecutable
from salmonpy.examples._inputs import example_args


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('executable'); p.add_argument('sha256'); p.add_argument('gs')
    p.add_argument('directory'); p.add_argument('--threads', type=int, default=None)
    args,cfg=example_args(p,'ase_bands')
    import matplotlib
    matplotlib.use('Agg')
    from salmonpy.ase import atoms_from_initial, run_bands
    engine = SalmonExecutable(args.executable, args.sha256)
    with GroundStateResult.open(args.gs).band_initial_state(executable=engine) as initial:
        atoms = atoms_from_initial(initial)
        path = None if cfg["path"] is None else atoms.cell.bandpath(cfg["path"],npoints=cfg["points"])
        result = run_bands(initial, atoms, path, args.directory,
                           bands=cfg['bands'],reference_ev=cfg['reference_ev'], threads=args.threads,
                           path_options=cfg['automatic'] if path is None else None)
    result.plot(filename=str(Path(args.directory)/'bands.png'), show=False)


if __name__ == '__main__':
    main()

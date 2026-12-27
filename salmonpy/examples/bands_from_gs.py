"""dft_siで生成した8原子立方SiのGSからバンドを計算・描画。"""
import argparse
from pathlib import Path
from salmonpy.dft import GroundStateResult
from salmonpy.fdtd import SalmonExecutable
from salmonpy.bands import BandPath
from salmonpy.examples._inputs import example_args


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('executable'); p.add_argument('sha256'); p.add_argument('gs')
    p.add_argument('directory'); p.add_argument('--threads', type=int, default=None)
    args,cfg=example_args(p,'bands_from_gs')
    import matplotlib
    matplotlib.use('Agg')
    engine = SalmonExecutable(args.executable, args.sha256)
    path = BandPath(cfg['path']['vertices'],cfg['path']['segments'],cfg['path']['labels'])
    with GroundStateResult.open(args.gs).band_initial_state(executable=engine) as initial:
        result = initial.run(path, args.directory, bands=cfg['bands'], threads=args.threads)
    # 明示的な絶対エネルギー基準。Fermi準位を推定しません。
    ax = result.plot(reference_ev=cfg['reference_ev'])
    ax.figure.savefig(Path(args.directory)/'bands.png', dpi=cfg['dpi'])


if __name__ == '__main__':
    main()

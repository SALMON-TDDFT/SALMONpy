"""ASEなしで8原子立方SiのGSと力を計算。格子は接続例であり収束値ではありません。"""
import argparse
import numpy as np
from salmonpy.dft import DFT, Pseudopotential, SCFSettings
from salmonpy.fdtd import SalmonExecutable
from salmonpy.errors import SCFReviewRequired
from salmonpy.examples._inputs import example_args


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('executable'); p.add_argument('sha256'); p.add_argument('pseudo')
    p.add_argument('directory', help='新規GS保存先')
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--no-restart',action='store_true',help='波動関数・GS再開データを保存せず、エネルギーと力を得る')
    p.add_argument('--max-iterations',type=int,default=None,help='SCF上限。少数反復は接続確認用で物理収束の検証ではありません。')
    args,cfg=example_args(p,'dft_si')
    model=DFT(**cfg['model'],pseudopotentials=[Pseudopotential.from_file(args.pseudo,**cfg['pseudo'])])
    try:
        gs = model.run(
            SalmonExecutable(args.executable, args.sha256), args.directory,
            scf=SCFSettings(max_iterations=args.max_iterations, **cfg['scf']),
            threads=args.threads, save_restart=not args.no_restart,
        )
    except SCFReviewRequired as review:
        gs = review.result
        print('SCF converged:', gs.converged, 'Restart saved:', gs.restart_saved)
        print('Saved GS/output:', gs.directory)
        if review.report_directory is not None:
            print('Residual CSV/plot/report:', review.report_directory)
        else:
            print('Residual report unavailable; inspect the saved solver log.')
        print('Review the residual history before choosing downstream use or further SCF.')
        print('No downstream calculation or automatic retry was started.')
        return
    print('Energy [Hartree]:', gs.energy_hartree)
    print('SCF converged:',gs.converged,'Restart saved:',gs.restart_saved)
    print('Forces [Hartree/bohr]:', gs.forces_hartree_per_bohr)


if __name__ == '__main__':
    main()

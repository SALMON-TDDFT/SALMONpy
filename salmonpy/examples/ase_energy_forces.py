"""ASE構造からPZ/KYのenergy・forces。最適化は精度確認後に別途行います。"""
import argparse
from salmonpy.dft import Pseudopotential, SCFSettings
from salmonpy.fdtd import SalmonExecutable
from salmonpy.examples._inputs import example_args


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('executable'); p.add_argument('sha256'); p.add_argument('pseudo')
    p.add_argument('directory'); p.add_argument('--threads', type=int, default=None)
    args,cfg=example_args(p,'ase_energy_forces')
    from ase.build import bulk
    from salmonpy.ase_calculator import SalmonCalculator
    atoms = bulk(**cfg['structure'])
    atoms.calc = SalmonCalculator(executable=SalmonExecutable(args.executable, args.sha256),
        directory=args.directory,
        pseudopotentials=[Pseudopotential.from_file(args.pseudo,**cfg['pseudo'])],
        electrons=cfg['electrons'],states=cfg['states'],grid=cfg['grid'],kmesh=cfg['kmesh'],
        scf=SCFSettings(**cfg['scf']), threads=args.threads)
    print('Energy [eV]:', atoms.get_potential_energy())
    print('Forces [eV/Å]:', atoms.get_forces())  # 同じ構造なら上の計算結果を再利用
    print('Saved GS:', atoms.calc.last_ground_state)


if __name__ == '__main__':
    main()

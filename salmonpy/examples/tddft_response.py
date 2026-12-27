"""保存済みGSからA→J。二つの波形を同じGSから順番に独立実行します。"""
import argparse
from pathlib import Path
import numpy as np
from salmonpy.dft import GroundStateResult
from salmonpy.fdtd import SalmonExecutable
from salmonpy.fields import AcosPulse
from salmonpy.crystal import respond
from salmonpy.examples._inputs import example_args


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('executable'); p.add_argument('sha256'); p.add_argument('gs')
    p.add_argument('directory', help='新規親ディレクトリ')
    p.add_argument('--threads', type=int, default=None)
    p.add_argument("--execution-mode",choices=("checked","performance"),default=None)
    args,cfg=example_args(p,'tddft_response')
    output = Path(args.directory)
    output.mkdir(parents=True, exist_ok=False)
    engine = SalmonExecutable(args.executable, args.sha256)
    gs = GroundStateResult.open(args.gs)
    with gs.tddft_initial_state(executable=engine, max_steps=cfg['time']['steps'], threads=args.threads) as initial:
        for i, amplitude in enumerate(cfg['amplitudes']):
            drive = AcosPulse(amplitude=amplitude,**cfg['pulse']).sample(np.arange(cfg['time']['steps']+1)*cfg['time']['dt'])
            result = respond(initial, drive, output_directory=output/f'run-{i}',execution_mode=args.execution_mode)
            print('電荷電流密度 j [a.u.]:', result.current[-1])
    # 短い接続試験用波形。物理評価にはパルス・dt・伝播時間の収束確認が必要。


if __name__ == '__main__':
    main()

"""合成2バンド模型でA→Jと独立状態を試す。実物質の予測ではありません。"""
import argparse
import numpy as np
from salmonpy.sbe import SBEInitialState
from salmonpy.fields import AcosPulse
from salmonpy.crystal import respond
from salmonpy.examples._inputs import example_args,sbe_model


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', help='新規出力ディレクトリ')
    p.add_argument("--execution-mode", choices=("checked", "performance"), default=None)
    args,cfg=example_args(p,'sbe_response')
    initial=sbe_model(cfg['model'])
    dt=cfg['time']['dt']
    drive=AcosPulse(**cfg['pulse']).sample(np.arange(cfg['time']['steps']+1)*dt)
    result = respond(initial, drive, output_directory=args.directory, execution_mode=args.execution_mode)
    # 同じ初期状態から作る各状態は独立。AはA/c、出力は電荷電流密度 j（SALMONの物質電流は -j）。
    with initial.new_state(dt=dt, execution_mode=args.execution_mode) as a, \
            initial.new_state(dt=dt, execution_mode=args.execution_mode) as b:
        print('Independent-state currents:', a.step(cfg['independent_A'][0]), b.step(cfg['independent_A'][1]))
    print('バッチ計算の最終電流:', result.current[-1])


if __name__ == '__main__':
    main()

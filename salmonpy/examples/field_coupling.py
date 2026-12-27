"""合成2バンドSBEを場の部品（j→A）と結合する。実物質の予測ではありません。

python -m salmonpy.examples.field_coupling NEW_OUTPUT_DIRECTORY
"""
import argparse
from pathlib import Path
import numpy as np
from salmonpy.sbe import SBEInitialState
from salmonpy.examples._inputs import example_args,sbe_model
from salmonpy.fields import AcosPulse
from salmonpy.maxwell import Transverse, Longitudinal, Multiscale1D, SPEED_OF_LIGHT, couple


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', help='新規出力ディレクトリ（存在しないこと）')
    p.add_argument("--execution-mode", choices=("checked", "performance"), default=None)
    args,cfg=example_args(p,'field_coupling')
    out = Path(args.directory)
    if out.exists(): raise SystemExit(f'{out} already exists')
    out.mkdir(parents=True)

    material=sbe_model(cfg['model'])
    pulse=AcosPulse(**cfg['pulse'])
    dt,steps=cfg['time']['dt'],cfg['time']['steps']

    # 1) 外場をそのまま与える（SALMON trans_longi='tr'）
    tr = couple(material, Transverse(pulse), dt=dt, steps=steps, output_directory=out/'transverse',execution_mode=args.execution_mode)
    # 2) バルクの縦波配置：誘起場が電流から決まる（trans_longi='lo'）
    lo = couple(material, Longitudinal(pulse), dt=dt, steps=steps, output_directory=out/'longitudinal',execution_mode=args.execution_mode)
    # 3) 1次元伝播：3セルの層に左から入射（SALMON多スケールの1D）。c*dt = 刻み幅で真空分散なし
    layer = Multiscale1D(cells=cfg['layer']['cells'],spacing=cfg['layer']['spacing_in_c_dt']*SPEED_OF_LIGHT*dt,vacuum=tuple(cfg['layer']['vacuum']),incident=pulse)
    ms = couple(material, layer, dt=dt, steps=steps, output_directory=out/'multiscale_1d',execution_mode=args.execution_mode)

    # 結果の current は電荷電流密度 j（SBEの状態も j を返す。SALMONの物質電流は -j）
    print('外場の最大|A成分|        :', np.abs(tr.A[:,0,cfg['display_component']]).max())
    print('縦波配置の最大|A成分|    :', np.abs(lo.A[:,0,cfg['display_component']]).max())
    print('1D層・各セルの最大|A成分|:', np.abs(ms.A[:,:,cfg['display_component']]).max(axis=0))
    print('出力:', out)


if __name__ == '__main__':
    main()

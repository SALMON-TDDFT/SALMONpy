"""Offline synthetic comparison CLI using the packaged estimator."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from salmonpy._exchange_estimate import PROFILE, estimate, layout


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('nr','nk','occupied','ranks'):
        parser.add_argument('--'+arg,type=int,required=True)
    parser.add_argument('--symmetry',required=True,help='cubic, z, identity or cubic symmetry file')
    parser.add_argument('--method',choices=['auto','kfft','pair'],default='auto')
    args = parser.parse_args()
    data = layout(args.nr,args.nk,args.occupied,args.symmetry,args.ranks)
    report = estimate(data, PROFILE, args.method)
    print(json.dumps(report,indent=2))
    if report['method'] is None:
        raise SystemExit('予測差が10%以内です。--method kfft または --method pair を選択してください。')

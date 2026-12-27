"""Explicit passive LD fit of synthetic data; no solver, table download or GS."""
import argparse
from dataclasses import asdict
import json
import warnings
import numpy as np
from salmonpy.ld import LorentzDrude, fit_lorentz_drude
from salmonpy.examples._inputs import example_args

def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tensor',action='store_true',help='synthetic reciprocal tensor fit; requires SciPy')
    parser.add_argument('--poles',type=int,nargs='+',default=None)
    parser.add_argument('--optimizer',choices=['native','scipy'],default=None)
    parser.add_argument('--starts',type=int,default=None)
    parser.add_argument('--max-iterations',type=int,default=None)
    args,cfg=example_args(parser,'ld_fit')
    if args.tensor:
        from salmonpy.ld import TensorLorentzDrude, fit_lorentz_drude_tensor
        truth=TensorLorentzDrude(**cfg['tensor_truth'])
        initial=TensorLorentzDrude(**cfg['tensor_initial'])
        freq=cfg['tensor_omega'];omega=np.linspace(freq['start'],freq['stop'],freq['samples'])
        model,report=fit_lorentz_drude_tensor(omega,truth.permittivity_tensor(omega),
            initial=initial,units='atomic_gaussian',rtol=cfg['tensor_rtol'],
            metadata={'reference':'synthetic tensor, not a real TDDFT material'})
        print(json.dumps({'model':asdict(model.config),'report':report},indent=2,allow_nan=False))
        return
    freq=cfg['omega'];omega=np.linspace(freq['start'],freq['stop'],freq['samples'])
    truth=LorentzDrude(**cfg['truth'])
    epsilon=truth.permittivity(omega)
    records=[]
    for poles in args.poles:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter('always')
            model,report=fit_lorentz_drude(omega,epsilon,poles=poles,drude=cfg['drude'],
                units='atomic_gaussian',optimizer=args.optimizer,starts=args.starts,max_iterations=args.max_iterations,
                reference=cfg['reference'])
        records.append({'model':None if model is None else asdict(model),'report':report.as_dict()})
    print(json.dumps(records,indent=2,allow_nan=False))

if __name__=='__main__':main()

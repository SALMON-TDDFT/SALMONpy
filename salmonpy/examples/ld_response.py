"""Synthetic LD response. Use --write-input FILE before editing conditions."""
import argparse
import numpy as np
from salmonpy import LorentzDrude
from salmonpy.examples._inputs import example_args

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--anisotropic',action='store_true')
parser.add_argument('--execution-mode',choices=('checked','performance'))
args,cfg=example_args(parser,'ld_response')
if args.anisotropic:
    from salmonpy.ld import TensorLorentzDrude
    material=TensorLorentzDrude(**cfg['tensor_material'])
else:material=LorentzDrude(**cfg['material'])
dt=cfg['time']['dt'];time=np.arange(cfg['time']['steps']+1)*dt
f=cfg['field'];shift=time-f['center']
field=(f['amplitude']*np.exp(-(shift/f['width'])**2)*np.cos(f['omega']*shift))[:,None]*np.asarray(f['polarization'])
response=material.respond(field,dt=dt,execution_mode=args.execution_mode)
print('Final time (a.u.):',response.time[-1])
print('Final current (a.u.):',response.current[-1])
print('epsilon tensor at requested frequency:',material.permittivity_tensor(cfg['probe_omega']))
print('Final displacement D (a.u.):',material.displacement(field,response.polarization)[-1])

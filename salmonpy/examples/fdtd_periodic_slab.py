"""Transverse-periodic slab, x PML; synthetic optical input, atomic units.

python -m salmonpy.examples.fdtd_periodic_slab RUNTIME NEW_OUTPUT [--ld]
Requires the runtime's per-axis FDTD boundary implementation. No build/download.
"""
import argparse
from salmonpy.runtime import load_runtime
from salmonpy.fdtd import FDTD, Boundaries, Dielectric, PlaneWave, PlaneMonitor
from salmonpy.geometry import Grid, Geometry, Shape
from salmonpy.fields import AcosPulse
from salmonpy.ld import LorentzDrude
from salmonpy.examples._inputs import example_args,fdtd_model

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('runtime');p.add_argument('directory');p.add_argument('--ld',action='store_true')
p.add_argument('--native-planes',action='store_true',help='collect/collocate complete transverse planes; matching native runtime needed for diagnostics')
p.add_argument('--epsilon-infinity',type=float,default=None,help='instantaneous LD background, used with --ld')
p.add_argument('--threads',type=int)
a,cfg=example_args(p,'fdtd_periodic_slab')
if a.ld:
    cfg['ld_material']['parameters']['epsilon_infinity']=a.epsilon_infinity
    cfg['calculation']['materials']=[cfg['ld_material']]
if a.native_planes:cfg['calculation']['planes']=cfg['planes']
calculation=fdtd_model(cfg['calculation'])
result=load_runtime(a.runtime,required=['fdtd']).run(calculation,a.directory,threads=a.threads)
print(result.directory)
print('For vacuum-normalized complex Fresnel comparison, use tools/test_fdtd_periodic.py.')

if a.native_planes:
    if not result.planes:
        print('Calculation completed; native plane diagnostics unavailable. See runtime/observation warning.')
    for plane in result.planes:
        print('Plane:',plane.axis,plane.position,'bohr; E/H shape:',plane.E.shape,
              'net crossing energy:',plane.flux().energy[-1],'hartree')

"""Synthetic waveplate: preview by default; --run explicitly starts FDTD.

python -m salmonpy.examples.fdtd_waveplate BUILD_JSON NEW_DIRECTORY --plate quarter --run
Use --spacing 4 for a spatial refinement.
This is a lossless principal-axis validation slab, not a fitted real material.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from salmonpy.ld import TensorLorentzDrude
from salmonpy.fdtd import FDTD,PlaneWave,Boundaries,SalmonExecutable,FDTDMPI
from salmonpy.fields import AcosPulse
from salmonpy.geometry import Grid,Shape,Geometry
from salmonpy.subpixel import SubpixelSmoothing
from salmonpy.analysis import waveplate_diagnostic,read_table
from salmonpy.examples._inputs import example_args,read_example


def configuration(plate=None,spacing=None,angle=None,subpixel=None,*,settings=None):
    cfg=read_example('fdtd_waveplate')['parameters'] if settings is None else settings
    plate=cfg['cli']['plate'] if plate is None else plate
    spacing=cfg['cli']['spacing'] if spacing is None else spacing
    angle=np.deg2rad(cfg['cli']['angle_degrees']) if angle is None else angle
    subpixel=cfg['cli']['subpixel'] if subpixel is None else subpixel
    if plate not in ('quarter','half'):raise ValueError('quarter or half required')
    if not np.isfinite(spacing) or spacing<=0:raise ValueError('positive spacing required')
    if not np.isfinite(angle):raise ValueError('finite rotation angle in radians required')
    cs,sn=np.cos(angle),np.sin(angle)
    rotation=np.array([[cs,-sn,0.],[sn,cs,0.],[0.,0.,1.]])
    thickness=cfg['thickness'][plate]
    grid=Grid((cfg['grid']['transverse_cells'],)*2+(2*int(np.ceil(cfg['grid']['half_length']/spacing)),),(spacing,)*3)
    shape=Shape('box',(cfg['grid']['transverse_cells']*spacing,cfg['grid']['transverse_cells']*spacing,thickness))
    geometry=Geometry(grid,(shape,))
    material=TensorLorentzDrude(**cfg['pole'],strength=[np.zeros((3,3))],epsilon_infinity=rotation@np.diag(cfg['principal_epsilon'])@rotation.T)
    dt=cfg['time']['dt_per_spacing']*spacing
    calculation=FDTD(geometry,materials=(material,),dt=dt,steps=int(np.ceil(cfg['time']['duration']/dt)),
        boundaries=Boundaries(tuple(cfg['boundaries'])),
        source=PlaneWave(AcosPulse(**cfg['pulse'],polarization=rotation@np.asarray(cfg['principal_polarization'])),2,cfg['source_position']),
        observations=(cfg['observation'],),observation_stride=cfg['observation_stride'],
        smoothing=SubpixelSmoothing() if subpixel else None)
    actual=float(np.count_nonzero(geometry.material_ids()[cfg['grid']['transverse_cells']//2,cfg['grid']['transverse_cells']//2,:])*spacing)
    return calculation,thickness if subpixel else actual


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('build_record',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--plate',choices=['quarter','half'],default=None)
    p.add_argument('--angle-degrees',type=float,default=None,help='rotate principal axes about lab z; incident principal components remain equal')
    p.add_argument('--spacing',type=float,default=None)
    p.add_argument('--ranks',type=int,default=None)
    p.add_argument('--subpixel',action='store_true',help='LD-only interface preparation at the input pulse carrier')
    p.add_argument('--run',action='store_true',help='explicitly launch FDTD; omit for preview')
    p.add_argument('--threads',type=int);p.add_argument('--timeout',type=float)
    a,cfg=example_args(p,'fdtd_waveplate');calculation,thickness=configuration(a.plate,a.spacing,np.deg2rad(a.angle_degrees),a.subpixel,settings=cfg)
    decomposition=FDTDMPI((1,1,a.ranks))
    if not a.run:
        print(json.dumps(dict(mode='preview_only',grid=calculation.geometry.grid.counts,dt=calculation.dt,steps=calculation.steps,
            thickness_bohr=thickness,smoothing_reference_omega=calculation.smoothing_reference,assets=list(calculation.input_assets()),message='No solver launched. Use --run explicitly inside an allocated compute job.'),indent=2))
        return
    runner=SalmonExecutable.from_mpi_build(a.build_record)
    result=runner.run(calculation,a.output,mpi=decomposition,threads=a.threads,timeout=a.timeout)
    table=read_table(result.directory/'obs1_at_point_rt.data')
    electric=np.column_stack([table.column('E_'+axis) for axis in 'xyz'])
    report=waveplate_diagnostic(table.column('Time'),electric,omega=cfg['pulse']['omega'],indices=cfg['diagnostic_indices'],thickness=thickness,units='atomic_gaussian',angle=np.deg2rad(a.angle_degrees))
    report['phasor']=[[float(z.real),float(z.imag)] for z in report['phasor']]
    for key in ('stokes_normalized','analytic_stokes_normalized'):report[key]=report[key].tolist()
    report.update(plate=a.plate,thickness_bohr=thickness,synthetic_material=True,angle_degrees=a.angle_degrees,smoothing_reference_omega=calculation.smoothing_reference)
    (a.output/'polarization.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

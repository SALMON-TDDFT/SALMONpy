"""JSON conditions for runnable examples; no calculation on import or export."""
import argparse
import json
from pathlib import Path
import sys


def read_example(name,path=None):
    def reject(value):raise ValueError('nonfinite JSON value: '+value)
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('duplicate JSON key: '+key)
            result[key]=value
        return result
    source=Path(path) if path is not None else Path(__file__).with_name('inputs')/(name+'.json')
    document=json.loads(source.read_text(encoding='utf-8'),parse_constant=reject,object_pairs_hook=pairs)
    if document.get('schema')!='salmonpy.example/1' or document.get('example')!=name:
        raise ValueError('input schema or example name differs: '+name)
    if not isinstance(document.get('parameters'),dict):raise ValueError('parameters must be an object')
    return document


def example_args(parser,name,argv=None):
    """Export before required run arguments; explicit CLI values override JSON defaults."""
    argv=sys.argv[1:] if argv is None else argv
    probe=argparse.ArgumentParser(add_help=False)
    probe.add_argument('--input',type=Path);probe.add_argument('--write-input',type=Path)
    request,_=probe.parse_known_args(argv)
    document=read_example(name,request.input)
    if request.write_input is not None:
        with request.write_input.open('x',encoding='utf-8') as stream:
            json.dump(document,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
        print('Input written; no calculation started:',request.write_input)
        parser.exit(0)
    parameters=document['parameters']
    cli=parameters.get('cli',{})
    if 'run' in cli:raise ValueError('execution requires explicit --run, not a JSON default')
    known={action.dest for action in parser._actions}
    if not isinstance(cli,dict) or set(cli)-known:raise ValueError('unknown CLI default in input')
    if name == 'mpi_mixed_native':
        explicit = {'checkpoint_repartition', 'confirm_checkpoint', 'confirm_timed_checkpoint', 'job_script', 'non_pjm',
                    'job_limit_seconds', 'checkpoint_margin_seconds', 'checkpoint_save_seconds',
                    'checkpoint_interval_seconds', 'stop_after_seconds', 'checkpoint_clock_steps'}
        forbidden = explicit.intersection(cli)
        if forbidden:
            raise ValueError('checkpoint options require explicit CLI input: ' + ', '.join(sorted(forbidden)))
    parser.set_defaults(**cli)
    parser.add_argument('--input',type=Path,help='external example JSON conditions')
    parser.add_argument('--write-input',type=Path,help='write editable JSON and exit without calculation')
    return parser.parse_args(argv),parameters


def sbe_model(record):
    """Construct the existing SBE API from explicit real/imaginary momentum entries."""
    import numpy as np
    from salmonpy.sbe import SBEInitialState
    values = dict(record)
    for name in ('momentum', 'nonlocal_velocity'):
        real = values.pop(name + '_real')
        imag = values.pop(name + '_imag')
        values[name] = np.asarray(real) + 1j * np.asarray(imag)
    return SBEInitialState(**values)


def fdtd_model(record):
    from salmonpy.geometry import Grid,Geometry,Shape
    from salmonpy.fdtd import FDTD,Dielectric,PlaneWave,Boundaries,PlaneMonitor
    from salmonpy.fields import AcosPulse
    from salmonpy.ld import LorentzDrude,TensorLorentzDrude
    factories={'dielectric':Dielectric,'lorentz_drude':LorentzDrude,'tensor_lorentz_drude':TensorLorentzDrude}
    grid=Grid(**record['grid']);geometry=Geometry(grid,tuple(Shape(**s) for s in record['shapes']))
    materials=tuple(factories[m['type']](**m['parameters']) for m in record['materials'])
    source=record['source']
    return FDTD(geometry,materials,dt=record['dt'],steps=record['steps'],
        source=PlaneWave(AcosPulse(**source['pulse']),axis=source['axis'],position=source['position']),
        boundaries=Boundaries(tuple(record['boundaries'])),observations=record['observations'],
        planes=tuple(PlaneMonitor(**p) for p in record['planes']),observation_stride=record['observation_stride'])

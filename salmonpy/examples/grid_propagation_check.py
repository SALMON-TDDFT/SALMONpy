"""Explicit periodic vacuum/dielectric/LD/tensor calculation, separate from grid preparation.

python -m salmonpy.examples.grid_propagation_check GRID.json NEW_DIRECTORY --dt 0.005
Lengths: bohr. Time: atomic units. No absorbing boundary or MPI. Reciprocal tensors are supported for background and LD.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from salmonpy.convergence import run_vacuum_grid_check, run_dielectric_grid_check, run_ld_grid_check, run_tensor_grid_check


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dt', type=float, required=True)
    parser.add_argument('--steps', type=int, default=20, help='default20: short installation check')
    material = parser.add_mutually_exclusive_group()
    material.add_argument('--epsilon',
                          help='positive scalar or three diagonal components as JSON')
    material.add_argument('--epsilon-file', type=Path,
                          help='JSON scalar, diagonal triple or (3,nz,ny,nx) E-positioned array')
    material.add_argument('--ld-demo', action='store_true',
                          help='use one synthetic two-pole dispersive material')
    material.add_argument('--tensor-demo', action='store_true',
                          help='synthetic nondispersive principal axes rotated45 degrees')
    material.add_argument('--tensor-file', type=Path,
                          help='JSON3x3 matrix or primal-node (nz,ny,nx,3,3) tensor field')
    material.add_argument('--ld-tensor-demo', action='store_true',
                          help='synthetic reciprocal two-pole LD including a rank-one pole')
    parser.add_argument('--current-source', type=Path,
                          help='NPZ with profile, samples and optional scalar initial_amplitude')
    parser.add_argument('--material-ids', type=Path, help='LD E-edge material IDs as a NumPy .npy array;0 is vacuum')
    parser.add_argument('--pml-thickness', help='JSON (3,2) lower/upper physical thicknesses in bohr')
    parser.add_argument('--pml-order', type=float, default=4.)
    parser.add_argument('--pml-reflection', type=float, default=1e-7,
                        help='nominal continuum amplitude target; not measured grid reflection')
    args = parser.parse_args(argv)
    parser_materials = args.ld_demo or args.ld_tensor_demo
    if args.material_ids and not parser_materials:
        parser.error('--material-ids is for LD demos; tensor fields use --tensor-file')
    boundary = (dict(pml_thickness=json.loads(args.pml_thickness), pml_order=args.pml_order,
                     pml_reflection=args.pml_reflection) if args.pml_thickness else {})
    # Reserve a fresh destination before this explicitly requested calculation.
    args.output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(args.grid.read_text(encoding='utf-8'))
    epsilon = json.loads(args.epsilon_file.read_text(encoding='utf-8')) if args.epsilon_file else (json.loads(args.epsilon) if args.epsilon is not None else None)
    if epsilon is None and (args.epsilon_file or args.epsilon is not None):
        parser.error('epsilon must contain positive real values')
    source_options = {}
    material_ids = np.load(args.material_ids, allow_pickle=False) if args.material_ids else 1
    if args.current_source:
        with np.load(args.current_source, allow_pickle=False) as data:
            profile = data['profile']
            samples = data['samples']
            amplitude = data['initial_amplitude'].item() if 'initial_amplitude' in data else 1.
        source_options = dict(source_profile=profile, source_samples=samples, initial_amplitude=amplitude)
        np.savez(args.output/'source.npz', profile=profile, samples=samples, initial_amplitude=amplitude)
    if args.material_ids:
        np.save(args.output/'material_ids.npy', material_ids, allow_pickle=False)
    if args.tensor_demo or args.tensor_file:
        epsilon_tensor = (json.loads(args.tensor_file.read_text(encoding='utf-8')) if args.tensor_file else
                          [[2.,0.,0.],[0.,6.5,-2.5],[0.,-2.5,6.5]])
        result = run_tensor_grid_check(plan, epsilon=epsilon_tensor, dt=args.dt, steps=args.steps, **source_options, **boundary)
        (args.output/'tensor.json').write_text(json.dumps(epsilon_tensor, indent=2)+'\n', encoding='utf-8')
    elif args.ld_tensor_demo:
        from salmonpy.ld import LorentzDrude, LDTensorModelConfig
        settings = dict(plasma_frequency=.7,
                        strength=[[[.5,.5,0.],[.5,.5,0.],[0.,0.,0.]],
                                  [[.4,-.1,0.],[-.1,.6,.1],[0.,.1,.2]]],
                        resonance=[0.,.4], damping=[.08,.08],
                        epsilon_infinity=[[2.,.3,0.],[.3,3.,.2],[0.,.2,4.]])
        model = LorentzDrude.from_config(LDTensorModelConfig(**settings))
        result = run_ld_grid_check(plan, materials=[model], material_ids=material_ids, dt=args.dt, steps=args.steps, **source_options, **boundary)
        (args.output/'material.json').write_text(json.dumps(settings, indent=2)+'\n', encoding='utf-8')
    elif args.ld_demo:
        from salmonpy.ld import LorentzDrude
        settings = dict(plasma_frequency=.7, strength=[.4,.6], resonance=[0.,.4],
                        damping=[.08,.08], epsilon_infinity=2.)
        result = run_ld_grid_check(plan, materials=[LorentzDrude(**settings)], material_ids=material_ids,
                                   dt=args.dt, steps=args.steps, **source_options, **boundary)
        (args.output/'material.json').write_text(json.dumps(settings, indent=2)+'\n', encoding='utf-8')
    elif epsilon is None:
        result = run_vacuum_grid_check(plan, dt=args.dt, steps=args.steps, **source_options, **boundary)
    else:
        result = run_dielectric_grid_check(plan, epsilon=epsilon, dt=args.dt, steps=args.steps, **source_options, **boundary)
    history = result.pop('history')
    result['component_positions'] = result['component_positions'].tolist()
    arrays = {'history': history}
    if 'material_history' in result:
        arrays['material_history'] = result.pop('material_history')
    for name in ('source_history', 'source_charge_density', 'balance_history'):
        if name in result:
            arrays[name] = result.pop(name)
    np.savez(args.output/'history.npz', **arrays)
    result.update(status='completed', steps=args.steps, dt_au=args.dt)
    (args.output/'report.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()

"""Offline grid/dt planning only; illustrative radius/hash, not a real Si setup."""
import argparse,json
from pathlib import Path
from salmonpy.convergence import plan_grid_scan,plan_dt_scan,plan_k_scan
from salmonpy.examples._inputs import example_args

def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    a,cfg=example_args(p,'convergence_plan')
    spatial=plan_grid_scan(cfg['cell_angstrom'],material_id=cfg['material_id'],radii=cfg['radii'],metadata=cfg['metadata'], **cfg['grid_scan'])
    temporal=plan_dt_scan(material_id=cfg['material_id'],impulse=cfg['impulse'])
    kpoints=plan_k_scan(material_id=cfg['material_id'], **cfg['k_scan'])
    with a.output.open('x', encoding='utf-8') as stream:json.dump({'grid':spatial,'dt':temporal,'k':kpoints},stream,indent=2);stream.write('\n')
    print(a.output)

if __name__=='__main__':main()

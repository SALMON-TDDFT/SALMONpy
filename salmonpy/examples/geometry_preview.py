"""材料ID格子を作成・保存。長さはbohr、0は真空。"""
import argparse
import numpy as np
from salmonpy.geometry import Grid, Geometry, Shape
from salmonpy.examples._inputs import example_args


def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', help='新規.npzファイル')
    args,cfg=example_args(p,'geometry_preview')
    geometry=Geometry(Grid(**cfg['grid']),tuple(Shape(**s) for s in cfg['shapes']))
    print('PMLと接触する面:', geometry.boundary_contacts(tuple(cfg['boundaries'])))
    with open(args.output, 'xb') as f:
        np.savez(f, material_ids=geometry.material_ids(),
                 midplane=geometry.slice(cfg['slice']['axis'],cfg['slice']['index']), spacing_bohr=geometry.grid.spacing)


if __name__ == '__main__':
    main()

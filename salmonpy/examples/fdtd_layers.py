"""Synthetic FDTD example; edit conditions via --input or export with --write-input."""
import argparse
from salmonpy.runtime import load_runtime
from salmonpy.examples._inputs import example_args,fdtd_model
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('runtime');p.add_argument('directory');p.add_argument('--threads',type=int)
a,cfg=example_args(p,'fdtd_layers');calculation=fdtd_model(cfg['calculation'])
result=load_runtime(a.runtime,required=['fdtd','material-id-independent']).run(calculation,a.directory,threads=a.threads)
for table in result.observations:
    print(table.columns);print(table.values[-1])

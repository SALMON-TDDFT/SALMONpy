"""Synthetic broadband charge-current response; no solver, download or GS."""
import argparse
import numpy as np
from salmonpy.examples._inputs import example_args
from salmonpy.analysis import (optical_conductivity, dielectric_function,
                               optical_linearity, optical_sum_rule)

def main():
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    args,cfg=example_args(argparse.ArgumentParser(description=__doc__),'optical_response')
    time=np.arange(cfg['time']['samples'])*cfg['time']['dt']
    field=np.zeros(len(time));field[0]=cfg['impulse_amplitude']
    options=cfg['options'];weight=cfg['conductivity'];scale=cfg['linearity_scale']
    sigma=optical_conductivity(time,weight*field,field,**options)
    epsilon=dielectric_function(sigma)
    scaled=optical_conductivity(time,weight*scale*field,scale*field,**options)
    print('sigma at first nonzero frequency:',sigma.values[1])
    print('epsilon:',epsilon.values[1])
    print('linearity:',optical_linearity(sigma,scaled,rtol=cfg['rtol']))
    print('finite-band diagnostic:',optical_sum_rule(sigma,
        expected_weight=weight*sigma.omega[-1],normalization='synthetic constant conductivity over sampled band'))

if __name__=='__main__': main()

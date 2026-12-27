"""Pulse and spectrum; --write-input FILE exports conditions without calculation."""
import argparse
import numpy as np
from salmonpy.fields import AcosPulse,sample_pulses
from salmonpy.analysis import spectrum
from salmonpy.examples._inputs import example_args
args,cfg=example_args(argparse.ArgumentParser(description=__doc__),'pulse_spectrum')
pulses=[AcosPulse(**p) for p in cfg['pulses']]
t=cfg['time'];a=sample_pulses(pulses,np.arange(t['start'],t['stop'],t['dt']))
e=a.electric_field();s=spectrum(e.time,e.values[:,cfg['component']],window=cfg['window'])
print(dict(s.config));print('Peak angular frequency:',s.omega[np.argmax(abs(s.values))])

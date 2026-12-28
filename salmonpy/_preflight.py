"""Shared read-only checks for the fixed examples."""
import os
from pathlib import Path

import numpy as np

from .config import _read_json
from .local_mpi import check
from .runtime import load_runtime

C = 299.792458


def team(ranks=1, threads=1, blas=1):
    return check(ranks, threads, blas, budget=os.getenv('SALMONPY_CPU_BUDGET'))


def film(runtime, path):
    cpu = team()
    path = Path(path)
    raw = path.read_bytes()
    cfg = _read_json(path, raw)
    keys = {'grids_nm','dt_fs','duration_fs','thickness_nm','models','material','pulse_fs','wavelength_nm'}
    if not isinstance(cfg, dict) or set(cfg) != keys:
        raise ValueError(f'expected film keys {sorted(keys)}')
    if not isinstance(cfg['grids_nm'], list) or not isinstance(cfg['models'], dict):
        raise ValueError('grids_nm must be a list and models an object')
    if not isinstance(cfg['material'], str) or cfg['material'] not in cfg['models']:
        raise ValueError('material must name an entry in models')
    grids = cfg['grids_nm']
    dt, length = cfg['dt_fs'], cfg['duration_fs']
    d = cfg['thickness_nm']
    model = cfg['models'][cfg['material']]
    if not isinstance(model, dict) or set(model) != {'plasma_eV','resonance_eV','damping_eV'}:
        raise ValueError('selected model requires plasma_eV, resonance_eV and damping_eV')
    params = [d, dt, length, cfg['pulse_fs'], cfg['wavelength_nm'], *grids,
              model['plasma_eV'], model['resonance_eV'], model['damping_eV']]
    if not all(type(x) in (int,float) and np.isfinite(x) and x > 0 for x in params):
        raise ValueError('positive finite parameters required')
    if len(grids)!=3 or not grids[0]>grids[1]>grids[2] or d>=600 or length<cfg['pulse_fs']+15:
        raise ValueError('need three decreasing spacings, d < 600 nm and at least 15 fs after pulse')
    if C*dt*np.sqrt(3)>=min(grids) or max(grids)>20 or cfg['wavelength_nm']<10*max(grids):
        raise ValueError('check CFL, PML clearance and wavelength resolution')
    for h in grids:
        for span in [1200, 900, 400, d/2]:
            if abs(span/h-round(span/h))>1e-9:
                raise ValueError('each dx must divide 1200, 900, 400 and half the thickness in nm')
    if abs(length/dt/4-round(length/dt/4))>1e-8:
        raise ValueError('duration must contain a whole number of four-step blocks')
    engine = load_runtime(runtime, required=['fdtd'])
    return raw, cfg, engine, cpu

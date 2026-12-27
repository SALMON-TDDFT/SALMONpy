"""Synthetic periodic SOC hybrid. Run in a fresh directory with 16 MPI ranks.

Arguments: build.json [HYB_GGA_XC_CAM_B3LYP 8 --verify-cam].
Use --verify-exchange or --verify-cam only with build_molecular_soc_probe.py --periodic-cam.
For a synthetic primitive cell use pbe0 5.13 --fcc --verify-exchange or
HYB_GGA_XC_CAM_B3LYP 8 --skew --verify-exchange for a sheared cell.
"""
from check_molecular_soc_scf import pseudo
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from mpi4py import MPI
from salmonpy.dft import DFT, SCFSettings
from salmonpy.native_gs import NativeGSBackend, _libxc_global_fraction
from salmonpy.errors import InputError

world = MPI.COMM_WORLD
if world.bcast(any(Path.cwd().iterdir()) if world.rank == 0 else None):
    raise ValueError('empty work directory required')
xc = sys.argv[2] if len(sys.argv)>2 else "pbe0"
length = float(sys.argv[3]) if len(sys.argv)>3 else 8.
cell = np.eye(3)*length
if '--fcc' in sys.argv:
    cell = length*(np.ones((3,3))-np.eye(3))
elif '--skew' in sys.argv:
    cell = length*np.array([[1.,.15,0.],[0.,1.,.1],[.05,0.,1.]])
model = DFT([2], cell, [[.5]*3], [pseudo()], 2, 2, [8]*3, [4,3,2],
            xc=xc, spin_orbit=True)
backend = NativeGSBackend(sys.argv[1], Path.cwd(), decomposition=(world.size,1,1,1,1))
context = SimpleNamespace(solver_comm=world, closed=False, _dependents=0,
                          group=SimpleNamespace(role='material'))
with backend.open(context) as session:
    available = session.libxc_global_hybrids()
    cam = session.libxc_range_separated_hybrids()
    np.testing.assert_allclose(list(cam['hyb_gga_xc_cam_b3lyp'].values()), [.33,.19,.65], atol=1e-14,rtol=0)
    assert not set(available).intersection(cam)
    assert not set(cam).intersection({'hyb_gga_xc_hse06','hyb_gga_xc_camy_pbeh','hyb_gga_xc_lc_vv10'})
    if model.xc in ('hyb_gga_xc_camy_b3lyp','hyb_gga_xc_lcy_pbe'):
        assert cam[model.xc]['kernel']=='yukawa'
    if world.rank == 0:
        print('Range-separated GGA hybrids',len(cam),flush=True)
        print('Global GGA hybrids',len(available),flush=True)
    for name, weight in [('hyb_gga_xc_pbeh', .25), ('hyb_gga_xc_bhandhlyp', .5),
                         ('hyb_gga_xc_b3lyp', .2), ('hyb_gga_xc_pbe38', .375)]:
        assert abs(available[name]-weight)<1e-14
        assert abs(_libxc_global_fraction(session.lib, name)-weight)<1e-14, name
    for name in ('hyb_gga_xc_hse06', 'hyb_gga_xc_cam_b3lyp', 'hyb_gga_xc_unknown', 'hyb_gga_xc_lc_vv10'):
        assert name not in available
        try:
            _libxc_global_fraction(session.lib, name)
        except InputError:
            continue
        raise AssertionError(name)
    if world.size > 1 and model.xc.startswith('hyb_gga_xc_'):
        from unittest.mock import patch
        import salmonpy.native_gs as native
        symbol = '_libxc_cam' if model.xc in cam else '_libxc_global_fraction'
        query = getattr(native, symbol)

        def mismatched(lib, name):
            value = query(lib, name)
            if world.rank != world.size-1:
                return value
            if isinstance(value, dict):
                return dict(value, omega=value['omega']+.01)
            return value*.99

        with patch.object(native, symbol, mismatched), patch.object(
                native.tempfile, 'mkdtemp', side_effect=AssertionError('unexpected GS start')):
            try:
                session.run(model, save_restart=False)
            except InputError as exc:
                assert 'DFT inputs/material IDs differ' in str(exc), exc
            else:
                raise AssertionError('different Libxc coefficients accepted')
        if world.rank == 0:
            print('PASS coefficient disagreement', flush=True)
    with session.run(model, scf=SCFSettings(max_iterations=150, tolerance=1e-6,
                     initial_wavefunction='gauss'), save_restart=False) as state:
        info = state.info
        assert info.converged and info.residual < info.tolerance
        assert np.isfinite(info.energy_hartree)
        for name in ('density','occupations','orbitals','eigenvalues'):
            data = state.array(name).values
            assert np.isfinite(data).all()
            if name == 'occupations':
                assert np.all(data == 1)
        if world.rank == 0:
            print(info, flush=True)
assert state.closed and session.closed and not context._dependents
if world.rank == 0:
    if '--verify-cam' in sys.argv or '--verify-exchange' in sys.argv:
        from soc_cam_reference import verify
        verify(Path.cwd(), length, model.xc, cell=cell)
    print('PASS periodic SOC', model.xc, world.size)

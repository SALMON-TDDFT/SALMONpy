"""Normal-incidence, single-pole synthetic LD slab regression, +x, Ez and Hy."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from salmonpy import __version__
from salmonpy.fdtd import Boundaries, FDTD, PlaneWave
from salmonpy.fields import AcosPulse
from salmonpy.geometry import Geometry, Grid, Shape
from salmonpy.ld import LorentzDrude
from salmonpy._preflight import C, film as check_film

NM, FS, EV = 0.0529177210903, 0.024188843265857, 27.211386245988
HC = 1239.841984332


def matrix(wavelength, thickness, m):
    """Vacuum ports, exp(-i omega t). Independent continuous LD expression."""
    e = HC / np.asarray(wavelength)
    n = np.sqrt(1 + m['plasma_eV']**2 /
                (m['resonance_eV']**2 - e**2 - 1j*m['damping_eV']*e))
    phase = 2*np.pi*n*thickness/wavelength
    a, b = np.cos(phase), -1j*np.sin(phase)
    den = 2*a + b*(n + 1/n)
    r, t = b*(1/n - n)/den, 2/den
    return np.abs(r)**2, np.abs(t)**2


def simulate(engine, cfg, dx, dt, folder, film, profile):
    m = cfg['models'][cfg['material']]
    ld = LorentzDrude(plasma_frequency=m['plasma_eV']/EV, strength=[1.],
                      resonance=[m['resonance_eV']/EV], damping=[m['damping_eV']/EV])
    h = dx/NM
    grid = Grid((round(2400/dx), 4, 4), (h, h, h))
    shape = Shape('box', (cfg['thickness_nm']/NM, 4*h, 4*h))
    pulse = AcosPulse(.0001, HC/cfg['wavelength_nm']/EV, cfg['pulse_fs']/FS)
    x = [-400, 400]
    if profile:
        x += [v for v in range(-800, 801, 20) if abs(v) != 400]
    probes = tuple(((np.floor(v/dx)+.5)*h, h/2, h/2) for v in x)
    calc = FDTD(Geometry(grid, (shape,) if film else ()), (ld,) if film else (),
                dt/FS, round(cfg['duration_fs']/dt),
                boundaries=Boundaries(('pml',)*2 + ('periodic',)*4),
                observation_stride=4, source=PlaneWave(pulse, 0, -900/NM), observations=probes)
    start = time.perf_counter()
    result = engine.run(calc, folder, threads=1, timeout=600)
    seconds = time.perf_counter()-start
    cols = [c.lower().replace('_','') for c in result.observations[0].columns]
    print(folder, seconds, cols, flush=True)
    values = np.stack([o.values for o in result.observations])
    if not np.isfinite(values).all():
        raise ValueError('nonfinite time series')
    return dict(t=values[0,:,0]*FS, x=np.array(probes)[:,0]*NM,
                E=values[:,:,cols.index('ez')], H=values[:,:,cols.index('hy')],
                seconds=seconds)


def run(runtime, path, out, benchmark=False):
    raw, cfg, engine, cpu = check_film(runtime, path)
    grids, dt = cfg['grids_nm'], cfg['dt_fs']
    out.mkdir(parents=True, exist_ok=False)
    (out/'input.json').write_bytes(raw)
    (out/'version.json').write_text(json.dumps(dict(benchmark=benchmark,version=__version__, runtime=engine.sha256,
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
    from salmonpy.check import _film_details, _report
    from salmonpy.run_record import _save
    cases = [(h,dt) for h in grids]+[(grids[-1],dt/2),(grids[-1],dt/4)]
    resolved = dict(input=cfg, model=cfg['models'][cfg['material']], benchmark=benchmark,
                    cases=[dict(dx_nm=h, dt_fs=step, steps=round(cfg['duration_fs']/step))
                           for h, step in cases], vacuum_reference=True)
    diagnostics = _report('film', lambda: _film_details(raw, cfg, engine, cpu))
    _save(out, 'film', resolved, engine, cpu, driver=__file__, diagnostics=diagnostics,
          assets={'input.json': diagnostics['details']['input_sha256']})
    for i,(h,step) in enumerate(cases):
        for film in [False,True]:
            name = str(i)+('-film' if film else '-vacuum')
            data = simulate(engine,cfg,h,step,out/name,film,i==2 and film and not benchmark)
            np.savez(out/(name+'.npz'),dx=h,dt=step,**data)


def spectrum(f, v, wavelengths):
    t = f['t']
    if (not np.array_equal(t, v['t']) or not np.array_equal(f['x'][:2],v['x'])
            or not np.allclose(np.diff(t), 4*f['dt'], rtol=0, atol=1e-8)):
        raise ValueError('inconsistent sampling')
    # Same integration weights cancel in both ratios.
    phase = np.exp(2j*np.pi*C*t[None,:]/wavelengths[:,None])
    uv = v['E'] @ phase.T
    uf = f['E'][:2] @ phase.T
    peak = np.max(abs(uv),axis=1)
    if not np.isfinite(peak).all() or min(peak)<=0:
        raise ValueError('missing vacuum signal')
    keep = (abs(uv)>=.1*peak[:,None]).all(axis=0)
    r, t = np.abs(uf[:,keep]/uv[:,keep]-np.array([[1],[0]]))**2
    return keep, np.column_stack((r,t,1-r-t))


def analyze(out):
    cfg = json.loads((out/'input.json').read_bytes())
    center = cfg['wavelength_nm']
    waves = center*np.linspace(.7,1.3,121)
    model = cfg['models'][cfg['material']]
    r,t = matrix(waves,cfg['thickness_nm'],model)
    ref = np.column_stack((r,t,1-r-t))
    common = np.ones(len(waves),dtype=bool)
    cases = []
    for i in range(5):
        with np.load(out/f'{i}-film.npz') as f, np.load(out/f'{i}-vacuum.npz') as v:
            if abs(f['t'][-1]-cfg['duration_fs'])>1e-7:
                raise ValueError('truncated trace')
            good, y = spectrum(f,v,waves)
            common &= good
            values = np.full_like(ref,np.nan)
            values[good] = y
            cases.append((float(f['dx']),float(f['dt']),float(f['seconds']),
                          float(v['seconds']),values))
    if not common[60] or common.sum()<3:
        raise ValueError('insufficient incident spectrum')
    x = waves[common]
    report = []
    for i,(h,step,seconds,vacuum,y) in enumerate(cases):
        if not np.isfinite(y[common]).all():
            raise ValueError('invalid spectrum')
        np.savetxt(out/f'spectrum-{i}.csv',np.column_stack((x,y[common],ref[common])),
                   delimiter=',',header='nm,R,T,A,R_matrix,T_matrix,A_matrix',comments='')
        report.append(dict(dx_nm=h,dt_fs=step,film_s=seconds,vacuum_s=vacuum,
                           center_RTA=y[60].tolist(),matrix_RTA=ref[60].tolist(),
                           max_abs_error=np.max(abs(y[common]-ref[common]),axis=0).tolist(),
                           change=None if not i else np.max(abs(y[common]-cases[i-1][-1][common]),axis=0).tolist()))
    (out/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('Common band (nm)',x[0],x[-1])
    for row in report:
        print(row['dx_nm'],row['dt_fs'],row['max_abs_error'])


def plot(out):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    cfg = json.loads((out/'input.json').read_bytes())
    fig,axes = plt.subplots(2,1,figsize=(8,6),sharex=True,layout='constrained')
    rows=json.loads((out/'comparison.json').read_bytes())
    for i in range(5):
        data = np.loadtxt(out/f'spectrum-{i}.csv',delimiter=',',skiprows=1)
        for k,label in enumerate('RTA',1):
            if i==4:
                line,=axes[0].plot(data[:,0],data[:,k],label=label,lw=2)
                axes[0].plot(data[:,0],data[:,k+3],'--',color='black',lw=1,
                             label='Transfer matrix' if k==1 else None)
        axes[1].semilogy(data[:,0],abs(data[:,1:4]-data[:,4:]).max(axis=1),
                         label=f"{rows[i]['dx_nm']:g} nm / {rows[i]['dt_fs']:g} fs")
    axes[0].set_ylabel('Power fraction')
    axes[1].set(xlabel='Wavelength (nm)',ylabel='Max |error| over R, T, A')
    for ax in axes:
        ax.legend(ncol=3,fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(out/'spectra.png',dpi=160)
    plt.close(fig)
    with np.load(out/'2-film.npz') as f:
        if len(f['x'])==2:
            return
        ids = np.argsort(f['x'])
        x,t = f['x'][ids],f['t']
        fields = f['E'][ids],f['H'][ids]
    fig,axes = plt.subplots(2,1,figsize=(8,4.8),sharex=True)
    fig.subplots_adjust(top=.87,bottom=.13,left=.14)
    lines=[]
    for ax,y,label,color in zip(axes,fields,['E$_z$','H$_y$'],['#156695','#ba4829']):
        d=cfg['thickness_nm']/2
        ax.axvspan(-d,d,color='#eedda7',alpha=.7)
        bound=1.1*np.max(abs(y))
        ax.set(xlim=(x.min(),x.max()),ylim=(-bound,bound),ylabel=label+' (a.u.)')
        ax.axhline(0,color='grey',lw=.6)
        lines.append(ax.plot(x,y[:,0],color=color,marker='.',ms=3)[0])
    axes[1].set_xlabel('Propagation coordinate x (nm)')
    title=fig.suptitle('')
    def frame(j):
        for line,y in zip(lines,fields):
            line.set_ydata(y[:,j])
        title.set_text(f"LD film   |   {cfg['thickness_nm']} nm   |   sample time {t[j]:06.2f} fs")
    frame(np.argmax(abs(fields[0][np.argmin(abs(x))])))
    fig.savefig(out/'fields.png',dpi=160)
    frames=np.linspace(0,len(t)-1,min(len(t),241),dtype=int)
    FuncAnimation(fig,frame,frames=frames).save(out/'fields.gif',writer=PillowWriter(fps=20))
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runtime')
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--benchmark',action='store_true',help='two probes only, no rendering')
    args=p.parse_args()
    run(args.runtime,args.input,args.output,args.benchmark)
    analyze(args.output)
    if not args.benchmark:
        plot(args.output)

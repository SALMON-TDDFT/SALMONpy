"""Run under mpiexec -n 16 python -m mpi4py with rebuilt native kernels."""
import hashlib
import sys
import numpy as np
from mpi4py import MPI
from salmonpy.fdtd import FDTD, CurrentSource, TFSF, Dielectric
from salmonpy.errors import InputError
from salmonpy.fields import AcosPulse
from salmonpy.geometry import Grid, Geometry
from salmonpy import LorentzDrude

comm = MPI.COMM_WORLD
assert comm.size == 16
N = 36
nt = 240
dt = .003
x = np.arange(N+1)-N/2
axes = [x*(1.25+d*.1+.002*x*x) for d in range(3)]
grid = Grid.from_local_plan(dict(schema='salmonpy.local-grid-plan/1', coordinates=[v.tolist() for v in axes]))
pulse = AcosPulse(.001, 20., .48, polarization=(0., 0., 1.))
points = [(18,)*3]+[tuple(i if d==j else 18 for j in range(3)) for d in range(3) for i in (11,24)]


def compute(materials, margin, sign=1):
    ids = np.zeros((3,N,N,N), dtype=np.int64)
    if materials:
        ids[:,16:20,16:20,16:20] = 1
    model = FDTD(Geometry(grid), materials, dt, nt, source=CurrentSource(np.zeros_like(ids,float),np.zeros(nt)),
                 material_ids=ids, pml_thickness=((10.,10.),)*3)
    if not materials:
        e,h = reference(margin,sign)
    values = np.zeros((nt,len(points),6))
    with model.new_state(comm=comm, grid=(4,2,2), tfsf=TFSF(pulse,0,sign,margin)) as state:
        ix = np.indices(state.core).reshape(3,-1).T+state.offset
        owned = [(p,tuple((pt-np.array(state.offset))[::-1])) for p,pt in enumerate(points)
                 if all(o<=i<o+n for i,o,n in zip(pt,state.offset,state.core))]
        peak = np.zeros(3)
        mask = ((ix>=margin)&(ix<N-margin)).all(axis=1)
        q = (ix[mask,0] if sign>0 else N-1-ix[mask,0])-margin+2
        for step in range(nt):
            state.step()
            fields = state.local_fields_split.reshape(6,2,*state.core[::-1]).sum(axis=1)
            for p,loc in owned:
                values[step,p] = fields[(slice(None),)+loc]
            if not materials:
                expected = np.zeros((6,len(ix)))
                expected[2,mask] = e[step,q]
                expected[4,mask] = -sign*h[step,q-int(sign<0)]
                diff = abs(fields.transpose(0,3,2,1).reshape(6,-1)-expected)
                peak = np.maximum(peak,[diff[:3].max(),diff[3:].max(),diff[:,~mask].max(initial=0)])
        assert not state.energy_balance_applicable
        try:
            state.checkpoint_capability
        except InputError:
            pass
        else:
            raise AssertionError('unsafe checkpoint support')
    comm.Allreduce(MPI.IN_PLACE,values)
    comm.Allreduce(MPI.IN_PLACE,peak,op=MPI.MAX)
    if not comm.rank:
        print(len(materials),margin,peak,values[:,0,2].max(),flush=True)
    return values,peak


def reference(m,sign=1):
    # Eliminate H from the Yee equations for an independent scalar recurrence.
    dx = np.pad(np.diff(axes[0])[::sign][m-2+int(sign<0):],(0,nt),mode='edge')
    e = np.zeros((nt+1,len(dx)))
    t = np.arange(1,nt+1)*dt
    u = np.pi*t/pulse.duration
    a = pulse.omega*(t-pulse.duration/2)
    e[1:,0] = np.where(t<=pulse.duration,pulse.amplitude*(np.sin(u)**2*np.cos(a)+
        np.pi/(pulse.duration*pulse.omega)*np.sin(2*u)*np.sin(a)),0.)
    cd = dt*137.035999084
    for j in range(1,nt):
        slope = np.diff(e[j])/dx[:-1]
        e[j+1,1:-1] = 2*e[j,1:-1]-e[j-1,1:-1]+cd**2*np.diff(slope)/(.5*(dx[:-2]+dx[1:-1]))
    return e[1:], -cd*np.cumsum(np.diff(e[1:],axis=1)/dx[:-1],axis=0)


if __name__ == '__main__':
    if '--sheet' in sys.argv:
        profile = np.zeros((3,N,N,N))
        profile[2,:,:,11] = 1.
        model = FDTD(Geometry(grid), (), dt, 80, source=CurrentSource(profile,.001*np.sin(np.arange(80)*.1)),
                     pml_thickness=((10.,10.),)*3)
        with model.new_state(comm=comm,grid=(4,2,2)) as state:
            digest = hashlib.sha256()
            for _ in range(80):
                state.step()
                digest.update(state.local_fields_split.tobytes())
            records = comm.gather(digest.hexdigest())
            if not comm.rank:
                print(hashlib.sha256(''.join(records).encode()).hexdigest())
        sys.exit(0)
    empty = CurrentSource(np.zeros((3,N,N,N)),np.zeros(nt))
    ids = np.zeros((3,N,N,N), dtype=np.int64)
    ids[2,18,18,10] = 1
    invalid = FDTD(Geometry(grid), (Dielectric(2.25),), dt, nt, source=empty, material_ids=ids,
                   pml_thickness=((10.,10.),)*3)
    for m in (10,10+comm.rank%2):
        try:
            with invalid.new_state(comm=comm,grid=(4,2,2),tfsf=TFSF(pulse,0,margin=m)):
                raise AssertionError('invalid boundary or rank mismatch accepted')
        except InputError as exc:
            assert ('vacuum cells' in str(exc) or 'match on all ranks' in str(exc))
    vacuum = {}
    for m,sign in [(10,1),(13,1),(10,-1)]:
        e,h = reference(m,sign)
        v,peak = compute((),m,sign)
        if sign == 1:
            vacuum[m] = v
        ref = e[:,(18 if sign>0 else N-1-18)-m+2]
        field = v[:,0,2]
        carrier = np.exp(1j*pulse.omega*dt*np.arange(nt))
        amplitude = abs(abs(field).max()/abs(ref).max()-1)
        phase = abs(np.angle((field@carrier)/(ref@carrier)))
        if not comm.rank:
            print('peak ratio, amplitude error, phase error, uniformity bound',
                  abs(field).max()/pulse.amplitude,amplitude,phase,2*peak[0]/pulse.amplitude,flush=True)
        assert max(peak)/pulse.amplitude < 1e-10 and max(amplitude,phase) < 1e-10

    def align(fields, drive):
        return np.apply_along_axis(lambda y: np.convolve(y,drive[:,0,2])[:nt],0,fields[:,1:])

    for medium in (Dielectric(2.25),LorentzDrude(plasma_frequency=20.,strength=[1.],resonance=[25.],damping=[8.])):
        wide,_ = compute((medium,),10)
        narrow,_ = compute((medium,),13)
        ref = align(wide-vacuum[10],vacuum[13])
        observed = align(narrow,vacuum[10])
        for part in (slice(0,3),slice(3,6)):
            scale = np.max(abs(ref[:,:,part]))
            assert scale > 1e-10
            error = np.max(abs((ref-observed)[:,:,part]))/scale
            if not comm.rank:
                print(type(medium).__name__,part,'separation',error,flush=True)
            assert error < 1e-8

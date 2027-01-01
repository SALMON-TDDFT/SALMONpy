"""Immutable isolated FDTD inputs and batch execution of an existing SALMON binary.

No FDTD equations are reimplemented here. All physical inputs are atomic units.
"""
from .runtime import _hash
from .errors import InputError, InputTypeError, RuntimeFailure
from dataclasses import dataclass, asdict, field
from pathlib import Path
from collections.abc import Sequence
import hashlib
import json
import os
import re
import subprocess
import numpy as np
from .ld import LorentzDrude, LDModelConfig, LDTensorModelConfig, _array, _positive, _reject_cp
from .critical_point import CPModelConfig, CPTerm, CriticalPoint
from .geometry import Geometry, vector
from .analysis import read_table
from .fields import AcosPulse
from .subpixel import SubpixelSmoothing, _material_data, _profile_asset, _is_ld_material


def chi2_axis_current(old_field, new_field, *, d_pm_per_v, dt, axis):
    """Prepare a collinear quadratic Yee current for one optical interval.

    Fields are samples at n and n+1 on the same electric Yee component,
    shaped (nz, ny, nx) in atomic units. d is signed, in pm/V, and can be a
    scalar or an array of the same shape. Set d to zero outside the material.
    The result has shape (3, nz, ny, nx) for FDTDState.step(current=...).
    """
    import ctypes as c
    from ._material_handles import default_kernel_api

    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)) or axis not in (0, 1, 2):
        raise InputError('axis must be 0, 1 or 2 for x, y or z')
    dt = _positive(dt, 'dt')
    old = _array(old_field, 'old_field')
    if old.ndim != 3 or not old.size:
        raise InputError('old_field must have nonempty shape (nz, ny, nx)')
    new = _array(new_field, 'new_field', old.shape)
    coefficient = _array(d_pm_per_v, 'd_pm_per_v')
    if coefficient.ndim == 0:
        coefficient = np.full(old.shape, coefficient.item())
    elif coefficient.shape != old.shape:
        raise InputError('d_pm_per_v must be a scalar or have the field shape')
    current = np.zeros((3, *old.shape))
    api = default_kernel_api()
    fn = api.function('sp_grid_chi2_axis_current', [c.c_int64, c.c_double] + [c.c_void_p] * 4)
    if fn(old.size, dt, old.ctypes.data, new.ctypes.data, coefficient.ctypes.data,
          current[axis].ctypes.data):
        raise InputError('quadratic current is nonfinite')
    return current


def _reject_cp_materials(materials,where):
    """Reject critical-point materials on paths that only the coordinate-grid states implement."""
    for m in materials:_reject_cp(m,where)


def _local_cp_config(material):
    """CriticalPoint/CPModelConfig -> config, always revalidated with the full native passivity check.

    A CriticalPoint built with passivity_check=False is not trusted: the FDTD paths rerun the check."""
    if isinstance(material,CriticalPoint):material=material.config
    if isinstance(material,CPModelConfig):
        return CriticalPoint(material.terms,epsilon_infinity=material.epsilon_infinity,
                             valid_frequency_range=material.valid_frequency_range).config
    return material


def _require_passive_cp(materials):
    """Rerun the native passivity check on every CP material before a native session is created."""
    for material in materials:
        if isinstance(material,(CriticalPoint,CPModelConfig)):_local_cp_config(material)


def _integer(v,name):
    if isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<1:
        raise InputError(f'{name} must be a positive integer')
    return int(v)


def _number(v): return format(float(v),'.17g')
class _GridObservations(Sequence):
    """Immutable layer selection on a regular grid, in observation order."""
    __slots__ = ('grid', 'cells', 'selection')

    def __init__(self, grid, cells, selection):
        object.__setattr__(self, 'grid', grid)
        object.__setattr__(self, 'cells', cells)
        object.__setattr__(self, 'selection', selection)

    def __setattr__(self, name, value):
        raise AttributeError('immutable grid observations')

    def __delattr__(self, name):
        raise AttributeError('immutable grid observations')

    def __len__(self):
        return len(self.selection)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        cell = self.cells[self.selection[index]]
        # Match Grid.coordinates without constructing three arrays per lookup.
        return tuple((i - (n - 1) / 2) * d for i, n, d in
                     zip(cell, self.grid.counts, self.grid.spacing))

    def __eq__(self, other):
        if not isinstance(other, (tuple, _GridObservations)):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))

    def __hash__(self):
        return hash(tuple(self))

    def __reduce__(self):
        return type(self), (self.grid, self.cells, self.selection)

    def __deepcopy__(self, memo):
        # dataclasses.asdict exports the historical tuple for JSON records.
        return tuple(self)


def _observation_rows(points):
    # Reuse immutable axis values without retaining an unbounded map for
    # irregular inputs. Keep signed zeros separate for namelist fidelity.
    pool = {}
    def shared(value):
        if value == 0.0:
            return value
        if len(pool) < 4096:
            return pool.setdefault(value, value)
        return pool.get(value, value)
    for point in points:
        x, y, z = vector(point, 'observation')
        yield shared(x), shared(y), shared(z)


def _vector(v): return ', '.join(_number(x) for x in v)


@dataclass(frozen=True,slots=True)
class Boundaries:
    """Faces in x-,x+,y-,y+,z-,z+ order; periodic faces occur in opposite pairs.

    Coordinates remain centered, including mixed periodic/PML domains.
    Uniform-grid runs use8 cells. Coordinate-grid runs specify physical thickness in FDTD."""
    faces: tuple=('pml',)*6

    def __post_init__(self):
        faces=tuple(self.faces)
        if len(faces)!=6 or any(x not in ('pml','pec','periodic') for x in faces):
            raise InputError('six pml/pec/periodic faces required')
        for axis in range(3):
            if (faces[2*axis]=='periodic')!=(faces[2*axis+1]=='periodic'):
                raise InputError('periodic faces must be specified in opposite pairs')
        object.__setattr__(self,'faces',faces)


@dataclass(frozen=True,slots=True)
class Dielectric:
    epsilon: float=1.
    mu: float=1.
    conductivity: float=0.

    def __post_init__(self):
        for key in ('epsilon','mu','conductivity'):
            object.__setattr__(self,key,_positive(getattr(self,key),key,zero=(key=='conductivity')))
        # Restrict initial API to media no faster than vacuum; use vacuum CFL.
        if self.epsilon*self.mu<1: raise InputError('initial API requires epsilon*mu >= 1')


@dataclass(frozen=True,slots=True)
class Impulse:
    amplitude: float=1e-3
    polarization: tuple=(0.,0.,1.)

    def __post_init__(self):
        object.__setattr__(self,'amplitude',_positive(self.amplitude,'amplitude'))
        p=vector(self.polarization,'polarization')
        if not np.isclose(np.linalg.norm(p),1.,atol=1e-12,rtol=0):
            raise InputError('polarization must be a unit vector')
        object.__setattr__(self,'polarization',p)


@dataclass(frozen=True,slots=True)
class PlaneWave:
    """Acos2 pulse source on a plane normal to the positive propagation axis."""
    pulse: AcosPulse
    axis: int
    position: float

    def __post_init__(self):
        if not isinstance(self.pulse,AcosPulse): raise InputTypeError('pulse must be AcosPulse')
        if isinstance(self.axis,bool) or not isinstance(self.axis,(int,np.integer)) or self.axis not in (0,1,2): raise InputError('axis must be 0,1,2')
        object.__setattr__(self,'axis',int(self.axis))
        if self.pulse.polarization[self.axis]!=0: raise InputError('polarization must be transverse')
        if np.asarray(self.position).shape!=() or np.asarray(self.position).dtype.kind not in 'iuf' or not np.isfinite(self.position):
            raise InputError('position must be a finite real numeric scalar')
        object.__setattr__(self,'position',float(self.position))


@dataclass(frozen=True,slots=True)
class TFSF:
    """Axial uniform-grid batch. Margin counts cells from each outer PML face."""
    pulse: AcosPulse
    axis: int
    direction: int=1
    margin: int=10

    def __post_init__(self):
        wave=PlaneWave(self.pulse,self.axis,0.)
        object.__setattr__(self,'axis',wave.axis)
        if type(self.direction) is not int or self.direction not in (-1,1):
            raise InputError('TF/SF direction must be +1 or -1')
        if type(self.margin) is not int or self.margin<10:
            raise InputError('TF/SF requires eight PML and at least two scattered-field cells')
        if self.pulse.amplitude<=0 or self.pulse.start<0:
            raise InputError('TF/SF needs positive amplitude and nonnegative start')


@dataclass(frozen=True,slots=True)
class PlaneMonitor:
    """Complete transverse-periodic plane; nearest grid location is recorded."""
    axis: int
    position: float

    def __post_init__(self):
        if isinstance(self.axis,(bool,np.bool_)) or not isinstance(self.axis,(int,np.integer)) or self.axis not in (0,1,2):
            raise InputError('plane axis must be 0, 1 or 2')
        from .ld import _array
        if isinstance(self.position,(bool,np.bool_)):raise InputError('plane position must be a real scalar')
        position=_array(self.position,'plane position')
        if position.shape!=():raise InputError('plane position must be scalar')
        object.__setattr__(self,'axis',int(self.axis))
        object.__setattr__(self,'position',float(position))


@dataclass(frozen=True,slots=True)
class CurrentSource:
    """Prescribed current density at component-specific Yee E positions.

    profile has shape (3,nz,ny,nx); sample[n] multiplies J at step n+1/2.
    """
    profile: object
    samples: object

    def __post_init__(self):
        from .ld import _array
        for name in ('profile','samples'):
            a=_array(getattr(self,name),name)
            if name=='samples' and a.ndim!=1:raise InputError('current samples must be a vector')
            a.flags.writeable=False
            object.__setattr__(self,name,a)


    @classmethod
    def from_plane_wave(cls,grid,source,*,dt,steps):
        """Explicit two-sided sheet excitation; match the downstream vacuum wave.

        Uses Fortran pulse differentiation and conservative sheet placement.
        Not the separate executable's one-way injection algorithm: run a vacuum
        control and check propagation/spacing errors. No solver is advanced.
        """
        import ctypes as c
        from ._material_handles import default_kernel_api
        from .sbe import _integer
        from .geometry import Grid
        from .field_input import _real
        if not isinstance(grid,Grid) or grid.cell_faces is None or not isinstance(source,PlaneWave):
            raise InputError('coordinate grid and PlaneWave required')
        dt=float(_real(dt,(),'dt'));steps=_integer(steps,'steps',1,2**31-1)
        try:fn=default_kernel_api().library.sp_grid_plane_source
        except AttributeError as exc:
            raise RuntimeFailure('plane-source preparation requires a matching calculation library') from exc
        fn.argtypes=[c.c_int]*3+[c.c_void_p]*3+[c.c_int]+[c.c_double]*7+[c.c_int]+[c.c_void_p]*4
        fn.restype=c.c_int
        faces=[np.ascontiguousarray(a,dtype=np.float64) for a in grid.cell_faces]
        profile=np.empty((3,*grid.counts[::-1]));samples=np.empty(steps);stats=np.empty(3)
        pulse=source.pulse;pol=np.ascontiguousarray(pulse.polarization,dtype=np.float64)
        code=fn(*grid.counts,*(a.ctypes.data for a in faces),source.axis+1,source.position,
                pulse.amplitude,pulse.omega,pulse.duration,pulse.start,pulse.cep,dt,steps,
                pol.ctypes.data,profile.ctypes.data,samples.ctypes.data,stats.ctypes.data)
        if code==4:
            from .errors import NumericalError
            raise NumericalError('plane-source coefficients or pulse exceed float64 range')
        if code:raise InputError('invalid transverse plane source or source position')
        return cls(profile,samples)


_LEGACY_PROBE_ROWS = 200


@dataclass(frozen=True,slots=True)
class FDTD:
    geometry: Geometry
    materials: tuple
    dt: float
    steps: int
    boundaries: Boundaries=Boundaries()
    source: Impulse | PlaneWave | TFSF | CurrentSource=Impulse()
    observations: tuple | _GridObservations=((0.,0.,0.),)
    observation_stride: int=1
    name: str='fdtd'
    tensor_rtol: float=1e-10
    tensor_maxiter: int=200
    smoothing: SubpixelSmoothing | None=None
    planes: tuple=()
    material_ids: object=None
    pml_thickness: tuple | None=None
    pml_order: float=4.
    pml_reflection: float=1e-7

    def __post_init__(self):
        if not isinstance(self.geometry,Geometry): raise InputTypeError('geometry must be Geometry')
        if not isinstance(self.boundaries,Boundaries): raise InputTypeError('boundaries must be Boundaries')
        if self.geometry.grid.cell_faces is not None:
            self._validate_local()
            return
        _reject_cp_materials(self.materials,'the uniform-grid SALMON namelist path (FDTD.run, subpixel smoothing, embedded coupled stepping)')
        if isinstance(self.source,CurrentSource):raise InputError('CurrentSource requires Grid.from_local_plan')
        if self.material_ids is not None or self.pml_thickness is not None:raise InputError('explicit component IDs and physical PML thickness require a local grid')
        if not isinstance(self.source,(Impulse,PlaneWave,TFSF)): raise InputTypeError('expected Impulse, PlaneWave or TFSF')
        materials=tuple(m.config if isinstance(m,LorentzDrude) else m for m in self.materials)
        materials=tuple(m.component if isinstance(m,LDTensorModelConfig) and m.component is not None else m for m in materials)
        if len(materials)>200 or any(not isinstance(m,(Dielectric,LDModelConfig,LDTensorModelConfig)) for m in materials):
            raise InputError('up to200 Dielectric, LD or reciprocal tensor materials required')
        for m in materials:
            if isinstance(m,LDTensorModelConfig):
                if len(m.strength)>100:raise InputError('at most100 LD poles supported by SALMON')
        # Revalidate configs constructed directly rather than obtained from material.config.
        for m in materials:
            if isinstance(m,LDModelConfig):
                LorentzDrude(plasma_frequency=m.plasma_frequency,strength=m.strength,
                             resonance=m.resonance,damping=m.damping,epsilon_infinity=m.epsilon_infinity,valid_frequency_range=m.valid_frequency_range)
                if len(m.strength)>100: raise InputError('at most 100 LD poles supported by SALMON')
        materials=tuple(LorentzDrude(plasma_frequency=m.plasma_frequency,strength=m.strength,
                                    resonance=m.resonance,damping=m.damping,epsilon_infinity=m.epsilon_infinity,valid_frequency_range=m.valid_frequency_range).config
                        if isinstance(m,LDModelConfig) else m for m in materials)
        if isinstance(self.source,TFSF):
            faces=self.boundaries.faces
            if 'pec' in faces or faces[2*self.source.axis]!='pml':
                raise InputError('TF/SF requires axial PML and periodic or PML sides')
            if self.smoothing is not None or any(isinstance(m,LDTensorModelConfig) for m in materials):
                raise InputError('TF/SF supports unsmoothed isotropic dielectric and LD only')
            width=self.source.margin+2
            for d in range(3):
                if faces[2*d]=='periodic':continue
                axes=list(self.geometry.grid.coordinates)
                if len(axes[d])<2*self.source.margin+2:
                    raise InputError('TF/SF box must span at least two cells on PML axes')
                axes[d]=np.unique(np.r_[axes[d][:width],axes[d][-width:]])
                if self.geometry.shapes and self.geometry._material_grid(axes=axes,locations='occupied')[0]:
                    raise InputError('Keep all material inside TF/SF with two clear cells')
        object.__setattr__(self,'materials',materials)
        if self.smoothing is not None:
            if not isinstance(self.smoothing,SubpixelSmoothing):raise InputTypeError('smoothing must be SubpixelSmoothing or None')
            carrier=self.source.pulse.omega if isinstance(self.source,PlaneWave) else None
            import warnings
            try:
                if not any(_is_ld_material(material) for material in materials):
                    raise InputError('this mode is enabled only for explicitly specified LD materials')
                for material in materials:_material_data(material)
            except InputError as exc:
                warnings.warn('subpixel smoothing not applied; retaining original material coefficients: '+str(exc),RuntimeWarning,stacklevel=2)
            else:
                self.smoothing.resolve(carrier)
                if any(len(_material_data(material)[2]) for material in materials):
                    warnings.warn('dispersive subpixel coefficients match only reference_omega; inspect response away from that frequency',RuntimeWarning,stacklevel=2)
        for m in materials:
            band=m.valid_frequency_range if isinstance(m,(LDModelConfig,LDTensorModelConfig)) else None
            if band is not None:
                import warnings
                if isinstance(self.source,Impulse):
                    warnings.warn('broadband impulse extends beyond the calibrated LD band; extrapolation is unvalidated',RuntimeWarning,stacklevel=2)
                elif not band[0]<=self.source.pulse.omega<=band[1]:
                    warnings.warn('source carrier lies outside the calibrated LD band; extrapolation is unvalidated',RuntimeWarning,stacklevel=2)
                else:
                    warnings.warn('source carrier is in the calibrated LD band; finite-pulse spectral tails are not certified. Supply an E spectrum to check_excitation.',RuntimeWarning,stacklevel=2)

        if isinstance(self.source,Impulse) and any(isinstance(m,Dielectric) for m in materials):
            raise InputError('SALMON impulse excitation requires LD materials; use PlaneWave for dielectrics')
        if isinstance(self.source,Impulse) and any(((isinstance(m,LDModelConfig) and m.epsilon_infinity!=1.0) or isinstance(m,LDTensorModelConfig)) for m in materials):
            import warnings
            warnings.warn('Non-unit LD background: impulse remains a dispersive-pole current kick. Time evolution and raw data continue, but legacy normalized optical spectra are omitted; use PlaneWave for optical response.',RuntimeWarning,stacklevel=2)
        object.__setattr__(self,'tensor_rtol',_positive(self.tensor_rtol,'tensor_rtol'))
        object.__setattr__(self,'tensor_maxiter',_integer(self.tensor_maxiter,'tensor_maxiter'))
        if self.tensor_rtol>=1:raise InputError('tensor_rtol must be less than one')
        dt=_positive(self.dt,'dt');object.__setattr__(self,'dt',dt)
        for key in ('steps','observation_stride'):
            object.__setattr__(self,key,_integer(getattr(self,key),key))
        if self.observation_stride>self.steps: raise InputError('observation_stride exceeds steps')
        cfl=1/(137.035999084*np.sqrt(sum(1/d**2 for d in self.geometry.grid.spacing)))
        fastest=min([1.0]+[m.epsilon_infinity if isinstance(m,LDModelConfig) else (1/np.max(np.sum(np.abs(np.linalg.inv(m.epsilon_infinity)),axis=1)) if m.representation=='reciprocal_tensor' else min(m.epsilon_infinity[i][i] for i in range(3))) if isinstance(m,LDTensorModelConfig) else m.epsilon*m.mu for m in materials])
        cfl*=np.sqrt(fastest)
        if dt>=cfl: raise InputError(f'dt must be below whole-domain CFL limit {cfl:.17g} a.u.')
        if any(s.material>len(materials) for s in self.geometry.shapes):
            raise InputError('shape refers to an undefined material')
        contacts=self.geometry.boundary_contacts(self.boundaries.faces)
        if contacts: raise InputError(f'matter intersects vacuum PML on {contacts}; enlarge the grid')
        # The layer assembler already checked box bounds and selected IDs.
        # A replacement geometry must still validate the original positions.
        lazy = (isinstance(self.observations, _GridObservations)
                and self.observations.grid == self.geometry.grid)
        observations=self.observations if lazy else tuple(_observation_rows(self.observations))
        if not observations and not isinstance(self.source, PlaneWave):
            raise InputError('at least one observation point required')
        if len(observations) > np.iinfo(np.int32).max // 3:
            raise InputError('observation coordinates exceed the native communication count')
        coords=self.geometry.grid.coordinates
        if isinstance(self.source,PlaneWave):
            axis=self.source.axis;axis_coords=coords[axis]
            i=int(np.argmin(np.abs(axis_coords-self.source.position)))
            low=9 if self.boundaries.faces[2*axis]=='pml' else 1
            high=len(axis_coords)-10 if self.boundaries.faces[2*axis+1]=='pml' else len(axis_coords)-2
            if not axis_coords[low]<=self.source.position<=axis_coords[high]:
                raise InputError('source plane must lie inside the domain, clear of boundaries')
            source_axes=list(coords);source_axes[axis]=source_axes[axis][i-1:i+2]
            if self.geometry._material_grid(axes=source_axes,locations='occupied')[0]:
                raise InputError('source plane and adjacent grid planes must be vacuum')
        if lazy and not all(np.isfinite(a).all() for a in coords):
            raise InputError('observation grid must be finite')
        if not lazy and any(any(x<a[0] or x>a[-1] for x,a in zip(p,coords)) for p in observations):
            raise InputError('observation is outside the material grid')
        object.__setattr__(self,'observations',observations)
        planes=tuple(self.planes)
        for plane in planes:
            if not isinstance(plane,PlaneMonitor):raise InputTypeError('planes require PlaneMonitor values')
            if any(self.boundaries.faces[2*d:2*d+2]!=('periodic','periodic') for d in range(3) if d!=plane.axis):
                raise InputError('automatic plane colocation requires transverse periodic faces')
            axis_coords=self.geometry.grid.coordinates[plane.axis]
            if plane.position<axis_coords[0] or plane.position>axis_coords[-1]:
                raise InputError('plane position is outside the grid')
            index=int(np.argmin(np.abs(axis_coords-plane.position)))
            low=9 if self.boundaries.faces[2*plane.axis]=='pml' else 1
            high=len(axis_coords)-10 if self.boundaries.faces[2*plane.axis+1]=='pml' else len(axis_coords)-2
            if index<low or index>high:raise InputError('plane and its preceding neighbor must clear normal boundaries/PML')
        object.__setattr__(self,'planes',planes)
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,39}',self.name): raise InputError('invalid calculation name')

    def _validate_local(self):
        from .ld import _array
        if not isinstance(self.source,CurrentSource):
            raise InputError('local-grid FDTD currently requires CurrentSource; no implicit pulse conversion')
        if self.smoothing is not None or self.planes:
            _reject_cp_materials(self.materials,'subpixel smoothing and plane monitors')
            raise InputError('local-grid smoothing and plane monitors are not connected yet')
        if self.observation_stride!=1:
            raise InputError('coordinate-grid state currently records each update; observation_stride must be1')
        observations=tuple(vector(v,'observation') for v in self.observations)
        if len(observations)!=1:raise InputError('coordinate-grid state currently supports one probe')
        if any(p<v[0] or p>v[-1] for p,v in zip(observations[0],self.geometry.grid.cell_faces)):
            raise InputError('observation is outside the grid')
        object.__setattr__(self,'observations',observations)
        if self.geometry.shapes and self.material_ids is not None:
            raise InputError('choose shapes or explicit component material_ids')
        object.__setattr__(self,'dt',_positive(self.dt,'dt'))
        object.__setattr__(self,'steps',_integer(self.steps,'steps'))
        object.__setattr__(self,'observation_stride',_integer(self.observation_stride,'observation_stride'))
        object.__setattr__(self,'tensor_rtol',_positive(self.tensor_rtol,'tensor_rtol'))
        object.__setattr__(self,'tensor_maxiter',_integer(self.tensor_maxiter,'tensor_maxiter'))
        if self.tensor_rtol>=1:raise InputError('tensor_rtol must be below one')
        materials=tuple(_local_cp_config(m) for m in self.materials)
        materials=tuple(m.config if isinstance(m,LorentzDrude) else m for m in materials)
        if any(not isinstance(m,(LDModelConfig,LDTensorModelConfig,Dielectric,CPModelConfig)) for m in materials):
            raise InputError('local-grid materials require LD, reciprocal tensors, critical-point or Dielectric')
        if any(isinstance(m,Dielectric) and (m.mu!=1 or m.conductivity!=0) for m in materials):
            raise InputError('local-grid Dielectric currently requires mu=1 and conductivity=0')
        object.__setattr__(self,'materials',materials)
        shape=(3,*self.geometry.grid.counts[::-1])
        if self.source.profile.shape!=shape or self.source.samples.shape!=(self.steps,):
            raise InputError('current source requires profile (3,nz,ny,nx) and exactly steps samples')
        if self.material_ids is None:
            ids=self.geometry._material_grid(locations='yee')
        else:
            raw=np.asarray(self.material_ids)
            if raw.dtype.kind not in 'iu' or raw.shape!=shape:raise InputError('material_ids must have integer shape (3,nz,ny,nx)')
            ids=np.array(raw,dtype=np.int64,order='C',copy=True)
        if np.any(ids<0) or np.any(ids>len(materials)):raise InputError('undefined material ID')
        ids.flags.writeable=False;object.__setattr__(self,'material_ids',ids)
        thickness=np.zeros((3,2)) if self.pml_thickness is None else _array(self.pml_thickness,'pml_thickness',(3,2))
        if np.any(thickness<0):raise InputError('PML thickness cannot be negative')
        for d in range(3):
            for side in range(2):
                face=self.boundaries.faces[2*d+side]
                if face not in ('pml','periodic'):raise InputError('local-grid boundaries support vacuum PML or paired periodic faces')
                if (face=='pml')!=(thickness[d,side]>0):raise InputError('each PML face requires a positive physical thickness; periodic faces require zero')
            if (thickness[d,0]>0)!=(thickness[d,1]>0):raise InputError('local-grid PML currently requires both faces of an axis')
        object.__setattr__(self,'pml_thickness',tuple(tuple(v) for v in thickness))
        object.__setattr__(self,'pml_order',_positive(self.pml_order,'pml_order'))
        reflection=_positive(self.pml_reflection,'pml_reflection')
        if reflection>=1:raise InputError('pml_reflection must be below one')
        object.__setattr__(self,'pml_reflection',reflection)

    def new_state(self,*,comm=None,grid=None,tfsf=None):
        """Create an owned E/H state; an explicit caller communicator enables MPI."""
        if self.geometry.grid.cell_faces is None:
            raise InputError('uniform-grid embedded states use coupled.NativeEHField; this entry requires Grid.from_local_plan')
        if comm is not None:return MPIFDTDState(self,comm=comm,grid=grid,tfsf=tfsf)
        if tfsf is not None:raise InputError('coordinate TF/SF requires a caller-owned MPI communicator')
        if grid is not None:raise InputError("grid requires a caller-owned MPI communicator")
        return FDTDState(self)

    def prepare(self,directory):
        """Write local-grid inputs only; never initialize or advance a solver."""
        if self.geometry.grid.cell_faces is None:raise InputError('use the batch preparation workflow for uniform grids')
        from .preparation import prepare_fdtd
        directory=prepare_fdtd(self,directory)
        return {'status':'prepared','calculation_started':False,'input':str(directory/'fdtd.json')}

    @classmethod
    def from_input(cls,path):
        """Read a prepared coordinate-grid input without starting a calculation."""
        return PreparedFDTD.from_input(path)

    @classmethod
    def _from_coordinate_data(cls,data):
        from .geometry import Grid
        if data.get('schema')!='salmonpy.fdtd-coordinates/1':raise InputError('unsupported coordinate FDTD input')
        from .ld import TensorLorentzDrude
        models=[]
        for record in data['materials']:
            record=dict(record);kind=record.pop('kind')
            if kind not in ('isotropic','reciprocal_tensor','critical_point'):raise InputError('unsupported material representation')
            if kind=='critical_point':
                models.append(CriticalPoint([CPTerm(*term) for term in record['terms']],
                    epsilon_infinity=record['epsilon_infinity'],valid_frequency_range=record['valid_frequency_range']))
                continue
            models.append((LorentzDrude if kind=='isotropic' else TensorLorentzDrude)(**record))
        return cls(Geometry(Grid.from_local_plan({'schema':'salmonpy.local-grid-plan/1','coordinates':data['cell_faces']})),
                   models,data['dt'],data['steps'],boundaries=Boundaries(tuple(data['boundaries'])),
                   source=CurrentSource(data['source_profile'],data['source_samples']),material_ids=data['material_ids'],
                   pml_thickness=data['pml_thickness'],pml_order=data['pml_order'],pml_reflection=data['pml_reflection'],
                   tensor_rtol=data['tensor_rtol'],tensor_maxiter=data['tensor_maxiter'],
                   observations=tuple(tuple(v) for v in data['observations']))

    def _coordinate_materials(self):
        """Normalize public material variants once for serialization and ABI packing."""
        result=[]
        for material in self.materials:
            if isinstance(material,Dielectric):
                material=LDModelConfig(0.,(0.,),(0.,),(0.,),epsilon_infinity=material.epsilon)
            if isinstance(material,LDTensorModelConfig) and material.component is not None:
                material=material.component
            result.append(material)
        return result

    def _cp_materials_metadata(self):
        """Checkpoint record of the critical-point materials (1-based material IDs); [] without any."""
        return [dict(material=i,terms=[[t.a,t.b,t.resonance,t.damping] for t in m.terms],
                     epsilon_infinity=m.epsilon_infinity,valid_frequency_range=m.valid_frequency_range)
                for i,m in enumerate(self._coordinate_materials(),1) if isinstance(m,CPModelConfig)]

    def _coordinate_input(self,*,include_arrays=True):
        models=[dict(kind='critical_point',terms=[[t.a,t.b,t.resonance,t.damping] for t in m.terms],
                     epsilon_infinity=m.epsilon_infinity,valid_frequency_range=m.valid_frequency_range)
                if isinstance(m,CPModelConfig) else
                dict(kind='isotropic' if isinstance(m,LDModelConfig) else 'reciprocal_tensor',
                     **{key:getattr(m,key) for key in ('plasma_frequency','strength','resonance','damping','epsilon_infinity','valid_frequency_range')})
                for m in self._coordinate_materials()]
        return dict(schema='salmonpy.fdtd-coordinates/1',cell_faces=self.geometry.grid.cell_faces,materials=models,
                    dt=self.dt,steps=self.steps,boundaries=self.boundaries.faces,source_profile=self.source.profile.tolist() if include_arrays else None,
                    source_samples=self.source.samples.tolist() if include_arrays else None,
                    material_ids=self.material_ids.tolist() if include_arrays else None,pml_thickness=self.pml_thickness,
                    pml_order=self.pml_order,pml_reflection=self.pml_reflection,tensor_rtol=self.tensor_rtol,tensor_maxiter=self.tensor_maxiter,
                    observations=self.observations)

    def _coordinate_fingerprint(self):
        """Bounded-memory collective input identity; no full-grid JSON/list copy."""
        digest=hashlib.sha256(json.dumps(self._coordinate_input(include_arrays=False),sort_keys=True).encode())
        for values in (self.material_ids,self.source.profile,self.source.samples):
            digest.update(str((values.shape,values.dtype.str)).encode())
            digest.update(memoryview(values).cast('B'))
        return digest.hexdigest()

    def _read_tile(self,offset,core):
        indices=[(np.arange(n+2)+o-1)%g for o,n,g in zip(offset,core,self.geometry.grid.counts)]
        selected=np.ix_(np.arange(3),indices[2],indices[1],indices[0])
        return self.material_ids[selected],self.source.profile[selected]

    def _material_presence(self,nm):
        return np.asarray(np.bincount(self.material_ids.reshape(-1),minlength=nm+1)>0,dtype=np.int32)

    def _write_coordinate_input(self,path):
        from .preparation import _hash
        path=Path(path)
        arrays={}
        for name,values in zip(_COORDINATE_ARRAYS,(self.material_ids,self.source.profile)):
            np.save(path.parent/name,values,allow_pickle=False)
            digest,size=_hash(path.parent/name)
            arrays[name]={'sha256':digest,'size':size}
        parameters=self._coordinate_input(include_arrays=False)
        parameters['source_samples']=self.source.samples.tolist()
        data={'schema':'salmonpy.fdtd-coordinate-input/1','parameters':parameters,'arrays':arrays,
              'identity':self._coordinate_fingerprint(),
              'material_used':self._material_presence(max(1,len(self.materials))).tolist()}
        path.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')

    @property
    def config(self): return self

    @property
    def tensor_materials(self):
        """LD tensor records; isotropic one-component compression is exact.

        Dielectric compatibility records are retained. Native E/H consumes
        diagonal and reciprocal off-diagonal records without dropping entries.
        """
        return tuple(m.tensor_config if isinstance(m,LDModelConfig) else m for m in self.materials)

    @property
    def smoothing_reference(self):
        if self.smoothing is None or not any(_is_ld_material(m) for m in self.materials):return None
        try:
            for material in self.materials:_material_data(material)
        except InputError:return None
        return self.smoothing.resolve(self.source.pulse.omega if isinstance(self.source,PlaneWave) else None)

    def _plane_assets(self,assets):
        if self.planes:
            rows=['SALMONPY_NATIVE_PLANES_V1',str(len(self.planes))]
            for plane in self.planes:
                coords=self.geometry.grid.coordinates[plane.axis]
                index=int(np.argmin(np.abs(coords-plane.position)))
                rows.append(f'{plane.axis+1} {index}')
            assets['salmonpy-planes.dat']='\n'.join(rows)+'\n'
        return assets

    def input_assets(self):
        """Explicit native tensor records; no compilation or downloads."""
        if self.geometry.grid.cell_faces is not None:return {}
        reference=self.smoothing_reference
        if reference is not None:
            return self._plane_assets({'salmonpy-subpixel.dat':_profile_asset(self.materials,self.geometry,reference,self.tensor_rtol,self.tensor_maxiter)})
        assets={}
        for full in (False,True):
            entries=[(i,m) for i,m in enumerate(self.materials,1)
                     if isinstance(m,LDTensorModelConfig) and (m.representation=='reciprocal_tensor')==full]
            if not entries:continue
            rows=[('SALMONPY_LD_TENSOR 1' if full else 'SALMONPY_LD_DIAGONAL 1'),str(len(entries))]
            if full:rows.append(_number(self.tensor_rtol)+' '+str(self.tensor_maxiter))
            for index,m in entries:
                rows.append(f'{index} {len(m.strength)}')
                if full:
                    rows.append(_vector(v for row in m.epsilon_infinity for v in row))
                    rows.extend(_vector(v for row in pole for v in row) for pole in m.strength)
                else:
                    rows.append(_vector(m.epsilon_infinity[i][i] for i in range(3)))
                    rows.extend(_vector(pole[i][i] for i in range(3)) for pole in m.strength)
            assets['salmonpy-ld-tensor.dat' if full else 'salmonpy-ld-diagonal.dat']='\n'.join(rows)+'\n'
        return self._plane_assets(assets)

    def input_text(self):
        """Generate an inspectable namelist; tensor materials also need input_assets()."""
        if self.geometry.grid.cell_faces is not None:return json.dumps(self._coordinate_input(),indent=2)+"\n"
        return ''.join(_namelist_chunks(*self._namelist_parts()))

    def _namelist_parts(self):
        g=self.geometry.grid
        if isinstance(self.source,Impulse):
            emfield="&emfield\n ae_shape1 = 'impulse'\n e_impulse = "+_number(self.source.amplitude)+ '\n epdir_re1 = '+_vector(self.source.polarization)+'\n/'
        else:
            p=self.source.pulse
            # FDTD uses cos-carrier Ac; TDDFT/common AcosPulse uses -sin.
            emfield="&emfield\n ae_shape1 = 'Acos2'\n I_wcm2_1 = -1\n E_amplitude1 = "+_number(p.amplitude)+ '\n omega1 = '+_number(p.omega)+ '\n tw1 = '+_number(p.duration)+ '\n t1_start = '+_number(p.start)+ '\n phi_cep1 = '+_number(p.cep+0.25)+ '\n epdir_re1 = '+_vector(p.polarization)+'\n/'
        parts=["&calculation\n theory = 'maxwell'\n/",f"&control\n sysname = '{self.name}'\n/",
               "&units\n unit_system = 'au'\n/","&system\n yn_periodic = 'n'\n/",
               emfield,
               '&analysis\n nenergy = 100\n de = 0.001\n/']
        if len(self.observations) > _LEGACY_PROBE_ROWS:
            # No plane-energy spectrum is requested by this input generator.
            parts.append(f'&observation_storage\n probe_rows = {len(self.observations)}\n energy_slots = 1\n/')
        lines=['&maxwell',' al_em = '+_vector(g.size),
               ' dl_em = '+_vector(g.spacing),' dt_em = '+_number(self.dt),f' nt_em = {self.steps}',
               " yn_make_shape = 'y'"," yn_output_shape = 'y'",f' n_s = {len(self.geometry.shapes)}',
               f' media_num = {len(self.materials)}',f' obs_num_em = {len(self.observations)}',
               f' obs_samp_em = {self.observation_stride}']
        if len(self.observations) > _LEGACY_PROBE_ROWS:
            # Older readers reject this unknown key before seeing oversized indices.
            lines.insert(1, f' obs_storage_rows = {len(self.observations)}')
        if isinstance(self.source,PlaneWave):
            direction=[0,0,0];direction[self.source.axis]=1
            position=[0,0,0];position[self.source.axis]=self.source.position
            lines.extend([" wave_input = 'source'",' ek_dir1 = '+_vector(direction),
                          ' source_loc1 = '+_vector(position)])
        elif isinstance(self.source,TFSF):
            direction=[0,0,0];direction[self.source.axis]=self.source.direction
            lines.extend([" wave_input = 'tfsf'",' ek_dir1 = '+_vector(direction),
                          f' tfsf_margin = {self.source.margin}'])
        for i,face in enumerate(self.boundaries.faces):
            lines.append(f" boundary_em({i//2+1},{i%2+1}) = '{'abc' if face=='pml' else face}'")
        for i,s in enumerate(self.geometry.shapes,1):
            kind='rectangular-cylinder' if s.kind=='box' else 'ellipsoid'
            lines.extend([f" typ_s({i}) = '{kind}'",f' id_s({i}) = {s.material}',
                          f' inf_s({i},1:3) = '+_vector(s.size),f' ori_s({i},:) = '+_vector(s.center)])
        for i,tensor in enumerate(self.tensor_materials,1):
            m=tensor.component if isinstance(tensor,LDTensorModelConfig) and tensor.component is not None else tensor
            if isinstance(m,Dielectric) and self.smoothing_reference is not None:
                m=LDModelConfig(0.,(0.,),(0.,),(0.,),epsilon_infinity=m.epsilon)
            if isinstance(m,Dielectric):
                lines.extend([f" media_type({i}) = 'vacuum'",f' epsilon_em({i}) = '+_number(m.epsilon),
                              f' mu_em({i}) = '+_number(m.mu),f' sigma_em({i}) = '+_number(m.conductivity)])
            else:
                n=len(m.strength)
                kind=('ld-tensor' if m.representation=='reciprocal_tensor' else 'ld-diagonal') if isinstance(m,LDTensorModelConfig) else 'lorentz-drude'
                if self.smoothing_reference is not None:kind='ld-subpixel'
                strength=[pole[0][0] for pole in m.strength] if isinstance(m,LDTensorModelConfig) else m.strength
                background=m.epsilon_infinity[0][0] if isinstance(m,LDTensorModelConfig) else m.epsilon_infinity
                lines.extend([f" media_type({i}) = '{kind}'",f' pole_num_ld({i}) = {n}',
                              f' omega_p_ld({i}) = '+_number(m.plasma_frequency),
                              f' f_ld({i},1:{n}) = '+_vector(strength),
                              f' omega_ld({i},1:{n}) = '+_vector(m.resonance),
                              f' gamma_ld({i},1:{n}) = '+_vector(m.damping)])
                if background!=1.0:
                    lines.append(f' epsilon_em({i}) = '+_number(background))
        prefix='\n\n'.join(parts+['\n'.join(lines)])+'\n'
        suffix='/\n'
        for name,text in self.input_assets().items():
            suffix+='! '+name+' SHA256='+hashlib.sha256(text.encode()).hexdigest()+'\n'
        return prefix,self.observations,suffix


def _namelist_chunks(prefix,observations,suffix):
    yield prefix
    for i,p in enumerate(observations,1):
        yield f' obs_loc_em({i},:) = '+_vector(p)+'\n'
    yield suffix


@dataclass(frozen=True,slots=True)
class FDTDResult:
    directory: Path
    observations: tuple
    planes: tuple=()

    def research_record_data(self, *, report_directory=None):
        """Index saved FDTD inputs/observations/plane streams without field updates.

        Verify recorded input hashes. Output-file hashes are captured when the
        research record is saved; no original output inventory is assumed.
        No R/T, flux, energy balance, derived plots or time shifts are computed.
        report_directory is accepted for the shared export contract but unused.
        """
        from .outputs import _member
        from .runtime import _hash
        from .config import _copy_json
        root = Path(self.directory).expanduser().resolve()
        record = _copy_json(json.loads((root / 'salmonpy-run.json').read_text(encoding='utf-8')))
        outcomes = {'complete': 'completed', 'failed': 'failed', 'cancelled': 'interrupted'}
        if record.get('status') not in outcomes:
            raise InputError('unsupported FDTD run status')
        artifacts = {'fdtd_run_manifest': root / 'salmonpy-run.json', 'fdtd_input': root / 'inputfile'}
        inputs = {'inputfile': record.get('input_sha256'), **record.get('input_asset_sha256', {})}
        for name, digest in inputs.items():
            path = _member(root, name)
            if path.is_symlink() or not path.is_file() or _hash(path) != digest:
                raise InputError('FDTD input checksum mismatch: ' + name)
            artifacts['file:' + name] = path
        if (root / 'stdout.log').is_file():
            artifacts['fdtd_log'] = root / 'stdout.log'
        observations = []
        for index in range(1, len(record['config'].get('observations', [])) + 1):
            name = f'obs{index}_at_point_rt.data'
            path = root / name
            if not path.is_file():
                if record['status'] == 'complete':
                    raise InputError('missing completed FDTD observation: ' + name)
                observations.append({'artifact': None, 'status': 'unavailable'})
                continue
            artifacts['file:' + name] = path
            try:
                table = read_table(path)
            except Exception as exc:
                if record['status'] == 'complete':
                    raise
                observations.append({'artifact': 'file:' + name, 'status': 'unreadable', 'error': str(exc)})
                continue
            observations.append({'artifact': 'file:' + name, 'columns': list(table.columns),
                                 'units': list(table.units), 'samples': len(table.values)})
        streams = []
        for pattern in ('*.data', '*.cube', 'salmonpy_plane_*_rank_*.bin'):
            for path in sorted(root.glob(pattern)):
                if path.is_symlink() or not path.is_file():
                    raise InputError('expected regular FDTD evidence file')
                artifacts['file:' + path.name] = path
                if pattern.endswith('.bin'):
                    streams.append('file:' + path.name)
        cost = dict(record.get('cost', {}))
        cost.setdefault('elapsed_seconds', None)
        cost.setdefault('peak_rss_bytes', None)
        return {
            'conditions': record,
            'results': {'observations': observations, 'plane_streams': streams,
                        'plane_observations_status': record.get('plane_observations_status', 'not-recorded')},
            'convergence': {'status': 'not-assessed', 'energy_balance': {'status': 'not-assessed'}},
            'cost': cost,
            'artifacts': artifacts,
            'outcome': outcomes[record['status']],
        }

    def reflection_transmission(self,reference,*,front=0,back=1,window='none',drive_rtol=1e-8):
        """Use matched native planes; subtract reference E/H before flux ratios."""
        from .analysis import reflection_transmission
        if not isinstance(reference,FDTDResult):raise InputTypeError('matched vacuum FDTDResult required')
        try:incoming=self.planes[front];outgoing=self.planes[back];ref=reference.planes[front]
        except IndexError as exc:raise InputError('complete front/back native plane data required') from exc
        for plane in (outgoing,ref):
            if (plane.axis!=incoming.axis or not np.array_equal(plane.time,incoming.time)
                    or not np.array_equal(plane.area_weights,incoming.area_weights)
                    or any(not np.array_equal(a,b) for a,b in zip(plane.coordinates,incoming.coordinates))):
                raise InputError('plane geometry/sampling/clocks differ')
        if ref.position!=incoming.position:raise InputError('reference front plane differs')
        if outgoing.position==incoming.position:raise InputError('front and back planes must be distinct')
        normal=[0.,0.,0.];normal[incoming.axis]=1. if outgoing.position>incoming.position else -1.
        return reflection_transmission(incoming.time,ref.E,ref.H,incoming.E-ref.E,incoming.H-ref.H,
            outgoing.E,outgoing.H,normal=normal,units='atomic_gaussian',window=window,drive_rtol=drive_rtol,
            area_weights=incoming.area_weights)

    def energy_balance(self,reference,absorbed,volumes,*,material_ids,field_energy_change,
                       other_outgoing_energy=0.,front=0,back=1,window='none',drive_rtol=1e-8,rtol=.01,atol=0.):
        """Connect collected/collocated planes to a budget; storage/work stay explicit."""
        ports=self.reflection_transmission(reference,front=front,back=back,window=window,drive_rtol=drive_rtol)
        return energy_balance(absorbed,volumes,ports,material_ids=material_ids,
            transverse_area=ports.config['surface_area'],field_energy_change=field_energy_change,
            other_outgoing_energy=other_outgoing_energy,units='atomic_gaussian',rtol=rtol,atol=atol)


@dataclass(frozen=True,slots=True)
class FDTDMPI:
    """Spatial decomposition of native FDTD; LD states stay on owning grid ranks."""
    grid: tuple
    launcher: tuple=('mpiexec',)
    rank_arguments: tuple=('-n','{ranks}')

    def __post_init__(self):
        grid=tuple(self.grid)
        if len(grid)!=3: raise InputError('three MPI grid dimensions required')
        object.__setattr__(self,'grid',tuple(_integer(v,'MPI grid') for v in grid))
        launcher=tuple(self.launcher)
        if isinstance(self.launcher,str) or not launcher or any(not isinstance(x,str) or not x or '\x00' in x for x in launcher):
            raise InputError('launcher must be a nonempty argument tuple')
        object.__setattr__(self,'launcher',launcher)
        arguments=tuple(self.rank_arguments)
        if isinstance(self.rank_arguments,str) or any(not isinstance(x,str) or not x or '\x00' in x for x in arguments):
            raise InputError('rank_arguments must be an argument sequence (empty is allowed)')
        object.__setattr__(self,'rank_arguments',arguments)
        if self.ranks>2**31-1: raise InputError('too many MPI ranks')

    @property
    def ranks(self):
        import math
        return math.prod(self.grid)

    def command(self,executable):
        """Return argv only; never launch, interpret a shell or inspect a binary."""
        path=os.fspath(executable)
        if not isinstance(path,str) or not path or '\x00' in path:
            raise InputError('executable must be a nonempty text path')
        arguments=tuple(token.replace('{ranks}',str(self.ranks)) for token in self.rank_arguments)
        return (*self.launcher,*arguments,path)

    def input_text(self,calculation):
        return ''.join(_namelist_chunks(*self._namelist_parts(calculation)))

    def _namelist_parts(self,calculation):
        _reject_cp_materials(calculation.materials,'the MPI SALMON namelist path')
        if calculation.geometry.grid.cell_faces is not None:
            raise InputError('coordinate-grid FDTD does not use an MPI namelist; '
                             'use FDTD.new_state(comm=..., grid=...) for caller-owned MPI')
        if any(n//p<2 for n,p in zip(calculation.geometry.grid.counts,self.grid)):
            raise InputError('each rank needs at least two grid cells per direction')
        prefix,observations,suffix=calculation._namelist_parts()
        return prefix,observations,suffix+'\n&parallel\n nproc_k = 1\n nproc_ob = 1\n nproc_rgrid = '+', '.join(map(str,self.grid))+'\n/\n'


def _worker_environment(threads, environment=None, *, local_ranks=1, capture=None):
    """Keep solver OpenMP within its budget and avoid nested library threads."""
    from .local_mpi import check, worker_environment
    report = check(local_ranks, threads, 1, budget=os.environ.get('SALMONPY_CPU_BUDGET'))
    if capture is not None:
        capture.update(report)
    return worker_environment(report, environment)


def _run_fdtd_mpi(command,inp,*,cwd,log,env,timeout):
    import signal
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,
                          text=True,cwd=cwd,env=env,start_new_session=True) as process:
        try: process.communicate(inp,timeout=timeout)
        except BaseException:
            try: os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try: os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                process.wait()
            raise
        return process.returncode


@dataclass(frozen=True,slots=True)
class SalmonExecutable:
    """An externally built/validated SALMON executable identified by SHA256.

    If a runtime bundle is available, use load_runtime or from_runtime to verify all files.
    A hash identifies the binary; it does not replace source/object build audits.
    """
    path: Path
    sha256: str
    mpi_enabled: bool=False
    _nlcc_force_xc: tuple = field(default=(), init=False, repr=False, compare=False)
    _runtime_identity: tuple = field(default=(), init=False, repr=False, compare=False)
    _runtime_validation_stats: tuple = field(default=(), init=False, repr=False, compare=False)

    @property
    def runtime_validation_report(self):
        """Local I/O verification report; no job token or scientific claims."""
        return dict(self._runtime_validation_stats)

    @property
    def nlcc_force_xc(self):
        """XC names with matching completed NLCC implementation validation."""
        return self._nlcc_force_xc

    def __post_init__(self):
        object.__setattr__(self,'path',Path(self.path).expanduser().resolve())
        if type(self.mpi_enabled) is not bool: raise InputTypeError('mpi_enabled must be boolean')
        if not re.fullmatch(r'[0-9a-f]{64}',self.sha256): raise InputError('expected lowercase SHA256')

    def check_xc(self, xc):
        """Read-only compiled Libxc check; never execute the selected program.

        The enabled/disabled strings are mutually exclusive branches of the
        solver's compiled print_xc_info routine, not names of linked libraries.
        Unknown/ambiguous builds cannot establish Libxc support. This does not
        check functional IDs, architecture, MPI, convergence or memory capacity.
        """
        if not isinstance(xc, str) or not xc.strip():
            raise InputError('explicit XC name required')
        xc = xc.strip().lower()
        payload = self.path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.sha256:
            raise InputError('executable checksum mismatch (SHA256) for the selected binary')
        enabled = b'Libxc: [enabled]' in payload
        disabled = b'Libxc: [disabled]' in payload
        compiled = enabled if enabled != disabled else None
        required = xc.startswith('libxc') or xc in ('b3lyp', 'b3lyp3', 'b3lyp5')
        if required and compiled is not True:
            status = 'disabled' if compiled is False else 'unknown or ambiguous'
            raise InputError('XC '+xc+' requires a Libxc-enabled executable; compiled Libxc support is '+status)
        return {
            'xc': xc,
            'libxc_required': required,
            'libxc_enabled': compiled,
            'executable_sha256': self.sha256,
            'solver_started': False,
        }

    def check_input(self, text, *, run_directory=None, input_directory=None):
        """Audit XC and GS restart compatibility in the solver working directory.

        The legacy input_directory keyword is an alias for run_directory.
        Without a directory this performs text-only checks.
        """
        if input_directory is not None:
            if run_directory is not None:
                raise InputError('specify only run_directory for restart auditing')
            run_directory = input_directory
        from .bands import _input_groups, _scalar
        groups = _input_groups(text)
        if 'calculation' not in groups:
            raise InputError('SALMON namelist input with a calculation group required')
        xc = _scalar(groups.get('functional', ''), 'xc', 'pz')
        periodic = _scalar(groups.get('system', ''), 'yn_periodic', 'n')[:1]
        if xc.lower() == 'tbmbj' and periodic != 'y':
            raise InputError('TB-mBJ is prohibited for isolated atoms and molecules')
        scf = groups.get('scf', '')
        control = groups.get('control', '')
        system = groups.get('system', '')
        direct_cg = _scalar(scf, 'method_min', 'cg') == 'directcg'
        # The native namelist stores these flags in CHARACTER(1).
        restart = _scalar(control, 'yn_restart', 'n')[:1] == 'y'
        if direct_cg:
            if 'y' in _scalar(system, 'yn_symmetry', 'n'):
                raise InputError('directcg requires a ground state without symmetry')
            if restart:
                raise InputError('directcg requires a fresh GS')
        theory = _scalar(groups['calculation'], 'theory')
        if run_directory is not None and restart and theory in ('dft', 'dft_md', 'dft_band'):
            from ._hse_geometry import _numeric, _string
            from .dft import _audit_orbital_seed, _uses_real_gs_orbitals

            restart_mode = _string(control, 'read_gs_restart_data', 'all').rstrip(' ')
            restart_path = _string(control, 'directory_read_data', 'restart/').rstrip(' ')
            if not restart_path.endswith('/'):
                restart_path += '/'
            self_checkpoint = (_scalar(control, 'yn_self_checkpoint', 'n')[:1] == 'y'
                               and restart_mode not in ('rho', 'rho_inout:single', 'all:single'))
            native_directory = restart_path + ('rank_000000/' if self_checkpoint else '')
            # Check the byte count before pathlib collapses redundant path components.
            if restart_mode == 'rho':
                suffix, capacity = 'rho.bin', 100
            elif restart_mode.startswith(('all', 'rho_inout')):
                suffix, capacity = 'rho_inout.bin', 100
            elif not self_checkpoint and _scalar(control, 'method_wf_distributor', 'single') == 'slice':
                suffix, capacity = 'k_000001_ob_000001/wfn_ob_000001.dat', 256
            else:
                suffix, capacity = 'occupation.bin', 256
            if len(os.fsencode(native_directory + suffix)) > capacity:
                raise InputError(f'directory_read_data is too long for the {capacity}-byte restart path for {suffix}')
            # read_bin excludes only density-only GS restart modes from wavefunction I/O.
            if restart_mode != 'rho' and not restart_mode.startswith('rho_inout'):
                kgrid = groups.get('kgrid', '')
                gamma_mesh = (_string(kgrid, 'file_kw', 'none').rstrip() == 'none'
                              and all(_numeric(kgrid, 'num_kgrid', 3, integer=True, default=1) == 1))
                orthogonal = all(
                    value == 0
                    for row in range(3)
                    for col, value in enumerate(_numeric(system, f'al_vec{row + 1}', 3))
                    if row != col
                )
                destination_real = _uses_real_gs_orbitals(
                    periodic=periodic == 'y',
                    orthogonal=orthogonal,
                    gamma_mesh=gamma_mesh,
                    spin_orbit=_scalar(system, 'yn_spinorbit', 'n')[:1] == 'y',
                    xc=xc.lower(),
                )
                checkpoint = Path(run_directory)/native_directory
                _audit_orbital_seed(checkpoint/'info.bin', destination_real=destination_real,
                                    self_checkpoint=self_checkpoint)
        return self.check_xc(xc)

    @classmethod
    def from_runtime(cls,directory,*,required=(),host=None,validation=None):
        """Delegate bundle integrity/capability checks to runtime.load_runtime."""
        from .runtime import load_runtime
        return load_runtime(directory,required=required,host=host,validation=validation)

    @classmethod
    def from_mpi_build(cls,build_record):
        """Load a trusted explicit runtime build record; reject serial builds."""
        record_path=Path(build_record).expanduser().resolve()
        record=json.loads(record_path.read_text(encoding='utf-8'))
        executable=Path(record.get('executable','')).resolve()
        if record.get('status')!='built-and-audited' or executable!=record_path.parent/'build/salmon':
            raise InputError('expected an audited runtime build.json')
        if record.get('build_configuration',{}).get('mpi_enabled') is not True:
            raise InputError('runtime was not built with MPI or lacks completed MPI capability record; rebuild explicitly')
        if _hash(executable)!=record.get('sha256'):
            raise InputError('MPI runtime differs from audited build')
        return cls(executable,record['sha256'],mpi_enabled=True)

    def run(self,calculation,directory,*,timeout=300.,threads=1,mpi=None):
        if isinstance(calculation,FDTD):_reject_cp_materials(calculation.materials,'FDTD.run (SALMON namelist path)')
        if calculation.geometry.grid.cell_faces is not None:
            raise InputError("coordinate-grid inputs run through calculation.new_state(), not the uniform-grid executable")
        if not isinstance(calculation,FDTD): raise InputTypeError('calculation must be FDTD')
        timeout=_positive(timeout,'timeout');threads=_integer(threads,'threads')
        executable_bytes=self.path.read_bytes()
        if hashlib.sha256(executable_bytes).hexdigest()!=self.sha256:
            raise InputError('executable SHA256 does not match the validated binary')
        assets=calculation.input_assets()
        plane_supported=b'SALMONPY_NATIVE_PLANES_V1' in executable_bytes
        if calculation.planes and not plane_supported:
            import warnings
            warnings.warn('Runtime lacks native plane collection; FDTD calculation continues, plane diagnostics unavailable. '
                          'Explicitly obtain/build a matching runtime for plane diagnostics.',UserWarning,stacklevel=2)
        if 'salmonpy-ld-diagonal.dat' in assets and b'SALMONPY_FDTD_LD_DIAGONAL_V1' not in executable_bytes:
            raise InputError('runtime lacks diagonal tensor LD support; explicitly build or obtain a matching runtime')
        if 'salmonpy-ld-tensor.dat' in assets and b'SALMONPY_FDTD_LD_TENSOR_V1' not in executable_bytes:
            raise InputError('native runtime lacks off-diagonal tensor FDTD capability; explicitly rebuild it')
        if 'salmonpy-subpixel.dat' in assets and b'SALMONPY_SUBPIXEL_REFERENCE_V2' not in executable_bytes:
            raise InputError('native runtime lacks reference-frequency subpixel module; explicitly rebuild it')
        if mpi is not None:
            if not isinstance(mpi,FDTDMPI): raise InputTypeError('mpi must be FDTDMPI')
            if not self.mpi_enabled: raise InputError('MPI requires an audited MPI-enabled executable; use from_mpi_build')
            if os.name!='posix': raise InputError('MPI launcher currently supports macOS/Linux')
        if self.mpi_enabled:
            from .local_mpi import inside_mpi
            if inside_mpi():
                raise InputError('launch FDTD MPI from a fresh serial Python process, not inside an MPI rank or initialized MPI')
        inp=calculation.input_text() if mpi is None else mpi.input_text(calculation)
        # Explicit site launchers may span hosts. Standard local launchers
        # must pass the whole rank budget before creating any run files.
        local = mpi is not None and Path(mpi.launcher[0]).name in ('mpiexec', 'mpirun')
        if mpi is not None:
            from .local_mpi import scheduled_multinode
            if scheduled_multinode(os.environ):
                local = False
        cpu = {}
        env = _worker_environment(threads, local_ranks=mpi.ranks if local else 1, capture=cpu)
        command=[str(self.path)] if mpi is None else list(mpi.command(self.path))
        directory=Path(directory).expanduser().resolve()
        try:directory.mkdir(parents=True,exist_ok=False)
        except FileExistsError as exc:
            raise FileExistsError(exc.errno,'Output directory already exists. Choose a new directory.',str(directory)) from exc
        (directory/'inputfile').write_text(inp, encoding='utf-8')
        for name,text in assets.items():(directory/name).write_bytes(text.encode('utf-8'))
        record=dict(config=asdict(calculation),units='atomic_gaussian',executable=str(self.path),
                    executable_sha256=self.sha256,input_sha256=hashlib.sha256(inp.encode()).hexdigest(),
                    threads=threads,timeout=timeout,status='started',command=command,
                    mpi=None if mpi is None else asdict(mpi),mpi_ranks=1 if mpi is None else mpi.ranks,
                    ld_tensor_materials=[None if not isinstance(t,LDTensorModelConfig) else dict(representation=t.representation,independent_components=t.independent_components,axes=t.axes,parameters=asdict(t)) for t in calculation.tensor_materials],
                    input_asset_sha256={name:hashlib.sha256(text.encode()).hexdigest() for name,text in assets.items()})
        from .run_record import _save
        _save(directory, 'fdtd', dict(config=record['config'], namelist=inp, units=record['units']),
              self, cpu, ranks=record['mpi_ranks'], layout=None if mpi is None else mpi.grid,
              assets=record['input_asset_sha256'])
        manifest=directory/'salmonpy-run.json'
        manifest.write_text(json.dumps(record,indent=2), encoding='utf-8')
        try:
            with (directory/'stdout.log').open('w', encoding='utf-8') as log:
                if mpi is None:
                    completed=subprocess.run(command,input=inp,text=True,cwd=directory,stdout=log,
                                             stderr=subprocess.STDOUT,timeout=timeout,env=env,check=False)
                    returncode=completed.returncode
                else:
                    returncode=_run_fdtd_mpi(command,inp,cwd=directory,log=log,env=env,timeout=timeout)
            output=(directory/'stdout.log').read_text(encoding='utf-8')
            if returncode or 'FDTD end' not in output or 'end SALMON' not in output:
                raise RuntimeFailure(f'SALMON did not finish; see {directory / "stdout.log"}')
            if len(calculation.materials)>1 and 'SALMONPY_FDTD_INTERFACE_V2' not in output:
                raise RuntimeFailure('multiple materials require the material-ID-independent v2 runtime; rebuild or obtain a new bundle')
            record['interface_assignment']='geometric-staircase-v2' if 'SALMONPY_FDTD_INTERFACE_V2' in output else 'legacy-single-material'
            tables=tuple(read_table(directory/f'obs{i}_at_point_rt.data')
                         for i in range(1,len(calculation.observations)+1))
            expected=calculation.steps//calculation.observation_stride
            if any(len(t.values)!=expected for t in tables): raise RuntimeFailure('incomplete observation output')
            record['status']='complete'
            planes=()
            if calculation.planes and not plane_supported:
                record['plane_observations_status']='unavailable'
                record['plane_observations_error']='runtime lacks native plane collection'
            if calculation.planes and plane_supported:
                try:
                    planes=read_native_planes(directory,calculation,ranks=1 if mpi is None else mpi.ranks)
                    record['plane_observations_status']='complete'
                except Exception as exc:
                    import warnings
                    record['plane_observations_status']='unavailable'
                    record['plane_observations_error']=str(exc)
                    warnings.warn('FDTD completed; plane diagnostics unavailable: '+str(exc),UserWarning,stacklevel=2)
            return FDTDResult(directory,tables,planes)
        except BaseException as exc:
            record['status']='failed' if isinstance(exc,Exception) else 'cancelled'
            record['error']=str(exc) or type(exc).__name__
            raise
        finally:
            manifest.write_text(json.dumps(record,indent=2), encoding='utf-8')


@dataclass(frozen=True, slots=True)
class EnergyBalance:
    material_ids: tuple
    absorbed_energy_density: np.ndarray
    incident_energy: float
    reflected_energy: float
    transmitted_energy: float
    material_work: float
    field_energy_change: float
    other_outgoing_energy: float
    residual: float
    relative_residual: float
    within_tolerance: bool
    spectrum: object
    config: object


def energy_balance(absorbed, volumes, ports, *, material_ids, transverse_area,
                   field_energy_change, other_outgoing_energy=0., units,
                   rtol=.01, atol=0.):
    """FDTD/multiscale energy budget, all energies Hartree, volumes bohr**3.

    absorbed is absorbed_energy_density() output, point order matches material_ids
    and volumes (one representative volume per macro point). Repeated material IDs
    are valid; each entry is an independent macro point. No MPI or solver calls.
    Work includes dispersive/electronic storage. field_energy_change must include
    instantaneous background field storage, NOT that work again. Supply lateral
    flux/PML losses not represented by the ports via other_outgoing_energy.
    A nonconserved runnable calculation warns; it is never stopped or altered.
    """
    import ctypes as c
    import warnings
    from types import MappingProxyType
    from .analysis import PortSpectrum
    from ._material_handles import kernel_function
    from .fields import _readonly
    from .ld import _array
    if units != 'atomic_gaussian' or not isinstance(ports,PortSpectrum):
        raise InputError('require atomic_gaussian units and reflection_transmission() output')
    if ports.config.get('units') != units: raise InputError('port units differ')
    w = np.ascontiguousarray(_array(absorbed,'absorbed'),dtype=np.float64)
    v = np.ascontiguousarray(_array(volumes,'volumes'),dtype=np.float64)
    if w.ndim != 1 or w.size < 1 or v.shape != w.shape:
        raise InputError('absorbed and volumes require one entry per macro point')
    if isinstance(material_ids,(str,bytes)): raise InputError('material_ids must be a sequence')
    ids = tuple(material_ids)
    if len(ids) != len(w) or any(not isinstance(i,str) or not i for i in ids):
        raise InputError('one nonempty material ID per macro point required')
    if len(w) > 2**31-1: raise InputError('observation dimensions exceed native ABI')
    area = _positive(transverse_area,'transverse_area')
    observed_area = ports.config.get('surface_area')
    if observed_area is not None and not np.isclose(area,observed_area,rtol=1e-12,atol=0.):
        raise InputError('transverse_area differs from the integrated port surface area')
    tolerance = _positive(rtol,'rtol',zero=True); absolute = _positive(atol,'atol',zero=True)
    # Scalar inputs are checked before ctypes sees them; numerical balance is native.
    delta = _array(field_energy_change,'field_energy_change')
    other = _array(other_outgoing_energy,'other_outgoing_energy')
    if delta.shape != () or other.shape != (): raise InputError('field/other energy must be scalar')
    terms = np.ascontiguousarray([ports.incident_fluence,ports.reflected_fluence,
                                 ports.transmitted_fluence,float(delta),float(other)],dtype=np.float64)
    stats = np.empty(6); accepted = c.c_int()
    fn = kernel_function('sp_energy_balance',[c.c_int]+[c.c_void_p]*3+[c.c_double]*3+[c.c_void_p]*2)
    if fn(len(w),w.ctypes.data,v.ctypes.data,terms.ctypes.data,area,tolerance,absolute,stats.ctypes.data,c.byref(accepted)):
        raise InputError('native energy budget requires positive incident energy/volumes and finite arithmetic')
    if not accepted.value:
        warnings.warn(f'FDTD energy imbalance {stats[4]:.6g} hartree ({stats[5]:.3%} of incident); '
                      'inspect time coverage, collocation, volume weights, ports and stored field energy',
                      UserWarning,stacklevel=2)
    config = MappingProxyType(dict(units=units,energy_unit='hartree',point_volume_unit='bohr^3',
                    transverse_area=area,rtol=tolerance,atol=absolute,
                    formula='incident-reflected-transmitted-material_work-field_change-other_outgoing',
                    diagnostic_only=True,scope='finite-time net material work; not irreversible heat or a convergence certificate'))
    return EnergyBalance(ids,_readonly(w),*map(float,stats[:3]),float(stats[3]),float(delta),float(other),
                         float(stats[4]),float(stats[5]),bool(accepted.value),ports,config)


@dataclass(frozen=True,slots=True)
class PlaneData:
    axis: int
    position: float
    time: np.ndarray
    coordinates: tuple
    E: np.ndarray
    H: np.ndarray
    area_weights: np.ndarray
    config: object

    def flux(self,normal=None):
        from .analysis import surface_flux
        if normal is None:
            normal=[0.,0.,0.];normal[self.axis]=1.
        return surface_flux(self.time,self.E,self.H,normal=normal,area_weights=self.area_weights,units='atomic_gaussian')


def read_native_planes(directory,calculation,*,ranks=1,start_step=0,stop_step=None):
    """Read owner-local stream tiles and collocate periodic Yee planes in Fortran.

    Fresh or explicit native batch restart segment. H is already at E time.
    start_step is the checkpoint step; resumed streams contain later stride samples.
    No solver launch, compilation or MPI call; incomplete observations are rejected.
    """
    if not isinstance(calculation,FDTD):raise InputTypeError('FDTD configuration required')
    ranks=_integer(ranks,'ranks');directory=Path(directory).expanduser().resolve()
    if isinstance(start_step,bool) or not isinstance(start_step,(int,np.integer)) or start_step<0:
        raise InputError('start_step must be a nonnegative integer')
    start_step=int(start_step)
    stop_step=calculation.steps if stop_step is None else _integer(stop_step,'stop_step')
    if stop_step>calculation.steps:raise InputError('plane stop_step exceeds configured final step')
    if start_step>=stop_step:raise InputError('plane segment must contain a later observation')
    first=0 if start_step==0 else (start_step//calculation.observation_stride+1)*calculation.observation_stride
    times=np.arange(first,stop_step+1,calculation.observation_stride,dtype=np.int64)
    if not len(times):raise InputError('plane segment has no observation samples')
    result=[]
    for number,monitor in enumerate(calculation.planes,1):
        tangent=tuple(d for d in range(3) if d!=monitor.axis)
        shape=tuple(calculation.geometry.grid.counts[d] for d in tangent)
        raw=np.empty((2,len(times),*shape,6),dtype=np.float64)
        covered=np.zeros((2,*shape),dtype=bool);seen=set();global_box=None
        files=sorted(directory.glob(f'salmonpy_plane_{number:04d}_rank_*.bin'))
        index=int(np.argmin(abs(calculation.geometry.grid.coordinates[monitor.axis]-monitor.position)))
        for path in files:
            with path.open('rb') as stream:
                if stream.read(32).rstrip(b' \0')!=b'SALMONPY_NATIVE_PLANES_V1':raise InputError('invalid plane stream magic')
                header=stream.read(84)
                if len(header)!=84:raise InputError('truncated plane header')
                endian='<' if int.from_bytes(header[:4],'little')==16909060 else '>'
                h=np.frombuffer(header,dtype=endian+'i4').astype(np.int64)
                dtbytes=stream.read(8)
                if len(dtbytes)!=8:raise InputError('truncated plane timestep')
                dt=float(np.frombuffer(dtbytes,dtype=endian+'f8')[0])
                if (h[0]!=16909060 or h[1]!=1 or h[2]!=monitor.axis+1 or h[20]!=start_step
                    or h[17]!=calculation.observation_stride or h[18]!=calculation.steps or dt!=calculation.dt):
                    raise InputError('plane stream version/configuration/initial clock differs')
                if global_box is None:global_box=tuple(h[5:11])
                if tuple(h[5:11])!=global_box:raise InputError('native global plane bounds differ')
                if tuple(h[8:11]-h[5:8]+1)!=calculation.geometry.grid.counts:
                    raise InputError('native plane grid differs')
                if h[3]!=h[5+monitor.axis]+index or h[4]!=h[3]-1:raise InputError('native plane location differs')
                rank=int(h[19])
                if rank in seen or rank<0 or rank>=ranks:raise InputError('invalid/duplicate native plane owner')
                seen.add(rank)
                lo=h[11:14];hi=h[14:17]
                if np.any(lo<h[5:8]) or np.any(hi>h[8:11]) or np.any(hi<lo):raise InputError('invalid plane tile bounds')
                spans=tuple(slice(int(lo[d]-h[5+d]),int(hi[d]-h[5+d]+1)) for d in tangent)
                sizes=tuple(int(hi[d]-lo[d]+1) for d in tangent)
                owns=[q for q,location in enumerate(h[3:5]) if lo[monitor.axis]<=location<=hi[monitor.axis]]
                if not owns:raise InputError('plane stream has no owned plane')
                for q in owns:
                    if np.any(covered[(q,*spans)]):raise InputError('overlapping native plane tiles')
                    covered[(q,*spans)]=True
                size=6*sizes[0]*sizes[1]*8
                for ti,step in enumerate(times):
                    tag=stream.read(4)
                    if len(tag)!=4 or int.from_bytes(tag,'little' if endian=='<' else 'big',signed=True)!=step:
                        raise InputError('incomplete or inconsistent plane sample clock')
                    for q in owns:
                        data=stream.read(size)
                        if len(data)!=size:raise InputError('truncated plane sample')
                        tile=np.frombuffer(data,dtype=endian+'f8').reshape(sizes[1],sizes[0],6).transpose(1,0,2)
                        raw[(q,ti,*spans,slice(None))]=tile
                if stream.read(1):raise InputError('unexpected trailing plane data')
        if not np.all(covered):raise InputError('native plane coverage is incomplete')
        result.append(_plane_data(calculation,monitor,raw,times,dict(
                raw_tiles=len(files),requested_position=monitor.position,source='native owner-local plane streams',
                start_step=start_step,stop_step=stop_step)))
    return tuple(result)


def join_plane_segments(*segments):
    """Join complete chronological batch observation segments, without replay.

    Each argument is one read_native_planes result. No interpolation, gap filling,
    duplicate removal, solver calls or mutation of caller arrays is performed.
    """
    from types import MappingProxyType
    from .fields import _readonly
    if not segments or not segments[0]:raise InputError('nonempty plane segments required')
    count=len(segments[0]);result=[]
    if any(len(part)!=count for part in segments):raise InputError('plane counts differ')
    for number in range(count):
        planes=[part[number] for part in segments];first=planes[0]
        keys=('dt','observation_stride','total_steps','requested_position','calculation_sha256')
        for before,after in zip(planes,planes[1:]):
            if (after.axis!=first.axis or after.position!=first.position
                or any(after.config.get(k)!=first.config.get(k) for k in keys)
                or len(after.coordinates)!=len(first.coordinates)
                or any(not np.array_equal(a,b) for a,b in zip(after.coordinates,first.coordinates))
                or not np.array_equal(after.area_weights,first.area_weights)):
                raise InputError('plane segment geometry or configuration differs')
            dt=first.config.get('dt');stride=first.config.get('observation_stride')
            if dt is None or stride is None:raise InputError('native plane segment clock metadata required')
            checkpoint=after.config.get('start_step')
            if checkpoint is None or not len(before.time) or not len(after.time):raise InputError('plane segment clock metadata required')
            previous_step=int(round(float(before.time[-1])/dt))
            if (checkpoint!=before.config.get('stop_step') or checkpoint<previous_step or checkpoint>=previous_step+stride
                or not np.isclose(after.time[0],(previous_step+stride)*dt,rtol=1e-12,atol=0.)):
                raise InputError('plane segments have a gap, overlap or inconsistent restart clock')
        metadata=dict(first.config);metadata['stop_step']=planes[-1].config['stop_step'];metadata['segments']=tuple(dict(p.config) for p in planes)
        result.append(PlaneData(first.axis,first.position,_readonly(np.concatenate([p.time for p in planes])),
            first.coordinates,_readonly(np.concatenate([p.E for p in planes])),
            _readonly(np.concatenate([p.H for p in planes])),first.area_weights,MappingProxyType(metadata)))
    return tuple(result)


def _plane_data(calculation,monitor,raw,steps,metadata):
    """Common Fortran colocation for decoded batch tiles and embedded snapshots."""
    import ctypes as c
    from types import MappingProxyType
    from ._material_handles import kernel_function
    from .fields import _readonly
    tangent=tuple(d for d in range(3) if d!=monitor.axis)
    shape=tuple(calculation.geometry.grid.counts[d] for d in tangent)
    raw=np.ascontiguousarray(raw,dtype=np.float64)
    if raw.shape!=(2,len(steps),*shape,6):raise InputError('invalid raw plane dimensions')
    E=np.empty((len(steps),*shape,3));H=np.empty_like(E)
    fn=kernel_function('sp_collocate_yee_plane_raw',[c.c_int]*4+[c.c_void_p]*3)
    if fn(len(steps),*shape,monitor.axis+1,raw.ctypes.data,E.ctypes.data,H.ctypes.data):
        raise InputError('native plane colocation rejected nonfinite fields or geometry')
    coordinates=tuple(_readonly(calculation.geometry.grid.coordinates[d]) for d in tangent)
    weights=np.full(shape,np.prod([calculation.geometry.grid.spacing[d] for d in tangent]),dtype=np.float64)
    index=int(np.argmin(abs(calculation.geometry.grid.coordinates[monitor.axis]-monitor.position)))
    config=dict(units='atomic_gaussian',native_H_time='already centered at E time',
        spatial_interpolation='native Yee: two E edges, four H faces; periodic transverse wrap',
        calculation_sha256=hashlib.sha256(calculation.input_text().encode()).hexdigest(),
        dt=calculation.dt,observation_stride=calculation.observation_stride,total_steps=calculation.steps,**metadata)
    return PlaneData(monitor.axis,float(calculation.geometry.grid.coordinates[monitor.axis][index]),
        _readonly(np.asarray(steps)*calculation.dt),coordinates,_readonly(E),_readonly(H),
        _readonly(weights),MappingProxyType(config))


def combine_plane_samples(*samples):
    """Assemble explicitly acquired embedded snapshots into a uniform time series.

    Array assembly only. Flux/spectra still use the native observation kernels.
    Samples must be chronological, same-profile one-frame observations. No
    interpolation, replay, duplicate removal or solver communication occurs.
    """
    from types import MappingProxyType
    from .fields import _readonly
    if not samples or not samples[0]:raise InputError('nonempty plane snapshots required')
    count=len(samples[0]);result=[]
    if any(len(part)!=count for part in samples):raise InputError('plane counts differ')
    for number in range(count):
        planes=[part[number] for part in samples];first=planes[0]
        keys=('dt','observation_stride','total_steps','calculation_sha256')
        for plane in planes:
            if (len(plane.time)!=1 or plane.axis!=first.axis or plane.position!=first.position
                or any(plane.config.get(k)!=first.config.get(k) for k in keys)
                or any(not np.array_equal(a,b) for a,b in zip(plane.coordinates,first.coordinates))
                or not np.array_equal(plane.area_weights,first.area_weights)):
                raise InputError('one-frame matching plane snapshots required')
        times=np.concatenate([p.time for p in planes])
        if len(times)>1:
            intervals=np.diff(times)
            if intervals[0]<=0 or not np.allclose(intervals,intervals[0],rtol=1e-12,atol=0.):
                raise InputError('plane sample times must increase uniformly; no gap filling')
        metadata=dict(first.config);metadata['source']='combined explicit embedded snapshots'
        result.append(PlaneData(first.axis,first.position,_readonly(times),first.coordinates,
            _readonly(np.concatenate([p.E for p in planes])),_readonly(np.concatenate([p.H for p in planes])),
            first.area_weights,MappingProxyType(metadata)))
    return tuple(result)


_COORDINATE_HISTORIES = {'history':10,'material_history':11,'source_history':5,'balance_history':7}


# Energy-balance columns (energy_balance_error; energy_balance_without_boundary_work in source_history)
# that are NaN when critical-point materials are present: their stored energy is not tracked.
_ENERGY_ERROR_COLUMNS={'material_history':4,'source_history':2,'balance_history':5}


def _storable_histories(histories,energy_applicable):
    """Arrays for observations.npz; the energy-balance columns are NaN when not applicable."""
    result={}
    for key,values in zip(_COORDINATE_HISTORIES,histories):
        values=np.asarray(values)
        if not energy_applicable and key in _ENERGY_ERROR_COLUMNS:
            values=values.copy();values[:,_ENERGY_ERROR_COLUMNS[key]]=np.nan
        result[key]=values
    return result


def _history_blocks(block, width, rows, mask, first=0, end=None):
    batch = len(block) // width
    matrix = block[:batch*width].reshape(batch, width)
    limit = len(rows) if end is None else end
    for start in range(first, limit, batch):
        stop = min(start+batch, limit)
        chunk = matrix[:stop-start]
        chunk[:] = rows[start:stop]
        if mask is not None:
            chunk[:, mask] = np.nan
        yield memoryview(chunk).cast('B')


def _write_coordinate_histories(target, histories, energy_applicable, *, deferred=False, cache_bytes=0):
    """Write the same stored NPY members as savez, using one reusable 64 KiB block."""
    from functools import partial
    import zipfile

    block = np.empty(8192, dtype=np.float64)
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_STORED) as archive:
        for (key, width), rows in zip(_COORDINATE_HISTORIES.items(), histories):
            header = dict(descr=block.dtype.str, fortran_order=False, shape=(len(rows), width))
            mask = None if energy_applicable else _ENERGY_ERROR_COLUMNS.get(key)
            # Snapshot a bounded prefix directly into the inner ZIP plan.
            # These immutable chunks are reused by both outer passes.
            cached = min(len(rows), cache_bytes // (width * block.itemsize))
            cache_bytes -= cached * width * block.itemsize
            blocks = partial(_history_blocks, block, width, rows, mask, cached)
            with archive.open(key+'.npy', 'w', force_zip64=True) as member:
                np.lib.format.write_array_header_1_0(member, header)
                for chunk in _history_blocks(block, width, rows, mask, end=cached):
                    member.write(chunk)
                if deferred:
                    target.defer(member, blocks)
                else:
                    for chunk in blocks():
                        member.write(chunk)


def _read_coordinate_histories(directory,step,*,mpi=False,energy_applicable=True):
    """Decode observation storage consistently for serial and spatial-MPI restart.

    Without energy_applicable (critical-point input) exactly the energy-balance columns must be
    all NaN and every other value finite; they are returned as 0.0 placeholders that public views mask.
    Otherwise every value must be finite.
    """
    label='MPI' if mpi else 'FDTD'
    histories=[]
    with np.load(directory/'observations.npz',allow_pickle=False) as arrays:
        if set(arrays.files)!=set(_COORDINATE_HISTORIES):
            raise InputError('invalid '+label+' observation inventory')
        for key,columns in _COORDINATE_HISTORIES.items():
            values=arrays[key]
            invalid=values.dtype!=np.dtype('float64') or values.shape!=(step+1,columns)
            if not invalid and not energy_applicable and key in _ENERGY_ERROR_COLUMNS:
                column=_ENERGY_ERROR_COLUMNS[key]
                invalid=not np.isnan(values[:,column]).all()
                if not invalid:values=values.copy();values[:,column]=0.
            invalid=invalid or not np.isfinite(values).all()
            if invalid:
                raise InputError('invalid '+label+' observation dimensions/values'+('' if mpi else ': '+key))
            histories.append([v.copy() for v in values])
    return histories


def coordinate_work_balance(times, values):
    """Read-only integrated work balance, evaluated in Fortran without MPI.

    ``values`` has shape (N,4): field energy and cumulative material, source,
    boundary work, all in Hartree. Positive work leaves the field. Output columns
    are FDTDState.work_balance_history_columns. Changes are relative to row zero.
    Material work includes reversible storage plus dissipation; it is not heat.
    """
    import ctypes as c
    from ._material_handles import default_kernel_api
    times = np.ascontiguousarray(times, dtype=np.float64)
    values = np.ascontiguousarray(values, dtype=np.float64)
    if times.ndim != 1 or values.shape != (len(times), 4) or not len(times):
        raise InputError('work balance requires times (N,) and energy/work values (N,4), N>0')
    if len(times) > np.iinfo(np.int32).max // 7:
        raise InputError('work balance history exceeds the native integer capacity')
    fn = default_kernel_api().library.sp_fdtd_material_work_balance
    fn.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    fn.restype = c.c_int
    result = np.empty((len(times), 7), dtype=np.float64)
    FDTDState._check(fn(len(times), times.ctypes.data, values.ctypes.data, result.ctypes.data))
    result.flags.writeable = False
    return result


class FDTDState:
    """Owned serial coordinate-grid state; numerical updates remain in Fortran.

    E is stored at step n, H at n+1/2. Probe histories use centered H[n].
    Closing one instance leaves other instances untouched. Direct disk restart
    uses matching calculation-library bytes; MPI remains separate.
    """
    history_columns=('time_au','discrete_energy','Ex','Ey','Ez','Hx_centered','Hy_centered','Hz_centered','divD','divH')
    work_balance_history_columns = (
        'time_au', 'field_energy_change', 'material_work_change',
        'source_work_change', 'boundary_work_change', 'residual', 'relative_residual',
    )
    material_history_columns=('field_energy','material_energy','material_heat','material_work','energy_balance_error',
                              'Px','Py','Pz','Jx','Jy','Jz')
    source_history_columns=('source_work','injected_energy','energy_balance_without_boundary_work','total_charge','gauss_charge_error')
    balance_history_columns=('field_energy','material_energy','material_heat','source_work','boundary_work',
                             'energy_balance_error','gauss_charge_error')

    def _allocate(self, calculation):
        import ctypes as c
        from ._material_handles import default_kernel_api
        self.calculation=calculation;self.step_number=0;self._handle=c.c_void_p();self._lib=default_kernel_api().library
        lib=self._lib
        try:
            create=lib.sp_grid_session_create;advance=lib.sp_grid_session_step;close=lib.sp_grid_session_close
        except AttributeError as exc:raise RuntimeFailure('coordinate-grid state requires a matching calculation library') from exc
        create.argtypes=[c.c_int]*3+[c.c_double]+[c.c_void_p]*4+[c.c_int]*2+[c.c_int64]+[c.c_void_p]*6+[c.c_double,c.c_int,c.c_int64,c.c_void_p,c.c_void_p,c.c_double,c.c_double]+[c.c_void_p]*6
        advance.argtypes=[c.c_void_p,c.c_double]+[c.c_void_p]*5;close.argtypes=[c.c_void_p]
        for fn in (create,advance,close):fn.restype=c.c_int
        coords=[np.ascontiguousarray(v,dtype=np.float64) for v in calculation.geometry.grid.cell_faces]
        probe=np.ascontiguousarray([max(1,min(len(v)-1,int(np.searchsorted(v,p,side='right'))))
                                   for v,p in zip(coords,calculation.observations[0])],dtype=np.int32)
        self.probe_index=tuple(int(v)-1 for v in probe)
        self._shape=(12,*calculation.geometry.grid.counts[::-1]);self._fields=np.empty(self._shape)
        self._histories=[[],[],[],[]]
        self._buffers=[np.empty(n) for n in _COORDINATE_HISTORIES.values()]
        return coords,probe

    def __init__(self,calculation):
        import ctypes as c
        _require_passive_cp(calculation.materials)
        coords,probe=self._allocate(calculation)
        create=self._lib.sp_grid_session_create
        nm,poles,arrays,profile,thickness,cp=self._material_parameters()
        tail=()
        if cp is not None:
            create=self._cp_entry('sp_grid_session_create_cp',create.argtypes);tail=(cp[0],*(v.ctypes.data for v in cp[1]))
        code=create(*calculation.geometry.grid.counts,calculation.dt,*(v.ctypes.data for v in coords),probe.ctypes.data,
                    nm,poles,arrays[0].size,*(v.ctypes.data for v in arrays),calculation.tensor_rtol,
                    calculation.tensor_maxiter,profile.size,profile.ctypes.data,thickness.ctypes.data,
                    calculation.pml_order,calculation.pml_reflection,c.byref(self._handle),
                    *(v.ctypes.data for v in self._buffers),self._fields.ctypes.data,*tail)
        if code==5 and cp is not None:
            error=self._cp_plus_error(self._lib,calculation.dt,arrays[5],*cp)
            if error is not None:raise error
        self._check(code)
        self._record()

    def _material_parameters(self):
        calculation=self.calculation
        configs=calculation._coordinate_materials()
        if not configs:configs=[LDModelConfig(0.,(0.,),(0.,),(0.,))]
        nm=len(configs);poles=max(1,max(0 if isinstance(m,CPModelConfig) else len(m.strength) for m in configs))
        wp=np.zeros(nm);strength=np.zeros((nm,3,3,poles));omega=np.zeros((nm,poles));gamma=omega.copy();eps=np.zeros((nm,3,3))
        for i,m in enumerate(configs):
            if isinstance(m,CPModelConfig):
                for d in range(3):eps[i,d,d]=m.epsilon_infinity
                continue
            count=len(m.strength);wp[i]=m.plasma_frequency;omega[i,:count]=m.resonance;gamma[i,:count]=m.damping
            for d in range(3):
                if isinstance(m,LDModelConfig):strength[i,d,d,:count]=m.strength;eps[i,d,d]=m.epsilon_infinity
                else:
                    for e in range(3):strength[i,d,e,:count]=np.asarray(m.strength)[:,d,e]
                    eps[i,d,:]=m.epsilon_infinity[d]
        ids=calculation.material_ids;profile=calculation.source.profile;thickness=np.ascontiguousarray(calculation.pml_thickness)
        return nm,poles,(ids,wp,strength,omega,gamma,eps),profile,thickness,self._cp_parameters(configs)

    @staticmethod
    def _cp_parameters(configs):
        """CP arrays (a,b,resonance,damping), C shape (nm,ncp) = Fortran (ncp,nm); None without CP.

        Materials with fewer terms, LD and Dielectric materials are padded with all-zero terms,
        which the kernel treats as inert padding.
        """
        counts=[len(m.terms) if isinstance(m,CPModelConfig) else 0 for m in configs]
        ncp=max(counts,default=0)
        if ncp==0:return None
        values=[np.zeros((len(configs),ncp)) for _ in range(4)]
        for i,m in enumerate(configs):
            for q,term in enumerate(m.terms if isinstance(m,CPModelConfig) else ()):
                for array,value in zip(values,(term.a,term.b,term.resonance,term.damping)):array[i,q]=value
        return ncp,tuple(values)

    def _cp_entry(self,name,base):
        import ctypes as c
        try:fn=getattr(self._lib,name)
        except AttributeError as exc:raise RuntimeFailure('critical-point materials require a matching calculation library') from exc
        fn.argtypes=list(base)+[c.c_int]+[c.c_void_p]*4;fn.restype=c.c_int
        return fn

    @staticmethod
    def _cp_plus_error(lib,dt,eps,ncp,cp_arrays):
        """InputError when a CP material's implicit E matrix is not positive definite, else None.

        lib must be the library that returned status 5.
        """
        import ctypes as c
        fn=lib.sp_grid_cp_plus_eigenvalue
        fn.argtypes=[c.c_int,c.c_void_p,c.c_int]+[c.c_void_p]*4+[c.c_double,c.c_void_p,c.c_void_p];fn.restype=c.c_int
        eps=np.ascontiguousarray(eps,dtype=np.float64);arrays=[np.ascontiguousarray(v,dtype=np.float64) for v in cp_arrays]
        minimum=c.c_double();material=c.c_int()
        status=fn(len(eps),eps.ctypes.data,ncp,*(v.ctypes.data for v in arrays),float(dt),c.byref(minimum),c.byref(material))
        if status or minimum.value>0:return None
        return InputError(f'critical-point material {material.value}: implicit E-update matrix '
                          f'epsilon_infinity+2*pi*dt*sum(c2+d) is not positive definite (smallest eigenvalue '
                          f'{minimum.value:.6e}); use a smaller dt')

    @staticmethod
    def _sample_points(positions,grid):
        points=np.array(positions,dtype=np.float64,copy=True,order='C')
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            raise InputError('positions must be a finite (n,3) array in bohr')
        for d,axis in enumerate(grid.cell_faces):
            if np.any(points[:,d]<axis[0]) or np.any(points[:,d]>axis[-1]):
                raise InputError('sample position lies outside the field domain')
        return points

    @staticmethod
    def _sample_result(points,electric,magnetic,step,dt):
        for array in (points,electric,magnetic):array.flags.writeable=False
        return {'positions':points,'E':electric,'H':magnetic,'step_number':step,
                'time':step*dt,'E_step':step,'H_step':step,'stored_H_twice':2*step+1}

    def sample_fields(self,positions,*,consumer=None):
        """Fortran trilinear Yee interpolation; E[n] and centered H[n], in bohr/au.

        Read-only observation, not a conservative molecular feedback operator.
        """
        import ctypes as c
        if not self._handle:raise RuntimeFailure('FDTD state is closed')
        points=self._sample_points(positions,self.calculation.geometry.grid)
        electric=np.empty_like(points);magnetic=np.empty_like(points)
        fn=self._lib.sp_grid_session_sample
        fn.argtypes=[c.c_void_p,c.c_int,c.c_void_p,c.c_void_p,c.c_void_p];fn.restype=c.c_int
        self._check(fn(self._handle,len(points),points.ctypes.data,electric.ctypes.data,magnetic.ctypes.data))
        result=self._sample_result(points,electric,magnetic,self.step_number,self.calculation.dt)
        return result if consumer is None else consumer(result)

    @property
    def numerical_state_bytes(self):
        """Allocated Fortran numerical arrays only; excludes Python inputs and peak RSS."""
        import ctypes as c
        fn=self._lib.sp_grid_session_storage_bytes;fn.argtypes=[c.c_void_p];fn.restype=c.c_int64
        return int(fn(self._handle))

    @staticmethod
    def _check(code):
        from .errors import NumericalError
        if code==1:raise InputError('invalid coordinate-grid input, current sample or CFL time step')
        if code==5:raise InputError('PML requires a vacuum collar outside the material and tensor support')
        if code==4:raise NumericalError('coordinate-grid update failed; original state retained')
        if code==6:raise RuntimeFailure('coordinate-grid checkpoint I/O failed')
        if code:raise RuntimeFailure('coordinate-grid state operation failed: '+str(code))

    def _record(self):
        for history,buffer in zip(self._histories,self._buffers):history.append(buffer.copy())

    @property
    def time(self):return self.step_number*self.calculation.dt

    def electric_component(self, axis):
        """Read one physical electric Yee component as (nz, ny, nx) in atomic units."""
        if not self._handle:
            raise RuntimeFailure('FDTD state is closed')
        if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)) or axis not in (0, 1, 2):
            raise InputError('axis must be 0, 1 or 2 for x, y or z')
        result = self._fields[2 * axis] + self._fields[2 * axis + 1]
        result.flags.writeable = False
        return result

    @property
    def fields_split(self):
        value=self._fields.copy();value.flags.writeable=False;return value

    @property
    def work_balance_history(self):
        """Finite LD/CP work accounting; no stored-energy/heat split or communication."""
        blocks = [np.asarray(block) for block in self._histories]
        values = np.column_stack((blocks[3][:, 0], blocks[1][:, 3],
                                  blocks[2][:, 0], blocks[3][:, 4]))
        return coordinate_work_balance(blocks[0][:, 0], values)

    @property
    def energy_balance_applicable(self):
        """False when CP stored energy or TF/SF injection work is not tracked.

        Derived from the input, so it is available after close(); while the native session is open it
        is checked against sp_grid_session_energy_applicable (1 LD-only, 0 critical point).
        """
        import ctypes as c
        value=getattr(self,'_tfsf',None) is None and not self.calculation._cp_materials_metadata()
        if getattr(self,'_handle',None):
            fn=self._lib.sp_grid_session_energy_applicable;fn.argtypes=[c.c_void_p];fn.restype=c.c_int
            code=fn(self._handle)
            if code!=int(value):raise RuntimeFailure('native energy applicability '+str(code)+' disagrees with the input')
        return value

    def _history_view(self,index):
        """Read-only history; the energy-balance column is NaN when not applicable.

        Stored rows (observations.npz, native buffers) keep the finite native values, so every
        finiteness check and every restart comparison is unchanged and nothing is exempted.
        """
        value=np.asarray(self._histories[index])
        return self._mark_energy_balance(value,index)

    def _mark_energy_balance(self,value,index):
        column={1:self.material_history_columns.index('energy_balance_error'),
                2:self.source_history_columns.index('energy_balance_without_boundary_work'),
                3:self.balance_history_columns.index('energy_balance_error')}.get(index)
        if column is not None and value.ndim==2 and not self.energy_balance_applicable:
            value=value.copy();value[:,column]=np.nan
        value.flags.writeable=False;return value

    @property
    def balance_history(self):return self._history_view(3)

    @property
    def history(self):
        value=np.asarray(self._histories[0]);value.flags.writeable=False;return value

    @property
    def material_history(self):return self._history_view(1)

    @property
    def source_history(self):return self._history_view(2)

    def dipole_current(self,position,old_dipole,new_dipole,*,dt):
        """Return Yee current (3,nz,ny,nx), the volume adjoint of E sampling.

        Dipoles are charge dipoles in e*bohr; dt is their interval in au.
        The point and its interpolation support must be inside the domain.
        No field update occurs and no molecule-to-field feedback is implied.
        """
        return self._dipole_current(position,old_dipole,new_dipole,dt=dt,
                                    global_grid=self.calculation.geometry.grid,offset=(0,0,0))

    def _dipole_current(self,position,old_dipole,new_dipole,*,dt,global_grid,offset):
        import ctypes as c
        from .field_input import _real
        position=_real(position,(3,),'dipole position');old=_real(old_dipole,(3,),'old dipole')
        new=_real(new_dipole,(3,),'new dipole');dt=_positive(dt,'dipole dt')
        ng=np.asarray(global_grid.counts,dtype=np.int32)
        dims=np.asarray(self.calculation.geometry.grid.counts,dtype=np.int32)
        offset=np.ascontiguousarray(offset,dtype=np.int32)
        axes=[np.ascontiguousarray(v,dtype=np.float64) for v in global_grid.cell_faces]
        current=np.empty((3,*dims[::-1]))
        try:fn=self._lib.sp_grid_dipole_current
        except AttributeError as exc:raise RuntimeFailure('install a calculation library with coordinate-grid molecular current support') from exc
        fn.argtypes=[c.c_void_p]*9+[c.c_double,c.c_void_p];fn.restype=c.c_int
        self._check(fn(ng.ctypes.data,*(v.ctypes.data for v in axes),dims.ctypes.data,offset.ctypes.data,
            position.ctypes.data,old.ctypes.data,new.ctypes.data,dt,current.ctypes.data))
        current.flags.writeable=False
        return current

    def step(self,*,current=None):
        """Advance once, optionally adding an interval-mean Yee current density."""
        if not self._handle:raise RuntimeFailure('FDTD state is closed')
        if self.step_number>=self.calculation.steps:raise InputError('all configured current samples have been consumed')
        sample=float(self.calculation.source.samples[self.step_number])
        if current is None:
            code=self._lib.sp_grid_session_step(self._handle,sample,
                *(v.ctypes.data for v in self._buffers),self._fields.ctypes.data)
        else:
            import ctypes as c
            from .field_input import _real
            current=_real(current,(3,*self.calculation.geometry.grid.counts[::-1]),'Yee current density')
            try:fn=self._lib.sp_grid_session_step_current
            except AttributeError as exc:raise RuntimeFailure('install a calculation library with coordinate-grid external current support') from exc
            fn.argtypes=[c.c_void_p,c.c_double,c.c_int64]+[c.c_void_p]*6;fn.restype=c.c_int
            code=fn(self._handle,sample,current.size,current.ctypes.data,
                    *(v.ctypes.data for v in self._buffers),self._fields.ctypes.data)
        self._check(code);self.step_number+=1;self._record()
        result=self._buffers[0].copy();result.flags.writeable=False
        return result

    def _checkpoint_functions(self):
        import ctypes as c
        try:
            save=self._lib.sp_grid_session_save
            load=self._lib.sp_grid_session_load
        except AttributeError as exc:
            raise RuntimeFailure('direct coordinate-grid checkpoints require a matching calculation library') from exc
        save.argtypes=[c.c_void_p,c.c_char_p];save.restype=c.c_int
        load.argtypes=[c.c_char_p,c.c_int64]+[c.c_void_p]*8;load.restype=c.c_int
        return save,load

    @property
    def checkpoint_capability(self):
        from .checkpointing import CheckpointCapability
        from ._material_handles import default_kernel_api
        identity=hashlib.sha256((default_kernel_api().sha256+self.calculation.input_text()).encode()).hexdigest()
        return CheckpointCapability('salmonpy.coordinate-fdtd-direct/1',('save','restore'),(1,1,1),identity)

    def _checkpoint_metadata(self, files):
        from ._material_handles import default_kernel_api
        metadata={'schema':'salmonpy.coordinate-fdtd-direct/1','kernel_sha256':default_kernel_api().sha256,
                  'units':'atomic_gaussian',
                  'field_steps':{'E':self.step_number,'H_twice':2*self.step_number+1,'material':self.step_number},
                  'step_number':self.step_number,'dt':self.calculation.dt,'total_steps':self.calculation.steps,
                  'files':files,'restart_method':'direct-array-load','replayed_steps':0}
        cp_materials=self.calculation._cp_materials_metadata()
        if cp_materials:metadata['cp_materials']=cp_materials
        if hasattr(self,'_mpi_descriptor'):metadata['mpi_tile']=self._mpi_descriptor
        return metadata

    def _checkpoint_rows(self, endpoint):
        if endpoint:
            expected = self.step_number - getattr(self, '_observation_start', 0) + 1
            if expected < 1 or len(self._histories) != 4 or any(len(rows) != expected for rows in self._histories):
                raise InputError('coordinate observation endpoint differs')
            return [[rows[-1]] for rows in self._histories]
        return self._histories

    def _checkpoint_members(self, *, plan=None, endpoint=False):
        import hashlib
        import io
        from ._coupled_checkpoint import _pipe_payload
        if not self._handle or not hasattr(self._lib, 'sp_grid_session_save_pipe'):
            raise RuntimeFailure('coordinate checkpoint pipe unavailable')
        save, _ = self._checkpoint_functions()
        state = _pipe_payload(lambda path: self._check(save(self._handle, path)),
                              sink=None if plan is None else plan())
        history = io.BytesIO() if plan is None else plan()
        _write_coordinate_histories(history, self._checkpoint_rows(True) if endpoint else self._histories, self.energy_balance_applicable,
                                    deferred=plan is not None, cache_bytes=0 if plan is None else 2 << 20)
        members = {'state.bin': state, 'input.json': self.calculation.input_text().encode('utf-8'),
                   'observations.npz': history.getvalue() if plan is None else history}
        if plan is not None:
            # The enclosing ZIP writer computes hashes during its CRC pass.
            return members
        files = {key: {'size': len(value), 'sha256': hashlib.sha256(value).hexdigest()}
                 for key, value in members.items()}
        metadata = self._checkpoint_metadata(files)
        if endpoint:
            metadata['observation_start'] = self.step_number
        members['checkpoint.json'] = (json.dumps(metadata, indent=2)+'\n').encode('utf-8')
        return members

    def save_checkpoint(self,directory, *, _endpoint=False):
        """Save all accepted field/material/PML state; no automatic periodic output.

        Reserve a new directory. The Fortran payload holds coefficients as well
        as evolving arrays; observations and future current samples are included.
        """
        import tempfile
        from .preparation import _hash,_publish_stage
        if not self._handle:raise RuntimeFailure('FDTD state is closed')
        dest=Path(directory).expanduser().absolute()
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        dest.parent.mkdir(parents=True,exist_ok=True)
        save,_=self._checkpoint_functions()
        with tempfile.TemporaryDirectory(prefix='.fdtd-checkpoint-',dir=dest.parent) as folder:
            stage=Path(folder)
            self._check(save(self._handle,os.fsencode(stage/'state.bin')))
            (stage/'input.json').write_text(self.calculation.input_text(),encoding='utf-8')
            _write_coordinate_histories(stage/'observations.npz', self._checkpoint_rows(_endpoint), self.energy_balance_applicable)
            files={}
            for name in ('state.bin','input.json','observations.npz'):
                digest,size=_hash(stage/name);files[name]={'sha256':digest,'size':size}
            metadata=self._checkpoint_metadata(files)
            if _endpoint or hasattr(self, '_observation_start'):
                metadata['observation_start'] = self.step_number if _endpoint else self._observation_start
            (stage/'checkpoint.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
            _publish_stage(stage,dest)
        return dest

    @classmethod
    def from_checkpoint(cls,directory):
        """Load a new independent serial state without initialization or replay."""
        return cls._load_checkpoint(directory,allow_mpi=False)

    @classmethod
    def _load_checkpoint(cls,directory,*,allow_mpi):
        import ctypes as c
        from .preparation import _hash
        from ._material_handles import default_kernel_api
        directory=Path(directory).expanduser().absolute()
        metadata=json.loads((directory/'checkpoint.json').read_text(encoding='utf-8'))
        if metadata.get('schema')!='salmonpy.coordinate-fdtd-direct/1':raise InputError('unsupported FDTD checkpoint format')
        if metadata.get('mpi_tile') is not None and not allow_mpi:
            raise InputError('MPI tile requires MPIFDTDState.from_checkpoint with a caller communicator')
        if metadata.get('kernel_sha256')!=default_kernel_api().sha256:
            raise InputError('FDTD direct restart requires the matching calculation library')
        files=metadata.get('files')
        if not isinstance(files,dict) or set(files)!= {'input.json','state.bin','observations.npz'}:
            raise InputError('incomplete FDTD checkpoint inventory')
        for name,record in files.items():
            digest,size=_hash(directory/name)
            if record!={'sha256':digest,'size':size}:raise InputError('FDTD checkpoint checksum/size mismatch: '+name)
        calculation=FDTD._from_coordinate_data(json.loads((directory/'input.json').read_text(encoding='utf-8')))
        step=metadata.get('step_number')
        if type(step) is not int or not 0<=step<=calculation.steps:
            raise InputError('invalid FDTD checkpoint step number')
        if metadata.get('units')!='atomic_gaussian' or metadata.get('field_steps')!={'E':step,'H_twice':2*step+1,'material':step}:
            raise InputError('FDTD checkpoint units or field step numbers differ')
        if metadata.get('dt')!=calculation.dt or metadata.get('total_steps')!=calculation.steps:
            raise InputError('FDTD checkpoint input and time settings differ')
        if metadata.get('cp_materials',[])!=json.loads(json.dumps(calculation._cp_materials_metadata())):
            raise InputError('FDTD checkpoint critical-point metadata differs from its input')
        start = metadata.get('observation_start', 0)
        if type(start) is not int or not 0 <= start <= step:
            raise InputError('invalid observation start')
        histories=_read_coordinate_histories(directory,step-start,energy_applicable=not metadata.get('cp_materials'))
        result=cls.__new__(cls)
        result._allocate(calculation)
        _,load=result._checkpoint_functions();info=np.empty(7,dtype=np.int32);dt=c.c_double()
        try:
            result._check(load(os.fsencode(directory/'state.bin'),result._fields.size,c.byref(result._handle),
                               info.ctypes.data,c.byref(dt),*(v.ctypes.data for v in result._buffers),result._fields.ctypes.data))
            expected=(*calculation.geometry.grid.counts,step,*(v+1 for v in result.probe_index))
            if tuple(info)!=expected or dt.value!=calculation.dt:
                raise InputError('FDTD payload and checkpoint metadata differ')
            for key,rows,last in zip(_COORDINATE_HISTORIES,histories,result._buffers):
                column=_ENERGY_ERROR_COLUMNS.get(key) if metadata.get('cp_materials') else None
                if column is None:
                    if rows[-1].tobytes()!=last.tobytes():raise InputError('FDTD payload and last observation differ')
                else:  # column is a masked placeholder in the file; the native value is not stored
                    keep=np.arange(len(last))!=column
                    if rows[-1][keep].tobytes()!=last[keep].tobytes():raise InputError('FDTD payload and last observation differ')
                    rows[-1][column]=last[column]
            result.step_number=step;result._histories=histories
            if 'observation_start' in metadata:
                result._observation_start = start
            if metadata.get("mpi_tile") is not None:result._mpi_descriptor=metadata["mpi_tile"]
            return result
        except BaseException:
            result.close()
            raise

    def restore_checkpoint(self,directory):
        """Replace this state only after a separate candidate has fully loaded."""
        if not self._handle:raise RuntimeFailure('FDTD state is closed')
        candidate=type(self).from_checkpoint(directory)
        try:
            if json.loads(candidate.calculation.input_text())!=json.loads(self.calculation.input_text()):
                raise InputError('FDTD checkpoint belongs to different input/material/source settings')
            self.close()
            self.__dict__,candidate.__dict__=candidate.__dict__,self.__dict__
        finally:
            candidate.close()

    def close(self):
        if self._handle:
            import ctypes as c
            self._check(self._lib.sp_grid_session_close(c.byref(self._handle)))
            if hasattr(self, '_analysis_log'):
                self._analysis_log.file.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def __del__(self):
        if getattr(self,'_handle',None):self.close()


_COORDINATE_ARRAYS=('fdtd-material-ids.npy','fdtd-source-profile.npy')
_COORDINATE_SETTINGS=('boundaries','pml_thickness','pml_order','pml_reflection','tensor_rtol','tensor_maxiter')


@dataclass(frozen=True,slots=True)
class _TemporalCurrentSource:
    samples: object


@dataclass(frozen=True)
class PreparedFDTD:
    """Prepared coordinate-grid input, retaining no global 3D maps.

    Use MPIFDTDState.from_input for collective, once-per-group verification.
    Serial new_state explicitly loads the whole grid. Files must remain unchanged
    while this descriptor is in use; prepare creates an independent copy.
    """
    geometry: Geometry
    source: object
    _template: object=field(repr=False)
    _path: Path=field(repr=False)
    _data: dict=field(repr=False)
    _receipts: object=field(repr=False)

    @classmethod
    def from_input(cls,path):
        path=Path(path).expanduser().absolute()
        data=json.loads(path.read_text(encoding='utf-8'))
        result=cls._from_packet((str(path),data,None))
        result._verify()
        return result

    @classmethod
    def _from_packet(cls,packet):
        from .geometry import Grid
        result=cls.__new__(cls)
        name,data,receipts=packet
        if data.get('schema')!='salmonpy.fdtd-coordinate-input/1':raise InputError('unsupported prepared FDTD input')
        if set(data.get('arrays',{}))!=set(_COORDINATE_ARRAYS):raise InputError('invalid FDTD array inventory')
        parameters=dict(data['parameters'])
        if parameters.get('material_ids') is not None or parameters.get('source_profile') is not None:
            raise InputError('prepared FDTD maps must be external arrays')
        object.__setattr__(result,'geometry',Geometry(Grid.from_local_plan({'schema':'salmonpy.local-grid-plan/1',
                                                       'coordinates':parameters['cell_faces']})))
        # Validate all scalar/material/source settings with a bounded, empty tile.
        tiny=dict(parameters)
        tiny['cell_faces']=[[v[0],(v[0]+v[-1])/2,v[-1]] for v in parameters['cell_faces']]
        tiny['material_ids']=np.zeros((3,2,2,2),dtype=np.int64)
        tiny['source_profile']=np.zeros((3,2,2,2))
        object.__setattr__(result,'_template',FDTD._from_coordinate_data(tiny))
        object.__setattr__(result,'source',_TemporalCurrentSource(result._template.source.samples))
        object.__setattr__(result,'_path',Path(name))
        object.__setattr__(result,'_data',data)
        object.__setattr__(result,'_receipts',receipts)
        used=data.get('material_used')
        if not isinstance(used,list) or len(used)!=max(1,len(result.materials))+1 or any(type(v) is not int or v not in (0,1) for v in used):
            raise InputError('invalid material presence metadata')
        if not isinstance(data.get('identity'),str) or re.fullmatch('[0-9a-f]{64}',data['identity']) is None:
            raise InputError('invalid FDTD input identity')
        return result

    def __getattr__(self,name):
        if name in (*_COORDINATE_SETTINGS,'materials','dt','steps','observations','_coordinate_materials','_cp_materials_metadata'):
            return getattr(self._template,name)
        raise AttributeError(name)

    def _packet(self):return str(self._path),self._data,self._receipts

    def _coordinate_fingerprint(self):return self._data['identity']

    def _material_presence(self,nm):
        if len(self._data['material_used'])!=nm+1:raise InputError('material presence size mismatch')
        return np.asarray(self._data['material_used'],dtype=np.int32)

    @staticmethod
    def _receipt(path):
        stat=path.stat()
        return (stat.st_size,stat.st_mtime_ns)

    def _array_header(self,name,dtype):
        path=self._path.parent/name
        array=np.load(path,mmap_mode='r',allow_pickle=False)
        try:
            shape=(3,*self.geometry.grid.counts[::-1])
            if array.shape!=shape or array.dtype!=np.dtype(dtype) or not array.flags.c_contiguous:
                raise InputError('invalid FDTD array shape, type or layout: '+name)
            offset=array.offset
            if offset+array.nbytes!=path.stat().st_size:raise InputError('invalid FDTD array length: '+name)
            return offset,shape,array.dtype
        finally:array._mmap.close()

    def _verify(self):
        parameters=dict(self._data['parameters']);parameters['source_samples']=None
        identity=hashlib.sha256(json.dumps(parameters,sort_keys=True).encode())
        receipts={};used=np.zeros(max(1,len(self.materials))+1,dtype=np.int32)
        for name,dtype in zip(_COORDINATE_ARRAYS,(np.int64,np.float64)):
            path=self._path.parent/name;before=self._receipt(path)
            offset,shape,kind=self._array_header(name,dtype)
            identity.update(str((shape,kind.str)).encode())
            digest=hashlib.sha256()
            with path.open('rb') as stream:
                digest.update(stream.read(offset))
                while block:=stream.read(1024*1024):
                    digest.update(block);identity.update(block)
                    values=np.frombuffer(block,dtype=kind)
                    if name==_COORDINATE_ARRAYS[0]:
                        if np.any(values<0) or np.any(values>=len(used)):raise InputError('material ID out of range')
                        used|=(np.bincount(values,minlength=len(used))>0).astype(np.int32)
                    elif not np.isfinite(values).all():raise InputError('nonfinite FDTD source profile')
            after=self._receipt(path)
            if before!=after:raise InputError('FDTD input changed while verifying: '+name)
            if self._data['arrays'][name]!={'sha256':digest.hexdigest(),'size':after[0]}:
                raise InputError('FDTD input checksum mismatch: '+name)
            receipts[name]=after
        samples=self.source.samples
        identity.update(str((samples.shape,samples.dtype.str)).encode());identity.update(memoryview(samples).cast('B'))
        if identity.hexdigest()!=self._coordinate_fingerprint() or used.tolist()!=self._data['material_used']:
            raise InputError('FDTD physical input identity mismatch')
        object.__setattr__(self,'_receipts',receipts)

    def _read_arrays(self,indices):
        output=[]
        for name,dtype in zip(_COORDINATE_ARRAYS,(np.int64,np.float64)):
            path=self._path.parent/name
            if self._receipt(path)!=tuple(self._receipts[name]):raise InputError('prepared FDTD array changed: '+name)
            offset,shape,kind=self._array_header(name,dtype)
            ix,iy,iz=indices
            target=np.empty((3,len(iz),len(iy),len(ix)),dtype=kind)
            # Read contiguous x spans directly into local rows, without mapping
            # all global pages into each process's resident memory.
            breaks=np.r_[0,np.flatnonzero(np.diff(ix)!=1)+1,len(ix)]
            with path.open('rb',buffering=1024*1024) as stream:
                for component in range(3):
                    for kz,z in sorted(enumerate(iz),key=lambda v:v[1]):
                        for jy,y in sorted(enumerate(iy),key=lambda v:v[1]):
                            for first,last in zip(breaks[:-1],breaks[1:]):
                                position=((component*shape[1]+int(z))*shape[2]+int(y))*shape[3]+int(ix[first])
                                stream.seek(offset+position*kind.itemsize)
                                buffer=memoryview(target[component,kz,jy,first:last]).cast('B')
                                done=0
                                while done<len(buffer):
                                    count=stream.readinto(buffer[done:])
                                    if not count:raise InputError('truncated FDTD array: '+name)
                                    done+=count
            if self._receipt(path)!=tuple(self._receipts[name]):raise InputError('prepared FDTD array changed during read: '+name)
            output.append(target)
        return tuple(output)

    def _read_tile(self,offset,core):
        indices=[(np.arange(n+2)+o-1)%g for o,n,g in zip(offset,core,self.geometry.grid.counts)]
        return self._read_arrays(indices)

    def new_state(self,*,comm=None,grid=None):
        if comm is not None:return MPIFDTDState(self,comm=comm,grid=grid)
        if grid is not None:raise InputError('grid requires a caller-owned MPI communicator')
        data=dict(self._data['parameters'])
        data['material_ids'],data['source_profile']=self._read_arrays([np.arange(v) for v in self.geometry.grid.counts])
        return FDTD._from_coordinate_data(data).new_state()

    def _write_coordinate_input(self,path):
        import shutil
        from .preparation import _hash
        path=Path(path)
        for name in _COORDINATE_ARRAYS:
            source=self._path.parent/name
            if self._receipt(source)!=tuple(self._receipts[name]):raise InputError('prepared FDTD array changed: '+name)
            shutil.copyfile(source,path.parent/name)
            digest,size=_hash(path.parent/name)
            if self._data['arrays'][name]!={'sha256':digest,'size':size}:raise InputError('FDTD copy checksum mismatch')
        path.write_text(json.dumps(self._data,indent=2)+'\n',encoding='utf-8')

    def prepare(self,directory):
        from .preparation import prepare_fdtd
        dest=prepare_fdtd(self,directory)
        return {'status':'prepared','calculation_started':False,'input':str(dest/'fdtd.json')}


class _TensorHalo:
    """One borrowed periodic communicator and one native workspace per tile."""

    def __init__(self, lib, mpi, comm, core, grid):
        import ctypes as c

        if mpi.Is_finalized() or not mpi.Is_initialized() or not isinstance(comm, mpi.Cartcomm):
            raise RuntimeError('live MPI Cartesian communicator required')
        if not comm or comm.Is_inter() or tuple(comm.dims) != tuple(grid) or not all(comm.periods):
            raise RuntimeError('invalid periodic tensor communicator')
        # A Fortran handle is meaningful only in the runtime that issued it.
        host = c.CDLL(mpi.__file__)
        for name in ('MPI_Comm_rank', 'MPI_Cart_shift'):
            if c.cast(getattr(host, name), c.c_void_p).value != c.cast(getattr(lib, name), c.c_void_p).value:
                raise RuntimeError('tensor halo and mpi4py use different MPI runtimes')
        self.comm = comm
        self.handle = c.c_void_p()
        self.sent = c.c_int64()
        self.allocations = c.c_int()
        self.busy = False
        self.step = lib.sp_halo_step
        self.release = lib.sp_halo_close
        ptr = c.c_void_p
        self.step.argtypes = [ptr, c.c_int, c.c_int, c.c_int, c.c_int, ptr, ptr, ptr]
        self.release.argtypes = [ptr]
        attach = lib.sp_halo_open
        attach.argtypes = [ptr, c.c_int, ptr, ptr, c.c_int]
        dims = (c.c_int * 3)(*(n+2 for n in core))
        layout = (c.c_int * 3)(*grid)
        token = comm.py2f()
        if c.c_int(token).value != token or attach(c.byref(self.handle), token, dims, layout, comm.rank):
            raise RuntimeError('native tensor communicator attachment rejected')

    def exchange(self, tile, phase, nx, ny, nz, address):
        import ctypes as c

        if self.comm is not tile._comm or not self.comm or not self.handle:
            raise RuntimeError('stale tensor communicator')
        for code in (phase, 15):
            if self.step(self.handle, code, nx, ny, nz, address, c.byref(self.sent), c.byref(self.allocations)):
                raise RuntimeError('native tensor halo phase rejected')
            self.busy = code != 15
            if self.busy:
                yield
        tile.communication['halo_bytes_sent'] += self.sent.value

    def close(self):
        import ctypes as c

        if self.busy or (self.handle and self.release(c.byref(self.handle))):
            raise RuntimeError('cannot release a pending native tensor exchange')


class MPIFDTDState:
    """Cartesian spatial decomposition; caller owns MPI initialization/finalization.

    All ranks call step/save/load/close in the same order. Each numerical state
    retains its owned cells plus one ghost cell per face. Diagnostics are kept
    only on reporting rank0; gather_fields is explicitly collective.
    """
    def __init__(self,calculation,*,comm,grid,tfsf=None):
        self._tfsf=tfsf
        self._setup(calculation,comm,grid)
        error=None
        try:
            self._initialize_local()
            if tfsf is not None:self._install_wave(tfsf)
            self._attach()
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        try:self._agree(self._comm,error)
        except BaseException:
            self.close();raise
        self._global_histories=[[],[],[],[]]
        self._record()

    @classmethod
    def from_input(cls,path,*,comm,grid):
        """Verify shared arrays once on rank0, then read only each owned tile."""
        packet=None;error=None
        if comm.rank==0:
            try:packet=PreparedFDTD.from_input(path)._packet()
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        packet,error=comm.bcast((packet,error),root=0)
        if error:raise InputError(error)
        return cls(PreparedFDTD._from_packet(packet),comm=comm,grid=grid)

    @staticmethod
    def _agree(comm,error):
        errors=comm.allgather(error)
        first=next((value for value in errors if value),None)
        if first:raise InputError(first)

    def _setup(self,calculation,comm,grid):
        import sys,ctypes as c,math
        MPI=sys.modules.get('mpi4py.MPI')
        if MPI is None or not MPI.Is_initialized() or MPI.Is_finalized():
            raise InputError('initialize MPI in the caller before creating a spatial FDTD state')
        self._MPI=MPI;self._parent=comm;self._local=None;self._comm=None;error=None;signature=None
        try:
            if comm.Is_inter():raise InputError('an intracommunicator is required')
            if grid is None:raise InputError('explicit Cartesian grid required')
            grid=tuple(grid)
            if len(grid)!=3 or any(type(v) is not int or v<1 for v in grid) or math.prod(grid)!=comm.size:
                raise InputError('three positive grid factors must multiply to communicator size')
            if any(n<p for n,p in zip(calculation.geometry.grid.counts,grid)):
                raise InputError('each rank requires at least one owned cell per direction')
            _require_passive_cp(calculation.materials)
            from .local_mpi import check_native
            check_native(comm)
            wave=getattr(self,'_tfsf',None)
            if wave is not None and not isinstance(wave,TFSF):raise InputError('expected TFSF')
            signature=(grid,calculation._coordinate_fingerprint(),repr(wave))
        except Exception as exc:error=str(exc)
        requests=comm.allgather((signature,error))
        error=next((v[1] for v in requests if v[1]),None)
        if error is None and any(v[0]!=requests[0][0] for v in requests):error='MPI FDTD grid/input must match on all ranks'
        if error:raise InputError(error)
        self.calculation=calculation;self.grid=grid;self._comm=comm.Create_cart(grid,periods=(True,)*3,reorder=False)
        self.rank=self._comm.rank;self.size=self._comm.size
        coordinates=self._comm.Get_coords(self.rank);counts=calculation.geometry.grid.counts
        self.offset=tuple(n*q//p for n,q,p in zip(counts,coordinates,grid))
        self.core=tuple(n*(q+1)//p-o for n,q,p,o in zip(counts,coordinates,grid,self.offset))
        self.communication={'halo_calls':0,'halo_bytes_sent':0,'scalar_reductions':0}
        self._exchange_workspace=None
        EXCHANGE=c.CFUNCTYPE(c.c_int,*([c.c_int]*5),c.c_void_p)
        REDUCE=c.CFUNCTYPE(c.c_int,c.c_int,c.c_int,c.c_void_p)
        self._callbacks=(EXCHANGE(self._exchange),REDUCE(self._reduce))

    def _tensor_faces(self, v, mask, waitall, *, defer_each=False):
        # Owned output a needs input b at offsets 0, -b, +a and +a-b.
        # Clear unused ghosts so zero coefficients never multiply stale NaNs.
        for axis in range(3):
            planes = v.swapaxes(0, axis)
            planes[0] = 0.
            planes[-1] = 0.
        comm = self._comm
        async_faces = callable(waitall)
        groups = ((0,), (1,), (2,))
        # Only coupled axes share forwarded edges. For XY+YZ, reversing
        # Y/Z is byte-neutral only when both axes use remote links.
        if async_faces:
            if mask == 3:
                groups = ((0,), (1, 2))
            elif mask == 6:
                groups = ((0, 1), (2,))
            elif mask == 5 and self.grid[1] > 1 and self.grid[2] > 1:
                groups = ((0, 2), (1,))

        def faces(d, peers):
            # One packed message per sign. Forward an edge on the later axis.
            sides = [[], []]
            def part(sign, component, edge=None, index=None):
                key = [slice(1, -1)]*3 + [component]
                if edge is not None:
                    key[2-edge] = index
                key[2-d] = 1 if sign else -2
                src = v[tuple(key)]
                key[2-d] = -1 if sign else 0
                sides[sign].append((src, v[tuple(key)]))

            part(0, d)
            for b in peers:
                part(1, b)
                if b in completed:
                    part(0, d, b, -1)
                    part(1, b, b, 0)
            return sides

        completed = set()
        defer = True
        for group in groups:
            batch = []
            total = 0
            for d in group:
                peers = [b for b in range(3) if b != d and mask & (1 << (d+b-1))]
                if not peers:
                    continue
                sides = faces(d, peers)
                minus, plus = comm.Shift(d, 1)
                if minus == plus == self.rank:
                    for parts in sides:
                        for src, dst in parts:
                            dst[...] = src
                    continue
                n, m = [sum(src.size for src, _ in parts) for parts in sides]
                batch.append((d, minus, plus, sides, n))
                total += n+m
            completed.update(group)
            if not batch:
                continue
            # Reserve disjoint slices before posting. Reuse them after each wait.
            buf = self._exchange_workspace
            if buf is None or buf.size < 2*total:
                buf = self._exchange_workspace = np.empty(2*total)
            requests = []
            offset = 0
            for d, minus, plus, sides, n in batch:
                start = offset
                for parts in sides:
                    for src, _ in parts:
                        buf[offset:offset+src.size].reshape(src.shape)[:] = src
                        offset += src.size
                high, low = buf[start:start+n], buf[start+n:offset]
                left = buf[total+start:total+start+n]
                right = buf[total+start+n:total+offset]
                if async_faces:
                    requests.extend((comm.Irecv(left, source=minus, tag=2*d),
                                     comm.Irecv(right, source=plus, tag=2*d+1),
                                     comm.Isend(high, dest=plus, tag=2*d),
                                     comm.Isend(low, dest=minus, tag=2*d+1)))
                else:
                    comm.Sendrecv(high, dest=plus, sendtag=2*d, recvbuf=left, source=minus, recvtag=2*d)
                    comm.Sendrecv(low, dest=minus, sendtag=2*d+1, recvbuf=right, source=plus, recvtag=2*d+1)
            if async_faces:
                if defer or defer_each:
                    # A progress driver must drain every subsequent suspension.
                    defer = False
                    yield
                waitall(requests)
            self.communication['halo_bytes_sent'] += total*buf.itemsize
            offset = total
            for _, _, _, sides, _ in batch:
                for parts in sides:
                    for _, dst in parts:
                        dst[...] = buf[offset:offset+dst.size].reshape(dst.shape)
                        offset += dst.size

    def _exchange(self,nx,ny,nz,nc,layout,address):
        if getattr(self, '_coordinate_stopped', False):
            return -1 if layout == 24 else 6
        import ctypes as c
        if layout == 24:
            # Packed LD face. nx is capacity, ny is used length, nz is axis+1.
            try:
                data = np.ctypeslib.as_array(c.cast(address, c.POINTER(c.c_double)), shape=(2*nx,))
                send, receive = data[:ny], data[nx:]
                minus, plus = self._comm.Shift(nz-1, 1)
                dest, source = (plus, minus) if nc else (minus, plus)
                if nz == 3 and nc == 1:
                    self.communication["halo_calls"] += 1
                if dest == source == self.rank:
                    receive[:ny] = send
                    return ny
                status = self._MPI.Status()
                tag = 2*(nz-1)+nc
                self._comm.Sendrecv(send, dest=dest, sendtag=tag, recvbuf=receive,
                                    source=source, recvtag=tag, status=status)
                self.communication['halo_bytes_sent'] += send.nbytes
                return status.Get_count(self._MPI.DOUBLE)
            except Exception as exc:
                self._callback_failure(exc)
                return -1
        compact = 17 <= layout <= 23
        def exchange():
            # Suspend once, after posting the first remote group. Later axes
            # forward its corners and must wait for unpacking. Only packed
            # workspace slices are passed to MPI, never the native field.
            defer = layout in (9, 10, 14)
            def view(pointer,kind):
                if kind==0:
                    a=np.ctypeslib.as_array(c.cast(pointer,c.POINTER(c.c_double)),shape=(nc*nx*ny*nz,))
                    return a.reshape(nz,ny,nx,nc)
                if kind==1:
                    a=np.ctypeslib.as_array(c.cast(pointer,c.POINTER(c.c_double)),shape=(nc*(nx+2)*(ny+2)*(nz+2),))
                    return a.reshape(nc,nz+2,ny+2,nx+2).transpose(1,2,3,0)[1:-1,1:-1,1:-1]
                a=np.ctypeslib.as_array(c.cast(pointer,c.POINTER(c.c_double)),shape=(nc*nx*ny*nz,))
                return a.reshape(nc//3,nz,ny,nx,3).transpose(1,2,3,0,4)
            performance = getattr(self, '_coordinate_stop', None) is not None
            if layout in (7, 8, 9, 10):
                if nc != 12:
                    raise ValueError('expected twelve split field components')
                fields = view(address, 1)
                if performance:
                    fields = fields[..., :6] if layout in (7, 9) else fields[..., 6:]
                arrays = [fields]
            elif layout == 14 or compact:
                if nc != 3:
                    raise ValueError('expected three tensor input components')
                arrays = [view(address, 0)]
            elif layout in (0,1):arrays=[view(address,layout)]
            else:
                pointers=c.cast(address,c.POINTER(c.c_void_p))
                auxiliary = layout in (3, 5)
                arrays = [view(pointers[i], 2 if auxiliary else 0) for i in range(4 if auxiliary else 3)]
            if layout == 6:
                self._add_cp_faces(arrays)
            # Only performance callbacks have a fatal stop handler for partial posts.
            comm = self._comm
            waitall = None
            if (performance and callable(getattr(comm, 'Irecv', None))
                    and callable(getattr(comm, 'Isend', None))):
                request = getattr(getattr(self, '_MPI', None), 'Request', None)
                waitall = getattr(request, 'Waitall', None)
            if compact and performance:
                halo = getattr(self, '_tensor_halo', None)
                lib = getattr(getattr(self, '_local', None), '_lib', None)
                if halo is None and getattr(lib, 'sp_halo_open', None) is not None:
                    halo = _TensorHalo(lib, self._MPI, self._comm, self.core, self.grid)
                    self._tensor_halo = halo
                if halo is None:
                    yield from self._tensor_faces(arrays[0], layout-16, waitall)
                else:
                    yield from halo.exchange(self, layout, nx, ny, nz, address)
                self.communication['halo_calls'] += 1
                return
            # Later sweeps overwrite their own ghost planes. Transfer those
            # edges/corners only on their last sweep. An unswept axis has
            # no ghost planes to omit, even when it has only one cell.
            directions = range(3)
            if layout == 5:
                directions = tuple(d for d, n in enumerate((nx, ny, nz)) if n != self.core[d])
            selection = [slice(None)] * arrays[0].ndim
            if performance:
                for d in directions:
                    selection[2-d] = slice(1, -1)
            for d in directions:
                axis=2-d;minus,plus=self._comm.Shift(d,1)
                selection[axis] = slice(None)
                def face(index):
                    indices = selection.copy()
                    indices[axis] = index
                    return tuple(indices)
                if minus == self.rank and plus == self.rank:
                    # Local periodic faces are disjoint from their owned
                    # sources, even when there is only one owned cell.
                    for array in arrays:
                        array[face(0)] = array[face(-2)]
                        array[face(-1)] = array[face(1)]
                    continue
                shape=(len(arrays),*arrays[0][face(1)].shape)
                count=int(np.prod(shape))
                required=4*count
                workspace=self._exchange_workspace
                if workspace is None or workspace.size<required:
                    workspace=np.empty(required);self._exchange_workspace=workspace
                high=workspace[:count].reshape(shape);low=workspace[count:2*count].reshape(shape)
                for index,a in enumerate(arrays):
                    high[index]=a[face(-2)];low[index]=a[face(1)]
                receive_low=workspace[2*count:3*count].reshape(shape)
                receive_high=workspace[3*count:4*count].reshape(shape)
                if callable(waitall):
                    # Tags distinguish opposite faces even on a two-rank ring.
                    # Drain all four slices before reusing the workspace.
                    requests = []
                    requests.append(comm.Irecv(receive_low, source=minus, tag=2*d))
                    requests.append(comm.Irecv(receive_high, source=plus, tag=2*d+1))
                    requests.append(comm.Isend(high, dest=plus, tag=2*d))
                    requests.append(comm.Isend(low, dest=minus, tag=2*d+1))
                    if defer:
                        defer = False
                        yield
                    waitall(requests)
                else:
                    comm.Sendrecv(high,dest=plus,sendtag=2*d,recvbuf=receive_low,source=minus,recvtag=2*d)
                    comm.Sendrecv(low,dest=minus,sendtag=2*d+1,recvbuf=receive_high,source=plus,recvtag=2*d+1)
                self.communication['halo_bytes_sent']+=high.nbytes+low.nbytes
                for index,a in enumerate(arrays):
                    a[face(0)]=receive_low[index];a[face(-1)]=receive_high[index]
            self.communication['halo_calls']+=1

        try:
            pending = getattr(self, '_pending_field_exchange', None)
            if layout in (11, 12, 15):
                if pending is None or pending[0] != (layout, nx, ny, nz, nc, address):
                    raise RuntimeError('unmatched field halo completion')
                scheduled = pending[1]
                next(scheduled, None)
                self._pending_field_exchange = None
            else:
                if pending is not None:
                    raise RuntimeError('field halo workspace still in use')
                if layout == 13:
                    # Tensor input reconstructed from synchronized E or already exchanged.
                    # Checked mode repeats the normal three-component exchange.
                    if nc != 3:
                        raise ValueError('expected three synchronized E components')
                    if getattr(self, '_coordinate_stop', None) is not None:
                        return 0
                    layout = 0
                scheduled = exchange()
                next(scheduled, None)
                if layout in (9, 10, 14) or compact:
                    # Checked, blocking and local exchanges already finished.
                    finish = 15 if layout == 14 or compact else layout+2
                    self._pending_field_exchange = ((finish, nx, ny, nz, nc, address), scheduled)
            return 0
        except Exception as exc:
            return self._callback_failure(exc)

    def _add_cp_faces(self, arrays):
        # An owned edge gets contributions from its own cell and the next
        # cell along that component's axis. The latter has already summed
        # its poles into the low ghost face. Other components and transverse
        # ghost rows do not contribute to the receiving rank's owned edges.
        for direction in range(3):
            axis = 2 - direction
            outgoing = [slice(1, -1)] * 3 + [direction]
            outgoing[axis] = 0
            owned_high = outgoing.copy()
            owned_high[axis] = -2
            face = tuple(outgoing)
            edge = tuple(owned_high)
            if self.grid[direction] == 1:
                for array in arrays:
                    array[edge] += array[face]
                continue
            minus, plus = self._comm.Shift(direction, 1)
            shape = (len(arrays), *arrays[0][face].shape)
            count = len(arrays) * arrays[0][face].size
            workspace = self._exchange_workspace
            if workspace is None or workspace.size < 2 * count:
                workspace = np.empty(2 * count)
                self._exchange_workspace = workspace
            send = workspace[:count].reshape(shape)
            receive = workspace[count:2 * count].reshape(shape)
            for index, array in enumerate(arrays):
                send[index] = array[face]
            tag = 6 + direction
            self._comm.Sendrecv(send, dest=minus, sendtag=tag, recvbuf=receive, source=plus, recvtag=tag)
            self.communication['halo_bytes_sent'] += send.nbytes
            for index, array in enumerate(arrays):
                array[edge] += receive[index]

    def _callback_failure(self, exc):
        self._callback_error = f'{type(exc).__name__}: {exc}'
        stop = getattr(self, '_coordinate_stop', None)
        if stop is not None:
            # Exceptions must not unwind across a ctypes callback boundary.
            try:
                stop(self._callback_error)
            except BaseException:
                pass
        return 6

    def _reduce(self,n,operation,address):
        if getattr(self, '_coordinate_stopped', False):
            return 6
        import ctypes as c
        try:
            values=np.ctypeslib.as_array(c.cast(address,c.POINTER(c.c_double)),shape=(n,))
            # nonuniform_parallel.f90 uses (1,1) exclusively for parallel_status.
            # Leave the Fortran word unchanged on success. Numerical dots use (n,0), n=1..3.
            if operation == 1 and n == 1 and getattr(self, '_coordinate_stop', None) is not None:
                self._coordinate_checks += 1
                status = values[0]
                if status != 0:
                    return self._callback_failure(RuntimeFailure(
                        f'check={self._coordinate_checks} parallel_status={status:g}'))
                return 0
            self._comm.Allreduce(self._MPI.IN_PLACE,values,op=self._MPI.SUM if operation==0 else self._MPI.MAX)
            self.communication['scalar_reductions']+=1
            return 0
        except Exception as exc:
            return self._callback_failure(exc)

    def _install_wave(self,wave):
        import ctypes as c
        model=self.calculation
        if not isinstance(model,FDTD) or model.boundaries.faces!=('pml',)*6:
            raise InputError('coordinate TF/SF requires an in-memory six-PML model')
        if any(not isinstance(v,(LDModelConfig,Dielectric)) for v in model.materials):
            raise InputError('coordinate TF/SF supports isotropic dielectric and LD only')
        if np.any(model.source.profile) or np.any(model.source.samples):
            raise InputError('use zero CurrentSource for coordinate TF/SF')
        faces=model.geometry.grid.cell_faces
        m=wave.margin
        for d,x in enumerate(faces):
            left,right=model.pml_thickness[d]
            if len(x)<2*m+3 or x[m-2]-x[0]<left or x[-1]-x[-m+1]<right:
                raise InputError('leave two clear cells between TF/SF and PML')
            ids=np.moveaxis(model.material_ids,3-d,0)
            if np.any(ids[:m+2]) or np.any(ids[-m-2:]):
                raise InputError('leave two vacuum cells inside each TF/SF face')
        p=wave.pulse
        t=model.dt*np.arange(1,model.steps+1)-p.start
        angle=np.pi*t/p.duration
        phase=p.omega*(t-p.duration/2)+2*np.pi*p.cep
        drive=p.amplitude*np.where((t>=0)&(t<=p.duration),
            np.sin(angle)**2*np.cos(phase)+np.pi/(p.duration*p.omega)*np.sin(2*angle)*np.sin(phase),0.)
        pol=np.asarray(p.polarization,dtype=np.float64)
        width=np.diff(faces[wave.axis])
        ng=np.asarray(model.geometry.grid.counts,dtype=np.int32)
        off=np.asarray(self.offset,dtype=np.int32)
        fn=self._local._lib.sp_grid_tfsf
        fn.argtypes=[c.c_void_p]*3+[c.c_int]*3+[c.c_void_p]*2+[c.c_int,c.c_void_p]
        fn.restype=c.c_int
        self._local._check(fn(self._local._handle,ng.ctypes.data,off.ctypes.data,wave.axis+1,wave.direction,
                              m,pol.ctypes.data,width.ctypes.data,model.steps,drive.ctypes.data))
        self._local._tfsf=wave

    def _require_restartable(self):
        if getattr(self,'_tfsf',None) is not None:
            raise InputError('coordinate TF/SF does not support checkpoints')

    def _initialize_local(self):
        import ctypes as c
        from ._material_handles import default_kernel_api
        calculation=self.calculation;lib=default_kernel_api().library
        axes=[np.ascontiguousarray(v,dtype=np.float64) for v in calculation.geometry.grid.cell_faces]
        counts=np.asarray(calculation.geometry.grid.counts,dtype=np.int32)
        offset=np.asarray(self.offset,dtype=np.int32);core=np.asarray(self.core,dtype=np.int32)
        probe=np.asarray([max(1,min(len(v)-1,int(np.searchsorted(v,p,side='right'))))
                          for v,p in zip(axes,calculation.observations[0])],dtype=np.int32)
        coordinates=[np.empty(v+3) for v in core];info=np.empty(7,dtype=np.int32)
        layout=lib.sp_grid_tile_axes;layout.argtypes=[c.c_void_p]*11;layout.restype=c.c_int
        FDTDState._check(layout(counts.ctypes.data,offset.ctypes.data,core.ctypes.data,
                                *(v.ctypes.data for v in axes),probe.ctypes.data,
                                *(v.ctypes.data for v in coordinates),info.ctypes.data))
        local=FDTDState.__new__(FDTDState);local._lib=lib;local._handle=c.c_void_p();self._local=local
        self._configure_tile(coordinates,np.empty((0,)),info)
        local._allocate(local.calculation)
        nm,poles,arrays,profile,thickness,cp=local._material_parameters()
        # Material presence is input metadata. Avoid a full-grid temporary mask/list.
        used=calculation._material_presence(nm)
        create=lib.sp_grid_session_create_tile;create.restype=c.c_int
        create.argtypes=lib.sp_grid_session_create.argtypes[:-6]+[c.c_void_p]*9
        tail=()
        if cp is not None:
            create=local._cp_entry('sp_grid_session_create_tile_cp',create.argtypes);tail=(cp[0],*(v.ctypes.data for v in cp[1]))
        code=create(*calculation.geometry.grid.counts,calculation.dt,*(v.ctypes.data for v in axes),probe.ctypes.data,
                    nm,poles,arrays[0].size,*(v.ctypes.data for v in arrays),calculation.tensor_rtol,
                    calculation.tensor_maxiter,profile.size,profile.ctypes.data,thickness.ctypes.data,
                    calculation.pml_order,calculation.pml_reflection,used.ctypes.data,offset.ctypes.data,core.ctypes.data,
                    c.byref(local._handle),*(v.ctypes.data for v in local._buffers),local._fields.ctypes.data,*tail)
        if code==5 and cp is not None:
            error=FDTDState._cp_plus_error(lib,calculation.dt,arrays[5],*cp)
            if error is not None:raise error
        local._check(code)
        local._record()

    @property
    def numerical_state_bytes(self):
        """Local Fortran allocation, including its one-cell halo; not total memory."""
        return self._local.numerical_state_bytes

    def _crop(self):
        import ctypes as c
        local=self._local;counts=tuple(v+2 for v in self.core)
        coordinates=[np.empty(v+1) for v in counts];info=np.empty(7,dtype=np.int32)
        off=np.asarray(self.offset,dtype=np.int32);core=np.asarray(self.core,dtype=np.int32)
        fields=np.empty((12,*counts[::-1]))
        fn=local._lib.sp_grid_session_crop;fn.restype=c.c_int;fn.argtypes=[c.c_void_p]*8
        local._check(fn(local._handle,off.ctypes.data,core.ctypes.data,*(v.ctypes.data for v in coordinates),info.ctypes.data,fields.ctypes.data))
        self._configure_tile(coordinates,fields,info)

    def _configure_tile(self,coordinates,fields,info):
        from .geometry import Grid
        local=self._local
        source=self.calculation.source
        ids,profile=self.calculation._read_tile(self.offset,self.core)
        probe=tuple(map(int,info[4:]));observation=tuple(float((v[i-1]+v[i])*.5) for v,i in zip(coordinates,probe))
        grid=Grid.from_local_plan({'schema':'salmonpy.local-grid-plan/1','coordinates':[v.tolist() for v in coordinates]})
        config=FDTD(Geometry(grid),self.calculation.materials,self.calculation.dt,self.calculation.steps,
                    material_ids=ids,source=CurrentSource(profile,source.samples),observations=(observation,),
                    **{name:getattr(self.calculation,name) for name in _COORDINATE_SETTINGS})
        local.calculation=config;local.probe_index=tuple(v-1 for v in probe);local._shape=fields.shape;local._fields=fields

    def _attach(self, *, local=None):
        import ctypes as c
        local = self._local if local is None else local
        counts=np.asarray(self.calculation.geometry.grid.counts,dtype=np.int32)
        offset=np.asarray(self.offset,dtype=np.int32);core=np.asarray(self.core,dtype=np.int32)
        probe=[max(0,min(len(v)-2,int(np.searchsorted(v,p,side='right'))-1)) for v,p in zip(
            self.calculation.geometry.grid.cell_faces,self.calculation.observations[0])]
        self.probe_index=tuple(probe)
        self.probe_owner=all(o<=i<o+n for o,i,n in zip(self.offset,probe,self.core))
        fn = local._lib.sp_grid_session_attach
        # Negotiate phase tags only for globally periodic grids. Older kernels
        # and hosts continue to use the original full-field callback.
        if all(face == 'periodic' for face in self.calculation.boundaries.faces):
            fn = getattr(local._lib, 'sp_grid_session_attach_eh', fn)
            fn = getattr(local._lib, 'sp_grid_session_attach_overlap', fn)
            fn = getattr(local._lib, 'sp_grid_session_attach_reuse', fn)
            fn = getattr(local._lib, 'sp_grid_session_attach_tensor', fn)
            fn = getattr(local._lib, 'sp_grid_session_attach_compact', fn)
        fn.restype=c.c_int
        fn.argtypes=[c.c_void_p]*4+[c.c_int,c.c_void_p,c.c_void_p]
        local._check(fn(local._handle,counts.ctypes.data,offset.ctypes.data,core.ctypes.data,
                              int(self.probe_owner),*self._callbacks))
        local._mpi_descriptor={'grid':list(self.grid),'offset':list(self.offset),'core':list(self.core),
                                     'global_counts':counts.tolist()}

    def _record(self):
        # Local numerical integrals are evaluated by Fortran over owned cells.
        rows=[v.copy() for v in self._local._buffers]
        rows[0][0]=0.
        maxima=np.array([rows[0][8],rows[0][9],rows[2][4],rows[3][6]])
        rows[0][8:10]=0.;rows[2][4]=0.;rows[3][6]=0.
        data=np.concatenate(rows);summed=np.empty_like(data) if self.rank==0 else None
        reduced=np.empty_like(maxima) if self.rank==0 else None
        self._comm.Reduce(data,summed,op=self._MPI.SUM,root=0)
        self._comm.Reduce(maxima,reduced,op=self._MPI.MAX,root=0)
        if self.rank==0:
            blocks=np.split(summed,[10,21,26]);blocks[0][0]=self.time
            blocks[0][8:10]=reduced[:2];blocks[2][4]=reduced[2];blocks[3][6]=reduced[3]
            for history,row in zip(self._global_histories,blocks):history.append(row)

    @property
    def step_number(self):return self._local.step_number
    @property
    def time(self):return self.step_number*self.calculation.dt
    @property
    def local_fields_split(self):
        data=self._local._fields[:,1:-1,1:-1,1:-1].copy();data.flags.writeable=False;return data

    def sample_fields(self,positions=None,*,root=0,consumer=None):
        """Collective sparse observation: root supplies (n,3) positions, receives E/H.

        No full field is gathered. Each point uses its owning cell and local halo.
        """
        points=None;requests=None;error=None
        if self.rank==root:
            try:
                points=FDTDState._sample_points(positions,self.calculation.geometry.grid)
                owners=np.zeros(len(points),dtype=np.int64)
                for d,axis in enumerate(self.calculation.geometry.grid.cell_faces):
                    cells=np.clip(np.searchsorted(axis,points[:,d],side='right')-1,0,len(axis)-2)
                    coordinate=(self.grid[d]*(cells+1)-1)//(len(axis)-1)
                    owners=owners*self.grid[d]+coordinate
                requests=[]
                for rank in range(self.size):
                    indices=np.flatnonzero(owners==rank)
                    requests.append((indices,points[indices],None))
            except Exception as exc:
                error=f'{type(exc).__name__}: {exc}'
                requests=[(None,None,error)]*self.size
        indices,local_points,error=self._comm.scatter(requests,root=root)
        if error:raise InputError(error)
        error=None;part=None
        try:
            values=self._local.sample_fields(local_points)
            part=(indices,values['E'],values['H'])
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        parts=self._comm.gather((part,error),root=root)
        result=None;error=None
        if self.rank==root:
            try:
                error=next((v[1] for v in parts if v[1]),None)
                if error:raise InputError(error)
                electric=np.empty_like(points);magnetic=np.empty_like(points);coverage=np.zeros(len(points),dtype=np.int32)
                for (indices,e,h),_ in parts:
                    electric[indices]=e;magnetic[indices]=h;coverage[indices]+=1
                if np.any(coverage!=1):raise InputError('sampling ownership must cover every point exactly once')
                result=FDTDState._sample_result(points,electric,magnetic,self.step_number,self.calculation.dt)
                if consumer is not None:result=consumer(result)
            except Exception as exc:
                from .errors import NumericalError
                kind=('input' if isinstance(exc,(ValueError,TypeError)) else
                      'numerical' if isinstance(exc,NumericalError) else 'runtime')
                error=(kind,str(exc))
        error=self._comm.bcast(error,root=root)
        if error:
            from .errors import NumericalError
            raise {'input':InputError,'numerical':NumericalError,'runtime':RuntimeFailure}[error[0]](error[1])
        return result

    def gather_fields(self,*,root=0):
        """Explicit collective; only root receives the full (12,nz,ny,nx) array."""
        parts=self._comm.gather((self.offset,self.core,self.local_fields_split),root=root)
        if self.rank!=root:return None
        data=np.empty((12,*self.calculation.geometry.grid.counts[::-1]))
        for offset,core,values in parts:
            i,j,k=offset;nx,ny,nz=core;data[:,k:k+nz,j:j+ny,i:i+nx]=values
        data.flags.writeable=False;return data

    @property
    def work_balance_history(self):
        """Reporting-rank LD/CP work balance; no additional collective."""
        if self.rank != 0:
            raise InputError('global MPI diagnostics are available on reporting rank0')
        blocks = [np.asarray(block) for block in self._global_histories]
        values = np.column_stack((blocks[3][:, 0], blocks[1][:, 3],
                                  blocks[2][:, 0], blocks[3][:, 4]))
        return coordinate_work_balance(blocks[0][:, 0], values)

    @property
    def energy_balance_applicable(self):
        """False for critical-point materials or TF/SF (identical on every rank)."""
        return self._local.energy_balance_applicable

    def _history(self,index):
        if self.rank!=0:raise InputError('global MPI diagnostics are available on reporting rank0')
        return self._local._mark_energy_balance(np.asarray(self._global_histories[index]),index)
    @property
    def history(self):return self._history(0)
    @property
    def material_history(self):return self._history(1)
    @property
    def source_history(self):return self._history(2)
    @property
    def balance_history(self):return self._history(3)

    def dipole_current(self,position,old_dipole,new_dipole,*,dt):
        """Prepare this rank's current tile, including shared halo samples."""
        return self._local._dipole_current(position,old_dipole,new_dipole,dt=dt,
            global_grid=self.calculation.geometry.grid,offset=np.asarray(self.offset)-1)

    def step(self,*,current=None):
        error=None
        if current is not None:
            from .field_input import _real
            try:current=_real(current,(3,*self._local.calculation.geometry.grid.counts[::-1]),'local Yee current density')
            except Exception as exc:error=str(exc)
        # A rank without an external source must join the same admission decision.
        self._agree(self._comm,error)
        self._local.step(current=current);self._record()

    @property
    def checkpoint_capability(self):
        self._require_restartable()
        from .checkpointing import CheckpointCapability
        from ._material_handles import default_kernel_api
        identity=hashlib.sha256((default_kernel_api().sha256+self.calculation._coordinate_fingerprint()).encode()).hexdigest()
        return CheckpointCapability('salmonpy.coordinate-fdtd-mpi-direct/2',('save','restore'),self.grid,identity)

    def save_checkpoint(self,directory):
        """Collectively save each owned tile; shared directory must be new."""
        self._require_restartable()
        import tempfile
        from .preparation import _hash,_publish_stage
        from ._material_handles import default_kernel_api
        dest=Path(directory).expanduser().absolute();stage=None;temporary=None;error=None
        requests=self._comm.allgather((str(dest),self.step_number))
        self._agree(self._comm,None if all(v==requests[0] for v in requests) else 'checkpoint path/step must match')
        if self.rank==0:
            try:
                if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
                dest.parent.mkdir(parents=True,exist_ok=True)
                temporary=tempfile.TemporaryDirectory(prefix='.mpi-fdtd-checkpoint-',dir=dest.parent)
                stage=temporary.name
            except Exception as exc:error=str(exc)
        stage,error=self._comm.bcast((stage,error),root=0)
        if error:raise InputError(error)
        record=None;error=None
        try:
            child=Path(stage)/f'rank-{self.rank:06d}'
            self._local.save_checkpoint(child)
            digest,size=_hash(child/'checkpoint.json')
            record={'rank':self.rank,'offset':list(self.offset),'core':list(self.core),
                    'manifest':{'sha256':digest,'size':size}}
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        records=self._comm.allgather((record,error));error=next((v[1] for v in records if v[1]),None)
        if self.rank==0:
            try:
                if error:raise InputError(error)
                stage=Path(stage)
                self.calculation._write_coordinate_input(stage/'input.json')
                np.savez(stage/'observations.npz',**_storable_histories(self._global_histories,
                                                                         self._local.energy_balance_applicable))
                files={}
                for name in ('input.json','observations.npz',*_COORDINATE_ARRAYS):
                    digest,size=_hash(stage/name);files[name]={'sha256':digest,'size':size}
                metadata={'schema':'salmonpy.coordinate-fdtd-mpi-direct/2','grid':list(self.grid),
                          'step_number':self.step_number,'kernel_sha256':default_kernel_api().sha256,
                          'files':files,'ranks':[v[0] for v in records],
                          'restart_method':'direct-array-load','replayed_steps':0}
                (stage/'checkpoint.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
                _publish_stage(stage,dest)
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
            finally:
                if temporary is not None:temporary.cleanup()
        error=self._comm.bcast(error,root=0)
        if error:raise InputError(error)
        return dest

    @classmethod
    def from_checkpoint(cls,directory,*,comm,grid=None):
        """Collective direct read, optionally changing the Cartesian process grid; no replay."""
        from .preparation import _hash
        from ._material_handles import default_kernel_api
        directory=Path(directory).expanduser().absolute();metadata=None;text=None;error=None
        if comm.rank==0:
            try:
                metadata=json.loads((directory/'checkpoint.json').read_text(encoding='utf-8'))
                if metadata.get('schema')!='salmonpy.coordinate-fdtd-mpi-direct/2':raise InputError('unsupported MPI FDTD format')
                if metadata.get('kernel_sha256')!=default_kernel_api().sha256:raise InputError('matching calculation library required')
                if set(metadata.get('files',{}))!={'input.json','observations.npz',*_COORDINATE_ARRAYS}:raise InputError('invalid MPI checkpoint inventory')
                for name in ('input.json','observations.npz'):
                    record=metadata['files'][name]
                    digest,size=_hash(directory/name)
                    if record!={'sha256':digest,'size':size}:raise InputError('MPI checkpoint checksum mismatch: '+name)
                prepared=PreparedFDTD.from_input(directory/'input.json')
                if any(metadata['files'][name]!=prepared._data['arrays'][name] for name in _COORDINATE_ARRAYS):
                    raise InputError('MPI input array inventory differs')
                text=prepared._packet()
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        metadata,text,error=comm.bcast((metadata,text,error),root=0)
        if error:raise InputError(error)
        # Reuse input validation without every rank reading the shared global file.
        calculation=PreparedFDTD._from_packet(text)
        result=cls.__new__(cls);result._setup(calculation,comm,tuple(metadata['grid']) if grid is None else grid)
        result._global_histories=[[],[],[],[]];error=None
        try:
            step=metadata['step_number']
            if type(step) is not int or not 0<=step<=calculation.steps:raise InputError('invalid MPI saved step')
            records=metadata['ranks'];old_grid=tuple(metadata['grid'])
            import math
            if len(old_grid)!=3 or any(type(v) is not int or v<1 for v in old_grid) or len(records)!=math.prod(old_grid):
                raise InputError('invalid saved MPI rank grid')
            counts=calculation.geometry.grid.counts
            for rank,record in enumerate(records):
                coordinates=(rank//(old_grid[1]*old_grid[2]),(rank//old_grid[2])%old_grid[1],rank%old_grid[2])
                offset=[n*q//p for n,q,p in zip(counts,coordinates,old_grid)]
                core=[n*(q+1)//p-o for n,q,p,o in zip(counts,coordinates,old_grid,offset)]
                if record['rank']!=rank or record['offset']!=offset or record['core']!=core or any(v<1 for v in core):
                    raise InputError('invalid saved MPI spatial ownership')
            if result.grid==old_grid:
                record=records[result.rank];child=directory/f'rank-{result.rank:06d}'
                digest,size=_hash(child/'checkpoint.json')
                if record['manifest']!={'sha256':digest,'size':size}:raise InputError('MPI rank manifest checksum mismatch')
                result._local=FDTDState._load_checkpoint(child,allow_mpi=True)
                expected={'grid':list(result.grid),'offset':list(result.offset),'core':list(result.core),
                          'global_counts':list(counts)}
                if result._local.step_number!=step or result._local._mpi_descriptor!=expected:
                    raise InputError('MPI local step or tile layout differs')
                result._attach()
            if result.rank==0:
                result._global_histories=_read_coordinate_histories(directory,step,mpi=True,
                    energy_applicable=not calculation._cp_materials_metadata())
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        try:result._agree(result._comm,error)
        except BaseException:
            result.close();raise
        if result.grid!=tuple(metadata['grid']):
            last=[v[-1] for v in result._global_histories] if result.rank==0 else None
            last=result._comm.bcast(last,root=0);error=None
            try:result._repartition(directory,metadata,last)
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
            try:result._agree(result._comm,error)
            except BaseException:
                result.close();raise
        return result

    def _repartition(self,directory,metadata,last,*,load_source=None,attach=True):
        """Transport saved owned cells in Fortran; retain only one source tile at a time."""
        import ctypes as c
        from .preparation import _hash
        counts=np.asarray(self.calculation.geometry.grid.counts,dtype=np.int32)
        offset=np.asarray(self.offset,dtype=np.int32);core=np.asarray(self.core,dtype=np.int32)
        coordinates=[np.empty(v+3) for v in self.core]
        axes=[np.ascontiguousarray(v,dtype=np.float64) for v in self.calculation.geometry.grid.cell_faces]
        probe=np.asarray([max(1,min(len(v)-1,int(np.searchsorted(v,p,side='right'))))
                          for v,p in zip(axes,self.calculation.observations[0])],dtype=np.int32)
        target_handle=c.c_void_p();info=np.empty(7,dtype=np.int32)
        fields=np.empty((12,*(v+2 for v in self.core[::-1])))
        for record in metadata['ranks']:
            oldoff=np.asarray(record['offset'],dtype=np.int32);oldcore=np.asarray(record['core'],dtype=np.int32)
            # Integer ownership mapping only; floating-point field transport is Fortran.
            overlaps=all(any(o<=((n+self.offset[d]-1)%int(counts[d]))<o+l for n in range(self.core[d]+2))
                         for d,(o,l) in enumerate(zip(oldoff,oldcore)))
            if not overlaps:continue
            child=directory/f"rank-{record['rank']:06d}"
            if load_source is None:
                digest,size=_hash(child/'checkpoint.json')
                if record['manifest']!={'sha256':digest,'size':size}:
                    raise InputError('MPI rank manifest checksum mismatch')
                source_context=FDTDState._load_checkpoint(child,allow_mpi=True)
            else:
                source_context=load_source(record)
            with source_context as source:
                expected={'grid':metadata['grid'],'offset':record['offset'],'core':record['core'],
                          'global_counts':counts.tolist()}
                if source.step_number!=metadata['step_number'] or source._mpi_descriptor!=expected:
                    raise InputError('MPI source tile step/ownership differs')
                lib=source._lib
                if not target_handle:
                    begin=lib.sp_grid_retile_begin;begin.restype=c.c_int;begin.argtypes=[c.c_void_p]*12
                    source._check(begin(source._handle,counts.ctypes.data,offset.ctypes.data,core.ctypes.data,
                                        *(v.ctypes.data for v in axes),probe.ctypes.data,c.byref(target_handle),
                                        *(v.ctypes.data for v in coordinates)))
                    # Own the candidate immediately, so later failures close it safely.
                    local=FDTDState.__new__(FDTDState);local._lib=lib;local._handle=target_handle;self._local=local
                    info[:3]=core+2;info[3]=metadata['step_number'];info[4:]=np.maximum(2,np.minimum(core+1,probe-offset+1))
                    self._configure_tile(coordinates,fields,info)
                    config=local.calculation
                    try:local._allocate(config)
                    finally:local._handle=target_handle
                put=lib.sp_grid_retile_put;put.restype=c.c_int;put.argtypes=[c.c_void_p]*6
                source._check(put(target_handle,source._handle,counts.ctypes.data,offset.ctypes.data,
                                  oldoff.ctypes.data,oldcore.ctypes.data))
        if self._local is None:raise InputError('no saved cells overlap the requested MPI tile')
        local=self._local;rows=[np.ascontiguousarray(v,dtype=np.float64) for v in last]
        finish=local._lib.sp_grid_retile_finish;finish.restype=c.c_int
        finish.argtypes=[c.c_void_p,c.c_int]+[c.c_void_p]*6
        local._check(finish(target_handle,int(self.rank==0),*(v.ctypes.data for v in rows),info.ctypes.data,local._fields.ctypes.data))
        if tuple(info[:3])!=tuple(core+2) or info[3]!=metadata['step_number']:
            raise InputError('MPI migrated tile dimensions/step differ')
        local.step_number=int(info[3])
        local._histories=[]
        for index,(row,buffer) in enumerate(zip(rows,local._buffers)):
            if self.rank==0:
                history=[v.copy() for v in self._global_histories[index]];buffer[:]=row
            else:
                # Standalone MPI reads the global history only on rank zero.
                count = local.step_number + 1 if attach else len(self._global_histories[index])
                history=[np.zeros(len(row)) for _ in range(count)];buffer[:]=0.
            local._histories.append(history)
        if attach:
            self._attach()
        self.restart={'repartitioned':True,'saved_grid':metadata['grid'],'grid':list(self.grid),'replayed_steps':0}

    def restore_checkpoint(self,directory):
        """Collectively publish a fully read candidate; failures preserve the originals."""
        self._require_restartable()
        import ctypes as c
        candidate=type(self).from_checkpoint(directory,comm=self._parent,grid=self.grid)
        error=None
        try:
            if self.calculation._coordinate_fingerprint()!=candidate.calculation._coordinate_fingerprint():
                raise InputError('MPI checkpoint belongs to different input/source')
            # Rebind to the eventual owner before publication. No callback executes here.
            EXCHANGE=c.CFUNCTYPE(c.c_int,*([c.c_int]*5),c.c_void_p)
            REDUCE=c.CFUNCTYPE(c.c_int,c.c_int,c.c_int,c.c_void_p)
            candidate._callbacks=(EXCHANGE(self._exchange),REDUCE(self._reduce))
            candidate._attach()
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        try:self._agree(candidate._comm,error)
        except BaseException:
            candidate.close();raise
        self.close()
        self.__dict__=candidate.__dict__.copy()
        candidate._tensor_halo = None
        candidate._local=None;candidate._comm=None;candidate._callbacks=()

    def close(self):
        halo = getattr(self, '_tensor_halo', None)
        if halo is not None:
            halo.close()
            self._tensor_halo = None
        if self._local is not None:self._local.close()
        if self._comm is not None:self._comm.Free();self._comm=None
        self._callbacks=();self._exchange_workspace=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

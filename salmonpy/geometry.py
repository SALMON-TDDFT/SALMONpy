"""Material-grid previews for isolated, unrotated SALMON FDTD geometries."""
from .errors import InputError, InputTypeError
from dataclasses import dataclass
import numpy as np
from .ld import _array


def vector(value,name,positive=False):
    a=_array(value,name,(3,))
    if positive and np.any(a<=0): raise InputError(f'{name} must be positive')
    return tuple(map(float,a))


@dataclass(frozen=True,slots=True)
class Grid:
    counts: tuple
    spacing: tuple
    cell_faces: tuple | None = None

    def __post_init__(self):
        n=np.asarray(self.counts)
        if n.shape!=(3,) or n.dtype.kind not in 'iu' or np.any(n<2):
            raise InputError('counts must be three integers >= 2')
        object.__setattr__(self,'counts',tuple(map(int,n)))
        object.__setattr__(self,'spacing',vector(self.spacing,'spacing',True))
        if self.cell_faces is not None:
            faces=tuple(tuple(map(float,v)) for v in self.cell_faces)
            if len(faces)!=3 or any(len(v)!=n+1 or not np.isfinite(v).all() or np.any(np.diff(v)<=0) for v,n in zip(faces,self.counts)):
                raise InputError('cell faces must be finite increasing coordinate vectors matching counts')
            object.__setattr__(self,'cell_faces',faces)

    @classmethod
    def from_local_plan(cls, plan):
        """Own the cell faces of a prepared local grid; never start a calculation."""
        if not isinstance(plan,dict) or plan.get('schema')!='salmonpy.local-grid-plan/1':
            raise InputError('a local-grid plan is required')
        faces=tuple(tuple(map(float,v)) for v in plan['coordinates'])
        return cls(tuple(len(v)-1 for v in faces),tuple(min(np.diff(v)) for v in faces),faces)

    @property
    def coordinates(self):
        if self.cell_faces is not None:
            return tuple((np.asarray(v[:-1])+np.asarray(v[1:]))*.5 for v in self.cell_faces)
        return tuple((np.arange(n)-(n-1)/2)*d for n,d in zip(self.counts,self.spacing))

    @property
    def size(self):
        if self.cell_faces is not None:return tuple(v[-1]-v[0] for v in self.cell_faces)
        return tuple(n*d for n,d in zip(self.counts,self.spacing))


@dataclass(frozen=True,slots=True)
class Shape:
    kind: str
    size: tuple
    center: tuple=(0.,0.,0.)
    material: int=1

    def __post_init__(self):
        if self.kind not in ('box','ellipsoid'): raise InputError('kind must be box or ellipsoid')
        object.__setattr__(self,'size',vector(self.size,'size',True))
        object.__setattr__(self,'center',vector(self.center,'center'))
        if isinstance(self.material,bool) or not isinstance(self.material,(int,np.integer)) or self.material<1:
            raise InputError('material must be a positive integer')
        object.__setattr__(self,'material',int(self.material))


@dataclass(frozen=True,slots=True)
class Geometry:
    grid: Grid
    shapes: tuple=()

    def __post_init__(self):
        if not isinstance(self.grid,Grid): raise InputTypeError('grid must be Grid')
        shapes=tuple(self.shapes)
        if len(shapes)>1000 or any(not isinstance(s,Shape) for s in shapes):
            raise InputError('up to 1000 Shape objects are supported')
        object.__setattr__(self,'shapes',shapes)

    def material_ids(self):
        """Return (nx,ny,nz) IDs; later shapes overwrite earlier ones as in SALMON."""
        return self._material_grid()

    def _material_grid(self, *, locations='centers', axes=None):
        """Shared rasterizer for center IDs, Yee IDs, or a regional occupancy flag."""
        import ctypes as c
        from ._material_handles import default_kernel_api
        layout = {'centers': 0, 'yee': 1, 'occupied': 2}[locations]
        if axes is None:
            axes = self.grid.cell_faces if layout == 1 else self.grid.coordinates
        axes = [np.ascontiguousarray(v, dtype=np.float64) for v in axes]
        counts = tuple(len(v) - int(layout == 1) for v in axes)
        shape = {0: counts, 1: (3, *counts[::-1]), 2: (1,)}[layout]
        dtype = np.int64 if layout == 1 else np.int32
        if not self.shapes:
            return np.zeros(shape, dtype=dtype)
        if layout == 0 and any(s.material > np.iinfo(np.int32).max for s in self.shapes):
            raise OverflowError('material ID exceeds int32 preview storage')
        kinds = np.array([s.kind == 'ellipsoid' for s in self.shapes], dtype=np.int32)
        materials = np.array([s.material for s in self.shapes], dtype=np.int64)
        centers = np.array([s.center for s in self.shapes])
        sizes = np.array([s.size for s in self.shapes])
        result = np.empty(shape, dtype=dtype)
        api = default_kernel_api()
        api.bind({'sp_shape_grid': [c.c_int] * 5 + [c.c_void_p] * 8}, c.c_int)
        api.call('sp_shape_grid', *counts, len(self.shapes), layout,
                 *(v.ctypes.data for v in (*axes, kinds, materials, centers, sizes, result)))
        return result

    def slice(self,axis,index):
        if axis not in (0,1,2): raise InputError('axis must be 0,1,2')
        return np.take(self.material_ids(),index,axis=axis)

    def boundary_contacts(self,faces):
        """Return PML face names containing matter; current SALMON uses 8 cells."""
        found=[]
        if len(faces)!=6: raise InputError('six boundary faces are required')
        coordinates=self.grid.coordinates
        for i,face in enumerate(faces):
            if face!='pml': continue
            axis=i//2
            if self.grid.counts[axis]<19: raise InputError('PML with clear interfaces needs at least 19 cells along its axis')
            axes=list(coordinates);axes[axis]=axes[axis][:9] if i%2==0 else axes[axis][-9:]
            if self._material_grid(axes=axes,locations='occupied')[0]: found.append(('x-','x+','y-','y+','z-','z+')[i])
        return tuple(found)


def plan_local_grid(bounds, fine_bounds, *, fine_spacing, coarse_spacing, max_growth=1.1, reference_grid=None):
    """Prepare graded Cartesian coordinates in bohr; never start a solver.

    bounds/fine_bounds are [lower_xyz, upper_xyz]. Spacings are positive triples.
    The requested fine box is protected by one extra target fine cell per side.
    With reference_grid, retain its fine-box faces and one bracketing cell per
    side exactly; Fortran prepares only the two outer pieces of each axis.
    Without a reference, Fortran equidistributes inverse spacing, retaining exact outer endpoints and
    avoiding a short leftover cell. Growth1 produces a uniform fine grid.
    Use Grid.from_local_plan with FDTD.new_state for serial E/H updates. The
    separate SALMON executable still takes uniform-grid namelists. The returned vacuum CFL value is a bound,
    not a selected dt or a tensor/dispersive-material stability certificate.
    """
    import ctypes as c
    from .errors import NumericalError, RuntimeFailure
    from .ld import _positive
    from ._material_handles import default_kernel_api
    outer=_array(bounds,'bounds',(2,3));inner=_array(fine_bounds,'fine_bounds',(2,3))
    fine=vector(fine_spacing,'fine_spacing',True);coarse=vector(coarse_spacing,'coarse_spacing',True)
    growth=_positive(max_growth,'max_growth')
    if growth<1:raise InputError('max_growth must be at least one')
    if np.any(outer[0]>=outer[1]) or np.any(inner[0]>=inner[1]):raise InputError('lower bounds must precede upper bounds')
    if np.any(inner[0]<outer[0]) or np.any(inner[1]>outer[1]):raise InputError('fine box must lie inside outer bounds')
    if any(a>b for a,b in zip(fine,coarse)):raise InputError('fine spacing must not exceed coarse spacing')
    lib=default_kernel_api().library
    try:
        axis=lib.sp_local_grid_axis;cfl=lib.sp_local_grid_cfl
    except AttributeError as exc:
        raise RuntimeFailure('local-grid preparation kernel unavailable; install a matching wheel or explicitly rebuild kernels') from exc
    axis.argtypes=[c.c_double]*7+[c.c_int,c.c_void_p,c.c_void_p,c.c_void_p];axis.restype=c.c_int
    cfl.argtypes=[c.c_void_p,c.c_double,c.c_void_p];cfl.restype=c.c_int
    def checked(code):
        if code==1:raise InputError('grid geometry or axis count is not representable')
        if code==4:raise NumericalError('grid coordinates or spacing cannot be resolved in float64')
        if code:raise RuntimeFailure('local-grid preparation failed: '+str(code))
    def prepare_axis(values):
        count=c.c_int();info=np.empty(5);query=np.empty((1,3))
        checked(axis(*values,0,c.byref(count),query.ctypes.data,info.ctypes.data))
        data=np.empty((count.value,3));capacity=count.value
        checked(axis(*values,capacity,c.byref(count),data.ctypes.data,info.ctypes.data))
        return data,info
    reference=None
    if reference_grid is not None:
        if not isinstance(reference_grid,dict) or any(k not in reference_grid for k in ('coordinates','bounds','fine_bounds','fine_spacing_requested','coarse_spacing_requested','max_growth_requested','cell_widths','cell_centers','fine_plateau_bounds')):
            raise InputError('reference_grid must be a complete plan_local_grid result')
        reference=Grid.from_local_plan(reference_grid)
        if reference_grid.get('bounds')!=outer.tolist() or reference_grid.get('fine_bounds')!=inner.tolist():
            raise InputError('reference grid must have the same outer and fine bounds')
        if reference_grid.get('fine_spacing_requested')!=list(fine):
            raise InputError('reference grid must have the same requested fine spacing')
    coordinates=[];widths=[];centers=[];stats=[]
    for d in range(3):
        if reference is None:
            data,info=prepare_axis((outer[0,d],outer[1,d],inner[0,d],inner[1,d],fine[d],coarse[d],growth))
        else:
            x=np.asarray(reference.cell_faces[d]);n=len(x)
            w=_array(reference_grid['cell_widths'][d],'reference cell widths',(n-1,))
            mid=_array(reference_grid['cell_centers'][d],'reference cell centers',(n-1,))
            if not np.array_equal(np.diff(x),w) or not np.allclose(mid,x[:-1]+.5*w,rtol=0,atol=8*np.finfo(float).eps*max(1.,float(np.max(np.abs(x))))):
                raise InputError('reference widths/centers must describe its coordinate faces')
            first=max(0,int(np.searchsorted(x,inner[0,d],side='right'))-2)
            last=min(n-1,int(np.searchsorted(x,inner[1,d],side='left'))+1)
            unchanged=(coarse[d]==reference_grid['coarse_spacing_requested'][d] and
                       growth==reference_grid['max_growth_requested'])
            if unchanged:first,last=0,n-1
            core=np.column_stack((x[:-1],w,mid))[first:last]
            left=np.array([[x[first],0.,0.]])
            right=np.array([[x[last],0.,0.]])
            if first>0:
                h=min(coarse[d],w[first]*growth)
                left,_=prepare_axis((outer[0,d],x[first],max(outer[0,d],x[first]-.5*h),x[first],h,coarse[d],growth))
            if last<n-1:
                h=min(coarse[d],w[last-1]*growth)
                right,_=prepare_axis((x[last],outer[1,d],x[last],min(outer[1,d],x[last]+.5*h),h,coarse[d],growth))
            # Join prepared input arrays once; time updates remain in Fortran.
            data=np.concatenate((left[:-1],core,right),axis=0)
            actual=np.diff(data[:,0])
            if not np.array_equal(actual,data[:-1,1]):
                raise InputError('prepared outer pieces do not join the retained reference faces')
            ratio=float(np.maximum(actual[1:]/actual[:-1],actual[:-1]/actual[1:]).max())
            if ratio>growth*(1+1e-12) or float(actual.max())>coarse[d]*(1+1e-12):
                raise InputError('requested growth/coarse width cannot join this fixed fine grid')
            info=np.array([actual.min(),actual.max(),ratio,
                           reference_grid['fine_plateau_bounds'][0][d],
                           reference_grid['fine_plateau_bounds'][1][d]])
        coordinates.append(data[:,0].tolist());widths.append(data[:-1,1].tolist());centers.append(data[:-1,2].tolist());stats.append(info)
    minimum=np.ascontiguousarray([s[0] for s in stats]);dt=c.c_double()
    checked(cfl(minimum.ctypes.data,137.035999084,c.byref(dt)))
    return dict(schema='salmonpy.local-grid-plan/1',uniform_solver_namelist_ready=False,fdtd_state_ready=True,length_unit='bohr',
                bounds=outer.tolist(),fine_bounds=inner.tolist(),fine_spacing_requested=list(fine),
                coarse_spacing_requested=list(coarse),max_growth_requested=growth,
                fine_coordinates_fixed=reference is not None,
                coordinates=coordinates,cell_widths=widths,cell_centers=centers,
                cell_counts=[len(w) for w in widths],minimum_spacing=minimum.tolist(),
                maximum_spacing=[float(s[1]) for s in stats],maximum_growth=[float(s[2]) for s in stats],
                fine_plateau_bounds=[[float(s[3]) for s in stats],[float(s[4]) for s in stats]],
                vacuum_cfl_dt_au=dt.value,
                caveats=['preparation only; use coordinate-grid FDTD states; the separate executable uses uniform grids',
                         'CFL bound uses vacuum; material/tensor stability requires separate assessment',
                         'growth and padding do not certify near-field convergence',
                         'Cartesian coordinate planes extend beyond the fine box',
                         'source and PML alignment must be handled by the receiving solver'])

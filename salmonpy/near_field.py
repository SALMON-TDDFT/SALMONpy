"""Prescribed molecular fields from collocated spatial E/H samples.

Numerical fitting, solid harmonics, derivatives and residuals run in Fortran.
Prescribed/streamed grid input data and stateless electric response maps are provided here.
These maps do not by themselves run a live molecular/FDTD feedback driver.
"""
from dataclasses import dataclass, field
import ctypes as c
from pathlib import Path
import warnings
import numpy as np
from .errors import InputError, NumericalError, RuntimeFailure
from .field_input import _real
from .field_sampling import SampledField
from .sbe import _integer

__all__=['ElectricPotentialSeries','NearFieldSeries','NearFieldFrame','couple_path_samples','GridFieldSeries','FDTDFieldStream','FDTDMolecularState','MolecularFieldTransfer','MolecularInterval']


def _uniform_sample_steps(times):
    """Validate intervals, allowing endpoint-subtraction roundoff only.

    Callers already require finite, increasing times from zero. Retain the
    relative dt tolerance and add one representable increment per endpoint;
    a long n*dt clock must not fail solely because large timestamps are rounded.
    This does not alter timestamps or resample fields.
    """
    roundoff = np.spacing(np.abs(times[1:])) + np.spacing(np.abs(times[:-1]))
    return np.all(np.abs(np.diff(times)-times[1]) <= 1e-12*times[1]+roundoff)


def _kernel(name):
    from ._material_handles import default_kernel_api
    api=default_kernel_api()
    try:
        probe=api.library.sp_solid_protocol;probe.argtypes=[];probe.restype=c.c_int
        if probe()!=1:raise RuntimeFailure('unsupported spherical-harmonic kernel protocol')
        if name.startswith('sp_near_'):
            near=api.library.sp_near_protocol;near.argtypes=[];near.restype=c.c_int
            if near()!=3:raise RuntimeFailure('radial-complete near-field kernel protocol 3 required')
        if name.startswith('sp_grid_'):
            grid=api.library.sp_grid_protocol;grid.argtypes=[];grid.restype=c.c_int
            if grid()!=1:raise RuntimeFailure('direct grid-field kernel protocol 1 required')
        if name.startswith('sp_mc_'):
            protocol=api.library.sp_mc_protocol;protocol.argtypes=[];protocol.restype=c.c_int
            if protocol()!=1:raise RuntimeFailure('molecular coupling protocol 1 required')
        fn=getattr(api.library,name)
    except AttributeError as exc:
        raise RuntimeFailure('install or explicitly build calculation library with spherical-harmonic support') from exc
    fn.restype=c.c_int
    signatures={'sp_solid_fit':[c.c_int,c.c_int]+[c.c_void_p]*3+[c.c_double]+[c.c_void_p]*2,
                'sp_solid_evaluate':[c.c_int,c.c_int]+[c.c_void_p]*2+[c.c_double]+[c.c_void_p]*3,
                'sp_molecular_select':[c.c_void_p]*3,
                'sp_molecular_interval_field':[c.c_void_p]*3,
                'sp_near_fit':[c.c_int,c.c_int]+[c.c_void_p]*3+[c.c_int,c.c_int]+[c.c_void_p]*3,
                'sp_near_evaluate':[c.c_int,c.c_int]+[c.c_void_p]*8,
                'sp_near_couple_samples':[c.c_int]+[c.c_void_p]*7,
                'sp_grid_fields':[c.c_int]+[c.c_void_p]*9,
                'sp_grid_potentials':[c.c_int]+[c.c_void_p]*9,
                'sp_grid_pack':[c.c_int]+[c.c_void_p]*6,
                'sp_grid_average':[c.c_int]+[c.c_void_p]*3,
                'sp_grid_electric_response':[c.c_int,c.c_int]+[c.c_void_p]*9+[c.c_double,c.c_void_p],
                'sp_grid_difference':[c.c_int]+[c.c_void_p]*3,
                'sp_grid_magnetization_current':[c.c_void_p]*4,
                'sp_grid_current_sum':[c.c_int]+[c.c_void_p]*3}
    signatures.update({
      'sp_mc_create':[c.c_void_p]*6+[c.c_double,c.c_int,c.c_int,c.c_int,c.c_void_p],
      'sp_mc_checkpoint':[c.c_void_p,c.c_char_p,c.c_int],
      'sp_mc_close':[c.c_void_p], 'sp_mc_reference':[c.c_void_p]*2,
      'sp_mc_begin':[c.c_void_p]*5, 'sp_mc_source':[c.c_void_p]*2,
      'sp_mc_optical':[c.c_void_p,c.c_int,c.c_void_p,c.c_void_p],
      'sp_mc_result':[c.c_void_p]*6, 'sp_mc_pull':[c.c_void_p]*4,
      'sp_mc_predict':[c.c_int]+[c.c_void_p]*3,
      'sp_mc_refine':[c.c_int]+[c.c_void_p]*3+[c.c_double]*3+[c.c_void_p]*3,
      'sp_mc_gap':[c.c_void_p]*6})
    fn.argtypes=signatures[name]
    return fn


def _ptr(value):return value.ctypes.data_as(c.c_void_p)


def _check(status):
    if status==1:raise InputError('invalid or rank-deficient electric-field expansion samples')
    if status==4:raise NumericalError('nonfinite spherical-harmonic arithmetic')
    if status:raise RuntimeFailure('spherical-harmonic allocation failed')


@dataclass(frozen=True,slots=True,eq=False)
class ElectricPotentialSeries:
    """Real orthonormal Ylm, l=1..lmax, ordered l then m=-l..l.

    V_e=sum c_lm (r/radius)^l Y_lm, E=grad V_e; no constant potential.
    Coefficients are in Hartree, positions/radius in bohr, time in atomic units.
    This regular expansion assumes no external sources inside the fitting region.
    """
    center: object
    radius: float
    lmax: int
    times: object
    coefficients: object
    relative_residual: object
    field_component: str = "total"

    def __post_init__(self):
        if self.field_component not in ('total','difference'):raise InputError('invalid field component')
        center=_real(self.center,(3,),'expansion center')
        radius=float(_real(self.radius,(),'expansion radius'))
        if radius<=0:raise InputError('positive expansion radius required')
        lmax=_integer(self.lmax,'lmax',1,8)
        times=np.asarray(self.times)
        if times.ndim!=1 or len(times)<2:raise InputError('at least two sample times required')
        times=_real(times,times.shape,'expansion times')
        if times[0]!=0. or np.any(np.diff(times)<=0):raise InputError('expansion times must start at zero and increase')
        if not _uniform_sample_steps(times):raise InputError('uniform sample timestep required')
        coefficients=_real(self.coefficients,(len(times),lmax*(lmax+2)),'expansion coefficients')
        residual=_real(self.relative_residual,(len(times),),'relative field residual')
        if np.any(residual<0):raise InputError('nonnegative field residual required')
        for key,value in (('center',center),('radius',radius),('lmax',lmax),('times',times),
                          ('coefficients',coefficients),('relative_residual',residual)):
            object.__setattr__(self,key,value)

    @classmethod
    def from_samples(cls,samples,*,center,radius,lmax=2,residual_warning=.05,reference=None):
        """Fit E sampled at common positions/times; pass field.sample_fields()['E'].

        Component-specific Yee locations must be aligned before constructing the
        SampledField. No interface extrapolation or missing resolution is inferred.
        An explicit reference subtracts aligned E samples in Fortran, for example
        a vacuum run with the same incident source. Large residuals warn and remain available to the caller; they do not stop fitting.
        """
        if not isinstance(samples,SampledField) or samples.quantity!='E' or samples.unit!='E:au' or samples.position_unit!='bohr':
            raise InputError('collocated E:au samples with bohr positions required')
        if reference is not None:
            if (not isinstance(reference,SampledField) or reference.quantity!='E' or
                    reference.unit!=samples.unit or reference.position_unit!=samples.position_unit or
                    not np.array_equal(reference.positions,samples.positions) or
                    not np.array_equal(reference.times,samples.times)):
                raise InputError('reference must have the same E units, positions and times')
        lmax=_integer(lmax,'lmax',1,8);origin=_real(center,(3,),'expansion center')
        radius=float(_real(radius,(),'expansion radius'))
        if radius<=0:raise InputError('positive expansion radius required')
        residual_warning=float(_real(residual_warning,(),'residual warning threshold'))
        if residual_warning<0:raise InputError('nonnegative residual warning threshold required')
        points=np.ascontiguousarray(samples.positions);coeff=np.empty((len(samples.times),lmax*(lmax+2)));residual=np.empty(len(samples.times))
        fn=_kernel('sp_solid_fit')
        for i,frame in enumerate(samples.values):
            field=np.ascontiguousarray(frame);stats=np.zeros(2)
            if reference is not None:
                selected=np.empty_like(field);subtract=_kernel('sp_molecular_select')
                for j in range(len(points)):
                    _check(subtract(_ptr(field[j]),_ptr(reference.values[i,j]),_ptr(selected[j])))
                field=selected
            _check(fn(len(points),lmax,_ptr(points),_ptr(field),_ptr(origin),radius,_ptr(coeff[i]),_ptr(stats)))
            residual[i]=stats[0]
        result=cls(origin,radius,lmax,samples.times,coeff,residual,"difference" if reference is not None else "total")
        if np.any(residual>residual_warning):
            warnings.warn('electric-field expansion residual exceeds threshold; inspect spatial resolution, expansion order and non-potential field components',UserWarning,stacklevel=2)
        return result

    def _evaluate(self,positions,step_index):
        step_index=_integer(step_index,'step_index',0,len(self.times)-1)
        points=np.asarray(positions)
        if points.ndim!=2 or points.shape[1]!=3 or not len(points):raise InputError('positions[N,3] required')
        points=np.ascontiguousarray(_real(points,points.shape,'positions'))
        potential=np.empty(len(points));electric=np.empty((len(points),3))
        _check(_kernel('sp_solid_evaluate')(len(points),self.lmax,_ptr(points),_ptr(self.center),self.radius,
                                           _ptr(self.coefficients[step_index]),_ptr(potential),_ptr(electric)))
        potential.flags.writeable=False;electric.flags.writeable=False
        return potential,electric

    def potential(self,positions,*,step_index):return self._evaluate(positions,step_index)[0]
    def electric_field(self,positions,*,step_index):return self._evaluate(positions,step_index)[1]

    def write(self,path):
        """Write an explicit immutable TDDFT input; never overwrite or launch a solver.

        The saved history must cover indices 0..max_steps+1. No interpolation is
        performed. Keep the file in the GS/RT input bundle as salmonpy-ylm.dat.
        """
        path=Path(path)
        with path.open('x',encoding='ascii') as stream:
            stream.write('SALMONPY_SOLID_FIELD_V1\n')
            stream.write(f'{self.lmax} {len(self.times)}\n')
            stream.write(' '.join(format(float(v),'.17e') for v in (*self.center,self.radius,self.times[1]))+'\n')
            for row in self.coefficients:stream.write(' '.join(format(float(v),'.17e') for v in row)+'\n')
            stream.write('# field_component='+self.field_component+'\n')
        return path


@dataclass(frozen=True, slots=True, eq=False)
class NearFieldSeries:
    """Spatial E/H in molecular vacuum, including radial solid-harmonic terms.

    Arrays are [time,(L+1)*(L+2)*(L+3)//6,xyz]. Order: total degree d=0..L,
    angular l=d,d-2,..., then m=-l..l; basis (r/radius)^d Y_lm. E and H use Gaussian atomic units;
    H=B in the vacuum region occupied by the molecule. No spin coupling implied.
    Optional decay_vector (inverse bohr) multiplies the basis by exp(-decay dot (r-center)).
    Center, radius, order and decay are fixed at fitting and retained in direct checkpoints.
    """
    center: object
    radius: float
    lmax: int
    times: object
    E_coefficients: object
    H_coefficients: object
    relative_residual: object = None
    decay_vector: object = (0., 0., 0.)

    def __post_init__(self):
        center = _real(self.center, (3,), 'near-field expansion center')
        decay = _real(self.decay_vector, (3,), 'decay vector in inverse bohr')
        radius = float(_real(self.radius, (), 'near-field radius'))
        if radius <= 0:
            raise InputError('positive near-field radius required')
        lmax = _integer(self.lmax, 'lmax', 0, 8)
        times = np.asarray(self.times)
        if times.ndim != 1 or len(times) < 2:
            raise InputError('at least two near-field sample times required')
        times = _real(times, times.shape, 'near-field times')
        if times[0] != 0. or np.any(np.diff(times) <= 0):
            raise InputError('near-field times must start at zero and increase')
        if not _uniform_sample_steps(times):
            raise InputError('uniform near-field timestep required')
        shape = (len(times), ((lmax+1)*(lmax+2)*(lmax+3)//6), 3)
        ce = _real(self.E_coefficients, shape, 'electric Ylm coefficients')
        ch = _real(self.H_coefficients, shape, 'magnetic Ylm coefficients')
        residual = self.relative_residual
        if residual is not None:
            residual = _real(residual, (len(times), 2), 'E/H relative residual')
            if np.any(residual < 0):
                raise InputError('nonnegative E/H residuals required')
        for key, value in (('center', center), ('radius', radius), ('lmax', lmax),
                           ('times', times), ('E_coefficients', ce), ('H_coefficients', ch),
                           ('relative_residual', residual), ('decay_vector', decay)):
            object.__setattr__(self, key, value)

    @classmethod
    def from_samples(cls, E, H, *, center=None, radius=None, lmax=1, residual_warning=.05, decay_vector=(0.,0.,0.)):
        """Fit collocated E/H; explicit center is recommended for a molecule.

        If omitted, center is the sample centroid and radius the farthest sample
        distance, both calculated in Fortran during the first fit. The same
        geometry is used for every subsequent frame. A fixed decay_vector in inverse bohr
        enables an exponential envelope; it is supplied, never inferred automatically. No field is discarded.
        """
        if (not isinstance(E, SampledField) or not isinstance(H, SampledField)
                or E.quantity != 'E' or H.quantity != 'H'
                or E.unit != 'E:au' or H.unit != 'H:au'
                or E.position_unit != 'bohr' or H.position_unit != 'bohr'
                or not np.array_equal(E.positions, H.positions)
                or not np.array_equal(E.times, H.times)):
            raise InputError('collocated E:au/H:au with matching bohr positions and times required')
        lmax = _integer(lmax, 'lmax', 0, 8)
        geometry = np.zeros(7)
        geometry[4:] = _real(decay_vector, (3,), 'decay vector in inverse bohr')
        if center is not None:
            geometry[:3] = _real(center, (3,), 'near-field center')
        if radius is not None:
            geometry[3] = float(_real(radius, (), 'near-field radius'))
            if geometry[3] <= 0:
                raise InputError('positive near-field radius required')
        warning = float(_real(residual_warning, (), 'residual warning threshold'))
        if warning < 0:
            raise InputError('nonnegative residual warning threshold required')
        points = np.ascontiguousarray(E.positions)
        ce = np.empty((len(E.times), ((lmax+1)*(lmax+2)*(lmax+3)//6), 3))
        ch = np.empty_like(ce)
        residual = np.empty((len(E.times), 2))
        fn = _kernel('sp_near_fit')
        for i in range(len(E.times)):
            fields = np.stack((E.values[i], H.values[i]))
            _check(fn(len(points), lmax, _ptr(points), _ptr(fields), _ptr(geometry),
                      int(i == 0 and center is None), int(i == 0 and radius is None),
                      _ptr(ce[i]), _ptr(ch[i]), _ptr(residual[i])))
        result = cls(geometry[:3], geometry[3], lmax, E.times, ce, ch, residual, geometry[4:])
        if np.any(residual > warning):
            warnings.warn('E/H Ylm fit residual exceeds threshold; inspect sampling and expansion order',
                          UserWarning, stacklevel=2)
        return result

    @classmethod
    def from_yee_samples(cls, E, H_left, H_right, **options):
        """Fortran-average H at n-1/2 and n+1/2 onto E at n, then fit.

        The caller supplies both brackets, including the initial condition.
        No missing endpoint is guessed or extrapolated.
        """
        if not isinstance(E,SampledField) or E.quantity!='E':
            raise InputError('electric samples required')
        for H in (H_left, H_right):
            if (not isinstance(H, SampledField) or H.quantity != 'H' or H.unit != 'H:au'
                    or H.position_unit != 'bohr' or not np.array_equal(E.positions, H.positions)
                    or len(H.times) != len(E.times)):
                raise InputError('matching magnetic half-step samples required')
        if (np.any(H_left.times >= E.times) or np.any(H_right.times <= E.times)
                or not np.allclose(.5*(H_left.times+H_right.times), E.times, rtol=1.e-12, atol=1.e-15)):
            raise InputError('H samples must bracket each E time symmetrically')
        values = np.empty_like(E.values)
        fn = _kernel('sp_molecular_interval_field')
        for i in range(len(E.times)):
            for j in range(len(E.positions)):
                _check(fn(_ptr(H_left.values[i,j]), _ptr(H_right.values[i,j]), _ptr(values[i,j])))
        H = SampledField('H', E.times, E.positions, values, 'H:au')
        return cls.from_samples(E, H, **options)

    def frame(self, step_index):
        step_index = _integer(step_index, 'step_index', 0, len(self.times)-1)
        return NearFieldFrame(self.center, self.radius, self.lmax, step_index,
                              self.times[step_index], self.E_coefficients[step_index], self.H_coefficients[step_index],
                              None if self.relative_residual is None else self.relative_residual[step_index], self.decay_vector)

    def _evaluate(self, positions, step_index):
        step_index = _integer(step_index, 'step_index', 0, len(self.times) - 1)
        points = np.asarray(positions)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise InputError('positions[N,3] required')
        points = np.ascontiguousarray(_real(points, points.shape, 'near-field probe positions'))
        geometry = np.array([*self.center, self.radius, *self.decay_vector])
        E = np.empty((len(points), 3)); H = np.empty_like(E)
        scalar = np.empty(len(points)); vector = np.empty_like(E)
        _check(_kernel('sp_near_evaluate')(len(points), self.lmax, _ptr(points), _ptr(geometry),
                    _ptr(self.E_coefficients[step_index]), _ptr(self.H_coefficients[step_index]),
                    _ptr(E), _ptr(H), _ptr(scalar), _ptr(vector)))
        for value in (E, H, scalar, vector):
            value.flags.writeable = False
        return E, H, scalar, vector

    def fields(self, positions, *, step_index):
        return self._evaluate(positions, step_index)[:2]

    def potentials(self, positions, *, step_index):
        """Return electron scalar energy and A/c in the radial multipolar gauge."""
        return self._evaluate(positions, step_index)[2:]

    def write(self, path):
        """Prepare salmonpy-near-eh.dat without launching or overwriting a calculation."""
        path = Path(path)
        with path.open('x', encoding='ascii') as stream:
            stream.write('SALMONPY_NEAR_EH_V3\n')
            stream.write(f'{self.lmax} {len(self.times)}\n')
            stream.write(' '.join(format(float(v), '.17e') for v in
                                  (*self.center, self.radius, *self.decay_vector, self.times[1])) + '\n')
            stream.write('E:au H:au bohr atomic_time vacuum\n')
            for ce, ch in zip(self.E_coefficients, self.H_coefficients):
                stream.write(' '.join(format(float(v), '.17e') for v in
                                      (*ce.ravel(), *ch.ravel())) + '\n')
        return path


@dataclass(frozen=True, slots=True, eq=False)
class NearFieldFrame:
    """One spatial E/H coefficient frame, bound to center and field step number."""
    center: object
    radius: float
    lmax: int
    step_index: int
    time: float
    E_coefficients: object
    H_coefficients: object
    relative_residual: object = None
    decay_vector: object = (0., 0., 0.)

    def __post_init__(self):
        lmax = _integer(self.lmax, 'lmax', 0, 8)
        center = _real(self.center, (3,), 'near-field center')
        decay = _real(self.decay_vector, (3,), 'decay vector in inverse bohr')
        radius = float(_real(self.radius, (), 'near-field radius'))
        time = float(_real(self.time, (), 'near-field time'))
        step = _integer(self.step_index, 'step_index', 0, 2**31-2)
        if radius <= 0 or time < 0:
            raise InputError('positive radius and nonnegative time required')
        shape = (((lmax+1)*(lmax+2)*(lmax+3)//6), 3)
        ce = _real(self.E_coefficients, shape, 'electric Ylm coefficients')
        ch = _real(self.H_coefficients, shape, 'magnetic Ylm coefficients')
        residual=None if self.relative_residual is None else _real(self.relative_residual,(2,),'E/H residual')
        if residual is not None and np.any(residual<0):raise InputError('nonnegative E/H residual required')
        object.__setattr__(self,'relative_residual',residual)
        for key, value in (('center',center),('radius',radius),('lmax',lmax),('step_index',step),
                           ('time',time),('E_coefficients',ce),('H_coefficients',ch),('decay_vector',decay)):
            object.__setattr__(self,key,value)

    def write_live_input(self,path,*,max_steps,dt):
        """Prepare an initial held-field template for subsequent step_near_field calls.

        No future field is predicted. Supply both coefficient frames at each
        update. Calling ordinary step instead would retain the held template.
        """
        if self.step_index!=0 or self.time!=0.:
            raise InputError('live input starts from field step0')
        max_steps=_integer(max_steps,'max_steps',1,2**31-3)
        dt=float(_real(dt,(),'dt'))
        if dt<=0:raise InputError('positive dt required')
        path=Path(path)
        row=' '.join(format(float(v),'.17e') for v in (*self.E_coefficients.ravel(),*self.H_coefficients.ravel()))+'\n'
        with path.open('x',encoding='ascii') as stream:
            stream.write('SALMONPY_NEAR_EH_V3\n')
            stream.write(f'{self.lmax} {max_steps+2}\n')
            stream.write(' '.join(format(float(v),'.17e') for v in (*self.center,self.radius,*self.decay_vector,dt))+'\n')
            stream.write('E:au H:au bohr atomic_time vacuum\n')
            for _ in range(max_steps+2):stream.write(row)
        return path

    @classmethod
    def from_samples(cls,E,H,*,step_index,center,radius,lmax=1,residual_warning=.05,decay_vector=(0.,0.,0.)):
        """Fit one collocated E/H frame using the already chosen model center."""
        if (not isinstance(E,SampledField) or not isinstance(H,SampledField)
                or len(E.times)!=1 or not np.array_equal(E.times,H.times)
                or E.quantity!='E' or H.quantity!='H' or E.unit!='E:au' or H.unit!='H:au'
                or E.position_unit!='bohr' or H.position_unit!='bohr'
                or not np.array_equal(E.positions,H.positions)):
            raise InputError('one collocated E/H frame required')
        lmax=_integer(lmax,'lmax',0,8)
        geometry=np.array([*_real(center,(3,),'near-field center'),float(_real(radius,(),'radius')),
            *_real(decay_vector,(3,),'decay vector in inverse bohr')])
        ce=np.empty((((lmax+1)*(lmax+2)*(lmax+3)//6),3));ch=np.empty_like(ce);residual=np.empty(2)
        points=np.ascontiguousarray(E.positions);fields=np.stack((E.values[0],H.values[0]))
        _check(_kernel('sp_near_fit')(len(points),lmax,_ptr(points),_ptr(fields),_ptr(geometry),0,0,
                                    _ptr(ce),_ptr(ch),_ptr(residual)))
        threshold=float(_real(residual_warning,(),'residual warning threshold'))
        if threshold<0:raise InputError('nonnegative residual warning threshold required')
        if np.any(residual>threshold):warnings.warn('E/H Ylm fit residual exceeds threshold',UserWarning,stacklevel=2)
        return cls(geometry[:3],geometry[3],lmax,step_index,E.times[0],ce,ch,residual,geometry[4:])


def couple_path_samples(displacement, parameters, weights, E, H):
    """Integrate a supplied field along center+s*displacement, in Fortran.

    displacement: bohr[3]; parameters and quadrature weights: dimensionless[N].
    E/H: collocated samples[N,3] in E:au/H:au, molecular vacuum (B=H).
    Returns electron scalar energy (Hartree) and readonly A/c[3]. The provider
    chooses quadrature nodes/weights and checks convergence; no interpolation,
    field representation, time evolution or accuracy certification is implied.
    """
    r=_real(displacement,(3,),'path displacement in bohr')
    samples=np.asarray(parameters)
    if samples.ndim!=1 or len(samples)==0:raise InputError('nonempty path parameters[N] required')
    samples=_real(samples,samples.shape,'path parameters')
    weights=_real(weights,samples.shape,'path quadrature weights')
    electric=_real(E,(len(samples),3),'path E samples')
    magnetic=_real(H,(len(samples),3),'path H samples')
    scalar=np.empty(1);vector=np.empty(3)
    status=_kernel('sp_near_couple_samples')(len(samples),_ptr(r),_ptr(samples),_ptr(weights),
        _ptr(electric),_ptr(magnetic),_ptr(scalar),_ptr(vector))
    if status==1:raise InputError('path parameters must lie in [0,1] and quadrature weights must be nonnegative')
    if status==4:raise NumericalError('nonfinite molecular path-coupling arithmetic')
    if status:raise RuntimeFailure('molecular path coupling failed')
    vector.flags.writeable=False
    return float(scalar[0]),vector


def _grid_check(status):
    if status==1:raise InputError('invalid Cartesian grid or requested path outside the available E/H grid; supply a covering patch')
    if status==4:raise NumericalError('nonfinite Cartesian field interpolation or path integral')
    if status:raise RuntimeFailure('Cartesian field allocation or evaluation failed')


def _grid_center_h(times,left_times,right_times,left,right):
    times=np.asarray(times)
    if times.ndim!=1 or len(times)==0:raise InputError('grid-field times[T] required')
    times=_real(times,times.shape,'E times')
    lt=_real(left_times,times.shape,'left magnetic times');rt=_real(right_times,times.shape,'right magnetic times')
    if (np.any(lt>=times) or np.any(rt<=times) or not np.allclose(.5*(lt+rt),times,rtol=1e-12,atol=1e-15)):
        raise InputError('H samples must bracket E times symmetrically')
    left=np.asarray(left)
    if left.ndim<2 or left.shape[0]!=len(times) or left.shape[-1]!=3:
        raise InputError('magnetic samples[time,...,3] required')
    left=_real(left,left.shape,'left H samples');right=_real(right,left.shape,'right H samples')
    centered=np.empty_like(left)
    _grid_check(_kernel('sp_grid_average')(_integer(centered.size,'field value count',1,2**31-1),
        _ptr(left),_ptr(right),_ptr(centered)))
    return centered


@dataclass(frozen=True,slots=True,eq=False)
class GridFieldSeries:
    """Prepared direct-grid E/H history; no multipole or exponential fit.

    E/H[time,z,y,x,component] in atomic units; origin is bohr[3] for collocated
    fields or [E/H,component,axis] for staggered component origins. Spacing is
    bohr[3]. molecule_position is the FDTD position of the molecular integration
    center; center is that same point in TDDFT coordinates. No extrapolation.
    """
    origin: object
    spacing: object
    times: object
    E: object
    H: object
    molecule_position: object = None
    center: object = (0.,0.,0.)
    time_origin: float = 0.
    _frames: object = field(default=None,init=False,repr=False)

    def __post_init__(self):
        times=np.asarray(self.times)
        if times.ndim!=1 or len(times)<2:raise InputError('at least two grid-field times required')
        times=_real(times,times.shape,'grid-field times')
        if times[0]!=0. or np.any(np.diff(times)<=0.) or not _uniform_sample_steps(times):
            raise InputError('uniform grid-field times starting at zero required')
        E=np.asarray(self.E)
        if E.ndim!=5 or E.shape[0]!=len(times) or E.shape[-1]!=3 or min(E.shape[1:4])<2:
            raise InputError('E/H[time,z,y,x,3] with at least two nodes per axis required')
        E=_real(E,E.shape,'grid E:au');H=_real(self.H,E.shape,'grid H:au')
        origin=np.asarray(self.origin)
        if origin.shape==(3,):origin=np.broadcast_to(origin,(2,3,3))
        origin=_real(origin,(2,3,3),'E/H component origins in bohr')
        spacing=_real(self.spacing,(3,),'grid spacing in bohr')
        if np.any(spacing<=0):raise InputError('positive Cartesian grid spacing required')
        center=_real(self.center,(3,),'molecular integration center')
        position=_real(center if self.molecule_position is None else self.molecule_position,(3,),'molecular position in FDTD coordinates')
        time_origin=float(_real(self.time_origin,(),'source time origin in atomic units'))
        for key,value in (('origin',origin),('spacing',spacing),('times',times),('E',E),('H',H),
                          ('center',center),('molecule_position',position),('time_origin',time_origin)):
            object.__setattr__(self,key,value)

    @classmethod
    def _from_pair(cls,template,e0,e1,h0,h1,*,dt,time_origin,checked=True):
        """Owned internal two-frame packet; geometry was validated at preparation."""
        from ._material_handles import kernel_function
        shape=(*template.counts[::-1],3);count=_integer(int(np.prod(shape)),'field value count',1,2**31-1)
        arrays=[]
        for value in (e0,e1,h0,h1):
            raw=np.asarray(value)
            if raw.size!=count or raw.dtype.kind not in 'iuf':raise InputError('grid frame shape/type differs')
            arrays.append(np.ascontiguousarray(raw,dtype=np.float64))
        frames=np.empty((2,2,*shape))
        fn=kernel_function('sp_field_pack_pair',[c.c_int,c.c_int]+[c.c_void_p]*5)
        status=fn(count,int(checked),*(a.ctypes.data for a in arrays),frames.ctypes.data)
        if status==1:raise InputError('complete finite E/H grid frames required')
        if status:raise RuntimeFailure('E/H frame transfer failed: '+str(status))
        # Read-only buffer views prevent setflags(write=True), without copying
        # the owned packet again. No mutable input buffer is retained.
        packed=np.asarray(memoryview(frames).toreadonly())
        result=object.__new__(cls)
        origin=np.asarray(template.origin)
        if origin.shape==(3,):origin=np.broadcast_to(origin,(2,3,3))
        for key,value in (('origin',origin),('spacing',template.spacing),
                          ('times',_real([0.,dt],(2,),'field times')),('E',packed[:,0]),('H',packed[:,1]),
                          ('center',template.center),('molecule_position',template.molecule_position),
                          ('time_origin',float(_real(time_origin,(),'time origin'))),('_frames',packed)):
            object.__setattr__(result,key,value)
        return result

    @property
    def counts(self):return (self.E.shape[3],self.E.shape[2],self.E.shape[1])

    def window(self,*,step_index,dt):
        """Frames n,n+1 for molecular step n-1 -> n; never evolves a solver.

        Source time_origin remains provenance of the complete history. The
        returned pair uses local field-step labels required by step_grid_field.
        No interpolation or resampling of time is implicit.
        """
        n=_integer(step_index,'step_index',1,len(self.times)-2)
        dt=float(_real(dt,(),'dt'))
        if dt<=0 or not np.isclose(self.times[1],dt,rtol=1e-12,atol=0.):
            raise InputError('grid history must contain frames 0..N+1 at the molecular dt')
        return GridFieldSeries(self.origin,self.spacing,[0.,dt],self.E[n:n+2],self.H[n:n+2],
            molecule_position=self.molecule_position,center=self.center,time_origin=n*dt)

    def _evaluate(self,positions,step_index,potentials):
        step=_integer(step_index,'step_index',0,len(self.times)-1)
        points=np.asarray(positions)
        if points.ndim!=2 or points.shape[1]!=3 or len(points)==0:raise InputError('positions[N,3] in TDDFT coordinates required')
        points=_real(points,points.shape,'query positions')
        counts=np.array(self.counts,dtype=np.intc)
        data=self._frames[step] if self._frames is not None else np.stack((self.E[step],self.H[step]))
        first=np.empty(len(points) if potentials else (len(points),3));second=np.empty((len(points),3))
        fn=_kernel('sp_grid_potentials' if potentials else 'sp_grid_fields')
        _grid_check(fn(len(points),_ptr(counts),_ptr(self.origin),_ptr(self.spacing),
            _ptr(self.molecule_position),_ptr(self.center),_ptr(points),_ptr(data),_ptr(first),_ptr(second)))
        first.flags.writeable=False;second.flags.writeable=False
        return first,second

    def fields(self,positions,*,step_index):
        return self._evaluate(positions,step_index,False)

    def potentials(self,positions,*,step_index):
        return self._evaluate(positions,step_index,True)

    def difference(self,reference):
        """Subtract a matching reference in Fortran; no time or space resampling."""
        if not isinstance(reference,GridFieldSeries):raise InputError('GridFieldSeries reference required')
        if (self.counts!=reference.counts or self.time_origin!=reference.time_origin or
            any(not np.array_equal(getattr(self,k),getattr(reference,k)) for k in
                ('origin','spacing','times','molecule_position','center'))):
            raise InputError('grid reference geometry/time labels differ')
        result=[]
        for name in ('E','H'):
            total=getattr(self,name);own=getattr(reference,name);out=np.empty_like(total)
            _grid_check(_kernel('sp_grid_difference')(_integer(total.size,'grid sample count',1,2**31-1),_ptr(total),_ptr(own),_ptr(out)))
            result.append(out)
        return GridFieldSeries(self.origin,self.spacing,self.times,*result,
            molecule_position=self.molecule_position,center=self.center,time_origin=self.time_origin)

    def _charge_response(self,positions,old,new,volume_elements,dt,mode):
        points=np.asarray(positions)
        if points.ndim!=2 or points.shape[1]!=3 or not len(points):
            raise InputError('charge positions[N,3] required in TDDFT coordinates')
        points=_real(points,points.shape,'charge positions')
        old=_real(old,(len(points),),'old signed charge density')
        new=_real(new,(len(points),),'signed charge density')
        volumes=_real(volume_elements,(len(points),),'volume elements in bohr^3')
        if np.any(volumes<0):raise InputError('nonnegative volume elements required')
        dt=float(_real(dt,(),'response dt'))
        if dt<=0:raise InputError('positive response dt required')
        counts=np.array(self.counts,dtype=np.intc)
        result=np.empty(self.E.shape[1:])
        fn=_kernel('sp_grid_electric_response')
        _grid_check(fn(mode,len(points),_ptr(counts),_ptr(self.origin[0]),_ptr(self.spacing),
            _ptr(self.molecule_position),_ptr(self.center),_ptr(points),_ptr(volumes),_ptr(old),_ptr(new),dt,_ptr(result)))
        return _real(result,result.shape,'electric-grid response')

    def charge_polarization(self,positions,charge_density,*,volume_elements):
        """Electric-path transpose P[z,y,x,component] in e/bohr^2.

        Input is signed physical charge density e/bohr^3, not positive electron
        number density. The result belongs on E-component grids, not macro sites.
        This stateless operation does not advance FDTD or a molecular worker.
        """
        return self._charge_response(positions,charge_density,charge_density,volume_elements,1.,0)

    def charge_current(self,positions,old_charge_density,new_charge_density,*,volume_elements,dt):
        """Interval current from signed charge-density change, in atomic units.

        Positions/volumes must be identical at both endpoints. Fixed ionic charges
        cancel in the difference. This is electric polarization current; orbital
        magnetization response and a live FDTD bridge are not included.
        """
        return self._charge_response(positions,old_charge_density,new_charge_density,volume_elements,dt,1)

    def write(self,path,*,streaming=False):
        """Write prepared histories only; never launch TDDFT or overwrite files."""
        if type(streaming) is not bool:raise InputError('streaming must be bool')
        if streaming and len(self.times)!=3:raise InputError('streaming input requires three initial frames')
        path=Path(path)
        with path.open('x',encoding='ascii') as stream:
            stream.write('SALMONPY_NEAR_GRID_STREAM_V1\n' if streaming else 'SALMONPY_NEAR_GRID_V1\n')
            stream.write(' '.join(str(v) for v in (*self.counts,len(self.times)))+'\n')
            stream.write(' '.join(format(float(v),'.17e') for v in (*self.center,*self.molecule_position,self.times[1]))+'\n')
            stream.write(' '.join(format(float(v),'.17e') for v in self.origin.ravel())+'\n')
            stream.write(' '.join(format(float(v),'.17e') for v in self.spacing)+'\n')
            stream.write('E:au H:au bohr atomic_time vacuum\n')
            for E,H in zip(self.E,self.H):
                stream.write(' '.join(format(float(v),'.17e') for v in (*E.ravel(),*H.ravel()))+'\n')
            stream.write('#source_time_origin_au='+format(self.time_origin,'.17e')+'\n')
        return path

    @classmethod
    def from_samples(cls,E,H,*,counts,origin,spacing,molecule_position=None,center=(0.,0.,0.),time_origin=0.):
        """Pack complete collocated Cartesian point samples in Fortran, in any point order."""
        if (not isinstance(E,SampledField) or not isinstance(H,SampledField) or E.quantity!='E' or H.quantity!='H'
                or E.unit!='E:au' or H.unit!='H:au' or E.position_unit!='bohr' or H.position_unit!='bohr'
                or not np.array_equal(E.positions,H.positions) or not np.array_equal(E.times,H.times)):
            raise InputError('collocated E/H samples with matching times/positions in atomic units required')
        if len(counts)!=3:raise InputError('counts[nx,ny,nz] required')
        counts=np.array([_integer(v,'grid count',2,2**31-1) for v in counts],dtype=np.intc)
        origin=_real(origin,(3,),'collocated grid origin');spacing=_real(spacing,(3,),'grid spacing')
        values=np.empty((len(E.times),2,int(counts[2]),int(counts[1]),int(counts[0]),3))
        fn=_kernel('sp_grid_pack')
        for i in range(len(E.times)):
            fields=np.stack((E.values[i],H.values[i]))
            _grid_check(fn(len(E.positions),_ptr(counts),_ptr(origin),_ptr(spacing),_ptr(E.positions),_ptr(fields),_ptr(values[i])))
        return cls(origin,spacing,E.times,values[:,0],values[:,1],molecule_position,center,time_origin)

    @classmethod
    def from_yee_samples(cls,E,H_left,H_right,**options):
        """Fortran-center explicit n-1/2,n+1/2 magnetic brackets, then pack the grid."""
        if not isinstance(E,SampledField) or E.quantity!='E':raise InputError('electric samples required')
        for H in (H_left,H_right):
            if (not isinstance(H,SampledField) or H.quantity!='H' or H.unit!='H:au'
                    or H.position_unit!='bohr' or not np.array_equal(H.positions,E.positions) or len(H.times)!=len(E.times)):
                raise InputError('matching magnetic half-step samples required')
        centered=_grid_center_h(E.times,H_left.times,H_right.times,H_left.values,H_right.values)
        return cls.from_samples(E,SampledField('H',E.times,E.positions,centered,'H:au'),**options)

    @classmethod
    def from_yee_arrays(cls,origin,spacing,times,E,H_left,H_right,*,H_left_times,H_right_times,**options):
        """Center staggered structured H arrays in time, retaining component-specific spatial origins."""
        if np.asarray(E).shape!=np.asarray(H_left).shape:raise InputError('E/H structured shapes must match')
        H=_grid_center_h(times,H_left_times,H_right_times,H_left,H_right)
        return cls(origin,spacing,times,E,H,**options)

class FDTDFieldStream:
    """One-way coordinate FDTD -> molecular grid input, retaining one endpoint.

    The caller advances FDTD. prime reads field step origin+q; step reads
    origin+(n+1)*q and drives molecular target n with grid frames n,n+1.
    q=optical_steps and molecular dt=q*field dt. No molecular current is returned.
    All field ranks call together when comm is supplied; only root owns molecule.
    """
    def __init__(self,template,*,optical_steps=1,field_step_origin=0,comm=None,root=0):
        if not isinstance(template,GridFieldSeries):raise InputError('GridFieldSeries geometry template required')
        if not np.array_equal(template.origin,np.broadcast_to(template.origin[0,0],(2,3,3))):
            raise InputError('use a collocated Cartesian sampling template')
        self.dt=float(template.times[1]);self.optical_steps=_integer(optical_steps,'optical_steps',1,2**31-1)
        self.field_step_origin=_integer(field_step_origin,'field_step_origin',0,2**31-2)
        self.comm=comm;self.root=_integer(root,'root',0,0 if comm is None else comm.size-1)
        self._reporting=comm is None or comm.rank==self.root
        self.origin=template.origin[0,0];self.spacing=template.spacing;self.counts=template.counts
        self.molecule_position=template.molecule_position;self.center=template.center
        self.step_index=0;self.primed=False;self._frame=None
        self._field_identity=None;self._bound_field=None
        self._points=None
        if self._reporting:
            # Sampling locations are input geometry. Interpolation and the
            # molecular path integrals themselves remain in Fortran.
            z,y,x=np.indices(self.counts[::-1])
            self._points=np.column_stack((x.ravel(),y.ravel(),z.ravel()))*self.spacing+self.origin

    def _root_call(self,action):
        value=None;error=None
        if self._reporting:
            try:value=action()
            except Exception as exc:
                if self.comm is None:raise
                error=(type(exc).__name__,str(exc))
        if self.comm is not None:error=self.comm.bcast(error,root=self.root)
        if error:
            kind={'InputError':InputError,'ValueError':InputError,'NumericalError':NumericalError}.get(error[0],RuntimeFailure)
            raise kind(error[1])
        return value

    def _validate_field(self,field,expected):
        if field.step_number!=expected:raise InputError(f'field step must be {expected}; do not replay or relabel frames')
        if not np.isclose(field.calculation.dt*self.optical_steps,self.dt,rtol=1e-12,atol=0.):
            raise InputError('molecular dt must equal optical_steps times field dt')
        identity=self._field_identity if self._bound_field is field else field.calculation._coordinate_fingerprint()
        if self._field_identity is not None and identity!=self._field_identity:
            raise InputError('stream endpoint belongs to different FDTD input')
        return identity

    def _consume(self,field,consumer):
        # MPI transports a single result/error agreement with the sampling data.
        if self.comm is None:return field.sample_fields(self._points,consumer=consumer)
        return field.sample_fields(self._points if self._reporting else None,root=self.root,consumer=consumer)

    def prime(self,field):
        """Read the first endpoint after the caller advances q optical steps."""
        def consume(values):
            if self.primed or self.step_index:raise InputError('stream is already primed; restore its checkpoint instead')
            identity=self._validate_field(field,self.field_step_origin+self.optical_steps)
            return values,identity
        result=self._consume(field,consume)
        if self._reporting:
            values,self._field_identity=result
            self._frame=(values['E'],values['H']);self._bound_field=field
        self.primed=True

    def step(self,molecule,field,*,E_extra=(0.,0.,0.)):
        """Drive one molecular update; a rejected update retains the endpoint.

        On failure keep the FDTD state at its current step and retry this call.
        Backend rejection/recovery follows its own documented state contract.
        """
        n=self.step_index+1
        def consume(values):
            if not self.primed:raise InputError('prime the stream before its first molecular update')
            if molecule.step_index!=self.step_index or not np.isclose(molecule.dt,self.dt,rtol=1e-12,atol=0.):
                raise InputError('molecular step/dt differs from the stream')
            identity=self._validate_field(field,self.field_step_origin+(n+1)*self.optical_steps)
            window=GridFieldSeries._from_pair(self,self._frame[0],values['E'],self._frame[1],values['H'],
                dt=self.dt,time_origin=n*self.dt,checked=getattr(molecule,'execution_mode','checked')=='checked')
            observation=molecule.step_grid_field(window,step_index=n,E_extra=E_extra)
            if molecule.step_index!=n:raise RuntimeFailure('molecular backend returned a different accepted step')
            return observation,values,identity
        result=self._consume(field,consume)
        observation=None
        if self._reporting:
            observation,values,self._field_identity=result
            self._frame=(values['E'],values['H']);self._bound_field=field
        self.step_index=n
        return observation

    def _configuration(self):
        return {'origin':self.origin.tolist(),'spacing':self.spacing.tolist(),'counts':list(self.counts),
                'molecule_position':self.molecule_position.tolist(),'center':self.center.tolist(),
                'dt':self.dt,'optical_steps':self.optical_steps,'field_step_origin':self.field_step_origin}

    def save_checkpoint(self,directory):
        """Save this endpoint only. Save FDTD and molecular states explicitly too."""
        import json,tempfile
        from .preparation import _hash,_publish_stage
        dest=Path(directory).expanduser().absolute()
        def save():
            if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.field-stream-',dir=dest.parent) as temporary:
                stage=Path(temporary)
                frame=self._frame if self.primed else (np.empty((0,3)),np.empty((0,3)))
                np.savez(stage/'endpoint.npz',E=frame[0],H=frame[1])
                digest,size=_hash(stage/'endpoint.npz')
                metadata={'schema':'salmonpy.fdtd-field-stream/1','configuration':self._configuration(),
                          'molecular_step':self.step_index,'primed':self.primed,'field_identity':self._field_identity,
                          'field_step':self.field_step_origin+(self.step_index+1)*self.optical_steps if self.primed else None,
                          'endpoint':{'sha256':digest,'size':size},'replayed_steps':0}
                (stage/'stream.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
                _publish_stage(stage,dest)
        self._root_call(save)
        return dest

    @classmethod
    def from_checkpoint(cls,directory,*,comm=None,root=0):
        """Restore the saved endpoint, without a solver call or propagation."""
        import json
        from .preparation import _hash
        directory=Path(directory).expanduser().absolute();metadata=None;frame=None;error=None
        reporting=comm is None or comm.rank==root
        if reporting:
            try:
                metadata=json.loads((directory/'stream.json').read_text(encoding='utf-8'))
                if metadata.get('schema')!='salmonpy.fdtd-field-stream/1':raise InputError('unsupported FDTD field stream')
                digest,size=_hash(directory/'endpoint.npz')
                if metadata['endpoint']!={'sha256':digest,'size':size}:raise InputError('field-stream endpoint checksum mismatch')
                with np.load(directory/'endpoint.npz',allow_pickle=False) as data:
                    if set(data.files)!={'E','H'}:raise InputError('invalid field-stream endpoint inventory')
                    frame=(data['E'].copy(),data['H'].copy())
            except Exception as exc:
                if comm is None:raise
                error=f'{type(exc).__name__}: {exc}'
        if comm is not None:metadata,error=comm.bcast((metadata,error),root=root)
        if error:raise InputError(error)
        config=metadata['configuration'];counts=config['counts']
        if len(counts)!=3:raise InputError('three stream grid counts required')
        counts=tuple(_integer(v,'stream grid count',2,2**31-1) for v in counts)
        dt=float(_real(config['dt'],(),'molecular dt'))
        shape=(2,*counts[::-1],3)
        template=GridFieldSeries(config['origin'],config['spacing'],[0.,dt],np.zeros(shape),np.zeros(shape),
            molecule_position=config['molecule_position'],center=config['center'])
        result=cls(template,optical_steps=config['optical_steps'],field_step_origin=config['field_step_origin'],comm=comm,root=root)
        def validate():
            if type(metadata['primed']) is not bool:raise InputError('invalid stream priming flag')
            import re
            identity=metadata['field_identity']
            if metadata['primed'] and (not isinstance(identity,str) or re.fullmatch('[0-9a-f]{64}',identity) is None):
                raise InputError('invalid saved FDTD input identity')
            n=_integer(metadata['molecular_step'],'saved molecular step',0,2**31-2)
            if not metadata['primed'] and n:raise InputError('unprimed stream cannot contain molecular updates')
            expected=config['field_step_origin']+(n+1)*config['optical_steps'] if metadata['primed'] else None
            if metadata['field_step']!=expected:raise InputError('saved stream field/molecular steps differ')
            shape=(int(np.prod(counts)),3) if metadata['primed'] else (0,3)
            for values in frame:
                if values.dtype!=np.float64 or values.shape!=shape or not np.isfinite(values).all():
                    raise InputError('invalid saved field-stream endpoint values')
        result._root_call(validate)
        result.step_index=metadata['molecular_step'];result.primed=metadata['primed']
        if reporting:
            result._field_identity=metadata['field_identity']
            for values in frame:values.flags.writeable=False
            result._frame=frame if result.primed else None
        return result


@dataclass(frozen=True,slots=True,eq=False)
class FDTDMolecularState:
    """One-way field, molecular state and accepted endpoint owned by a field group.

    Only stream.root holds molecule. Pause updates while saving/restoring. Use
    this bundle as CheckpointState.field; retire the previous bundle explicitly
    after successful publication. Factories must create independent resources.
    """
    field: object
    molecule: object
    stream: object

    def _validate(self):
        stream=self.stream
        if not isinstance(stream,FDTDFieldStream):raise InputError('FDTDFieldStream required')
        def check():
            if not stream.primed:raise InputError('prime the stream before saving a coupled state')
            if self.molecule.step_index!=stream.step_index or not np.isclose(self.molecule.dt,stream.dt,rtol=1e-12,atol=0.):
                raise InputError('molecular and stream step/dt differ')
            expected=stream.field_step_origin+(stream.step_index+1)*stream.optical_steps
            stream._validate_field(self.field,expected)
        stream._root_call(check)

    def close(self):
        """Collective on the field group; closes its molecule on the owner only."""
        try:self.stream._root_call(lambda:self.molecule.close())
        finally:self.field.close()

    def checkpoint_target(self,directory,*,field_factory=None,molecule_factory=None):
        """Bind the bundle to the common checkpoint API, with backend-owned files.

        field_factory(path) collectively creates a fully read independent field.
        molecule_factory() runs on the field root and creates a fresh molecule;
        its restore_direct_checkpoint method reads the molecular payload. For
        internal MPI this factory needs an independent dedicated solver group.
        Restore factories must finish their group protocols before raising.
        """
        import hashlib,json,shutil,tempfile
        from .checkpointing import CheckpointCapability,CheckpointTarget
        from .preparation import _publish_stage
        stream=self.stream;comm=stream.comm
        directory=Path(directory).expanduser().absolute()
        configuration=stream._configuration()
        identity=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
        capability=CheckpointCapability('salmonpy.fdtd-molecule-stream/1',('save','restore'),
                                        (1 if comm is None else comm.size,),identity)
        def save():
            self._validate()
            stage=None
            def prepare():
                nonlocal stage
                if directory.exists() or directory.is_symlink():raise FileExistsError(directory)
                directory.parent.mkdir(parents=True,exist_ok=True)
                stage=Path(tempfile.mkdtemp(prefix='.molecular-stream-',dir=directory.parent))
            stream._root_call(prepare)
            if comm is not None:stage=Path(comm.bcast(str(stage) if stream._reporting else None,root=stream.root))
            try:
                self.field.save_checkpoint(stage/'field')
                stream._root_call(lambda:self.molecule.save_direct_checkpoint(stage/'molecule'))
                stream.save_checkpoint(stage/'stream')
                def publish():
                    metadata={'schema':capability.format,'configuration':configuration,
                              'molecular_step':stream.step_index,'field_step':self.field.step_number}
                    (stage/'bundle.json').write_text(json.dumps(metadata,indent=2)+'\n', encoding='utf-8')
                    _publish_stage(stage,directory)
                    return metadata
                return stream._root_call(publish)
            finally:stream._root_call(lambda:shutil.rmtree(stage,ignore_errors=True))
        def restore():
            def factories():
                if not callable(field_factory) or not callable(molecule_factory):
                    raise InputError('independent field and molecular restore factories required')
            stream._root_call(factories)
            metadata=stream._root_call(lambda:json.loads((directory/'bundle.json').read_text(encoding='utf-8')))
            if comm is not None:metadata=comm.bcast(metadata,root=stream.root)
            if metadata.get('schema')!=capability.format or metadata.get('configuration')!=configuration:
                raise InputError('coupled checkpoint configuration differs')
            field=molecule=endpoint=None
            try:
                field=field_factory(directory/'field')
                if field is self.field:raise InputError('field restore factory returned the original state')
                endpoint=FDTDFieldStream.from_checkpoint(directory/'stream',comm=comm,root=stream.root)
                if endpoint._configuration()!=configuration:raise InputError('saved endpoint geometry differs from bundle')
                def molecular():
                    nonlocal molecule
                    molecule=molecule_factory()
                    if molecule is self.molecule:raise InputError('molecular restore factory returned the original state')
                    molecule.restore_direct_checkpoint(directory/'molecule')
                    if molecule.worker_statistics()['updates']!=0:
                        raise InputError('direct restoration must not replay molecular updates')
                stream._root_call(molecular)
                candidate=FDTDMolecularState(field,molecule,endpoint)
                candidate._validate()
                def clocks():
                    if metadata['molecular_step']!=endpoint.step_index or metadata['field_step']!=field.step_number:
                        raise InputError('coupled checkpoint step numbers differ')
                    if self.field.calculation._coordinate_fingerprint()!=field.calculation._coordinate_fingerprint():
                        raise InputError('coupled checkpoint FDTD input differs')
                stream._root_call(clocks)
                return candidate
            except BaseException:
                try:
                    stream._root_call(lambda:molecule.close() if molecule is not None and molecule is not self.molecule else None)
                finally:
                    if field is not None and field is not self.field:field.close()
                raise
        def discard(candidate):
            if candidate is not None:candidate.close()
        return CheckpointTarget(capability,save=save,
            stage_restore=restore if callable(field_factory) else None,discard_restore=discard)


@dataclass(frozen=True,slots=True,eq=False)
class MolecularInterval:
    """Returned fine-grid fields and discrete work diagnostics, in atomic units."""
    E: object
    H_left: object
    H_right: object
    work: object
    diagnostics: object


class MolecularFieldTransfer:
    """Owned conservative source map and power-adjoint E/H return.

    Uses a compact axis-aligned source patch, mu=1, and a direct open-boundary
    Coulomb reference calculation. Positions are bohr and dt is atomic time.
    Construction loads the installed calculation library explicitly; import does
    not load, build or download it. This object owns no MPI or electronic state.
    """
    def __init__(self,fine_grid,*,coarse_counts,coarse_origin,coarse_spacing,dt,
                 optical_steps=10,magnetic=True,quadrature_order=48):
        import threading
        import weakref
        if not isinstance(fine_grid,GridFieldSeries):raise InputError('fine_grid must be a GridFieldSeries geometry template')
        self._fine_grid=fine_grid
        self._coarse_counts=tuple(_integer(v,'coarse cell count',1,2**31-2) for v in coarse_counts)
        if len(self.coarse_counts)!=3:raise InputError('three coarse cell counts required')
        if 6*np.prod(tuple(n+1 for n in self.coarse_counts),dtype=object)>2**31-1:raise InputError('source patch exceeds calculation-library indexing')
        self._coarse_origin=_real(coarse_origin,(3,),'coarse patch origin')
        self._coarse_spacing=_real(coarse_spacing,(3,),'coarse spacing')
        self._dt=float(_real(dt,(),'electronic dt'))
        if self.dt<=0:raise InputError('positive electronic dt required')
        self._optical_steps=_integer(optical_steps,'optical steps per electron step',1,2**31-1)
        if not isinstance(magnetic,(bool,np.bool_)):raise InputError('magnetic must be boolean')
        self._magnetic=bool(magnetic);self._field_indices=None
        self._quadrature_order=_integer(quadrature_order,'quadrature order',8,256)
        self._shape=(*reversed(fine_grid.counts),3)
        self._coarse_shape=(*(n+1 for n in reversed(self.coarse_counts)),3)
        self._field_shape=(2,*self.coarse_shape)
        self._lock=threading.RLock();self._handle=c.c_void_p();self._reference=None
        nf=np.array(fine_grid.counts,dtype=np.int32);nc=np.array(self.coarse_counts,dtype=np.int32)
        status=_kernel('sp_mc_create')(_ptr(nf),_ptr(fine_grid.origin),_ptr(fine_grid.spacing),_ptr(nc),
          _ptr(self.coarse_origin),_ptr(self.coarse_spacing),self.dt,self.optical_steps,
          _integer(quadrature_order,'quadrature order',8,256),int(self.magnetic),c.byref(self._handle))
        self._check(status)
        self._finalizer=weakref.finalize(self,_kernel('sp_mc_close'),self._handle)
        if np.prod(self.coarse_counts)>32768:
            warnings.warn('large source patch: direct Coulomb work grows quadratically with patch cell count',UserWarning,stacklevel=2)

    @property
    def fine_grid(self):return self._fine_grid

    @property
    def coarse_counts(self):return self._coarse_counts

    @property
    def coarse_origin(self):return self._coarse_origin

    @property
    def coarse_spacing(self):return self._coarse_spacing

    @property
    def dt(self):return self._dt

    @property
    def optical_steps(self):return self._optical_steps

    @property
    def magnetic(self):return self._magnetic

    @property
    def field_indices(self):return self._field_indices

    @property
    def shape(self):return self._shape

    @property
    def coarse_shape(self):return self._coarse_shape

    @property
    def field_shape(self):return self._field_shape
    def bind_field_indices(self,indices):
        """Bind one explicit address per patch sample before use with a custom field."""
        raw=np.asarray(indices)
        count=int(np.prod(tuple(n+1 for n in self.coarse_counts)))
        if raw.shape!=(count,3) or raw.dtype.kind not in 'iu' or np.any(raw<0) or np.any(raw>2**31-1):
            raise InputError('nonnegative integer field indices[patch samples,3] required')
        if self._field_indices is not None:raise InputError('field indices are already bound')
        value=np.array(raw,dtype=np.int32,order='C');value.setflags(write=False);self._field_indices=value

    @staticmethod
    def _check(status):
        if status==1:raise InputError('molecular coupling geometry, source support or call order differs')
        if status==4:raise InputError('source patch truncates the charge-cloud stencil; enlarge start/cells to leave max(0, (FDTD spacing - molecular spacing)/2) on each side')
        if status==3:raise NumericalError('nonfinite molecular coupling arithmetic')
        if status:raise RuntimeFailure('molecular coupling allocation failed: '+str(status))

    def _call(self,name,*args):
        if not self._finalizer.alive:raise InputError('molecular transfer is closed')
        self._check(_kernel(name)(self._handle,*args))

    @classmethod
    def from_field(cls,field,fine_grid,*,start,cells,dt,optical_steps=10,magnetic=True,quadrature_order=48):
        """Choose a rectangular source patch by global FDTD cell offsets.

        Every member of the owning field group calls this and subsequent reads.
        The patch must contain the entire padded fine source box. No source
        truncation or resampling of the quantum input geometry is inferred.
        """
        layout=field.component_field_geometry()
        origins=_real(layout['origin'],(2,3,3),'field component origins')
        pitch=_real(layout['spacing'],(3,),'field spacing')
        expected=origins[0]+.5*pitch-np.diag(pitch)
        tolerance=64*np.finfo(float).eps*max(1.,float(np.max(np.abs(expected))))
        if not np.allclose(origins[1],expected,atol=tolerance,rtol=0.):
            raise InputError('built-in transfer requires the paired Yee E/H grids; supply another transfer for other discretizations')
        start=tuple(_integer(v,'patch start',0,2**31-2) for v in start)
        cells=tuple(_integer(v,'patch cells',1,2**31-2) for v in cells)
        if len(start)!=3 or len(cells)!=3:raise InputError('three patch offsets/counts required')
        if any(s+n>=g for s,n,g in zip(start,cells,layout['counts'])):
            raise InputError('source patch faces must be inside the FDTD grid')
        spacing=layout['spacing'];origin=np.diag(layout['origin'][0])+np.array(start)*spacing
        obj=cls(fine_grid,coarse_counts=cells,coarse_origin=origin,coarse_spacing=spacing,
                dt=dt,optical_steps=optical_steps,magnetic=magnetic,quadrature_order=quadrature_order)
        z,y,x=np.meshgrid(np.arange(cells[2]+1),np.arange(cells[1]+1),np.arange(cells[0]+1),indexing='ij')
        rows=np.column_stack((x.ravel()+start[0],y.ravel()+start[1],z.ravel()+start[2])).astype(np.int32)
        rows.setflags(write=False);obj._field_indices=rows
        return obj

    def set_reference(self,polarization):
        """Set the fixed initial polarization before beginning any trial."""
        value=_real(polarization,self.shape,'reference polarization')
        with self._lock:
            self._call('sp_mc_reference',_ptr(value));self._reference=value

    @property
    def reference(self):return self._reference

    def begin(self,base,guess,magnetization_base=None,magnetization_guess=None):
        """Start a candidate from actual injected P/M endpoints; no propagation."""
        if self._reference is None:raise InputError('set a fixed reference polarization first')
        p0=_real(base,self.shape,'injected polarization');p1=_real(guess,self.shape,'candidate polarization')
        m0=np.zeros(self.shape) if magnetization_base is None else _real(magnetization_base,self.shape,'injected magnetization')
        m1=m0 if magnetization_guess is None else _real(magnetization_guess,self.shape,'candidate magnetization')
        with self._lock:self._call('sp_mc_begin',_ptr(p0),_ptr(p1),_ptr(m0),_ptr(m1))

    def source_current(self):
        """Coarse E-component current; c curl M is included exactly once."""
        result=np.empty(self.coarse_shape)
        with self._lock:self._call('sp_mc_source',_ptr(result))
        result.setflags(write=False);return result

    def _fields(self,value):
        raw=np.asarray(value)
        if raw.shape==(2,int(np.prod(tuple(n+1 for n in self.coarse_counts))),3):
            raw=raw.reshape(self.field_shape)
        return _real(raw,self.field_shape,'coarse E and centered H components')

    def observe_optical_step(self,step,before,after):
        """Use actual fields bracketing one injected optical update, numbered 1..m."""
        index=_integer(step,'optical update',1,self.optical_steps)
        before=self._fields(before);after=self._fields(after)
        with self._lock:self._call('sp_mc_optical',index,_ptr(before),_ptr(after))

    def interval(self):
        """Return after all optical updates; finite residuals remain diagnostics."""
        E=np.empty(self.shape);hl=np.empty(self.shape);hr=np.empty(self.shape);work=np.empty(9);diag=np.empty(3)
        with self._lock:self._call('sp_mc_result',_ptr(E),_ptr(hl),_ptr(hr),_ptr(work),_ptr(diag))
        for value in (E,hl,hr,work,diag):value.setflags(write=False)
        return MolecularInterval(E,hl,hr,work,diag)

    def pull_fields(self,fields):
        """Prepare initial fine E/H before binding the initial polarization."""
        fields=self._fields(fields);E=np.empty(self.shape);H=np.empty(self.shape)
        with self._lock:self._call('sp_mc_pull',_ptr(fields),_ptr(E),_ptr(H))
        E.setflags(write=False);H.setflags(write=False);return E,H

    def predict(self,base,previous):
        base=_real(base,self.shape,'accepted source');previous=_real(previous,self.shape,'previous source')
        result=np.empty(self.shape)
        self._check(_kernel('sp_mc_predict')(base.size,_ptr(base),_ptr(previous),_ptr(result)))
        result.setflags(write=False);return result

    def refine(self,base,guess,response,*,mixing=1.,atol=1e-16,rtol=1e-5):
        base=_real(base,self.shape,'source scale reference');guess=_real(guess,self.shape,'candidate source')
        response=_real(response,self.shape,'measured source');result=np.empty(self.shape);report=np.empty(3);ok=c.c_int()
        self._check(_kernel('sp_mc_refine')(base.size,_ptr(base),_ptr(guess),_ptr(response),
           float(mixing),float(atol),float(rtol),_ptr(result),_ptr(report),c.byref(ok)))
        result.setflags(write=False);report.setflags(write=False);return result,report,bool(ok.value)

    def work_gap(self,p0,p1,m0=None,m1=None):
        p0=_real(p0,self.shape,'actual initial polarization');p1=_real(p1,self.shape,'actual final polarization')
        m0=np.zeros(self.shape) if m0 is None else _real(m0,self.shape,'actual initial magnetization')
        m1=np.zeros(self.shape) if m1 is None else _real(m1,self.shape,'actual final magnetization')
        result=np.empty(9)
        with self._lock:self._call('sp_mc_gap',_ptr(p0),_ptr(p1),_ptr(m0),_ptr(m1),_ptr(result))
        result.setflags(write=False);return result

    def checkpoint_settings(self):
        """Serializable geometry and calculation-library identity, without field history."""
        from ._material_handles import default_kernel_api
        f=self.fine_grid
        return dict(schema='salmonpy.molecular-transfer/1',kernel_sha256=default_kernel_api().sha256,
            counts=list(f.counts),origin=f.origin.tolist(),spacing=f.spacing.tolist(),
            center=f.center.tolist(),molecule_position=f.molecule_position.tolist(),
            coarse_counts=list(self.coarse_counts),coarse_origin=self.coarse_origin.tolist(),
            coarse_spacing=self.coarse_spacing.tolist(),dt=self.dt,optical_steps=self.optical_steps,
            magnetic=self.magnetic,quadrature_order=self._quadrature_order,
            field_indices=None if self.field_indices is None else self.field_indices.tolist())

    def save_checkpoint(self,path):
        """Write a new Fortran transfer-state file, without a time update."""
        import os
        with self._lock:
            if not self._finalizer.alive:raise InputError('closed molecular transfer')
            code=_kernel('sp_mc_checkpoint')(self._handle,os.fsencode(path),0)
            if code:raise RuntimeFailure('molecular transfer checkpoint write failed: '+str(code))

    def stage_checkpoint(self,path,*,reference):
        """Read into an independent owned plan; leave this object unchanged."""
        import os
        candidate=type(self)(self.fine_grid,coarse_counts=self.coarse_counts,
            coarse_origin=self.coarse_origin,coarse_spacing=self.coarse_spacing,dt=self.dt,
            optical_steps=self.optical_steps,magnetic=self.magnetic,quadrature_order=self._quadrature_order)
        try:
            if self.field_indices is not None:candidate.bind_field_indices(self.field_indices)
            candidate.set_reference(reference)
            code=_kernel('sp_mc_checkpoint')(candidate._handle,os.fsencode(path),1)
            if code:raise RuntimeFailure('molecular transfer checkpoint read failed: '+str(code))
            return candidate
        except BaseException:
            candidate.close();raise

    def adopt_checkpoint(self,candidate):
        """Publish a staged plan without I/O, preserving this wrapper's ownership."""
        import weakref
        with self._lock:
            if candidate is self or candidate.checkpoint_settings()!=self.checkpoint_settings():
                raise InputError('independent matching molecular transfer candidate required')
            if not candidate._finalizer.alive:raise InputError('live molecular transfer candidate required')
            self.close()
            self._handle=candidate._handle;self._reference=candidate.reference
            candidate._finalizer.detach();candidate._handle=c.c_void_p()
            self._finalizer=weakref.finalize(self,_kernel('sp_mc_close'),self._handle)

    def close(self):
        with self._lock:
            if self._finalizer.alive:
                self._check(self._finalizer());self._handle=c.c_void_p()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

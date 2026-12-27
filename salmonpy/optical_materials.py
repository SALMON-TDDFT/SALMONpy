"""Small pinned CC0 numerical optical library. Import/listing is offline.

Raw source tables and fitted nonmagnetic models are separate records.
Loading never fits, downloads, compiles, initializes MPI or runs a solver.
"""
from dataclasses import dataclass,field
from importlib.resources import files
from pathlib import Path
import ctypes as c
import hashlib
import json
import re
import warnings
import numpy as np
from .errors import InputError,RuntimeFailure
from .ld import LDTensorModelConfig,LorentzDrude,TensorLorentzDrude,_array,_handles_api,_isotropic_tensor
from .fields import _readonly

__all__=['OpticalMaterial','OpticalTensorMaterial','OpticalFrequencyTensorMaterial','list_materials','load_material','wavelength_to_frequency']


def _root():return files('salmonpy').joinpath('optical_data')


def _index():
    data=json.loads(_root().joinpath('catalog.json').read_text(encoding='utf-8'))
    if data.get('schema')!='salmonpy.optical-materials/1' or data.get('license')!='CC0-1.0':
        raise InputError('unsupported optical data inventory')
    if hashlib.sha256(_root().joinpath('CC0-1.0.txt').read_bytes()).hexdigest()!=data['license_sha256']:
        raise InputError('optical data license checksum mismatch')
    return data


def list_materials():
    """Independent metadata summaries; no native call or network access."""
    index=_index()
    scalar=tuple({k:v for k,v in m.items() if k not in ('fits','cp_fits')} |
                 {'fits':[{'poles':r['poles'],'status':r['report']['status'],
                           'relative_rms_error':r['report']['relative_rms_error'],
                           'optimizer_converged':r['report']['optimizer_converged'],
                           'eligible_default':r.get('curation',{}).get('eligible_default',False)}  for r in m['fits']],
                  'cp_fits':[{'name':r['name'],'rms':r['report']['rms'],'passive':r['report']['passive'],
                              'parameters':r['report']['parameters']} for r in m.get('cp_fits',[])]}
                 for m in index['materials'])
    tensor=tuple({k:v for k,v in m.items() if k!='tensor_fit'} |
                 {'fits':[], 'cp_fits':[], 'tensor_fit':m['tensor_fit']['report']}
                 for m in index.get('tensor_materials',()))
    frequency_tensor = tuple(
        _frequency_tensor_metadata(entry) | {'fits': [], 'cp_fits': []}
        for entry in index.get('frequency_tensor_materials', ())
    )
    return scalar + tensor + frequency_tensor


def wavelength_to_frequency(wavelength_um):
    """Vacuum wavelength in micrometers -> angular omega(AU), photon energy(eV).

    Conversion runs in Fortran using SALMON's CODATA-2018 constants.
    """
    wavelength=_array(wavelength_um,'wavelength_um')
    omega=np.empty_like(wavelength);energy=np.empty_like(wavelength)
    try:fn=_handles_api().library.sp_ld_wavelength
    except AttributeError as exc:raise RuntimeFailure('native wavelength ABI missing; install matching wheel or explicitly rebuild kernels') from exc
    fn.argtypes=[c.c_int]+[c.c_void_p]*3;fn.restype=c.c_int
    if wavelength.size>2**31-1 or fn(wavelength.size,*(x.ctypes.data for x in (wavelength,omega,energy))):
        raise InputError('wavelength must be nonempty, positive and finite with representable frequency')
    return _readonly(omega),_readonly(energy)


def _table(raw, *, kind='tabulated nk'):
    # Only simple bundled tabulated n and n,k blocks are supported.
    columns=3 if kind=='tabulated nk' else 2
    # No general YAML construction or tagged objects are executed.
    text=raw.decode('utf-8');matches=False;active=False;rows=[];blocks=0
    for line in text.splitlines():
        stripped=line.strip()
        if stripped.startswith('- type:'):
            blocks+=1;matches=stripped==f'- type: {kind}';active=False
        elif stripped=='data: |':
            if not matches:raise InputError(f'only a single {kind} block is supported')
            active=True
        elif active:
            if not stripped:continue
            if not line.startswith('        '):active=False;continue
            fields=stripped.split()
            if len(fields)!=columns:raise InputError(f'expected {columns} columns for {kind}')
            rows.append([float(x) for x in fields])
    if blocks!=1 or len(rows)<2:raise InputError(f'single {kind} block required')
    table=_array(rows,kind)
    if np.any(table[:,0]<=0) or np.any(np.diff(table[:,0])<=0) or np.any(table[:,1:]<0):
        raise InputError('invalid tabulated wavelengths or n,k')
    return table


@dataclass(frozen=True)
class _BandEdgeReferenceSumConfig:
    components: tuple


class _BandEdgeReferenceSum:
    """Add independent susceptibilities; each spectrum is evaluated in Fortran."""
    __slots__ = ('_components', '_config', '_omega_bounds')

    def __init__(self, components, *, wavelength_um=None):
        if not components:
            raise InputError('nonempty band-edge reference components required')
        self._components = tuple(components)
        self._config = _BandEdgeReferenceSumConfig(tuple(m.config for m in components))
        self._omega_bounds = (
            None if wavelength_um is None else wavelength_to_frequency(wavelength_um)[0][::-1]
        )

    @property
    def config(self):
        return self._config

    def permittivity(self, omega):
        if self._omega_bounds is not None:
            omega = _checked_frequency_tensor_omega(omega, self._omega_bounds)
        values = self._components[0].permittivity(omega).copy()
        for model in self._components[1:]:
            np.add(values, model.permittivity(omega), out=values)
        np.subtract(values, len(self._components) - 1, out=values)
        return np.frombuffer(values.tobytes(), dtype=np.complex128).reshape(values.shape)

    def permittivity_tensor(self, omega):
        return _isotropic_tensor(self.permittivity(omega))


@dataclass(frozen=True,slots=True)
class OpticalMaterial:
    omega: np.ndarray
    energy_eV: np.ndarray
    nk: np.ndarray
    _metadata_json: str=field(repr=False)
    _fits_json: str=field(repr=False)
    _cp_fits_json: str=field(default='[]',repr=False)

    @property
    def metadata(self):return json.loads(self._metadata_json)
    @property
    def fits(self):return json.loads(self._fits_json)
    @property
    def cp_fits(self):return json.loads(self._cp_fits_json)
    @property
    def source_path(self):
        name = self.metadata.get('raw_file')
        if name is None:
            raise InputError('no tabulated optical source is bundled for this material')
        return Path(str(_root().joinpath(name)))

    @property
    def epsilon(self):
        """Measured n,k converted to scalar epsilon with the stated mu=1 assumption."""
        if not self.nk.size:
            raise InputError('no tabulated optical source is bundled for this material')
        n=np.ascontiguousarray(self.nk[:,0]);k=np.ascontiguousarray(self.nk[:,1]);eps=np.empty(len(n),dtype=np.complex128)
        fn=_handles_api().library.sp_ld_nk;fn.argtypes=[c.c_int]+[c.c_void_p]*3;fn.restype=c.c_int
        if fn(len(n),n.ctypes.data,k.ctypes.data,eps.ctypes.data):raise InputError('nonrepresentable measured epsilon')
        return np.frombuffer(eps.tobytes(),dtype=np.complex128)

    @property
    def epsilon_tensor(self):
        """Measured relative epsilon(N,3,3), explicitly isotropic xyz embedding.

        The source provides scalar n,k, not independent tensor measurements.
        This is a model assumption; it does not infer missing crystal axes.
        """
        return _isotropic_tensor(self.epsilon)

    def model(self,*,poles=None):
        """Load stored coefficients without refitting; inaccurate candidates warn.

        Silver and silicon use their adopted CP models; adopted oxide references
        use their Cody-Lorentz causal approximations.
        Other materials use the curated LD choice, or best passive candidate
        with a warning when no fit reaches the declared tolerance.
        """
        selected = self.metadata.get('recommended_response')
        if poles is None and selected is not None:
            return self.cp_model(selected['name'])
        fits=[r for r in self.fits if r['parameters'] is not None]
        if poles is not None:fits=[r for r in fits if r['poles']==poles]
        if not fits:raise InputError('no stored finite model for the requested pole count')
        preferred=self.metadata.get('recommended_fit')
        chosen=next((r for r in fits if r['poles']==preferred),None) if poles is None else fits[0]
        if chosen is None:chosen=min(fits,key=lambda r:r['report']['relative_rms_error'])
        digest=hashlib.sha256(json.dumps(chosen['parameters'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if digest!=chosen.get('parameters_sha256'):raise InputError('optical fit parameters checksum mismatch')
        report=chosen['report']
        report['catalog_curation']=chosen.get('curation',{})
        report['catalog_quality']=self.metadata.get('quality')
        notes=list(report.get('warnings',[]))
        if not chosen.get('curation',{}).get('eligible_default',False):notes.append('not a curated time-domain default; inspect residual, pointwise errors and fast internal scales')
        if notes:warnings.warn('; '.join(notes),RuntimeWarning,stacklevel=2)
        params={k:v for k,v in chosen['parameters'].items() if k!='units'}
        return LorentzDrude(**params),report

    def band_edge_model(self, name=None):
        """Return a stored continuous-frequency reference without refitting."""
        from .band_edge import BandEdge, BandEdgeConfig, BandOscillator
        rows = self.metadata.get('band_edge_fits', [])
        if name is None:
            name = self.metadata.get('recommended_response', {}).get('reference')
        chosen = next((row for row in rows if row['name'] == name), None)
        if chosen is None:
            raise InputError('no stored band-edge reference with the requested name')
        if chosen['source_sha256'] != self.metadata['source_sha256']:
            raise InputError('band-edge source checksum mismatch')
        digest = hashlib.sha256(json.dumps(
            chosen['parameters'], sort_keys=True, separators=(',', ':'), allow_nan=False
        ).encode()).hexdigest()
        if digest != chosen.get('parameters_sha256'):
            raise InputError('band-edge parameters checksum mismatch')
        def restore(parameters):
            parameters = dict(parameters)
            parameters.pop('units')
            parameters['oscillators'] = tuple(
                BandOscillator(**row) for row in parameters['oscillators']
            )
            return BandEdge.from_config(BandEdgeConfig(**parameters), quadrature_order=256)

        parameters = chosen['parameters']
        if 'components' in parameters:
            model = _BandEdgeReferenceSum([restore(row) for row in parameters['components']])
        else:
            model = restore(parameters)
        return model, chosen['report']

    def cp_model(self,name=None):
        """Explicitly selected critical-point candidate -> (CriticalPoint, report).

        Silver, silicon and adopted oxide references use named candidates through .model(). Stored
        coefficients are checksum-verified, not refitted; construction runs the passivity scan.
        """
        from .critical_point import CPTerm,CriticalPoint
        fits=self.cp_fits
        if not fits:raise InputError('no critical-point candidates stored for this material')
        if name is None:
            if len(fits)!=1:raise InputError('several critical-point candidates; choose one of: '+', '.join(r['name'] for r in fits))
            chosen=fits[0]
        else:
            chosen=next((r for r in fits if r['name']==name),None)
            if chosen is None:raise InputError(f"unknown critical-point candidate {name!r}; available: "+', '.join(r['name'] for r in fits))
        parameters={k:chosen.get(k) for k in ('units','epsilon_infinity','terms','valid_frequency_range')}
        digest=hashlib.sha256(json.dumps(parameters,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if digest!=chosen.get('parameters_sha256'):raise InputError('critical-point fit parameters checksum mismatch')
        if parameters['units']!='atomic_gaussian':raise InputError('unsupported critical-point units')
        terms=[CPTerm(t['a'],t['b'],t['resonance'],t['damping']) for t in parameters['terms']]
        model=CriticalPoint(terms,epsilon_infinity=parameters['epsilon_infinity'],units='au',
                            valid_frequency_range=parameters['valid_frequency_range'])
        report={**chosen['report'],'name':chosen['name'],'units':chosen['units'],'description':chosen.get('description'),
                'provenance':chosen['provenance'],'catalog_quality':self.metadata.get('quality'),
                'advisory':chosen.get('curation',{}).get('advisory')}
        return model,report


@dataclass(frozen=True,slots=True)
class OpticalTensorMaterial:
    """Read-only experimental n in crystal xyz and a stored LD tensor."""
    omega: np.ndarray
    energy_eV: np.ndarray
    refractive_index: np.ndarray
    _metadata_json: str=field(repr=False)
    _fit_json: str=field(repr=False)

    @property
    def metadata(self):
        return json.loads(self._metadata_json)

    def model(self, *, poles=None):
        """Load the stored tensor. The pole count is per independent axis."""
        fit=json.loads(self._fit_json)
        report=fit['report']
        if poles is not None and poles!=report['poles_per_axis']:
            raise InputError('no stored tensor for the requested pole count per axis')
        params=fit['parameters']
        digest=hashlib.sha256(json.dumps(
            params,sort_keys=True,separators=(',',':'),allow_nan=False
        ).encode()).hexdigest()
        if digest!=fit['parameters_sha256']:
            raise InputError('optical tensor parameters checksum mismatch')
        if params.pop('units')!='atomic_gaussian':
            raise InputError('unsupported optical tensor units')
        return LorentzDrude.from_config(LDTensorModelConfig(**params)),report


def _frequency_tensor_metadata(entry):
    metadata = {
        key: value for key, value in entry.items()
        if key not in ('frequency_tensor_fit', 'fdtd_cp_fit')
    }
    metadata['tensor_fit'] = entry['frequency_tensor_fit']['report']
    if 'fdtd_cp_fit' in entry:
        fit = entry['fdtd_cp_fit']
        metadata['fdtd_cp_fit'] = {'name': fit['name'], **fit['report']}
    return metadata


@dataclass(frozen=True, slots=True)
class OpticalFrequencyTensorMaterial:
    """Catalog entry for a principal-axis frequency-domain response."""

    _entry_json: str = field(repr=False)

    @property
    def metadata(self):
        return _frequency_tensor_metadata(json.loads(self._entry_json))

    def fdtd_cp_model(self, axis):
        """Load a scalar CP model for an adopted FDTD eigenpolarization, plus its report."""
        from .critical_point import CPTerm, CriticalPoint

        fit = json.loads(self._entry_json).get('fdtd_cp_fit')
        if fit is None:
            raise InputError('no stored FDTD critical-point fit for this material')
        parameters = fit['parameters']
        if axis not in parameters:
            raise InputError('axis must be one of: ' + ', '.join(parameters))
        digest = hashlib.sha256(json.dumps(
            parameters, sort_keys=True, separators=(',', ':'), allow_nan=False,
        ).encode()).hexdigest()
        if digest != fit['parameters_sha256']:
            raise InputError('FDTD critical-point parameters checksum mismatch')
        config = parameters[axis]
        if config['units'] != 'atomic_gaussian':
            raise InputError('unsupported FDTD critical-point parameter units')
        terms = [CPTerm(**row) for row in config['terms']]
        model = CriticalPoint(
            terms,
            epsilon_infinity=config['epsilon_infinity'],
            valid_frequency_range=config['valid_frequency_range'],
        )
        return model, {'name': fit['name'], **fit['report']}

    def fdtd_ld_model(self, *, optic_axis=(0., 0., 1.)):
        """Load the equivalent LN tensor LD model along a lab-frame unit vector."""
        entry = json.loads(self._entry_json)
        fdtd = entry.get('usage', {}).get('fdtd', {})
        if fdtd.get('route') != 'sellmeier_tensor_ld':
            raise InputError('no stored FDTD Lorentz-Drude route for this material')
        fit = entry['frequency_tensor_fit']
        parameters = _sellmeier_parameters(fit)
        axis = _array(optic_axis, 'optic_axis', (3,))
        norm = np.linalg.norm(axis)
        if not np.isclose(norm, 1., rtol=0., atol=1e-12):
            raise InputError('optic_axis must be a unit vector in lab coordinates')
        axis = axis / norm
        extraordinary = np.outer(axis, axis)
        ordinary = np.eye(3) - extraordinary
        omega, _ = wavelength_to_frequency(entry['calibration_um'])
        omega_wavelength = omega[0] * entry['calibration_um'][0]

        resonance = []
        strength = []
        background = np.zeros((3, 3))
        drude_strength = np.zeros((3, 3))
        # The negative quadratic wavelength term becomes a zero-frequency pole.
        for name, projector in (('ordinary', ordinary), ('extraordinary', extraordinary)):
            component = parameters[name]
            background += component['offset'] * projector
            drude_strength -= component['quadratic_um_minus2'] * omega_wavelength**2 * projector
            for amplitude, wavelength_squared in component['terms_A_C_um2']:
                pole = omega_wavelength / np.sqrt(wavelength_squared)
                resonance.append(pole)
                strength.append(amplitude * pole**2 * projector)
        if np.any(drude_strength):
            resonance.append(0.)
            strength.append(drude_strength)
        model = TensorLorentzDrude(
            plasma_frequency=1.,
            strength=strength,
            resonance=resonance,
            damping=[0.] * len(resonance),
            epsilon_infinity=background,
            valid_frequency_range=omega[::-1],
        )
        return model, {
            **fit['report'],
            'method': 'Analytic conversion of the published Sellmeier coefficients to lossless LD',
            'optic_axis_lab': axis.tolist(),
            'tensor_poles': len(resonance),
            'fdtd': fdtd,
        }

    def model(self):
        entry = json.loads(self._entry_json)
        fit = entry['frequency_tensor_fit']
        kind = fit.get('kind', 'tl_drude_cauchy')
        if kind == 'gaussian_exciton_continuum':
            response = _GaussianExcitonTensorResponse(fit['parameters'], entry['calibration_um'])
        elif kind == 'separated_gaussian':
            response = _SeparatedGaussianResponse(fit['parameters'], entry['calibration_um'])
        elif kind == 'sum_cody_lorentz':
            response = _cody_lorentz_sum(fit, entry['calibration_um'])
        elif kind == 'tl_drude_cauchy':
            response = _FrequencyTensorResponse(fit['parameters'], entry['calibration_um'])
        elif kind == 'uniaxial_sellmeier':
            parameters = _sellmeier_parameters(fit)
            response = _UniaxialSellmeierResponse(parameters, entry['calibration_um'])
        else:
            raise InputError('unsupported frequency-domain optical tensor model')
        return response, fit['report']


def _cody_lorentz_sum(fit, wavelength_um):
    from .band_edge import BandEdge, BandOscillator

    parameters = fit['parameters']
    digest = hashlib.sha256(json.dumps(
        parameters, sort_keys=True, separators=(',', ':'), allow_nan=False,
    ).encode()).hexdigest()
    if digest != fit['parameters_sha256']:
        raise InputError('optical Cody–Lorentz parameters checksum mismatch')
    models = [
        BandEdge(
            'cl', gap=component['gap_ev'], edge_width=component['edge_width_ev'],
            urbach_energy=component['urbach_ev'] or None,
            oscillators=[BandOscillator(*row) for row in component['oscillators_ev']],
            epsilon_infinity=1. if index else parameters['epsilon_infinity'],
            units='ev', quadrature_order=parameters['quadrature_order'],
        )
        for index, component in enumerate(parameters['components'])
    ]
    return _BandEdgeReferenceSum(models, wavelength_um=wavelength_um)


def _sellmeier_parameters(fit):
    parameters = fit['parameters']
    digest = hashlib.sha256(json.dumps(
        parameters, sort_keys=True, separators=(',', ':'), allow_nan=False,
    ).encode()).hexdigest()
    if digest != fit.get('parameters_sha256'):
        raise InputError('optical Sellmeier tensor parameters checksum mismatch')
    return parameters


def _checked_frequency_tensor_omega(omega, bounds):
    omega = _array(omega, 'omega')
    lo, hi = bounds
    tolerance = 8 * np.finfo(float).eps
    if (np.any(~np.isfinite(omega)) or np.any(omega < lo * (1 - tolerance))
            or np.any(omega > hi * (1 + tolerance))):
        raise InputError('frequency outside the optical tensor calibration range')
    return omega


class _UniaxialSellmeierResponse:
    def __init__(self, params, wavelength_um):
        endpoints, _ = wavelength_to_frequency(wavelength_um)
        self._omega_bounds = endpoints[::-1]
        self._omega_wavelength_um = endpoints[0] * wavelength_um[0]
        self._axes = tuple(params[axis] for axis in ('ordinary', 'extraordinary'))

    def permittivity_tensor(self, omega):
        """Return relative ε in crystal x, y, z for angular frequency in atomic units."""
        omega = _checked_frequency_tensor_omega(omega, self._omega_bounds)
        wavelength_squared = (self._omega_wavelength_um / omega)**2
        tensor = np.zeros(omega.shape + (3, 3), dtype=np.complex128)
        for indices, axis in zip(((0, 1), (2,)), self._axes):
            strength, resonance_squared = np.asarray(axis['terms_A_C_um2']).T
            epsilon = axis['offset'] + axis['quadratic_um_minus2'] * wavelength_squared
            epsilon += np.sum(strength / (1 - resonance_squared / wavelength_squared[..., None]), axis=-1)
            for index in indices:
                tensor[..., index, index] = epsilon
        return tensor


class _SeparatedGaussianResponse:
    def __init__(self, params, wavelength_um):
        try:
            from scipy.special import wofz
        except ImportError as exc:
            raise InputError('Gaussian response evaluation requires salmonpy[analysis]') from exc

        endpoints, _ = wavelength_to_frequency(wavelength_um)
        self._omega_bounds = endpoints[::-1]
        self._energy_scale = params['wavelength_energy_eV_um'] / (endpoints[0] * wavelength_um[0])
        self._background = params['background']
        self._components = tuple(
            np.array([
                (term['amplitude'], term['center_eV'], term['gaussian_width_eV'])
                for term in terms
            ]).T
            for terms in params['components'].values()
        )
        self._wofz = wofz

    def permittivity(self, omega):
        """Evaluate the isotropic ε(ω) for angular frequencies in atomic units."""
        omega = _checked_frequency_tensor_omega(omega, self._omega_bounds)
        energy = (omega * self._energy_scale)[..., None]
        result = np.full(omega.shape, self._background, dtype=np.complex128)
        for amplitudes, centers, widths in self._components:
            result += np.sum(1j * amplitudes * (
                self._wofz((energy - centers) / widths) -
                self._wofz((energy + centers) / widths)
            ), axis=-1)
        return result

    def permittivity_tensor(self, omega):
        """Evaluate the isotropic response in diagonal tensor form."""
        return _isotropic_tensor(self.permittivity(omega))


class _GaussianExcitonTensorResponse:
    def __init__(self, params, wavelength_um):
        try:
            from scipy.special import wofz
        except ImportError as exc:
            raise InputError('Gaussian exciton evaluation requires salmonpy[analysis]') from exc

        endpoints, _ = wavelength_to_frequency(wavelength_um)
        self._omega_bounds = endpoints[::-1]
        self._energy_scale = params['wavelength_energy_eV_um'] / (endpoints[0] * wavelength_um[0])
        self._params = params
        self._wofz = wofz

    def permittivity_tensor(self, omega):
        """Return ε(ω) in crystal x, y, c order for angular frequencies in atomic units."""
        omega = _checked_frequency_tensor_omega(omega, self._omega_bounds)
        energy = omega * self._energy_scale
        tensor = np.zeros(omega.shape + (3, 3), dtype=np.complex128)
        tensor[..., 0, 0] = self._permittivity(energy, self._params['ordinary'])
        tensor[..., 1, 1] = tensor[..., 0, 0]
        tensor[..., 2, 2] = self._permittivity(energy, self._params['extraordinary'])
        return tensor

    def _permittivity(self, energy, axis):
        center = axis['exciton_center_eV']
        width = axis['exciton_width_eV']
        edge = center + axis['continuum_offset_eV']
        z = energy + 1j * axis['continuum_width_eV']
        continuum = axis['continuum_step'] / np.pi * (
            np.log(self._params['continuum_cutoff_eV']**2 - z**2) - np.log(edge**2 - z**2)
        )
        uv = axis['uv_strength_eV2'] / (
            axis['uv_pole_eV']**2 - energy**2 - 1j * self._params['uv_damping_eV'] * energy
        )
        exciton = 1j * axis['exciton_scale'] * (
            self._wofz((energy - center) / width) - self._wofz((energy + center) / width)
        )
        return axis['background'] + uv + continuum + exciton


class _FrequencyTensorResponse:
    def __init__(self, params, wavelength_um):
        from .band_edge import BandEdge, BandOscillator

        endpoints, energies = wavelength_to_frequency(wavelength_um)
        hartree_ev = energies[0] / endpoints[0]
        self._omega_bounds = endpoints[::-1]
        self._omega_wavelength_um = endpoints[0] * wavelength_um[0]
        self._axes = []
        for axis in ('a', 'b'):
            values = params[axis]
            terms = tuple(
                BandEdge(
                    'tl', gap=pole['gap_eV'],
                    oscillators=[BandOscillator(
                        pole['amplitude_eV'], pole['resonance_eV'], pole['broadening_eV'],
                    )],
                    units='ev', quadrature_order=96,
                )
                for pole in values['tauc_lorentz']
            )
            self._axes.append((values['epsilon_infinity'], terms))
        drude = params['b']['drude']
        self._drude = LorentzDrude(
            plasma_frequency=1.0,
            strength=[drude['plasma_energy_squared_eV2'] / hartree_ev**2],
            resonance=[0.0],
            damping=[drude['damping_eV'] / hartree_ev],
        )
        self._cauchy = params['c']

    def permittivity_tensor(self, omega):
        """Return ε(ω) in crystal a, b, c order for angular frequencies in atomic units."""
        omega = _checked_frequency_tensor_omega(omega, self._omega_bounds)
        tensor = np.zeros(omega.shape + (3, 3), dtype=np.complex128)
        for index, (background, terms) in enumerate(self._axes):
            tensor[..., index, index] = background
            for term in terms:
                tensor[..., index, index] += term.permittivity(omega) - 1
        tensor[..., 1, 1] += self._drude.permittivity(omega) - 1
        wavelength_nm = 1000 * self._omega_wavelength_um / omega
        tensor[..., 2, 2] = (
            self._cauchy['cauchy_A'] + self._cauchy['cauchy_B_nm2'] / wavelength_nm**2
        )**2
        return tensor


def _read_optical_source(entry):
    name=entry['raw_file']
    if not re.fullmatch(r'raw/[A-Za-z0-9_.-]+\.yml',name):raise InputError('unsafe optical data resource path')
    raw=_root().joinpath(name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry['source_sha256']:raise InputError('optical source checksum mismatch')
    return raw


def _load_tensor(entry,index):
    sources=entry['tensor_sources']
    ordinary=_table(_read_optical_source(sources['ordinary']),kind='tabulated n')
    extraordinary=_table(_read_optical_source(sources['extraordinary']),kind='tabulated n')
    if not np.array_equal(ordinary[:,0],extraordinary[:,0]):
        raise InputError('tensor source wavelengths differ between axes')
    omega,energy=wavelength_to_frequency(ordinary[:,0])
    n=np.column_stack((ordinary[:,1],ordinary[:,1],extraordinary[:,1]))
    metadata={k:v for k,v in entry.items() if k!='tensor_fit'}
    metadata['database_citation']=index['database_citation']
    return OpticalTensorMaterial(_readonly(omega[::-1]),_readonly(energy[::-1]),
                                 _readonly(n[::-1]),json.dumps(metadata,ensure_ascii=False),
                                 json.dumps(entry['tensor_fit']))


def load_material(material_id):
    """Verify source bytes, convert units and read scalar or tensor fit records."""
    index=_index()
    entry=next((x for x in index['materials'] if x['id']==material_id),None)
    if entry is None:
        tensor=next((x for x in index.get('tensor_materials',()) if x['id']==material_id),None)
        if tensor is not None:
            return _load_tensor(tensor,index)
        for candidate in index.get('frequency_tensor_materials', ()):
            if candidate['id'] == material_id:
                return OpticalFrequencyTensorMaterial(json.dumps(candidate, ensure_ascii=False))
        raise KeyError(material_id)
    if entry.get('source_data_kind') == 'derived_cp_coefficients' and 'raw_file' not in entry:
        metadata = {key: value for key, value in entry.items() if key not in ('fits', 'cp_fits')}
        empty = _readonly(np.empty(0))
        return OpticalMaterial(
            empty,
            empty,
            _readonly(np.empty((0, 2))),
            json.dumps(metadata, ensure_ascii=False),
            json.dumps(entry['fits']),
            json.dumps(entry['cp_fits']),
        )
    table=_table(_read_optical_source(entry))
    omega,energy=wavelength_to_frequency(table[:,0])
    metadata={k:v for k,v in entry.items() if k not in ('fits','cp_fits')}
    metadata.update(source_commit=index['source_commit'],database_citation=index['database_citation'])
    return OpticalMaterial(_readonly(omega[::-1]),_readonly(energy[::-1]),_readonly(table[::-1,1:]),
                           json.dumps(metadata,ensure_ascii=False),json.dumps(entry['fits']),json.dumps(entry.get('cp_fits',[])))

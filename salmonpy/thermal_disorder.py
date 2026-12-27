"""Experimental harmonic structures, without electronic calculations on import.

The current entry point samples the complete real supercell normal modes.
QE import checks commensurate phonon frequencies before model construction.
Special displacements use a separately reported reciprocal-space local sign search.
"""
import ctypes as c
from copy import deepcopy
from functools import lru_cache
import hashlib
import math
from pathlib import Path

import numpy as np

from .errors import InputError

__all__ = ['PhononModel', 'Displacement', 'harmonic_sample', 'special_displacement', 'import_displaced_structure']


@lru_cache(maxsize=1)
def _kernel():
    from ._material_handles import default_kernel_api
    api = default_kernel_api()
    api.function('sp_thermal_structure_moments', [c.c_int] + [c.c_void_p]*3)
    api.function('sp_thermal_modes', [c.c_int] + [c.c_void_p]*4)
    api.function('sp_thermal_displacement', [c.c_int, c.c_int] + [c.c_void_p]*4 +
                 [c.c_double, c.c_int] + [c.c_void_p]*3)
    api.function('sp_sdm_gauge', [c.c_int] + [c.c_void_p]*3 + [c.c_int,c.c_double] + [c.c_void_p]*2)
    api.function('sp_sdm_signs', [c.c_int,c.c_int,c.c_void_p,c.c_double,c.c_int64,c.c_int,c.c_void_p,c.c_void_p])
    api.function('sp_sdm_features', [c.c_int] + [c.c_void_p]*5 +
                 [c.c_int, c.c_double, c.c_double, c.c_int] + [c.c_void_p]*3)
    api.function('sp_sdm_displace', [c.c_int]*4 + [c.c_void_p]*11)
    return api


def _finite_array(value, name):
    result = np.array(value, dtype=np.float64, order='F', copy=True)
    if not np.isfinite(result).all():
        raise InputError(name + ' must contain only finite values')
    return result


def _readonly(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


class PhononModel:
    """Owned supercell geometry and real mass-normalized modes.

    Direct from_phonopy accepts full or compact nonpolar force constants
    in eV/Angstrom² and atomic masses in amu. No ASR is silently applied.
    Three near-zero modes are excluded only when their entire eigenspace is
    rigid translation. Other zero or unstable modes require user review.
    """
    def __init__(self):
        raise InputError('construct a PhononModel with from_phonopy')

    @classmethod
    def from_phonopy(cls, phonopy_obj, *, provenance=None, zero_tolerance_thz=1e-4):
        from ase import Atoms
        from phonopy.harmonic.force_constants import compact_fc_to_full_fc
        from phonopy.physical_units import get_physical_units
        tolerance = _temperature(zero_tolerance_thz, 'zero_tolerance_thz')
        if tolerance <= 0:
            raise InputError('zero_tolerance_thz must be positive')
        if phonopy_obj.nac_params is not None:
            raise InputError('use from_qe for frequency-checked NAC import; direct from_phonopy currently accepts bare FC only')
        cell = phonopy_obj.supercell
        atoms = Atoms(symbols=cell.symbols, masses=cell.masses,
                      cell=cell.cell, scaled_positions=cell.scaled_positions, pbc=True)
        if len(atoms) < 1:
            raise InputError('nonempty supercell required')
        fc = phonopy_obj.force_constants
        if fc is None:
            raise InputError('phonopy force constants are required')
        fc = _finite_array(fc, 'force constants')
        if fc.shape != (len(atoms), len(atoms), 3, 3):
            fc = compact_fc_to_full_fc(phonopy_obj.primitive, fc)
        if fc.shape != (len(atoms), len(atoms), 3, 3):
            raise InputError('force constants do not match the supercell')
        masses = _finite_array(atoms.get_masses(), 'masses')
        if np.any(masses <= 0):
            raise InputError('positive masses required')
        n = 3*len(atoms)
        matrix = np.asfortranarray(fc.transpose(0,2,1,3).reshape(n,n))
        eigenvalues = np.empty(n)
        modes = np.empty((n,n), order='F')
        _kernel().call('sp_thermal_modes', len(atoms), matrix.ctypes.data,
                       masses.ctypes.data, eigenvalues.ctypes.data, modes.ctypes.data)
        factor = get_physical_units().DefaultToTHz
        frequencies = np.sign(eigenvalues)*np.sqrt(np.abs(eigenvalues))*factor
        if np.any(frequencies < -tolerance):
            raise InputError('unstable imaginary phonon modes; inspect the force constants')
        excluded = np.flatnonzero(np.abs(frequencies) <= tolerance)
        translations = np.zeros((n,3))
        # Mass-normalized uniform translations, not arbitrary soft modes.
        for axis in range(3):
            translations[axis::3,axis] = np.sqrt(masses/masses.sum())
        if len(excluded) != 3 or not np.allclose(
                modes[:,excluded] @ modes[:,excluded].T @ translations,
                translations, rtol=0, atol=1e-7):
            raise InputError('zero modes must be exactly the three rigid translations; apply/check ASR upstream')
        active = np.flatnonzero(frequencies > tolerance)
        if not len(active):
            raise InputError('no internal modes after translation exclusion')
        model = object.__new__(cls)
        model._phonopy_source = {
            'unitcell': phonopy_obj.unitcell.copy(),
            'supercell_matrix': phonopy_obj.supercell_matrix.copy(),
            'primitive_matrix': phonopy_obj.primitive_matrix.copy(),
            'force_constants': fc.copy(),
        }
        model._atoms = atoms.copy()
        model._masses = _readonly(masses)
        model._frequencies = _readonly(frequencies[active])
        model._modes = np.asfortranarray(modes[:,active].reshape(3,len(atoms),len(active),order='F'))
        model._modes.setflags(write=False)
        model._excluded = tuple(int(i) for i in excluded)
        model._provenance = deepcopy(provenance or {})
        model._provenance['force_constants_sha256'] = hashlib.sha256(
            np.asarray(fc, dtype='<f8', order='C').tobytes()).hexdigest()
        model._provenance['force_constants_unit'] = 'eV/angstrom^2'
        model._provenance['calculation_library_sha256'] = _kernel().sha256
        model._provenance['phonopy_version'] = __import__('phonopy').__version__
        model._provenance['zero_tolerance_thz'] = tolerance
        return model

    @classmethod
    def from_qe(cls, result, *, frequency_tolerance_thz, reference=None, nac=None, asr=True):
        """Create independent harmonic modes after all-q QE consistency checks."""
        from .qe_phonons import read_qe_phonons
        return read_qe_phonons(result, frequency_tolerance_thz=frequency_tolerance_thz,
                              reference=reference, nac=nac, asr=asr).to_model()

    @property
    def atoms(self):
        return self._atoms.copy()

    @property
    def frequencies_thz(self):
        return _readonly(self._frequencies)

    @property
    def excluded_modes(self):
        return self._excluded

    @property
    def provenance(self):
        return deepcopy(self._provenance)


class Displacement:
    """A displaced ASE structure plus an independent diagnostic record."""
    def __init__(self, atoms, report):
        self.atoms = atoms.copy()
        self.report = deepcopy(report)


def _temperature(value, name='temperature_k'):
    if isinstance(value, (bool, np.bool_)):
        raise InputError(name + ' must be finite and nonnegative')
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise InputError(name + ' must be finite and nonnegative') from exc
    if not math.isfinite(number) or number < 0:
        raise InputError(name + ' must be finite and nonnegative')
    return number


def _displacement(model, temperature, quantum, coefficients):
    natom = len(model._atoms)
    u = np.empty((3,natom), order='F')
    covariance = np.empty((3,3,natom), order='F')
    actual = np.empty_like(covariance, order='F')
    _kernel().call('sp_thermal_displacement', natom, len(model._frequencies),
                   model._frequencies.ctypes.data, model._masses.ctypes.data,
                   model._modes.ctypes.data, coefficients.ctypes.data,
                   temperature, int(quantum), u.ctypes.data, covariance.ctypes.data,
                   actual.ctypes.data)
    atoms = model.atoms
    atoms.positions += u.T
    return atoms, covariance.transpose(2,0,1), actual.transpose(2,0,1)


def harmonic_sample(model, *, temperature_k, quantum=True, seed):
    """Draw one harmonic Gaussian structure; no wrapping or global RNG mutation.

    Seed reproducibility requires the same model basis, NumPy and calculation library.
    Actual sample second moments fluctuate; the thermal covariance is analytic.
    """
    if not isinstance(model, PhononModel):
        raise InputError('PhononModel required')
    temperature = _temperature(temperature_k)
    if not isinstance(quantum, (bool, np.bool_)):
        raise InputError('quantum must be boolean')
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise InputError('seed must be a nonnegative integer')
    coefficients = np.random.default_rng(int(seed)).standard_normal(len(model._frequencies))
    atoms, covariance, actual = _displacement(model, temperature, quantum, coefficients)
    return Displacement(atoms, {
        'method': 'harmonic-gaussian',
        'temperature_k': temperature,
        'quantum': bool(quantum),
        'seed': int(seed),
        'numpy_version': np.__version__,
        'excluded_translation_modes': list(model.excluded_modes),
        'thermal_covariance_angstrom2': covariance.tolist(),
        'actual_second_moment_angstrom2': actual.tolist(),
        'provenance': model.provenance,
    })


def import_displaced_structure(path, *, reference, source):
    """Read an externally generated structure without executing ZG.x."""
    from ase.io import read
    if not isinstance(reference, PhononModel):
        raise InputError('PhononModel reference required')
    if not isinstance(source, dict) or not source.get('program') or not source.get('version'):
        raise InputError('source program, version and inputs_sha256 required')
    digest = source.get('inputs_sha256', '')
    if not isinstance(digest, str) or len(digest) != 64 or any(v not in '0123456789abcdef' for v in digest):
        raise InputError('source inputs_sha256 must be a lowercase SHA256')
    atoms = read(path)
    original = reference.atoms
    if atoms.get_chemical_symbols() != original.get_chemical_symbols():
        raise InputError('atom species/order differs from reference')
    if not np.allclose(atoms.cell, original.cell, rtol=0, atol=1e-8):
        raise InputError('cell differs from reference')
    if not np.array_equal(atoms.pbc, original.pbc):
        raise InputError('periodic boundaries differ from reference')
    if not np.isfinite(atoms.positions).all():
        raise InputError('structure positions must be finite')
    current = np.asfortranarray(atoms.positions.T)
    baseline = np.asfortranarray(original.positions.T)
    actual = np.empty((3,3,len(atoms)), order='F')
    _kernel().call('sp_thermal_structure_moments', len(atoms), current.ctypes.data,
                   baseline.ctypes.data, actual.ctypes.data)
    actual = actual.transpose(2,0,1)
    return Displacement(atoms, {
        'method': 'external-structure',
        'source': deepcopy(source),
        'provenance': reference.provenance,
        'structure_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        'actual_second_moment_angstrom2': actual.tolist(),
        'provenance': reference.provenance,
    })


def _smooth_modes(frequencies, modes, *, reference=None, tolerance=1e-10):
    frequencies = np.ascontiguousarray(frequencies, dtype=np.float64)
    modes = np.asfortranarray(modes, dtype=np.complex128)
    n = len(frequencies)
    if frequencies.shape != (n,) or modes.shape != (n,n) or n < 1:
        raise InputError('square complete eigenbasis and one-dimensional frequencies required')
    use_reference = reference is not None
    reference = np.zeros_like(modes) if reference is None else np.asfortranarray(reference,dtype=np.complex128)
    if reference.shape != modes.shape:
        raise InputError('reference basis shape differs')
    aligned = np.empty_like(modes,order='F')
    metrics = np.empty(3)
    _kernel().call('sp_sdm_gauge',n,frequencies.ctypes.data,modes.ctypes.data,
                   reference.ctypes.data,int(use_reference),float(tolerance),aligned.ctypes.data,metrics.ctypes.data)
    return aligned, metrics


def _optimize_mode_signs(features, *, denominator_floor=1e-10, seed=0, max_sweeps=20):
    from .sbe import _integer
    features = np.asfortranarray(features,dtype=np.complex128)
    if features.ndim != 3 or features.shape[0] != features.shape[1] or min(features.shape) < 1:
        raise InputError('weighted modes must have axes[component,branch,q] with a complete square basis')
    seed = _integer(seed,'seed',0,2**63-1)
    max_sweeps = _integer(max_sweeps,'max_sweeps',0,2**31-1)
    n, _, nq = features.shape
    signs = np.empty((n,nq),dtype=np.int32,order='F')
    stats = np.empty(5)
    _kernel().call('sp_sdm_signs',n,nq,features.ctypes.data,float(denominator_floor),seed,
                   max_sweeps,signs.ctypes.data,stats.ctypes.data)
    return signs, stats


def special_displacement(model, *, temperature_k, quantum=True, seed=0,
                         restarts=4, max_sweeps=20,
                         degeneracy_tolerance_thz=1e-10, denominator_floor=1e-8):
    """Experimental B-pair special displacement with a local sign search.

    Uses Eq. (2) of Zacharias and Giustino (2020), omitting self-inverse q
    points. The report quantifies that omission. Signs minimize a regularized
    Eq. (54) by seeded coordinate descent, not the exact ZG.x algorithm.
    This is not a global optimum or a physical-convergence certificate.
    """
    from phonopy import Phonopy
    from phonopy.harmonic.dynmat_to_fc import get_commensurate_points_in_integers
    from .sbe import _integer
    if not isinstance(model, PhononModel):
        raise InputError('PhononModel required')
    temperature = _temperature(temperature_k)
    if not isinstance(quantum, (bool, np.bool_)):
        raise InputError('quantum must be boolean')
    seed = _integer(seed, 'seed', 0, 2**63-1)
    restarts = _integer(restarts, 'restarts', 1, 1000)
    max_sweeps = _integer(max_sweeps, 'max_sweeps', 0, 2**31-1)
    tolerance = _temperature(degeneracy_tolerance_thz, 'degeneracy_tolerance_thz')
    floor = _temperature(denominator_floor, 'denominator_floor')
    if not 0 < floor <= 1:
        raise InputError('denominator_floor must be in (0, 1]')
    source = model._phonopy_source
    ph = Phonopy(source['unitcell'].copy(), source['supercell_matrix'].copy(),
                 primitive_matrix=source['primitive_matrix'].copy(), is_symmetry=False)
    ph.force_constants = source['force_constants'].copy()
    if not np.array_equal(ph.supercell.masses, model._masses):
        raise InputError('SDM requires primitive-periodic masses; use harmonic_sample for supercell isotopes')
    primitive = ph.primitive
    smat_float = ph.supercell.cell @ np.linalg.inv(primitive.cell)
    smat = np.rint(smat_float).astype(int).T
    if not np.allclose(smat_float.T, smat, rtol=0, atol=1e-8):
        raise InputError('supercell is not commensurate with the primitive cell')
    integers = get_commensurate_points_in_integers(smat)
    ncell = len(integers)
    points = sorted(set(tuple(int(x) % ncell for x in row) for row in integers))
    self_inverse = []
    paired = []
    for point in points:
        partner = tuple((-x) % ncell for x in point)
        if partner == point:
            self_inverse.append(point)
        elif point < partner:
            paired.append(point)
    if not paired:
        raise InputError('no non-self-inverse q pairs for SDM; use harmonic_sample for the small cell or a larger supercell')
    qpoints = np.asfortranarray(np.array(paired, dtype=float).T / ncell)
    ph.run_qpoints(qpoints.T, with_eigenvectors=True)
    data = ph.qpoints
    frequencies = np.asarray(data.frequencies)
    if not np.isfinite(frequencies).all() or np.any(frequencies <= model._provenance['zero_tolerance_thz']):
        raise InputError('SDM B-pair frequencies must be finite and positive')
    n = frequencies.shape[1]
    features = np.empty((n, n, len(paired)), dtype=np.complex128, order='F')
    reference = np.zeros((n, n), dtype=np.complex128, order='F')
    positions = np.asfortranarray(primitive.scaled_positions.T)
    diagnostics = []
    for q in range(len(paired)):
        f = np.ascontiguousarray(frequencies[q])
        modes = np.asfortranarray(data.eigenvectors[q], dtype=np.complex128)
        qp = np.ascontiguousarray(qpoints[:, q])
        aligned = np.empty_like(reference)
        weighted = np.empty_like(reference)
        metrics = np.empty(3)
        _kernel().call('sp_sdm_features', n, f.ctypes.data, modes.ctypes.data,
                       qp.ctypes.data, positions.ctypes.data, reference.ctypes.data,
                       int(q > 0), tolerance, temperature, int(quantum),
                       aligned.ctypes.data, weighted.ctypes.data, metrics.ctypes.data)
        reference = aligned
        features[:, :, q] = weighted
        diagnostics.append(metrics.tolist())
    best = None
    trials = []
    for restart in range(restarts):
        trial_seed = (seed + restart) % (2**63)
        signs, stats = _optimize_mode_signs(features, denominator_floor=floor,
                                          seed=trial_seed, max_sweeps=max_sweeps)
        trials.append(stats.tolist())
        if best is None or stats[1] < best[1][1]:
            best = signs, stats, trial_seed
    signs, stats, chosen_seed = best
    mapping = np.ascontiguousarray([primitive.p2p_map[int(x)] + 1
                                    for x in primitive.s2p_map], dtype=np.int32)
    lattice = np.asfortranarray((ph.supercell.positions @ np.linalg.inv(primitive.cell)
                                - primitive.scaled_positions[mapping-1]).T)
    _, full, _ = _displacement(model, temperature, quantum, np.zeros(len(model._frequencies)))
    full_native = np.asfortranarray(full.transpose(1, 2, 0))
    masses = np.ascontiguousarray(primitive.masses)
    displacement = np.empty((3, len(model._atoms)), order='F')
    tensor_b = np.empty((3, 3, len(primitive)), order='F')
    tensor_sample = np.empty_like(tensor_b)
    summary = np.empty(2)
    _kernel().call('sp_sdm_displace', n, len(paired), ncell, len(model._atoms),
                   qpoints.ctypes.data, features.ctypes.data, signs.ctypes.data,
                   lattice.ctypes.data, mapping.ctypes.data, masses.ctypes.data,
                   full_native.ctypes.data, displacement.ctypes.data,
                   tensor_b.ctypes.data, tensor_sample.ctypes.data, summary.ctypes.data)
    atoms = model.atoms
    atoms.positions += displacement.T
    return Displacement(atoms, {
        'method': 'experimental-sdm-b-pairs-local-search',
        'reference': '10.1103/PhysRevResearch.2.013357',
        'temperature_k': temperature,
        'quantum': bool(quantum),
        'seed': int(seed),
        'selected_restart_seed': int(chosen_seed),
        'restarts': int(restarts),
        'max_sweeps': int(max_sweeps),
        'denominator_floor': floor,
        'objective': 'regularized-equation-54',
        'initial_objective': float(stats[0]),
        'final_objective': float(stats[1]),
        'clamped_denominator_components': int(stats[4]),
        'restart_statistics': trials,
        'gauge': 'lexicographic-q; phases and degenerate-subspace Procrustes; sorted branches',
        'degeneracy_tolerance_thz': tolerance,
        'gauge_diagnostics': diagnostics,
        'phonopy_backend': ph.dynamical_matrix.lang,
        'commensurate_cells': ncell,
        'self_inverse_q_count': len(self_inverse),
        'paired_q_count': len(paired),
        'omitted_self_inverse_trace_fraction': float(summary[0]),
        'sample_to_b_tensor_relative_error': float(summary[1]),
        'qpoints': qpoints.T.tolist(),
        'frequencies_thz': frequencies.tolist(),
        'signs': signs.T.tolist(),
        'b_thermal_covariance_angstrom2': tensor_b.transpose(2, 0, 1).tolist(),
        'actual_primitive_second_moment_angstrom2': tensor_sample.transpose(2, 0, 1).tolist(),
        'full_thermal_covariance_angstrom2': full.tolist(),
        'provenance': model.provenance,
    })

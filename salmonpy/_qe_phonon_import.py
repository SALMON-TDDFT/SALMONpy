"""QE/phonopy format and unit adapter; numerical operations use compiled arrays/phonopy."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shlex

import numpy as np

from .errors import InputError
from .runtime import _hash


def _check_qe_records(provenance):
    """Check retained byte identities and QE record correspondence, not authorship."""
    if provenance.get('schema') != 'salmonpy.qe-phonon-check/1':
        return
    records = provenance.get('QE_records')
    if not isinstance(records, dict) or set(records) != {'plan', 'run'}:
        raise InputError('QE plan/run provenance records required')
    decoded = {}
    for name in ('plan', 'run'):
        snapshot = records[name]
        if (not isinstance(snapshot, dict) or not isinstance(snapshot.get('text'), str)
                or hashlib.sha256(snapshot['text'].encode('utf-8')).hexdigest() != snapshot.get('sha256')):
            raise InputError('QE '+name+' provenance SHA256 differs')
        try:
            decoded[name] = json.loads(snapshot['text'])
        except (ValueError, TypeError) as error:
            raise InputError('invalid retained QE '+name+' JSON') from error
        if not isinstance(decoded[name], dict):
            raise InputError('retained QE '+name+' must be an object')
    plan, run = decoded['plan'], decoded['run']
    if run.get('plan_manifest_sha256') != records['plan']['sha256']:
        raise InputError('QE plan SHA256 differs from run record')
    for key in ('xc', 'qgrid', 'supercell_matrix', 'pseudopotentials', 'dielectric'):
        if key not in plan or plan[key] != run.get(key):
            raise InputError('QE plan/run '+key+' differs')
    settings = plan.get('settings')
    if (not isinstance(settings, dict) or type(settings.get('relax')) is not bool
            or settings.get('occupations') != run.get('occupations')):
        raise InputError('QE plan/run occupations differs')
    if run.get('status') != 'q2r-completed-not-frequency-validated':
        raise InputError('completed QE run record required')
    for report_key, run_key in (('xc', 'xc'), ('pseudopotentials', 'pseudopotentials'),
                                ('force_constants_file_sha256', 'force_constants_sha256')):
        if provenance.get(report_key) != run.get(run_key):
            raise InputError('QE phonon provenance '+report_key+' differs from run')


def _array(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise InputError(name+' has invalid shape or nonfinite values')
    return result


def _check_header(path, atoms):
    from phonopy.physical_units import get_physical_units
    with path.open(encoding='utf-8') as stream:
        first = stream.readline().split()
        ntype, natom, ibrav = map(int,first[:3])
        if natom != len(atoms) or ibrav != 0:
            raise InputError('q2r requires the same atom count and explicit ibrav=0 cell')
        alat = float(first[3].replace('D','e'))*get_physical_units().Bohr
        cell = np.array([[float(v) for v in stream.readline().split()] for _ in range(3)])*alat
        if not np.allclose(cell,atoms.cell,rtol=0,atol=1e-6):
            raise InputError('q2r cell differs from the relaxed QE cell')
        species = {}
        for _ in range(ntype):
            fields = shlex.split(stream.readline())
            species[int(fields[0])] = fields[1].strip()
        symbols = []
        positions = []
        for index in range(natom):
            fields = stream.readline().split()
            if int(fields[0]) != index+1:
                raise InputError('q2r atom ordering differs')
            symbols.append(species[int(fields[1])])
            positions.append([float(v) for v in fields[2:5]])
        if stream.readline().strip().startswith('T'):
            raise InputError('q2r contains QE NAC data; use the no-Born Gamma replacement first')
        dimensions = [int(value) for value in stream.readline().split()]
        if len(dimensions) != 3 or any(value <= 0 for value in dimensions):
            raise InputError('invalid q2r qgrid dimensions')
    if symbols != atoms.get_chemical_symbols():
        raise InputError('q2r species ordering differs')
    difference = _array(positions,(natom,3),'q2r coordinates')*alat-atoms.positions
    fractional = np.linalg.solve(np.asarray(atoms.cell).T,difference.T).T
    fractional -= np.rint(fractional)
    if np.max(np.abs(fractional @ np.asarray(atoms.cell))) > 1e-6:
        raise InputError('q2r positions differ from relaxed QE positions')
    return dimensions


def _read_reference(root, atoms):
    """Expand PH stars/time reversal to fractional q; frequencies from ASE are THz."""
    from ase.io.espresso import read_espresso_ph
    points = []
    frequencies = []
    nac = None
    # PH Cartesian q uses 2pi/alat; keep the same QE alat convention.
    match = None
    with (root/'scf.out').open(errors='replace', encoding='utf-8') as stream:
        for line in stream:
            match = re.search(r'celldm\(1\)\s*=\s*([+\-\d.EeDd]+)',line)
            if match is not None:
                break
    if match is None:
        raise InputError('SCF alat is required to convert PH Cartesian q coordinates')
    from phonopy.physical_units import get_physical_units
    alat = float(match.group(1).replace('D','e').replace('d','e'))*get_physical_units().Bohr
    with (root/'ph.out').open(encoding='utf-8') as stream:
        blocks = read_espresso_ph(stream)
    for block in blocks.values():
        if 'freqs' not in block:
            continue
        star = block.get('eqpoints', [block['qpoint']])
        for q in star:
            fractional = np.asarray(q) @ np.asarray(atoms.cell).T/alat
            points.extend((fractional,-fractional))
            frequencies.extend((block['freqs'],block['freqs']))
        born_key = 'borneffcharge_dfpt' if 'borneffcharge_dfpt' in block else 'borneffcharge'
        if 'dieltensor' in block and born_key in block:
            # ASE's E-axis rows and P-axis rows both use polarization/displacement
            # axes, matching phonopy's QE Born parser without a transpose.
            candidate = {'dielectric':block['dieltensor'],'born':block[born_key],
                         'algorithm':born_key}
            if nac is not None and (not np.allclose(nac['dielectric'],candidate['dielectric']) or
                                    not np.allclose(nac['born'],candidate['born'])):
                raise InputError('inconsistent PH Born/dielectric blocks')
            nac = candidate
    return {'qpoints':points,'frequencies_thz':frequencies,'basis':'bare-TO'}, nac


def _compare(ph, qpoints, reference, tolerance, name):
    sampled = np.asarray(ph.run_qpoints(qpoints).frequencies)
    if sampled.shape != reference.shape or not np.isfinite(sampled).all():
        raise InputError(name+' produced invalid phonon frequencies')
    errors = np.max(np.abs(np.sort(sampled,axis=1)-np.sort(reference,axis=1)),axis=1)
    comparison = {
        'maximum_error_thz':float(np.max(errors)),
        'per_q_error_thz':errors.tolist(),
        'frequencies_thz':sampled.tolist(),
        'reference_frequencies_thz':reference.tolist(),
        'qpoints_fractional':np.asarray(qpoints).tolist(),
    }
    if name != 'raw q2r' and np.min(sampled) < -1e-4:
        error = InputError('unstable imaginary phonon mode after ASR/NAC')
        error.comparison = comparison
        raise error
    if np.max(errors) > tolerance:
        error = InputError(name+' frequencies differ from QE: max error '+str(float(np.max(errors)))+' THz')
        error.comparison = comparison
        raise error
    return comparison


class QEPhononData:
    """Owned, frequency-checked phonopy input; report is independent of run.json."""
    def __init__(self, ph, report):
        self._ph = ph
        self._report = deepcopy(report)

    @property
    def report(self):
        return deepcopy(self._report)

    @property
    def phonopy(self):
        # Do not lend a mutable force-constant or NAC array to callers.
        from phonopy import Phonopy
        ph = self._ph
        fresh = Phonopy(ph.unitcell.copy(),ph.supercell_matrix.copy(),primitive_matrix=np.eye(3),is_symmetry=False)
        fresh.force_constants = ph.force_constants.copy()
        fresh.nac_params = deepcopy(ph.nac_params)
        return fresh

    def to_model(self):
        from .thermal_disorder import PhononModel
        ph = self.phonopy
        provenance = self.report
        if ph.nac_params is not None:
            # Build the finite-supercell real FC representing the NAC-aware
            # commensurate dynamical matrices. Gamma uses TO (no q direction).
            from phonopy.harmonic.dynmat_to_fc import DynmatToForceConstants, get_commensurate_points
            qpoints = get_commensurate_points(ph.supercell_matrix)
            matrices = ph.run_qpoints(qpoints,with_dynamical_matrices=True).dynamical_matrices
            inverse = DynmatToForceConstants(ph.primitive,ph.supercell)
            inverse.commensurate_points = qpoints
            inverse.dynamical_matrices = matrices
            inverse.run()
            ph.nac_params = None
            ph.force_constants = inverse.force_constants
            provenance['thermal_NAC_representation'] = 'commensurate-q inverse transform; Gamma TO'
        return PhononModel.from_phonopy(ph,provenance=provenance)


def read_qe_phonons(result, *, frequency_tolerance_thz, reference=None, nac=None, asr=True):
    """Read bare q2r FC, check every commensurate q before/after ASR and attach NAC.

    reference, when supplied, contains fractional qpoints, frequencies_thz and
    basis='bare-TO'. It is an explicit user/reference adapter; default data come
    from ASE parsing of the retained PH output. Gamma comparison is transverse.
    """
    from ._qe_execution import QEPhononResult
    from .qe_phonons import _positive
    from .preparation import _read, _relative
    from ase.io import read
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from phonopy.interface.qe import PH_Q2R
    from phonopy.interface.calculator import get_calculator_physical_units
    from phonopy.harmonic.dynmat_to_fc import get_commensurate_points
    tolerance = _positive(frequency_tolerance_thz,'frequency_tolerance_thz')
    if type(asr) is not bool:
        raise InputError('asr must be boolean')
    root = result.directory if isinstance(result,QEPhononResult) else Path(result)
    root = Path(root)
    run = _read(root/'run.json')
    if run.get('status') != 'q2r-completed-not-frequency-validated':
        raise InputError('a completed q2r run is required')
    try:
        records = {}
        for name, filename in (('plan', 'source-plan.json'), ('run', 'run.json')):
            payload = (root/filename).read_bytes()
            records[name] = {'text': payload.decode('utf-8'), 'sha256': hashlib.sha256(payload).hexdigest()}
    except (OSError, UnicodeError) as error:
        raise InputError('readable UTF-8 QE plan/run records required') from error
    _check_qe_records({
        'schema': 'salmonpy.qe-phonon-check/1',
        'QE_records': records,
        'xc': run.get('xc'),
        'pseudopotentials': run.get('pseudopotentials'),
        'force_constants_file_sha256': run.get('force_constants_sha256'),
    })
    if json.loads(records['plan']['text'])['settings']['relax']:
        if _hash(root/'relaxed-structure.xml') != run.get('relaxed_qe_xml_sha256'):
            raise InputError('QE relaxed-structure XML SHA256 differs')
    for name,key in [('force_constants.fc','force_constants_sha256'),('relaxed.extxyz','relaxed_structure_sha256'),
                     ('gamma-original.dyn','gamma_original_sha256'),('dyn1','gamma_q2r_sha256')]:
        if _hash(root/name) != run.get(key):
            raise InputError('QE result SHA256 differs: '+name)
    for stage in run.get('stages',[]):
        if not isinstance(stage,dict) or stage.get('name') not in ('relax','scf','ph','gamma','q2r'):
            raise InputError('unknown QE stage log name')
        path = root/(stage['name']+'.out')
        if _hash(path) != stage.get('output_sha256'):
            raise InputError('QE stage log SHA256 differs')
    atoms = read(root/'relaxed.extxyz',parallel=False)
    potentials = run['pseudopotentials']
    if not isinstance(potentials,dict) or set(potentials) != set(atoms.get_chemical_symbols()):
        raise InputError('QE pseudopotential species differ from the structure')
    for selection in potentials.values():
        _relative(selection['path'])
        if _hash(root/selection['path']) != selection['sha256']:
            raise InputError('QE pseudopotential SHA256 differs')
    dimensions = _check_header(root/'force_constants.fc',atoms)
    if not np.array_equal(dimensions,run['qgrid']) or not np.array_equal(np.diag(dimensions),run['supercell_matrix']):
        raise InputError('q2r qgrid/supercell dimensions differ from retained metadata')
    cell = PhonopyAtoms(symbols=atoms.get_chemical_symbols(),masses=atoms.get_masses(),
                        cell=atoms.cell,positions=atoms.positions)
    parsed = PH_Q2R(root/'force_constants.fc')
    parsed.run(cell,is_full_fc=False)
    if parsed.borns is not None or parsed.epsilon is not None:
        raise InputError('q2r contains QE NAC data; use the no-Born Gamma replacement first')
    if not np.array_equal(run['supercell_matrix'], np.diag(parsed.dimension)):
        raise InputError('q2r dimensions differ from the planned supercell matrix')
    if not np.array_equal(parsed.dimension,run['qgrid']):
        raise InputError('q2r dimension differs from the planned qgrid')
    qe_units = get_calculator_physical_units('qe')
    conversion = qe_units.energy_to_eV/qe_units.distance_to_A**2
    ph = Phonopy(cell,np.diag(parsed.dimension),primitive_matrix=np.eye(3),is_symmetry=False)
    from phonopy.harmonic.force_constants import compact_fc_to_full_fc
    compact = _array(parsed.fc,(len(cell),len(cell)*int(np.prod(parsed.dimension)),3,3),'force constants')
    ph.force_constants = compact_fc_to_full_fc(parsed.primitive,compact)*conversion
    qpoints = get_commensurate_points(ph.supercell_matrix)
    if run['dielectric'] not in ('auto', 'none'):
        raise InputError('unknown dielectric selection')
    disable_nac = isinstance(nac,str) and nac == 'none'
    if nac is not None and not isinstance(nac,dict) and not disable_nac:
        raise InputError("nac must be tensors, 'none', or None to follow the plan")
    automatic_nac = nac is None and run['dielectric'] == 'auto'
    if disable_nac:
        nac = None
    reference_source = 'caller-supplied' if reference is not None else 'ASE-PH-output'
    if reference is None or automatic_nac:
        parsed_reference, extracted_nac = _read_reference(root,atoms)
        if reference is None:
            reference = parsed_reference
        if automatic_nac:
            nac = extracted_nac
    if automatic_nac and nac is None:
        raise InputError("automatic NAC requires PH dielectric and Born data; supply tensors or explicitly choose nac='none' without rerunning QE")
    if not isinstance(reference,dict) or reference.get('basis') != 'bare-TO':
        raise InputError('reference basis must be bare-TO')
    ref_q = np.asarray(reference['qpoints'],dtype=float)
    ref_f = np.asarray(reference['frequencies_thz'],dtype=float)
    nbranch = 3*len(cell)
    if ref_q.ndim != 2 or ref_q.shape[1] != 3 or ref_f.shape != (len(ref_q),nbranch) or not np.isfinite(ref_q).all() or not np.isfinite(ref_f).all():
        raise InputError('invalid reference qpoints or frequency table')
    reference_on_grid = []
    for q in qpoints:
        delta = ref_q-q
        delta -= np.rint(delta)
        indices = np.flatnonzero(np.max(np.abs(delta),axis=1) < 2e-6)
        if not len(indices):
            raise InputError('reference is missing a commensurate q point')
        values = np.sort(ref_f[indices],axis=1)
        if np.max(np.abs(values-values[0])) > tolerance:
            raise InputError('duplicate reference q points have inconsistent frequencies')
        reference_on_grid.append(values[0])
    reference_on_grid = np.asarray(reference_on_grid)
    raw = _compare(ph,qpoints,reference_on_grid,tolerance,'raw q2r')
    if asr:
        ph.symmetrize_force_constants(show_drift=False)
    corrected = _compare(ph,qpoints,reference_on_grid,tolerance,'ASR q2r')
    report = {'schema':'salmonpy.qe-phonon-check/1','phonopy_backend':ph.dynamical_matrix.lang,'force_constants_file_sha256':run['force_constants_sha256'],
              'xc':run['xc'],'pseudopotentials':deepcopy(potentials),
              'QE_records':records,
              'QE_versions':{stage['name']:stage.get('version') for stage in run.get('stages',[])},
              'force_constant_conversion_ev_per_angstrom2':conversion,
              'raw':raw,'after_ASR':corrected,'ASR_applied':asr,
              'frequency_tolerance_thz':tolerance,'qpoints_fractional':qpoints.tolist(),
              'reference_basis':'bare-TO','reference_source':reference_source,'NAC_plan_selection':run['dielectric'],
              'NAC_disabled_on_import':disable_nac,
              'imaginary_frequency_tolerance_thz':1e-4,'NAC':'not-attached'}
    if nac is not None:
        if not isinstance(nac,dict):
            raise InputError('NAC requires dielectric and born arrays')
        eps = _array(nac.get('dielectric'),(3,3),'dielectric')
        born = _array(nac.get('born'),(len(cell),3,3),'Born charges')
        if not np.allclose(eps,eps.T,atol=1e-8,rtol=0) or np.min(np.linalg.eigvalsh(eps)) <= 0:
            raise InputError('dielectric tensor must be symmetric positive definite')
        report['born_charge_sum_before_ASR'] = born.sum(axis=0).tolist()
        if asr:
            from phonopy.structure.symmetry import symmetrize_borns_and_epsilon
            born, eps = symmetrize_borns_and_epsilon(born,eps,cell,is_symmetry=False)
        report['born_charge_sum_after_ASR'] = born.sum(axis=0).tolist()
        ph.nac_params = {'dielectric':eps.copy(),'born':born.copy(),
                         'factor':get_calculator_physical_units(None).nac_factor}
        # No directional LO shift is compared to the QE bare Gamma reference.
        non_gamma = np.max(np.abs(qpoints-np.rint(qpoints)),axis=1) > 1e-8
        if np.any(non_gamma):
            report['NAC_non_Gamma'] = _compare(ph,qpoints[non_gamma],reference_on_grid[non_gamma],tolerance,'NAC non-Gamma')
        report['NAC'] = 'attached; Gamma TO'
        report['Born_input_algorithm'] = nac.get('algorithm','caller-supplied')
        report['born'] = born.tolist()
        report['dielectric'] = eps.tolist()
    return QEPhononData(ph,report)

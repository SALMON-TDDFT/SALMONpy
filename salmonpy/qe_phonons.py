"""Explicit external-QE phonon input preparation; never executes on import/plan.

This stage writes and verifies a portable input bundle. A relaxation plan's SCF
geometry is a template until relaxation has completed. The explicit runner
regenerates SCF from the relaxed output before executing it.
"""
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from .errors import InputError

__all__ = ['UPFRef', 'plan_qe_phonons', 'verify_qe_phonon_plan', 'run_qe_phonons', 'QEPhononResult', 'read_qe_phonons']
_FORMAT = 'salmonpy.qe-phonon-plan/1'

from ._qe_execution import QEPhononResult


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


@dataclass(frozen=True)
class UPFRef:
    """A caller-selected local potential and expected byte identity; no download."""
    path: Path
    sha256: str

    def __post_init__(self):
        object.__setattr__(self, 'path', Path(self.path).expanduser().absolute())
        if not _sha(self.sha256):
            raise InputError('UPF SHA256 must be 64 lowercase hexadecimal characters')


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise InputError(name + ' must be positive and finite')
    try:
        value = float(value)
    except (ValueError, TypeError) as error:
        raise InputError(name + ' must be positive and finite') from error
    if not math.isfinite(value) or value <= 0:
        raise InputError(name + ' must be positive and finite')
    return value


def _integer(value, name, low=1, high=None):
    from numbers import Integral
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise InputError(name + ' must be an integer')
    if value < low or (high is not None and value > high):
        raise InputError(name + ' is outside the allowed range')
    return int(value)


def _triple(value, name, *, low=1, high=None):
    try:
        values = tuple(value)
    except TypeError as error:
        raise InputError(name + ' requires three integers') from error
    if len(values) != 3:
        raise InputError(name + ' requires three integers')
    return [_integer(item, name, low, high) for item in values]


def _xc(value):
    if not isinstance(value, str):
        raise InputError('explicit XC name required')
    token = ' '.join(value.upper().split())
    aliases = {
        'PBE': 'pbe', 'SLA PW PBX PBC': 'pbe',
        'PZ': 'pz', 'LDA': 'pz', 'SLA PZ NOGX NOGC': 'pz',
        'PBESOL': 'pbesol', 'SLA PW PSX PSC': 'pbesol',
    }
    if token not in aliases:
        raise InputError('this phonon preparer currently recognizes PBE, PZ/LDA and PBEsol XC metadata')
    return aliases[token]


def _potential(symbol, reference, xc):
    if not isinstance(reference, UPFRef):
        raise InputError('pseudopotentials must map each symbol to a UPFRef')
    data = reference.path.read_bytes()
    if _digest(data) != reference.sha256:
        raise InputError(symbol + ' UPF SHA256 differs from the selected reference')
    # Reuse the existing NC-UPF checker instead of a second potential-format path.
    from ase.data import atomic_numbers
    from .dft import Pseudopotential
    Pseudopotential(atomic_numbers[symbol], 0, '.upf', data)
    header = ET.fromstring(data).find('PP_HEADER')
    if header.get('element', '').strip() != symbol:
        raise InputError('UPF element differs from the structure species: ' + symbol)
    if _xc(header.get('functional', '')) != xc:
        raise InputError('UPF XC differs from requested XC: ' + symbol)
    return data


def plan_qe_phonons(atoms, *, pseudopotentials, xc, ecutwfc, ecutrho,
                    kpts, koffset, qgrid, supercell_matrix, tr2_ph, conv_thr,
                    electron_maxstep, mixing_beta, occupations, relax,
                    directory, relax_settings=None, smearing=None, degauss=None,
                    dielectric='auto'):
    """Write QE inputs to a NEW directory; no execution or submission.

    Cutoffs are Ry, force threshold Ry/bohr, electronic convergence threshold Ry,
    tr2_ph follows QE's definition. Numerical settings are explicit. Only fixed
    cell relaxation is prepared. qgrid must equal a diagonal supercell matrix.
    The unrelaxed scf.in is marked as a template when relax=True.
    """
    from ase import Atoms
    from ase.io import write
    from ase.io.espresso import write_espresso_in, write_espresso_ph
    from .preparation import _publish_stage, _write

    dest = Path(directory).expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if not isinstance(atoms, Atoms) or len(atoms) == 0:
        raise InputError('nonempty ASE Atoms required')
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise InputError('structure positions and cell must be finite')
    if not atoms.pbc.all() or abs(atoms.cell.volume) <= 0:
        raise InputError('three periodic directions and a nonsingular cell are required')
    if np.any(atoms.get_initial_magnetic_moments()) or np.any(atoms.get_initial_charges()):
        raise InputError('this initial planner prepares neutral nonmagnetic cells; do not discard charge or spin settings')
    # QE assigns one mass per species. Reject unrepresentable isotope mixtures.
    masses = atoms.get_masses()
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise InputError('positive finite masses required')
    symbols = sorted(set(atoms.get_chemical_symbols()))
    for symbol in symbols:
        selected = masses[np.asarray(atoms.get_chemical_symbols()) == symbol]
        if not np.all(selected == selected[0]):
            raise InputError('QE species mapping cannot represent unequal isotope masses for one symbol')
    xc = _xc(xc)
    kpts = _triple(kpts, 'kpts')
    koffset = _triple(koffset, 'koffset', low=0, high=1)
    qgrid = _triple(qgrid, 'qgrid')
    matrix = np.asarray(supercell_matrix, dtype=object)
    if matrix.shape != (3,3):
        raise InputError('supercell_matrix must be a 3x3 diagonal integer matrix matching qgrid')
    normalized_matrix = []
    for i in range(3):
        row = []
        for j in range(3):
            entry = _integer(matrix[i,j], 'supercell_matrix', low=0)
            if entry != (qgrid[i] if i == j else 0):
                raise InputError('supercell_matrix must be diagonal and match qgrid')
            row.append(entry)
        normalized_matrix.append(row)
    ecutwfc = _positive(ecutwfc, 'ecutwfc')
    ecutrho = _positive(ecutrho, 'ecutrho')
    tr2_ph = _positive(tr2_ph, 'tr2_ph')
    conv_thr = _positive(conv_thr, 'conv_thr')
    electron_maxstep = _integer(electron_maxstep, 'electron_maxstep')
    mixing_beta = _positive(mixing_beta, 'mixing_beta')
    if mixing_beta > 1:
        raise InputError('mixing_beta must not exceed one')
    if type(relax) is not bool:
        raise InputError('relax must be boolean')
    if dielectric not in ('auto', 'none'):
        raise InputError('dielectric must be auto or none')
    if occupations not in ('fixed', 'smearing'):
        raise InputError('occupations must be fixed or smearing')
    if occupations == 'smearing':
        if smearing not in ('gaussian', 'mp', 'mv', 'fd'):
            raise InputError('explicit QE smearing choice required')
        degauss = _positive(degauss, 'degauss')
    elif smearing is not None or degauss is not None:
        raise InputError('smearing/degauss require smearing occupations')
    if relax:
        keys = {'forc_conv_thr', 'etot_conv_thr', 'nstep'}
        if not isinstance(relax_settings, dict) or set(relax_settings) != keys:
            raise InputError('relax_settings requires forc_conv_thr, etot_conv_thr and nstep')
        relax_settings = {
            'forc_conv_thr': _positive(relax_settings['forc_conv_thr'], 'forc_conv_thr'),
            'etot_conv_thr': _positive(relax_settings['etot_conv_thr'], 'etot_conv_thr'),
            'nstep': _integer(relax_settings['nstep'], 'nstep'),
        }
    elif relax_settings is not None:
        raise InputError('relax_settings must be omitted when relax=False')
    if not isinstance(pseudopotentials, dict) or set(pseudopotentials) != set(symbols):
        raise InputError('select exactly one UPFRef for every structure species')
    potentials = {symbol: _potential(symbol, pseudopotentials[symbol], xc) for symbol in symbols}
    names = {symbol: symbol+'.upf' for symbol in symbols}
    system = {
        'ecutwfc': ecutwfc, 'ecutrho': ecutrho,
        'input_dft': {'pbe':'PBE', 'pz':'PZ', 'pbesol':'PBEsol'}[xc],
        'occupations': occupations, 'nspin':1, 'noncolin':False, 'lspinorb':False, 'tot_charge':0.,
    }
    if occupations == 'smearing':
        system.update(smearing=smearing, degauss=degauss)
    electrons = {'conv_thr':conv_thr, 'electron_maxstep':electron_maxstep, 'mixing_beta':mixing_beta}
    inputs = {}
    for calculation in (['relax', 'scf'] if relax else ['scf']):
        control = {
            'calculation':calculation, 'prefix':'phonons',
            'outdir':'./scratch', 'pseudo_dir':'./pseudopotentials',
        }
        data = {'control':control, 'system':system, 'electrons':electrons}
        if calculation == 'relax':
            control.update(relax_settings)
            data['ions'] = {'ion_dynamics':'bfgs'}
        stream = io.StringIO()
        write_espresso_in(stream, atoms.copy(), input_data=data,
                          pseudopotentials=names, kpts=kpts, koffset=koffset)
        inputs[calculation+'.in'] = stream.getvalue()
    ph = {
        'prefix':'phonons', 'outdir':'./scratch', 'fildyn':'dyn',
        'tr2_ph':tr2_ph, 'ldisp':True,
        'nq1':qgrid[0], 'nq2':qgrid[1], 'nq3':qgrid[2],
    }
    # With ldisp, QE determines epsil for insulators itself. Do not confuse
    # epsil=False on this mesh input with removal of Born data from dyn1.
    stream = io.StringIO()
    write_espresso_ph(stream, input_data={'inputph':ph})
    inputs['ph.in'] = stream.getvalue()
    gamma = {
        'prefix':'phonons', 'outdir':'./scratch', 'fildyn':'gamma-no-born',
        'tr2_ph':tr2_ph, 'ldisp':False, 'epsil':False,
    }
    stream = io.StringIO()
    write_espresso_ph(stream, input_data={'inputph':gamma}, qpts=(0,0,0))
    inputs['ph_gamma_no_born.in'] = stream.getvalue()
    inputs['q2r.in'] = "&input\n fildyn='dyn',\n flfrc='force_constants.fc',\n zasr='no',\n/\n"
    steps = (['relax', 'regenerate-scf-from-relaxed-structure'] if relax else []) + [
        'scf', 'ph-mesh', 'ph-gamma-without-born',
        'preserve-original-gamma-and-replace-q2r-gamma', 'q2r',
        'compare-all-commensurate-q-frequencies',
    ]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.salmonpy-qe-', dir=dest.parent) as tmp:
        stage = Path(tmp)
        for name, text in inputs.items():
            (stage/name).write_text(text, encoding='utf-8')
        (stage/'pseudopotentials').mkdir()
        for symbol, data in potentials.items():
            (stage/'pseudopotentials'/names[symbol]).write_bytes(data)
        write(stage/'structure.extxyz', atoms.copy(), format='extxyz', parallel=False)
        files = {path.relative_to(stage).as_posix():_digest(path.read_bytes())
                 for path in sorted(stage.rglob('*')) if path.is_file()}
        report = {
            'format':_FORMAT, 'status':'prepared-not-run', 'calculation_started':False,
            'execution_ready':False,
            'pending':['external QE execution', 'all-q frequency validation'],
            'xc':xc, 'qgrid':qgrid, 'supercell_matrix':normalized_matrix,
            'settings':{'ecutwfc_ry':ecutwfc, 'ecutrho_ry':ecutrho, 'kpts':kpts, 'koffset':koffset,
                        'tr2_ph':tr2_ph, 'conv_thr_ry':conv_thr, 'electron_maxstep':electron_maxstep,
                        'mixing_beta':mixing_beta, 'occupations':occupations, 'smearing':smearing,
                        'degauss_ry':degauss, 'relax':relax, 'relax_settings':relax_settings},
            'scf_geometry':'template-before-relaxation' if relax else 'supplied-structure',
            'dielectric':dielectric,
            'nac_procedure':'preserve-original-gamma-then-replace-with-epsil-false',
            'step_order':steps,
            'pseudopotentials':{symbol:{'path':'pseudopotentials/'+names[symbol],
                                      'sha256':_digest(data)} for symbol, data in potentials.items()},
            'files':files,
        }
        _write(stage/'plan.json', report)
        _publish_stage(stage, dest)
    return verify_qe_phonon_plan(dest)


def verify_qe_phonon_plan(directory, *, manifest_sha256=None):
    """Verify staged bytes only; does not execute or certify convergence."""
    from .preparation import _relative, _read
    root = Path(directory).expanduser().absolute()
    raw = (root/'plan.json').read_bytes()
    if manifest_sha256 is not None and (not _sha(manifest_sha256) or _digest(raw) != manifest_sha256):
        raise InputError('QE plan manifest SHA256 differs')
    report = _read(root/'plan.json')
    if report.get('format') != _FORMAT or report.get('status') != 'prepared-not-run':
        raise InputError('unsupported QE phonon plan')
    if report.get('calculation_started') is not False or report.get('execution_ready') is not False:
        raise InputError('this interface verifies preparation-only plans')
    entries = report.get('files')
    if not isinstance(entries, dict) or not entries:
        raise InputError('QE input inventory required')
    paths = list(root.rglob('*'))
    if any(path.is_symlink() for path in paths):
        raise InputError('QE plan inventory must not contain symlinks')
    actual = {p.relative_to(root).as_posix() for p in paths if p.is_file()}
    if actual != set(entries) | {'plan.json'}:
        raise InputError('QE plan inventory differs')
    for name, digest in entries.items():
        _relative(name)
        if not _sha(digest) or _digest((root/name).read_bytes()) != digest:
            raise InputError('QE input SHA256 differs: ' + name)
    report['manifest_sha256'] = _digest(raw)
    report['directory'] = str(root)
    return report


def run_qe_phonons(plan, *, pw, ph, q2r, executable_sha256, launcher,
                   threads, timeout, directory, manifest_sha256=None):
    """Explicit external execution through q2r, with retained partial outputs.

    Caller-audited executable hashes are required. A returned result still needs
    force-constant/NAC import and all-q frequency validation before thermal use.
    """
    from ._qe_execution import run_qe_phonons as execute
    return execute(plan, pw=pw, ph=ph, q2r=q2r,
                   executable_sha256=executable_sha256, launcher=launcher,
                   threads=threads, timeout=timeout, directory=directory,
                   manifest_sha256=manifest_sha256)


def read_qe_phonons(result, *, frequency_tolerance_thz, reference=None, nac=None, asr=True):
    """Import and frequency-check QE force constants; see THERMAL_DISORDER guide."""
    from ._qe_phonon_import import read_qe_phonons as load
    return load(result, frequency_tolerance_thz=frequency_tolerance_thz,
                reference=reference, nac=nac, asr=asr)


def main(argv=None):
    """Prepare from an external JSON file, then exit; no calculation option."""
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    import argparse
    from ase.io import read
    parser = argparse.ArgumentParser(description='Prepare QE phonon inputs only; no calculation or submission.')
    parser.add_argument('--input', required=True, help='JSON conditions with local structure_file and pinned pseudopotentials')
    parser.add_argument('--output', required=True, help='NEW input directory')
    args = parser.parse_args(argv)
    source = Path(args.input).expanduser().absolute()
    from .preparation import _read
    conditions = _read(source)
    base = source.parent
    structure = conditions.pop('structure_file')
    structure_format = conditions.pop('structure_format', None)
    conditions['atoms'] = read(base/structure, format=structure_format, parallel=False)
    conditions['pseudopotentials'] = {
        symbol:UPFRef(base/record['path'], record['sha256'])
        for symbol, record in conditions['pseudopotentials'].items()
    }
    if 'directory' in conditions:
        raise InputError('use --output for the prepared directory')
    report = plan_qe_phonons(**conditions, directory=args.output)
    print(json.dumps({
        'status':report['status'],
        'calculation_started':False,
        'execution_ready':report['execution_ready'],
        'scf_geometry':report['scf_geometry'],
        'directory':str(Path(args.output).absolute()),
        'manifest_sha256':report['manifest_sha256'],
    }, indent=2))


if __name__ == '__main__':
    main()

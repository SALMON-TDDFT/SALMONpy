"""External QE stage orchestration; no phonon numerical algorithms here."""
from dataclasses import dataclass
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import time

from .errors import InputError, RuntimeFailure
from .preparation import _read, _write
from .runtime import _hash


@dataclass(frozen=True)
class QEPhononResult:
    """Retained external outputs; not yet a frequency-validated PhononModel."""
    directory: Path

    @property
    def report(self):
        return _read(self.directory/'run.json')

    @property
    def atoms(self):
        from ase.io import read
        return read(self.directory/'relaxed.extxyz', parallel=False)


def _markers(path):
    result = {'job_done':False, 'scf_converged':False, 'relax_converged':False, 'reported_nonconvergence':False, 'version':None}
    with path.open(errors='replace', encoding='utf-8') as stream:
        for line in stream:
            if 'JOB DONE.' in line:
                result['job_done'] = True
            if 'convergence has been achieved' in line.lower():
                result['scf_converged'] = True
            if re.search(r'convergence\s+(?:has\s+not\s+been|not)\s+achieved', line, re.IGNORECASE):
                result['reported_nonconvergence'] = True
            if 'bfgs converged' in line.lower():
                result['relax_converged'] = True
            version = re.search(r'Program\s+\S+\s+v\.?\s*([^\s]+)', line)
            if version:
                result['version'] = version.group(1)
    return result


def _step(root, report, name, program, input_name, launcher, env, timeout):
    log = root/(name+'.out')
    item = {
        'name':name,
        'command':[*launcher, str(program), '-in', input_name],
        'input_sha256':_hash(root/input_name),
        'status':'running',
    }
    report['stages'].append(item)
    _write(root/'run.json', report)
    start = time.monotonic()
    try:
        with log.open('wb') as output:
            completed = subprocess.run(item['command'], cwd=root, env=env,
                                       stdout=output, stderr=subprocess.STDOUT,
                                       timeout=timeout, check=False)
        item['returncode'] = completed.returncode
        item.update(_markers(log))
        if completed.returncode != 0 or not item['job_done'] or item['reported_nonconvergence']:
            raise RuntimeFailure(name+' did not finish successfully; inspect '+str(log))
        if name in ('scf','relax') and not item['scf_converged']:
            raise RuntimeFailure(name+' SCF did not converge; inspect '+str(log))
        if name == 'relax' and not item['relax_converged']:
            raise RuntimeFailure('relaxation did not converge; inspect '+str(log))
        item['status'] = 'completed'
    except Exception:
        item['status'] = 'failed'
        raise
    finally:
        item['elapsed_seconds'] = time.monotonic()-start
        if log.exists():
            item['output_sha256'] = _hash(log)
        _write(root/'run.json', report)


def _check_gamma(path, *, without_born):
    text = path.read_text(encoding='utf-8')
    match = re.search(r'\bq\s*=\s*\(([^)]+)\)', text, re.IGNORECASE)
    if match is None:
        raise InputError('cannot identify Gamma coordinates in '+str(path))
    try:
        q = [float(value.replace('D','e').replace('d','e')) for value in match.group(1).split()]
    except ValueError as error:
        raise InputError('invalid Gamma coordinates') from error
    if len(q) != 3 or any(not abs(value) <= 1e-10 for value in q):
        raise InputError('replacement requires Gamma, not a different q point')
    if without_born and re.search(r'dielectric\s+tensor|effective\s+charges',text,re.IGNORECASE):
        raise InputError('epsil=false Gamma output still contains dielectric/Born data')


def _relaxed_atoms(root, original):
    """QE XML fractional coordinates avoid rounded stdout lattice reconstruction."""
    import xml.etree.ElementTree as ET
    import numpy as np
    from ase.io.espresso import units
    path = root/'scratch/phonons.save/data-file-schema.xml'
    try:
        document = ET.parse(path).getroot()
        if document.get('Units') != 'Hartree atomic units':
            raise InputError('QE structure XML must declare Hartree atomic units')
        structure = document.find('output/atomic_structure')
        cell = np.array([[float(value) for value in structure.find('cell/'+name).text.split()]
                         for name in ('a1', 'a2', 'a3')])
        entries = structure.findall('atomic_positions/atom')
        positions = np.array([[float(value) for value in atom.text.split()] for atom in entries])
        if (cell.shape != (3, 3) or positions.shape != (len(original), 3)
                or not np.isfinite(cell).all() or not np.isfinite(positions).all()):
            raise InputError('QE structure XML has invalid cell/coordinates')
        if ([atom.get('name') for atom in entries] != original.get_chemical_symbols()
                or not np.allclose(cell*units['Bohr'], original.cell, rtol=0, atol=1e-7)):
            raise InputError('QE XML changed the fixed cell or species ordering')
        fractional = np.linalg.solve(cell.T, positions.T).T
    except (OSError, ET.ParseError, AttributeError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        raise InputError('invalid QE relaxed-structure XML') from error
    atoms = original.copy()
    atoms.set_scaled_positions(fractional)
    shutil.copyfile(path, root/'relaxed-structure.xml')
    return atoms


def run_qe_phonons(plan, *, pw, ph, q2r, executable_sha256, launcher,
                   threads, timeout, directory, manifest_sha256=None):
    """Explicitly run external QE through q2r; retain every partial-stage log.

    executable_sha256 pins caller-audited binaries. This verifies their bytes,
    not their eigensolver audit or physical validity. launcher is a complete
    site-supplied prefix, e.g. ['mpiexec','-n','4'], or [] for serial execution.
    The returned result is NOT frequency validated and cannot yet generate SDM.
    """
    from .qe_phonons import verify_qe_phonon_plan, _positive, _integer, _sha
    from ase.io import read, write
    from ase.io.espresso import write_espresso_in
    import f90nml
    import numpy as np

    if isinstance(plan, dict):
        if not isinstance(plan.get('directory'), str) or not _sha(plan.get('manifest_sha256')):
            raise InputError('prepared plan handle needs directory and manifest_sha256')
        if manifest_sha256 is None:
            manifest_sha256 = plan['manifest_sha256']
        plan = plan['directory']
    source = Path(plan).expanduser().absolute()
    record = verify_qe_phonon_plan(source, manifest_sha256=manifest_sha256)
    threads = _integer(threads, 'threads')
    timeout = _positive(timeout, 'timeout')
    if not isinstance(launcher, (list,tuple)) or any(not isinstance(v,str) or not v for v in launcher):
        raise InputError('launcher must be an explicit argument list')
    mpi = sys.modules.get('mpi4py.MPI')
    if any(key in os.environ for key in ('OMPI_COMM_WORLD_RANK','PMI_RANK','PMIX_RANK','MPI_LOCALRANKID','SLURM_PROCID')) or (
            mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized()):
        raise InputError('launch external QE from a serial driver, not from inside an MPI rank')
    programs = {key:Path(path).expanduser().resolve() for key,path in {'pw':pw,'ph':ph,'q2r':q2r}.items()}
    if not isinstance(executable_sha256, dict) or set(executable_sha256) != set(programs):
        raise InputError('pinned SHA256 values for pw, ph and q2r are required')
    for name, path in programs.items():
        digest = executable_sha256[name]
        if not _sha(digest) or not path.is_file() or not os.access(path, os.X_OK) or _hash(path) != digest:
            raise InputError('validated executable SHA256 differs or file is not executable: '+name)
    root = Path(directory).expanduser().absolute()
    if root == source or source in root.parents or root in source.parents:
        raise InputError('run and plan directories must be separate, nonnested directories')
    root.mkdir(parents=True, exist_ok=False)
    report = {
        'status':'running', 'plan_manifest_sha256':record['manifest_sha256'],
        'stages':[], 'executables':{name:{'path':str(path),'sha256':executable_sha256[name]}
                                  for name,path in programs.items()},
        'xc':record['xc'], 'qgrid':record['qgrid'], 'supercell_matrix':record['supercell_matrix'],
        'pseudopotentials':record['pseudopotentials'], 'frequency_validation':'pending',
        'NAC_import':'pending', 'dielectric':record['dielectric'],
        'occupations':record['settings']['occupations'],
    }
    _write(root/'run.json', report)
    try:
        for name in record['files']:
            destination = root/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source/name, destination)
            if _hash(destination) != record['files'][name]:
                raise InputError('prepared input changed during staging: '+name)
        shutil.copyfile(source/'plan.json', root/'source-plan.json')
        if _hash(root/'source-plan.json') != record['manifest_sha256']:
            raise InputError('QE plan SHA256 changed during staging')
        original = read(root/'structure.extxyz', parallel=False)
        env = os.environ.copy()
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
            env[key] = str(threads)
        if record['settings']['relax']:
            _step(root,report,'relax',programs['pw'],'relax.in',launcher,env,timeout)
            atoms = _relaxed_atoms(root, original)
            report['relaxed_qe_xml_sha256'] = _hash(root/'relaxed-structure.xml')
            report['relaxed_geometry_source'] = 'QE XML fractional coordinates in the exact fixed input cell'
            data = f90nml.read(root/'scf.in')
            with (root/'scf.in').open('w', encoding='utf-8') as stream:
                write_espresso_in(stream,atoms,input_data=dict(data),
                                  pseudopotentials={symbol:Path(value['path']).name for symbol,value in record['pseudopotentials'].items()},
                                  kpts=record['settings']['kpts'],koffset=record['settings']['koffset'])
        else:
            atoms = original.copy()
        atoms.calc = None
        write(root/'relaxed.extxyz',atoms,format='extxyz',parallel=False)
        _step(root,report,'scf',programs['pw'],'scf.in',launcher,env,timeout)
        _step(root,report,'ph',programs['ph'],'ph.in',launcher,env,timeout)
        _step(root,report,'gamma',programs['ph'],'ph_gamma_no_born.in',launcher,env,timeout)
        _check_gamma(root/'dyn1', without_born=False)
        _check_gamma(root/'gamma-no-born', without_born=True)
        shutil.copy2(root/'dyn1',root/'gamma-original.dyn')
        report['gamma_original_sha256'] = _hash(root/'gamma-original.dyn')
        shutil.copy2(root/'gamma-no-born',root/'dyn1')
        report['gamma_q2r_sha256'] = _hash(root/'dyn1')
        _step(root,report,'q2r',programs['q2r'],'q2r.in',launcher,env,timeout)
        if not (root/'force_constants.fc').is_file() or (root/'force_constants.fc').stat().st_size == 0:
            raise RuntimeFailure('q2r completed without a force-constant file')
        report['force_constants_sha256'] = _hash(root/'force_constants.fc')
        report['relaxed_structure_sha256'] = _hash(root/'relaxed.extxyz')
        report['status'] = 'q2r-completed-not-frequency-validated'
        _write(root/'run.json',report)
        return QEPhononResult(root)
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = str(error)
        _write(root/'run.json',report)
        failure = RuntimeFailure('QE workflow failed; retained outputs: '+str(root))
        failure.directory = root
        raise failure from error

"""Explicit local input staging and offline transfer verification.

Local staging never acquires data. The explicit prepare_material_sources entry
may download caller-selected PP references only with allow_download=True.
No installation or backend discovery. Only run_structure_batch invokes an
explicit caller runner; preparation/verification never execute it. Trusted
configuration resolvers run only during prepare_inputs, not verify_inputs.
"""
import argparse
import ast
import symtable
import tokenize
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import unicodedata

from .config import _copy_json, resolve_materials
from .errors import InputError

__all__ = ['read_structure_batch_results', 'prepare_structure_batch', 'verify_structure_batch', 'run_structure_batch', 'verify_material_sources', 'prepare_material_sources', 'prepare_inputs', 'prepare_fdtd', 'prepare_dft', 'prepare_tddft', 'verify_inputs', 'preflight_inputs', 'check_job']
# Conservative inventory for the offline checker. Keep package reads covered
# even when a particular snapshot uses only the JSON syntax check.
_CHECK_JOB_DATA = ('optical_data/catalog.json', 'pseudopotential_catalog.json')
_SCHEMA = 'salmonpy.input-bundle/1'
_GENERATED = {'materials.json', 'resolved.json', 'manifest.json'}
_DIGEST = re.compile(r'[0-9a-f]{64}\Z')


def _relative(name):
    if not isinstance(name, str) or not name or '\\' in name:
        raise InputError('asset name must be a portable relative POSIX path')
    path = PurePosixPath(name)
    if path.is_absolute() or path.as_posix() != name:
        raise InputError(f'unsafe asset name: {name!r}')
    for part in name.split('/'):
        stem = part.split('.')[0].upper()
        if (part in ('', '.', '..') or part.endswith((' ', '.'))
                or any(c in '<>:"|?*' or ord(c) < 32 for c in part)
                or stem in {'CON', 'PRN', 'AUX', 'NUL'}
                or re.fullmatch(r'(COM|LPT)[1-9]', stem)):
            raise InputError(f'unsafe asset name: {name!r}')
    return path


def _names(names, *, assets=False):
    """Reject cross-platform filename and parent-directory collisions."""
    canonical = {}
    files = set(names)
    for name in names:
        path = _relative(name)
        if assets and path.parts[0].casefold() in _GENERATED:
            raise InputError(f'reserved asset name: {name}')
        for i in range(1, len(path.parts) + 1):
            prefix = '/'.join(path.parts[:i])
            key = unicodedata.normalize('NFC', prefix).casefold()
            if key in canonical and canonical[key] != prefix:
                raise InputError(f'case-colliding asset path: {name}')
            canonical[key] = prefix
            if i < len(path.parts) and prefix in files:
                raise InputError(f'file/directory collision: {name}')


def _hash(path):
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _record(path, provenance):
    digest, size = _hash(path)
    return {'sha256': digest, 'size': size, 'provenance': provenance}


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False,
                               sort_keys=True, indent=2) + '\n', encoding='utf-8')


def _read(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise InputError(f'duplicate JSON key: {key!r}')
            result[key] = value
        return result
    try:
        if path.stat().st_size > 16 * 1024 * 1024:
            raise InputError('input bundle manifest exceeds 16 MiB')
        return _copy_json(json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=pairs))
    except (ValueError, RecursionError) as exc:
        raise InputError(f'invalid input bundle manifest: {exc}') from exc


def _publish_stage(stage,dest):
    """Reserve a new destination; never delete a pre-existing directory."""
    dest.mkdir(exist_ok=False)
    try:
        for child in stage.iterdir():child.rename(dest/child.name)
    except BaseException:
        shutil.rmtree(dest)
        raise


def _prepare_native(directory,kind,input_name,input_data,assets,metadata,*,expected_hashes=None):
    """Common input-only publication for native payloads and explicit files."""
    dest=Path(directory).expanduser().absolute()
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    manifest=f'salmonpy-prepared-{kind}.json'
    if set(assets)&{input_name,manifest}:raise InputError('asset collides with a prepared input filename')
    _names([*assets,input_name,manifest])
    payloads={input_name:input_data,**assets}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.salmonpy-{kind}-',dir=dest.parent) as temporary:
        stage=Path(temporary);entries={}
        for name,data in payloads.items():
            target=stage/name;target.parent.mkdir(parents=True,exist_ok=True)
            if isinstance(data,bytes):target.write_bytes(data)
            else:shutil.copyfile(data,target)
            digest,size=_hash(target)
            if expected_hashes is not None and name in expected_hashes and digest!=expected_hashes[name]:
                raise InputError('initial guess changed while staging: '+name)
            entries[name]={'sha256':digest,'size':size}
        _write(stage/manifest,{'schema':f'salmonpy.prepared-{kind}/1','status':'prepared-not-run',
                              'input':input_name,**metadata,'files':entries})
        _publish_stage(stage,dest)
    return dest



def prepare_material_sources(structure, directory, *, material_id, xc, relativity,
                             selections=None, allow_download=False):
    """Save structure/provenance and PP candidates, optionally selected downloads.

    This is source preparation, not a complete DFT input or a calculation.
    Missing candidates/selections stay explicit; physical settings are not chosen.
    """
    from dataclasses import asdict
    from .structure import StructureInput
    from .config import _identifier
    from .pseudopotentials import candidates_for_elements, catalog_reference, download
    from ase.io import write

    if not isinstance(structure, StructureInput):
        raise InputError('StructureInput required')
    _identifier(material_id, 'material_id')
    if type(allow_download) is not bool:
        raise InputError('allow_download must be boolean')
    atoms = structure.atoms
    candidates = candidates_for_elements(atoms.get_chemical_symbols(), xc=xc, relativity=relativity)
    selections = {} if selections is None else dict(selections)
    selected = {}
    for symbol, identifier in selections.items():
        if symbol not in candidates['elements']:
            raise InputError('selected element is not in the structure: ' + str(symbol))
        reference = catalog_reference(identifier)
        if identifier not in [item['catalog_id'] for item in candidates['elements'][symbol]]:
            raise InputError('selected potential differs from the requested element/XC/relativity')
        selected[symbol] = reference
    dest = Path(directory).expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.salmonpy-material-', dir=dest.parent) as tmp:
        stage = Path(tmp)
        write(stage / 'structure.extxyz', atoms, format='extxyz', parallel=False)
        provenance = structure.record()
        raw = provenance.pop('source_payload_json', None)
        if raw is not None:
            (stage / 'source-structure.json').write_text(raw, encoding='utf-8')
        _write(stage / 'structure-source.json', provenance)
        _write(stage / 'candidates.json', candidates)
        files = {}
        for symbol, reference in selected.items():
            if allow_download:
                parent = stage / 'pseudopotentials'
                parent.mkdir(exist_ok=True)
                path = download(reference, parent / symbol, allow_download=True)
                files[symbol] = path.relative_to(stage).as_posix()
        entries = {path.relative_to(stage).as_posix(): _record(path, {})
                   for path in stage.rglob('*') if path.is_file()}
        report = {
            'schema': 'salmonpy.material-sources/1',
            'material_id': material_id,
            'status': 'prepared-not-run', 'calculation_started': False,
            'xc': xc, 'relativity': relativity,
            'structure': 'structure.extxyz', 'provenance': 'structure-source.json',
            'candidate_file': 'candidates.json',
            'selected_references': {symbol: asdict(ref) for symbol, ref in selected.items()},
            'potential_files': files,
            'unselected_elements': [symbol for symbol in candidates['elements'] if symbol not in selected],
            'missing_candidates': candidates['missing'],
            'pending_downloads': [symbol for symbol in selected if symbol not in files],
            'potential_files_complete': set(files) == set(candidates['elements']),
            'DFT_input_ready': False,
            'files': entries,
            'scope': 'Source records only. No grid/k mesh/charge/magnetism/DFT settings or physical certification inferred.',
        }
        _write(stage / 'material-sources.json', report)
        _publish_stage(stage, dest)
    return dest


def verify_material_sources(directory, *, manifest_sha256=None):
    """Read-only integrity check after transfer; no acquisition or calculation."""
    root = Path(directory).expanduser().absolute()
    if root.is_symlink() or not root.is_dir():
        raise InputError('material source bundle must be a real directory')
    manifest = root / 'material-sources.json'
    if manifest.is_symlink() or not manifest.is_file():
        raise InputError('missing material-sources.json')
    digest = _hash(manifest)[0]
    if manifest_sha256 is not None and manifest_sha256 != digest:
        raise InputError('material source manifest checksum mismatch')
    data = _read(manifest)
    if data.get('schema') != 'salmonpy.material-sources/1' or not isinstance(data.get('files'), dict):
        raise InputError('unsupported material source manifest')
    entries = data['files']
    if not {'structure.extxyz', 'structure-source.json', 'candidates.json'} <= entries.keys():
        raise InputError('material source manifest is missing required files')
    references = [data.get('structure'), data.get('provenance'), data.get('candidate_file')]
    references.extend(data.get('potential_files', {}).values())
    if any(not isinstance(name, str) or name not in entries for name in references):
        raise InputError('material source references must be inventoried files')
    _names(entries)
    for name, record in entries.items():
        if (not isinstance(record, dict) or not isinstance(record.get('sha256'), str)
                or _DIGEST.fullmatch(record['sha256']) is None
                or type(record.get('size')) is not int or record['size'] < 0):
            raise InputError('invalid material source file record: ' + name)
        path = root / name
        if (any((root / parent).is_symlink() for parent in PurePosixPath(name).parents)
                or path.is_symlink() or not path.is_file()):
            raise InputError('missing/non-regular material source file: ' + name)
        if _hash(path) != (record.get('sha256'), record.get('size')):
            raise InputError('material source file checksum mismatch: ' + name)
    return {'schema': 'salmonpy.material-sources-verification/1',
            'manifest_sha256': digest, 'verified_files': len(data['files']),
            'record': data, 'calculation_started': False,
            'scope': 'Declared file integrity, not physical suitability or DFT readiness.'}

def prepare_structure_batch(items, directory, *, structure_format='extxyz', base_directory='.'):
    """Stage independent structures/settings/assets only; never call a solver.

    items maps item IDs to structure, material_id, conditions and optional files.
    Arbitrary backend settings remain in conditions; no defaults are inferred.
    Choose pymatgen-json to retain pymatgen-specific attributes.
    """
    from .structure import StructureInput
    from .config import _identifier, _object

    if not isinstance(items, dict) or not items:
        raise InputError('items must be a nonempty mapping')
    if structure_format not in ('extxyz', 'pymatgen-json'):
        raise InputError('batch structure_format must be extxyz or pymatgen-json')
    checked = []
    for item_id, item in items.items():
        _identifier(item_id, 'item ID')
        _object(item, item_id, ('structure', 'material_id', 'conditions'), ('files',))
        _identifier(item['material_id'], 'material_id')
        if not isinstance(item['structure'], StructureInput) or not isinstance(item['conditions'], dict):
            raise InputError('each item requires StructureInput and conditions mapping')
        conditions = _copy_json(item['conditions'])
        assets = item.get('files', {})
        if not isinstance(assets, dict):
            raise InputError('files must map relative destination names to local files')
        structure_name = 'structure.json' if structure_format == 'pymatgen-json' else 'structure.extxyz'
        _names([*assets, structure_name, 'conditions.json', 'structure-source.json'])
        if set(assets) & {structure_name, 'conditions.json', 'structure-source.json'}:
            raise InputError('asset collides with batch input metadata')
        sources = {}
        for name, source in assets.items():
            source = Path(source).expanduser()
            source = source if source.is_absolute() else Path(base_directory).expanduser() / source
            if source.is_symlink() or not source.is_file():
                raise InputError('asset must be an existing regular file: ' + str(source))
            sources[name] = source
        checked.append((item_id, item, conditions, sources, structure_name))
    dest = Path(directory).expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.salmonpy-batch-', dir=dest.parent) as tmp:
        stage = Path(tmp)
        entries = []
        for index, (item_id, item, conditions, assets, structure_name) in enumerate(checked):
            folder = stage / 'items' / f'{index:06d}'
            folder.mkdir(parents=True)
            item['structure'].write(folder / structure_name, format=structure_format)
            _write(folder / 'conditions.json', conditions)
            _write(folder / 'structure-source.json', item['structure'].record())
            for name, source in assets.items():
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            entries.append({
                'id': item_id,
                'material_id': item['material_id'],
                'structure': (folder / structure_name).relative_to(stage).as_posix(),
                'format': structure_format,
                'conditions': (folder / 'conditions.json').relative_to(stage).as_posix(),
                'provenance': (folder / 'structure-source.json').relative_to(stage).as_posix(),
            })
        files = {path.relative_to(stage).as_posix(): _record(path, {})
                 for path in stage.rglob('*') if path.is_file()}
        _write(stage / 'structure-batch.json', {
            'schema': 'salmonpy.structure-batch/1',
            'status': 'prepared-not-run',
            'items': entries,
            'files': files,
        })
        _publish_stage(stage, dest)
    return dest


def verify_structure_batch(directory, *, manifest_sha256=None):
    """Verify local batch inputs without loading structures or invoking user code."""
    from .config import _identifier

    root = Path(directory).expanduser().absolute()
    manifest = root / 'structure-batch.json'
    if root.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise InputError('expected a real structure batch input directory')
    digest = _hash(manifest)[0]
    if manifest_sha256 is not None and digest != manifest_sha256:
        raise InputError('structure batch manifest checksum mismatch')
    data = _read(manifest)
    if (data.get('schema') != 'salmonpy.structure-batch/1'
            or not isinstance(data.get('items'), list) or not data['items']
            or not isinstance(data.get('files'), dict)):
        raise InputError('invalid structure batch manifest')
    files = data['files']
    _names(files)
    seen = set()
    for item in data['items']:
        if not isinstance(item, dict):
            raise InputError('invalid batch item')
        _identifier(item.get('id'), 'item ID')
        _identifier(item.get('material_id'), 'material_id')
        if item['id'] in seen or item.get('format') not in ('extxyz', 'pymatgen-json'):
            raise InputError('duplicate item ID or unsupported structure format')
        seen.add(item['id'])
        if any(not isinstance(item.get(key), str) or item[key] not in files
               for key in ('structure', 'conditions', 'provenance')):
            raise InputError('batch item references must be inventoried files')
    for name, entry in files.items():
        path = root / name
        if (not isinstance(entry, dict) or not isinstance(entry.get('sha256'), str)
                or _DIGEST.fullmatch(entry['sha256']) is None
                or type(entry.get('size')) is not int or entry['size'] < 0):
            raise InputError('invalid batch file record: ' + name)
        if (path.is_symlink() or not path.is_file()
                or any((root / parent).is_symlink() for parent in PurePosixPath(name).parents)):
            raise InputError('missing/nonregular batch file: ' + name)
        if _hash(path) != (entry['sha256'], entry['size']):
            raise InputError('batch file checksum mismatch: ' + name)
    for item in data['items']:
        for key in ('conditions', 'provenance'):
            if not isinstance(_read(root / item[key]), dict):
                raise InputError('batch conditions and provenance must be JSON mappings')
    return {'record': data, 'manifest_sha256': digest, 'calculation_started': False}


def read_structure_batch_results(directory, *, verify=True, manifest_sha256=None):
    """Read saved outcomes/records without inputs, callbacks, solvers or MPI.

    Record-file hashes and item/material/outcome bindings are always checked.
    verify=False skips only referenced evidence-file checks for quick metadata
    inspection. Input-bundle integrity remains a separate verify_structure_batch
    operation; this reader does not require old prepared inputs to be present.
    """
    from .outputs import _member, read_research_record
    from .config import _identifier

    root = Path(directory).expanduser().resolve()
    payload = (root / 'batch-results.json').read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if manifest_sha256 is not None and digest != manifest_sha256:
        raise InputError('batch results manifest checksum mismatch')
    report = json.loads(payload)
    if (not isinstance(report, dict) or report.get('schema') != 'salmonpy.structure-batch-results/1'
            or report.get('status') not in ('running', 'finished', 'interrupted')
            or not isinstance(report.get('items'), list)):
        raise InputError('unsupported batch results manifest')
    counts = {name: 0 for name in ('prepared', 'completed', 'failed', 'interrupted', 'not-run', 'not-selected')}
    records = {}
    for item in report['items']:
        if not isinstance(item, dict):
            raise InputError('invalid saved batch item')
        key = _identifier(item.get('id'), 'item ID')
        _identifier(item.get('material_id'), 'material_id')
        outcome = item.get('outcome')
        if key in records or outcome not in counts:
            raise InputError('duplicate item ID or unknown saved outcome')
        counts[outcome] += 1
        if outcome in ('not-run', 'not-selected'):
            if 'record' in item or 'record_sha256' in item:
                raise InputError('unexecuted batch item must not reference a result record')
            records[key] = None
            continue
        if (not isinstance(item.get('record'), str)
                or not isinstance(item.get('record_sha256'), str)
                or _DIGEST.fullmatch(item['record_sha256']) is None):
            raise InputError('missing batch result record reference')
        path = _member(root, item['record'])
        if path.is_symlink():
            raise InputError('batch result record must be a regular file')
        record = read_research_record(path, verify=verify, manifest_sha256=item['record_sha256'])
        if (record['material']['id'] != item['material_id']
                or record['material'].get('batch_item_id') != key or record['outcome'] != outcome):
            raise InputError('batch item identity/outcome differs from result record')
        records[key] = record
    return {
        'schema': 'salmonpy.structure-batch-summary/1',
        'manifest_sha256': digest,
        'report': report,
        'counts': counts,
        'records': records,
        'evidence_files_verified': bool(verify),
        'input_bundle_verified': False,
        'calculation_started': False,
    }


def _batch_result_payload(value, *, report_directory):
    """One optional result-export contract; no backend discovery or imports."""
    if not isinstance(value, dict):
        export = getattr(value, 'research_record_data', None)
        if not callable(export):
            raise InputError('runner must return a mapping or an object with research_record_data')
        value = export(report_directory=report_directory)
    if not isinstance(value, dict):
        raise InputError('research_record_data must return a mapping')
    allowed = {'conditions', 'results', 'convergence', 'cost', 'artifacts', 'scientific_assessment', 'outcome'}
    if set(value) - allowed:
        raise InputError('unknown runner result fields: ' + str(sorted(set(value) - allowed)))
    value = dict(value)
    for name in ('conditions', 'results', 'convergence', 'cost', 'artifacts'):
        if name in value and not isinstance(value[name], dict):
            raise InputError('runner result field must be a mapping: ' + name)
    return value


def run_structure_batch(directory, output_directory, *, runner=None, item_ids=None, manifest_sha256=None,
                        comm=None, group_sizes=None, runner_factory=None):
    """Explicit sequential execution, with independent inputs and research records.

    runner(structure, conditions, *, item_id, material_id, input_directory,
           output_directory) returns a mapping or a result implementing
    research_record_data(report_directory=...). Requested and recorded conditions
    are preserved separately when the result supplies recorded conditions.
    No automatic MPI launch. Adapters own solver cleanup and must not modify inputs.
    Ordinary exceptions fail only that item; interrupts are recorded and re-raised.
    With explicit comm/group_sizes, all subgroup ranks call runner with comm=group;
    only group leaders write records, and caller rank zero returns the final report.
    Alternatively runner_factory(comm=group, work_directory=...) returns a context
    manager yielding one runner for the entire group queue, closed before MPI detach.
    No nested mpiexec. Group-aware runners own collective solver cleanup.
    """
    if comm is not None:
        from .mpi_batch import run_structure_batch_mpi
        return run_structure_batch_mpi(
            directory, output_directory, runner=runner, comm=comm,
            group_sizes=group_sizes, item_ids=item_ids, manifest_sha256=manifest_sha256,
            runner_factory=runner_factory)
    if runner_factory is not None:
        raise InputError('runner_factory requires an explicit caller communicator')
    if group_sizes is not None:
        raise InputError('group_sizes requires an explicit caller communicator')
    if not callable(runner):
        raise InputError('an explicit runner callable is required')
    verified = verify_structure_batch(directory, manifest_sha256=manifest_sha256)
    return _run_verified_structure_batch(
        directory, output_directory, runner=runner, item_ids=item_ids, verified=verified)


def _run_verified_structure_batch(directory, output_directory, *, runner, item_ids, verified):
    """Internal execution using this invocation's already verified input inventory."""
    import os
    import time
    from .errors import SCFReviewRequired
    from .outputs import save_research_record
    from .structure import StructureInput

    items = verified['record']['items']
    ids = {item['id'] for item in items}
    if item_ids is None:
        selected = ids
    else:
        if not isinstance(item_ids, (list, tuple)) or any(not isinstance(key, str) for key in item_ids):
            raise InputError('item_ids must be a list of explicit item IDs')
        selected = set(item_ids)
        if len(selected) != len(item_ids) or not selected <= ids:
            raise InputError('duplicate or unknown item selection')
    root = Path(directory).expanduser().absolute()
    dest = Path(output_directory).expanduser().absolute()
    if dest == root or root in dest.parents or dest == root.resolve() or root.resolve() in dest.resolve().parents:
        raise InputError('batch outputs must be outside prepared inputs')
    dest.mkdir(parents=True, exist_ok=False)
    for name in ('records', 'runs', 'diagnostics'):
        (dest / name).mkdir()
    report = {
        'schema': 'salmonpy.structure-batch-results/1',
        'input_manifest_sha256': verified['manifest_sha256'],
        'input_manifest': Path(os.path.relpath(root / 'structure-batch.json', dest)).as_posix(),
        'execution': 'sequential-caller-runner',
        'status': 'running',
        'items': [{'id': item['id'], 'material_id': item['material_id'],
                   'outcome': 'not-run' if item['id'] in selected else 'not-selected'}
                  for item in items],
    }

    def publish():
        temporary = dest / '.batch-results.json.tmp'
        _write(temporary, report)
        temporary.replace(dest / 'batch-results.json')

    def save_item(payload):
        payload = dict(payload)
        artifacts = {name: path if Path(path).is_absolute() else work / path
                     for name, path in payload.pop('artifacts', {}).items()}
        recorded_conditions = payload.pop('conditions', None)
        record_conditions = (conditions if recorded_conditions is None else
                             {'requested': conditions, 'recorded': recorded_conditions})
        cost = dict(payload.pop('cost', {}))
        elapsed = time.monotonic() - start
        cost.setdefault('adapter_elapsed_seconds', elapsed)
        cost.setdefault('adapter_elapsed_scope', 'host wall clock for item setup, runner and result collection')
        if 'elapsed_seconds' not in cost:
            cost['elapsed_seconds'] = elapsed
            cost['elapsed_scope'] = cost['adapter_elapsed_scope']
        cost.setdefault('peak_rss_bytes', None)
        return save_research_record(
            record_path,
            material={'id': item['material_id'], 'batch_item_id': item['id'], 'structure': provenance},
            conditions=record_conditions,
            results=payload.pop('results', {}),
            convergence=payload.pop('convergence', {'status': 'not-assessed'}),
            cost=cost,
            outcome=payload.pop('outcome', 'completed'),
            artifacts=artifacts,
            scientific_assessment=payload.pop('scientific_assessment', None),
        )

    publish()
    try:
        for index, (item, status) in enumerate(zip(items, report['items'])):
            if item['id'] not in selected:
                continue
            work = dest / 'runs' / f'{index:06d}'
            work.mkdir()
            record_path = dest / 'records' / f'{index:06d}.json'
            conditions = _read(root / item['conditions'])
            provenance = _read(root / item['provenance'])
            interrupted = None
            start = time.monotonic()
            try:
                structure = StructureInput.from_file(root / item['structure'], format=item['format'])
                result = runner(structure, _copy_json(conditions), item_id=item['id'],
                                material_id=item['material_id'],
                                input_directory=(root / item['structure']).parent,
                                output_directory=work)
                payload = _batch_result_payload(result, report_directory=dest / 'diagnostics' / f'{index:06d}')
                record = save_item(payload)
            except (Exception, KeyboardInterrupt, SystemExit) as exc:
                interrupted = exc if isinstance(exc, (KeyboardInterrupt, SystemExit)) else None
                review = isinstance(exc, SCFReviewRequired)
                payload = {}
                collection_error = None
                if review and callable(getattr(exc.result, 'research_record_data', None)):
                    try:
                        payload = _batch_result_payload(exc.result, report_directory=None)
                    except Exception as failed_collection:
                        collection_error = str(failed_collection)
                payload['results'] = dict(payload.get('results', {}))
                payload['results']['error'] = {'type': type(exc).__name__, 'message': str(exc)}
                if collection_error is not None:
                    payload['results']['collection_error'] = collection_error
                payload['convergence'] = dict(payload.get('convergence', {}))
                payload['convergence']['status'] = 'review-required' if review else 'not-assessed'
                payload['artifacts'] = dict(payload.get('artifacts', {}))
                if review and exc.report_directory is not None:
                    for name in ('report.json', 'residuals.csv', 'residuals.png'):
                        candidate = Path(exc.report_directory) / name
                        if candidate.is_file():
                            payload['artifacts'][name] = candidate
                payload['outcome'] = 'interrupted' if interrupted is not None or review else 'failed'
                try:
                    record = save_item(payload)
                except Exception as failed_collection:
                    # Invalid optional result metadata must not conceal the primary error.
                    record = save_item({
                        'results': {'error': {'type': type(exc).__name__, 'message': str(exc)},
                                    'collection_error': str(failed_collection)},
                        'convergence': {'status': 'review-required' if review else 'not-assessed'},
                        'outcome': payload['outcome'],
                    })
            status.update(outcome=record['outcome'], record=record_path.relative_to(dest).as_posix(),
                          record_sha256=_hash(record_path)[0])
            publish()
            if interrupted is not None:
                raise interrupted
    except BaseException:
        report['status'] = 'interrupted'
        publish()
        raise
    report['status'] = 'finished'
    publish()
    return report


def prepare_fdtd(calculation,directory,*,mpi=None):
    """Write native FDTD inputs only; return a NEW directory, never execute."""
    from .fdtd import FDTD,FDTDMPI,PreparedFDTD,_COORDINATE_ARRAYS
    from .errors import InputTypeError
    if not isinstance(calculation,(FDTD,PreparedFDTD)):raise InputTypeError('calculation must be FDTD or PreparedFDTD')
    if mpi is not None and not isinstance(mpi,FDTDMPI):raise InputTypeError('mpi must be FDTDMPI')
    dest=Path(directory).expanduser().absolute()
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    if calculation.geometry.grid.cell_faces is not None:
        if mpi is not None:raise InputError('coordinate FDTD uses a caller-owned communicator, not FDTDMPI')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.prepare-fdtd-',dir=dest.parent) as temporary:
            stage=Path(temporary)
            calculation._write_coordinate_input(stage/'fdtd.json')
            files={}
            for name in ('fdtd.json',*_COORDINATE_ARRAYS):
                digest,size=_hash(stage/name);files[name]={'sha256':digest,'size':size}
            _write(stage/'salmonpy-prepared-fdtd.json',
                   {'schema':'salmonpy.prepared-fdtd/1','status':'prepared-not-run','input':'fdtd.json',
                    'ranks':1,'execution':'coordinate-state','calculation_started':False,'mpi_grid':None,'files':files})
            _publish_stage(stage,dest)
        return dest
    text=calculation.input_text() if mpi is None else mpi.input_text(calculation)
    assets={name:value.encode('utf-8') for name,value in calculation.input_assets().items()}
    coordinate=calculation.geometry.grid.cell_faces is not None
    return _prepare_native(directory,'fdtd','fdtd.json' if coordinate else 'inputfile',text.encode('utf-8'),assets,
                           {'ranks':1 if mpi is None else mpi.ranks,
                            'execution':'coordinate-state' if coordinate else 'uniform-executable',
                            'calculation_started':False,
                            'mpi_grid':None if mpi is None else list(mpi.grid)})


def prepare_dft(calculation,directory,*,scf=None,save_restart=True,initial_guess=None):
    """Write a fresh DFT input and immutable PP/symmetry assets, without SCF.

    Optional explicit initial_guess stages the authenticated wavefunction seed.
    No runtime is loaded or started; its required checksum is recorded.
    """
    from .dft import DFT,SCFSettings,_restart_output_text,_initial_guess_source,_initial_guess_text,_GUESS_FILES
    from .errors import InputTypeError
    if not isinstance(calculation,DFT):raise InputTypeError('calculation must be DFT')
    scf=SCFSettings() if scf is None else scf
    text=_restart_output_text(calculation.input_text(scf),save_restart)
    metadata={'xc':calculation.xc,'save_restart':save_restart}
    if calculation.spin_orbit:metadata['spin_orbit']=True
    if any(p.reference is not None for p in calculation.pseudopotentials):
        from dataclasses import asdict
        metadata['pseudopotential_sources']=[None if p.reference is None else asdict(p.reference)
                                           for p in calculation.pseudopotentials]
    libxc_hybrid=calculation.xc.startswith('hyb_gga_xc_')
    if libxc_hybrid:
        if initial_guess is not None:
            raise InputError('Libxc hybrids require a fresh SCF')
        metadata['required_libxc_hybrid']=calculation.xc
        metadata['required_runtime_profile']='fast-pr'
    if calculation.xc in ('hse06','pbe0'):metadata['required_runtime_profile']='fast-pr'
    # Record the same GS protocol probes NativeGSSession.run checks for PBE0 and Libxc hybrids.
    if calculation.xc=='pbe0' or libxc_hybrid:
        if calculation.boundary=='isolated':
            if initial_guess is not None:
                raise InputError('molecular PBE0 requires a fresh SCF')
            metadata['required_gs_molecular_pbe0_protocol']=1
        elif calculation.spin_orbit:
            if initial_guess is not None:
                raise InputError('periodic SOC PBE0 requires a fresh SCF')
            cell=calculation.cell
            general=(any(cell[i,j]!=0 for i in range(3) for j in range(3) if i!=j)
                     or any(cell[i,i]<=0 for i in range(3)))
            metadata['required_gs_soc_pbe0_protocol']=2 if general else 1
        else:
            metadata['required_gs_pbe0_protocol']=1
    assets=dict(calculation.input_assets);expected={}
    if initial_guess is not None:
        source,record=_initial_guess_source(calculation,initial_guess,directory,optimizer=scf.optimizer)
        text=_initial_guess_text(text)
        metadata['required_executable_sha256']=record['executable_sha256']
        metadata['initial_guess']={'mode':'wavefunction','source_directory':str(source.directory),
                                   'manifest_sha256':_hash(source.directory/'ground-state.json')[0]}
        for name in _GUESS_FILES:
            key='initial_guess/'+name;relative='native/data_for_restart/'+name
            assets[key]=source.directory/relative;expected[key]=record['files'][relative]
    return _prepare_native(directory,'dft','gs.inp',text.encode('utf-8'),assets,metadata,expected_hashes=expected)


def prepare_tddft(input_file,directory,*,files=None):
    """Stage supplied RT input bytes and explicitly selected local files only.

    No executable/worker/GS loader, discovery or namelist rewriting. Restart
    paths and dependencies remain user-managed; an offline management node
    need not have the compute node's GS directory. Copies stream to disk.
    """
    source=Path(input_file).expanduser()
    if not source.is_file():raise InputError('TDDFT input_file must be a local regular file')
    files={} if files is None else files
    if type(files) is not dict:raise InputError('files must map relative names to explicit local paths')
    assets={}
    for name,path in files.items():
        path=Path(path).expanduser()
        if not path.is_file():raise InputError(f'missing local TDDFT asset: {name}')
        assets[name]=path
    return _prepare_native(directory,'tddft','rt.inp',source,assets,
                           {'restart_policy':'external-user-managed','validation_scope':'explicit-files-only'})


def prepare_inputs(data, directory, *, registry, base_directory, files, provenance=None):
    """Prepare a NEW local directory and return its absolute Path.

    ``files`` maps desired relative paths to explicitly selected local source
    paths (relative to base_directory unless absolute). No directory recursion,
    symlinks, URL fetching or inferred file dependencies. ``provenance`` optionally
    maps the same paths to JSON objects; omitted provenance is marked unknown.
    Model resolvers receive the staged directory as base_directory and must check
    their references there. This is not an automatic dependency/physics validator.
    """
    dest = Path(directory).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if type(files) is not dict:
        raise InputError('files: expected relative-name to source-path mapping')
    _names(files, assets=True)
    try:
        recipe = _copy_json(data)
        metadata = _copy_json({} if provenance is None else provenance)
    except RecursionError as exc:
        raise InputError('input nesting is too deep') from exc
    if type(metadata) is not dict or set(metadata) - set(files):
        raise InputError('provenance: expected metadata only for declared assets')
    if any(type(value) is not dict for value in metadata.values()):
        raise InputError('provenance: each entry must be a JSON object')
    base = Path(base_directory).resolve()
    sources = {}
    missing = []
    for name, source in files.items():
        try:
            path = base / source
        except TypeError as exc:
            raise InputError(f'files[{name!r}]: expected local source path') from exc
        if path.is_symlink() or not path.is_file():
            missing.append(f'{name}: {source}')
        else:
            sources[name] = path
    if missing:
        raise InputError('missing or non-regular input files: ' + '; '.join(missing))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.salmonpy-input-', dir=dest.parent) as temporary:
        stage = Path(temporary)
        entries = {}
        for name, source in sources.items():
            target = stage/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            entries[name] = _record(target, metadata.get(name, {'source': 'unknown'}))
        catalog = resolve_materials(recipe, registry=registry, base_directory=stage)
        _write(stage/'materials.json', recipe)
        _write(stage/'resolved.json', catalog.as_dict())
        for name in ('materials.json', 'resolved.json'):
            entries[name] = _record(stage/name, {'source': 'salmonpy.preparation'})
        _write(stage/'manifest.json', {'schema': _SCHEMA, 'files': entries})
        verify_inputs(stage)
        # mkdir reserves the new name; never overwrite even if another job won a race.
        _publish_stage(stage,dest)
    return dest


def verify_inputs(directory, *, manifest_sha256=None):
    """Check inventory, sizes and SHA256 without importing/calling any backend.

    Returns a detached manifest dictionary. Optional externally recorded manifest
    hash anchors the transferred manifest. Without it this is an internal
    consistency check, not authentication. Does not certify solver compatibility,
    semantic completeness, physical accuracy or package dependencies.
    """
    root = Path(directory).absolute()
    if root.is_symlink() or not root.is_dir():
        raise InputError('input bundle must be a real directory')
    manifest = root/'manifest.json'
    if manifest.is_symlink() or not manifest.is_file():
        raise InputError('missing or non-regular manifest.json')
    if manifest_sha256 is not None:
        if not isinstance(manifest_sha256, str) or not _DIGEST.fullmatch(manifest_sha256):
            raise InputError('manifest_sha256: expected lowercase SHA256')
        if _hash(manifest)[0] != manifest_sha256:
            raise InputError('manifest SHA256 mismatch')
    data = _read(manifest)
    if type(data) is not dict or set(data) != {'schema', 'files'} or data['schema'] != _SCHEMA:
        raise InputError('unsupported input bundle manifest')
    entries = data['files']
    if type(entries) is not dict or not {'materials.json', 'resolved.json'} <= entries.keys():
        raise InputError('manifest must inventory materials.json and resolved.json')
    if 'manifest.json' in entries:
        raise InputError('manifest cannot inventory itself')
    _names([*entries, 'manifest.json'])
    directories = set()
    for name, entry in entries.items():
        if (type(entry) is not dict or set(entry) != {'sha256', 'size', 'provenance'}
                or type(entry['size']) is not int or entry['size'] < 0
                or type(entry['sha256']) is not str or not _DIGEST.fullmatch(entry['sha256'])
                or type(entry['provenance']) is not dict):
            raise InputError(f'invalid manifest entry: {name}')
        directories.update(str(parent) for parent in PurePosixPath(name).parents if str(parent) != '.')
    found = set()
    for path in root.rglob('*'):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise InputError(f'symlink in input bundle: {name}')
        if path.is_dir():
            if name not in directories:
                raise InputError(f'unexpected directory: {name}')
        elif path.is_file():
            found.add(name)
        else:
            raise InputError(f'non-regular bundle member: {name}')
    expected = set(entries) | {'manifest.json'}
    if found != expected:
        raise InputError(f'input inventory mismatch; missing={sorted(expected-found)}, extra={sorted(found-expected)}')
    for name, entry in entries.items():
        actual, size = _hash(root/name)
        if actual != entry['sha256'] or size != entry['size']:
            raise InputError(f'input checksum/size mismatch: {name}')
    return data


def _decide(report):
    """One precedence rule. Keep the binary status for existing consumers."""
    reject = bool(report['errors'])
    report['decision'] = 'reject' if reject else 'warn' if report.get('warnings') else 'allow'
    report['status'] = 'failed' if reject else 'passed'
    return report


def preflight_inputs(directory, *, manifest_sha256=None, registry=None):
    """Return a JSON-ready input-only report, without running a solver.

    With an explicit trusted registry, re-resolve the staged material recipe
    and compare it with the prepared definitions. No registry means file
    integrity only. This does not validate native namelist semantics, runtime
    availability, MPI layout, GS compatibility, convergence or memory capacity.
    """
    root = Path(directory).absolute()
    report = {'schema': 'salmonpy.input-preflight/1', 'verified': False,
              'directory': str(root), 'status': 'failed', 'files': 0,
              'scope': 'file integrity only' if registry is None else
                       'file integrity and registered material parameters',
              'errors': [], 'solver_started': False,
              'limitations': ['Native parser/runtime and MPI layout are not checked.',
                              'GS compatibility, physical convergence and memory capacity are not checked.']}
    phase = 'integrity'
    try:
        manifest = verify_inputs(root, manifest_sha256=manifest_sha256)
        report['files'] = len(manifest['files'])
        report['manifest_sha256'] = _hash(root/'manifest.json')[0]
        if registry is not None:
            phase = 'materials'
            catalog = resolve_materials(_read(root/'materials.json'),
                                        registry=registry, base_directory=root)
            if catalog.as_dict() != _read(root/'resolved.json'):
                raise InputError('material definitions differ from prepared resolved.json; prepare a new bundle')
        report['verified'] = True
    except Exception as exc:
        report['errors'].append({'phase': phase, 'type': type(exc).__name__,
                                 'message': str(exc)})
    return _decide(report)


def _audit_references(report, inputs, files, structures):
    """Only inspect explicitly declared references; never execute import hooks."""
    base = inputs if inputs.is_dir() else inputs.parent
    report['checks']['files'] = []
    report['checks']['structures'] = []
    if files is None:
        files = {}
    if not isinstance(files, dict):
        report['errors'].append({'phase': 'files', 'message': 'files must map paths to SHA256 or None'})
        files = {}
    for name, expected in files.items():
        row = {'path': str(name), 'status': 'failed'}
        try:
            path = (base/Path(name)).resolve()
            row['resolved_path'] = str(path)
            if not path.is_file():
                raise InputError('required input file not found: '+str(path))
            row.update(size=path.stat().st_size, sha256=None, hash_matches=None)
            if expected is not None:
                actual, size = _hash(path)
                row.update(sha256=actual, size=size, hash_matches=actual == expected)
                if not isinstance(expected, str) or not _DIGEST.fullmatch(expected) or actual != expected:
                    raise InputError('input file SHA256 differs: '+str(path))
            row['status'] = 'passed'
        except Exception as error:
            report['errors'].append({'phase': 'files', 'path': str(name), 'type': type(error).__name__, 'message': str(error)})
        report['checks']['files'].append(row)
    if structures is None:
        structures = []
    if not isinstance(structures, (list, tuple)):
        report['errors'].append({'phase': 'structures', 'message': 'structures must be a list of path/format declarations'})
        structures = []
    for selection in structures:
        row = {'status': 'failed'}
        try:
            if not isinstance(selection, dict):
                raise InputError('structure path/format mapping required')
            path = (base/Path(selection['path'])).resolve()
            row.update(path=str(path), format=selection['format'])
            if not path.is_file():
                raise InputError('structure file not found: '+str(path))
            if selection['format'] not in ('cif', 'extxyz', 'pymatgen-json'):
                row.update(status='not-checked', reason='custom format; no parser executed')
                report['not_checked'].append('Structure parser: '+str(path)+' ('+str(selection['format'])+')')
            else:
                from .structure import StructureInput
                import numpy as np
                structure = StructureInput.from_file(path, format=selection['format'], index=selection.get('index', 0))
                atoms = structure.atoms
                if np.any(atoms.pbc) and np.linalg.det(atoms.cell.array) == 0:
                    raise InputError('periodic structure requires a nonsingular cell')
                expected = selection.get('expected_atoms')
                if expected is not None and (type(expected) is not int or expected <= 0 or len(atoms) != expected):
                    raise InputError('structure atom count differs from expected_atoms')
                row.update(status='passed', atoms=len(atoms), symbols=atoms.get_chemical_symbols(),
                           pbc=atoms.pbc.tolist(), cell=atoms.cell.array.tolist(), sha256=structure.record()['sha256'],
                           assumptions='Ordered structure reader and source format length conventions; physical suitability not certified')
        except ImportError as error:
            row.update(status='not-checked', reason=str(error))
            report['not_checked'].append('Optional structure reader unavailable: '+str(error))
        except Exception as error:
            report['errors'].append({'phase': 'structures', 'path': row.get('path'), 'type': type(error).__name__, 'message': str(error)})
        report['checks']['structures'].append(row)


def _branches(node):
    if isinstance(node, ast.IfExp):
        return [node.body], [node.orelse]
    return node.body, node.orelse


def _operands(node):
    """Only operands reached before a literal short circuit."""
    proceed = isinstance(node.op, ast.And)
    for value in node.values:
        yield value
        if isinstance(value, ast.Constant) and bool(value.value) != proceed:
            break


class _MPIAudit(ast.NodeVisitor):
    """Direct rank guards and explicit native GS contexts, without importing jobs."""

    _collectives = frozenset("""
        allgather allgatherv allreduce alltoall alltoallv alltoallw barrier bcast
        gather gatherv scatter scatterv reduce reduce_scatter reduce_scatter_block
        scan exscan neighbor_allgather neighbor_allgatherv neighbor_alltoall
        neighbor_alltoallv neighbor_alltoallw split dup
    """.split())

    def __init__(self, report, tables, tests):
        self.report, self.tables, self.tests = report, tables, tests
        self.guards = set()
        self.contexts = {}
        self.states = {'gs', 'state'}
        self.sessions = {'session'}
        self.factories = {}
        self.groups = {}
        self.calls = []
        self.loops = ()
        self.jump = None
        self.rank_depth = None
        self.exit_line = None

    def fork(self):
        child = _MPIAudit(self.report, self.tables, self.tests)
        child.groups = self.groups
        for key in ('guards', 'contexts', 'states', 'sessions', 'factories'):
            setattr(child, key, getattr(self, key).copy())
        return child

    def visit_FunctionDef(self, node):
        scope = self.fork()
        scope.generic_visit(node)
        table = self.tables.get((node.lineno, node.name))
        if table is not None:
            _LocalReads(table, self.report, self.tests).block(node.body)
        # Only infer a straight-line factory. Never execute user code.
        if isinstance(node.body[-1], ast.Return):
            result = scope.resolve(node.body[-1].value)
            fields = self.namespace(result)
            if fields is not None:
                self.factories[node.name] = result, node.args
                if 'group' in fields:
                    self.groups[result] = scope.resolve(fields['group'])

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Return(self, node):
        self.generic_visit(node)
        if self.rank_depth is not None:
            self.exit_line = node.lineno

    visit_Raise = visit_Return

    def ranked(self, expr):
        # Object broadcasts and all-rank reductions return a shared decision,
        # even when their input was computed only on the root.
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            if expr.func.attr in ('bcast', 'allgather', 'allreduce'):
                return False
        # Record the decision at the use site, before later assignments
        # change the meaning of an alias. Both checks use the same AST nodes.
        ranked = ((isinstance(expr, ast.Name) and expr.id in self.guards | {'rank', 'is_root'})
                  or (isinstance(expr, ast.Attribute) and expr.attr in ('rank', 'Get_rank')))
        children = _operands(expr) if isinstance(expr, ast.BoolOp) else ast.iter_child_nodes(expr)
        for child in children:
            ranked |= self.ranked(child)
        if ranked:
            self.tests.add(expr)
        return ranked

    def visit_Assign(self, node):
        if node.value is None:
            return
        self.visit(node.value)
        ranked = self.ranked(node.value)
        for target in node.targets if isinstance(node, ast.Assign) else (node.target,):
            if not isinstance(target, ast.Name):
                self.visit(target)
                continue
            name, value = target.id, node.value
            if ranked:
                self.guards.add(name)
            else:
                self.guards.discard(name)
            self.contexts[name] = self.resolve(value)
            if (isinstance(value, ast.Call) and getattr(value.func, 'attr', '') == 'run'
                    or getattr(value, 'id', None) in self.states):
                self.states.add(name)
            else:
                self.states.discard(name)

    visit_AnnAssign = visit_NamedExpr = visit_Assign

    def visit_withitem(self, node):
        expr = node.context_expr
        if (isinstance(node.optional_vars, ast.Name) and isinstance(expr, ast.Call)
                and getattr(expr.func, 'attr', '') == 'run'):
            self.states.add(node.optional_vars.id)
        if (isinstance(node.optional_vars, ast.Name) and isinstance(expr, ast.Call)
                and getattr(expr.func, 'attr', '') == 'open'):
            self.sessions.add(node.optional_vars.id)
        self.generic_visit(node)

    def visit_Break(self, node):
        if self.loops and self.rank_depth == len(self.loops) and not isinstance(self.jump, ast.Break):
            self.jump = node

    visit_Continue = visit_Break

    def visit_For(self, node):
        start = len(self.calls)
        expr = node.test if isinstance(node, ast.While) else node.iter
        self.visit(expr)
        ranked = self.ranked(expr)
        outer, pending = self.loops, self.jump
        self.loops += (ast.dump(expr),)
        self.jump = None
        body_start = len(self.calls)
        for stmt in node.body:
            self.visit(stmt)
        if ranked and len(self.calls) > body_start:
            self.reject(node, 'rank-dependent collective loop')
        jump = self.jump
        self.loops, self.jump = outer, pending
        for stmt in node.orelse:
            self.visit(stmt)
        if isinstance(pending, ast.Continue) and len(self.calls) > body_start:
            self.reject(node, f'collective loop after rank-dependent continue L{pending.lineno}')
        # Break also skips later iterations (including the while test) and loop else.
        if isinstance(jump, ast.Break) and len(self.calls) > start:
            self.reject(jump, 'rank-dependent break in collective loop')

    visit_While = visit_AsyncFor = visit_For

    def visit_If(self, node):
        body, otherwise = _branches(node)
        if isinstance(node.test, ast.Constant):
            for stmt in body if node.test.value else otherwise:
                self.visit(stmt)
            return
        ranked = self.ranked(node.test)
        self.visit(node.test)
        if not ranked:
            # A uniform condition may still leave a rank-local alias on one path.
            before = self.guards.copy()
            for stmt in body:
                self.visit(stmt)
            first, self.guards = self.guards, before
            for stmt in otherwise:
                self.visit(stmt)
            self.guards.update(first)
            return
        left, right = self.fork(), self.fork()
        for branch, statements in ((left, body), (right, otherwise)):
            branch.rank_depth = len(self.loops)
            branch.loops = self.loops
            for stmt in statements:
                branch.visit(stmt)
        for name in left.contexts.keys() | right.contexts.keys():
            a, b = left.contexts.get(name), right.contexts.get(name)
            if a is not b and (a is None or b is None or ast.dump(a) != ast.dump(b)):
                self.guards.add(name)
        for i in range(max(len(left.calls), len(right.calls))):
            a = left.calls[i] if i < len(left.calls) else None
            b = right.calls[i] if i < len(right.calls) else None
            if not a or not b or a[0] != b[0]:
                self.reject((a or b)[1], f'collective mismatch under rank guard L{node.lineno}')
                break
            self.collect(a[1], a[0])
        # Identical unconditional jumps on both paths do not split the ranks.
        if not (body and otherwise and isinstance(body[-1], (ast.Break, ast.Continue))
                and type(body[-1]) is type(otherwise[-1]) and left.jump is body[-1] and right.jump is otherwise[-1]):
            for jump in (left.jump, right.jump):
                if isinstance(jump, ast.Break) or self.jump is None:
                    self.jump = jump
        if left.exit_line or right.exit_line:
            self.exit_line = node.lineno

    visit_IfExp = visit_If

    def visit_BoolOp(self, node):
        guard = None
        for value in _operands(node):
            start = len(self.calls)
            self.visit(value)
            if guard and len(self.calls) > start:
                self.reject(value, f'conditional collective after rank test L{guard}')
            if self.ranked(value):
                guard = value.lineno

    def collect(self, node, signature=None):
        if isinstance(self.jump, ast.Continue):
            self.reject(node, f'collective after rank-dependent continue L{self.jump.lineno}')
        if self.exit_line:
            self.reject(node, f'collective after possible early exit L{self.exit_line}')
        self.calls.append((signature or (self.loops, ast.dump(node)), node))

    def reject(self, node, message):
        self.report['errors'].append(dict(phase='python', type='MPIContract', line=node.lineno,
                                message=message))

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if (getattr(node.value, 'id', None) in self.states and node.attr in
                ('info', 'converged', 'energy_hartree', 'iterations', 'scf_status')):
            self.collect(node)

    def visit_Call(self, node):
        self.generic_visit(node)
        method = getattr(node.func, 'attr', '')
        receiver = getattr(node.func, 'value', None)
        owner = getattr(receiver, 'id', '') or getattr(receiver, 'attr', '')
        name = method.lower()
        op = name.removeprefix('i')
        if 'comm' in owner.lower() and op in self._collectives:
            root = next((kw.value for kw in node.keywords if kw.arg == 'root'), None)
            if root is None and op in ('bcast', 'scatter', 'scatterv', 'gather', 'gatherv', 'reduce'):
                pos = 1 + int(method[0].isupper() and op != 'bcast') + int(op == 'reduce')
                root = node.args[pos] if len(node.args) > pos else ast.Constant(0)
            if root is not None and self.ranked(root):
                self.reject(node, 'rank-dependent MPI root')
            # Python object bcast ignores the payload on non-root ranks.
            if method == 'bcast':
                self.collect(node, (self.loops, ast.dump(node.func), ast.dump(root)))
            else:
                self.collect(node)
        elif ((method == 'open' and owner == 'backend') or method == 'run_archive'
                or (owner in self.sessions and method == 'run')
                or (owner in self.states and method in ('array', 'export_archive', 'close', 'continue_scf'))):
            self.collect(node)
        if method == 'open':
            ctx = next((k.value for k in node.keywords if k.arg == 'context'),
                       node.args[0] if node.args else None)
            self.check_context(self.resolve(ctx), receiver)

    def resolve(self, expr):
        if isinstance(expr, ast.Call):
            factory = self.factories.get(getattr(expr.func, 'id', None))
            if not factory:
                return expr
            result, params = factory
            names = [a.arg for a in params.posonlyargs + params.args]
            bound = dict(zip(names[::-1], reversed(params.defaults)))
            bound.update(zip(names, expr.args))
            bound.update((kw.arg, kw.value) for kw in expr.keywords)
            instance = ast.copy_location(ast.Call(func=result.func, args=[], keywords=result.keywords), expr)
            if result in self.groups:
                group = self.groups[result]
                self.groups[instance] = self.resolve(bound.get(getattr(group, 'id', None), group))
            return instance
        return self.contexts.get(getattr(expr, 'id', None), expr)

    @staticmethod
    def namespace(expr):
        if isinstance(expr, ast.Call):
            name = getattr(expr.func, 'id', None) or getattr(expr.func, 'attr', None)
            if name == 'SimpleNamespace' and not expr.args and all(k.arg for k in expr.keywords):
                return {k.arg: k.value for k in expr.keywords}
        return None

    def check_context(self, ctx, receiver):
        fields = self.namespace(ctx)
        if fields is None or ('solver_comm' not in fields and getattr(receiver, 'id', '') != 'backend'):
            return
        missing = {'solver_comm', 'closed', '_dependents', 'group'} - fields.keys()
        group = self.groups.get(ctx, self.resolve(fields.get('group')))
        attrs = self.namespace(group)
        if isinstance(group, ast.Constant) or (attrs is not None and (
                'role' not in attrs or isinstance(attrs['role'], ast.Constant) and attrs['role'].value != 'material')):
            missing.add('group.role')
        if missing:
            self.reject(ctx, 'incomplete native MPI context: missing ' + ', '.join(sorted(missing)))


class _LocalReads(ast.NodeVisitor):
    """Check direct local reads. Require imports on both sides of MPI rank
    branches. Other conditions may rely on correlated flags across branches.
    """
    def __init__(self, table, report, tests):
        symbols = table.get_symbols()
        self.local = {s.get_name() for s in symbols if s.is_local()}
        self.imports = {s.get_name() for s in symbols if s.is_local() and s.is_imported()}
        self.bound = {s.get_name() for s in symbols if s.is_parameter()}
        self.versions = {}
        self.report, self.tests = report, tests
        self.function = table.get_name()
        self.guards = []
        self.conditional = {}
        self.caught = False
        self.recovery = set()
        self.carried = set()
        # A nested function may initialize a cell before its first direct read.
        for child in table.get_children():
            self.bound.update(s.get_name() for s in child.get_symbols()
                              if s.is_nonlocal() and s.is_assigned())

    def block(self, statements):
        depth = len(self.guards)
        try:
            for stmt in statements:
                self.visit(stmt)
                if isinstance(stmt, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                    return False
            return True
        finally:
            del self.guards[depth:]

    def visit_Name(self, node):
        name = node.id
        if isinstance(node.ctx, ast.Del):
            # Deletion requires an existing binding, just like +=.
            self.visit(ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node))
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.versions[name] = self.versions.get(name, 0) + 1
            self.conditional.pop(name, None)
        if isinstance(node.ctx, ast.Store):
            self.bound.add(name)
        elif isinstance(node.ctx, ast.Del):
            self.bound.discard(name)
        elif self.caught:
            # On the normal path a successful read proves the local exists.
            # Each handler starts separately from the pre-try bindings.
            self.bound.add(name)
        elif name in self.local and name not in self.bound:
            if name in self.carried and name not in self.imports:
                return
            # An identical guard can change value between evaluations. Keep
            # the diagnostic, without rejecting a likely intentional use.
            required = self.conditional.get(name)
            advisory = (required is not None and required <= self.active()) or (
                name in self.recovery and name not in self.imports)
            findings = self.report.setdefault('warnings', []) if advisory else self.report['errors']
            findings.append({'phase': 'python', 'type': 'UnboundLocalError', 'line': node.lineno,
                'message': f'{self.function}: local {name!r} may be read before binding. '
                           'Check conditional or later imports, assignments and del.'})

    def visit_Import(self, node):
        self.bound.update(a.asname or a.name.split('.')[0] for a in node.names)

    visit_ImportFrom = visit_Import

    def visit_FunctionDef(self, node):
        # Nested bodies have their own symbol tables.
        for expr in node.decorator_list + node.args.defaults + node.args.kw_defaults:
            if expr is not None:
                self.visit(expr)
        self.bound.add(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.bound.add(node.name)

    def visit_Lambda(self, node):
        pass

    def visit_ListComp(self, node):
        # Comprehension targets do not bind names in the enclosing function.
        before = self.bound.copy()
        for gen in node.generators:
            self.visit(gen.iter)
            self.visit(gen.target)
            for cond in gen.ifs:
                self.visit(cond)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        # A named expression can bind in the enclosing scope, but the
        # iterable or filters may leave it unassigned.
        for expr in ast.walk(node):
            if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
                name = expr.target.id
                if name not in before and name not in self.imports:
                    self.conditional[name] = self.active()
        self.bound = before

    visit_SetComp = visit_DictComp = visit_ListComp

    def visit_GeneratorExp(self, node):
        self.visit(node.generators[0].iter)  # the rest is deferred

    def visit_Assign(self, node):
        self.visit(node.value)
        for target in node.targets:
            self.visit(target)

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Name):
            # Unlike a plain assignment, += needs the old value on this rank.
            if node.target.id in self.conditional:
                self.bound.discard(node.target.id)
            self.visit(ast.copy_location(ast.Name(id=node.target.id, ctx=ast.Load()), node.target))
        self.visit(node.value)
        self.visit(node.target)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit(node.value)
            self.visit(node.target)

    visit_NamedExpr = visit_AnnAssign

    def visit_Match(self, node):
        self.visit(node.subject)
        before = self.bound.copy()
        paths = []
        for case in node.cases:
            self.bound = before.copy()
            for pattern in ast.walk(case.pattern):
                if isinstance(pattern, (ast.MatchAs, ast.MatchStar)) and pattern.name:
                    self.bound.add(pattern.name)
                elif isinstance(pattern, ast.MatchMapping) and pattern.rest:
                    self.bound.add(pattern.rest)
            if case.guard is not None:
                self.visit(case.guard)
            if self.block(case.body):
                paths.append(self.bound)
            if case.guard is None and isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None:
                break
        else:
            paths.append(before)  # no pattern matched
        self.merge(paths)

    def merge(self, paths):
        # A strict name must be initialized on every continuing path.
        if paths:
            self.bound = set.intersection(*paths) | (set.union(*paths) - self.imports)

    def active(self):
        return set().union(*self.guards)

    def guard(self, test, truth):
        while isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            test, truth = test.operand, not truth
        if test not in self.tests:
            return set()
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
            left, right = test.left, test.comparators[0]
            if isinstance(left, ast.Constant) and type(left.value) is int:
                left, right = right, left
            truth ^= isinstance(test.ops[0], ast.NotEq)
            test = ast.Compare(left=left, ops=[ast.Eq()], comparators=[right])
        versions = tuple(self.versions.get(n.id, 0) for n in ast.walk(test) if isinstance(n, ast.Name))
        facts = {(ast.dump(test), truth, versions)}
        # A and B implies A, but A alone never proves A and B.
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) == truth:
            for value in test.values:
                facts.update(self.guard(value, truth))
        return facts

    def visit_BoolOp(self, node):
        depth = len(self.guards)
        proceed = isinstance(node.op, ast.And)
        conditional = {}
        for value in _operands(node):
            before = self.bound.copy()
            self.visit(value)
            if any(self.guards[depth:]):
                for name in self.bound - before:
                    conditional[name] = self.active()
            self.guards.append(self.guard(value, proceed))
        del self.guards[depth:]
        self.bound.difference_update(conditional)
        self.conditional.update(conditional)

    def visit_If(self, node):
        self.visit(node.test)
        body, otherwise = _branches(node)
        if isinstance(node.test, ast.Constant):
            self.block(body if node.test.value else otherwise)
            return
        positive = self.guard(node.test, True)
        negative = self.guard(node.test, False)
        before = self.bound.copy()
        self.guards.append(positive)
        left = self.block(body)
        first, self.bound = self.bound, before
        self.guards[-1] = negative
        right = self.block(otherwise)
        self.guards.pop()
        if left and not right:
            self.bound = first
            self.guards.append(positive)
        elif right and not left:
            self.guards.append(negative)
        elif left and right:
            if positive or negative:
                for name in first ^ self.bound:
                    branch = positive if name in first else negative
                    self.conditional[name] = self.active() | branch
                self.merge([first, self.bound])
            else:
                self.bound.update(first)

    visit_IfExp = visit_If

    def visit_For(self, node):
        before = self.bound.copy()
        if isinstance(node, ast.While):
            self.visit(node.test)
            if isinstance(node.test, ast.Constant) and not node.test.value:
                self.block(node.orelse)
                return
        else:
            self.visit(node.iter)
            if isinstance(node.iter, (ast.List, ast.Tuple)) and not node.iter.elts:
                self.block(node.orelse)
                return
            self.visit(node.target)
        old = self.carried
        self.carried = old | {n.id for stmt in node.body for n in ast.walk(stmt)
                              if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.block(node.body)
        self.carried = old
        # Iteration counts can depend on runtime inputs. Do not execute
        # the iterator in preflight or assume a possibly empty loop ran.
        for name in (self.bound - before) & self.imports:
            self.conditional[name] = self.active()
        self.merge([before, self.bound])
        self.block(node.orelse)

    visit_While = visit_AsyncFor = visit_For

    def visit_Try(self, node):
        before = self.bound.copy()
        old, recovery = self.caught, self.recovery
        # Only relax a broad catch when it supplies a fallback for the
        # same variable. A logger or re-raising handler is not recovery.
        self.recovery = recovery.copy()
        for handler in node.handlers:
            if (isinstance(handler.type, ast.Name) and handler.type.id in ('Exception', 'BaseException')
                    and not any(isinstance(stmt, ast.Raise) for stmt in handler.body)):
                for stmt in handler.body:
                    if isinstance(stmt, ast.Assign):
                        self.recovery.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
        for h in node.handlers:
            if h.type is None or any(isinstance(t, ast.Name) and t.id in ('UnboundLocalError', 'NameError')
                                     for t in ast.walk(h.type)):
                self.caught = old or not any(isinstance(t, ast.Raise) for t in ast.walk(h))
                break
        normal = self.block(node.body)
        self.caught, self.recovery = old, recovery
        success = self.bound if normal and self.block(node.orelse) else None
        paths = [success] if success is not None else []
        for handler in node.handlers:
            self.bound = before.copy()
            if handler.name:
                self.bound.add(handler.name)
            if self.block(handler.body):
                self.bound.discard(handler.name)
                paths.append(self.bound)
        self.merge(paths)
        # An exception may be handled by an external abort helper. Warn
        # for success-only imports, reject imports confined to a handler.
        if success is not None:
            for name in (success - self.bound) & self.imports:
                self.conditional[name] = self.active()
        self.block(node.finalbody)


def _audit_python(tree, text, filename, report):
    tables = {}
    pending = [symtable.symtable(text, filename, 'exec')]
    while pending:
        table = pending.pop()
        pending.extend(table.get_children())
        if table.get_type() == 'function':
            tables[table.get_lineno(), table.get_name()] = table
    _MPIAudit(report, tables, set()).visit(tree)
    dependency = _mpi_import(tree)
    if dependency:
        report['checks']['mpi4py'] = dependency
        try:
            dependency['origin'] = _mpi_location(filename, dependency)
        except InputError as exc:
            report.setdefault('warnings', []).append(
                dict(phase='python', line=dependency['line'], message=str(exc)))
    for warning in report.get('warnings', ()):
        report['not_checked'].append(f"Python L{warning['line']}: {warning['message']}")


def _mpi_import(tree):
    """Only unconditional module-level imports require mpi4py at startup."""
    first = None
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and not node.level:
            names = (f'{node.module}.{a.name}' for a in node.names)
        elif isinstance(node, ast.Import):
            names = (a.name for a in node.names)
        else:
            continue
        for name in names:
            if name == 'mpi4py.MPI' or name.startswith('mpi4py.MPI.'):
                return dict(line=node.lineno, require_mpi=True)
            if name.split('.')[0] == 'mpi4py' and first is None:
                first = dict(line=node.lineno, require_mpi=False)
    return first


def _same_python(executable):
    import sys
    target = Path(executable).expanduser().absolute()
    current = Path(sys.executable).absolute()
    # A venv can share the base interpreter binary but not its site-packages.
    if target == current:
        return True
    if target.resolve() != current.resolve():
        return False
    # python and python3 in the same venv commonly alias the same binary.
    if sys.prefix != sys.base_prefix:
        return target.parent.resolve() == current.parent.resolve()
    return not (target.parent.parent / 'pyvenv.cfg').exists()


def _mpi_location(script, dependency, executable=None):
    """Check filesystem resolution without importing mpi4py or running the job."""
    import sys
    from importlib.machinery import PathFinder, EXTENSION_SUFFIXES
    if executable is not None and not _same_python(executable):
        if not Path(executable).name.lower().startswith(('python', 'pypy')):
            # A pinned native solver is not the Python driver.
            import warnings
            warnings.warn('Unknown driver Python. Verify mpi4py on each launch rank.', RuntimeWarning)
            return None
        raise InputError(f'Cannot verify mpi4py for {executable} from {sys.executable}. '
                         'Use the launch Python and PYTHONPATH for this check.')
    paths = list(sys.path)
    if not getattr(sys.flags, 'safe_path', False):
        paths[:1] = [str(Path(script).resolve().parent)]
    # A new driver directory entry can share the previous lookup's mtime.
    PathFinder.invalidate_caches()
    spec = PathFinder.find_spec('mpi4py', paths)
    if spec is None or not spec.origin or not spec.submodule_search_locations:
        raise InputError(f'mpi4py package unavailable or shadowed for {sys.executable}. '
                         'Check the launch interpreter and PYTHONPATH on every rank before starting.')
    locations = spec.submodule_search_locations
    if dependency.get('require_mpi', True) and not PathFinder.find_spec('mpi4py.MPI', locations):
        # mpi4py 4 wheels select their ABI-specific extension at import time.
        if not any((Path(folder) / ('MPI.' + abi + suffix)).is_file()
                   for folder in locations for abi in ('openmpi', 'mpich')
                   for suffix in EXTENSION_SUFFIXES):
            raise InputError(f'mpi4py.MPI unavailable under {spec.origin}. Check the MPI installation.')
    return spec.origin


def incident_preflight(faces, axis=None):
    """Plan incident normalization without launching a reference or assuming unit gain."""
    from .fdtd import Boundaries
    faces = Boundaries(tuple(faces)).faces
    if isinstance(axis, str) and axis in ('x', 'y', 'z'):
        axis = 'xyz'.index(axis)
    if axis is not None and (type(axis) is not int or axis not in (0, 1, 2)):
        raise InputError('invalid incident axis')
    periodic = axis is not None and all(face == 'periodic' for i, face in enumerate(faces)
                                        if i // 2 != axis)
    return dict(faces=list(faces), axis=axis, transverse_periodic=periodic if axis is not None else None,
                status='unmeasured', required_for_incident_normalization=True,
                message='Keep the source on in matched vacuum. Check the probe waveform and use its '
                        'measured peak or spectrum for incident normalization, never the source setting.')


def _audit_incident(data, report):
    if not isinstance(data, dict):
        return
    if data.get('schema') in ('salmonpy.example/1', 'salmonpy.fdtd-coordinate-input/1'):
        data = data.get('parameters')
    if not isinstance(data, dict):
        return
    cfg = data.get('calculation', data)
    if not isinstance(cfg, dict):
        return
    source = cfg.get('source', {})
    if not isinstance(source, dict) or not ('pulse' in source or 'pulse' in cfg or 'source_samples' in cfg):
        return
    if 'boundaries' not in cfg:
        if 'source' in cfg and ('grid' in cfg or 'source_axis' in cfg):
            report.setdefault('warnings', []).append(dict(phase='incident_reference',
                message='Resolve the FDTD boundary faces before checking driven vacuum incidence.'))
        return
    faces = cfg['boundaries']
    plan = incident_preflight(faces.get('faces') if isinstance(faces, dict) else faces,
                              source.get('axis', cfg.get('source_axis')))
    report['checks']['incident_reference'] = plan
    if not plan['transverse_periodic']:
        report.setdefault('warnings', []).append(dict(phase='incident_reference',
            message='Finite or unknown transverse boundaries can alter amplitude and phase. '+plan['message']))


def check_job(code, inputs, *, manifest_sha256=None, files=None, structures=None):
    """Inspect optional Python, JSON/bundle and explicitly declared local assets.

    Does not import supplied code, call main(), execute plugins or infer dynamic
    references. files maps paths to expected SHA256 or None (existence only).
    structures lists path/format and optional index/expected_atoms declarations.
    A passing report covers selected checks, not a runnable-calculation certificate.
    """
    code = None if code is None else Path(code)
    inputs = None if inputs is None else Path(inputs)
    report = {'schema': 'salmonpy.job-static-check/1', 'status': 'failed',
              'code': None if code is None else str(code.absolute()),
              'inputs': None if inputs is None else str(inputs.absolute()),
              'code_executed': False, 'solver_started': False, 'errors': [],
              'checks': {}, 'not_checked': [
                  'Agreement between Python code and input parameters or paths.',
                  'Imported modules, runtime/MPI availability and native namelist semantics.',
                  'Physical convergence, GS compatibility and memory capacity.']}
    if code is not None:
        try:
            with tokenize.open(code) as stream:
                text = stream.read()
            tree = ast.parse(text, filename=str(code))
            compile(tree, str(code), 'exec', dont_inherit=True)
            _audit_python(tree, text, str(code), report)
            report['checks']['python'] = {
                'status': 'failed' if report['errors'] else 'passed', 'sha256': _hash(code)[0],
                'scope': 'syntax, early local reads, direct MPI rank guards and explicit GS contexts; no execution'}
            report['not_checked'].append('Indirect calls, arbitrary conditional bindings, dynamic contexts and full MPI ordering.')
        except Exception as exc:
            report['errors'].append({'phase': 'python', 'type': type(exc).__name__,
                                     'message': str(exc), 'line': getattr(exc, 'lineno', None)})
    if code is None:
        report['not_checked'].append('Python source was not supplied.')
    if inputs is None:
        report['not_checked'].append('Input JSON was not supplied.')
        if manifest_sha256 is not None or files or structures:
            report['errors'].append({'phase': 'inputs', 'type': 'InputError',
                                     'message': 'declared references and manifests need an input JSON or bundle'})
    elif inputs.is_dir():
        result = preflight_inputs(inputs, manifest_sha256=manifest_sha256)
        report['checks']['inputs'] = result
        report['errors'].extend(result['errors'])
    else:
        try:
            if manifest_sha256 is not None:
                raise InputError('manifest SHA256 applies to an input bundle directory only')
            _audit_incident(_read(inputs), report)
            report['checks']['inputs'] = {'status': 'passed', 'sha256': _hash(inputs)[0],
                                         'scope': 'JSON syntax and finite values only; no scientific schema validation'}
        except Exception as exc:
            report['errors'].append({'phase': 'inputs', 'type': type(exc).__name__,
                                     'message': str(exc)})
    if inputs is not None:
        _audit_references(report, inputs, files, structures)
    return _decide(report)


def _main():
    parser = argparse.ArgumentParser(description='Check staged inputs before submission or after offline transfer; no solver launch.')
    parser.add_argument('directory', help='Input JSON file or prepared input directory')
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--code', type=Path, help='Statically check this Python file with the JSON or bundle input; never execute it')
    parser.add_argument('--file', action='append', default=[], help='Required file existence only, relative to input JSON/bundle; no payload read')
    parser.add_argument('--file-sha256', nargs=2, action='append', default=[], metavar=('PATH', 'SHA256'))
    parser.add_argument('--structure', nargs=2, action='append', default=[], metavar=('FORMAT', 'PATH'),
                        help='Explicit cif/extxyz/pymatgen-json structure; custom formats are marked not checked')
    parser.add_argument('--resolve-builtins', action='store_true',
                        help='Recheck built-in material parameters with local files; no solver execution')
    parser.add_argument('--report', type=Path, help='New JSON report outside the immutable input bundle')
    args = parser.parse_args()
    if args.report is not None:
        root = Path(args.directory).resolve()
        if args.report.resolve().is_relative_to(root):
            parser.error('--report must be outside the input bundle')
    registry = None
    explicit = (Path(args.directory).is_file() or args.code is not None
                or bool(args.file or args.file_sha256 or args.structure))
    if explicit and args.resolve_builtins:
        parser.error('Static code/reference checks do not execute resolvers; use --resolve-builtins separately')
    if args.resolve_builtins:
        from .builtin_materials import builtin_material_registry
        registry = builtin_material_registry()
    declared_files = {name: None for name in args.file}
    declared_files.update(dict(args.file_sha256))
    declared_structures = [{'format': kind, 'path': name} for kind, name in args.structure]
    report = (check_job(args.code, args.directory, manifest_sha256=args.manifest_sha256,
                        files=declared_files, structures=declared_structures)
              if explicit else
              preflight_inputs(args.directory, manifest_sha256=args.manifest_sha256, registry=registry))
    text = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + '\n'
    if args.report is not None:
        with args.report.open('x', encoding='utf-8') as stream:
            stream.write(text)
    print(text, end='')
    raise SystemExit(0 if report['status'] == 'passed' else 2)


if __name__ == '__main__':
    _main()

"""Pinned inventory for solver-native ground state files; no solver or adoption."""
from . import _external_records as records
from .errors import InputError
from .research_sealing import _encoded

SCHEMA = 'salmonpy.external-gs/1'
MANIFEST = 'external-ground-state.json'
_ROLES = ('state', 'input', 'species', 'diagnostic', 'auxiliary')


def _files(files):
    if not isinstance(files, dict) or not files:
        raise InputError('explicit GS artifact inventory required')
    if any(role not in _ROLES for role in files.values()) or not {'state', 'input'} <= set(files.values()):
        raise InputError('GS state and input files required; invalid role')
    for name in files:
        if name == MANIFEST or records.relative(name) != name:
            raise InputError('invalid GS artifact path')
    return files


def _convergence(value):
    value = records.json_object(value)
    if value.get('status') not in ('converged', 'unconverged', 'unknown'):
        raise InputError('explicit reported convergence status required')
    records.label(value.get('basis'))
    return value


def record_ground_state(directory, *, solver, version, material_id, conditions, files,
                        runtime_manifest_sha256, convergence):
    """Inventory existing native GS files with explicit conditions and provenance.

    files maps relative paths to their role. Files stay in their original format;
    the new manifest records a caller-supplied convergence observation and runtime
    digest without claiming scientific validation or human adoption.
    """
    root = records.root_path(directory)
    entries = [dict(name=name, role=role, sha256=records.capture(root/name))
               for name, role in sorted(_files(files).items())]
    metadata = dict(schema=SCHEMA, solver=records.label(solver), version=records.label(version),
                    material_id=records.label(material_id), conditions=records.json_object(conditions),
                    runtime_manifest_sha256=records.digest(runtime_manifest_sha256),
                    convergence=_convergence(convergence), files=entries)
    return records.publish(root/MANIFEST, metadata)


def inspect_ground_state(directory, expected_sha256, *, expected_conditions=None,
                         expected_runtime_sha256=None, expected_solver=None):
    root = records.root_path(directory)
    data = records.load(root/MANIFEST, expected_sha256)
    if data.get('schema') != SCHEMA or not isinstance(data.get('files'), list):
        raise InputError('invalid external GS manifest')
    records.label(data.get('solver')); records.label(data.get('version')); records.label(data.get('material_id'))
    conditions = records.json_object(data.get('conditions')); _convergence(data.get('convergence'))
    runtime = records.digest(data.get('runtime_manifest_sha256'))
    mapping = {}; checks = []
    for entry in data['files']:
        if not isinstance(entry, dict) or set(entry) != {'name', 'role', 'sha256'} or not isinstance(entry['name'], str) or entry['name'] in mapping:
            raise InputError('invalid/duplicate GS file entry')
        mapping[entry['name']] = entry['role']
    _files(mapping)
    for entry in data['files']:
        checks.append(records.check(root/entry['name'], entry['sha256']))
    conditions_match = None
    if expected_conditions is not None:
        conditions_match = _encoded(conditions) == _encoded(records.json_object(expected_conditions))
    return dict(directory=str(root), manifest_sha256=expected_sha256, metadata=data, files=checks,
                recorded_files_match=all(check['status'] == 'match' for check in checks),
                conditions_match=conditions_match,
                runtime_match=None if expected_runtime_sha256 is None else runtime == records.digest(expected_runtime_sha256),
                solver_match=None if expected_solver is None else data['solver'] == expected_solver,
                human_adopted=False, execution_authorized=False)

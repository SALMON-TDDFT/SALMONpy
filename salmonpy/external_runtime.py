"""Offline inventory of a fixed external executable, dependencies and ABI evidence."""
from pathlib import Path

from . import _external_records as records
from .errors import InputError
from .runtime import host_platform

SCHEMA = 'salmonpy.external-runtime/1'


def _description(value, evidence):
    value = records.json_object(value)
    if value.get('status') not in ('observed', 'unknown'):
        raise InputError('ABI status must be observed or unknown')
    if value['status'] == 'observed' and (not evidence or not isinstance(value.get('details'), dict) or not value['details']):
        raise InputError('observed ABI requires details and evidence files')
    if value['status'] == 'unknown':
        records.label(value.get('reason'))
    return value


def record_runtime(manifest, *, solver, version, executable, libraries, abi, abi_evidence,
                   dependency_status='unknown', dependency_reason=None):
    """Create a new inventory from saved files; never load or execute a binary.

    libraries and abi_evidence map logical names to existing paths. Their resolved
    file paths are recorded. 'declared' means the caller supplied the dependency
    list; actual dynamic loader targets remain unverified.
    """
    if dependency_status not in ('declared', 'unknown'):
        raise InputError('invalid dependency status')
    if dependency_status == 'unknown':
        records.label(dependency_reason)
    if not isinstance(libraries, dict) or not isinstance(abi_evidence, dict):
        raise InputError('library and ABI evidence mappings required')
    entries = []
    for role, files in [('executable', {'program': executable}), ('library', libraries), ('abi_evidence', abi_evidence)]:
        for name, path in sorted(files.items()):
            records.label(name)
            resolved = records.root_path(path)
            entries.append(dict(role=role, name=name, path=str(resolved), sha256=records.capture(resolved)))
    metadata = dict(schema=SCHEMA, solver=records.label(solver), version=records.label(version),
                    host=host_platform(), files=entries, abi=_description(abi, abi_evidence),
                    dependency_status=dependency_status, dependency_reason=dependency_reason)
    return records.publish(manifest, metadata)


def inspect_runtime(manifest, expected_sha256):
    """Verify the pinned declaration and each listed file; report missing/mismatch."""
    metadata = records.load(manifest, expected_sha256)
    if metadata.get('schema') != SCHEMA or not isinstance(metadata.get('files'), list):
        raise InputError('invalid external runtime manifest')
    records.label(metadata.get('solver')); records.label(metadata.get('version'))
    entries = metadata['files']
    keys = set(); executables = []; checks = []; evidence = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {'role', 'name', 'path', 'sha256'}:
            raise InputError('invalid external runtime file record')
        role, name = entry['role'], records.label(entry['name'])
        if role not in ('executable', 'library', 'abi_evidence') or (role, name) in keys:
            raise InputError('duplicate/unknown runtime artifact')
        keys.add((role, name))
        if role == 'executable': executables.append(entry)
        if role == 'abi_evidence': evidence.append(entry)
        if not isinstance(entry['path'], str) or not Path(entry['path']).is_absolute():
            raise InputError('absolute runtime artifact path required')
        checks.append(records.check(entry['path'], entry['sha256']))
    if len(executables) != 1:
        raise InputError('exactly one executable required')
    _description(metadata.get('abi'), evidence)
    if metadata.get('dependency_status') not in ('declared', 'unknown'):
        raise InputError('invalid dependency status')
    if metadata['dependency_status'] == 'unknown': records.label(metadata.get('dependency_reason'))
    return dict(manifest_sha256=expected_sha256, metadata=metadata, executable=executables[0], files=checks,
                recorded_files_match=all(check['status'] == 'match' for check in checks),
                host_match=metadata.get('host') == host_platform(), actual_loads_verified=False,
                abi_compatibility_verified=False, execution_authorized=False)

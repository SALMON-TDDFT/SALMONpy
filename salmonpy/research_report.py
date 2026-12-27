"""Associate existing research evidence with planned figures; never run solvers."""
import json
from pathlib import Path

from . import research
from .errors import InputError


def _evidence(path, sha256):
    from .outputs import read_research_record
    if (not isinstance(sha256, str) or len(sha256) != 64
            or any(char not in '0123456789abcdef' for char in sha256)):
        raise InputError('exact research manifest SHA256 required')
    source = Path(path).expanduser().resolve(strict=True)
    before = source.read_bytes()
    if research._digest(before) != sha256:
        raise InputError('research record checksum mismatch')
    strict = research._read(source)
    record = read_research_record(source, verify=True, manifest_sha256=sha256)
    if source.read_bytes() != before or strict != record:
        raise InputError('research record changed during report inspection')
    return source, record


def _figures(plan):
    figures = {}
    for option in ('accuracy', 'lower_cost'):
        comparison = plan['comparison'][option]
        if comparison.get('status') == 'not_applicable':
            continue
        for index, figure in enumerate(comparison['figures']):
            figures[option + '/' + str(index)] = figure
    return figures


def _save_diagnostics(references):
    from .research_save_journal import query_simulated_save
    from .research_sealing import _SHA, _identifier
    from .research_runtime_files import _MAX_LOADER_SUBJECTS
    if references is None:
        return []
    if not isinstance(references, list) or len(references) > 16:
        raise InputError('at most 16 explicit save journal references required')
    checked = []
    seen = set()
    required = {'store', 'save_id'}
    total_group_references = 0
    for reference in references:
        if (not isinstance(reference, dict) or not required <= reference.keys()
                or reference.keys() - required - {
                    'runtime_file', 'runtime_directory', 'loader_observation', 'loader_observation_sha256',
                    'loader_observations', 'loader_observation_directory', 'worker_image_observation',
                    'loader_runtime_directories'}
                or not isinstance(reference['store'], str)
                or not Path(reference['store']).is_absolute()
                or not isinstance(reference['save_id'], str)):
            raise InputError('save reference requires absolute store and save_id with optional runtime paths')
        for field in ('runtime_file', 'runtime_directory', 'loader_observation',
                      'loader_observation_directory'):
            path = reference.get(field)
            if path is not None and (not isinstance(path, str) or not Path(path).is_absolute()
                                     or '..' in path.split('/') or chr(0) in path):
                raise InputError(field + ' must be an absolute non-traversing path')
        observation = reference.get('loader_observation')
        digest = reference.get('loader_observation_sha256')
        if ((observation is None) != (digest is None)
                or (digest is not None and (not isinstance(digest, str) or _SHA.fullmatch(digest) is None))
                or (observation is not None and reference.get('runtime_directory') is None)):
            raise InputError('loader observation requires an exact SHA256 and runtime directory')
        group = reference.get('loader_observations')
        observation_directory = reference.get('loader_observation_directory')
        runtime_directories = reference.get('loader_runtime_directories')
        if runtime_directories is not None:
            if (not isinstance(runtime_directories, dict) or len(runtime_directories) > _MAX_LOADER_SUBJECTS
                    or observation is not None or observation_directory is not None
                    or any(not _identifier(subject_id) or not isinstance(path, str)
                           or not Path(path).is_absolute() or '..' in path.split('/') or chr(0) in path
                           for subject_id, path in runtime_directories.items())):
                raise InputError('loader runtime directories need explicit subject paths and exclusive observation references')
        if observation_directory is not None and (
                reference.get('runtime_directory') is None or group is not None or observation is not None):
            raise InputError('loader observation directory requires runtime directory and exclusive collection')
        if group is not None:
            if (not isinstance(group, list) or observation is not None
                    or (reference.get('runtime_directory') is None and runtime_directories is None)):
                raise InputError('loader observation group requires a runtime directory and a list')
            total_group_references += len(group)
            if total_group_references > _MAX_LOADER_SUBJECTS:
                raise InputError('too many saved loader observation references')
            group_names = set()
            for entry in group:
                fields = {'subject_id', 'path', 'sha256'}
                if (not isinstance(entry, dict) or not fields <= entry.keys()
                        or entry.keys() - fields - {'kind'}
                        or entry.get('kind', 'dyld') not in ('dyld', 'worker_image')
                        or (entry.get('kind') == 'worker_image' and runtime_directories is None)
                        or not _identifier(entry['subject_id'])
                        or not isinstance(entry['path'], str) or not Path(entry['path']).is_absolute()
                        or '..' in entry['path'].split('/') or chr(0) in entry['path']
                        or not isinstance(entry['sha256'], str) or _SHA.fullmatch(entry['sha256']) is None):
                    raise InputError('invalid saved loader observation reference')
                if entry['subject_id'] in group_names:
                    raise InputError('duplicate loader observation subject reference')
                group_names.add(entry['subject_id'])
        worker_image = reference.get('worker_image_observation')
        if worker_image is not None:
            if (reference.get('runtime_file') is None or not isinstance(worker_image, dict)
                    or worker_image.keys() != {'path', 'sha256'}
                    or not isinstance(worker_image['path'], str) or not Path(worker_image['path']).is_absolute()
                    or '..' in worker_image['path'].split('/') or chr(0) in worker_image['path']
                    or not isinstance(worker_image['sha256'], str)
                    or _SHA.fullmatch(worker_image['sha256']) is None):
                raise InputError('worker image observation requires runtime file and an absolute pinned record')
        key = (str(Path(reference['store'])), reference['save_id'])
        if key in seen:
            raise InputError('duplicate save journal reference')
        seen.add(key)
        checked.append((*key, reference.get('runtime_file'), reference.get('runtime_directory'),
                        observation, digest, group, observation_directory, worker_image, runtime_directories))
    explanations = {
        'success': 'Validated synthetic callback record; not scientific success or restart permission.',
        'failed': 'Recorded synthetic save failure; do not automatically retry.',
        'execution_unknown': 'Execution outcome is unknown; inspect records without invoking callbacks.',
        'corrupt': 'Invalid save records; preserve evidence without repair or retry.',
    }
    diagnostics = []
    for (store, save_id, runtime_file, runtime_directory, observation,
         digest, group, observation_directory, worker_image, runtime_directories) in checked:
        query = query_simulated_save(store, save_id)
        missing = [
            'proposal_and_attempt_correspondence',
            'protected_writer_scope',
            'native_payload_validation',
            'independent_human_review',
        ]
        if query['status'] != 'success':
            missing.append({
                'failed': 'successful_save_completion',
                'execution_unknown': 'resolved_save_execution_outcome',
                'corrupt': 'valid_save_records',
            }[query['status']])
        diagnostics.append({
            'query': query,
            'runtime_file': runtime_file,
            'runtime_directory': runtime_directory,
            'loader_observation': observation,
            'loader_observation_sha256': digest,
            'loader_observations': group,
            'loader_observation_directory': observation_directory,
            'worker_image_observation': worker_image,
            'loader_runtime_directories': runtime_directories,
            'current_status_at_report_read_time_only': True,
            'interpretation': explanations[query['status']],
            'reference_source': 'caller',
            'proposal_correspondence_verified': False,
            'missing_checks': missing,
            'retry_authorized': False,
            'scientific_success_certified': False,
        })
    return diagnostics


def _bind_save_diagnostics(root, project, proposal_id, proposal_sha256, diagnostics):
    if not diagnostics:
        return
    from . import research_attempts
    from .research_runtime_files import _MAX_LOADER_SUBJECTS
    remaining_group_references = _MAX_LOADER_SUBJECTS - sum(
        len(item['loader_observations'] or []) for item in diagnostics)
    record, planned, _ = research_attempts._project_plan(root, project, proposal_id, proposal_sha256)
    checked_start = None
    if record.get('checked_start_simulation') is not None:
        from . import research_start_context as start
        stored = record['checked_start_simulation']
        if not isinstance(stored, dict) or not isinstance(stored.get('scope'), dict):
            raise InputError('invalid checked start scope')
        execution = start._execution(stored['scope'].get('execution'))
        packet_hash = stored['scope'].get('packet_sha256')
        if not isinstance(packet_hash, str) or len(packet_hash) != 64:
            raise InputError('invalid checked start packet digest')
        scope = dict(project_id=project['project_id'], proposal_id=proposal_id,
                     proposal_sha256=proposal_sha256, packet_sha256=packet_hash)
        checked_start = start._checked_store(stored, start._scope(scope, execution), planned['ledger'])
        bindings = planned.get('reservation_bindings', {})
        for attempt in checked_start['intents']:
            if attempt in bindings and bindings[attempt]['packet_sha256'] != packet_hash:
                raise InputError('checked start differs from reservation packet')
    current = {
        'project_id': project['project_id'],
        'proposal_id': proposal_id,
        'proposal_sha256': proposal_sha256,
    }
    for item in diagnostics:
        query = item['query']
        status = 'unavailable'
        if query['status'] in ('success', 'failed'):
            binding = query.get('proposal_binding')
            if binding is None:
                status = 'unbound'
            elif any(binding[key] != value for key, value in current.items()):
                status = 'different_proposal'
            else:
                attempt = planned['ledger']['attempts'].get(query['attempt_id'])
                if attempt is None:
                    status = 'unregistered_attempt'
                elif (attempt['case_id'] != binding['case_id']
                      or attempt['kind'] != binding['kind']):
                    status = 'different_attempt'
                else:
                    status = 'matching_recorded_scope'
                    item['planning_state'] = attempt['state']
        item['binding_status'] = status
        item['binding_source'] = 'unverified_simulation_metadata'
        execution_status = 'unavailable'
        if status == 'matching_recorded_scope':
            execution = query.get('execution_binding')
            if execution is None:
                execution_status = 'unbound'
            elif (checked_start is None
                  or query['attempt_id'] not in checked_start['intents']):
                execution_status = 'no_checked_start'
            else:
                expected = checked_start['scope']['execution']
                if any(execution[key] != value for key, value in expected.items()):
                    execution_status = 'different_execution'
                else:
                    _, proposal = research._entry(root, project, proposal_id)
                    snapshots = proposal['snapshots']
                    components = execution['components']
                    if (components['input_sha256'] != snapshots.get('input.json')
                            or components['code_sha256'] != snapshots.get('calculation.py')):
                        execution_status = 'different_input_or_code'
                    else:
                        execution_status = 'matching_recorded_execution'
        item['execution_binding_status'] = execution_status
        item['runtime_bytes_verified'] = False
        item['runtime_file_check'] = {
            'status': 'not_checked',
            'reason': 'no_runtime_file_or_unmatched_execution',
            'execution_authorized': False,
            'retry_authorized': False,
        }
        if (execution_status == 'matching_recorded_execution'
                and item['runtime_file'] is not None):
            from .research_runtime_files import inspect_runtime_file
            item['runtime_file_check'] = inspect_runtime_file(
                item['runtime_file'], query['execution_binding']['components']['runtime_sha256'])

        inventory = {
            'status': 'not_checked',
            'reason': 'no_runtime_directory_or_unmatched_execution',
            'execution_authorized': False,
            'retry_authorized': False,
        }
        if execution_status == 'matching_recorded_execution' and item['runtime_directory'] is not None:
            manifest_digest = components.get('runtime_manifest_sha256')
            if manifest_digest is None:
                inventory['reason'] = 'no_recorded_manifest_digest'
            else:
                from .research_runtime_files import inspect_runtime_inventory
                inventory = inspect_runtime_inventory(
                    item['runtime_directory'], manifest_digest,
                    expected_executable_sha256=components['runtime_sha256'])
                inventory['digest_source'] = 'matching_unverified_simulation_records'
                inventory['not_checked'].remove('execution_record_binding')
                inventory['not_checked'].append('execution_record_authenticity')
        item['runtime_inventory_check'] = inventory
        if item['runtime_directory'] is not None:
            from .research_boundary import inspect_runtime_placement
            item['runtime_placement_check'] = inspect_runtime_placement(inventory)
        if item['worker_image_observation'] is not None:
            from .research_worker_image import summarize_saved_worker_image
            reference = item['worker_image_observation']
            item['runtime_worker_image_check'] = summarize_saved_worker_image(
                reference['path'], reference['sha256'], item['runtime_file_check'],
                inventory=inventory)
        if item['loader_observation'] is not None:
            from .research_loader_probe import summarize_saved_text_observation
            item['runtime_text_observation_check'] = summarize_saved_text_observation(
                item['loader_observation'], item['loader_observation_sha256'], inventory)
        execution_matched = execution_status == 'matching_recorded_execution'
        bindings = components.get('loader_runtime_bindings') if execution_matched else None
        runtime_directories = item['loader_runtime_directories']
        if runtime_directories is not None or bindings is not None:
            from .research_loader_probe import summarize_loader_runtime_group

            references = item['loader_observations'] or []
            spent = max(0, len(bindings or {}) - len(references))
            item['runtime_loader_group_check'] = summarize_loader_runtime_group(
                references, bindings, runtime_directories or {},
                execution_matched=execution_matched,
                within_budget=spent <= remaining_group_references,
            )
            if spent <= remaining_group_references:
                remaining_group_references -= spent
        else:
            observation_directory = item['loader_observation_directory']
            references = item['loader_observations']
            collection = None
            if observation_directory is not None:
                collection, used = _collect_loader_group_references(
                    observation_directory, inventory, remaining_group_references)
                remaining_group_references -= used
                references = collection.get('references', [])
            if references is not None or inventory.get('required_loader_subjects') is not None:
                from .research_loader_probe import summarize_loader_group

                item['runtime_loader_group_check'] = summarize_loader_group(references or [], inventory)
                if collection is not None:
                    item['runtime_loader_group_check']['collection'] = collection
        item['missing_checks'].append('protected_runtime_bytes_and_actual_save_step')

        # Equality of local records is not authentication or actual execution.
        item['proposal_correspondence_verified'] = False


def _collect_loader_group_references(directory, inventory, remaining):
    expected = inventory.get('required_loader_subjects')
    if inventory['status'] not in ('match', 'incomplete'):
        return {'status': 'not_checked', 'reason': 'runtime_inventory_unavailable'}, 0
    if expected is None:
        return {'status': 'not_checked', 'reason': 'no_bound_loader_subjects'}, 0
    if len(expected) > remaining:
        return {'status': 'not_checked', 'reason': 'report_loader_reference_limit'}, 0
    from .research_loader_probe import inspect_saved_loader_observations
    return inspect_saved_loader_observations(directory, expected), len(expected)


def report(directory, evidence, *, proposal_id, proposal_sha256,
           manifest_sha256, figure_artifacts, save_journals=None):
    """Record verified existing files and missing associations for an audited plan.

    figure_artifacts maps IDs such as accuracy/0 to names in the existing research
    record. Caller mappings do not prove scientific correspondence or rendering.
    save_journals optionally reads simulation-only journal references; no retry
    or scientific/proposal correspondence is inferred from those snapshots.
    No plotting, approval, analysis settings change or calculation is performed.
    """
    source, record = _evidence(evidence, manifest_sha256)
    save_diagnostics = _save_diagnostics(save_journals)
    if not isinstance(figure_artifacts, dict):
        raise InputError('figure_artifacts must map planned figures to artifact names')
    mapping = json.loads(research._bytes(figure_artifacts))
    with research._locked(directory) as (root, project):
        entry, proposal = research._entry(root, project, proposal_id)
        if proposal['sha256'] != proposal_sha256:
            raise InputError('report proposal SHA256 differs')
        _bind_save_diagnostics(root, project, proposal_id, proposal_sha256, save_diagnostics)
        planned = _figures(proposal['plan'])
        for key, artifact in mapping.items():
            if key not in planned or not isinstance(artifact, str) or artifact not in record['artifacts']:
                raise InputError('unknown planned figure or evidence artifact')
        figures = []
        for key, figure in planned.items():
            name = mapping.get(key)
            figures.append({
                'id': key,
                'planned': figure,
                'artifact_name': name,
                'artifact': None if name is None else record['artifacts'][name],
                'mapping_source': 'caller',
            })
        value = {
            'project_id': project['project_id'],
            'proposal_id': proposal_id,
            'proposal_sha256': proposal_sha256,
            'audit_status': research._audit_status(entry, research._available_checker()),
            'evidence_record': str(source),
            'manifest_sha256': manifest_sha256,
            'material': record['material'],
            'recorded_conditions': record['conditions'],
            'recorded_outcome': record['outcome'],
            'results': record['results'],
            'convergence': record['convergence'],
            'cost': record['cost'],
            'scientific_assessment': record.get('scientific_assessment'),
            'figures': figures,
            'missing_figures': [key for key in planned if key not in mapping],
            'save_diagnostics': save_diagnostics,
            'figure_rendering_verified': False,
            'conditions_correspondence_verified': False,
            'human_approved': False,
            'execution_authorized': False,
            'solver_started': False,
        }
        if research._digest(source.read_bytes()) != manifest_sha256:
            raise InputError('research record changed before report publication')
        identifier = research._digest(research._bytes(value))
        value['id'] = identifier
        reports = entry.setdefault('evidence_reports', {})
        if not isinstance(reports, dict):
            raise InputError('invalid evidence report storage')
        previous = reports.get(identifier)
        if previous is None:
            reports[identifier] = value
            project['generation'] += 1
            research._save(root, project)
        elif previous != value:
            raise InputError('existing report differs from its content identifier')
        return json.loads(research._bytes(value))

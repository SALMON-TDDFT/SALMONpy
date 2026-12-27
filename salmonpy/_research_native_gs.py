"""Owning-group GS save finalization; root-only research bookkeeping."""
from contextlib import ExitStack
from pathlib import Path

from . import research, research_gs
from .errors import InputError, SCFReviewRequired


def record_native_state(directory, state, *, output_directory,
                         proposal_id, proposal_sha256, request_id, retry_id=None):
    from .native_gs import NativeGSState, _scf_disk_manifest
    if isinstance(state, SCFReviewRequired):
        state = state.result
    if not isinstance(state, NativeGSState):
        raise InputError('retained NativeGSState or its review pause required on all owning ranks')
    comm = state.session.comm
    error = None
    selection = None
    try:
        root = Path(directory).expanduser().resolve(strict=True)
        target = Path(output_directory).expanduser().resolve()
        if target == root or target in root.parents or root in target.parents:
            raise InputError('GS output must be outside the research control directory')
        selection = (str(root), str(target), proposal_id, proposal_sha256, request_id, retry_id)
        if comm.rank == 0:
            if target.exists():
                raise InputError('GS output directory already exists; use a new directory')
            scope = research_gs._record_scope(root, research._load(root), proposal_id, proposal_sha256, request_id)
            research_gs._check_retry(scope, request_id, retry_id)
    except Exception as failure:
        error = str(failure)
    admissions = comm.allgather((error, selection))
    if any(item[0] for item in admissions):
        raise InputError('GS completion admission failed: ' + str([item[0] for item in admissions]))
    if any(item[1] != selection for item in admissions):
        raise InputError('GS completion paths or proposal bindings differ across owning ranks')
    info = state.info
    agreements = comm.allgather(info.converged)
    if any(type(value) is not bool for value in agreements):
        raise InputError('computed SCF convergence information required on every owning rank')
    if any(value != info.converged for value in agreements):
        raise InputError('GS convergence information differs across owning ranks')
    with ExitStack() as stack:
        owner = None
        if retry_id is not None:
            if comm.rank == 0:
                try:
                    owner = stack.enter_context(research_gs._retry_write(
                        root, proposal_id, proposal_sha256, request_id, retry_id, target))
                except Exception as failure:
                    error = str(failure)
            error = comm.bcast(error, root=0)
            if error is not None:
                raise InputError('GS retry admission failed: ' + error)
        save_error = None
        try:
            state.save_scf(target)
        except Exception as failure:
            save_error = str(failure)
        failures = comm.allgather(save_error)
        save_error = next((failure for failure in failures if failure), None)
        saved = None
        if save_error is None:
            digest = None
            try:
                manifest = target / 'manifest.json'
                digest = research._digest(manifest.read_bytes())
                _scf_disk_manifest(target, state.session, state._input_text,
                                   state._assets, state.material_id)
                if digest != research._digest(manifest.read_bytes()):
                    raise InputError('SCF manifest changed during verification')
            except Exception as failure:
                error = str(failure)
            validations = comm.allgather((error, digest))
            save_error = next((item[0] for item in validations if item[0]), None)
            if save_error is None and any(item[1] != digest for item in validations):
                save_error = 'SCF manifest differs across owning ranks'
            if save_error is None:
                saved = {
                    'directory': str(target),
                    'schema': 'salmonpy.native-scf-disk/1',
                    'manifest_name': 'manifest.json',
                    'manifest_sha256': digest,
                    'validated_at_recording': True,
                }
        result = None
        publication_error = None
        if comm.rank == 0:
            try:
                diagnostics = _saved_diagnostics(target, state.material_id, info.converged)
                result = research_gs._publish_completion(
                    root, proposal_id, proposal_sha256, request_id, info.converged,
                    'native-scf', saved, save_error, diagnostics, retry_id=retry_id, owner=owner,
                )
            except Exception as failure:
                publication_error = str(failure)
        publication_error = comm.bcast(publication_error, root=0)
        if publication_error is not None:
            raise InputError('GS completion publication failed; retained state is unchanged: ' + publication_error)
        return result


def _saved_diagnostics(target, material_id, converged):
    """Reuse save_scf's report; never generate it twice or collect new arrays."""
    from .outputs import save_research_record
    artifacts = {}
    for name, filename in (('residuals', 'residuals.csv'), ('residual_plot', 'residuals.png')):
        path = target / 'diagnostics' / filename
        if path.is_file():
            artifacts[name] = path
    if not artifacts:
        return research_gs._diagnostics(None, None)
    index = target / 'research-record.json'
    save_research_record(
        index, material={'id': material_id}, conditions={}, results={},
        convergence={'status': 'converged' if converged else 'not-converged'},
        cost={}, outcome='completed', artifacts=artifacts,
    )
    return research_gs._diagnostics(index, research._digest(index.read_bytes()))

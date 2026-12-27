"""Read-only execution-boundary planning; no authentication or launch authority.

All arguments are untrusted records. Matching hashes establish correspondence
only. This module deliberately has no subprocess, solver, MPI or grant issuer.
A protected owner and independently verified human channel remain unimplemented.
"""
from collections.abc import Mapping
import re

_IDENTIFIERS = ("research_id", "stage_id", "case_id", "candidate_id")
_DIGESTS = ("proposal_sha256", "execution_sha256", "snapshot_sha256")
_BINDINGS = (*_IDENTIFIERS, *_DIGESTS)
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _valid(record, fields, digests=()):
    if not isinstance(record, Mapping):
        return False
    for field in fields:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            return False
    for field in digests:
        value = record.get(field)
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            return False
    return True


def assess_correspondence(candidate, display, decision, *, attempt_state="none",
                          hook_status="unknown"):
    """Compare supplied records without accepting a human claim or starting work.

    ``candidate`` is the proposed current execution snapshot, not a mutable
    project generation. The caller must not treat it as independently attested.
    Hook status is descriptive and cannot improve the result. Every return has
    execution_authorized=False, including perfectly matching synthetic records.
    No expiration, signature, deployment isolation or budget is verified here.
    """
    problems = []
    if not _valid(candidate, _BINDINGS, _DIGESTS):
        problems.append("invalid_candidate")
    display_fields = (*_BINDINGS, "display_id", "display_sha256", "review_nonce")
    if not _valid(display, display_fields, (*_DIGESTS, "display_sha256")):
        problems.append("invalid_display")
    elif display.get("complete") is not True:
        problems.append("incomplete_display")
    decision_fields = (*display_fields, "decision_id", "kind")
    if not _valid(decision, decision_fields, (*_DIGESTS, "display_sha256")):
        problems.append("invalid_decision")
    elif decision.get("kind") != "execute":
        problems.append("decision_is_not_execution")
    if not problems:
        for field in _BINDINGS:
            if candidate[field] != display[field]:
                problems.append("display_candidate_mismatch:" + field)
        for field in display_fields:
            if display[field] != decision[field]:
                problems.append("decision_display_mismatch:" + field)
    if attempt_state != "none":
        problems.append("attempt_requires_reconciliation")
    return {
        "bindings_match": not problems,
        "problems": problems,
        "hook_status": hook_status if isinstance(hook_status, str) else "unknown",
        "human_source_verified": False,
        "execution_authorized": False,
        "solver_started": False,
        "not_checked": [
            "independent_human_confirmation",
            "protected_current_candidate_and_snapshot",
            "grant_authenticity_audience_expiry_and_revocation",
            "atomic_attempt_reservation_and_budgets",
            "protected_deployment",
        ],
    }


def inspect_boundary_paths(paths):
    """Read POSIX path metadata only; never certify isolation or enable launch.

    Paths must name executor_code, authorization_store, snapshot_store and
    confirmation_config. Inspect each ancestor without resolving away symlinks.
    Same-owner objects remain mutable even when chmod removes write permission.
    ACLs, service credentials, host tools and confirmation identity require
    separate deployment evidence; clean POSIX metadata is not sufficient.
    """
    import os

    roles = ("executor_code", "authorization_store", "snapshot_store",
             "confirmation_config")
    get_owner = getattr(os, 'geteuid', None)
    owner = get_owner() if get_owner is not None else None
    findings = []
    observations = []
    if owner is None:
        findings.append({"reason": "posix_metadata_unavailable"})
    elif not isinstance(paths, dict) or set(paths) != set(roles):
        findings.append({"reason": "exact_boundary_roles_required"})
    else:
        for role in roles:
            observed, issues = _inspect_posix_path(paths[role], owner, {})
            observations.extend({"role": role, **item} for item in observed)
            findings.extend({"role": role, **item} for item in issues)
    return {
        "inspection": "posix_metadata_only" if owner is not None else "unavailable",
        "effective_uid": owner,
        "observations": observations,
        "findings": findings,
        "operating_mode": "preparation_only",
        "deployment_verified": False,
        "human_source_verified": False,
        "execution_authorized": False,
        "not_checked": [
            "acl_and_effective_write_access",
            "executor_service_and_launch_credentials",
            "independent_confirmation_identity_and_ui",
            "ai_shell_and_screen_access_to_confirmation",
            "mutable_dependencies_and_runtime_resolution",
        ],
    }


def _inspect_posix_path(value, owner, cache, *, require_regular=False):
    """Collect the observed path chain, stopping at any observed symlink."""
    from pathlib import Path
    import stat

    if not isinstance(value, str) or not Path(value).is_absolute() or chr(0) in value:
        return [], [{"reason": "absolute_path_required"}]
    target = Path(value)
    if ".." in target.parts:
        return [], [{"reason": "parent_traversal_refused"}]
    observations = []
    findings = []
    for item in (*reversed(target.parents), target):
        name = str(item)
        if item not in cache:
            try:
                cache[item] = item.lstat()
            except OSError as error:
                cache[item] = error
        info = cache[item]
        if isinstance(info, OSError):
            findings.append({"path": name, "reason": "metadata_unavailable", "errno": info.errno})
            break
        observations.append({"path": name, "owner_uid": info.st_uid,
                             "mode": stat.S_IMODE(info.st_mode)})
        if stat.S_ISLNK(info.st_mode):
            findings.append({"path": name, "reason": "symlink_requires_separate_boundary"})
            break
        if item != target and not stat.S_ISDIR(info.st_mode):
            findings.append({"path": name, "reason": "ancestor_not_directory"})
            break
        if item == target and require_regular and not stat.S_ISREG(info.st_mode):
            findings.append({"path": name, "reason": "runtime_target_not_regular"})
        if info.st_uid == owner:
            findings.append({"path": name, "reason": "same_effective_owner"})
        if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            findings.append({"path": name, "reason": "group_or_world_writable"})
    return observations, findings


def inspect_runtime_placement(inventory):
    """Observe POSIX placement and current-process access for a fixed inventory."""
    import os

    from .research_path_permissions import add_permission_observations

    result = {
        "status": "not_checked",
        "reason": "fixed_runtime_inventory_unavailable",
        "effective_uid": os.geteuid(),
        "targets": [],
        "path_components": [],
        "protected_runtime_verified": False,
        "execution_authorized": False,
        "retry_authorized": False,
        "not_checked": [
            "acl_and_effective_write_access",
            "executor_service_and_launch_credentials",
            "unlisted_and_system_runtime_dependencies",
            "protection_against_concurrent_path_changes",
            "independent_human_confirmation",
        ],
    }
    if not isinstance(inventory, dict) or inventory.get("status") not in ("match", "incomplete"):
        return result
    files = inventory.get("files")
    manifest = inventory.get("manifest_check")
    if (not isinstance(files, list) or not 0 < len(files) <= 1024
            or not isinstance(manifest, dict) or manifest.get("status") != "match"
            or any(not isinstance(item, dict) or "path" not in item for item in files)):
        return result
    cache = {}
    components = {}
    for kind, file in [("manifest", manifest), *(("payload", item) for item in files)]:
        observations, findings = _inspect_posix_path(
            file.get("path"), result["effective_uid"], cache, require_regular=True)
        components.update({item["path"]: item for item in observations})
        result["targets"].append({
            "kind": kind,
            "path": file.get("path"),
            "current_disk_status": file.get("status"),
            "findings": findings,
        })
    result["path_components"] = list(components.values())
    add_permission_observations(result["path_components"], cache)
    result["not_checked"].remove("acl_and_effective_write_access")
    result["not_checked"].append("delete_rename_or_replace_permissions")
    result["status"] = "findings" if any(item["findings"] for item in result["targets"]) else "no_posix_findings"
    result["reason"] = None
    return result

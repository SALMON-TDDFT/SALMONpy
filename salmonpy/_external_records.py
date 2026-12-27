"""Shared offline inventory primitives for external solver records."""
import hashlib
import json
import os
from pathlib import Path

from .errors import InputError
from . import research_sealing as storage
from .research_runtime_files import inspect_runtime_file
from .runtime import _relative


MAX_FILE_BYTES = 2**63 - 1


def digest(value):
    if not isinstance(value, str) or storage._SHA.fullmatch(value) is None:
        raise InputError('exact SHA256 required')
    return value


def label(value):
    if not isinstance(value, str) or not value.strip():
        raise InputError('nonempty string required')
    return value


def json_object(value):
    if not isinstance(value, dict) or not value:
        raise InputError('nonempty JSON object required')
    # JSON would silently coerce nested integer keys to strings. Reject them
    # before serialization so that recorded conditions preserve their meaning.
    def check_keys(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise InputError('string JSON keys required')
                check_keys(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check_keys(child)
    try:
        check_keys(value)
        return json.loads(storage._encoded(value))
    except (ValueError, TypeError, RecursionError) as error:
        raise InputError('invalid JSON metadata') from error


def root_path(path):
    return Path(path).expanduser().resolve(strict=True)


def relative(name):
    return str(_relative(name))


def capture(path):
    """Observe a regular file's SHA256 using the existing no-follow inspector."""
    result = inspect_runtime_file(str(path), '0'*64, max_bytes=MAX_FILE_BYTES)
    if result['status'] not in ('match', 'mismatch'):
        raise InputError(f"cannot record {path}: {result['status']}")
    return result['observed_sha256']


def check(path, expected):
    return inspect_runtime_file(str(path), digest(expected), max_bytes=MAX_FILE_BYTES)


def publish(path, record):
    raw = storage._encoded(record)
    if len(raw) > storage._MANIFEST_LIMIT:
        raise InputError('external manifest exceeds metadata capacity')
    path = Path(path)
    root = storage._open_dir(str(root_path(path.parent)))
    try:
        storage._write(root, path.name, raw)
        storage._sync(root)
    finally:
        os.close(root)
    return hashlib.sha256(raw).hexdigest()


def load(path, expected):
    path = Path(path)
    root = storage._open_dir(str(root_path(path.parent)))
    try:
        raw, record = storage._read(root, path.name)
    finally:
        os.close(root)
    if hashlib.sha256(raw).hexdigest() != digest(expected):
        raise InputError('external manifest SHA256 mismatch')
    return json_object(record)


def require_match(reports):
    failures = [(r['path'], r['status']) for r in reports if r['status'] != 'match']
    if failures:
        raise InputError('external file verification failed: ' + str(failures))

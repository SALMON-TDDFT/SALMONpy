import ctypes
import errno
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from salmonpy import research_path_permissions as permissions


def _result(value, error):
    ctypes.set_errno(error)
    return value


class PathPermissionsTests(unittest.TestCase):
    def test_darwin_acl_absence_and_errors_are_distinct(self):
        libc = Mock()
        for error, status in ((errno.ENOENT, "absent"), (errno.ENOTSUP, "unavailable")):
            with self.subTest(error=error):
                libc.acl_get_fd.side_effect = lambda fd: _result(None, error)
                self.assertEqual(permissions._acl_status(libc, 2)["status"], status)
        libc.acl_free.assert_not_called()

    def test_darwin_acl_entry_result_releases_the_acl(self):
        libc = Mock()
        libc.acl_get_fd.return_value = 23
        for value, error, expected in (
            (0, 0, "present"), (-1, errno.EINVAL, "absent"), (-1, errno.EIO, "unavailable"),
        ):
            with self.subTest(error=error):
                libc.acl_get_entry.side_effect = lambda *args: _result(value, error)
                self.assertEqual(permissions._acl_status(libc, 2)["status"], expected)
        self.assertEqual(libc.acl_free.call_count, 3)

    def test_effective_access_reports_denial_and_unavailable_separately(self):
        libc = Mock()
        for value, error, status in (
            (0, 0, "allowed"), (-1, errno.EACCES, "denied"),
            (-1, errno.EROFS, "denied"), (-1, errno.ENOENT, "unavailable"),
        ):
            with self.subTest(error=error):
                libc.faccessat.side_effect = lambda *args: _result(value, error)
                result = permissions._access_status(libc, 2, "runtime", os.W_OK)
                self.assertEqual(result["status"], status)
                libc.faccessat.assert_called_with(
                    2, b"runtime", os.W_OK,
                    permissions._AT_EACCESS | permissions._AT_SYMLINK_NOFOLLOW,
                )

    def test_missing_platform_keeps_requested_access_and_reason(self):
        path = Path("/")
        result = permissions._observe(path, path.lstat(), None, "platform_unsupported")
        self.assertEqual(result["effective_access"]["requested"], "write_and_search")
        self.assertEqual(result["acl"]["reason"], "platform_unsupported")
        self.assertEqual(result["effective_access"]["status"], "unavailable")

    @unittest.skipUnless(permissions.storage._SUPPORTED, "no POSIX no-follow support")
    def test_replaced_path_does_not_inherit_previous_permission_results(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder).resolve()
            path = parent / "runtime"
            path.touch()
            snapshot = path.lstat()
            path.rename(parent / "old")
            path.touch()
            libc = Mock()
            result = permissions._observe(path, snapshot, libc, None)
            self.assertEqual(result["acl"]["reason"], "path_metadata_changed")
            self.assertEqual(result["effective_access"]["status"], "unavailable")
            self.assertEqual(libc.mock_calls, [])

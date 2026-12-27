"""Synthetic ingress checks do not register a human decision or dispatch work."""
import copy
import json
import os
import socket
import sys
import unittest
from unittest.mock import patch

from salmonpy import research_ingress as api


class IngressTests(unittest.TestCase):
    def setUp(self):
        self.principals = {"human": 501, "ai": 502, "control": 503, "worker": 504}
        self.request = {"protocol": 1, "operation": "diagnose",
                        "request_id": "request-1", "body": {}}

    def check(self, endpoint="review", uid=501, raw=None):
        raw = json.dumps(self.request).encode("utf-8") if raw is None else raw
        with patch.object(api, "peer_credentials", return_value=(uid, 20)):
            return api.check_request(object(), raw, endpoint=endpoint,
                                     principals=self.principals)

    def test_role_matrix_has_positive_and_negative_controls(self):
        for endpoint, allowed in (("review", 501), ("start", 503), ("result", 504)):
            for uid in (0, 501, 502, 503, 504, 999):
                with self.subTest(endpoint=endpoint, uid=uid):
                    if uid == allowed:
                        result = self.check(endpoint, uid)
                        self.assertTrue(result["operation_allowed"])
                        self.assertFalse(result["execution_authorized"])
                        self.assertFalse(result["human_source_verified"])
                        self.assertFalse(result["solver_started"])
                    else:
                        with self.assertRaisesRegex(ValueError, "peer role"):
                            self.check(endpoint, uid)

    def test_unavailable_kernel_credentials_have_no_body_fallback(self):
        with patch.object(api, "peer_credentials", side_effect=ValueError("unavailable")):
            with self.assertRaises(ValueError):
                api.check_request(object(), b'{"uid":501,"origin":"human"}',
                                  endpoint="review", principals=self.principals)

    def test_forged_identity_fields_are_refused(self):
        for key, value in (("uid", 501), ("origin", "human"), ("approved", True)):
            with self.subTest(key=key):
                self.request[key] = value
                with self.assertRaises(ValueError):
                    self.check()
                del self.request[key]

    def test_endpoint_operation_confusion_is_refused(self):
        for endpoint, uid, operation in (("review", 501, "start"),
                                        ("start", 503, "confirm"),
                                        ("result", 504, "confirm")):
            self.request["operation"] = operation
            with self.assertRaisesRegex(ValueError, "operation"):
                self.check(endpoint, uid)

    def test_start_body_accepts_only_registered_identifiers(self):
        self.request["operation"] = "start"
        self.request["body"] = {"attempt_id": "attempt-1", "adapter_id": "adapter-1",
                                "snapshot_id": "snapshot-1", "execution_sha256": "a" * 64,
                                "kind": "initial"}
        self.assertTrue(self.check("start", 503)["operation_allowed"])
        for field in ("command", "env", "uid", "approved"):
            self.request["body"][field] = "arbitrary"
            with self.assertRaises(ValueError):
                self.check("start", 503)
            del self.request["body"][field]
        self.request["body"]["adapter_id"] = "../execute.py"
        with self.assertRaises(ValueError):
            self.check("start", 503)

    def test_confirmation_is_only_a_checked_unverified_request(self):
        self.request["operation"] = "confirm"
        self.request["body"] = {
            "research_id": "project", "stage_id": "response", "case_id": "case-a",
            "candidate_id": "v3", "proposal_sha256": "a" * 64,
            "execution_sha256": "b" * 64, "snapshot_sha256": "c" * 64,
            "display_id": "view-3", "display_sha256": "d" * 64,
            "review_nonce": "synthetic-nonce", "kind": "execute",
        }
        result = self.check()
        self.assertFalse(result["human_source_verified"])
        self.assertFalse(result["execution_authorized"])
        self.assertIn("current_snapshot_and_permit", result["not_checked"])

    def test_duplicate_keys_in_envelope_or_body_are_refused(self):
        for raw in (b'{"protocol":1,"protocol":1}',
                    b'{"protocol":1,"operation":"diagnose","request_id":"r",'
                    b'"body":{"uid":501,"uid":501}}'):
            with self.assertRaises(ValueError):
                self.check(raw=raw)

    def test_invalid_frame_type_encoding_size_and_nested_json_are_refused(self):
        for raw in (b"", b"x" * 65537, "not-bytes", b"\xff", b"[" * 2000,
                    b'{"protocol":NaN}'):
            with self.assertRaises(ValueError):
                self.check(raw=raw)

    def test_wrong_types_and_missing_fields_are_refused(self):
        for key, value in (("protocol", True), ("protocol", 2), ("operation", []),
                           ("request_id", ""), ("body", [])):
            old = self.request[key]
            self.request[key] = value
            with self.assertRaises(ValueError):
                self.check()
            self.request[key] = old

    def test_boolean_report_number_and_duplicate_artifacts_are_refused(self):
        self.request["operation"] = "report"
        self.request["body"] = {"attempt_id": "attempt-1", "report_number": 0,
                                "status": "ended", "artifacts": ["saved-data"]}
        self.assertTrue(self.check("result", 504)["operation_allowed"])
        for field, value in (("report_number", True), ("report_number", -1),
                             ("status", "approved"), ("artifacts", ["a", "a"])):
            previous = self.request["body"][field]
            self.request["body"][field] = value
            with self.assertRaises(ValueError):
                self.check("result", 504)
            self.request["body"][field] = previous

    def test_principals_must_be_distinct_non_root_and_exact(self):
        for principals in ({}, {**self.principals, "human": 0},
                           {**self.principals, "control": 501},
                           {**self.principals, "ai": True}):
            with self.assertRaises(ValueError):
                api.check_request(object(), b"{}", endpoint="review", principals=principals)

    def test_unknown_endpoint_is_refused(self):
        for endpoint in ("bogus", None, []):
            with self.assertRaises(ValueError):
                self.check(endpoint=endpoint)

    def test_inputs_and_subsequent_results_are_detached(self):
        before = copy.deepcopy(self.request)
        first = self.check()
        first["request"]["body"]["approved"] = True
        first["not_checked"].clear()
        self.assertEqual(before, self.request)
        self.assertNotIn("approved", self.check()["request"]["body"])
        self.assertTrue(self.check()["not_checked"])


class NativePeerTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin", "Darwin getpeereid adapter")
    def test_anonymous_socketpair_reports_actual_uid_without_a_listener(self):
        first, second = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.assertEqual(api.peer_credentials(first)[0], os.geteuid())
            self.assertEqual(api.peer_credentials(second)[0], os.geteuid())
        finally:
            first.close()
            second.close()

    @unittest.skipUnless(hasattr(socket, "AF_UNIX"), "Unix sockets unavailable")
    def test_unconnected_socket_is_refused(self):
        value = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            with self.assertRaises(ValueError):
                api.peer_credentials(value)
        finally:
            value.close()

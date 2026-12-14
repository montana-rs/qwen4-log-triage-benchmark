"""Unit tests for triage output schema validation and deterministic sanitizer."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage_bench.sanitize import (
    DeterministicSanitizer,
    SanitizerConfig,
    scan_for_leaks,
)
from triage_bench.schema import validate_triage_text


class TestSchemaValidation(unittest.TestCase):
    def test_valid_raw_json(self) -> None:
        payload = json.dumps(
            {
                "verdict": "true_positive",
                "severity": "medium",
                "category": "authentication",
                "recommended_action": "Block source IP and review sshd logs for successful logins.",
                "rationale": "Repeated sshd invalid user attempts from a single host indicate credential stuffing.",
            }
        )
        res = validate_triage_text(payload)
        self.assertTrue(res.valid, res.errors)
        self.assertIsNotNone(res.parsed)
        assert res.parsed is not None
        self.assertEqual(res.parsed.verdict, "true_positive")

    def test_valid_fenced_json(self) -> None:
        payload = (
            "Here is the triage result:\n```json\n"
            + json.dumps(
                {
                    "verdict": "false_positive",
                    "severity": "info",
                    "category": "host_anomaly",
                    "recommended_action": "Document LXC container exception and suppress noisy rule.",
                    "rationale": "Rootcheck hidden-process alert matches expected unprivileged container behavior.",
                }
            )
            + "\n```"
        )
        res = validate_triage_text(payload)
        self.assertTrue(res.valid, res.errors)

    def test_rejects_invalid_enum_and_extra_field(self) -> None:
        payload = json.dumps(
            {
                "verdict": "maybe",
                "severity": "medium",
                "category": "file_integrity",
                "recommended_action": "Check file diff.",
                "rationale": "Checksum changed unexpectedly on config file.",
                "extra": 123,
            }
        )
        res = validate_triage_text(payload)
        self.assertFalse(res.valid)
        self.assertTrue(any("invalid_verdict" in e for e in res.errors))
        self.assertTrue(any("extra_fields" in e for e in res.errors))

    def test_rejects_empty_response(self) -> None:
        res = validate_triage_text("   ")
        self.assertFalse(res.valid)
        self.assertIn("empty_response", res.errors)


class TestSanitizer(unittest.TestCase):
    def test_deterministic_redaction_and_zero_leaks(self) -> None:
        cfg = SanitizerConfig(
            hostnames={"secretbox": "host-linux-01"},
            usernames={"aliceadmin": "admin_user"},
            domains={"corp.internal": "lab.example"},
        )
        san = DeterministicSanitizer(cfg)
        sample = {
            "host": "secretbox",
            "full_log": (
                "Failed password for aliceadmin from 192.168.1.55 port 52122 "
                "via 100.108.71.23 mac aa:bb:cc:dd:ee:ff on secretbox.corp.internal "
                "path /home/aliceadmin/.ssh/authorized_keys cmd -u svc -p SuperSecret123!"
            ),
        }
        cleaned = san.sanitize_obj(sample)
        serialized = json.dumps(cleaned)
        self.assertIn("-p [REDACTED]", serialized)
        self.assertNotIn("SuperSecret123!", serialized)
        leaks = scan_for_leaks(
            serialized,
            forbidden_terms=["secretbox", "aliceadmin", "corp.internal"],
        )
        self.assertEqual(leaks, [])
        cleaned_again = san.sanitize_obj(sample)
        self.assertEqual(cleaned, cleaned_again)

    def test_leak_scanner_catches_private_ip_and_domain(self) -> None:
        leaks = scan_for_leaks("connect 10.0.0.42 host.tailnet.ts.net 192.168.1.25 -p MyPass99")
        self.assertTrue(any("10.0.0.42" in f for f in leaks))
        self.assertTrue(any("192.168.1.25" in f for f in leaks))
        self.assertTrue(any("cli_secret" in f for f in leaks))


if __name__ == "__main__":
    unittest.main()

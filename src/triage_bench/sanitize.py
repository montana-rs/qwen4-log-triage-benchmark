"""Deterministic log sanitization and privacy leakage verification.

Private homelab logs never leave local hardware. Any sample dataset, error
analysis snippet, or public artifact must pass both deterministic redaction and
strict leakage scanning before entering tracked files.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from dataclasses import dataclass, field
from typing import Any

# Documentation IPv4 prefixes (RFC 5737) allowed in public sanitized output.
ALLOWED_DOC_NETWORKS = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("0.0.0.0/32"),
)

IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
MAC_RE = re.compile(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b")
EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
HOME_PATH_RE = re.compile(r"(/home/)([a-zA-Z0-9._-]+)")
TAILSCALE_DOMAIN_RE = re.compile(r"\b[a-zA-Z0-9-]+\.ts\.net\b", re.IGNORECASE)
LOCAL_DOMAIN_RE = re.compile(r"\b[a-zA-Z0-9-]+\.(?:local|lan|home\.arpa|internal)\b", re.IGNORECASE)
CLI_SECRET_RE = re.compile(
    r"((?:-p|--password|--passwd|--token|--secret)\s+)(?!\[REDACTED\])(\S+)",
    re.IGNORECASE,
)
KV_SECRET_RE = re.compile(
    r"((?:password|passwd|secret|api_key|token)\s*=\s*)(?!\[REDACTED\])(\S+)",
    re.IGNORECASE,
)


def _is_allowed_public_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return any(addr in net for net in ALLOWED_DOC_NETWORKS)


@dataclass
class SanitizerConfig:
    """Private identifiers supplied at runtime from a local-only config file."""

    hostnames: dict[str, str] = field(default_factory=dict)
    usernames: dict[str, str] = field(default_factory=dict)
    domains: dict[str, str] = field(default_factory=dict)
    salt: str = "triage-bench-v1"


class DeterministicSanitizer:
    """Replaces IPs, hostnames, usernames, MACs, secrets, and domains deterministically."""

    def __init__(self, config: SanitizerConfig | None = None) -> None:
        self.config = config or SanitizerConfig()
        self._ip_map: dict[str, str] = {}
        self._mac_map: dict[str, str] = {}
        self._user_map: dict[str, str] = dict(self.config.usernames)

    def _stable_index(self, value: str, modulo: int) -> int:
        digest = hashlib.sha256(f"{self.config.salt}:{value}".encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % modulo

    def map_ip(self, ip_str: str) -> str:
        if _is_allowed_public_ip(ip_str):
            return ip_str
        if ip_str in self._ip_map:
            return self._ip_map[ip_str]

        addr = ipaddress.ip_address(ip_str)
        cgnat = ipaddress.ip_network("100.64.0.0/10")
        if addr.is_private or addr in cgnat:
            prefix = "198.51.100"
        else:
            prefix = "203.0.113"

        octet = 10 + self._stable_index(ip_str, 230)
        candidate = f"{prefix}.{octet}"
        used = set(self._ip_map.values())
        while candidate in used:
            octet = 10 + ((octet - 10 + 1) % 230)
            candidate = f"{prefix}.{octet}"
        self._ip_map[ip_str] = candidate
        return candidate

    def map_mac(self, mac_str: str) -> str:
        key = mac_str.lower()
        if key not in self._mac_map:
            idx = self._stable_index(key, 250)
            self._mac_map[key] = f"02:00:5e:00:53:{idx:02x}"
        return self._mac_map[key]

    def sanitize_text(self, text: str) -> str:
        out = text

        # Scrub inline CLI/KV secrets first
        out = CLI_SECRET_RE.sub(r"\1[REDACTED]", out)
        out = KV_SECRET_RE.sub(r"\1[REDACTED]", out)

        # Explicit private domains, hostnames, and usernames (longest first)
        for src, dst in sorted(self.config.domains.items(), key=lambda kv: -len(kv[0])):
            if src:
                out = re.sub(re.escape(src), dst, out, flags=re.IGNORECASE)

        for src, dst in sorted(self.config.hostnames.items(), key=lambda kv: -len(kv[0])):
            if src:
                out = re.sub(rf"\b{re.escape(src)}\b", dst, out, flags=re.IGNORECASE)

        for src, dst in sorted(self._user_map.items(), key=lambda kv: -len(kv[0])):
            if src:
                out = re.sub(rf"\b{re.escape(src)}\b", dst, out, flags=re.IGNORECASE)

        out = HOME_PATH_RE.sub(
            lambda m: f"{m.group(1)}{self._user_map.get(m.group(2), 'analyst')}",
            out,
        )
        out = TAILSCALE_DOMAIN_RE.sub("host.tailnet.example", out)
        out = LOCAL_DOMAIN_RE.sub("host.lab.example", out)
        out = EMAIL_RE.sub("user@lab.example", out)
        out = MAC_RE.sub(lambda m: self.map_mac(m.group(0)), out)
        out = IPV4_RE.sub(lambda m: self.map_ip(m.group(0)), out)
        return out

    def sanitize_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.sanitize_text(obj)
        if isinstance(obj, list):
            return [self.sanitize_obj(v) for v in obj]
        if isinstance(obj, dict):
            return {k: self.sanitize_obj(v) for k, v in obj.items()}
        return obj


def scan_for_leaks(
    text: str,
    forbidden_terms: list[str] | None = None,
) -> list[str]:
    """Return a list of potential privacy leaks found in text."""
    findings: list[str] = []

    for m in IPV4_RE.finditer(text):
        ip_match = m.group(0)
        prefix = text[max(0, m.start() - 20) : m.start()].lower()
        if any(tok in prefix for tok in ("benchmark check ", "cis ", "section ", "control ")):
            continue
        if not _is_allowed_public_ip(ip_match):
            findings.append(f"non_doc_ipv4:{ip_match}")

    for dom in TAILSCALE_DOMAIN_RE.findall(text):
        findings.append(f"tailscale_domain:{dom}")

    for dom in LOCAL_DOMAIN_RE.findall(text):
        if not dom.lower().endswith(".example"):
            findings.append(f"local_domain:{dom}")

    for mac in MAC_RE.findall(text):
        if not mac.lower().startswith("02:00:5e:00:53:"):
            findings.append(f"raw_mac:{mac}")

    for match in CLI_SECRET_RE.findall(text):
        findings.append(f"cli_secret:{match[0].strip()}")

    for term in forbidden_terms or []:
        if term and re.search(rf"\b{re.escape(term)}\b", text, flags=re.IGNORECASE):
            findings.append(f"forbidden_term:{term}")

    return sorted(set(findings))


def scan_json_file(path: str, forbidden_terms: list[str] | None = None) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    return scan_for_leaks(raw, forbidden_terms=forbidden_terms)

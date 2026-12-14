#!/usr/bin/env python3
"""Build sanitized, category-balanced Wazuh triage dataset and locked train/test split.

All inputs come strictly from local homelab telemetry stored under data/private/
(never committed). Every output record is:
  1. Anchored on the hand-reviewed gold examples and explicit SOC triage rules.
  2. Deterministically sanitized (zero real hostnames, IPs, usernames, or secrets).
  3. Validated against TRIAGE_OUTPUT_JSON_SCHEMA and scanned for privacy leaks.
  4. Split once into a locked stratified held-out test set (~80 alerts) with
     SHA-256 hashes recorded in splits/split_manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage_bench.sanitize import (
    DeterministicSanitizer,
    SanitizerConfig,
    scan_for_leaks,
)
from triage_bench.schema import (
    CATEGORY_LABELS,
    SEVERITY_LABELS,
    VERDICT_LABELS,
    validate_triage_dict,
)


SENSITIVE_CIS_KEYWORDS = (
    "sshd",
    "ssh",
    "password",
    "passwd",
    "shadow",
    "pam_",
    "sudo",
    "firewall",
    "ufw",
    "nftables",
    "iptables",
    "apparmor",
    "audit",
    "root",
    "su command",
    "login",
    "telnet",
    "rsh",
    "ldap",
    "crypt",
)

SENSITIVE_FIM_PREFIXES = (
    "/etc/pam.d/",
    "/etc/ssh/",
    "/etc/runit/runsvdir/",
    "/etc/wazuh-",
    "/etc/profile.d/",
    "/etc/test-fim",
    "/etc/fim-test",
    "/etc/passwd",
    "/etc/shadow",
    "/etc/sudoers",
    "/usr/bin/ssh",
    "/usr/sbin/sulogin",
    "/usr/sbin/agetty",
    "/usr/sbin/getty",
    "/usr/bin/setpriv",
    "/usr/sbin/pivot_root",
    "/usr/sbin/switch_root",
)

VOLATILE_PIHOLE_TOKENS = (
    "pihole-FTL.db",
    "gravity.db_temp",
    "gravity_old.db",
    "gravity_backups",
    "/etc/pihole/versions",
    "/etc/pihole/listsCache/",
)

PACKAGE_FIM_TOKENS = (
    ".dpkg-new",
    ".dpkg-tmp",
    "/etc/ld.so.cache",
    "/etc/alternatives/",
    "/etc/resolv.conf",
)

SENSITIVE_SUDO_PATTERNS = (
    "wazuh-passwords",
    "local_rules.xml",
    "tee /etc/",
    "tee -a /etc/",
    "rm /etc/",
    "timedatectl",
    "apt purge",
    "apt upgrade",
    "apt install",
    "apt autoremove",
)

READONLY_SUDO_PATTERNS = (
    "agent_control -l",
    "systemctl status",
    "/usr/bin/ls ",
    "/usr/bin/grep ",
    "/usr/bin/cat ",
    "/usr/bin/sed -n",
    "wazuh-logtest",
    "apt update",
)


def compact_alert(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract a clean, token-bounded view of a Wazuh alert without bloat."""
    rule = raw.get("rule", {})
    agent = raw.get("agent", {})
    data = raw.get("data", {})
    syscheck = raw.get("syscheck", {})

    compact_data: dict[str, Any] = {}
    if isinstance(data, dict):
        if "sca" in data and isinstance(data["sca"], dict):
            sca = data["sca"]
            chk = sca.get("check", {})
            compact_data["sca"] = {
                "policy": sca.get("policy", ""),
                "score": sca.get("score"),
                "check_title": chk.get("title", ""),
                "check_result": chk.get("result", ""),
                "check_rationale": str(chk.get("rationale", ""))[:260],
                "check_remediation": str(chk.get("remediation", ""))[:220],
            }
        elif "vulnerability" in data and isinstance(data["vulnerability"], dict):
            v = data["vulnerability"]
            pkg = v.get("package", {})
            compact_data["vulnerability"] = {
                "cve": v.get("cve", ""),
                "severity": v.get("severity", ""),
                "status": v.get("status", ""),
                "cvss_base": (v.get("score") or {}).get("base", ""),
                "package": f"{pkg.get('name', '')} {pkg.get('version', '')}".strip(),
                "title": v.get("title", ""),
            }
        else:
            for k in ("srcuser", "dstuser", "srcip", "srcport", "tty", "pwd", "command", "file", "title", "dpkg_status", "package", "version"):
                if k in data and data[k] not in (None, ""):
                    compact_data[k] = data[k]

    compact_syscheck: dict[str, Any] = {}
    if isinstance(syscheck, dict) and syscheck.get("path"):
        compact_syscheck = {
            "path": syscheck.get("path", ""),
            "event": syscheck.get("event", ""),
            "mode": syscheck.get("mode", ""),
            "changed_attributes": syscheck.get("changed_attributes", []),
        }

    full_log = str(raw.get("full_log", "") or "")
    # Trim verbose checksum hex dumps while keeping file path, mode, and attributes
    if len(full_log) > 420:
        full_log = full_log[:420] + "... [truncated]"

    out: dict[str, Any] = {
        "timestamp": raw.get("timestamp", ""),
        "agent": {
            "name": agent.get("name", ""),
            "id": agent.get("id", ""),
        },
        "location": raw.get("location", ""),
        "rule": {
            "id": str(rule.get("id", "")),
            "level": int(rule.get("level", 0)),
            "description": rule.get("description", ""),
            "groups": list(rule.get("groups", [])),
        },
        "data": compact_data,
        "full_log": full_log,
    }
    if compact_syscheck:
        out["syscheck"] = compact_syscheck
    return out


def label_alert(raw: dict[str, Any]) -> tuple[dict[str, str], str] | None:
    """Assign canonical SOC triage labels strictly from alert evidence.

    Returns (label_dict, dedup_key) or None if the alert is out of benchmark scope
    (e.g., agent lifecycle heartbeat 501/502/503/506).
    """
    rule = raw.get("rule", {})
    rid = str(rule.get("id", ""))
    desc = str(rule.get("description", ""))
    data = raw.get("data", {}) if isinstance(raw.get("data"), dict) else {}
    syscheck = raw.get("syscheck", {}) if isinstance(raw.get("syscheck"), dict) else {}
    full_log = str(raw.get("full_log", "") or "")

    # 1. File Integrity Monitoring (550 modified, 553 deleted, 554 added)
    if rid in ("550", "553", "554"):
        path = str(syscheck.get("path", ""))
        if not path:
            m = re.search(r"File '([^']+)'", full_log)
            path = m.group(1) if m else ""
        if not path:
            return None

        if any(tok in path for tok in VOLATILE_PIHOLE_TOKENS):
            return (
                {
                    "verdict": "false_positive",
                    "severity": "info",
                    "category": "file_integrity",
                    "recommended_action": "Add volatile DNS database and status paths to the Wazuh syscheck ignore list.",
                    "rationale": f"FIM rule {rid} triggered on routine volatile application file ({path}) that updates continuously during normal DNS service operation.",
                },
                f"fim_vol:{rid}:{path}",
            )

        if any(tok in path for tok in PACKAGE_FIM_TOKENS):
            return (
                {
                    "verdict": "benign_informational",
                    "severity": "info",
                    "category": "file_integrity",
                    "recommended_action": "Correlate with recent dpkg package updates; no incident escalation needed if maintenance was scheduled.",
                    "rationale": f"FIM rule {rid} recorded an expected package-managed or system-linker artifact ({path}) consistent with routine OS package updates.",
                },
                f"fim_pkg:{rid}:{path}",
            )

        if any(path.startswith(pref) for pref in SENSITIVE_FIM_PREFIXES):
            is_auth_or_siem = any(
                path.startswith(p)
                for p in ("/etc/pam.d/", "/etc/ssh/", "/etc/runit/runsvdir/", "/etc/wazuh-", "/usr/bin/ssh")
            )
            sev = "medium" if is_auth_or_siem else "low"
            return (
                {
                    "verdict": "true_positive",
                    "severity": sev,
                    "category": "file_integrity",
                    "recommended_action": "Verify the file change against change-control records, inspect file diff/permissions, and confirm the modifying user.",
                    "rationale": f"FIM rule {rid} detected a security-relevant system file change on {path}; unverified modifications to auth, service, or system paths require analyst validation.",
                },
                f"fim_sens:{rid}:{path}",
            )

        # Other /usr/sbin or /usr/bin binary modifications during updates
        if path.startswith(("/usr/bin/", "/usr/sbin/")):
            return (
                {
                    "verdict": "benign_informational",
                    "severity": "info",
                    "category": "file_integrity",
                    "recommended_action": "Verify package checksum via dpkg -V and confirm alignment with a scheduled OS patch window.",
                    "rationale": f"FIM rule {rid} fired on standard OS binary path {path}; consistent with routine package upgrades when paired with dpkg activity.",
                },
                f"fim_bin:{rid}:{path}",
            )
        return None

    # 2. Rootcheck anomaly (510)
    if rid == "510":
        fpath = str(data.get("file", ""))
        if "/dev/.lxc" in fpath:
            return (
                {
                    "verdict": "false_positive",
                    "severity": "info",
                    "category": "host_anomaly",
                    "recommended_action": "Exclude /dev/.lxc container mount paths from rootcheck hidden-file scanning and document the exception.",
                    "rationale": f"Rootcheck flagged {fpath} as a hidden file under /dev, which is a known unprivileged LXC container procfs mount artifact rather than a rootkit.",
                },
                f"rootcheck:{fpath}",
            )
        return None

    # 3. CIS SCA Compliance (19007 failed, 19008 passed, 19009 N/A, 19004 summary)
    if rid == "19007":
        title = str(data.get("sca", {}).get("check", {}).get("title", desc))
        t_low = title.lower()
        is_medium = any(kw in t_low for kw in SENSITIVE_CIS_KEYWORDS)
        sev = "medium" if is_medium else "low"
        return (
            {
                "verdict": "true_positive",
                "severity": sev,
                "category": "compliance_and_vuln",
                "recommended_action": "Review the CIS remediation guidance, apply the hardening configuration change, and re-run the SCA scan to verify compliance.",
                "rationale": f"CIS benchmark check failed ({title}), indicating a genuine host hardening gap that increases attack surface if left unremediated.",
            },
            f"sca_fail:{title}",
        )

    if rid in ("19008", "19009"):
        title = str(data.get("sca", {}).get("check", {}).get("title", desc))
        result = "passed" if rid == "19008" else "not applicable"
        return (
            {
                "verdict": "benign_informational",
                "severity": "info",
                "category": "compliance_and_vuln",
                "recommended_action": "No action required; retain for compliance audit history.",
                "rationale": f"CIS benchmark control reported as {result} ({title}), requiring no security intervention.",
            },
            f"sca_ok:{rid}:{title}",
        )

    if rid == "19004":
        return (
            {
                "verdict": "true_positive",
                "severity": "medium",
                "category": "compliance_and_vuln",
                "recommended_action": "Prioritize remediation of failed authentication, firewall, and audit CIS controls to raise baseline host compliance above 50%.",
                "rationale": "Host SCA compliance summary scored below 50%, indicating broad baseline hardening deficiencies across the system.",
            },
            f"sca_summary:{raw.get('agent', {}).get('name', '')}:{desc}",
        )

    # 4. Vulnerability Detector (23502 CVE solved)
    if rid == "23502":
        vuln = data.get("vulnerability", {})
        cve = vuln.get("cve", "CVE")
        pkg = (vuln.get("package") or {}).get("name", "package")
        return (
            {
                "verdict": "benign_informational",
                "severity": "info",
                "category": "compliance_and_vuln",
                "recommended_action": "No remediation action required; close tracking ticket as patched.",
                "rationale": f"Vulnerability detector confirmed {cve} affecting {pkg} was resolved following a package update.",
            },
            f"cve_solved:{cve}:{pkg}",
        )

    # 5. Package management & service lifecycle (2901, 2902, 2904, 3333, 40704)
    if rid in ("2901", "2902", "2904"):
        pkg = str(data.get("package", "package"))
        status = str(data.get("dpkg_status", desc))
        return (
            {
                "verdict": "benign_informational",
                "severity": "info",
                "category": "package_and_service",
                "recommended_action": "Confirm package state completed cleanly (dpkg --configure -a if needed); no security escalation required for expected maintenance.",
                "rationale": f"Standard Debian package lifecycle event ({status}) for {pkg}; transient dpkg configuration states are normal during patching.",
            },
            f"dpkg:{rid}:{pkg}:{data.get('version', '')}",
        )

    if rid in ("3333", "40704"):
        return (
            {
                "verdict": "true_positive",
                "severity": "low",
                "category": "package_and_service",
                "recommended_action": "Inspect systemd journal logs to determine whether the service stop or exit failure was caused by maintenance, misconfiguration, or tampering.",
                "rationale": f"Service availability alert ({desc}) indicates a daemon stopped or exited abnormally and warrants operational verification.",
            },
            f"svc:{rid}:{full_log[:60]}",
        )

    # 6. Authentication (5501, 5502, 5715 benign; 5710, 5503, 5557, 5760, 2502 true_positive)
    if rid in ("5501", "5502", "5715"):
        return (
            {
                "verdict": "benign_informational",
                "severity": "info",
                "category": "authentication",
                "recommended_action": "No action required; retain in authentication audit log.",
                "rationale": f"Routine authentication lifecycle event ({desc}) consistent with normal local or interactive session activity.",
            },
            f"auth_ok:{rid}:{raw.get('id', '')}",
        )

    if rid == "5710":
        return (
            {
                "verdict": "true_positive",
                "severity": "medium",
                "category": "authentication",
                "recommended_action": "Verify whether the source IP is authorized, check for repeated attempts across hosts, and consider rate-limiting or blocking the source.",
                "rationale": "SSH login attempt against a non-existent username indicates reconnaissance or credential guessing (MITRE T1110) requiring source verification.",
            },
            f"auth_fail:{rid}:{raw.get('id', '')}",
        )

    if rid in ("5503", "5557"):
        return (
            {
                "verdict": "true_positive",
                "severity": "medium",
                "category": "authentication",
                "recommended_action": "Correlate PAM authentication failure with sshd logs, verify the source IP/user, and monitor for brute-force escalation.",
                "rationale": f"PAM reported an authentication failure ({desc}), which warrants correlation against concurrent SSH probes or credential guessing.",
            },
            f"auth_fail:{rid}:{raw.get('id', '')}",
        )

    if rid == "5760":
        return (
            {
                "verdict": "true_positive",
                "severity": "high",
                "category": "authentication",
                "recommended_action": "Investigate source IP immediately, confirm PermitRootLogin is disabled in sshd_config, and check for any successful logins from the same source.",
                "rationale": "Direct SSH password authentication failure targeting the root account is a high-priority credential attack indicator.",
            },
            f"auth_root:{rid}:{raw.get('id', '')}",
        )

    if rid == "2502":
        return (
            {
                "verdict": "true_positive",
                "severity": "high",
                "category": "authentication",
                "recommended_action": "Investigate the source IP immediately, check for account compromise, block abusive sources, and enforce SSH key-only authentication.",
                "rationale": "Wazuh level-10 alert triggered on repeated SSH/PAM authentication failures in a single session, indicating active password brute-force activity (MITRE T1110.001).",
            },
            f"auth_brute:{rid}:{raw.get('id', '')}",
        )

    # 7. Privilege Escalation & Account Creation (5402, 5403, 5902)
    if rid == "5902":
        return (
            {
                "verdict": "true_positive",
                "severity": "medium",
                "category": "privilege_escalation",
                "recommended_action": "Confirm the new user account matches an authorized package installation or change ticket, and verify shell/UID restrictions.",
                "rationale": "Creation of a new local user account (rule 5902) is a persistence-relevant event (MITRE T1136.001) that must be validated against authorized system changes.",
            },
            f"useradd:{raw.get('id', '')}",
        )

    if rid == "5403":
        return (
            {
                "verdict": "true_positive",
                "severity": "low",
                "category": "privilege_escalation",
                "recommended_action": "Verify the user is authorized for sudo access and review the executed command.",
                "rationale": "First-time sudo execution by a local account should be verified to ensure expected privilege assignment.",
            },
            f"sudo_first:{raw.get('id', '')}",
        )

    if rid == "5402":
        cmd = str(data.get("command", full_log))
        if "wazuh-passwords" in cmd:
            return (
                {
                    "verdict": "true_positive",
                    "severity": "high",
                    "category": "privilege_escalation",
                    "recommended_action": "Verify authorization immediately, inspect shell history for exposed credentials, and rotate any accessed service passwords.",
                    "rationale": "Privileged sudo execution accessed or extracted a credential file/tool (MITRE T1552.001), posing high credential-exposure risk if unauthorized.",
                },
                f"sudo_cred:{raw.get('id', '')}",
            )
        if any(p in cmd for p in READONLY_SUDO_PATTERNS):
            return (
                {
                    "verdict": "benign_informational",
                    "severity": "info",
                    "category": "privilege_escalation",
                    "recommended_action": "No escalation required; retain for routine privileged-command audit trail.",
                    "rationale": "Interactive admin sudo ran a read-only inspection, status, or repository-refresh command consistent with normal host administration.",
                },
                f"sudo_ro:{raw.get('id', '')}",
            )
        if any(p in cmd for p in SENSITIVE_SUDO_PATTERNS):
            sev = "medium" if any(k in cmd for k in ("local_rules.xml", "tee /etc/", "rm /etc/", "timedatectl")) else "low"
            return (
                {
                    "verdict": "true_positive",
                    "severity": sev,
                    "category": "privilege_escalation",
                    "recommended_action": "Verify the privileged system modification against an approved maintenance window or change record and review resulting file diffs.",
                    "rationale": "Privileged sudo execution modified system files, SIEM detection rules, timezone settings, or installed packages, requiring change verification.",
                },
                f"sudo_mut:{raw.get('id', '')}",
            )
        return None

    return None


def build_alert_text(alert: dict[str, Any]) -> str:
    """Render a compact, readable representation used by both classical ML and LLMs."""
    rule = alert["rule"]
    parts = [
        f"agent={alert['agent']['name']} (id={alert['agent']['id']})",
        f"location={alert['location']}",
        f"rule_id={rule['id']} rule_level={rule['level']}",
        f"rule_desc={rule['description']}",
        f"groups={','.join(rule['groups'])}",
    ]
    if alert.get("syscheck"):
        sc = alert["syscheck"]
        parts.append(f"syscheck_path={sc.get('path', '')} event={sc.get('event', '')} mode={sc.get('mode', '')}")
    if alert.get("data"):
        parts.append(f"data={json.dumps(alert['data'], sort_keys=True)}")
    if alert.get("full_log"):
        parts.append(f"full_log={alert['full_log']}")
    return "\n".join(parts)


def build_text_only_no_rule_meta(alert: dict[str, Any]) -> str:
    """Ablation feature view: omits rule.id and rule.level to test text-only generalization."""
    parts = [
        f"agent={alert['agent']['name']}",
        f"location={alert['location']}",
        f"rule_desc={alert['rule']['description']}",
    ]
    if alert.get("syscheck"):
        sc = alert["syscheck"]
        parts.append(f"syscheck_path={sc.get('path', '')} event={sc.get('event', '')} mode={sc.get('mode', '')}")
    if alert.get("data"):
        parts.append(f"data={json.dumps(alert['data'], sort_keys=True)}")
    if alert.get("full_log"):
        parts.append(f"full_log={alert['full_log']}")
    return "\n".join(parts)


def stratified_locked_split(
    records: list[dict[str, Any]],
    test_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic stratified split on (verdict, severity, category)."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        lbl = rec["label"]
        strata[(lbl["verdict"], lbl["severity"], lbl["category"])].append(rec)

    train: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    n_total = len(records)
    test_ratio = test_size / n_total

    # First pass: proportional allocation per stratum (keeping at least 1 in train when len >= 2)
    remainders: list[tuple[float, tuple[str, str, str]]] = []
    alloc: dict[tuple[str, str, str], int] = {}
    for key in sorted(strata.keys()):
        items = strata[key]
        rng.shuffle(items)
        exact = len(items) * test_ratio
        base = int(exact)
        if len(items) >= 2 and base == len(items):
            base = len(items) - 1
        if len(items) == 1:
            base = 0
        alloc[key] = base
        remainders.append((exact - base, key))

    # Adjust to hit exact test_size
    current = sum(alloc.values())
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, key in remainders:
        if current >= test_size:
            break
        if len(strata[key]) - alloc[key] >= 2:
            alloc[key] += 1
            current += 1

    # Fallback if still short (allow splitting 2-item strata 1/1)
    if current < test_size:
        for _, key in remainders:
            if current >= test_size:
                break
            if len(strata[key]) - alloc[key] >= 1 and len(strata[key]) >= 2:
                alloc[key] += 1
                current += 1

    for key in sorted(strata.keys()):
        items = strata[key]
        k_test = alloc[key]
        test.extend(items[:k_test])
        train.extend(items[k_test:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build sanitized dataset and locked train/test split.")
    ap.add_argument("--raw-json", type=Path, default=ROOT / "data/private/raw/wazuh-alerts-bulk.json")
    ap.add_argument("--gold-json", type=Path, default=ROOT / "data/private/gold/gold-examples-scaffold.json")
    ap.add_argument("--sanitizer-config", type=Path, default=ROOT / "data/private/sanitizer_config.json")
    ap.add_argument("--out-private-dir", type=Path, default=ROOT / "data/private")
    ap.add_argument("--out-manifest", type=Path, default=ROOT / "splits/split_manifest.json")
    ap.add_argument("--out-public-sample", type=Path, default=ROOT / "data/public_sample_alerts.jsonl")
    ap.add_argument("--test-size", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    cfg_raw = json.loads(args.sanitizer_config.read_text(encoding="utf-8"))
    agent_aliases: dict[str, str] = cfg_raw.get("agent_aliases", {})
    san_cfg = SanitizerConfig(
        hostnames=cfg_raw.get("hostnames", {}),
        usernames=cfg_raw.get("usernames", {}),
        domains=cfg_raw.get("domains", {}),
        salt=cfg_raw.get("salt", "triage-bench-v1"),
    )
    sanitizer = DeterministicSanitizer(san_cfg)
    forbidden_terms = (
        list(san_cfg.hostnames.keys())
        + list(san_cfg.usernames.keys())
        + list(san_cfg.domains.keys())
    )

    def normalize_agent_host(alert_obj: dict[str, Any]) -> dict[str, Any]:
        aname = str(alert_obj.get("agent", {}).get("name", ""))
        if aname in agent_aliases:
            alias = agent_aliases[aname]
            alert_obj["agent"]["name"] = alias
            fl = alert_obj.get("full_log", "")
            if fl:
                # Replace syslog hostname token right after timestamp (e.g. "Sep 04 18:04:41 pihole ")
                alert_obj["full_log"] = re.sub(
                    rf"^([A-Z][a-z]{{2}}\s+\d+\s+\d\d:\d\d:\d\d\s+){re.escape(aname)}(\s+)",
                    rf"\1{alias}\2",
                    fl,
                )
        return alert_obj

    raw_doc = json.loads(args.raw_json.read_text(encoding="utf-8"))
    raw_alerts = [h["_source"] for h in raw_doc["hits"]["hits"]]

    gold_doc = json.loads(args.gold_json.read_text(encoding="utf-8"))
    gold_ids = {str(ex["input"]["id"]) for ex in gold_doc["examples"]}

    # Bucket candidate alerts by balanced quota groups while deduplicating templates/paths
    buckets: dict[str, list[tuple[dict[str, Any], dict[str, str], str]]] = defaultdict(list)
    seen_ids: set[str] = set()
    seen_dedup_keys: set[str] = set()

    # Sort so gold anchor IDs are inspected first, then deterministic timestamp order
    raw_alerts_sorted = sorted(
        raw_alerts,
        key=lambda a: (0 if str(a.get("id", "")) in gold_ids else 1, str(a.get("timestamp", "")), str(a.get("id", ""))),
    )

    for raw in raw_alerts_sorted:
        aid = str(raw.get("id", ""))
        if not aid or aid in seen_ids:
            continue
        labeled = label_alert(raw)
        if labeled is None:
            continue
        lbl, dedup_key = labeled
        rid = str(raw.get("rule", {}).get("id", ""))

        # Allow multiple distinct timestamps for volatile WAL noise (different hashes/times)
        # up to bucket cap; for all other templates require unique dedup_key to avoid leakage.
        is_wal = dedup_key.startswith("fim_vol:")
        if not is_wal and dedup_key in seen_dedup_keys:
            continue

        seen_ids.add(aid)
        seen_dedup_keys.add(dedup_key)

        bucket_name = (
            f"{lbl['verdict']}__{lbl['severity']}__{lbl['category']}__r{rid}"
            if rid in ("550", "553", "554", "510", "19007", "19008", "19009", "23502", "2904", "2902", "2901", "5501", "5502", "5402")
            else f"{lbl['verdict']}__{lbl['severity']}__{lbl['category']}"
        )
        buckets[bucket_name].append((raw, lbl, dedup_key))

    # Explicit balanced quotas per bucket to reach ~260 diverse real alerts
    quotas: dict[str, int] = {
        # False positives (~55)
        "false_positive__info__file_integrity__r550": 20,
        "false_positive__info__file_integrity__r553": 2,
        "false_positive__info__file_integrity__r554": 3,
        "false_positive__info__host_anomaly__r510": 30,
        # Benign informational (~95)
        "benign_informational__info__package_and_service__r2904": 15,
        "benign_informational__info__package_and_service__r2902": 13,
        "benign_informational__info__package_and_service__r2901": 2,
        "benign_informational__info__compliance_and_vuln__r19008": 15,
        "benign_informational__info__compliance_and_vuln__r19009": 10,
        "benign_informational__info__compliance_and_vuln__r23502": 15,
        "benign_informational__info__authentication__r5501": 6,
        "benign_informational__info__authentication__r5502": 6,
        "benign_informational__info__authentication": 2,
        "benign_informational__info__privilege_escalation__r5402": 10,
        "benign_informational__info__file_integrity__r550": 4,
        "benign_informational__info__file_integrity__r553": 3,
        "benign_informational__info__file_integrity__r554": 4,
        # True positives (~110)
        "true_positive__medium__authentication": 31,
        "true_positive__high__authentication": 7,
        "true_positive__medium__compliance_and_vuln__r19007": 20,
        "true_positive__low__compliance_and_vuln__r19007": 18,
        "true_positive__medium__compliance_and_vuln": 2,
        "true_positive__medium__file_integrity__r550": 6,
        "true_positive__medium__file_integrity__r553": 4,
        "true_positive__medium__file_integrity__r554": 2,
        "true_positive__low__file_integrity__r550": 4,
        "true_positive__low__file_integrity__r553": 2,
        "true_positive__low__file_integrity__r554": 2,
        "true_positive__high__privilege_escalation__r5402": 5,
        "true_positive__medium__privilege_escalation__r5402": 6,
        "true_positive__low__privilege_escalation__r5402": 4,
        "true_positive__medium__privilege_escalation": 2,
        "true_positive__low__privilege_escalation": 2,
        "true_positive__low__package_and_service": 2,
    }

    selected_records: list[dict[str, Any]] = []
    for bname in sorted(buckets.keys()):
        items = buckets[bname]
        cap = quotas.get(bname, 5)
        # Keep gold anchors first, shuffle the rest deterministically
        gold_items = [x for x in items if str(x[0].get("id", "")) in gold_ids]
        other_items = [x for x in items if str(x[0].get("id", "")) not in gold_ids]
        rng.shuffle(other_items)
        chosen = (gold_items + other_items)[:cap]

        for raw, lbl, dedup_key in chosen:
            alert_compact = normalize_agent_host(compact_alert(raw))
            alert_sanitized = sanitizer.sanitize_obj(alert_compact)
            label_sanitized = sanitizer.sanitize_obj(lbl)

            vres = validate_triage_dict(label_sanitized)
            if not vres.valid:
                raise RuntimeError(f"Schema validation failed for alert {raw.get('id')}: {vres.errors}")

            rec_id = hashlib.sha256(f"{san_cfg.salt}:{raw.get('id')}".encode("utf-8")).hexdigest()[:12]
            record = {
                "record_id": f"ALRT-{rec_id}",
                "provenance": "organic_homelab",
                "gold_anchor": str(raw.get("id", "")) in gold_ids,
                "rule_id": alert_sanitized["rule"]["id"],
                "rule_level": alert_sanitized["rule"]["level"],
                "alert": alert_sanitized,
                "alert_text": build_alert_text(alert_sanitized),
                "alert_text_no_rule_meta": build_text_only_no_rule_meta(alert_sanitized),
                "label": label_sanitized,
            }

            # Privacy audit every single record before accepting it
            leaks = scan_for_leaks(json.dumps(record), forbidden_terms=forbidden_terms)
            if leaks:
                raise RuntimeError(f"Privacy leak detected in {record['record_id']}: {leaks}")

            selected_records.append(record)

    # Deduplicate exact alert_text across final records (safety check)
    seen_texts: set[str] = set()
    deduped_records: list[dict[str, Any]] = []
    for rec in selected_records:
        # Exclude timestamp when checking text uniqueness
        norm = rec["alert_text"]
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        deduped_records.append(rec)

    train_records, test_records = stratified_locked_split(
        deduped_records, test_size=args.test_size, seed=args.seed
    )

    # Verify zero ID overlap and zero exact text overlap between train and test
    train_ids = {r["record_id"] for r in train_records}
    test_ids = {r["record_id"] for r in test_records}
    assert train_ids.isdisjoint(test_ids), "Train/test record_id overlap!"
    train_texts = {r["alert_text"] for r in train_records}
    test_texts = {r["alert_text"] for r in test_records}
    assert train_texts.isdisjoint(test_texts), "Train/test exact alert_text overlap!"

    args.out_private_dir.mkdir(parents=True, exist_ok=True)
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_public_sample.parent.mkdir(parents=True, exist_ok=True)

    full_path = args.out_private_dir / "dataset_full_sanitized.jsonl"
    train_path = args.out_private_dir / "train.jsonl"
    test_path = args.out_private_dir / "test_locked.jsonl"

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=True) + "\n")

    write_jsonl(full_path, deduped_records)
    write_jsonl(train_path, train_records)
    write_jsonl(test_path, test_records)

    # Public sample: 12 records strictly from TRAIN (never expose locked test examples)
    sample_rows: list[dict[str, Any]] = []
    seen_combos: set[tuple[str, str]] = set()
    for r in train_records:
        combo = (r["label"]["category"], r["label"]["verdict"])
        if combo not in seen_combos and len(sample_rows) < 12:
            seen_combos.add(combo)
            sample_rows.append(r)
    write_jsonl(args.out_public_sample, sample_rows)

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "verdict": dict(sorted(Counter(r["label"]["verdict"] for r in rows).items())),
            "severity": dict(sorted(Counter(r["label"]["severity"] for r in rows).items())),
            "category": dict(sorted(Counter(r["label"]["category"] for r in rows).items())),
            "rule_level": dict(sorted(Counter(str(r["rule_level"]) for r in rows).items())),
            "gold_anchors": sum(1 for r in rows if r["gold_anchor"]),
        }

    manifest = {
        "schema_version": "1.0",
        "seed": args.seed,
        "provenance": "organic_homelab (Wazuh 4.14.7 Linux telemetry export, 10,000 raw alerts)",
        "total_records": len(deduped_records),
        "train_count": len(train_records),
        "test_locked_count": len(test_records),
        "labels": {
            "verdict": list(VERDICT_LABELS),
            "severity": list(SEVERITY_LABELS),
            "category": list(CATEGORY_LABELS),
        },
        "full_distribution": summarize(deduped_records),
        "train_distribution": summarize(train_records),
        "test_locked_distribution": summarize(test_records),
        "hashes": {
            "train_jsonl_sha256": sha256_file(train_path),
            "test_locked_jsonl_sha256": sha256_file(test_path),
            "train_ids_sha256": hashlib.sha256(",".join(sorted(train_ids)).encode()).hexdigest(),
            "test_ids_sha256": hashlib.sha256(",".join(sorted(test_ids)).encode()).hexdigest(),
        },
        "privacy_audit": {
            "leaks_found": 0,
            "public_sample_source": "train_only",
            "public_sample_count": len(sample_rows),
        },
    }
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    manifest_leaks = scan_for_leaks(manifest_text, forbidden_terms=forbidden_terms)
    if manifest_leaks:
        raise RuntimeError(f"Privacy leak in manifest: {manifest_leaks}")
    args.out_manifest.write_text(manifest_text, encoding="utf-8")

    # Final full-file leak audit on public sample
    sample_leaks = scan_for_leaks(
        args.out_public_sample.read_text(encoding="utf-8"),
        forbidden_terms=forbidden_terms,
    )
    if sample_leaks:
        raise RuntimeError(f"Privacy leak in public sample: {sample_leaks}")

    print(f"Built {len(deduped_records)} sanitized records: {len(train_records)} train / {len(test_records)} locked test")
    print("Verdict (train):", manifest["train_distribution"]["verdict"])
    print("Verdict (test): ", manifest["test_locked_distribution"]["verdict"])
    print("Severity (train):", manifest["train_distribution"]["severity"])
    print("Severity (test): ", manifest["test_locked_distribution"]["severity"])
    print("Category (train):", manifest["train_distribution"]["category"])
    print("Category (test): ", manifest["test_locked_distribution"]["category"])
    print("Privacy audit: 0 leaks across all files.")


if __name__ == "__main__":
    main()

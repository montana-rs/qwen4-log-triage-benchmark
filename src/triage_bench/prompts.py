"""Shared SOC triage prompt templates for Arm B (prompted) and Arm C (fine-tuned)."""

from __future__ import annotations

import json
from typing import Any

from triage_bench.schema import CATEGORY_LABELS, SEVERITY_LABELS, VERDICT_LABELS

SYSTEM_PROMPT = (
    "You are a SOC security analyst triaging a single sanitized Wazuh SIEM alert.\n"
    "Classify the alert strictly from the alert content provided and respond with ONLY a single valid JSON object "
    "(no markdown fences, no commentary outside JSON) containing exactly these 5 keys:\n"
    f"- verdict: one of {list(VERDICT_LABELS)}\n"
    f"- severity: one of {list(SEVERITY_LABELS)}\n"
    f"- category: one of {list(CATEGORY_LABELS)}\n"
    "- recommended_action: concise, concrete analyst next step (1-2 sentences)\n"
    "- rationale: brief justification referencing specific alert evidence (1-2 sentences)\n\n"
    "Verdict guidelines:\n"
    "- false_positive: known noisy/misconfigured rule firing on expected volatile artifacts (e.g., DNS SQLite WAL/DB files in FIM, /dev/.lxc container proc mounts in rootcheck) that should be tuned/excluded.\n"
    "- benign_informational: routine expected system, maintenance, compliance-pass, CVE-solved, read-only admin sudo, or normal login activity requiring no incident response.\n"
    "- true_positive: genuine security finding, hardening failure, unauthorized/invalid authentication probe, credential file access, unexpected service failure, or security-sensitive file/system change requiring analyst verification or remediation.\n\n"
    "Severity guidelines:\n"
    "- info: false_positive or benign_informational events.\n"
    "- low: minor hardening gaps (partition mount options, banners), non-critical service exits, or low-risk system changes needing verification.\n"
    "- medium: SSH/PAM invalid-user or auth failures, high-impact CIS hardening failures (SSH/PAM/shadow/firewall/audit/AppArmor), new local users, or sensitive /etc or SIEM config changes.\n"
    "- high: repeated SSH/PAM password failures (level-10 brute force), root SSH login failures, or privileged access to credential/password files."
)


def format_user_prompt(alert_text: str) -> str:
    return f"Triage this Wazuh SIEM alert and return ONLY the JSON object:\n\n{alert_text}"


def select_fewshot_exemplars(train_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically pick 6 diverse exemplars strictly from train.jsonl.

    Covers all 6 categories, all 3 verdicts, and all 4 severities without ever
    touching the locked test split.
    """
    desired_profiles = [
        ("false_positive", "info", "file_integrity"),
        ("false_positive", "info", "host_anomaly"),
        ("benign_informational", "info", "package_and_service"),
        ("true_positive", "low", "compliance_and_vuln"),
        ("true_positive", "medium", "authentication"),
        ("true_positive", "high", "privilege_escalation"),
    ]
    chosen: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for verdict, severity, category in desired_profiles:
        for row in train_rows:
            lbl = row["label"]
            if (
                row["record_id"] not in used_ids
                and lbl["verdict"] == verdict
                and lbl["severity"] == severity
                and lbl["category"] == category
            ):
                chosen.append(row)
                used_ids.add(row["record_id"])
                break
    return chosen


def build_chat_messages(
    alert_text: str,
    fewshot_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot_rows or []:
        messages.append({"role": "user", "content": format_user_prompt(ex["alert_text"])})
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(ex["label"], ensure_ascii=True),
            }
        )
    messages.append({"role": "user", "content": format_user_prompt(alert_text)})
    return messages

"""Canonical data and triage output schemas for all benchmark arms.

All arms (Classical ML, Prompted Qwen4, Fine-Tuned Qwen4) are evaluated against
the exact same label taxonomy and locked test split.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

VERDICT_LABELS: tuple[str, ...] = (
    "true_positive",
    "false_positive",
    "benign_informational",
)

SEVERITY_LABELS: tuple[str, ...] = (
    "info",
    "low",
    "medium",
    "high",
)

CATEGORY_LABELS: tuple[str, ...] = (
    "authentication",
    "privilege_escalation",
    "file_integrity",
    "compliance_and_vuln",
    "host_anomaly",
    "package_and_service",
)

PROVENANCE_LABELS: tuple[str, ...] = (
    "organic_homelab",
    "controlled_lab_trigger",
)

VerdictType = Literal["true_positive", "false_positive", "benign_informational"]
SeverityType = Literal["info", "low", "medium", "high"]
CategoryType = Literal[
    "authentication",
    "privilege_escalation",
    "file_integrity",
    "compliance_and_vuln",
    "host_anomaly",
    "package_and_service",
]
ProvenanceType = Literal["organic_homelab", "controlled_lab_trigger"]


TRIAGE_OUTPUT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "verdict",
        "severity",
        "category",
        "recommended_action",
        "rationale",
    ],
    "properties": {
        "verdict": {
            "type": "string",
            "enum": list(VERDICT_LABELS),
        },
        "severity": {
            "type": "string",
            "enum": list(SEVERITY_LABELS),
        },
        "category": {
            "type": "string",
            "enum": list(CATEGORY_LABELS),
        },
        "recommended_action": {
            "type": "string",
            "minLength": 5,
            "maxLength": 400,
        },
        "rationale": {
            "type": "string",
            "minLength": 10,
            "maxLength": 600,
        },
    },
}


@dataclass(frozen=True)
class TriageOutput:
    verdict: str
    severity: str
    category: str
    recommended_action: str
    rationale: str

    def to_dict(self) -> dict[str, str]:
        return {
            "verdict": self.verdict,
            "severity": self.severity,
            "category": self.category,
            "recommended_action": self.recommended_action,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    parsed: TriageOutput | None = None
    errors: list[str] = field(default_factory=list)


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a JSON object from model output without mutating label values.

    Accepts raw JSON or a single fenced ```json ... ``` block.
    Returns (parsed_dict, error_message).
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "empty_response"

    text = raw_text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, None
        return None, f"expected_json_object_got_{type(obj).__name__}"
    except json.JSONDecodeError:
        pass

    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError as exc:
            return None, f"json_decode_error: {exc.msg}"

    return None, "no_json_object_found"


def validate_triage_dict(obj: dict[str, Any]) -> ValidationResult:
    """Strictly validate a triage dict against TRIAGE_OUTPUT_JSON_SCHEMA."""
    errors: list[str] = []
    required = set(TRIAGE_OUTPUT_JSON_SCHEMA["required"])
    keys = set(obj.keys())

    missing = sorted(required - keys)
    extra = sorted(keys - required)
    if missing:
        errors.append(f"missing_fields:{','.join(missing)}")
    if extra:
        errors.append(f"extra_fields:{','.join(extra)}")

    verdict = obj.get("verdict")
    if not isinstance(verdict, str) or verdict not in VERDICT_LABELS:
        errors.append(f"invalid_verdict:{verdict!r}")

    severity = obj.get("severity")
    if not isinstance(severity, str) or severity not in SEVERITY_LABELS:
        errors.append(f"invalid_severity:{severity!r}")

    category = obj.get("category")
    if not isinstance(category, str) or category not in CATEGORY_LABELS:
        errors.append(f"invalid_category:{category!r}")

    action = obj.get("recommended_action")
    if not isinstance(action, str) or not (5 <= len(action.strip()) <= 400):
        errors.append("invalid_recommended_action")

    rationale = obj.get("rationale")
    if not isinstance(rationale, str) or not (10 <= len(rationale.strip()) <= 600):
        errors.append("invalid_rationale")

    if errors:
        return ValidationResult(valid=False, parsed=None, errors=errors)

    return ValidationResult(
        valid=True,
        parsed=TriageOutput(
            verdict=verdict,
            severity=severity,
            category=category,
            recommended_action=action.strip(),
            rationale=rationale.strip(),
        ),
        errors=[],
    )


def validate_triage_text(raw_text: str) -> ValidationResult:
    """Parse and strictly validate raw LLM text output."""
    obj, err = extract_json_object(raw_text)
    if err is not None or obj is None:
        return ValidationResult(valid=False, parsed=None, errors=[err or "parse_failed"])
    return validate_triage_dict(obj)

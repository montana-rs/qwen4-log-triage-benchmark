#!/usr/bin/env python3
"""Unified scorer, error analyzer, and chart generator across Arms A, B, and C.

Scores every arm identically from saved prediction JSONL files on the locked
80-alert test split:
  - Macro-F1, Weighted-F1, per-class precision/recall for verdict, severity, category
  - False-positive rate (FPR) on non-true-positive alerts predicted as true_positive
  - JSON schema adherence rate
  - Median & p95 latency, throughput (alerts/min), peak VRAM, peak RAM, disk reads
  - Qualitative error analysis: anonymized disagreements between Classical ML and Qwen4
  - Clean matplotlib charts saved under charts/
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage_bench.schema import CATEGORY_LABELS, SEVERITY_LABELS, VERDICT_LABELS

TARGETS: dict[str, tuple[str, ...]] = {
    "verdict": VERDICT_LABELS,
    "severity": SEVERITY_LABELS,
    "category": CATEGORY_LABELS,
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def compute_fpr(y_true: list[str], y_pred: list[str]) -> float:
    """FPR = FP / (FP + TN) where positive class is 'true_positive'."""
    neg_total = 0
    false_pos = 0
    for yt, yp in zip(y_true, y_pred):
        if yt != "true_positive":
            neg_total += 1
            if yp == "true_positive":
                false_pos += 1
    return round(false_pos / neg_total, 4) if neg_total > 0 else 0.0


def score_predictions(
    preds: list[dict[str, Any]],
    expected_ids: list[str],
) -> dict[str, Any]:
    by_id = {p["record_id"]: p for p in preds}
    missing = [rid for rid in expected_ids if rid not in by_id]
    if missing:
        raise ValueError(f"Missing {len(missing)} test IDs in predictions (e.g. {missing[:3]})")

    ordered = [by_id[rid] for rid in expected_ids]
    n = len(ordered)
    schema_valid = sum(1 for r in ordered if r.get("schema_valid"))
    schema_rate = round(schema_valid / n, 4) if n else 0.0

    latencies = np.array([float(r.get("latency_ms", 0.0)) for r in ordered], dtype=float)
    total_s = float(np.sum(latencies) / 1000.0)
    alerts_per_min = round(n / (total_s / 60.0), 2) if total_s > 0 else 0.0

    metrics_by_target: dict[str, Any] = {}
    for target, labels in TARGETS.items():
        y_true = [str(r["ground_truth"][target]) for r in ordered]
        # Invalid schema responses map to explicit sentinel so they count as errors (never dropped!)
        y_pred = [
            str(r["prediction"][target])
            if (r.get("schema_valid") and r.get("prediction", {}).get(target) in labels)
            else "__INVALID__"
            for r in ordered
        ]
        macro_f1 = float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, labels=list(labels), average="weighted", zero_division=0))
        acc = float(sum(1 for a, b in zip(y_true, y_pred) if a == b) / n)
        report = classification_report(
            y_true,
            y_pred,
            labels=list(labels),
            output_dict=True,
            zero_division=0,
        )
        per_class = {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
        }
        cm = confusion_matrix(y_true, y_pred, labels=list(labels)).tolist()
        metrics_by_target[target] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "per_class": per_class,
            "confusion_matrix_labels": list(labels),
            "confusion_matrix": cm,
        }

    y_true_v = [str(r["ground_truth"]["verdict"]) for r in ordered]
    y_pred_v = [
        str(r["prediction"]["verdict"]) if r.get("schema_valid") else "__INVALID__"
        for r in ordered
    ]
    fpr = compute_fpr(y_true_v, y_pred_v)

    # Strict exact-match across all 3 structured classification fields simultaneously
    joint_exact = sum(
        1
        for r in ordered
        if r.get("schema_valid")
        and all(r["prediction"].get(t) == r["ground_truth"][t] for t in TARGETS)
    )

    return {
        "n_alerts": n,
        "schema_adherence_rate": schema_rate,
        "schema_valid_count": schema_valid,
        "joint_3field_exact_match": round(joint_exact / n, 4) if n else 0.0,
        "false_positive_rate": fpr,
        "latency_median_ms": round(float(np.median(latencies)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "alerts_per_min": alerts_per_min,
        "targets": metrics_by_target,
    }


def extract_hardware_meta(results_dir: Path, arm_key: str) -> dict[str, Any]:
    """Pull measured VRAM/RAM/disk/train_time metadata from per-arm summary JSONs."""
    # Classical runs live inside arm_a_classical_summary.json
    arm_a_path = results_dir / "arm_a_classical_summary.json"
    if arm_a_path.exists():
        for entry in json.loads(arm_a_path.read_text(encoding="utf-8")):
            if entry.get("arm") == arm_key:
                return {
                    "host": entry.get("host"),
                    "train_wall_s": entry.get("train_wall_s"),
                    "peak_vram_mb": entry.get("peak_vram_mb", 0.0),
                    "peak_ram_mb": entry.get("peak_rss_mb", 0.0),
                    "peak_swap_mb": 0.0,
                    "disk_read_mb": 0.0,
                }

    # LLM runs live in summary_<arm_key>.json
    sum_path = results_dir / f"summary_{arm_key}.json"
    if sum_path.exists():
        entry = json.loads(sum_path.read_text(encoding="utf-8"))
        tel = entry.get("telemetry", {})
        return {
            "host": entry.get("host"),
            "train_wall_s": entry.get("train_wall_s"),
            "peak_vram_mb": tel.get("peak_vram_total_mb", 0.0),
            "peak_vram_per_gpu_mb": tel.get("peak_vram_per_gpu_mb", []),
            "peak_ram_mb": tel.get("peak_sys_ram_used_mb", 0.0),
            "peak_proc_rss_mb": tel.get("peak_proc_rss_mb", 0.0),
            "peak_swap_mb": tel.get("peak_swap_used_mb", 0.0),
            "disk_read_mb": tel.get("disk_read_mb_total", 0.0),
            "mean_gen_tok_s": entry.get("mean_gen_tok_s"),
            "training_telemetry": entry.get("training_telemetry"),
        }
    return {}


def build_error_analysis(
    test_by_id: dict[str, dict[str, Any]],
    preds_by_arm: dict[str, dict[str, dict[str, Any]]],
    classical_key: str,
    llm_key: str,
) -> dict[str, Any]:
    """Compare Classical ML vs LLM arm on the locked test set for qualitative error analysis."""
    if classical_key not in preds_by_arm or llm_key not in preds_by_arm:
        return {}

    cls_map = preds_by_arm[classical_key]
    llm_map = preds_by_arm[llm_key]

    llm_wins: list[dict[str, Any]] = []
    classical_wins: list[dict[str, Any]] = []
    both_wrong: list[dict[str, Any]] = []

    for rid, row in test_by_id.items():
        gt = row["label"]
        cp = cls_map[rid]["prediction"]
        lp = llm_map[rid]["prediction"]
        l_valid = bool(llm_map[rid].get("schema_valid"))

        c_ok = (cp.get("verdict") == gt["verdict"]) and (cp.get("severity") == gt["severity"])
        l_ok = l_valid and (lp.get("verdict") == gt["verdict"]) and (lp.get("severity") == gt["severity"])

        item = {
            "record_id": rid,
            "rule_id": row["rule_id"],
            "rule_level": row["rule_level"],
            "alert_text_preview": row["alert_text"][:280],
            "ground_truth": {k: gt[k] for k in ("verdict", "severity", "category")},
            "classical_pred": {k: cp.get(k) for k in ("verdict", "severity", "category")},
            "llm_pred": {
                "verdict": lp.get("verdict"),
                "severity": lp.get("severity"),
                "category": lp.get("category"),
                "recommended_action": lp.get("recommended_action"),
                "rationale": lp.get("rationale"),
            },
            "llm_schema_valid": l_valid,
        }
        if l_ok and not c_ok:
            llm_wins.append(item)
        elif c_ok and not l_ok:
            classical_wins.append(item)
        elif (not c_ok) and (not l_ok):
            both_wrong.append(item)

    return {
        "classical_arm": classical_key,
        "llm_arm": llm_key,
        "counts": {
            "llm_wins_verdict_and_severity": len(llm_wins),
            "classical_wins_verdict_and_severity": len(classical_wins),
            "both_wrong": len(both_wrong),
        },
        "llm_wins": llm_wins,
        "classical_wins": classical_wins,
        "both_wrong": both_wrong,
    }


def make_charts(scored_arms: list[dict[str, Any]], charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    if not scored_arms:
        return

    # 1. Grouped bar chart: Macro-F1 across verdict, severity, category
    labels = [a["display_name"] for a in scored_arms]
    v_f1 = [a["metrics"]["targets"]["verdict"]["macro_f1"] for a in scored_arms]
    s_f1 = [a["metrics"]["targets"]["severity"]["macro_f1"] for a in scored_arms]
    c_f1 = [a["metrics"]["targets"]["category"]["macro_f1"] for a in scored_arms]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.35), 5.2))
    ax.bar(x - w, v_f1, width=w, label="Verdict Macro-F1", color="#2563eb")
    ax.bar(x, s_f1, width=w, label="Severity Macro-F1", color="#d97706")
    ax.bar(x + w, c_f1, width=w, label="Category Macro-F1", color="#059669")
    ax.set_ylabel("Macro-F1 (Locked 80-Alert Test Set)")
    ax.set_title("Security Alert Triage Accuracy by Arm")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)
    fig.tight_layout()
    fig.savefig(charts_dir / "macro_f1_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Pareto plot: Severity Macro-F1 vs Median Latency (log scale)
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    custom_offsets = {
        "classical_tfidf_linearsvc_full": (10, 8),
        "classical_tfidf_linearsvc_no_rule_meta": (10, -18),
        "classical_tfidf_logreg_full": (10, 6),
        "classical_tfidf_logreg_no_rule_meta": (10, -22),
        "classical_tfidf_rf_full": (10, 6),
        "classical_tfidf_rf_no_rule_meta": (10, -22),
        "qwen4_fewshot_nothink": (-95, 10),
        "qwen4_zeroshot_nothink": (-10, 14),
        "qwen4_qlora_nothink": (-95, -24),
    }
    for arm in scored_arms:
        lat = max(0.5, arm["metrics"]["latency_median_ms"])
        sf1 = arm["metrics"]["targets"]["severity"]["macro_f1"]
        vf1 = arm["metrics"]["targets"]["verdict"]["macro_f1"]
        is_llm = not arm["arm"].startswith("classical_")
        color = "#dc2626" if "qlora" in arm["arm"] else ("#7c3aed" if is_llm else "#2563eb")
        marker = "D" if "qlora" in arm["arm"] else ("s" if is_llm else "o")
        ax.scatter(lat, sf1, s=110, color=color, marker=marker, zorder=4)
        dx, dy = custom_offsets.get(arm["arm"], (8, 6))
        ax.annotate(
            f"{arm['display_name']}\n(V:{vf1:.2f} S:{sf1:.2f})",
            (lat, sf1),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
        )
    ax.set_xscale("log")
    ax.set_xlim(0.7, 5500)
    ax.set_xlabel("Median Inference Latency per Alert (ms, log scale)")
    ax.set_ylabel("Severity Macro-F1 (Locked Test Set)")
    ax.set_title("Accuracy vs. Latency Tradeoff (Consumer Hardware)")
    ax.set_ylim(0.58, 0.96)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(charts_dir / "accuracy_vs_latency_pareto.png", dpi=160)
    plt.close(fig)

    # 3. Per-class Severity F1 comparison across headline arms
    headline_keys = [
        "classical_tfidf_linearsvc_full",
        "qwen4_zeroshot_nothink",
        "qwen4_fewshot_nothink",
        "qwen4_qlora_nothink",
    ]
    headline = [a for a in scored_arms if a["arm"] in headline_keys]
    headline.sort(key=lambda a: headline_keys.index(a["arm"]))
    if len(headline) >= 2:
        sev_classes = list(SEVERITY_LABELS)
        x2 = np.arange(len(sev_classes))
        w2 = 0.8 / len(headline)
        colors = ["#2563eb", "#64748b", "#7c3aed", "#dc2626"]
        fig, ax = plt.subplots(figsize=(8.6, 4.8))
        for idx, arm in enumerate(headline):
            vals = [
                arm["metrics"]["targets"]["severity"]["per_class"][c]["f1"]
                for c in sev_classes
            ]
            offset = (idx - (len(headline) - 1) / 2.0) * w2
            bars = ax.bar(
                x2 + offset,
                vals,
                width=w2,
                label=arm["display_name"],
                color=colors[idx % len(colors)],
            )
            ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)
        ax.set_xticks(x2)
        ax.set_xticklabels([f"{c}\n(n={headline[0]['metrics']['targets']['severity']['per_class'][c]['support']})" for c in sev_classes])
        ax.set_ylabel("F1 Score (Locked Test Set)")
        ax.set_title("Per-Class Severity F1: Where Classical ML vs. Qwen4 Wins")
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(charts_dir / "severity_per_class_f1.png", dpi=160)
        plt.close(fig)


def pretty_name(arm_key: str) -> str:
    mapping = {
        "classical_tfidf_linearsvc_full": "LinearSVC (Full)",
        "classical_tfidf_logreg_full": "LogReg (Full)",
        "classical_tfidf_rf_full": "RandomForest (Full)",
        "classical_tfidf_linearsvc_no_rule_meta": "LinearSVC (No Meta)",
        "classical_tfidf_logreg_no_rule_meta": "LogReg (No Meta)",
        "classical_tfidf_rf_no_rule_meta": "RF (No Meta)",
        "qwen4_zeroshot_nothink": "Qwen4 0-shot",
        "qwen4_zeroshot_think": "Qwen4 0-shot (Think)",
        "qwen4_fewshot_nothink": "Qwen4 6-shot",
        "qwen4_fewshot_think": "Qwen4 6-shot (Think)",
        "qwen4_qlora_nothink": "Qwen4 QLoRA",
        "qwen4_qlora_think": "Qwen4 QLoRA (Think)",
    }
    return mapping.get(arm_key, arm_key)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score all arms on the locked test set.")
    ap.add_argument("--test", type=Path, default=ROOT / "data/private/test_locked.jsonl")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--charts-dir", type=Path, default=ROOT / "charts")
    args = ap.parse_args()

    test_rows = load_jsonl(args.test)
    expected_ids = [r["record_id"] for r in test_rows]
    test_by_id = {r["record_id"]: r for r in test_rows}

    pred_files = sorted(args.results_dir.glob("preds_*.jsonl"))
    scored_arms: list[dict[str, Any]] = []
    preds_by_arm: dict[str, dict[str, dict[str, Any]]] = {}

    for pf in pred_files:
        arm_key = pf.stem.removeprefix("preds_")
        preds = load_jsonl(pf)
        if len(preds) != len(expected_ids):
            print(f"Skipping partial file {pf.name} ({len(preds)}/{len(expected_ids)})")
            continue
        metrics = score_predictions(preds, expected_ids)
        hw = extract_hardware_meta(args.results_dir, arm_key)
        scored_arms.append(
            {
                "arm": arm_key,
                "display_name": pretty_name(arm_key),
                "metrics": metrics,
                "hardware": hw,
            }
        )
        preds_by_arm[arm_key] = {p["record_id"]: p for p in preds}

    # Build qualitative error analysis comparing best classical vs each LLM arm
    best_cls = "classical_tfidf_linearsvc_full"
    error_analyses: dict[str, Any] = {}
    for arm in scored_arms:
        ak = arm["arm"]
        if not ak.startswith("classical_"):
            error_analyses[ak] = build_error_analysis(test_by_id, preds_by_arm, best_cls, ak)

    report = {
        "n_test_alerts": len(expected_ids),
        "arms": scored_arms,
        "error_analysis": error_analyses,
    }
    out_json = args.results_dir / "benchmark_scorecard.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Also write a clean Markdown summary table
    lines = [
        "| Arm | Verdict F1 | Severity F1 | Category F1 | Joint 3-Field | FPR | Schema % | Med ms | p95 ms | Alerts/min | Peak VRAM (MB) | Peak RAM (MB) | Disk Read (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in scored_arms:
        m = a["metrics"]
        t = m["targets"]
        h = a["hardware"]
        lines.append(
            f"| {a['display_name']} "
            f"| {t['verdict']['macro_f1']:.4f} "
            f"| {t['severity']['macro_f1']:.4f} "
            f"| {t['category']['macro_f1']:.4f} "
            f"| {m['joint_3field_exact_match']:.4f} "
            f"| {m['false_positive_rate']:.4f} "
            f"| {m['schema_adherence_rate']*100:.1f}% "
            f"| {m['latency_median_ms']:.1f} "
            f"| {m['latency_p95_ms']:.1f} "
            f"| {m['alerts_per_min']:.1f} "
            f"| {h.get('peak_vram_mb', 0.0):.0f} "
            f"| {h.get('peak_ram_mb', 0.0):.0f} "
            f"| {h.get('disk_read_mb', 0.0):.1f} |"
        )
    table_md = "\n".join(lines) + "\n"
    (args.results_dir / "benchmark_table.md").write_text(table_md, encoding="utf-8")
    make_charts(scored_arms, args.charts_dir)

    print(table_md)
    print(f"Saved scorecard -> {out_json}")
    print(f"Saved charts    -> {args.charts_dir}")


if __name__ == "__main__":
    main()

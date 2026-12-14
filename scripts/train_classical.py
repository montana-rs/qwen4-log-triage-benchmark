#!/usr/bin/env python3
"""Arm A: Classical ML baselines (TF-IDF + LogisticRegression / LinearSVC / RandomForest).

Runs stratified 5-fold CV strictly on train.jsonl for model/hyperparameter
selection, then evaluates once on test_locked.jsonl with per-alert latency and
memory telemetry. Includes an explicit feature ablation:
  - full: complete sanitized alert text (including Wazuh rule_id, rule_level, groups)
  - no_rule_meta: omits rule_id, rule_level, and groups to test raw-log generalization
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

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


def build_candidates() -> dict[str, list[tuple[str, Pipeline]]]:
    def vec() -> TfidfVectorizer:
        return TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            max_features=12000,
            token_pattern=r"(?u)\b[\w./:-]+\b",
        )

    return {
        "tfidf_logreg": [
            (
                f"C={c}",
                Pipeline(
                    [
                        ("tfidf", vec()),
                        (
                            "clf",
                            LogisticRegression(
                                C=c,
                                class_weight="balanced",
                                max_iter=2000,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
            )
            for c in (0.5, 2.0, 5.0)
        ],
        "tfidf_linearsvc": [
            (
                f"C={c}",
                Pipeline(
                    [
                        ("tfidf", vec()),
                        (
                            "clf",
                            LinearSVC(
                                C=c,
                                class_weight="balanced",
                                max_iter=5000,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
            )
            for c in (0.25, 1.0, 3.0)
        ],
        "tfidf_rf": [
            (
                f"depth={d}",
                Pipeline(
                    [
                        ("tfidf", vec()),
                        (
                            "clf",
                            RandomForestClassifier(
                                n_estimators=300,
                                max_depth=d,
                                class_weight="balanced",
                                random_state=42,
                                n_jobs=-1,
                            ),
                        ),
                    ]
                ),
            )
            for d in (None, 24)
        ],
    }


def run_family(
    family_name: str,
    view_name: str,
    text_field: str,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    x_train = [r[text_field] for r in train_rows]
    x_test = [r[text_field] for r in test_rows]

    candidates = build_candidates()[family_name]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fitted_models: dict[str, Pipeline] = {}
    cv_summary: dict[str, Any] = {}
    t_train_start = time.perf_counter()

    for target_name in TARGETS:
        y_train = [r["label"][target_name] for r in train_rows]
        best_score = -1.0
        best_cfg = ""
        best_pipe: Pipeline | None = None
        grid_results: dict[str, float] = {}

        for cfg_label, pipe in candidates:
            scores = cross_val_score(
                pipe,
                x_train,
                y_train,
                cv=skf,
                scoring="f1_macro",
                n_jobs=1,
            )
            mean_f1 = float(np.mean(scores))
            grid_results[cfg_label] = round(mean_f1, 4)
            if mean_f1 > best_score:
                best_score = mean_f1
                best_cfg = cfg_label
                best_pipe = pipe

        assert best_pipe is not None
        fitted = clone(best_pipe)
        fitted.fit(x_train, y_train)
        fitted_models[target_name] = fitted
        cv_summary[target_name] = {
            "best_config": best_cfg,
            "cv_macro_f1": round(best_score, 4),
            "grid": grid_results,
        }

    train_wall_s = time.perf_counter() - t_train_start

    # Single-alert inference loop (fair 1-by-1 latency comparison against LLM inference)
    per_alert_latencies_ms: list[float] = []
    pred_records: list[dict[str, Any]] = []

    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    peak_rss_mb = rss_before_mb

    for row, x_single in zip(test_rows, x_test):
        t0 = time.perf_counter()
        pred_verdict = str(fitted_models["verdict"].predict([x_single])[0])
        pred_severity = str(fitted_models["severity"].predict([x_single])[0])
        pred_category = str(fitted_models["category"].predict([x_single])[0])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        per_alert_latencies_ms.append(dt_ms)

        rss_now_mb = proc.memory_info().rss / (1024 * 1024)
        if rss_now_mb > peak_rss_mb:
            peak_rss_mb = rss_now_mb

        pred_records.append(
            {
                "record_id": row["record_id"],
                "arm": f"classical_{family_name}_{view_name}",
                "schema_valid": True,
                "schema_errors": [],
                "prediction": {
                    "verdict": pred_verdict,
                    "severity": pred_severity,
                    "category": pred_category,
                    "recommended_action": None,
                    "rationale": None,
                },
                "ground_truth": row["label"],
                "latency_ms": round(dt_ms, 4),
            }
        )

    ru_maxrss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    lat_arr = np.array(per_alert_latencies_ms, dtype=float)
    median_ms = float(np.median(lat_arr))
    p95_ms = float(np.percentile(lat_arr, 95))
    total_infer_s = float(np.sum(lat_arr) / 1000.0)
    alerts_per_min = float(len(test_rows) / (total_infer_s / 60.0)) if total_infer_s > 0 else 0.0

    pred_path = out_dir / f"preds_classical_{family_name}_{view_name}.jsonl"
    with open(pred_path, "w", encoding="utf-8") as fh:
        for pr in pred_records:
            fh.write(json.dumps(pr, ensure_ascii=True) + "\n")

    test_f1 = {}
    for target_name in TARGETS:
        y_true = [r["label"][target_name] for r in test_rows]
        y_pred = [p["prediction"][target_name] for p in pred_records]
        test_f1[target_name] = {
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        }

    return {
        "arm": f"classical_{family_name}_{view_name}",
        "family": family_name,
        "feature_view": view_name,
        "host": "workstation-2x3060",
        "train_wall_s": round(train_wall_s, 4),
        "cv": cv_summary,
        "test_f1": test_f1,
        "latency_median_ms": round(median_ms, 4),
        "latency_p95_ms": round(p95_ms, 4),
        "alerts_per_min": round(alerts_per_min, 1),
        "peak_rss_mb": round(max(peak_rss_mb, ru_maxrss_mb), 1),
        "peak_vram_mb": 0.0,
        "predictions_file": str(pred_path.relative_to(ROOT)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Arm A classical ML baselines.")
    ap.add_argument("--train", type=Path, default=ROOT / "data/private/train.jsonl")
    ap.add_argument("--test", type=Path, default=ROOT / "data/private/test_locked.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    train_rows = load_jsonl(args.train)
    test_rows = load_jsonl(args.test)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    views = [
        ("full", "alert_text"),
        ("no_rule_meta", "alert_text_no_rule_meta"),
    ]
    families = ["tfidf_logreg", "tfidf_linearsvc", "tfidf_rf"]

    all_runs: list[dict[str, Any]] = []
    for view_name, text_field in views:
        for fam in families:
            res = run_family(fam, view_name, text_field, train_rows, test_rows, args.out_dir)
            all_runs.append(res)
            tf = res["test_f1"]
            print(
                f"[{res['arm']:<36}] "
                f"verdict_F1={tf['verdict']['macro_f1']:.4f} "
                f"sev_F1={tf['severity']['macro_f1']:.4f} "
                f"cat_F1={tf['category']['macro_f1']:.4f} | "
                f"med={res['latency_median_ms']:.2f}ms p95={res['latency_p95_ms']:.2f}ms "
                f"({res['alerts_per_min']:.0f} alerts/min) RSS={res['peak_rss_mb']:.1f}MB"
            )

    summary_path = args.out_dir / "arm_a_classical_summary.json"
    summary_path.write_text(json.dumps(all_runs, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Arm A summary -> {summary_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Arm B: Evaluate prompted base Qwen4-35B-A3B via local llama-server HTTP API.

Supports both zero-shot and few-shot modes (few-shot exemplars drawn strictly
from train.jsonl). Logs per-alert latency, token throughput, schema adherence,
VRAM, system RAM, swap, and block-device disk read volume.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage_bench.prompts import build_chat_messages, select_fewshot_exemplars
from triage_bench.schema import validate_triage_text
from triage_bench.telemetry import HardwareMonitor


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def find_llama_server_pid() -> int | None:
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            if "llama-server" in name or "llama-server" in cmd:
                return int(proc.info["pid"])
        except Exception:
            continue
    return None


def query_llama_server(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    timeout_s: int,
) -> tuple[str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=timeout_s)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    data = resp.json()

    choice = data["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}

    meta = {
        "wall_ms": round(wall_ms, 2),
        "finish_reason": choice.get("finish_reason", "unknown"),
        "prompt_tokens": timings.get("prompt_n") or usage.get("prompt_tokens") or 0,
        "completion_tokens": timings.get("predicted_n") or usage.get("completion_tokens") or 0,
        "prompt_tok_s": round(float(timings["prompt_per_second"]), 2)
        if timings.get("prompt_per_second")
        else None,
        "gen_tok_s": round(float(timings["predicted_per_second"]), 2)
        if timings.get("predicted_per_second")
        else None,
        "reasoning_chars": len(reasoning),
    }
    return content, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate prompted Qwen4-35B-A3B on locked test set.")
    ap.add_argument("--mode", choices=["zeroshot", "fewshot"], required=True)
    ap.add_argument("--train", type=Path, default=ROOT / "data/private/train.jsonl")
    ap.add_argument("--test", type=Path, default=ROOT / "data/private/test_locked.jsonl")
    ap.add_argument("--url", default="http://127.0.0.1:11436/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--arm-name", default="")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--thinking", action="store_true", help="Enable model thinking trace.")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for smoke testing.")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    train_rows = load_jsonl(args.train)
    test_rows = load_jsonl(args.test)
    if args.limit > 0:
        test_rows = test_rows[: args.limit]

    fewshot_rows = select_fewshot_exemplars(train_rows) if args.mode == "fewshot" else []
    arm_name = args.arm_name or f"qwen4_{args.mode}" + ("_think" if args.thinking else "_nothink")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.out_dir / f"preds_{arm_name}.jsonl"
    summary_path = args.out_dir / f"summary_{arm_name}.json"

    # Quick server health check
    server_pid = find_llama_server_pid()
    print(
        f"[{arm_name}] rows={len(test_rows)} fewshot={len(fewshot_rows)} "
        f"thinking={args.thinking} max_tokens={args.max_tokens} temp={args.temperature} "
        f"llama_server_pid={server_pid}",
        flush=True,
    )

    pred_records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    gen_tok_s_list: list[float] = []
    prompt_tok_s_list: list[float] = []
    valid_count = 0

    with HardwareMonitor(interval_s=0.5, target_pid=server_pid) as mon:
        for idx, row in enumerate(test_rows, 1):
            messages = build_chat_messages(row["alert_text"], fewshot_rows=fewshot_rows)
            raw_content = ""
            meta: dict[str, Any] = {}
            api_error: str | None = None
            try:
                raw_content, meta = query_llama_server(
                    url=args.url,
                    model=args.model,
                    messages=messages,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    enable_thinking=args.thinking,
                    timeout_s=args.timeout,
                )
            except Exception as exc:
                api_error = f"api_error:{exc}"
                meta = {"wall_ms": 0.0, "finish_reason": "error"}

            vres = validate_triage_text(raw_content) if api_error is None else None
            schema_valid = bool(vres and vres.valid)
            if schema_valid:
                valid_count += 1
                pred_dict = vres.parsed.to_dict()  # type: ignore[union-attr]
                schema_errors: list[str] = []
            else:
                pred_dict = {
                    "verdict": None,
                    "severity": None,
                    "category": None,
                    "recommended_action": None,
                    "rationale": None,
                }
                schema_errors = [api_error] if api_error else (vres.errors if vres else ["unknown"])

            wall_ms = float(meta.get("wall_ms", 0.0))
            latencies_ms.append(wall_ms)
            if meta.get("gen_tok_s"):
                gen_tok_s_list.append(float(meta["gen_tok_s"]))
            if meta.get("prompt_tok_s"):
                prompt_tok_s_list.append(float(meta["prompt_tok_s"]))

            rec = {
                "record_id": row["record_id"],
                "arm": arm_name,
                "schema_valid": schema_valid,
                "schema_errors": schema_errors,
                "prediction": pred_dict,
                "ground_truth": row["label"],
                "latency_ms": wall_ms,
                "meta": meta,
                "raw_response": raw_content,
            }
            pred_records.append(rec)

            # Flush incrementally so long runs are crash-safe
            with open(pred_path, "w" if idx == 1 else "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")

            if idx % 10 == 0 or idx == len(test_rows):
                print(
                    f"  [{idx}/{len(test_rows)}] valid={valid_count}/{idx} "
                    f"last={wall_ms:.0f}ms tok_s={meta.get('gen_tok_s')} "
                    f"finish={meta.get('finish_reason')} think_ch={meta.get('reasoning_chars', 0)}",
                    flush=True,
                )

    assert mon.summary is not None
    lat_arr = np.array(latencies_ms, dtype=float)
    total_wall_s = float(np.sum(lat_arr) / 1000.0)
    summary = {
        "arm": arm_name,
        "mode": args.mode,
        "model": args.model,
        "thinking": args.thinking,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "host": "workstation-2x3060",
        "n_alerts": len(test_rows),
        "fewshot_exemplar_ids": [r["record_id"] for r in fewshot_rows],
        "schema_adherence_rate": round(valid_count / max(1, len(test_rows)), 4),
        "schema_valid_count": valid_count,
        "latency_median_ms": round(float(np.median(lat_arr)), 1),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 1),
        "total_infer_s": round(total_wall_s, 2),
        "alerts_per_min": round(len(test_rows) / (total_wall_s / 60.0), 2) if total_wall_s > 0 else 0.0,
        "mean_gen_tok_s": round(float(np.mean(gen_tok_s_list)), 2) if gen_tok_s_list else None,
        "mean_prompt_tok_s": round(float(np.mean(prompt_tok_s_list)), 2) if prompt_tok_s_list else None,
        "telemetry": mon.summary.to_dict(),
        "predictions_file": str(pred_path.resolve().relative_to(ROOT.resolve())),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {arm_name} summary -> {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

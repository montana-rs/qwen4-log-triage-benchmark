#!/usr/bin/env python3
"""Arm C: Local QLoRA fine-tuning of Qwen4-35B-A3B using Unsloth GGUF-packed offloading.

Engineering discipline:
  - Always run `--smoke-test` first (8 examples, 3 steps, full save + reload/export)
    before committing to a full training run.
  - Validation split is carved strictly from train.jsonl; test_locked.jsonl is
    never read during training.
  - Logs full hardware telemetry (peak VRAM, peak RAM, swap, disk read MB, wall time).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage_bench.prompts import build_chat_messages
from triage_bench.telemetry import HardwareMonitor


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def prepare_local_gguf_dir(
    shard1_src: Path,
    engram_src: Path,
    link_dir: Path,
) -> tuple[Path, str]:
    """Create non-destructive symlinks matching Unsloth's split GGUF naming convention."""
    link_dir.mkdir(parents=True, exist_ok=True)
    shard1_name = shard1_src.name
    if "-00001-of-00002.gguf" not in shard1_name:
        raise ValueError(f"Expected *-00001-of-00002.gguf, got {shard1_name}")
    shard2_name = shard1_name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")

    dst1 = link_dir / shard1_name
    dst2 = link_dir / shard2_name
    for dst, src in ((dst1, shard1_src), (dst2, engram_src)):
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src.resolve())

    return link_dir, shard1_name


def format_sft_rows(
    rows: list[dict[str, Any]],
    tokenizer: Any,
) -> list[dict[str, str]]:
    formatted: list[dict[str, str]] = []
    for row in rows:
        msgs = build_chat_messages(row["alert_text"], fewshot_rows=[])
        msgs.append(
            {
                "role": "assistant",
                "content": json.dumps(row["label"], ensure_ascii=True),
            }
        )
        try:
            text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
            )
        formatted.append({"text": text, "record_id": row["record_id"]})
    return formatted


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune Qwen4-35B-A3B with Unsloth GGUF QLoRA.")
    ap.add_argument("--train", type=Path, default=ROOT / "data/private/train.jsonl")
    ap.add_argument(
        "--shard1",
        type=Path,
        default=Path("/mnt/bighoss/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
    )
    ap.add_argument(
        "--engram",
        type=Path,
        default=Path("/mnt/bighoss/models/qwen4-35b-a3b/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"),
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints/qwen4_qlora")
    ap.add_argument("--max-seq-length", type=int, default=960)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val-ratio", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offload-layers", default="33", help="Integer layer count to offload or 'auto'.")
    ap.add_argument("--include-experts", action="store_true", help="Also attach LoRA to MoE MLP projections.")
    ap.add_argument("--smoke-test", action="store_true", help="Run 3-step pipeline smoke test on 8 train rows.")
    ap.add_argument("--export-gguf-lora", action="store_true", help="Export LoRA adapter to GGUF for llama-server.")
    args = ap.parse_args()

    # Ensure Unsloth runs cleanly on GPU 0 (single-GPU GGUF offload) unless user overrides
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import unsloth  # noqa: F401 - must import before transformers/trl/peft
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    rows = load_jsonl(args.train)
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    if args.smoke_test:
        train_split = rows[:8]
        val_split = rows[8:10]
        max_steps = 3
        grad_accum = 2
        run_tag = "smoke"
    else:
        n_val = int(round(len(rows) * args.val_ratio)) if args.val_ratio > 0 else 0
        val_split = rows[:n_val]
        train_split = rows[n_val:]
        max_steps = -1
        grad_accum = args.grad_accum
        run_tag = "full"

    out_dir = args.out_dir / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    link_dir, gguf_filename = prepare_local_gguf_dir(
        args.shard1, args.engram, ROOT / "checkpoints/gguf_link"
    )

    offload_arg: str | int = (
        "auto" if str(args.offload_layers).strip().lower() == "auto" else int(args.offload_layers)
    )
    print(
        f"[Arm C QLoRA:{run_tag}] train={len(train_split)} val={len(val_split)} "
        f"gguf={gguf_filename} max_seq={args.max_seq_length} r={args.lora_r} "
        f"offload_layers={offload_arg} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        flush=True,
    )

    t_all = time.perf_counter()
    with HardwareMonitor(interval_s=0.5) as mon:
        t_load = time.perf_counter()
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(link_dir),
            gguf_file=gguf_filename,
            gguf_packed=True,
            offload_layers=offload_arg,
            max_seq_length=args.max_seq_length,
            dtype=None,
            load_in_4bit=False,
            local_files_only=True,
        )
        load_wall_s = time.perf_counter() - t_load
        print(f"Model loaded in {load_wall_s:.1f}s", flush=True)

        # Target all 10 full-attention projections + all 30 linear-attention output projections
        # (all 40 layers adapted cleanly without triggering the 256-expert MLP LoRA explosion).
        candidate_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"]
        if args.include_experts:
            candidate_targets.extend(["gate_proj", "up_proj", "down_proj"])
        present_leaf_names = {name.split(".")[-1] for name, _ in model.named_modules()}
        target_modules = [t for t in candidate_targets if t in present_leaf_names]
        print(f"Selected LoRA target_modules: {target_modules}", flush=True)

        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            target_modules=target_modules,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
            use_rslora=False,
        )

        train_ds = Dataset.from_list(format_sft_rows(train_split, tokenizer))
        val_ds = Dataset.from_list(format_sft_rows(val_split, tokenizer)) if val_split else None

        sft_cfg = SFTConfig(
            output_dir=str(out_dir / "trainer_out"),
            dataset_text_field="text",
            max_length=args.max_seq_length,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=grad_accum,
            num_train_epochs=args.epochs,
            max_steps=max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=1 if args.smoke_test else 5,
            optim="adamw_8bit",
            weight_decay=0.01,
            logging_steps=1,
            eval_strategy="epoch" if (val_ds is not None and not args.smoke_test) else "no",
            save_strategy="no",
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            seed=args.seed,
            report_to="none",
            packing=False,
        )

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            args=sft_cfg,
        )
        # Mask system/user prompt tokens so 100% of loss trains the JSON triage response
        from unsloth.chat_templates import train_on_responses_only

        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n<think></think>",
        )

        t_train = time.perf_counter()
        train_result = trainer.train()
        train_wall_s = time.perf_counter() - t_train
        print(
            f"Training finished in {train_wall_s:.1f}s | train_loss={train_result.training_loss:.4f}",
            flush=True,
        )

        adapter_dir = out_dir / "adapter"
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        print(f"Saved PEFT adapter -> {adapter_dir}", flush=True)

        gguf_lora_path: str | None = None
        gguf_export_error: str | None = None
        if args.export_gguf_lora:
            import subprocess

            gguf_out_file = out_dir / f"qwen4_triage_lora_{run_tag}.gguf"
            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts/export_qwen4_lora_gguf.py"),
                        "--adapter-dir",
                        str(adapter_dir),
                        "--outfile",
                        str(gguf_out_file),
                    ],
                    check=True,
                )
                gguf_lora_path = str(gguf_out_file)
                print(f"Exported GGUF LoRA -> {gguf_lora_path}", flush=True)
            except Exception as exc:
                gguf_export_error = f"{type(exc).__name__}: {exc}"
                print(f"GGUF LoRA export note: {gguf_export_error}", flush=True)

    assert mon.summary is not None
    total_wall_s = time.perf_counter() - t_all
    summary = {
        "run_tag": run_tag,
        "host": "workstation-2x3060",
        "gguf_base": args.shard1.name,
        "engram_file": args.engram.name,
        "train_examples": len(train_split),
        "val_examples": len(val_split),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_modules": target_modules,
        "epochs": args.epochs if not args.smoke_test else None,
        "max_steps": max_steps if args.smoke_test else trainer.state.global_step,
        "global_steps": trainer.state.global_step,
        "train_loss": round(float(train_result.training_loss), 4),
        "log_history": trainer.state.log_history,
        "load_wall_s": round(load_wall_s, 2),
        "train_wall_s": round(train_wall_s, 2),
        "total_wall_s": round(total_wall_s, 2),
        "adapter_dir": str(adapter_dir.resolve().relative_to(ROOT.resolve())),
        "gguf_lora_path": str(Path(gguf_lora_path).resolve().relative_to(ROOT.resolve())) if gguf_lora_path else None,
        "gguf_export_error": gguf_export_error,
        "training_telemetry": mon.summary.to_dict(),
    }
    summary_path = out_dir / f"train_summary_{run_tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved training summary -> {summary_path}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

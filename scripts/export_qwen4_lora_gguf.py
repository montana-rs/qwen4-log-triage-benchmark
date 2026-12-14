#!/usr/bin/env python3
"""Convert a Qwen4-35B-A3B PEFT LoRA adapter (safetensors) to a llama.cpp GGUF LoRA file.

Maps Hugging Face Qwen4Exp attention and linear-attention output projections
1-to-1 to llama.cpp's qwen4exp GGUF tensor names:
  - model.layers.{i}.self_attn.q_proj   -> blk.{i}.attn_q.weight
  - model.layers.{i}.self_attn.k_proj   -> blk.{i}.attn_k.weight
  - model.layers.{i}.self_attn.v_proj   -> blk.{i}.attn_v.weight
  - model.layers.{i}.self_attn.o_proj   -> blk.{i}.attn_output.weight
  - model.layers.{i}.linear_attn.out_proj -> blk.{i}.ssm_out.weight
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import gguf
import numpy as np
from safetensors.torch import load_file

KEY_RE = re.compile(
    r"layers\.(\d+)\.(self_attn|linear_attn)\.(q_proj|k_proj|v_proj|o_proj|out_proj)\.lora_(A|B)\.(?:default\.)?weight$"
)

PROJ_MAP = {
    ("self_attn", "q_proj"): "attn_q",
    ("self_attn", "k_proj"): "attn_k",
    ("self_attn", "v_proj"): "attn_v",
    ("self_attn", "o_proj"): "attn_output",
    ("linear_attn", "out_proj"): "ssm_out",
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Qwen4Exp PEFT LoRA safetensors to GGUF LoRA.")
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--outfile", type=Path, required=True)
    ap.add_argument("--arch", default="qwen4exp")
    args = ap.parse_args()

    cfg = json.loads((args.adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", cfg.get("r", 16)))
    sd = load_file(str(args.adapter_dir / "adapter_model.safetensors"))

    args.outfile.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.outfile), arch=args.arch)
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", alpha)

    converted = 0
    skipped: list[str] = []
    for key in sorted(sd.keys()):
        m = KEY_RE.search(key)
        if not m:
            skipped.append(key)
            continue
        layer_idx, block_type, proj, ab = m.groups()
        gguf_proj = PROJ_MAP[(block_type, proj)]
        suffix = "lora_a" if ab == "A" else "lora_b"
        gguf_name = f"blk.{layer_idx}.{gguf_proj}.weight.{suffix}"

        # PEFT stores lora_A as (r, in) and lora_B as (out, r).
        # llama.cpp expects lora_a with ggml dims (in, r) [i.e. numpy (r, in)]
        # and lora_b with ggml dims (r, out) [i.e. numpy (out, r)].
        arr = sd[key].detach().cpu().float().numpy().astype(np.float16)
        writer.add_tensor(gguf_name, arr, raw_dtype=gguf.GGMLQuantizationType.F16)
        converted += 1

    if converted == 0:
        raise RuntimeError(f"No LoRA tensors matched! Skipped sample: {skipped[:5]}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(
        f"Converted {converted} LoRA tensors (skipped {len(skipped)}) -> {args.outfile} "
        f"({args.outfile.stat().st_size / (1024 * 1024):.2f} MB, alpha={alpha})"
    )


if __name__ == "__main__":
    main()

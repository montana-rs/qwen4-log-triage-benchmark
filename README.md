# Classical ML vs. Prompted Qwen4 vs. Local QLoRA Fine-Tuned Qwen4 for Security Log Triage

An empirical, 100% local benchmark answering a practical AI/ML and security engineering question on consumer hardware:

> On real SIEM security alert triage, when does a fine-tuned local hybrid-attention MoE (`Qwen4-35B-A3B`) actually beat a fast classical ML baseline (`TF-IDF + LinearSVC / LogisticRegression / RandomForest`), and at what latency, VRAM, RAM, and storage cost?

All data preparation, training, inference, and evaluation ran strictly on local hardware with zero third-party API calls. Every metric below was measured once on a locked, stratified 80-alert held-out test split ([`splits/split_manifest.json`](splits/split_manifest.json)).

---

## Headline Findings

1. **Classical ML (`TF-IDF + LinearSVC`) wins on raw multi-field classification accuracy and speed:**
   - Achieved the highest **Severity Macro-F1 (`0.8607`)** and **Joint 3-Field Exact Match (`0.9000`, 72/80)** at **`1.2 ms` median latency** (`49,011 alerts/min`, `0 MB` VRAM, `223 MB` RAM, `<1s` training).
   - Removing Wazuh `rule_id`, `rule_level`, and `groups` (`No Meta` ablation) only modestly reduced `LinearSVC` (`0.9444 -> 0.9271` verdict F1, `0.8607 -> 0.8337` severity F1), showing the classical model learned real log-text signal rather than relying solely on Wazuh rule severity.
2. **Prompted `Qwen4-35B-A3B` (6-shot) wins on Verdict and High-Severity recall:**
   - Beat `LinearSVC` on **Verdict Macro-F1 (`0.9687` vs. `0.9444`)** with tied FPR (`0.0213`), **100% recall on `high` severity** (`F1 = 0.89` vs. `0.75`), and **100% strict JSON schema adherence (80/80)** at `1,285.5 ms` median latency (`46.5 alerts/min`, `20.5 GB` VRAM across 2x 12 GB GPUs, `160 MB` warm SATA SSD reads for mmap Engram).
   - Surprisingly, **6-shot was 27% faster than 0-shot** (`1,285 ms` vs. `1,752 ms`) because `llama-server` cached the shared prompt prefix, the OS page cache warmed the mmap Engram rows (`689 MB -> 160 MB` disk reads), and exemplars steered the model toward tighter JSON rationales.
3. **Local QLoRA (`Qwen4-35B-A3B`, `UD-IQ4_XS`) hit `1.0000` Category Macro-F1 (80/80), but did not beat 6-shot on Verdict or Severity at 194 training examples:**
   - Fine-tuning across all 40 hybrid layers (`q_proj, k_proj, v_proj, o_proj, out_proj`, `6.39M` trainable params, assistant-only loss masking) pushed Category Macro-F1 from `0.9119` (0-shot) and `0.9597` (6-shot) to **`1.0000`**, improved `high`-severity precision to `1.00`, and cut inference latency by 23% vs. 0-shot (`1,353 ms` vs. `1,752 ms`).
   - However, on an imbalanced 194-example training set (`111 info, 51 medium, 24 low, 8 high`), unweighted 2-epoch SFT compressed the minority `low` severity boundary (`low` F1 dropped to `0.31` vs. `0.53` for 6-shot and `0.84` for class-balanced `LinearSVC`).
   - **Real hardware cost of consumer-GPU layer-streaming QLoRA:** Training ran on a single 12 GB RTX 3060 at **`7.6 GiB` peak VRAM** (`7,777 MiB`) and `11.5 GiB` system RAM (`+6.7 GiB` zram swap), taking `105 min` total (`12.1 min` load + `92.7 min` for 50 steps) and streaming **`2.12 TB` of SATA SSD reads** across 25 disk-offloaded layers.
4. **Qualitative security takeaway (where the LLM actually earns its latency):**
   - Classical ML cannot produce analyst rationales or remediation steps, and it failed on **unseen security-relevant paths and rare rules** (for example, classifying an unseen `/etc/runit/runsvdir/default/ssh` service-autostart FIM addition as `false_positive / info`, and misclassifying a rare `Postfix stopped` alert as `authentication`). `Qwen4 QLoRA` caught the unseen persistence path accurately across all three fields, while `Qwen4 6-shot` matched all three fields on the rare Postfix stop (and QLoRA still correctly categorized Postfix as `package_and_service` with a concrete `SIGTERM` verification step).
   - **Recommended production pattern:** Use `TF-IDF + LinearSVC` as a sub-2 ms Tier-1 filter for repetitive high-volume telemetry (`pihole-FTL.db-wal`, `/dev/.lxc`, `dpkg`), and escalate unseen rules, low-confidence predictions, and `true_positive` alerts to 6-shot or fine-tuned `Qwen4-35B-A3B` for semantic verification and analyst triage drafting.

---

## Side-by-Side Results (Locked 80-Alert Test Set)

All arms were evaluated on the identical locked 80-alert test split (`SHA-256: d354e2e4c39a...`) on the same Linux workstation (`2x RTX 3060 12GB`, `i5-12600KF`, `15 GiB` RAM + `8 GiB` zram swap, SATA SSD).

| Arm | Verdict F1 | Severity F1 | Category F1 | Joint 3-Field | FPR | Schema % | Med ms | p95 ms | Alerts/min | Peak VRAM (MB) | Peak RAM (MB) | Disk Read (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LinearSVC (Full)** | 0.9444 | **0.8607** | 0.9859 | **0.9000** | 0.0213 | 100.0% | **1.2** | **1.3** | **49,011.1** | 0 | 223 | 0.0 |
| LinearSVC (No Meta) | 0.9271 | 0.8337 | 0.9859 | 0.8625 | 0.0638 | 100.0% | 1.2 | 1.3 | 50,721.7 | 0 | 231 | 0.0 |
| LogReg (Full) | 0.9338 | 0.7717 | 0.9859 | 0.8250 | 0.0213 | 100.0% | 1.3 | 1.5 | 46,062.1 | 0 | 223 | 0.0 |
| LogReg (No Meta) | 0.9011 | 0.7547 | 0.9859 | 0.8000 | 0.0851 | 100.0% | 1.3 | 1.4 | 47,249.9 | 0 | 231 | 0.0 |
| RandomForest (Full) | 0.9317 | 0.7086 | 0.9859 | 0.8125 | **0.0000** | 100.0% | 99.8 | 103.7 | 623.0 | 0 | 231 | 0.0 |
| RF (No Meta) | 0.9317 | 0.6795 | 0.9859 | 0.7625 | 0.0000 | 100.0% | 101.0 | 104.5 | 616.1 | 0 | 232 | 0.0 |
| **Qwen4 6-shot** | **0.9687** | 0.7928 | 0.9597 | 0.8375 | 0.0213 | 100.0% | 1,285.5 | 1,616.0 | 46.5 | 20,542 | 4,232 | 160.4 |
| **Qwen4 QLoRA** | 0.9375 | 0.7074 | **1.0000** | 0.8250 | 0.0426 | 100.0% | 1,353.4 | 1,753.9 | 43.8 | 20,528 | 3,251 | 807.4 |
| Qwen4 0-shot | 0.9320 | 0.7329 | 0.9119 | 0.7875 | 0.0426 | 100.0% | 1,752.3 | 2,087.6 | 34.3 | 20,512 | 4,211 | 689.1 |

*Notes:*
- **FPR** is measured as `FP / (FP + TN)` where positive = `true_positive` and negative = `false_positive` or `benign_informational`.
- **Peak RAM** reports process RSS for classical runs and system RAM used during LLM server runs (`llama-server` RSS was `3.3 to 3.7 GB`; Arm C inference ran with the `12.2 MB` exported GGUF LoRA loaded via `llama-server --lora`, verified at `scale=1.0` via `/lora-adapters`).

### Visual Comparisons

![Macro-F1 Comparison Across Arms](charts/macro_f1_comparison.png)

![Accuracy vs Latency Pareto](charts/accuracy_vs_latency_pareto.png)

![Per-Class Severity F1 Breakdown](charts/severity_per_class_f1.png)

---

## Dataset, Sanitization, and Scope

- **Source telemetry:** 10,000 real Linux SIEM alerts exported from a self-hosted Wazuh 4.14.7 lab deployment, anchored on 20 hand-reviewed gold examples across 9 rule families. No synthetic or third-party alerts were used in this v1 benchmark (controlled lab attack triggers and DNS log sources are deferred to a future v2 follow-up).
- **Curated split (`274` deduplicated alerts -> `194` train / `80` locked test):**
  - Stratified on `(verdict, severity, category)` with zero record-ID overlap and zero exact-text overlap between train and test.
  - **Verdict (train / test):** `true_positive` (83 / 33), `benign_informational` (73 / 31), `false_positive` (38 / 16).
  - **Severity (train / test):** `info` (111 / 47), `medium` (51 / 20), `low` (24 / 9), `high` (8 / 4).
  - **Category (train / test):** `compliance_and_vuln` (57 / 23), `file_integrity` (39 / 15), `authentication` (36 / 15), `package_and_service` (22 / 10), `host_anomaly` (21 / 9), `privilege_escalation` (19 / 8).
- **Why Wazuh `rule.level` alone does not solve this task:** Level-7 alerts span all three verdicts: volatile SQLite WAL FIM noise (`false_positive`), LXC `/dev/.lxc` rootcheck artifacts (`false_positive`), transient `dpkg` states (`benign_informational`), and genuine CIS hardening failures or sensitive `/etc` FIM modifications (`true_positive`).
- **Privacy & data governance:** Every private alert is deterministically anonymized via [`src/triage_bench/sanitize.py`](src/triage_bench/sanitize.py) (mapping RFC1918/Tailscale IPs to RFC 5737 documentation ranges, scrubbing CLI password flags, replacing agent/host/user names with synthetic tokens) and verified with [`scripts/privacy_audit.py`](scripts/privacy_audit.py). Raw and full private datasets live under gitignored `data/private/`; 12 audited train-only sample records are published in [`data/public_sample_alerts.jsonl`](data/public_sample_alerts.jsonl).

### Labeling Transparency & Methodological Limitations (v1)

- **Weak-supervision composition:** Of the `274` curated records, `20` (`16` train / `4` test) are hand-reviewed gold anchors, while the remaining `254` (`178` train / `76` test) were deterministically labeled using the auditable SOC heuristic rules in [`scripts/dataset_prep.py`](scripts/dataset_prep.py) (`label_alert()`).
- **Structural advantage for linear models on in-distribution rules:** Because keyword/prefix heuristics are cleanly separable in token space, `TF-IDF + LinearSVC` benefits from an inherent home-field advantage on recurring rule families, even when Wazuh metadata is stripped (`No Meta`).
- **Boundary ambiguity vs. true model error:** Several "Qwen4 errors" reflect legitimate analyst judgment differences against rigid heuristic rules rather than broken security reasoning (for example, grading failed `/etc/cron.hourly` permissions as `medium` instead of `low`, or treating a clean `SIGTERM` stop on Postfix as `benign_informational` pending maintenance verification).
- **Planned v2 improvement:** Replace programmatic weak labels on the held-out evaluation split with 100% independent human-adjudicated labels and expand telemetry beyond Linux Wazuh to include Pi-hole DNS and controlled lab attack triggers.

---

## Arm C Engineering Notes: Consumer-GPU QLoRA Offloading on `Qwen4-35B-A3B`

Running QLoRA on a 35B-A3B hybrid-attention MoE (`Qwen4-35B-A3B-UD-IQ4_XS` + `11 GB` `engram-IQ4_NL` PLE table) on a `12 GB` RTX 3060 with `15 GiB` system RAM and SATA SSD exposed three real systems issues that our smoke-test-first workflow caught before full training:

1. **`offload_layers="auto"` meta-init failure on 15 GiB RAM:** Unsloth's auto-planner attempted to instantiate `Qwen4ExpForCausalLM` on meta/CPU to measure layer sizes and failed trying to allocate `40.96 GB` (`81.92 GB` fp32) for the `ple.ple_embedding.ngram_embedding` table, silently falling back to loading all 40 layers onto GPU 0 and causing an immediate CUDA OOM. Passing an explicit integer (`offload_layers=33`) bypassed the meta-init failure and kept the Engram table memory-mapped on disk via `UnslothFrozenTableEmbedding`.
2. **256-expert MoE LoRA parameter explosion:** Including `gate_proj / up_proj / down_proj` in `target_modules` caused Unsloth to attach LoRA adapters to all 256 experts across 40 layers (`931M` trainable params), missing 12 GB VRAM by `24 MiB` during backward. Restricting `target_modules` to `["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"]` adapted all 40 layers (10 full-attention + 30 linear-attention SSM output projections) with **`6.39M` trainable parameters (`0.12%`)** and brought peak training VRAM down to **`7,777 MiB`**.
3. **Storage bandwidth dominates disk-offloaded training:** With 25 of 40 layers served in place from disk (`11.09 GiB` read forward + `11.09 GiB` read backward = `22.19 GiB` per micro-batch), increasing `per_device_train_batch_size` from `1` to `4` cut SATA SSD reads by 4x. Even so, 2 epochs (`50` optimizer steps, `98` micro-batches) read **`2.12 TB`** from the SATA SSD over `92.7 min` (~`380 MB/s` sustained, near the SATA III ceiling).

### Arm C Training Telemetry Summary

| Metric | 3-Step Smoke Test | Full 2-Epoch QLoRA Run |
|---|---:|---:|
| Examples / Steps | 8 examples / 3 steps | 194 examples / 50 steps (2 epochs) |
| Batch size x Grad accum | 1 x 2 | 4 x 2 (effective batch 8) |
| `offload_layers` / `max_seq_length` | 28 / 1024 | 33 / 960 |
| Trainable parameters | 3.44M (10 full-attn layers) | 6.39M (all 40 hybrid layers) |
| Model load wall time | 566.0 s (9.4 min) | 725.4 s (12.1 min) |
| Training wall time | 313.5 s (5.2 min) | 5,565.1 s (92.7 min) |
| Final training loss | 4.3429 (unmasked) | 0.1141 (mean 0.5680, response-only mask) |
| Peak VRAM (GPU 0) | 10,071 MiB | 7,777 MiB |
| Peak System RAM / Swap | 11,940 MiB / 6,891 MiB | 11,532 MiB / 6,679 MiB |
| Total SATA SSD read | 104.6 GB | 2,117.6 GB (2.12 TB) |
| Exported GGUF LoRA size | 6.57 MB (80 tensors) | 12.20 MB (140 tensors, 0 skipped) |

---

## Qualitative Error Analysis (Anonymized Locked-Test Cases)

### Where Qwen4 Succeeds and Classical ML (`LinearSVC`) Fails

1. **Unseen service-persistence FIM path (`ALRT-9ddd7ba68aa3`, Rule `554`, level 5):**
   - **Alert:** `File '/etc/runit/runsvdir/default/ssh' added` (realtime FIM).
   - **Ground truth:** `true_positive` / `medium` / `file_integrity`.
   - **`LinearSVC (Full)`:** predicted `false_positive` / `info` (missed completely because `/etc/runit/runsvdir/default/ssh` was unseen in train and overlapped with noisy FIM rule 554 tokens).
   - **`Qwen4 QLoRA`:** predicted `true_positive` / `medium` / `file_integrity`, with rationale: *"FIM rule 554 flagged a new file added under /etc/runit/runsvdir/default/ssh, a service autostart directory where unauthorized additions could indicate persistence or service hijacking."*
2. **Rare unseen rule (`ALRT-01d0c6693ccd`, Rule `3333`, level 7):**
   - **Alert:** `Postfix stopped.` (`location=journald`, `groups=syslog,postfix,service_availability`).
   - **Ground truth:** `true_positive` / `low` / `package_and_service`.
   - **`LinearSVC (Full)`:** misclassified category as `authentication` and severity as `medium` (rule 3333 never appeared in train, so TF-IDF latched onto `journald` + `syslog`).
   - **`Qwen4 6-shot`:** nailed `true_positive` / `low` / `package_and_service` and recommended checking whether the stop was planned maintenance or a crash.
3. **Unseen CIS hardening check (`ALRT-d4e392506896`, Rule `19007`, level 7):**
   - **Alert:** `Ensure pam_faillock module is enabled.`
   - **Ground truth:** `true_positive` / `medium` / `compliance_and_vuln`.
   - **`LinearSVC (Full)`:** downgraded to `low` because `pam_faillock` was absent from train.
   - **`Qwen4 QLoRA`:** correctly predicted `medium` and identified brute-force lockout exposure.

### Where Classical ML (`LinearSVC`) Succeeds and Qwen4 Fails

1. **Minority `low` vs. `medium` severity calibration (`ALRT-cd8649660624`, Rule `19007`):**
   - **Alert:** `Ensure permissions on /etc/cron.hourly are configured.`
   - **Ground truth:** `true_positive` / `low` / `compliance_and_vuln`.
   - **`LinearSVC (Full)`:** predicted `low` (matching the training distribution for file-permission hygiene checks).
   - **`Qwen4 QLoRA` & `6-shot`:** over-escalated to `medium` (treating `/etc/cron.hourly` permissions as a privilege/persistence risk). Across the 9 `low`-severity test alerts, `LinearSVC` scored `0.84` F1 vs. `0.53` (6-shot) and `0.31` (QLoRA).

---

## Reproducing the Benchmark

```bash
# 1. Create a Python 3.11 virtual environment and install classical + scoring deps
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-classical.txt

# 2. Run unit tests (schema validator + deterministic sanitizer)
.venv/bin/pytest -v

# 3. Prepare sanitized dataset and locked split (requires your local Wazuh export in data/private/)
.venv/bin/python scripts/dataset_prep.py

# 4. Run Arm A (Classical ML baselines: full + no_rule_meta ablation)
.venv/bin/python scripts/train_classical.py

# 5. Run Arm B (Prompted base Qwen4-35B-A3B via local llama-server on port 11436)
.venv/bin/python scripts/eval_prompted.py --mode zeroshot
.venv/bin/python scripts/eval_prompted.py --mode fewshot

# 6. Run Arm C (Unsloth GGUF-packed QLoRA: smoke test first, then full run + GGUF LoRA export)
.venv/bin/pip install unsloth gguf
.venv/bin/python scripts/train_qlora.py --smoke-test --offload-layers 28 --max-seq-length 1024 --export-gguf-lora
.venv/bin/python scripts/train_qlora.py --epochs 2 --batch-size 4 --grad-accum 2 --offload-layers 33 --max-seq-length 960 --lora-r 16 --lora-alpha 32 --lr 2e-4 --export-gguf-lora

# Serve the exported GGUF LoRA with llama-server --lora checkpoints/qwen4_qlora/full/qwen4_triage_lora_full.gguf, then:
.venv/bin/python scripts/eval_prompted.py --mode zeroshot --arm-name qwen4_qlora_nothink

# 7. Score all arms identically, regenerate charts, and run privacy audit
.venv/bin/python scripts/score_all.py
.venv/bin/python scripts/privacy_audit.py
```

## Repository Layout

- `src/triage_bench/schema.py`: canonical 3-field classification taxonomy + strict JSON parser/validator
- `src/triage_bench/sanitize.py`: deterministic anonymizer and privacy leak scanner
- `src/triage_bench/prompts.py`: shared zero-shot/few-shot prompt templates (train-only exemplar selection)
- `src/triage_bench/telemetry.py`: concurrent VRAM, RAM, swap, and `/proc/diskstats` read monitor
- `scripts/dataset_prep.py`: deduplicated alert curation, sanitization, leak audit, and locked stratified split
- `scripts/train_classical.py`: Arm A stratified 5-fold CV + locked test evaluation
- `scripts/eval_prompted.py`: Arm B & Arm C HTTP inference runner with hardware telemetry
- `scripts/train_qlora.py`: Arm C Unsloth GGUF-packed QLoRA trainer with disk layer offloading
- `scripts/export_qwen4_lora_gguf.py`: 1-to-1 Qwen4Exp PEFT-to-GGUF LoRA converter for `llama.cpp`
- `scripts/score_all.py`: unified scorer, qualitative error analysis, and chart generator
- `scripts/privacy_audit.py`: automated privacy/secret scanner across all public/tracked files
- `splits/split_manifest.json`: locked split distributions and SHA-256 hashes
- `data/public_sample_alerts.jsonl`: 12 audited, sanitized train-only sample alerts
- `results/` & `charts/`: saved prediction scorecards, Markdown summary table, and figures

## Companion FinOps Study

The measured `2x RTX 3060 12GB` throughput (`1,289.2 ms` mean latency, `2,016` cold-start 6-shot prompt / `90.4` mean completion tokens) and the recommended `TF-IDF + LinearSVC` -> `Qwen4-35B-A3B` Tier-1 cascade pattern are modeled end-to-end in [`local-vs-cloud-tco-simulator`](https://github.com/montana-rs/local-vs-cloud-tco-simulator) ([interactive calculator](https://montana-rs.github.io/local-vs-cloud-tco-simulator/)), covering CapEx amortization, idle-power tax, 80% queue saturation, symmetric Tier-1 hosting/ops accounting, and a 5,000-trial Monte Carlo sensitivity audit against prompt-cached and batch-discounted cloud APIs.

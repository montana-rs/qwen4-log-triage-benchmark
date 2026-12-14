#!/usr/bin/env python3
"""Scan all git-tracked and public files for privacy leaks or secrets.

Checks for:
  - Non-documentation IPv4 addresses (RFC1918, Tailscale CGNAT, real public IPs)
  - Local/Tailscale domains (.ts.net, .local, .lan, .internal)
  - Raw MAC addresses
  - Inline CLI secrets (-p, --password, --token)
  - Private hostnames/usernames from data/private/sanitizer_config.json (if present)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage_bench.sanitize import scan_for_leaks

SKIP_EXTENSIONS = {".png", ".jpg", ".jpeg", ".pdf", ".pyc", ".gguf", ".gguf_file"}
SKIP_PATHS = {"tests/test_schema_and_sanitize.py", "src/triage_bench/sanitize.py", "LICENSE"}


def main() -> int:
    forbidden: list[str] = []
    cfg_path = ROOT / "data/private/sanitizer_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        forbidden.extend(cfg.get("hostnames", {}).keys())
        forbidden.extend(cfg.get("usernames", {}).keys())
        forbidden.extend(cfg.get("domains", {}).keys())

    # Scan all non-ignored files in the repo (tracked + untracked public files)
    out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        text=True,
    )
    files = [line.strip() for line in out.splitlines() if line.strip()]

    total_leaks = 0
    for rel in files:
        if rel in SKIP_PATHS:
            continue
        p = ROOT / rel
        if not p.is_file() or p.suffix.lower() in SKIP_EXTENSIONS:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        leaks = scan_for_leaks(text, forbidden_terms=forbidden)
        if leaks:
            total_leaks += len(leaks)
            print(f"[LEAK] {rel}: {leaks}")

    if total_leaks == 0:
        print(f"Privacy audit PASSED: 0 leaks across {len(files)} public/non-ignored files.")
        return 0
    print(f"Privacy audit FAILED: {total_leaks} findings.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

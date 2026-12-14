"""Hardware telemetry sampler for VRAM, RAM, swap, and block-device read I/O.

Designed to run concurrently with inference or training jobs on Linux hosts
with NVIDIA GPUs so every benchmark arm reports measured hardware footprint.
"""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil


def _read_nvidia_vram_mb() -> list[float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return [float(line.strip()) for line in out.strip().splitlines() if line.strip()]
    except Exception:
        return []


def _read_disk_read_bytes() -> dict[str, int]:
    """Read cumulative bytes read per whole block device from /proc/diskstats."""
    stats: dict[str, int] = {}
    p = Path("/proc/diskstats")
    if not p.exists():
        return stats
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 10:
                continue
            dev = parts[2]
            # Track whole disks (sda, sdb, sdc, nvme0n1, nvme1n1) and skip partitions/loops
            if dev.startswith(("loop", "ram", "zram", "dm-")):
                continue
            if dev.startswith("sd") and dev[-1].isdigit():
                continue
            if dev.startswith("nvme") and "p" in dev:
                continue
            sectors_read = int(parts[5])
            stats[dev] = sectors_read * 512
    except Exception:
        pass
    return stats


@dataclass
class TelemetrySummary:
    duration_s: float
    peak_vram_total_mb: float
    peak_vram_per_gpu_mb: list[float]
    peak_sys_ram_used_mb: float
    sys_ram_delta_mb: float
    peak_swap_used_mb: float
    peak_proc_rss_mb: float
    disk_read_mb_total: float
    disk_read_mb_by_dev: dict[str, float] = field(default_factory=dict)
    samples: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_s": round(self.duration_s, 2),
            "peak_vram_total_mb": round(self.peak_vram_total_mb, 1),
            "peak_vram_per_gpu_mb": [round(x, 1) for x in self.peak_vram_per_gpu_mb],
            "peak_sys_ram_used_mb": round(self.peak_sys_ram_used_mb, 1),
            "sys_ram_delta_mb": round(self.sys_ram_delta_mb, 1),
            "peak_swap_used_mb": round(self.peak_swap_used_mb, 1),
            "peak_proc_rss_mb": round(self.peak_proc_rss_mb, 1),
            "disk_read_mb_total": round(self.disk_read_mb_total, 2),
            "disk_read_mb_by_dev": {k: round(v, 2) for k, v in self.disk_read_mb_by_dev.items()},
            "samples": self.samples,
        }


class HardwareMonitor:
    """Context manager sampling GPU VRAM, system RAM, swap, and disk read bytes."""

    def __init__(self, interval_s: float = 0.5, target_pid: int | None = None) -> None:
        self.interval_s = interval_s
        self.target_pid = target_pid
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._disk_start: dict[str, int] = {}
        self._ram_start_mb = 0.0
        self._peak_vram_total = 0.0
        self._peak_vram_per_gpu: list[float] = []
        self._peak_ram_used = 0.0
        self._peak_swap_used = 0.0
        self._peak_proc_rss = 0.0
        self._samples = 0
        self.summary: TelemetrySummary | None = None

    def _sample_once(self) -> None:
        vram = _read_nvidia_vram_mb()
        if vram:
            if not self._peak_vram_per_gpu:
                self._peak_vram_per_gpu = list(vram)
            else:
                for i, val in enumerate(vram):
                    if i < len(self._peak_vram_per_gpu) and val > self._peak_vram_per_gpu[i]:
                        self._peak_vram_per_gpu[i] = val
            tot = sum(vram)
            if tot > self._peak_vram_total:
                self._peak_vram_total = tot

        vm = psutil.virtual_memory()
        used_mb = vm.used / (1024 * 1024)
        if used_mb > self._peak_ram_used:
            self._peak_ram_used = used_mb

        sw = psutil.swap_memory()
        sw_mb = sw.used / (1024 * 1024)
        if sw_mb > self._peak_swap_used:
            self._peak_swap_used = sw_mb

        try:
            proc = psutil.Process(self.target_pid) if self.target_pid else psutil.Process()
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            if rss_mb > self._peak_proc_rss:
                self._peak_proc_rss = rss_mb
        except Exception:
            pass

        self._samples += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> HardwareMonitor:
        self._t0 = time.perf_counter()
        self._disk_start = _read_disk_read_bytes()
        self._ram_start_mb = psutil.virtual_memory().used / (1024 * 1024)
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()
        duration_s = time.perf_counter() - self._t0
        disk_end = _read_disk_read_bytes()
        by_dev: dict[str, float] = {}
        total_mb = 0.0
        for dev, end_b in disk_end.items():
            delta_b = max(0, end_b - self._disk_start.get(dev, end_b))
            delta_mb = delta_b / (1024 * 1024)
            if delta_mb > 0.01:
                by_dev[dev] = delta_mb
                total_mb += delta_mb

        self.summary = TelemetrySummary(
            duration_s=duration_s,
            peak_vram_total_mb=self._peak_vram_total,
            peak_vram_per_gpu_mb=self._peak_vram_per_gpu,
            peak_sys_ram_used_mb=self._peak_ram_used,
            sys_ram_delta_mb=max(0.0, self._peak_ram_used - self._ram_start_mb),
            peak_swap_used_mb=self._peak_swap_used,
            peak_proc_rss_mb=self._peak_proc_rss,
            disk_read_mb_total=total_mb,
            disk_read_mb_by_dev=by_dev,
            samples=self._samples,
        )

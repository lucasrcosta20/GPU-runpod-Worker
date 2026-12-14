"""
Accelerator detection shared by the operations.

- Runpod (Linux + NVIDIA): "cuda".
- Mac mini (Apple Silicon, native): "mps" (Metal through PyTorch).
- Anything else: "cpu".

WORKER_DEVICE forces one of them (e.g. "cpu" to compare results).
"""

import os
import platform
import subprocess
from functools import lru_cache


@lru_cache(maxsize=1)
def accelerator() -> str:
    """Best available torch device name: cuda, mps or cpu."""
    forced = os.environ.get("WORKER_DEVICE", "").strip().lower()
    if forced in ("cuda", "mps", "cpu"):
        return forced
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


@lru_cache(maxsize=1)
def apple_chip_name() -> str:
    """e.g. 'Apple M4 Pro' (empty outside macOS)."""
    if platform.system() != "Darwin":
        return ""
    try:
        return subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5,
        ).strip()
    except Exception:
        return "Apple Silicon"


@lru_cache(maxsize=1)
def unified_memory_mb() -> int:
    """Total memory on Apple Silicon (shared by CPU and GPU), 0 elsewhere."""
    if platform.system() != "Darwin":
        return 0
    try:
        return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True, timeout=5)) // (1024 * 1024)
    except Exception:
        return 0

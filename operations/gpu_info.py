"""
GPU info utilities — shared across operations.
"""

import subprocess


def get_gpu_name() -> str:
    """Get GPU device name via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            timeout=5,
            text=True,
        )
        return out.strip().split("\n")[0]
    except Exception:
        return _apple_gpu_name() or "unknown"


def _apple_gpu_name() -> str:
    """Mac sem nvidia-smi: nome do chip, se a GPU Apple (MPS) estiver em uso."""
    from operations.device import accelerator, apple_chip_name
    return f"{apple_chip_name()} (MPS)" if accelerator() == "mps" else ""


def get_vram_total_mb() -> int:
    """Get total VRAM in MB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            timeout=5,
            text=True,
        )
        return int(out.strip().split("\n")[0])
    except Exception:
        # Apple Silicon: GPU usa a memória unificada da máquina.
        from operations.device import unified_memory_mb
        return unified_memory_mb()


def get_vram_free_mb() -> int:
    """Get free VRAM in MB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=5,
            text=True,
        )
        return int(out.strip().split("\n")[0])
    except Exception:
        return 0

def get_vram_free_mb() -> int:
    """Get free VRAM in MB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=5,
            text=True,
        )
        return int(out.strip().split("\n")[0])
    except Exception:
        return 0


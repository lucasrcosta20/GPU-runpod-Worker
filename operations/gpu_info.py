"""
GPU info utilities — shared across operations.
"""

import os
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


# GPU com folga para o modelo de imagem e o Ollama juntos (ex.: A6000 48 GB,
# L40S 48 GB). Abaixo disso (ex.: A5000/4090 24 GB) o worker reveza a memória.
SPARE_VRAM_MIN_MB = 32 * 1024
_spare_vram = None


def has_spare_vram() -> bool:
    """
    True quando não vale a pena revezar a memória da GPU com o Ollama.

    WORKER_KEEP_MODELS=true/false força; "auto" (padrão) decide pela VRAM total.
    Apple Silicon (memória unificada) conta como folga.
    """
    global _spare_vram
    forced = os.environ.get("WORKER_KEEP_MODELS", "auto").strip().lower()
    if forced in ("true", "false"):
        return forced == "true"
    if _spare_vram is None:
        from operations.device import accelerator
        _spare_vram = accelerator() == "mps" or get_vram_total_mb() >= SPARE_VRAM_MIN_MB
        print(f"[GPU] Folga de VRAM: {'sim' if _spare_vram else 'não'} "
              f"({get_vram_total_mb()} MB) — modelos de imagem "
              f"{'ficam carregados' if _spare_vram else 'são liberados após cada pedido'}")
    return _spare_vram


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


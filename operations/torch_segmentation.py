"""
Background removal on the Apple GPU (MPS) with the PyTorch weights.

On the Mac, onnxruntime has no Metal path that works for these models (the
CoreML provider hung on BiRefNet), so the same networks run in PyTorch. The
session object mimics rembg's: ``rembg.remove(image, session=...)`` only calls
``session.predict(img)``, so cutout and post-processing stay exactly rembg's.

Pre/post-processing copy rembg's BiRefNet/BRIA sessions: 1024x1024 LANCZOS,
ImageNet mean/std over ``pixels / pixels.max()``, sigmoid, min-max
normalisation, mask resized back with LANCZOS.

Measured on an M1 Pro: ~1.7 s/photo (fp16) vs ~18 s on 4 CPU threads, masks
99.5-99.95% identical to the ONNX ones.

Env:
- WORKER_TORCH_SEGMENTATION=false disables this path (back to rembg ONNX).
- WORKER_TORCH_FP16=false runs fp32 (same result, ~2x slower).
- HF_TOKEN: needed for briaai/RMBG-2.0 (gated on Hugging Face, CC BY-NC 4.0).
"""

import os
import threading
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from operations.device import accelerator

# rembg model name -> Hugging Face repo with the PyTorch weights.
MODEL_REPOS: Dict[str, str] = {
    "birefnet-general": "ZhengPeng7/BiRefNet",
    "bria-rmbg": "briaai/RMBG-2.0",
}
# rembg's BRIA ONNX already outputs probabilities; the PyTorch one gives logits
# for both, so sigmoid is always applied here.
_SIZE = (1024, 1024)
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

_models: Dict[str, Any] = {}
_load_lock = threading.Lock()
# One inference at a time on the GPU (MPS command queues are not meant for
# concurrent use from several threads; batches still pipeline I/O around it).
_infer_lock = threading.Lock()


def enabled() -> bool:
    return os.environ.get("WORKER_TORCH_SEGMENTATION", "true").strip().lower() != "false"


def supports(bg_model: str) -> bool:
    """True when this model should run on the Apple GPU instead of ONNX."""
    return enabled() and accelerator() == "mps" and bg_model in MODEL_REPOS


def preload_in_background(models_csv: str) -> None:
    """
    Carrega os modelos na GPU logo que o worker sobe (WORKER_PRELOAD).

    Sem isso a primeira foto paga a carga (~25 s no Mac mini para o BiRefNet).
    Roda em segundo plano: o servidor já responde /health enquanto carrega, e
    um pedido que chegue antes só espera o mesmo carregamento (``_load_lock``).
    """
    names = [n.strip() for n in (models_csv or "").split(",") if n.strip()]
    wanted = [n for n in names if supports(n)]
    if not wanted:
        return

    def run():
        import time

        for name in wanted:
            started = time.time()
            try:
                _model(name)
                _warmup(name)
                print(f"[TORCH-SEG] Pré-carga de '{name}' pronta em {time.time() - started:.1f}s")
            except Exception as e:
                print(f"[TORCH-SEG] Pré-carga de '{name}' falhou: {type(e).__name__}: {str(e)[:200]}")

    threading.Thread(target=run, name="torch-seg-preload", daemon=True).start()


def _warmup(bg_model: str) -> None:
    """Uma inferência em imagem lisa: compila os kernels Metal antes do 1º job."""
    TorchSegmentationSession(bg_model).predict(Image.new("RGB", (64, 64), (128, 128, 128)))


def _dtype():
    import torch

    fp16 = os.environ.get("WORKER_TORCH_FP16", "true").strip().lower() != "false"
    return torch.float16 if fp16 else torch.float32


def _model(bg_model: str):
    if bg_model in _models:
        return _models[bg_model]
    with _load_lock:
        if bg_model not in _models:
            from transformers import AutoModelForImageSegmentation

            repo = MODEL_REPOS[bg_model]
            print(f"[TORCH-SEG] Loading {repo} on {accelerator()}")
            model = AutoModelForImageSegmentation.from_pretrained(
                repo, trust_remote_code=True, token=os.environ.get("HF_TOKEN") or None,
            )
            _models[bg_model] = model.to(accelerator()).eval().to(_dtype())
    return _models[bg_model]


def _tensor(img: Image.Image) -> np.ndarray:
    """Same normalisation as rembg's BaseSession.normalize."""
    im = img.convert("RGB").resize(_SIZE, Image.Resampling.LANCZOS)
    pixels = np.asarray(im)
    levels = np.arange(256, dtype=np.float64) / max(pixels.max(), 1e-6)
    out = np.empty((1, 3, im.height, im.width), dtype=np.float32)
    for c in range(3):
        lookup = ((levels - _MEAN[c]) / _STD[c]).astype(np.float32)
        out[0, c] = lookup[pixels[:, :, c]]
    return out


class TorchSegmentationSession:
    """Duck-typed rembg session: ``predict(img) -> [mask L]``."""

    def __init__(self, bg_model: str):
        if bg_model not in MODEL_REPOS:
            raise ValueError(f"model without PyTorch weights: '{bg_model}'")
        self.model_name = bg_model
        self._model = _model(bg_model)  # load now: errors surface at session creation

    def predict(self, img: Image.Image, *args, **kwargs) -> List[Image.Image]:
        import torch

        x = torch.from_numpy(_tensor(img)).to(accelerator()).to(_dtype())
        with _infer_lock, torch.no_grad():
            logits = self._model(x)[-1]
            pred = logits.sigmoid().float().cpu().numpy()[0, 0]
        mi, ma = float(pred.min()), float(pred.max())
        pred = (pred - mi) / (ma - mi) if ma > mi else np.zeros_like(pred)
        mask = Image.fromarray((pred * 255).astype("uint8"), mode="L")
        return [mask.resize(img.size, Image.Resampling.LANCZOS)]

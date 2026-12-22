"""Image/text embeddings with a CLIP-style model running locally on CPU/GPU/MPS."""
from __future__ import annotations

import os
import warnings

import numpy as np

from . import config

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)


def _as_tensor(out):
    # transformers versions differ: some return a tensor, some a ModelOutput.
    if hasattr(out, "shape"):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, attr, None)
        if v is not None:
            return v
    return out[0]


class Embedder:
    def __init__(self, model_name: str, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.model_name = model_name
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(model_name)

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

    def images(self, images) -> np.ndarray:
        if not images:
            return np.zeros((0, 0), np.float32)
        with self.torch.no_grad():
            inp = self.proc(images=images, return_tensors="pt").to(self.device)
            f = _as_tensor(self.model.get_image_features(**inp))
        return self._norm(f.float().cpu().numpy()).astype(np.float32)

    def texts(self, texts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            inp = self.proc(text=texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            f = _as_tensor(self.model.get_text_features(**inp))
        return self._norm(f.float().cpu().numpy()).astype(np.float32)

    def text(self, prompts: list[str]) -> np.ndarray:
        """Prompt-ensembled single query vector."""
        v = self.texts(prompts).mean(axis=0)
        return self._norm(v)


_cached: dict[str, object] = {}


def get_embedder(model_name: str):
    """Return a cached embedder; MEDIAKING_BACKEND=onnx selects the ONNX Runtime backend."""
    explicit_backend = "MEDIAKING_BACKEND" in os.environ
    backend = os.environ.get("MEDIAKING_BACKEND", config.EMBED_BACKEND).strip().lower()
    if backend not in ("onnx", "onnxruntime") and not explicit_backend:
        try:
            import torch  # noqa: F401
        except ImportError:
            backend = "onnx"
    if backend in ("onnx", "onnxruntime"):
        if "MEDIAKING_ONNX_VARIANT" in os.environ:
            variant_arg = os.environ["MEDIAKING_ONNX_VARIANT"].strip().lower()
            cache_variant = variant_arg
        else:
            variant_arg = None
            cache_variant = "auto"
        key = f"onnx:{cache_variant}:{model_name}"
        if key not in _cached:
            from .embed_onnx import OnnxEmbedder

            emb = OnnxEmbedder(model_name, variant=variant_arg)
            print(f"[model] loading {model_name} via ONNX Runtime ({emb.variant})…")
            _cached[key] = emb
        return _cached[key]
    if model_name not in _cached:
        print(f"[model] loading {model_name} (local inference)…")
        _cached[model_name] = Embedder(model_name)
    return _cached[model_name]

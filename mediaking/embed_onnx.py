"""ONNX Runtime embedding backend (opt-in while we evaluate it).

The two exported graphs mirror ``mediaking.embed.Embedder``:

    image: pixel_values -> 512-d embedding before L2 normalisation
    text:  input_ids, attention_mask, token_type_ids -> 512-d embedding

Create them with ``python scripts/export_onnx.py``. Enable with::

    MEDIAKING_BACKEND=onnx
    MEDIAKING_ONNX_DIR=<dir with image_int8.onnx / text_int8.onnx>
    MEDIAKING_ONNX_VARIANT=int8   # or fp32

Important: ONNX/INT8 vectors are not numerically identical to the PyTorch vectors used by
an existing index, so switch on a fresh/rebuilt index (the indexer stores the model name;
use a new DB or delete the old index DB before re-indexing).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import config


def _load_processor(model_name: str, onnx_dir: Path):
    from .clip_processor import ChineseClipProcessor

    candidates = [onnx_dir]
    try:
        model_path = Path(model_name)
        if model_path.is_dir():
            candidates.append(model_path)
    except OSError:
        pass
    for cand in candidates:
        if (cand / "vocab.txt").is_file() and (cand / "preprocessor_config.json").is_file():
            return ChineseClipProcessor.from_dir(cand)
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_name)


class OnnxEmbedder:
    def __init__(self, model_name: str, variant: str | None = None, onnx_dir: str | Path | None = None):
        import onnxruntime as ort

        self.model_name = model_name
        self.onnx_dir = Path(onnx_dir or config.ONNX_DIR)
        if variant is not None:
            chosen = variant.strip().lower()
        elif "MEDIAKING_ONNX_VARIANT" in os.environ:
            chosen = os.environ["MEDIAKING_ONNX_VARIANT"].strip().lower()
        else:
            default_variant = config.ONNX_VARIANT.lower()
            if (not (self.onnx_dir / f"image_{default_variant}.onnx").is_file()
                    and (self.onnx_dir / "image_fp16.onnx").is_file()):
                chosen = "fp16"
            else:
                chosen = default_variant
        self.variant = chosen
        self.image_path = self.onnx_dir / f"image_{self.variant}.onnx"
        self.text_path = self.onnx_dir / f"text_{self.variant}.onnx"
        for path in (self.image_path, self.text_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"ONNX 模型不存在: {path}\n先运行 `python scripts/export_onnx.py` 生成模型。")
        self.image_session = ort.InferenceSession(str(self.image_path), providers=["CPUExecutionProvider"])
        self.text_session = ort.InferenceSession(str(self.text_path), providers=["CPUExecutionProvider"])
        # Use local pure-Python processor when vocab/preprocessor files exist; fall back to transformers.
        self.proc = _load_processor(model_name, self.onnx_dir)
        self.device = "onnx"

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

    def images(self, images) -> np.ndarray:
        if not images:
            return np.zeros((0, 0), np.float32)
        inp = self.proc(images=images, return_tensors="np")["pixel_values"].astype(np.float32)
        vecs = self.image_session.run(None, {"pixel_values": inp})[0]
        return self._norm(vecs)

    def texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), np.float32)
        t = self.proc(text=texts, padding=True, truncation=True, return_tensors="np")
        feed = {k: np.asarray(t[k], dtype=np.int64)
                for k in ("input_ids", "attention_mask", "token_type_ids") if k in t}
        if "token_type_ids" not in feed:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
        vecs = self.text_session.run(None, feed)[0]
        return self._norm(vecs)

    def text(self, prompts: list[str]) -> np.ndarray:
        """Prompt-ensembled single query vector (same contract as Embedder.text)."""
        v = self.texts(prompts).astype(np.float32)
        mean = v.mean(axis=0)
        return mean / max(float(np.linalg.norm(mean)), 1e-8)

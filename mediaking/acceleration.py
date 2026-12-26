"""Index-only DirectML session. Text search always retains its CPU session."""
import threading

import numpy as np


def _session(path):
    import onnxruntime as ort

    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("DirectML 不可用")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(path), options, providers=[
        ("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"])
    if session.get_providers()[0] != "DmlExecutionProvider":
        raise RuntimeError("DirectML 未启用")
    session.disable_fallback()
    return session


class IndexDevice:
    """One writer (index worker). UI requests a mode change at a batch boundary."""

    def __init__(self, enabled=True):
        self.enabled = threading.Event()
        self.configure(enabled)
        self.device = "待机"
        self.reason = ""
        self.session = None
        self.path = None
        self.batches = 0

    def configure(self, enabled):
        if enabled:
            self.enabled.set()
        else:
            self.enabled.clear()

    def status(self):
        return dict(enabled=self.enabled.is_set(), device=self.device, reason=self.reason)

    def reset(self):
        self.session = None
        self.device = "待机"
        self.reason = ""

    def images(self, emb, images):
        if not self.enabled.is_set():
            self.reset()
            self.device = "CPU"
        elif not hasattr(emb, "image_session") or emb.variant not in ("fp16", "fp32"):
            self.device = str(getattr(emb, "device", "CPU"))
            self.reason = "仅 ONNX FP16/FP32 支持 DirectML"
        elif not self.reason:
            try:
                if self.session is None or self.path != emb.image_path:
                    self.device = "检测中"
                    self.session = _session(emb.image_path)
                    self.path = emb.image_path
                    self.batches = 0
                feed = emb.proc(images=images, return_tensors="np")
                pixels = np.asarray(feed["pixel_values"], dtype=np.float32)
                raw = self.session.run(None, {"pixel_values": pixels})[0]
                if raw.shape != (len(images), 512) or not np.isfinite(raw).all():
                    raise ValueError("invalid GPU output")
                vecs = emb._norm(raw)
                if not np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-4):
                    raise ValueError("invalid GPU norms")
                # Check a real sample on first use, then periodically catch silent drift.
                if self.batches % 32 == 0:
                    ref = emb.images(images[:1])[0]
                    if not float(vecs[0] @ ref) >= 0.9999:
                        raise ValueError("GPU/CPU mismatch")
                self.batches += 1
                self.device = "GPU · DirectML"
                return vecs
            except Exception as exc:
                self.session = None
                self.reason = "显卡不可用或校验失败，已切换 CPU"
                print(f"[DirectML] {exc}", flush=True)
            self.device = "CPU"
        return emb.images(images)

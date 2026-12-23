"""Local, offline face detection / recognition / people grouping.

Pipeline (everything runs on this machine through ONNX Runtime, CPU only):

    photo / video frame -> YuNet (faces + 5 landmarks) -> similarity-aligned 112x112 crop
                        -> SFace 128-d vector -> incremental people grouping

Models are the official OpenCV Zoo files: YuNet (MIT) and SFace (Apache-2.0). Both licences
allow redistribution, so the desktop bundle ships them; a source checkout downloads them
once (checksum-verified) when the user first starts people recognition.

Recognition is opt-in: nothing here runs until the user presses 「开始识别人物」 once.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import config

SCAN_VERSION = 1            # bump to rescan every photo after a pipeline change
DET_SIDE = 640              # fixed YuNet input size
LOAD_SIDE = 1600            # decode size: recognition crops come from this image
MIN_FACE_PX = 32            # smaller faces (at LOAD_SIDE) are not reliably recognisable
DET_SCORE = 0.80
NMS_IOU = 0.30
VIDEO_FRAMES = 12
VIDEO_WIDTH = 960

_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_recognition_sface_2021dec.onnx": (
        f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}
DETECTOR, RECOGNIZER = MODELS

# Landmark template of the 112x112 crop SFace was trained on.
_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)


# ------------------------------------------------------------------ model files
def model_dir() -> Path:
    """First directory that already holds both models, else the per-user download target."""
    candidates = [config.FACE_DIR, Path(__file__).resolve().parent.parent / "build_assets" / "models" / "face"]
    for cand in candidates:
        if all((cand / name).is_file() for name in MODELS):
            return cand
    return config.FACE_DIR


def models_ready() -> bool:
    d = model_dir()
    return all((d / name).is_file() for name in MODELS)


def runtime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


def download_models(dest: Path | None = None, progress: Callable[[dict], None] | None = None,
                    checkpoint: Callable[[], None] = lambda: None) -> Path:
    """Fetch missing models with checksum verification; never leaves a partial file behind."""
    dest = Path(dest or config.FACE_DIR)
    dest.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in MODELS.items():
        target = dest / name
        if target.is_file():
            continue
        tmp = target.with_suffix(".part")
        digest = hashlib.sha256()
        done = 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mediaking"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                while chunk := resp.read(256 * 1024):
                    checkpoint()
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if progress is not None:
                        progress({"stage": "face_model", "done": done, "total": total})
            if digest.hexdigest() != sha:
                raise RuntimeError(f"人脸模型校验失败：{name}")
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    return dest


# ------------------------------------------------------------------ inference
@dataclass
class Face:
    box: tuple[float, float, float, float]   # x, y, w, h in pixels of the analysed image
    landmarks: np.ndarray                    # 5x2
    score: float
    vec: np.ndarray | None = None
    t: float = 0.0


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = x1 + boxes[:, 2], y1 + boxes[:, 3]
    area = boxes[:, 2] * boxes[:, 3]
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        w = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        h = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        inter = np.maximum(w, 0) * np.maximum(h, 0)
        order = rest[inter / np.maximum(area[i] + area[rest] - inter, 1e-9) <= iou]
    return keep


def _similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (Umeyama) mapping ``src`` points onto ``dst``."""
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    u, sv, vt = np.linalg.svd(d.T @ s / len(src))
    sign = np.array([1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt)) or 1.0])
    rot = u @ np.diag(sign) @ vt
    scale = float((sv * sign).sum() / max(s.var(0).sum(), 1e-9))
    out = np.eye(3)
    out[:2, :2] = scale * rot
    out[:2, 2] = md - scale * rot @ ms
    return out


def align(im: Image.Image, landmarks: np.ndarray) -> Image.Image:
    inv = np.linalg.inv(_similarity(np.asarray(landmarks, dtype=np.float64), _TEMPLATE))
    # Pillow samples at pixel centres; the template uses integer pixel coordinates.
    a, b, c, d, e, f = inv[:2].ravel()
    c, f = c + 0.5 - 0.5 * (a + b), f + 0.5 - 0.5 * (d + e)
    return im.transform((112, 112), Image.Transform.AFFINE, (a, b, c, d, e, f),
                        resample=Image.Resampling.BILINEAR)


class FaceEngine:
    def __init__(self, directory: Path | None = None):
        import onnxruntime as ort

        d = Path(directory or model_dir())
        opts = ort.SessionOptions()
        opts.log_severity_level = 3   # SFace's old exporter triggers hundreds of harmless warnings
        self.det = ort.InferenceSession(str(d / DETECTOR), opts, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(str(d / RECOGNIZER), opts, providers=["CPUExecutionProvider"])
        self._rec_input = self.rec.get_inputs()[0].name

    def detect(self, im: Image.Image, min_score: float = DET_SCORE) -> list[Face]:
        scale = min(1.0, DET_SIDE / max(im.size))
        small = im if scale == 1.0 else im.resize(
            (max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.BILINEAR)
        sx, sy = im.width / small.width, im.height / small.height
        canvas = np.zeros((DET_SIDE, DET_SIDE, 3), np.float32)
        canvas[:small.height, :small.width] = np.asarray(small, np.float32)[:, :, ::-1]  # BGR
        names = [f"{kind}_{s}" for s in (8, 16, 32) for kind in ("cls", "obj", "bbox", "kps")]
        out = dict(zip(names, self.det.run(names, {"input": canvas.transpose(2, 0, 1)[None]})))
        boxes, points, scores = [], [], []
        for stride in (8, 16, 32):
            cells = DET_SIDE // stride
            conf = np.sqrt(np.clip(out[f"cls_{stride}"][0, :, 0], 0, 1)
                           * np.clip(out[f"obj_{stride}"][0, :, 0], 0, 1))
            idx = np.flatnonzero(conf >= min_score)
            if not len(idx):
                continue
            grid = np.stack((idx % cells, idx // cells), 1).astype(np.float32)
            bb = out[f"bbox_{stride}"][0, idx]
            centre = (grid + bb[:, :2]) * stride
            size = np.exp(bb[:, 2:]) * stride
            boxes.append(np.hstack((centre - size / 2, size)))
            points.append((out[f"kps_{stride}"][0, idx].reshape(-1, 5, 2) + grid[:, None]) * stride)
            scores.append(conf[idx])
        if not boxes:
            return []
        box, pts, conf = np.vstack(boxes), np.vstack(points), np.concatenate(scores)
        ratio = np.array([sx, sy], np.float32)
        return [Face(box=(float(box[i, 0] * sx), float(box[i, 1] * sy),
                          float(box[i, 2] * sx), float(box[i, 3] * sy)),
                     landmarks=pts[i] * ratio, score=float(conf[i]))
                for i in _nms(box, conf, NMS_IOU)]

    def embed(self, im: Image.Image, face: Face) -> np.ndarray:
        x = np.asarray(align(im, face.landmarks), np.float32).transpose(2, 0, 1)[None]  # RGB 0..255
        v = self.rec.run(None, {self._rec_input: x})[0][0].astype(np.float32)
        return v / max(float(np.linalg.norm(v)), 1e-8)

    def analyse(self, im: Image.Image) -> list[Face]:
        """Recognisable faces in an RGB image, with normalised vectors."""
        faces = [f for f in self.detect(im) if min(f.box[2:]) >= MIN_FACE_PX * max(im.size) / LOAD_SIDE]
        for f in faces:
            f.vec = self.embed(im, f)
        return faces

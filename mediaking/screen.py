"""Local zero-shot screen/document detector built on the existing CLIP embedding.

We do not have OCR in this version, so screen captures, photos of monitors, slides and
paper documents are kept out of the searchable library by default.  The detector reuses
the image vectors that indexing already computes, so it adds no model and only a pair of
short text-embedding calls per index run.

Validation (hand-labelled 2014 Camera album, 177 photos, 38 screen/document photos):
  * mean positive-minus-negative prompt similarity >= 0.012 -> 38/38 caught,
    3 false positives (all meeting/projector slides, which are screen content anyway);
  * the extra `max_diff` rule catches real UI screenshots whose mean score is diluted
    by photo grids; combined rule still catches 38/38.
Thresholds can be tuned with MEDIAKING_SCREEN_MEAN / MEDIAKING_SCREEN_MAX.
"""
from __future__ import annotations

import os

import numpy as np

POSITIVE_PROMPTS = [
    "拍摄的电脑屏幕",
    "电脑显示器的照片",
    "电脑屏幕上的表格或文档",
    "手机截图",
    "一张截图",
    "扫描的文件",
    "纸质文件或表格",
    "投影仪屏幕上的幻灯片",
    "电脑上的代码或软件界面",
]
NEGATIVE_PROMPTS = [
    "一张自然风景照片",
    "人物生活照",
    "人物合影",
    "食物照片",
    "动物照片",
    "户外风景",
    "日常物品照片",
    "一张普通的照片",
]

# Calibrated on the 177-photo real album described above (Chinese-CLIP ViT-B/16).
MEAN_THRESHOLD = float(os.environ.get("MEDIAKING_SCREEN_MEAN", "0.012"))
MAX_THRESHOLD = float(os.environ.get("MEDIAKING_SCREEN_MAX", "0.022"))
# ONNX INT8 shifts the score distribution: the fp32 thresholds over-block ordinary
# photos (2015 audit: 27 false positives / 605 files). These stricter thresholds reduced
# that to 1 FP (2015) / 2 FP (2014 labelled set), at the cost of missing 16 screen photos
# in the 2015 album. Kept as a separate calibration until more labelled data arrives.
INT8_MEAN_THRESHOLD = float(os.environ.get("MEDIAKING_SCREEN_MEAN_INT8", "0.020"))
INT8_MAX_THRESHOLD = float(os.environ.get("MEDIAKING_SCREEN_MAX_INT8", "0.026"))


class ScreenDetector:
    def __init__(self, embedder):
        # Keep the per-prompt text vectors instead of averaging: the prompt spread matters.
        self.pos = np.asarray(embedder.texts(POSITIVE_PROMPTS), dtype=np.float32)
        self.neg = np.asarray(embedder.texts(NEGATIVE_PROMPTS), dtype=np.float32)
        if str(getattr(embedder, "variant", "")).lower() == "int8":
            self.mean_threshold, self.max_threshold = INT8_MEAN_THRESHOLD, INT8_MAX_THRESHOLD
        else:
            self.mean_threshold, self.max_threshold = MEAN_THRESHOLD, MAX_THRESHOLD

    def evaluate(self, vectors) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_diff_scores, is_screen_mask) for normalized image vector(s)."""
        v = np.asarray(vectors, dtype=np.float32)
        if v.ndim == 1:
            v = v[None, :]
        if v.size == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)
        sp = v @ self.pos.T
        sn = v @ self.neg.T
        mean_diff = sp.mean(axis=1) - sn.mean(axis=1)
        max_diff = sp.max(axis=1) - sn.max(axis=1)
        return mean_diff, (mean_diff >= self.mean_threshold) | (max_diff >= self.max_threshold)

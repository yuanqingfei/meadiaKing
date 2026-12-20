"""Unit tests for the zero-shot screen/document gate (no real model required)."""
from __future__ import annotations

import numpy as np

from mediaking.screen import NEGATIVE_PROMPTS, POSITIVE_PROMPTS, ScreenDetector


class _PromptEmbedder:
    """Positive prompts point along axis 0; negative prompts along axis 1."""

    def texts(self, prompts):
        positive = prompts is POSITIVE_PROMPTS or set(prompts) == set(POSITIVE_PROMPTS)
        v = np.array([1.0, 0.0] if positive else [0.0, 1.0], dtype=np.float32)
        return np.tile(v, (len(prompts), 1))


def test_screen_detector_scores_positive_and_negative_vectors():
    detector = ScreenDetector(_PromptEmbedder())
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    scores, mask = detector.evaluate(vectors)
    assert mask.tolist() == [True, False]
    assert scores[0] > 0 and scores[1] < 0


def test_screen_detector_handles_one_vector_and_empty():
    detector = ScreenDetector(_PromptEmbedder())
    scores, mask = detector.evaluate(np.array([1.0, 0.0], dtype=np.float32))
    assert mask.tolist() == [True] and scores.shape == (1,)
    scores, mask = detector.evaluate(np.zeros((0, 2), dtype=np.float32))
    assert scores.size == 0 and mask.size == 0


class _Int8PromptEmbedder(_PromptEmbedder):
    variant = "int8"


def test_int8_uses_stricter_thresholds():
    base = ScreenDetector(_PromptEmbedder())
    int8 = ScreenDetector(_Int8PromptEmbedder())
    assert int8.mean_threshold > base.mean_threshold
    assert int8.max_threshold > base.max_threshold
    # Unit vector with a mean_diff of ~0.015: above the fp32 threshold, below the int8 one.
    v = np.array([0.7128, 0.6978], dtype=np.float32)
    _, base_mask = base.evaluate(v)
    _, int8_mask = int8.evaluate(v)
    assert base_mask.tolist() == [True]
    assert int8_mask.tolist() == [False]

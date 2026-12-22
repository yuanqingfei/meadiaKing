"""Pure-Python/Pillow/NumPy processor matching Chinese-CLIP's AutoProcessor.

Allows the packaged ONNX desktop build to run without ``transformers``, ``tokenizers``,
or ``torch`` while producing bit-exact pixel tensors and WordPiece token IDs.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(ch).startswith("C")


def _is_whitespace(ch: str) -> bool:
    if ch in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(ch) == "Zs"


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _is_chinese_char(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


def _convert_to_rgb(image: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            pil = Image.fromarray(arr, mode="L")
        elif arr.ndim == 3 and arr.shape[2] == 1:
            pil = Image.fromarray(arr[..., 0], mode="L")
        elif arr.ndim == 3 and arr.shape[2] == 4:
            pil = Image.fromarray(arr, mode="RGBA")
        else:
            pil = Image.fromarray(arr)
    else:
        pil = image

    has_alpha = "A" in pil.getbands() or pil.info.get("transparency") is not None
    if has_alpha:
        rgba = pil.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return pil.convert("RGB") if pil.mode != "RGB" else pil


def _center_crop(image: Image.Image, crop_w: int, crop_h: int) -> Image.Image:
    orig_w, orig_h = image.size
    left = int((orig_w - crop_w) // 2)
    top = int((orig_h - crop_h) // 2)
    return image.crop((left, top, left + crop_w, top + crop_h))


def _resize_shortest_edge(image: Image.Image, shortest: int, resample: Image.Resampling) -> Image.Image:
    w, h = image.size
    if w <= h:
        new_w = shortest
        new_h = int(shortest * h / w)
    else:
        new_h = shortest
        new_w = int(shortest * w / h)
    return image.resize((new_w, new_h), resample=resample)


class ChineseClipProcessor:
    """Minimal drop-in replacement for HuggingFace's ``ChineseCLIPProcessor``."""

    def __init__(
        self,
        vocab: dict[str, int],
        image_config: dict,
        *,
        do_lower_case: bool = True,
        tokenize_chinese_chars: bool = True,
        max_input_chars_per_word: int = 100,
    ):
        self.vocab = vocab
        self.image_config = dict(image_config)
        self.do_lower_case = do_lower_case
        self.tokenize_chinese_chars = tokenize_chinese_chars
        self.max_input_chars_per_word = max_input_chars_per_word

        self.pad_token_id = vocab.get("[PAD]", 0)
        self.unk_token_id = vocab.get("[UNK]", 100)
        self.cls_token_id = vocab.get("[CLS]", 101)
        self.sep_token_id = vocab.get("[SEP]", 102)

        self.do_resize = bool(self.image_config.get("do_resize", True))
        self.do_center_crop = bool(self.image_config.get("do_center_crop", False))
        self.do_rescale = bool(self.image_config.get("do_rescale", True))
        self.do_normalize = bool(self.image_config.get("do_normalize", True))
        self.rescale_factor = np.float32(self.image_config.get("rescale_factor", 1.0 / 255.0))
        self.resample = Image.Resampling(int(self.image_config.get("resample", 3)))
        self.size = self.image_config.get("size") or {"height": 224, "width": 224}
        self.crop_size = self.image_config.get("crop_size") or {"height": 224, "width": 224}
        mean = self.image_config.get("image_mean", [0.48145466, 0.4578275, 0.40821073])
        std = self.image_config.get("image_std", [0.26862954, 0.26130258, 0.27577711])
        self.image_mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.image_std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "ChineseClipProcessor":
        root = Path(model_dir)
        cfg_path = root / "preprocessor_config.json"
        vocab_path = root / "vocab.txt"
        image_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        vocab: dict[str, int] = {}
        with vocab_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                vocab[line.rstrip("\r\n")] = idx
        return cls(vocab=vocab, image_config=image_cfg)

    def _preprocess_one_image(self, image: Image.Image | np.ndarray) -> np.ndarray:
        im = _convert_to_rgb(image)
        if self.do_resize:
            if "height" in self.size and "width" in self.size:
                im = im.resize((int(self.size["width"]), int(self.size["height"])), resample=self.resample)
            elif "shortest_edge" in self.size:
                im = _resize_shortest_edge(im, int(self.size["shortest_edge"]), self.resample)
        if self.do_center_crop and "height" in self.crop_size and "width" in self.crop_size:
            im = _center_crop(im, int(self.crop_size["width"]), int(self.crop_size["height"]))
        arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)
        if self.do_rescale:
            arr = arr * self.rescale_factor
        if self.do_normalize:
            arr = (arr - self.image_mean) / self.image_std
        return arr

    def preprocess_images(self, images: Iterable[Image.Image | np.ndarray]) -> np.ndarray:
        items = [self._preprocess_one_image(im) for im in images]
        if not items:
            h = int(self.crop_size.get("height", self.size.get("height", 224)))
            w = int(self.crop_size.get("width", self.size.get("width", 224)))
            return np.zeros((0, 3, h, w), dtype=np.float32)
        return np.stack(items, axis=0).astype(np.float32, copy=False)

    def _tokenize_one(self, text: str, max_length: int, truncation: bool) -> list[int]:
        cleaned: list[str] = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control(ch):
                continue
            if _is_whitespace(ch):
                cleaned.append(" ")
            elif self.tokenize_chinese_chars and _is_chinese_char(cp):
                cleaned.extend((" ", ch, " "))
            else:
                cleaned.append(ch)
        s = "".join(cleaned)
        if self.do_lower_case:
            s = s.lower()
            s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")

        basic_tokens: list[str] = []
        for tok in s.strip().split():
            buf: list[str] = []
            for ch in tok:
                if _is_punctuation(ch):
                    if buf:
                        basic_tokens.append("".join(buf))
                        buf = []
                    basic_tokens.append(ch)
                else:
                    buf.append(ch)
            if buf:
                basic_tokens.append("".join(buf))

        wp_ids: list[int] = []
        for tok in basic_tokens:
            if len(tok) > self.max_input_chars_per_word:
                wp_ids.append(self.unk_token_id)
                continue
            start = 0
            sub_ids: list[int] = []
            bad = False
            while start < len(tok):
                end = len(tok)
                cur_id = None
                while start < end:
                    substr = tok[start:end] if start == 0 else "##" + tok[start:end]
                    if substr in self.vocab:
                        cur_id = self.vocab[substr]
                        break
                    end -= 1
                if cur_id is None:
                    bad = True
                    break
                sub_ids.append(cur_id)
                start = end
            if bad:
                wp_ids.append(self.unk_token_id)
            else:
                wp_ids.extend(sub_ids)

        if truncation and max_length >= 2:
            wp_ids = wp_ids[: max_length - 2]
        return [self.cls_token_id] + wp_ids + [self.sep_token_id]

    def tokenize(
        self,
        texts: Iterable[str],
        *,
        max_length: int = 512,
        padding: bool = True,
        truncation: bool = True,
    ) -> dict[str, np.ndarray]:
        seqs = [self._tokenize_one(str(t), max_length=max_length, truncation=truncation) for t in texts]
        if not seqs:
            empty = np.zeros((0, 0), dtype=np.int64)
            return {"input_ids": empty, "attention_mask": empty, "token_type_ids": empty}
        target_len = max(len(s) for s in seqs) if padding else len(seqs[0])
        input_ids = np.full((len(seqs), target_len), self.pad_token_id, dtype=np.int64)
        attention_mask = np.zeros((len(seqs), target_len), dtype=np.int64)
        for i, seq in enumerate(seqs):
            n = min(len(seq), target_len)
            input_ids[i, :n] = seq[:n]
            attention_mask[i, :n] = 1
        token_type_ids = np.zeros_like(input_ids, dtype=np.int64)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }

    def __call__(
        self,
        images=None,
        text=None,
        *,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 512,
        return_tensors: str = "np",
    ) -> dict[str, np.ndarray]:
        if return_tensors not in ("np", None):
            raise ValueError(f"Unsupported return_tensors for ChineseClipProcessor: {return_tensors}")
        out: dict[str, np.ndarray] = {}
        if images is not None:
            if isinstance(images, (Image.Image, np.ndarray)):
                images = [images]
            out["pixel_values"] = self.preprocess_images(images)
        if text is not None:
            if isinstance(text, str):
                text = [text]
            out.update(self.tokenize(text, max_length=max_length, padding=padding, truncation=truncation))
        return out

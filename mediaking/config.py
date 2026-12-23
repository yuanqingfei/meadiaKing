"""Global configuration. Everything lives locally under MEDIAKING_HOME (default ~/.mediaking)."""
from __future__ import annotations

import os
from pathlib import Path

HOME = Path(os.environ.get("MEDIAKING_HOME", Path.home() / ".mediaking")).expanduser()
DEFAULT_DB = HOME / "index.db"
DATA_DIR = HOME / "data"

# Chinese-CLIP understands Chinese queries natively. Any HF CLIP-style model exposing
# get_image_features / get_text_features also works (set MEDIAKING_MODEL).
MODEL_NAME = os.environ.get("MEDIAKING_MODEL", "OFA-Sys/chinese-clip-vit-base-patch16")

# Embedding backend: "torch" (default, existing indexes) or "onnx" (opt-in, see
# scripts/export_onnx.py). Switching backend requires rebuilding the vector index.
EMBED_BACKEND = os.environ.get("MEDIAKING_BACKEND", "torch").strip().lower()
ONNX_DIR = Path(os.environ.get("MEDIAKING_ONNX_DIR", str(HOME / "models" / "onnx"))).expanduser()
# fp32 is the default when ONNX is enabled: exact PyTorch parity and safe screen
# filtering. INT8 is faster/smaller but its screen-gate thresholds are still experimental.
ONNX_VARIANT = os.environ.get("MEDIAKING_ONNX_VARIANT", "fp32").strip().lower()

# Local face detection / recognition models (see mediaking.faces).
FACE_DIR = Path(os.environ.get("MEDIAKING_FACE_DIR", str(HOME / "models" / "face"))).expanduser()

RAW_IMAGE_EXT = {
    ".nef", ".nrw", ".cr3", ".cr2", ".crw", ".raf", ".dng", ".raw",
    ".arw", ".srf", ".sr2", ".orf", ".rw2", ".rwl", ".pef", ".srw",
    ".3fr", ".iiq", ".dcr", ".kdc", ".mrw", ".erf",
}
BROWSER_PREVIEW_EXT = {".heic", ".heif", ".tif", ".tiff"} | RAW_IMAGE_EXT
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp", ".tif", ".tiff", ".avif"} | RAW_IMAGE_EXT
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp", ".webm"}
AUDIO_EXT = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".oga", ".opus",
             ".wma", ".aif", ".aiff", ".amr", ".ac3"}

# Video sampling: one frame every N seconds, capped.
VIDEO_MIN_INTERVAL = 3.0
VIDEO_MAX_FRAMES = 24

# Top-1 CLIP cosine below this is surfaced to the user as "low confidence" (it does NOT
# hide results). Calibrated on the hand-labelled 2014 Camera album (Chinese-CLIP ViT-B/16):
# all 5 absent-topic queries fell below it, while most positive queries were above it.
# Re-calibrate with eval/real_2014 when the model or score normalisation changes.
LOW_CONFIDENCE_SCORE = float(os.environ.get("MEDIAKING_LOW_CONFIDENCE", "0.42"))

# Local OCR (rapidocr, optional extra ``[ocr]``) only runs on screen/document photos.
OCR_MIN_SCORE = float(os.environ.get("MEDIAKING_OCR_MIN_SCORE", "0.5"))
# Set MEDIAKING_AUTO_OCR=0 for a first pass on very large libraries; a later index with
# the default (on) fills the pending screen/document OCR text without re-embedding media.
AUTO_OCR = os.environ.get("MEDIAKING_AUTO_OCR", "1").strip().lower() not in (
    "0", "false", "off", "no", "")

# Search pagination & non-destructive low-relevance divider.
# Filter-only queries (time/place/kind without semantic text) have no hard cap.
SEMANTIC_MAX_RESULTS = int(os.environ.get("MEDIAKING_SEMANTIC_MAX", "1000"))
SEMANTIC_COLLAPSE_POOL = int(os.environ.get("MEDIAKING_COLLAPSE_POOL", "2000"))
LOW_RELEVANCE_DROP = float(os.environ.get("MEDIAKING_LOW_RELEVANCE_DROP", "0.07"))

# Burst / near-duplicate collapsing thresholds (Chinese-CLIP ViT-B/16 image-image cosine).
BURST_FAST_SECONDS = 180.0
BURST_FAST_SIM = 0.86
BURST_WINDOW_SECONDS = 1800.0
BURST_WINDOW_SIM = 0.90
BURST_NODATE_SIM = 0.96

# Optional LAN / Tailscale access & password protection (default: loopback only).
BIND_HOST = os.environ.get("MEDIAKING_HOST", "127.0.0.1").strip() or "127.0.0.1"
ACCESS_PASSWORD = os.environ.get("MEDIAKING_PASSWORD", "")
ALLOW_NO_AUTH = os.environ.get("MEDIAKING_ALLOW_NO_AUTH", "0").strip().lower() in (
    "1", "true", "yes", "on")
ALLOWED_HOSTS = tuple(
    h.strip().lower() for h in os.environ.get("MEDIAKING_ALLOWED_HOSTS", "").split(",") if h.strip()
)

# Background periodic auto-incremental indexing (0 = disabled).
AUTO_INDEX_MINUTES = int(os.environ.get("MEDIAKING_AUTO_INDEX_MINUTES", "0") or "0")
AUTO_INDEX_MIN_FILE_AGE = float(os.environ.get("MEDIAKING_AUTO_INDEX_MIN_FILE_AGE", "5.0"))
MAX_UPLOAD_BYTES = int(os.environ.get("MEDIAKING_MAX_UPLOAD_MB", "4096")) * 1024 * 1024



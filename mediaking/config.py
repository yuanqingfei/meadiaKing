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

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp", ".webm"}

# Video sampling: one frame every N seconds, capped.
VIDEO_MIN_INTERVAL = 3.0
VIDEO_MAX_FRAMES = 24

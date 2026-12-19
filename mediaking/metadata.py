"""Extract capture time, GPS and basic properties from photos (EXIF) and videos (ffprobe)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

try:  # HEIC/HEIF support (iPhone photos)
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:  # pragma: no cover - optional
    pass


@dataclass
class MediaMeta:
    taken_at: datetime | None = None
    time_source: str = "none"  # exif | video | mtime | none
    lat: float | None = None
    lon: float | None = None
    width: int | None = None
    height: int | None = None
    duration: float | None = None
    camera: str | None = None


_EXIF_IFD = 0x8769
_GPS_IFD = 0x8825


def _parse_exif_dt(value) -> datetime | None:
    if not value:
        return None
    s = str(value).strip().strip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M"):
        try:
            return datetime.strptime(s[:19], fmt)
        except ValueError:
            continue
    return None


def _dms_to_deg(dms, ref) -> float | None:
    if not dms or ref is None:
        return None
    try:
        d, m, s = (float(x) for x in dms)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    deg = d + m / 60.0 + s / 3600.0
    if isinstance(ref, bytes):
        ref = ref.decode(errors="ignore")
    if str(ref).strip().upper() in ("S", "W"):
        deg = -deg
    return deg


def read_image_meta(path: Path) -> MediaMeta:
    meta = MediaMeta()
    with Image.open(path) as im:
        meta.width, meta.height = im.size
        exif = im.getexif()
    if exif:
        sub = exif.get_ifd(_EXIF_IFD)
        meta.taken_at = _parse_exif_dt(sub.get(36867) or sub.get(36868) or exif.get(306))
        if meta.taken_at:
            meta.time_source = "exif"
        gps = exif.get_ifd(_GPS_IFD)
        if gps:
            lat = _dms_to_deg(gps.get(2), gps.get(1))
            lon = _dms_to_deg(gps.get(4), gps.get(3))
            if lat is not None and lon is not None and not (lat == 0 and lon == 0):
                meta.lat, meta.lon = lat, lon
        cam = " ".join(str(exif.get(t, "")).strip("\x00 ") for t in (271, 272)).strip()
        meta.camera = cam or None
    return meta


def load_image(path: Path, max_side: int = 512) -> Image.Image:
    """Open an image upright (EXIF orientation applied), RGB, downscaled."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        return im.copy()


_ISO6709 = re.compile(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)")


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def read_video_meta(path: Path) -> MediaMeta:
    meta = MediaMeta()
    if not have_ffmpeg():
        return meta
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        return meta
    info = json.loads(out.stdout or "{}")
    fmt = info.get("format", {})
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    for s in info.get("streams", []):
        if s.get("codec_type") == "video":
            meta.width, meta.height = s.get("width"), s.get("height")
            for k, v in (s.get("tags") or {}).items():
                tags.setdefault(k.lower(), v)
            break
    try:
        meta.duration = float(fmt.get("duration"))
    except (TypeError, ValueError):
        pass
    # Apple stores local time with offset here; prefer it over UTC creation_time.
    ct = tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time")
    if ct:
        try:
            dt = datetime.fromisoformat(ct.replace("Z", "+00:00"))
            if dt.tzinfo is not None and "com.apple.quicktime.creationdate" not in tags:
                dt = dt.astimezone()  # UTC -> local wall clock
            meta.taken_at = dt.replace(tzinfo=None)
            meta.time_source = "video"
        except ValueError:
            pass
    loc = tags.get("com.apple.quicktime.location.iso6709") or tags.get("location") or tags.get("location-eng")
    if loc:
        m = _ISO6709.search(loc)
        if m:
            meta.lat, meta.lon = float(m.group(1)), float(m.group(2))
    model = tags.get("com.apple.quicktime.model") or tags.get("model")
    meta.camera = model
    return meta


def file_mtime_dt(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).astimezone().replace(tzinfo=None)

"""Extract capture time, GPS and basic properties from photos (EXIF) and videos (ffprobe/ffmpeg)."""
from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

from .proc import HIDDEN


def jpeg_frame_filter(width: int) -> str:
    """Convert limited-range video to full-range JPEG before MJPEG encoding."""
    return f"scale={width}:-2:out_range=full,format=yuvj420p"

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
    alt: float | None = None  # metres above sea level, as written by the camera or phone
    width: int | None = None
    height: int | None = None
    duration: float | None = None
    camera: str | None = None
    title: str | None = None
    artist: str | None = None
    album: str | None = None
    place: dict | None = None  # address stored in the file (IPTC / XMP)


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


def _altitude(value, ref=0) -> float | None:
    """GPSAltitude / GPSAltitudeRef in metres; below sea level is negative."""
    try:
        alt = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if isinstance(ref, (bytes, bytearray)):
        ref = ref[0] if ref else 0
    if str(ref).strip() in ("1", "3"):              # 2 / 3: Exif 3.0, relative to the ellipsoid
        alt = -abs(alt)
    return round(alt, 1) if -500 < alt < 100_000 else None      # also drops nan


_IPTC_PLACE = {(2, 101): "country", (2, 95): "province", (2, 90): "city", (2, 92): "village"}
_XMP_PLACE = {"Country": "country", "State": "province", "City": "city", "Location": "village"}
_XMP_TAG = re.compile(r"<(?:photoshop|Iptc4xmpCore):(Country|State|City|Location)>([^<]+)</"
                      r"|\b(?:photoshop|Iptc4xmpCore):(Country|State|City|Location)=\"([^\"]+)\"")


def _embedded_place(im: Image.Image) -> dict | None:
    """Address written by photo tools: XMP first (always Unicode), then IPTC."""
    import html

    from PIL import IptcImagePlugin

    out: dict[str, str] = {}
    xmp = im.info.get("xmp") or im.info.get("XML:com.adobe.xmp") or b""
    text = xmp.decode("utf-8", "replace") if isinstance(xmp, bytes) else str(xmp)
    for m in _XMP_TAG.finditer(text):
        out.setdefault(_XMP_PLACE[m.group(1) or m.group(3)], html.unescape(m.group(2) or m.group(4)).strip())
    try:
        iptc = IptcImagePlugin.getiptcinfo(im) or {}
    except Exception:  # noqa: BLE001 - damaged IPTC must not lose the photo
        iptc = {}
    for tag, key in _IPTC_PLACE.items():
        raw = iptc.get(tag)
        raw = raw[0] if isinstance(raw, list) and raw else raw
        if isinstance(raw, bytes) and key not in out:
            for encoding in ("utf-8", "gb18030"):
                try:
                    out[key] = raw.decode(encoding).strip("\x00 ")
                    break
                except UnicodeDecodeError:
                    continue
    out = {k: v[:100] for k, v in out.items() if v}
    return out or None


def read_embedded_place(path: Path) -> dict | None:
    from .raw_image import is_raw_path

    if is_raw_path(path):
        path.stat()
        return None
    with Image.open(path) as im:
        return _embedded_place(im)


def read_image_meta(path: Path) -> MediaMeta:
    from .raw_image import is_raw_path, read_raw_meta

    if is_raw_path(path):
        return read_raw_meta(path)
    meta = MediaMeta()
    with Image.open(path) as im:
        meta.width, meta.height = im.size
        exif = im.getexif()
        try:
            meta.place = _embedded_place(im)
        except Exception:  # noqa: BLE001
            meta.place = None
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
                meta.alt = _altitude(gps.get(6), gps.get(5))
        cam = " ".join(str(exif.get(t, "")).strip("\x00 ") for t in (271, 272)).strip()
        meta.camera = cam or None
    return meta


def _normalize_to_rgb(im: Image.Image) -> Image.Image:
    if im.mode in ("I;16", "I;16L", "I;16B", "I"):
        import numpy as np

        arr = np.asarray(im, dtype=np.float32)
        if im.mode.startswith("I;16") or float(arr.max() if arr.size else 0.0) > 255.0:
            arr = arr / 256.0
        im8 = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(im8, mode="L").convert("RGB")
    return im.convert("RGB")


def load_image(path: Path, max_side: int = 512) -> Image.Image:
    """Open an image upright (EXIF orientation applied), RGB, downscaled."""
    from .raw_image import is_raw_path, load_raw_image

    if is_raw_path(path):
        return load_raw_image(path, max_side=max_side)
    with Image.open(path) as im:
        # For JPEGs let libjpeg decode at a reduced DCT scale (e.g. 1/4) instead of
        # decoding the full 12 MP image and shrinking afterwards. This is >2x faster
        # and pixel differences after thumbnail() are tiny (mean < 1/255 in our test).
        if im.format == "JPEG":
            im.draft("RGB", (max_side, max_side))
        im = ImageOps.exif_transpose(im)
        im = _normalize_to_rgb(im)
        im.thumbnail((max_side, max_side))
        return im.copy()


_ISO6709 = re.compile(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)?")


# ---------------------------------------------------------------- ffmpeg tools
def _find_tool(name: str, env_var: str) -> str | None:
    override = os.environ.get(env_var)
    if override:
        p = Path(override).expanduser()
        if p.is_file():
            return str(p)
    return shutil.which(name)


@functools.lru_cache(maxsize=1)
def find_ffmpeg() -> str | None:
    """Absolute path to ffmpeg: system PATH, MEDIAKING_FFMPEG, or bundled imageio-ffmpeg.

    ``imageio-ffmpeg`` is a regular dependency and ships a static ffmpeg binary, so video
    indexing works out of the box on a machine without a system FFmpeg installation.
    """
    found = _find_tool("ffmpeg", "MEDIAKING_FFMPEG")
    if found:
        return found
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = None
    if exe and Path(exe).is_file():
        return str(exe)
    return None


@functools.lru_cache(maxsize=1)
def find_ffprobe() -> str | None:
    """ffprobe is optional; without it we fall back to parsing ``ffmpeg -i`` output."""
    found = _find_tool("ffprobe", "MEDIAKING_FFPROBE")
    if found:
        return found
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        sibling = Path(ffmpeg).with_name("ffprobe.exe" if ffmpeg.lower().endswith(".exe") else "ffprobe")
        if sibling.is_file():
            return str(sibling)
    return None


def video_capabilities() -> dict:
    """Small JSON-safe capability block for the Web UI / preflight messages."""
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    return {
        "video_ready": ffmpeg is not None,
        "ffmpeg": ffmpeg is not None,
        "ffprobe": ffprobe is not None,
        "ffmpeg_path": ffmpeg,
        "ffprobe_path": ffprobe,
    }


def have_ffmpeg() -> bool:
    """True when video frames can be decoded (ffprobe is no longer mandatory)."""
    return find_ffmpeg() is not None


_FFMPEG_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_FFMPEG_VIDEO_DIM = re.compile(r"Stream #.*?Video:.*?(?<!\d)(\d{2,5})x(\d{2,5})")
_FFMPEG_TAG_LINE = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*:\s*(.*?)\s*$", re.M)


def _parse_ffmpeg_probe(stderr: str) -> dict:
    """Extract duration / dimensions / tags from ``ffmpeg -hide_banner -i`` stderr.

    This is the ffprobe-less fallback used with the bundled imageio-ffmpeg binary.
    Kept as a pure function so it can be unit-tested without a real video.
    """
    duration = None
    m = _FFMPEG_DURATION.search(stderr or "")
    if m:
        h, min_, sec = m.groups()
        duration = int(h) * 3600 + int(min_) * 60 + float(sec)
    width = height = None
    d = _FFMPEG_VIDEO_DIM.search(stderr or "")
    if d:
        width, height = int(d.group(1)), int(d.group(2))
    tags: dict[str, str] = {}
    for line in _FFMPEG_TAG_LINE.finditer(stderr or ""):
        key, value = line.group(1).lower(), line.group(2).strip()
        if key and value:
            tags.setdefault(key, value)
    return {"duration": duration, "width": width, "height": height, "tags": tags}


def _probe_from_ffprobe_json(info: dict) -> dict:
    fmt = info.get("format") or {}
    tags = {str(k).lower(): str(v) for k, v in (fmt.get("tags") or {}).items() if v is not None}
    width = height = None
    for s in info.get("streams", []) or []:
        if s.get("codec_type") == "video":
            width, height = s.get("width"), s.get("height")
            for k, v in (s.get("tags") or {}).items():
                if v is not None:
                    tags.setdefault(str(k).lower(), str(v))
            break
    try:
        duration = float(fmt.get("duration"))
    except (TypeError, ValueError):
        duration = None
    return {"duration": duration, "width": width, "height": height, "tags": tags}


def _probe_with_ffmpeg(path: Path, ffmpeg: str) -> dict | None:
    out = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-i", str(path)],
        timeout=30, capture_output=True, text=True, encoding="utf-8", errors="replace", **HIDDEN,
    )
    if not out.stderr:
        return None
    return _parse_ffmpeg_probe(out.stderr)


def _apply_video_probe(meta: MediaMeta, info: dict) -> MediaMeta:
    if info.get("width"):
        meta.width, meta.height = info.get("width"), info.get("height")
    if info.get("duration") is not None:
        meta.duration = info["duration"]
    tags = info.get("tags") or {}
    # Apple stores local time with offset here; prefer it over UTC creation_time.
    ct = tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time")
    if ct:
        try:
            dt = datetime.fromisoformat(str(ct).replace("Z", "+00:00"))
            if dt.tzinfo is not None and "com.apple.quicktime.creationdate" not in tags:
                dt = dt.astimezone()  # UTC -> local wall clock
            meta.taken_at = dt.replace(tzinfo=None)
            meta.time_source = "video"
        except ValueError:
            pass
    loc = tags.get("com.apple.quicktime.location.iso6709") or tags.get("location") or tags.get("location-eng")
    if loc:
        m = _ISO6709.search(str(loc))
        if m:
            meta.lat, meta.lon = float(m.group(1)), float(m.group(2))
            meta.alt = _altitude(m.group(3))
    meta.camera = tags.get("com.apple.quicktime.model") or tags.get("model")
    meta.title = tags.get("title") or None
    meta.artist = tags.get("artist") or tags.get("album_artist") or None
    meta.album = tags.get("album") or None
    return meta


def read_video_meta(path: Path) -> MediaMeta:
    meta = MediaMeta()
    info = None
    ffprobe = find_ffprobe()
    if ffprobe:
        try:
            out = subprocess.run(
                [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                timeout=30, capture_output=True, text=True, encoding="utf-8", errors="replace", **HIDDEN,
            )
            if out.returncode == 0:
                info = _probe_from_ffprobe_json(json.loads(out.stdout or "{}"))
        except (OSError, ValueError):
            info = None
    if info is None:
        ffmpeg = find_ffmpeg()
        if ffmpeg:
            try:
                info = _probe_with_ffmpeg(path, ffmpeg)
            except OSError:
                info = None
    if info is None:
        return meta
    return _apply_video_probe(meta, info)


def read_audio_meta(path: Path) -> MediaMeta:
    """Probe an audio file with ffprobe/ffmpeg and read duration / time / ID3-like tags."""
    meta = read_video_meta(path)
    if meta.time_source == "video":
        meta.time_source = "audio"
    return meta


def file_mtime_dt(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).astimezone().replace(tzinfo=None)

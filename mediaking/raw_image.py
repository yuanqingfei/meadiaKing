"""Camera RAW ("电子底片") decoding and metadata extraction.

Supports Nikon (.nef/.nrw), Canon (.cr3/.cr2/.crw), Fujifilm (.raf), Adobe/Ricoh (.dng),
Sony (.arw/.srf/.sr2), Olympus (.orf), Panasonic (.rw2/.rwl), Pentax (.pef), Samsung (.srw),
Hasselblad (.3fr), Phase One (.iiq), and generic .raw files.

Uses ``rawpy`` (LibRaw) for fast embedded JPEG preview extraction and full demosaic fallback,
plus pure-Python parsers for Fujifilm RAF embedded JPEGs and Canon CR3 ISO-BMFF EXIF boxes.
"""
from __future__ import annotations

import io
import struct
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from . import config
from .metadata import _altitude

_CANON_CR3_UUID = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")
_EXIF_IFD = 0x8769
_GPS_IFD = 0x8825


def is_raw_path(path: Path) -> bool:
    return path.suffix.lower() in config.RAW_IMAGE_EXT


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


def _apply_exif_obj(meta, exif) -> None:
    if not exif:
        return
    try:
        sub = exif.get_ifd(_EXIF_IFD) or {}
    except Exception:
        sub = {}
    if meta.taken_at is None:
        dt = _parse_exif_dt(sub.get(36867) or sub.get(36868) or exif.get(36867) or exif.get(36868) or exif.get(306))
        if dt:
            meta.taken_at = dt
            meta.time_source = "exif"
    try:
        gps = exif.get_ifd(_GPS_IFD) or {}
    except Exception:
        gps = {}
    if meta.lat is None and gps:
        lat = _dms_to_deg(gps.get(2), gps.get(1))
        lon = _dms_to_deg(gps.get(4), gps.get(3))
        if lat is not None and lon is not None and not (lat == 0 and lon == 0):
            meta.lat, meta.lon = lat, lon
            meta.alt = _altitude(gps.get(6), gps.get(5))
    if not meta.camera:
        cam = " ".join(str(exif.get(t, "")).strip("\x00 ") for t in (271, 272)).strip()
        if cam:
            meta.camera = cam


def _extract_raf_jpeg_bytes(data: bytes) -> bytes | None:
    """Extract embedded full-size JPEG bytes from a Fujifilm RAF header."""
    if len(data) < 92 or data[:16] != b"FUJIFILMCCD-RAW ":
        return None
    jpeg_offset, jpeg_len = struct.unpack(">II", data[84:92])
    if jpeg_offset <= 0 or jpeg_len <= 0 or jpeg_offset + jpeg_len > len(data):
        return None
    blob = data[jpeg_offset:jpeg_offset + jpeg_len]
    return blob if blob.startswith(b"\xff\xd8") else None


def _iter_bmff_boxes(data: bytes, start: int = 0, end: int | None = None):
    limit = len(data) if end is None else min(len(data), end)
    pos = start
    while pos + 8 <= limit:
        size, btype = struct.unpack(">I4s", data[pos:pos + 8])
        hdr = 8
        if size == 1:
            if pos + 16 > limit:
                break
            size = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
            hdr = 16
        elif size == 0:
            size = limit - pos
        if size < hdr or pos + size > limit:
            break
        yield btype, pos + hdr, pos + size
        pos += size


def _load_tiff_ifd(payload: bytes):
    exif = Image.Exif()
    if payload.startswith((b"II*\x00", b"MM\x00*")):
        exif.load(b"Exif\x00\x00" + payload)
    else:
        exif.load(payload)
    return exif


def _parse_cr3_exif_and_dims(path: Path) -> tuple[dict, tuple[int, int] | None]:
    """Parse Canon CR3 ISO-BMFF ``moov``/``uuid`` (CMT1/CMT2/CMT4) EXIF and dimensions."""
    info: dict = {}
    dims: tuple[int, int] | None = None
    try:
        # Canon CR3 metadata lives in ``moov`` near the start (read capped slice first, fallback full).
        file_size = path.stat().st_size
        with path.open("rb") as f:
            head = f.read(min(file_size, 8 * 1024 * 1024))
    except OSError:
        return info, dims

    for btype, start, end in _iter_bmff_boxes(head):
        if btype != b"moov":
            continue
        for ctype, cstart, cend in _iter_bmff_boxes(head, start, end):
            if ctype == b"uuid" and cend - cstart >= 16 and head[cstart:cstart + 16] == _CANON_CR3_UUID:
                for sub_t, sstart, send in _iter_bmff_boxes(head, cstart + 16, cend):
                    payload = head[sstart:send]
                    try:
                        if sub_t == b"CMT1":
                            info["cmt1"] = _load_tiff_ifd(payload)
                        elif sub_t == b"CMT2":
                            info["cmt2"] = _load_tiff_ifd(payload)
                        elif sub_t == b"CMT4":
                            info["cmt4"] = _load_tiff_ifd(payload)
                    except Exception:
                        continue
            elif ctype == b"trak" and dims is None:
                for ttype, tstart, tend in _iter_bmff_boxes(head, cstart, cend):
                    if ttype != b"tkhd":
                        continue
                    tkhd = head[tstart:tend]
                    if len(tkhd) >= 84:
                        ver = tkhd[0]
                        off = 88 if ver == 1 else 76
                        if off + 8 <= len(tkhd):
                            w_fp, h_fp = struct.unpack(">II", tkhd[off:off + 8])
                            w, h = w_fp >> 16, h_fp >> 16
                            if w > 0 and h > 0:
                                dims = (w, h)
    return info, dims


def _extract_embedded_jpeg_fallback(path: Path) -> Image.Image | None:
    """Best-effort JPEG preview extraction when LibRaw/Pillow cannot open a container."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if path.suffix.lower() == ".raf":
        blob = _extract_raf_jpeg_bytes(data)
        if blob:
            try:
                with Image.open(io.BytesIO(blob)) as im:
                    return ImageOps.exif_transpose(im).convert("RGB").copy()
            except Exception:
                pass
    # Scan for embedded JPEG previews and pick the largest decodable one.
    best: Image.Image | None = None
    best_area = 0
    pos = 0
    while True:
        s = data.find(b"\xff\xd8\xff", pos)
        if s < 0:
            break
        e = data.find(b"\xff\xd9", s + 3)
        if e < 0:
            break
        blob = data[s:e + 2]
        pos = e + 2
        if len(blob) < 512:
            continue
        try:
            with Image.open(io.BytesIO(blob)) as im:
                area = im.width * im.height
                if area > best_area:
                    best = ImageOps.exif_transpose(im).convert("RGB").copy()
                    best_area = area
        except Exception:
            continue
    return best


def _apply_flip(im: Image.Image, flip: int) -> Image.Image:
    # LibRaw flip values: 3=180, 5=90 CCW, 6=90 CW.
    if flip == 3:
        return im.rotate(180, expand=True)
    if flip == 5:
        return im.rotate(90, expand=True)
    if flip == 6:
        return im.rotate(-90, expand=True)
    return im


def read_raw_meta(path: Path):
    """Extract capture timestamp, GPS, camera, and dimensions from a camera RAW file."""
    from .metadata import MediaMeta

    meta = MediaMeta()
    ext = path.suffix.lower()

    if ext == ".cr3":
        cr3_info, dims = _parse_cr3_exif_and_dims(path)
        if dims:
            meta.width, meta.height = dims
        if "cmt1" in cr3_info:
            _apply_exif_obj(meta, cr3_info["cmt1"])
        if "cmt2" in cr3_info:
            cmt2 = cr3_info["cmt2"]
            if meta.taken_at is None:
                dt = _parse_exif_dt(cmt2.get(36867) or cmt2.get(36868) or cmt2.get(306))
                if dt:
                    meta.taken_at = dt
                    meta.time_source = "exif"
        if "cmt4" in cr3_info and meta.lat is None:
            gps = cr3_info["cmt4"]
            lat = _dms_to_deg(gps.get(2), gps.get(1))
            lon = _dms_to_deg(gps.get(4), gps.get(3))
            if lat is not None and lon is not None and not (lat == 0 and lon == 0):
                meta.lat, meta.lon = lat, lon
                meta.alt = _altitude(gps.get(6), gps.get(5))
    elif ext == ".raf":
        try:
            blob = _extract_raf_jpeg_bytes(path.read_bytes())
            if blob:
                with Image.open(io.BytesIO(blob)) as im:
                    meta.width, meta.height = im.size
                    _apply_exif_obj(meta, im.getexif())
        except Exception:
            pass
    else:
        try:
            with Image.open(path) as im:
                meta.width, meta.height = im.size
                _apply_exif_obj(meta, im.getexif())
        except Exception:
            pass

    if meta.width is None or meta.height is None:
        try:
            import rawpy

            with rawpy.imread(str(path)) as raw:
                meta.width = int(raw.sizes.width)
                meta.height = int(raw.sizes.height)
        except Exception:
            pass
    return meta


def load_raw_image(path: Path, max_side: int = 512) -> Image.Image:
    """Decode a camera RAW file upright to RGB, downscaled to ``max_side``."""
    try:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            im: Image.Image | None = None
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    with Image.open(io.BytesIO(thumb.data)) as tim:
                        has_orient = bool(tim.getexif().get(274))
                        cand = ImageOps.exif_transpose(tim).convert("RGB")
                        if not has_orient and getattr(raw.sizes, "flip", 0):
                            cand = _apply_flip(cand, int(raw.sizes.flip))
                        if max(cand.size) >= min(max_side, 512):
                            im = cand.copy()
                elif thumb.format == rawpy.ThumbFormat.BITMAP:
                    cand = Image.fromarray(thumb.data).convert("RGB")
                    if getattr(raw.sizes, "flip", 0):
                        cand = _apply_flip(cand, int(raw.sizes.flip))
                    if max(cand.size) >= min(max_side, 512):
                        im = cand.copy()
            except Exception:
                im = None

            if im is None:
                rgb = raw.postprocess(
                    use_camera_wb=True,
                    half_size=(max_side <= 1600),
                    no_auto_bright=False,
                    output_bps=8,
                )
                im = Image.fromarray(rgb).convert("RGB")
            im.thumbnail((max_side, max_side))
            return im.copy()
    except Exception:
        pass

    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side))
            return im.copy()
    except Exception:
        pass

    fallback = _extract_embedded_jpeg_fallback(path)
    if fallback is not None:
        fallback.thumbnail((max_side, max_side))
        return fallback
    raise RuntimeError(f"无法解码 RAW 图片：{path}")

"""Tests for DSLR RAW formats, 16-bit lossless PNG tone scaling, AC3/AVIF discovery, and high-res previews."""
from __future__ import annotations

import io
import struct
import threading
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from mediaking import config
from mediaking.db import DB
from mediaking.indexer import iter_media
from mediaking.metadata import load_image, read_image_meta
from mediaking.raw_image import _extract_raf_jpeg_bytes, _parse_cr3_exif_and_dims
from mediaking.server import create_server


def _make_exif_jpeg_bytes(dt_str: str = "2024:06:15 14:30:00", make: str = "NIKON", model: str = "Z8") -> bytes:
    im = Image.new("RGB", (320, 240), (40, 120, 200))
    exif = Image.Exif()
    exif[271] = make
    exif[272] = model
    exif[306] = dt_str
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif.tobytes(), quality=90)
    return buf.getvalue()


def _box(btype: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), btype) + payload


def test_iter_media_recognizes_raw_avif_and_ac3(tmp_path: Path):
    expected_photos = [".nef", ".cr3", ".cr2", ".crw", ".raf", ".dng", ".raw", ".arw", ".orf", ".rw2", ".pef", ".avif"]
    for i, ext in enumerate(expected_photos):
        (tmp_path / f"img_{i}{ext}").write_bytes(b"x")
    (tmp_path / "track.ac3").write_bytes(b"x")
    found = {p.suffix.lower(): k for p, k in iter_media(tmp_path)}
    for ext in expected_photos:
        assert found.get(ext) == "photo", ext
    assert found.get(".ac3") == "audio"
    for ext in (".nef", ".cr3", ".raf", ".dng", ".heic", ".tiff"):
        assert ext in config.BROWSER_PREVIEW_EXT


def test_tiff_based_nef_exif_and_load_image(tmp_path: Path):
    path = tmp_path / "DSC_0001.NEF"
    im = Image.new("RGB", (640, 480), (120, 90, 60))
    exif = Image.Exif()
    exif[271] = "NIKON CORPORATION"
    exif[272] = "NIKON Z6_2"
    exif[306] = "2024:08:20 18:15:00"
    im.save(path, "TIFF", exif=exif.tobytes())

    meta = read_image_meta(path)
    assert meta.taken_at == datetime(2024, 8, 20, 18, 15, 0)
    assert meta.time_source == "exif"
    assert meta.camera == "NIKON CORPORATION NIKON Z6_2"
    assert (meta.width, meta.height) == (640, 480)

    loaded = load_image(path, max_side=320)
    assert loaded.mode == "RGB"
    assert max(loaded.size) == 320


def test_fujifilm_raf_header_and_fallback_decode(tmp_path: Path):
    jpeg_blob = _make_exif_jpeg_bytes("2023:11:02 09:05:10", "FUJIFILM", "X-T5")
    hdr = bytearray(128)
    hdr[0:16] = b"FUJIFILMCCD-RAW "
    struct.pack_into(">II", hdr, 84, len(hdr), len(jpeg_blob))
    raf = tmp_path / "DSCF1000.RAF"
    raf.write_bytes(bytes(hdr) + jpeg_blob)

    assert _extract_raf_jpeg_bytes(raf.read_bytes()) == jpeg_blob
    meta = read_image_meta(raf)
    assert meta.taken_at == datetime(2023, 11, 2, 9, 5, 10)
    assert meta.camera == "FUJIFILM X-T5"
    assert (meta.width, meta.height) == (320, 240)

    loaded = load_image(raf, max_side=200)
    assert loaded.mode == "RGB"
    assert max(loaded.size) == 200


def test_canon_cr3_bmff_exif_and_dims(tmp_path: Path):
    cmt1_exif = Image.Exif()
    cmt1_exif[271] = "Canon"
    cmt1_exif[272] = "EOS R6 Mark II"
    cmt1_raw = cmt1_exif.tobytes()[6:]  # strip "Exif\x00\x00" to get TIFF payload

    cmt2_exif = Image.Exif()
    cmt2_exif[36867] = "2025:01:05 16:40:22"
    cmt2_raw = cmt2_exif.tobytes()[6:]

    uuid_payload = (
        bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")
        + _box(b"CMT1", cmt1_raw)
        + _box(b"CMT2", cmt2_raw)
    )
    tkhd = bytearray(92)
    tkhd[0] = 0
    struct.pack_into(">II", tkhd, 76, 6000 << 16, 4000 << 16)
    moov = _box(b"moov", _box(b"uuid", uuid_payload) + _box(b"trak", _box(b"tkhd", bytes(tkhd))))
    cr3 = tmp_path / "IMG_1234.CR3"
    cr3.write_bytes(_box(b"ftyp", b"crx \x00\x00\x00\x01") + moov)

    info, dims = _parse_cr3_exif_and_dims(cr3)
    assert dims == (6000, 4000)
    assert "cmt1" in info and "cmt2" in info

    meta = read_image_meta(cr3)
    assert meta.taken_at == datetime(2025, 1, 5, 16, 40, 22)
    assert meta.camera == "Canon EOS R6 Mark II"
    assert (meta.width, meta.height) == (6000, 4000)


def test_16bit_png_tone_preservation(tmp_path: Path):
    arr = np.full((64, 64), 32768, dtype=np.uint16)  # mid-gray in 16-bit
    path = tmp_path / "lossless16.png"
    Image.fromarray(arr).save(path)

    loaded = load_image(path, max_side=128)
    mean_val = float(np.asarray(loaded).mean())
    assert 115.0 <= mean_val <= 140.0, f"16-bit mid-gray blew out to {mean_val}"


def test_thumb_endpoint_supports_1600px_preview(tmp_path: Path):
    im_path = tmp_path / "big.dng"
    Image.new("RGB", (1800, 1200), (90, 150, 210)).save(im_path, "TIFF")
    db_path = tmp_path / "index.db"
    db = DB(db_path)
    mid = db.upsert_media(
        {"path": str(im_path), "kind": "photo", "mtime": 1.0, "size": 100,
         "taken_at": "2024-05-01T10:00:00", "time_source": "exif"},
        [],
    )
    db.commit()
    db.conn.close()

    srv = create_server(db_path=db_path, port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/api/thumb/{mid}?size=1600"
        with urllib.request.urlopen(url, timeout=10) as resp:
            assert resp.status == 200
            raw = resp.read()
        with Image.open(io.BytesIO(raw)) as out:
            assert max(out.size) == 1600
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)

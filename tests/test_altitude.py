from __future__ import annotations

import io
import zipfile
from xml.etree import ElementTree

import piexif
import pytest
from PIL import Image

from mediaking import place_report
from mediaking.db import DB
from mediaking.metadata import MediaMeta, _altitude, _apply_video_probe, read_image_meta


def photo(path, alt=(12345, 10), ref=0, taken=b"2024:05:06 07:08:09"):
    gps = {piexif.GPSIFD.GPSLatitudeRef: b"N", piexif.GPSIFD.GPSLatitude: ((30, 1), (15, 1), (0, 1)),
           piexif.GPSIFD.GPSLongitudeRef: b"E", piexif.GPSIFD.GPSLongitude: ((120, 1), (9, 1), (0, 1))}
    if alt:
        gps |= {piexif.GPSIFD.GPSAltitudeRef: ref, piexif.GPSIFD.GPSAltitude: alt}
    exif = piexif.dump({"Exif": {piexif.ExifIFD.DateTimeOriginal: taken}, "GPS": gps})
    Image.new("RGB", (32, 24)).save(path, exif=exif)
    return path


def test_altitude_from_photo(tmp_path):
    assert read_image_meta(photo(tmp_path / "a.jpg")).alt == 1234.5
    assert read_image_meta(photo(tmp_path / "b.jpg", ref=1, alt=(430, 1))).alt == -430
    assert read_image_meta(photo(tmp_path / "c.jpg", alt=None)).alt is None
    assert read_image_meta(photo(tmp_path / "d.jpg", alt=(0, 0))).alt is None        # "unknown" on some phones


@pytest.mark.parametrize("value", [None, "x", float("nan"), float("inf"), 4e9])
def test_nonsense_is_dropped(value):
    assert _altitude(value) is None


@pytest.mark.parametrize("text,alt", [("+30.2500+120.1500+012.345/", 12.3), ("+30.2500+120.1500/", None),
                                      ("+30.25+120.15-003.0CRSWGS_84/", -3)])
def test_altitude_from_video(text, alt):
    meta = _apply_video_probe(MediaMeta(), {"tags": {"com.apple.quicktime.location.iso6709": text}})
    assert (meta.lat, meta.lon, meta.alt) == (30.25, 120.15, alt)


def test_older_index_is_completed_and_exported(tmp_path):
    path = tmp_path / "index.db"
    db = DB(path)
    for name, alt in (("late.jpg", (88, 1)), ("early.jpg", None)):
        file = photo(tmp_path / name, alt=alt)
        db.upsert_media(dict(path=str(file), kind="photo", mtime=1, size=1, lat=30.25, lon=120.15, place_source="none",
                             time_source="exif", taken_at=f"202{4 if name[0] == 'l' else 3}-05-06T07:08:09"), [])
    db.upsert_media(dict(path=str(tmp_path / "unplugged.jpg"), kind="photo", mtime=1, size=1, lat=1.0, lon=2.0,
                         place_source="none", taken_at="2025-01-01T00:00:00"), [])
    db.upsert_media(dict(path=str(tmp_path / "nogps.jpg"), kind="photo", mtime=1, size=1, place_source="none",
                         taken_at="2025-01-01T00:00:00"), [])
    db.commit()
    db.conn.close()
    stats = place_report.backfill(path)
    assert (stats["altitudes"], stats["missing"]) == (1, 1)
    db = DB(path)
    assert place_report.altitude_pending(db) == 1            # only the unplugged one is tried again
    db.conn.close()

    out = io.BytesIO()
    place_report.export(path, out)
    book = zipfile.ZipFile(out)
    names = [e.get("name") for e in ElementTree.fromstring(book.read("xl/workbook.xml")).iter() if e.tag.endswith("}sheet")]
    assert names[1] == "GPS（WGS84）"
    rows = [["".join(c.itertext()) for c in row] for row in ElementTree.fromstring(
        book.read("xl/worksheets/sheet2.xml")).iter() if row.tag.endswith("}row")]
    assert rows[0][:4] == ["时间点", "纬度（WGS84）", "经度（WGS84）", "海拔（米）"]
    assert [r[:5] for r in rows[1:]] == [["20230506:07:08:09", "30.25", "120.15", "", "early.jpg"],
                                         ["20240506:07:08:09", "30.25", "120.15", "88.0", "late.jpg"],
                                         ["20250101:00:00:00", "1.0", "2.0", "", "unplugged.jpg"]]
    assert all(len(h) == len(w) for h, w in ((place_report.HEADER, place_report.WIDTHS),
                                             (place_report.GPS_HEADER, place_report.GPS_WIDTHS)))

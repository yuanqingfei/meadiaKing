"""Offline addresses: border lookup, embedded addresses, search, upgrade backfill, statistics and Excel."""
from __future__ import annotations

import io
import json
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from PIL import Image

from mediaking import place_report
from mediaking.db import DB
from mediaking.metadata import read_image_meta
from mediaking.places import COLUMNS, aliases, full_address, get_places, index_names, resolve
from mediaking.query import parse_query
from mediaking.server import create_server
from mediaking.xlsx import write_xlsx


class _City:
    display, name_en, country = "Cochrane", "Cochrane", "CA"


class _Gaz:
    def __init__(self, *args, km=77.0):
        self.km = km

    def nearest(self, lat, lon):
        return _City, self.km

    def find_in_text(self, text):
        return []


@pytest.mark.parametrize("lat,lon,province,city,district,township,village", [
    (31.92730059, 119.74928794, "江苏省", "镇江", "丹阳市", "吕城镇", "化龙村"),        # a user's real photo
    (30.4190, 120.3000, "浙江省", "杭州", "临平区", "南苑街道", None),                # created in 2021
    (33.2600, 103.9180, "四川省", "阿坝藏族羌族自治州", "九寨沟县", None, None),
    (18.2300, 109.6400, "海南省", "三亚", "吉阳区", "亚龙湾街道", None),
    (39.9163, 116.3972, "北京市", "北京", "东城区", None, None),
    (30.3600, 113.4400, "湖北省", "仙桃", "仙桃市", None, None),                      # no prefecture level
    (22.9200, 113.8900, "广东省", "东莞", None, "大朗镇", None),                      # no district level
    (22.2819, 114.1580, "香港", "香港", "中西区", None, None),
    (22.1975, 113.5409, "澳门", "澳门", "花王堂区", None, None),
    (25.0340, 121.5645, "台湾", "台北", "信义区", None, None),
])
def test_border_lookup(lat, lon, province, city, district, township, village):
    p = resolve(lat, lon, None, _Gaz())
    assert (p["province"], p["city"], p["district"]) == (province, city, district)
    assert p["place_source"] == "boundary"
    if township:
        assert p["township"] == township
    if village:
        assert p["village"] == village


def test_points_abroad_use_nearest_town_and_say_when_it_is_far():
    assert get_places().lookup(21.525, 107.965) is None              # Móng Cái, 2 km across the border
    far = resolve(47.2000, -110.5000, None, _Gaz())
    assert far["place_source"] == "near" and full_address(far) == "Cochrane附近"
    assert resolve(43.6, -79.4, None, _Gaz(km=2))["place_source"] == "city"             # on Lake Ontario
    assert resolve(42.3314, -83.0458, None, _Gaz(km=2))["place_source"] == "city"      # Detroit, not Windsor


def test_embedded_address_only_fills_what_borders_cannot():
    stored = {"country": "中国", "province": "Jiangsu", "city": "Danyang", "village": "Hualongcun"}
    assert resolve(31.92730059, 119.74928794, stored, _Gaz())["village"] == "化龙村"
    p = resolve(None, None, stored, _Gaz())
    assert (p["city"], p["village"], p["place_source"]) == ("Danyang", "Hualongcun", "embedded")
    assert full_address(p) == "Danyang, Jiangsu（Hualongcun）"
    assert resolve(None, None, None, _Gaz())["place_source"] == "none"


def _jpeg_with_xmp(path: Path) -> None:
    xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           '<rdf:Description xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" photoshop:City="丹阳" '
           'xmlns:Iptc4xmpCore="http://iptc.org/std/Iptc4xmpCore/1.0/xmlns/"><photoshop:State>江苏 &amp; 上海</photoshop:State>'
           '<Iptc4xmpCore:Location>化龙村</Iptc4xmpCore:Location></rdf:Description></rdf:RDF></x:xmpmeta>')
    Image.new("RGB", (60, 40), "green").save(path, xmp=xmp.encode())


def _jpeg_with_iptc(path: Path, encoding: str) -> None:
    def record(tag, text):
        raw = text.encode(encoding)
        return bytes([0x1C, 2, tag]) + len(raw).to_bytes(2, "big") + raw

    iptc = record(90, "丹阳") + record(95, "江苏") + record(92, "化龙村")
    block = b"8BIM" + (0x0404).to_bytes(2, "big") + b"\x00\x00" + len(iptc).to_bytes(4, "big") + iptc
    block += b"\x00" * (len(iptc) % 2)
    app13 = b"Photoshop 3.0\x00" + block
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), "green").save(buf, "JPEG")
    raw = buf.getvalue()
    path.write_bytes(raw[:2] + b"\xff\xed" + (len(app13) + 2).to_bytes(2, "big") + app13 + raw[2:])


def test_reads_addresses_saved_by_photo_tools(tmp_path):
    _jpeg_with_xmp(tmp_path / "xmp.jpg")
    assert read_image_meta(tmp_path / "xmp.jpg").place == {"city": "丹阳", "province": "江苏 & 上海", "village": "化龙村"}
    for encoding in ("utf-8", "gb18030"):
        _jpeg_with_iptc(tmp_path / "iptc.jpg", encoding)
        assert read_image_meta(tmp_path / "iptc.jpg").place == {"city": "丹阳", "province": "江苏", "village": "化龙村"}


def test_ordinary_words_are_not_read_as_places():
    assert aliases("district", "朝阳区") == {"朝阳区"}
    assert aliases("district", "武陵源区") == {"武陵源区", "武陵源"}
    assert aliases("city", "杭州") == {"杭州", "杭州市"}
    assert aliases("province", "广西壮族自治区") == {"广西壮族自治区", "广西"}
    assert aliases("village", "花园") == set()


def _library() -> list[dict]:
    points = [(31.92730059, 119.74928794), (30.2590, 120.1500), (39.93, 116.45), (31.2400, 121.4990)]
    return [{**resolve(la, lo, None, _Gaz()), "id": i, "kind": "photo", "taken_at": None, "lat": la, "lon": lo}
            for i, (la, lo) in enumerate(points)]


@pytest.mark.parametrize("text,ids,semantic", [
    ("江苏的照片", [0], ""), ("丹阳", [0], ""), ("江苏丹阳的农田", [0], "农田"), ("化龙村", [0], ""),
    ("杭州和上海", [1, 3], ""), ("浙江丹阳", [], ""), ("朝阳区", [2], ""), ("朝阳", [0, 1, 2, 3], "朝阳"),
    ("西湖区的荷花", [1], "荷花"),
])
def test_search_by_any_address_level(text, ids, semantic):
    media = _library()
    q = parse_query(text, place_names=index_names(media))
    assert [m["id"] for m in media if q.match(m)] == ids
    assert q.semantic == semantic


def _old_index(tmp_path: Path) -> Path:
    db = DB(tmp_path / "index.db")
    _jpeg_with_xmp(tmp_path / "tagged.jpg")
    Image.new("RGB", (60, 40)).save(tmp_path / "plain.jpg")

    def add(name, lat=None, lon=None, city=None, kind="photo", **extra):
        db.upsert_media(dict(path=str(tmp_path / name), kind=kind, mtime=1.0, size=1, taken_at="2024-05-01T10:00:00",
                             time_source="exif", lat=lat, lon=lon, city=city, **extra), [(0.0, np.ones(2, np.float32))])

    add("field.jpg", 31.92730059, 119.74928794, "常州")          # v0.6 put it 26 km away
    add("tagged.jpg")
    add("plain.jpg")
    add("=1+1 & <b>.jpg", 30.2590, 120.1500, "杭州")
    add("unplugged.jpg")
    add("song.mp3", kind="audio")
    add("screen.png", 30.2590, 120.1500, "杭州", is_screen=1)
    db.commit()
    db.conn.close()
    return tmp_path / "index.db"


def test_upgrade_backfills_addresses_and_serves_statistics_and_excel(tmp_path, monkeypatch):
    import mediaking.geo as geo

    monkeypatch.setattr(geo, "Gazetteer", _Gaz)
    path = _old_index(tmp_path)
    srv = create_server(db_path=path, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert srv.service.fill_places()["kind"] == "places"
        deadline = time.time() + 20
        while srv.service.outstanding_jobs():
            assert time.time() < deadline
            time.sleep(0.02)
        assert srv.service.current_job()["stats"] == {"processed": 5, "located": 4, "missing": 4, "altitudes": 0}
        data = json.loads(urllib.request.urlopen(base + "/api/places", timeout=10).read())
        assert (data["total"], data["with_gps"], data["with_place"], data["pending"]) == (5, 2, 3, 1)
        assert {r["district"] for r in data["regions"]} == {"丹阳市", "西湖区", None}
        assert data["folders"] == [{"path": str(tmp_path), "count": 5}]
        with urllib.request.urlopen(base + "/api/places/export.xlsx?located=1", timeout=10) as resp:
            assert "attachment" in resp.headers["Content-Disposition"]
            book = zipfile.ZipFile(io.BytesIO(resp.read()))
        for name in book.namelist():
            ElementTree.fromstring(book.read(name))
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
        texts = [e.text for e in sheet.iter() if e.tag.endswith("}t")]
        assert "江苏省镇江市丹阳市吕城镇（化龙村附近）" in texts and "=1+1 & <b>.jpg" in texts
        assert "plain.jpg" not in texts and not any(e.tag.endswith("}f") for e in sheet.iter())
    finally:
        srv.shutdown()
        srv.server_close()
    assert srv.service.fill_places() is not None                  # the unplugged file is tried again later


def test_long_tables_continue_on_another_sheet(tmp_path, monkeypatch):
    import mediaking.xlsx as xlsx

    monkeypatch.setattr(xlsx, "MAX_ROWS", 3)
    write_xlsx(tmp_path / "a.xlsx", [("清单", ("n",), (8,), ((i,) for i in range(7)))])
    book = zipfile.ZipFile(tmp_path / "a.xlsx")
    names = [s.get("name") for s in ElementTree.fromstring(book.read("xl/workbook.xml")).iter() if s.tag.endswith("}sheet")]
    assert names == ["清单", "清单 (2)", "清单 (3)"]


def test_every_place_column_is_stored(tmp_path):
    db = DB(tmp_path / "x.db")
    assert set(COLUMNS) <= {r[1] for r in db.conn.execute("PRAGMA table_info(media)")}
    assert place_report.pending_count(db) == 0
    db.conn.close()

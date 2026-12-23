"""Canadian addresses: real borders, Chinese names, search in both languages, upgrade of older indexes."""
from __future__ import annotations

import pytest
from test_places import _Gaz

from mediaking import place_report
from mediaking.db import DB
from mediaking.places import COLUMNS, full_address, index_names, resolve
from mediaking.query import parse_query

POINTS = {
    "missi": (43.551, -79.586), "etobicoke": (43.643, -79.565), "london": (42.984, -81.246),
    "tobermory": (45.253, -81.665), "montreal": (45.508, -73.554), "louise": (51.425, -116.177),
    "halifax": (44.648, -63.575), "hull": (45.430, -75.710),
}


@pytest.mark.parametrize("key,province,city,district,township,village", [
    ("missi", "安大略省", "密西沙加", "皮尔地区", None, "Port Credit"),
    ("etobicoke", "安大略省", "多伦多", None, "怡陶碧谷", None),
    ("london", "安大略省", "伦敦", None, None, ...),                     # the city is its own "county"
    ("tobermory", "安大略省", "Northern Bruce Peninsula", "Bruce County", "Tobermory", None),
    ("montreal", "魁北克省", "蒙特利尔", None, "Ville-Marie", ...),
    ("louise", "阿尔伯塔省", "班夫国家公园", None, None, "Lake Louise"),
    ("halifax", "新斯科舍省", "哈利法克斯", None, "Downtown Halifax", ...),
    ("hull", "魁北克省", "加蒂诺", None, "Hull", None),                   # not Ottawa's market across the river
])
def test_borders(key, province, city, district, township, village):
    p = resolve(*POINTS[key], None, _Gaz())
    assert (p["country"], p["place_source"]) == ("CA", "boundary")
    assert (p["province"], p["city"], p["district"], p["township"]) == (province, city, district, township)
    if village is not ...:
        assert p["village"] == village


@pytest.mark.parametrize("lat,lon", [(42.3314, -83.0458), (42.886, -78.878), (43.085, -79.060), (47.6062, -122.3321)])
def test_the_american_side_is_not_canada(lat, lon):
    assert resolve(lat, lon, None, _Gaz(km=2))["place_source"] == "city"


def test_address_text():
    text = {k: full_address(resolve(*v, None, _Gaz())) for k, v in POINTS.items()}
    assert text["missi"] == "加拿大安大略省密西沙加（Port Credit附近）"
    assert text["etobicoke"] == "加拿大安大略省多伦多怡陶碧谷"
    assert text["tobermory"] == "加拿大安大略省 Northern Bruce Peninsula, Tobermory"
    assert text["hull"] == "加拿大魁北克省加蒂诺 Hull"


@pytest.mark.parametrize("text,keys,semantic", [
    ("安大略的照片", {"missi", "etobicoke", "london", "tobermory"}, ""), ("Ontario", {"missi", "etobicoke", "london", "tobermory"}, ""),
    ("密西沙加", {"missi"}, ""), ("Mississauga 日落", {"missi"}, "日落"), ("Port Credit", {"missi"}, ""), ("Peel Region", {"missi"}, ""),
    ("伦敦", {"london"}, ""), ("安大略伦敦的雪", {"london"}, "雪"), ("Etobicoke", {"etobicoke"}, ""), ("多伦多市", {"etobicoke"}, ""),
    ("Montreal", {"montreal"}, ""), ("满地可", {"montreal"}, ""), ("魁北克", {"montreal", "hull"}, ""),
    ("Banff National Park", {"louise"}, ""), ("多伦多和蒙特利尔", {"etobicoke", "montreal"}, ""),
])
def test_search_in_chinese_and_english(text, keys, semantic):
    media = [{**resolve(*v, None, _Gaz()), "id": k, "kind": "photo", "taken_at": None, "lat": v[0], "lon": v[1]}
             for k, v in POINTS.items()]
    q = parse_query(text, place_names=index_names(media))
    assert {m["id"] for m in media if q.match(m)} == keys
    assert q.semantic == semantic


def test_ordinary_words_stay_ordinary():
    hope = [{"province": "不列颠哥伦比亚省", "city": "Golden", "district": None, "township": "Downtown", "village": "Beach"}]
    names = index_names(hope)
    assert not {"golden", "downtown", "beach"} & set(names)


def test_older_index_is_upgraded_without_the_photos(tmp_path):
    path = tmp_path / "index.db"
    db = DB(path)
    for name, (lat, lon), city, country in (("a", POINTS["london"], "伦敦", "CA"), ("b", (42.886, -78.878), "Buffalo", "US")):
        db.upsert_media(dict(path=f"/unplugged/{name}.jpg", kind="photo", mtime=1, size=1, lat=lat, lon=lon, alt_read=1,
                             taken_at="2024-01-01T00:00:00", city=city, country=country, place_source="city"), [])
    db.commit()
    assert place_report.canada_pending(db) == 2
    db.conn.close()
    assert place_report.backfill(path)["processed"] == 1
    db = DB(path)
    a, b = db.conn.execute(f"SELECT {','.join(COLUMNS)} FROM media ORDER BY path").fetchall()
    assert (a["province"], a["city"], a["city_en"], a["place_source"]) == ("安大略省", "伦敦", "London", "boundary")
    assert (b["city"], b["place_source"]) == ("Buffalo", "city")
    assert place_report.canada_pending(db) == 0                      # not asked again at every start
    db.conn.close()

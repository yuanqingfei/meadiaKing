"""Fast tests for the query parser (no model needed; gazetteer tests download GeoNames once)."""
from datetime import datetime

import pytest

from mediaking.query import cn2int, parse_query

NOW = datetime(2026, 12, 19, 12, 0)


def test_cn2int():
    assert cn2int("三") == 3
    assert cn2int("十") == 10
    assert cn2int("十二") == 12
    assert cn2int("二十") == 20
    assert cn2int("两") == 2
    assert cn2int("12") == 12


def test_relative_years():
    q = parse_query("三年前吃火锅", now=NOW)
    assert q.ranges == [(datetime(2023, 1, 1), datetime(2024, 1, 1))]
    assert q.semantic == "吃火锅"


def test_relative_days():
    cases = {
        "昨天的照片": (datetime(2026, 12, 18), datetime(2026, 12, 19)),
        "今天拍的照片": (datetime(2026, 12, 19), datetime(2026, 12, 20)),
        "前天拍的照片": (datetime(2026, 12, 17), datetime(2026, 12, 18)),
        "两天前的照片": (datetime(2026, 12, 17), datetime(2026, 12, 18)),
        "3天前的照片": (datetime(2026, 12, 16), datetime(2026, 12, 17)),
    }
    for text, (start, end) in cases.items():
        q = parse_query(text, now=NOW)
        assert q.ranges == [(start, end)], text
        assert q.semantic == "", text


def test_last_summer_video():
    q = parse_query("去年夏天在海边的视频", now=NOW)
    assert q.kind == "video"
    assert q.months == {6, 7, 8}
    assert q.ranges[0][0].year == 2025
    assert q.semantic == "海边"


def test_spring_festival_window():
    q = parse_query("2024年春节放烟花", now=NOW)
    (start, end), = q.ranges
    assert start <= datetime(2024, 2, 10) < end
    assert q.semantic == "放烟花"


def test_month_and_daypart():
    q = parse_query("2023年5月晚上的照片", now=NOW)
    assert q.ranges == [(datetime(2023, 5, 1), datetime(2023, 6, 1))]
    assert 21 in q.hours and 9 not in q.hours
    assert q.kind == "photo"


def test_explicit_day_chinese_format():
    q = parse_query("2014年5月24日的照片", now=NOW)
    assert q.ranges == [(datetime(2014, 5, 24), datetime(2014, 5, 25))]
    assert q.semantic == ""
    assert q.kind == "photo"
    assert any("2014年5月24日" in e for e in q.explain)


def test_explicit_day_iso_formats_and_semantic():
    for text in ("2014-05-24 坐船", "2014/5/24 坐船", "2014.05.24 坐船"):
        q = parse_query(text, now=NOW)
        assert q.ranges == [(datetime(2014, 5, 24), datetime(2014, 5, 25))], text
        assert q.semantic == "坐船", text


def test_explicit_day_with_daypart():
    q = parse_query("2014年5月24日下午的照片", now=NOW)
    assert q.ranges == [(datetime(2014, 5, 24), datetime(2014, 5, 25))]
    assert 15 in q.hours and 9 not in q.hours
    assert q.semantic == ""


def test_invalid_day_does_not_crash():
    q = parse_query("2014年2月30日的照片", now=NOW)
    assert q.ranges is None
    assert any("无效日期" in e for e in q.explain)


def test_english():
    q = parse_query("photos of beach 2 years ago", now=NOW)
    assert q.kind == "photo"
    assert q.ranges[0][0].year == 2024
    assert q.semantic == "beach"


@pytest.fixture(scope="module")
def gaz():
    from mediaking import config
    from mediaking.geo import Gazetteer
    return Gazetteer(config.DATA_DIR)


def test_place_resolution(gaz):
    q = parse_query("三年前在杭州吃火锅的照片", gaz, now=NOW)
    assert [n for n, _ in q.places] == ["杭州"]
    assert q.semantic == "吃火锅"


def test_reverse_geocode_rolls_up(gaz):
    assert gaz.nearest(30.25, 120.15)[0].display == "杭州"
    assert gaz.nearest(30.66, 104.06)[0].display == "成都"


def test_foreign_homograph_rejected(gaz):
    # 天安门 must not match Korea's 天安市 for a user whose photos are all in China.
    q = parse_query("国庆去北京天安门", gaz, now=NOW, known_points=[(39.9, 116.4)], known_countries={"CN"})
    assert [n for n, _ in q.places] == ["北京"]

"""Parse a natural-language query (Chinese first, basic English) into structured filters.

"三年前在杭州吃火锅的照片"  ->  years={2023}, place=杭州, kind=photo, semantic="吃火锅"

Rule-based on purpose: zero latency, fully offline, deterministic and easy to debug. A small
on-device LLM can later replace/augment this by emitting the same `Query` structure.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .geo import City, Gazetteer, haversine_km

CN_NUM = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def cn2int(s: str) -> int | None:
    if s.isdigit():
        return int(s)
    if not s:
        return None
    if "十" in s:
        a, _, b = s.partition("十")
        tens = CN_NUM.get(a, 1) if a else 1
        ones = CN_NUM.get(b, 0) if b else 0
        return tens * 10 + ones
    if all(c in CN_NUM for c in s):
        n = 0
        for c in s:
            n = n * 10 + CN_NUM[c]
        return n
    return None


NUM = r"([0-9]+|[零一二两三四五六七八九十]+)"

# Lunar-calendar holidays: Gregorian dates of Spring Festival / Mid-Autumn.
SPRING_FESTIVAL = {
    2010: (2, 14), 2011: (2, 3), 2012: (1, 23), 2013: (2, 10), 2014: (1, 31), 2015: (2, 19),
    2016: (2, 8), 2017: (1, 28), 2018: (2, 16), 2019: (2, 5), 2020: (1, 25), 2021: (2, 12),
    2022: (2, 1), 2023: (1, 22), 2024: (2, 10), 2025: (1, 29), 2026: (2, 17), 2027: (2, 6),
    2028: (1, 26), 2029: (2, 13), 2030: (2, 3),
}
MID_AUTUMN = {
    2010: (9, 22), 2011: (9, 12), 2012: (9, 30), 2013: (9, 19), 2014: (9, 8), 2015: (9, 27),
    2016: (9, 15), 2017: (10, 4), 2018: (9, 24), 2019: (9, 13), 2020: (10, 1), 2021: (9, 21),
    2022: (9, 10), 2023: (9, 29), 2024: (9, 17), 2025: (10, 6), 2026: (9, 25), 2027: (9, 15),
    2028: (10, 3), 2029: (9, 22), 2030: (9, 12),
}


def _holiday_window(name: str, year: int) -> tuple[date, date] | None:
    if name in ("春节", "过年", "大年"):
        if year not in SPRING_FESTIVAL:
            return None
        d = date(year, *SPRING_FESTIVAL[year])
        return d - timedelta(days=2), d + timedelta(days=7)
    if name == "中秋":
        if year not in MID_AUTUMN:
            return None
        d = date(year, *MID_AUTUMN[year])
        return d - timedelta(days=1), d + timedelta(days=1)
    fixed = {
        "国庆": ((10, 1), (10, 7)), "五一": ((5, 1), (5, 5)), "劳动节": ((5, 1), (5, 5)),
        "元旦": ((1, 1), (1, 3)), "圣诞": ((12, 24), (12, 26)), "情人节": ((2, 14), (2, 14)),
        "跨年": ((12, 31), (12, 31)), "christmas": ((12, 24), (12, 26)),
    }
    if name in fixed:
        (m1, d1), (m2, d2) = fixed[name]
        return date(year, m1, d1), date(year, m2, d2)
    return None


HOLIDAYS = ["春节", "过年", "大年", "中秋", "国庆", "五一", "劳动节", "元旦", "圣诞", "情人节", "跨年", "christmas"]
SEASONS = {
    "春天": {3, 4, 5}, "春季": {3, 4, 5}, "夏天": {6, 7, 8}, "夏季": {6, 7, 8}, "暑假": {7, 8},
    "秋天": {9, 10, 11}, "秋季": {9, 10, 11}, "冬天": {12, 1, 2}, "冬季": {12, 1, 2}, "寒假": {1, 2},
    "spring": {3, 4, 5}, "summer": {6, 7, 8}, "autumn": {9, 10, 11}, "fall": {9, 10, 11}, "winter": {12, 1, 2},
}
DAYPARTS = {
    "凌晨": set(range(0, 5)), "早上": set(range(5, 10)), "早晨": set(range(5, 10)), "上午": set(range(8, 12)),
    "中午": {11, 12, 13}, "下午": set(range(13, 18)), "傍晚": {17, 18, 19}, "晚上": set(range(18, 24)),
    "夜里": set(range(20, 24)) | set(range(0, 4)), "半夜": set(range(0, 4)),
}

# Filler words removed from the semantic part (longest first).
FILLERS = sorted("""帮我 给我 请 找出来 找出 找一下 找找 查找 查一下 搜索 搜一下 搜 找 显示 看看 看一下 列出 所有 全部 那些 一些
我们 我 拍的 拍摄的 拍摄 录的 录制的 时候 时 有关 关于 相关 的照片 的视频 的图片 照片 相片 图片 视频 录像 短片
张 段 里面 里 期间 那天 那次 一次 当时 在 去 到 的 了 吧 呢 吗 拍
音频 录音 声音 歌曲 音乐 语音 audio music song
find show me my all photos photo pictures picture videos video of from in at the a an with""".split(),
                 key=len, reverse=True)


LEVELS = ("province", "city", "district", "township", "village")


@dataclass
class Query:
    raw: str
    ranges: list[tuple[datetime, datetime]] | None = None   # OR of [start, end)
    months: set[int] | None = None
    hours: set[int] | None = None
    weekdays: set[int] | None = None                         # 0=Mon
    places: list[tuple[str, list[City]]] = field(default_factory=list)
    kind: str | None = None                                  # photo | video | None
    local_places: list[tuple[str, dict[str, set[str]]]] = field(default_factory=list)  # typed name, {column: names}
    people: list[tuple[str, dict[int, float]]] = field(default_factory=list)  # name, {media_id: second}
    semantic: str = ""
    explain: list[str] = field(default_factory=list)

    # ------------------------------------------------------------ filtering
    def match_time(self, dt: datetime | None) -> bool:
        if dt is None:
            return not (self.ranges or self.months or self.hours or self.weekdays)
        if self.ranges and not any(a <= dt < b for a, b in self.ranges):
            return False
        if self.months and dt.month not in self.months:
            return False
        if self.hours and dt.hour not in self.hours:
            return False
        if self.weekdays and dt.weekday() not in self.weekdays:
            return False
        return True

    def match_place(self, rec: dict) -> bool:
        if self.local_places:
            # 「江苏丹阳」 narrows down, 「杭州和上海」 means either.
            groups: dict[int, bool] = {}
            for _, columns in self.local_places:
                key = max(map(LEVELS.index, columns))
                hit = any(rec.get(col) in names for col, names in columns.items())
                groups[key] = groups.get(key, False) or hit
            if not all(groups.values()):
                return False
        if not self.places:
            return True
        if rec.get("lat") is None:
            return False
        for name, cities in self.places:
            if rec.get("city") == name or (rec.get("city_en") or "").lower() == name.lower():
                return True
            for c in cities:
                if haversine_km(rec["lat"], rec["lon"], c.lat, c.lon) <= c.radius_km:
                    return True
        return False

    def match_people(self, rec: dict) -> bool:
        return all(rec["id"] in media for _, media in self.people)

    def match(self, rec: dict) -> bool:
        if not self.match_people(rec):
            return False
        if self.kind and rec["kind"] != self.kind:
            return False
        return self.match_time(rec["taken_at"]) and self.match_place(rec)


def _year_range(y: int):
    return datetime(y, 1, 1), datetime(y + 1, 1, 1)


def _month_range(y: int, m: int):
    start = datetime(y, m, 1)
    end = datetime(y + (m == 12), m % 12 + 1, 1)
    return start, end


def _day_range(d: date):
    start = datetime(d.year, d.month, d.day)
    return start, start + timedelta(days=1)


def parse_query(text: str, gaz: Gazetteer | None = None, now: datetime | None = None,
                known_points: list[tuple[float, float]] | None = None,
                year_span: tuple[int, int] | None = None,
                known_countries: set[str] | None = None,
                people: dict[str, dict[int, float]] | None = None,
                place_names: dict[str, dict[str, set[str]]] | None = None) -> Query:
    now = now or datetime.now()
    q = Query(raw=text)
    s = text.strip()
    years: set[int] = set()
    ranges: list[tuple[datetime, datetime]] = []

    def eat(pattern, flags=0):
        nonlocal s
        m = re.search(pattern, s, flags)
        if m:
            s = s[:m.start()] + " " + s[m.end():]
        return m

    # --- named people first, so 「夏天」 or 「杭杭」 used as a name is not read as a season / place
    for name in sorted(people or {}, key=len, reverse=True):
        pat = re.escape(name)
        if name.isascii():
            pat = rf"(?<![A-Za-z0-9]){pat}(?![A-Za-z0-9])"
        join = r"\s*(?:和(?![平服谐尚])|跟|与|、|&|\band\b|\bwith\b)?\s*"
        if eat(join + pat + join + r"(?:一起)?", re.I):
            q.people.append((name, people[name])); q.explain.append(f"人物: {name}")

    # --- absolute dates
    # Day-level dates must be consumed before the year-month patterns below, otherwise
    # "2014-05-24" would be read as 2014-05 with "24" left over in the semantic query.
    while m := eat(r"(?<!\d)(\d{4})\s*年\s*" + NUM + r"\s*月\s*" + NUM + r"\s*[日号]"):
        y, mo, d = int(m.group(1)), cn2int(m.group(2)), cn2int(m.group(3))
        if mo and d:
            try:
                start = datetime(y, mo, d)
            except ValueError:
                q.explain.append(f"无效日期: {y}年{mo}月{d}日")
            else:
                ranges.append((start, start + timedelta(days=1)))
                q.explain.append(f"时间: {y}年{mo}月{d}日")
    while m := eat(r"(?<!\d)(\d{4})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})(?!\d)"):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            start = datetime(y, mo, d)
        except ValueError:
            q.explain.append(f"无效日期: {y}-{mo}-{d}")
        else:
            ranges.append((start, start + timedelta(days=1)))
            q.explain.append(f"时间: {y}年{mo}月{d}日")
    while m := eat(r"(\d{4})\s*年\s*" + NUM + r"\s*月份?"):
        y, mo = int(m.group(1)), cn2int(m.group(2))
        if mo and 1 <= mo <= 12:
            ranges.append(_month_range(y, mo)); q.explain.append(f"时间: {y}年{mo}月")
    while m := eat(r"(\d{4})[-/.](\d{1,2})(?!\d)"):
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            ranges.append(_month_range(y, mo)); q.explain.append(f"时间: {y}年{mo}月")
    while m := eat(r"(?<!\d)((?:19|20)\d{2})\s*年?(?!\d)"):
        years.add(int(m.group(1))); q.explain.append(f"年份: {m.group(1)}")

    # --- relative dates
    if eat(r"昨天|昨日|yesterday", re.I):
        day = now.date() - timedelta(days=1)
        ranges.append(_day_range(day)); q.explain.append(f"昨天 → {day.isoformat()}")
    if eat(r"今天|今日|today", re.I):
        day = now.date()
        ranges.append(_day_range(day)); q.explain.append(f"今天 → {day.isoformat()}")
    if eat(r"前天", re.I):
        day = now.date() - timedelta(days=2)
        ranges.append(_day_range(day)); q.explain.append(f"前天 → {day.isoformat()}")
    while m := eat(NUM + r"\s*天(?:以)?前"):
        n = cn2int(m.group(1))
        if n is not None:
            day = now.date() - timedelta(days=n)
            ranges.append(_day_range(day)); q.explain.append(f"{m.group(0)} → {day.isoformat()}")
    while m := eat(NUM + r"\s*年(?:以)?前"):
        n = cn2int(m.group(1))
        if n is not None:
            years.add(now.year - n); q.explain.append(f"{m.group(0)} → {now.year - n}年")
    while m := eat(NUM + r"\s*个\s*月(?:以)?前"):
        n = cn2int(m.group(1))
        if n is not None:
            y, mo = now.year, now.month - n
            while mo <= 0:
                mo += 12; y -= 1
            ranges.append(_month_range(y, mo)); q.explain.append(f"{m.group(0)} → {y}年{mo}月")
    while m := eat(r"(\d+)\s+years?\s+ago", re.I):
        years.add(now.year - int(m.group(1))); q.explain.append(f"{m.group(0)} → {now.year - int(m.group(1))}")
    for word, delta in (("大前年", 3), ("前年", 2), ("去年", 1), ("今年", 0), ("last year", 1), ("this year", 0)):
        if eat(re.escape(word), re.I):
            years.add(now.year - delta); q.explain.append(f"{word} → {now.year - delta}年")
    if eat(r"上个?月|last month", re.I):
        y, mo = (now.year, now.month - 1) if now.month > 1 else (now.year - 1, 12)
        ranges.append(_month_range(y, mo)); q.explain.append(f"上个月 → {y}年{mo}月")
    if eat(r"这个月|本月|this month", re.I):
        ranges.append(_month_range(now.year, now.month)); q.explain.append("本月")
    if eat(r"上周|上个?星期|last week", re.I):
        start = datetime(now.year, now.month, now.day) - timedelta(days=now.weekday() + 7)
        ranges.append((start, start + timedelta(days=7))); q.explain.append("上周")
    if m := eat(r"最近\s*" + NUM + r"\s*天"):
        n = cn2int(m.group(1)) or 7
        ranges.append((now - timedelta(days=n), now + timedelta(days=1))); q.explain.append(f"最近{n}天")

    # --- holidays (combine with years if any)
    holiday = None
    for h in HOLIDAYS:
        if eat(re.escape(h) + r"节?", re.I):
            holiday = h.lower(); break

    # --- seasons, months, day parts, weekend
    for word, months in SEASONS.items():
        if eat(re.escape(word), re.I):
            q.months = (q.months or set()) | months; q.explain.append(f"季节: {word}")
    while m := eat(NUM + r"\s*月份?"):
        mo = cn2int(m.group(1))
        if mo and 1 <= mo <= 12:
            q.months = (q.months or set()) | {mo}; q.explain.append(f"月份: {mo}月")
    for word, hrs in DAYPARTS.items():
        if eat(re.escape(word)):
            q.hours = (q.hours or set()) | hrs; q.explain.append(f"时段: {word}")
    if eat(r"周末|weekend", re.I):
        q.weekdays = {5, 6}; q.explain.append("周末")

    if holiday:
        span = sorted(years) if years else list(range(*(year_span or (now.year - 15, now.year + 1))))
        for y in span:
            w = _holiday_window(holiday, y)
            if w:
                ranges.append((datetime.combine(w[0], datetime.min.time()),
                               datetime.combine(w[1] + timedelta(days=1), datetime.min.time())))
        q.explain.append(f"节日: {holiday}")
    elif years:
        if ranges:  # e.g. "2023年 ... 5月" already captured; keep only ranges inside those years
            ranges = [r for r in ranges if r[0].year in years] or ranges
        else:
            ranges = [_year_range(y) for y in sorted(years)]
    q.ranges = ranges or None

    # --- media type
    has_v = re.search(r"视频|录像|短片|video", s, re.I)
    has_p = re.search(r"照片|相片|图片|photo|picture", s, re.I)
    has_a = re.search(r"音频|录音|声音|音乐|歌曲|语音|audio|music|song", s, re.I)
    if has_v and not has_p:
        q.kind = "video"; q.explain.append("类型: 视频")
    elif has_p and not has_v:
        q.kind = "photo"; q.explain.append("类型: 照片")
    elif has_a and not has_v and not has_p:
        q.kind = "audio"; q.explain.append("类型: 音频")

    # --- places that occur in the library, longest name first
    if place_names:
        longest = max(map(len, place_names))
        i = 0
        while i < len(s):
            for size in range(min(longest, len(s) - i), 1, -1):
                typed = s[i:i + size]
                found = place_names.get(typed.lower())
                if not found:
                    continue
                if typed.isascii() and (s[i - 1:i].isalnum() or s[i + size:i + size + 1].isalnum()):
                    continue
                q.local_places.append((typed, found))
                q.explain.append(f"地点: {typed}")
                s = s[:i] + " " + s[i + size:]
                break
            i += 1

    # --- other places
    if gaz is not None:
        for name, cities in gaz.find_in_text(s):
            if not _plausible_place(name, cities, known_points, known_countries):
                continue
            q.places.append((name, cities))
            s = s.replace(name, " ", 1)
            q.explain.append(f"地点: {name} ({cities[0].display}, {cities[0].country}{' 等' if len(cities) > 1 else ''})")
        s = re.sub(r"(?<=\s)市", " ", s)

    # --- semantic remainder
    for f_ in FILLERS:
        if f_.isascii():
            s = re.sub(rf"\b{re.escape(f_)}\b", " ", s, flags=re.I)
        else:
            s = s.replace(f_, " ")
    s = re.sub(r"[\s，。,.!?！？、；;:：\"'“”‘’()（）]+", " ", s).strip()
    if q.people or q.local_places or q.places:      # 「杭州和上海」 leaves a lone 「和」
        s = " ".join(w for w in s.split() if w not in ("和", "跟", "与", "或", "及"))
    q.semantic = s
    if s:
        q.explain.append(f"内容: {s}")
    return q


def _plausible_place(name: str, cities: list[City], known_points, known_countries=None) -> bool:
    """Avoid treating ordinary words as random towns.

    Accept a place if the user has media near it; otherwise only big cities, and (when the
    library has GPS data) only in countries the user has photos from.
    """
    if known_points:
        for c in cities:
            for lat, lon in known_points:
                if haversine_km(lat, lon, c.lat, c.lon) <= c.radius_km * 2:
                    return True
    big = [c for c in cities if c.population >= 300_000]
    if not big:
        return False
    if not known_countries:
        return True
    return any(c.country in known_countries for c in big)


def semantic_prompts(semantic: str) -> list[str]:
    if re.search(r"[\u4e00-\u9fff]", semantic):
        return [semantic, f"一张{semantic}的照片", f"{semantic}的场景"]
    return [semantic, f"a photo of {semantic}"]

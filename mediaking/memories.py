"""Memories: turn a flat camera roll into events, trips and yearly stories — all on-device.

  media ──► events (split by time gaps / location jumps)
        ──► labelled with CLIP zero-shot (聚餐美食, 海边度假, 雪景冰雪 …)
        ──► grouped into trips (away from the inferred home city)
        ──► per-year summary + "那年今日"
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from .geo import haversine_km
from .search import Library

# label -> prompts (Chinese-CLIP). Order does not matter.
EVENT_LABELS: dict[str, list[str]] = {
    "美食聚餐": ["一桌丰盛的美食", "朋友一起吃饭", "火锅", "餐厅里的菜"],
    "海边度假": ["海滩和大海", "沙滩度假", "海边风景"],
    "冰雪世界": ["雪景", "冰雕", "冬天的雪"],
    "城市夜景": ["城市夜景", "灯光璀璨的高楼"],
    "古迹寺庙": ["中国古建筑", "寺庙", "宫殿"],
    "地标打卡": ["城市广场", "著名地标建筑", "游客在景点合影"],
    "湖光山色": ["湖泊风景", "山水风景", "公园里的湖"],
    "登山远足": ["长城", "登山", "山顶的风景"],
    "萌宠时光": ["可爱的小狗", "猫咪", "宠物"],
    "生日庆祝": ["生日蛋糕和蜡烛", "生日派对"],
    "节日烟花": ["夜空中的烟花", "节日庆祝"],
    "咖啡时光": ["一杯咖啡", "咖啡馆"],
    "动物观赏": ["大熊猫", "动物园里的动物"],
    "亲子时光": ["小孩在玩耍", "一家人"],
    "婚礼": ["婚礼现场", "新娘和新郎"],
    "运动健身": ["运动比赛", "跑步健身"],
}
QUALITY_POS = ["一张构图优美的高清照片", "专业摄影作品"]
QUALITY_NEG = ["一张模糊的低质量照片", "截图或文件照片"]


def _cn_date(d: datetime, with_year: bool = True) -> str:
    """Format a date without the non-portable strftime %-m/%-d directives (Windows)."""
    return f"{d.year}年{d.month}月{d.day}日" if with_year else f"{d.month}月{d.day}日"


@dataclass
class Event:
    items: list[dict]
    start: datetime
    end: datetime
    city: str | None
    country: str | None
    label: str = "日常"
    label_score: float = 0.0
    cover: dict | None = None
    picks: list[dict] = field(default_factory=list)  # best, de-duplicated items

    @property
    def title(self) -> str:
        where = self.city or "未知地点"
        return f"{_cn_date(self.start)} · {where} · {self.label}"


@dataclass
class Trip:
    events: list[Event]
    cities: list[str]

    @property
    def start(self):
        return self.events[0].start

    @property
    def end(self):
        return self.events[-1].end

    @property
    def title(self) -> str:
        name = "、".join(self.cities[:3])
        if self.start.date() == self.end.date():
            span = _cn_date(self.start)
        else:
            span = f"{_cn_date(self.start)}–{_cn_date(self.end, with_year=False)}"
        return f"{name}之旅 · {span}"

    @property
    def count(self):
        return sum(len(e.items) for e in self.events)


@dataclass
class YearStory:
    year: int
    photos: int
    videos: int
    cities: list[tuple[str, int]]
    trips: list[Trip]
    events: list[Event]
    top_labels: list[tuple[str, int]]


class Memories:
    def __init__(self, lib: Library, gap_hours: float = 4.0, jump_km: float = 30.0):
        self.lib = lib
        self.gap = timedelta(hours=gap_hours)
        self.jump_km = jump_km
        self._vec = self._media_vectors()
        self._label_names, self._label_mat = self._label_vectors()
        q = lib.text_vector(QUALITY_POS) - lib.text_vector(QUALITY_NEG)
        self._quality_dir = q / np.linalg.norm(q)
        self.events = self._build_events()
        self.home = self._infer_home()
        self.trips = self._build_trips()

    # ------------------------------------------------------------ vectors
    def _media_vectors(self) -> dict[int, np.ndarray]:
        out: dict[int, list[np.ndarray]] = {}
        for mid, v in zip(self.lib.vec_ids, self.lib.vecs):
            out.setdefault(int(mid), []).append(v)
        res = {}
        for mid, vs in out.items():
            m = np.mean(vs, axis=0)
            res[mid] = m / max(np.linalg.norm(m), 1e-8)
        return res

    def _label_vectors(self):
        names = list(EVENT_LABELS)
        mat = np.vstack([self.lib.text_vector(EVENT_LABELS[n]) for n in names])
        return names, mat

    def quality(self, rec: dict) -> float:
        v = self._vec.get(rec["id"])
        return float(v @ self._quality_dir) if v is not None else -1.0

    # ------------------------------------------------------------ events
    def _build_events(self) -> list[Event]:
        media = [m for m in self.lib.media
                 if m["taken_at"] and m.get("kind") in ("photo", "video")]
        media.sort(key=lambda m: m["taken_at"])
        groups: list[list[dict]] = []
        last_geo = None
        for m in media:
            new = not groups or m["taken_at"] - groups[-1][-1]["taken_at"] > self.gap
            if not new and m["lat"] is not None and last_geo is not None:
                if haversine_km(m["lat"], m["lon"], *last_geo) > self.jump_km:
                    new = True
            if new:
                groups.append([])
            groups[-1].append(m)
            if m["lat"] is not None:
                last_geo = (m["lat"], m["lon"])
        return [self._make_event(g) for g in groups]

    def _make_event(self, items: list[dict]) -> Event:
        cities = Counter(m["city"] for m in items if m["city"])
        countries = Counter(m["country"] for m in items if m["country"])
        ev = Event(items=items, start=items[0]["taken_at"], end=items[-1]["taken_at"],
                   city=cities.most_common(1)[0][0] if cities else None,
                   country=countries.most_common(1)[0][0] if countries else None)
        vecs = [self._vec[m["id"]] for m in items if m["id"] in self._vec]
        if vecs:
            centre = np.mean(vecs, axis=0)
            centre /= max(np.linalg.norm(centre), 1e-8)
            sims = self._label_mat @ centre
            i = int(np.argmax(sims))
            ev.label_score = float(sims[i])
            if sims[i] > 0.25:
                ev.label = self._label_names[i]
            ev.picks = self._pick(items, centre)
            ev.cover = ev.picks[0] if ev.picks else items[0]
        else:
            ev.cover = items[0]
            ev.picks = items[:1]
        return ev

    def _pick(self, items: list[dict], centre: np.ndarray, k: int = 6, dup: float = 0.93) -> list[dict]:
        """Rank by quality + representativeness, drop near-duplicates (burst shots)."""
        scored = []
        for m in items:
            v = self._vec.get(m["id"])
            if v is None:
                continue
            scored.append((0.6 * float(v @ self._quality_dir) + 0.4 * float(v @ centre), m, v))
        scored.sort(key=lambda x: x[0], reverse=True)
        picks, pv = [], []
        for _, m, v in scored:
            if any(float(v @ u) > dup for u in pv):
                continue
            picks.append(m); pv.append(v)
            if len(picks) >= k:
                break
        return picks

    # ------------------------------------------------------------ trips
    def _infer_home(self) -> str | None:
        days: dict[str, set] = {}
        for m in self.lib.media:
            if m.get("kind") not in ("photo", "video"):
                continue
            if m["city"] and m["taken_at"]:
                days.setdefault(m["city"], set()).add(m["taken_at"].date())
        if not days:
            return None
        return max(days, key=lambda c: len(days[c]))

    def _build_trips(self) -> list[Trip]:
        trips: list[Trip] = []
        cur: list[Event] = []

        def flush():
            if cur:
                cities = [c for c, _ in Counter(e.city for e in cur if e.city).most_common()]
                trips.append(Trip(events=list(cur), cities=cities or ["未知地点"]))
                cur.clear()

        for ev in self.events:
            away = ev.city is not None and ev.city != self.home
            if away and (not cur or ev.start - cur[-1].end <= timedelta(days=2)):
                cur.append(ev)
            else:
                flush()
                if away:
                    cur.append(ev)
        flush()
        return trips

    # ------------------------------------------------------------ views
    def years(self) -> list[int]:
        return sorted({e.start.year for e in self.events}, reverse=True)

    def year_story(self, year: int) -> YearStory:
        evs = [e for e in self.events if e.start.year == year]
        items = [m for e in evs for m in e.items]
        cities = Counter(m["city"] for m in items if m["city"]).most_common()
        labels = Counter(e.label for e in evs if e.label != "日常").most_common(5)
        return YearStory(
            year=year,
            photos=sum(m["kind"] == "photo" for m in items),
            videos=sum(m["kind"] == "video" for m in items),
            cities=cities,
            trips=[t for t in self.trips if t.start.year == year],
            events=evs,
            top_labels=labels,
        )

    def on_this_day(self, today: datetime | None = None, window_days: int = 3) -> list[tuple[int, list[dict]]]:
        today = today or datetime.now()
        out: dict[int, list[dict]] = {}
        for m in self.lib.media:
            if m.get("kind") not in ("photo", "video"):
                continue
            t = m["taken_at"]
            if not t or t.year >= today.year:
                continue
            try:
                anchor = t.replace(year=today.year)
            except ValueError:  # Feb 29
                continue
            if abs((anchor.date() - today.date()).days) <= window_days:
                out.setdefault(today.year - t.year, []).append(m)
        return sorted(out.items())

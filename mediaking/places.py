"""Offline addresses for photo coordinates: province / city / district / township / nearby village.

China (including Hong Kong, Macau and Taiwan) and Canada use real administrative borders from
``geodata/places_cn.bin`` / ``places_ca.bin`` (derived from OpenStreetMap / Overture, ODbL).
Everywhere else falls back to the nearest GeoNames town, marked as approximate when that town is far away.
No network access, and photos are only ever read.
"""
from __future__ import annotations

import json
import lzma
import re
import struct
import threading
from pathlib import Path

import numpy as np

from . import places_ca

DATA_FILE = Path(__file__).resolve().parent / "geodata" / "places_cn.bin"
CANADA_FILE = DATA_FILE.with_name("places_ca.bin")
CANADA_BOX = (41.0, 84.0, -142.0, -52.0)            # south, north, west, east
MAGIC = b"MKPL1\n"
FIELDS = ("province", "city", "district", "township", "village")
COLUMNS = (*FIELDS, "city_en", "country", "place_source")
SNAP_KM = 0.5               # simplified borders and piers: snap to a border this close
VILLAGE_KM = 2.0
NEAR_KM = 15.0              # a fallback town farther away than this is only "near"
MUNICIPALITIES = ("北京市", "天津市", "上海市", "重庆市")

SOURCE_LABELS = {"boundary": "离线行政区划", "city": "最近城镇", "near": "最近城镇（较远，仅供参考）",
                 "embedded": "照片自带", "none": ""}


def short_city(name: str) -> str:
    return name[:-1] if len(name) > 2 and name.endswith("市") else name


def _drops_city_suffix(name: str) -> bool:
    """True for 杭州 / 镇江, stored without 「市」; false for 南投县, 阿勒泰地区, 西双版纳州."""
    return bool(re.fullmatch(r"[\u4e00-\u9fff]{2,4}", name)) and not (
        name.endswith(("市", "盟", "县", "区")) or (name.endswith("州") and len(name) > 3))


class Places:
    """Decoded border / settlement data (about 60 MB while in use)."""

    def __init__(self, path: Path = DATA_FILE):
        blob = Path(path).read_bytes()
        if not blob.startswith(MAGIC):
            raise ValueError(f"Not a MediaKing places file: {path}")
        raw = lzma.decompress(blob[len(MAGIC):])
        size = struct.unpack_from("<I", raw)[0]
        head = json.loads(raw[4:4 + size])
        pos = 4 + size
        arrays = {}
        for name, dtype, (count,) in head["arrays"]:
            planes = np.frombuffer(raw, np.uint8, count * 4, pos).reshape(4, count)
            arrays[name] = np.ascontiguousarray(planes.T).view(dtype).ravel()
            pos += count * 4
        self.version: str = head["version"]
        scale = float(head["scale"])
        self._x = (np.cumsum(arrays["x"], dtype=np.int32) / scale).astype(np.float32)
        self._y = (np.cumsum(arrays["y"], dtype=np.int32) / scale).astype(np.float32)
        level, country, name, province, city, district, english, rings = head["areas"]
        self._level = np.array(level)
        self._area = list(zip(country, name, province, city, district, english))
        ends = np.cumsum(arrays["ring_len"])
        self._rings = np.stack((np.r_[0, ends[:-1]], ends), 1)
        ring_ends = np.cumsum(rings)
        self._area_rings = np.stack((np.r_[0, ring_ends[:-1]], ring_ends), 1)
        lo = self._rings[self._area_rings[:, 0], 0]
        self._box = np.stack([op.reduceat(axis, lo) for axis in (self._x, self._y)
                              for op in (np.minimum, np.maximum)], 1)      # x0 x1 y0 y1
        self._spot_x = (np.cumsum(arrays["spot_x"], dtype=np.int32) / scale).astype(np.float32)
        self._spot_y = (np.cumsum(arrays["spot_y"], dtype=np.int32) / scale).astype(np.float32)
        self._spot_names = raw[pos:pos + head["spot_names_bytes"]].decode("utf-8").split("\n")
        self._order = np.argsort(self._spot_y, kind="stable")
        self._sorted_y = self._spot_y[self._order]
        self._cache: dict[tuple[int, int], dict | None] = {}

    # -------------------------------------------------------------- geometry
    def _contains(self, area: int, lat: float, lon: float) -> bool:
        inside = False
        for ring in range(*self._area_rings[area]):
            a, b = self._rings[ring]
            x, y = self._x[a:b], self._y[a:b]
            up = y > lat
            cross = np.flatnonzero(up[1:] != up[:-1])
            if len(cross):
                x0, y0, x1, y1 = x[cross], y[cross], x[cross + 1], y[cross + 1]
                inside ^= bool(np.count_nonzero(lon < (x1 - x0) * (lat - y0) / (y1 - y0) + x0) % 2)
        return inside

    def _candidates(self, level: int, lat: float, lon: float, pad: float = 0.0) -> np.ndarray:
        b = self._box
        return np.flatnonzero((self._level == level) & (b[:, 0] - pad <= lon) & (b[:, 1] + pad >= lon)
                              & (b[:, 2] - pad <= lat) & (b[:, 3] + pad >= lat))

    def _find(self, level: int, lat: float, lon: float) -> int | None:
        return next((int(i) for i in self._candidates(level, lat, lon) if self._contains(i, lat, lon)), None)

    def _snap(self, lat: float, lon: float, limit: float = SNAP_KM) -> int | None:
        best, found = limit, None
        pad = limit / 111.2 / max(0.1, float(np.cos(np.radians(lat))))
        for area in self._candidates(3, lat, lon, pad):
            a = self._rings[self._area_rings[area, 0], 0]
            b = self._rings[self._area_rings[area, 1] - 1, 1]
            x, y = (self._x[a:b] - lon) * np.cos(np.radians(lat)), self._y[a:b] - lat
            km = float(np.sqrt(np.min(x * x + y * y))) * 111.2
            if km < best:
                best, found = km, int(area)
        return found

    def village(self, lat: float, lon: float, within: int | None = None) -> str | None:
        """Nearest settlement, optionally only inside one area (not the one across the river)."""
        pad = VILLAGE_KM / 111.2
        a, b = np.searchsorted(self._sorted_y, (lat - pad, lat + pad))
        idx = self._order[a:b]
        dx = (self._spot_x[idx] - lon) * np.cos(np.radians(lat))
        dy = self._spot_y[idx] - lat
        dist = dx * dx + dy * dy
        if not len(dist):
            return None
        if within is None:
            i = int(np.argmin(dist))
            return self._spot_names[idx[i]] if dist[i] <= pad * pad else None
        for i in np.argsort(dist)[:8]:
            if dist[i] > pad * pad:
                break
            if self._contains(within, float(self._spot_y[idx[i]]), float(self._spot_x[idx[i]])):
                return self._spot_names[idx[i]]
        return None

    # -------------------------------------------------------------- lookup
    def lookup(self, lat: float, lon: float) -> dict | None:
        """Address parts, or ``None`` when the point is outside the covered area."""
        key = (round(lat * 10_000), round(lon * 10_000))
        if key not in self._cache:
            if len(self._cache) > 200_000:
                self._cache.clear()
            self._cache[key] = self._lookup(lat, lon)
        found = self._cache[key]
        return dict(found) if found else None

    def _lookup(self, lat: float, lon: float) -> dict | None:
        area = self._find(3, lat, lon)
        level = 3
        if area is None:
            for level in (2, 1):                        # cities without districts, tiny gaps
                area = self._find(level, lat, lon)
                if area is not None:
                    break
            snapped = self._snap(lat, lon) if area is None or level == 1 else None
            if snapped is not None:
                area, level = snapped, 3
        if area is None:
            return None
        country, name, province, city, _, english = self._area[area]
        district = name if level == 3 else ""
        city = name if level == 2 else city
        province = name if level == 1 else province
        if country in ("HK", "MO"):
            province = city = {"HK": "香港", "MO": "澳门"}[country]
            english = {"HK": "Hong Kong", "MO": "Macau"}[country]
        elif country == "TW":
            province = "台湾"
        elif not city:
            # Municipalities have no prefecture level; some counties report straight to a province.
            city = province if province in MUNICIPALITIES else district
        town = self._find(4, lat, lon)
        return {"province": province or None, "city": short_city(city) or None, "district": district or None,
                "township": self._area[town][1] if town is not None else None,
                "village": self.village(lat, lon), "city_en": english or None, "country": country,
                "place_source": "boundary"}


class CanadaPlaces(Places):
    """Same data layout, other levels: 2 = region / county above the municipality, 3 = municipality,
    4 = part of it. The names in the file are English / French."""

    def __init__(self, path: Path = CANADA_FILE):
        super().__init__(path)

    def _lookup(self, lat: float, lon: float) -> dict | None:
        area = self._find(3, lat, lon)
        if area is None:
            # On the water: the shore must be close. Outside the country, or at the edge of a
            # simplified border, almost nothing may be guessed: the other bank is the United States.
            inland = self._find(1, lat, lon) is not None
            area = self._snap(lat, lon) if inland else self._snap(lat, lon, 0.1)
        if area is None:
            area = self._find(2, lat, lon)
        if area is None:
            return None
        _, name, province, _, district, _ = self._area[area]
        town = self._find(4, lat, lon)
        part = self._area[town][1] if town is not None else None
        village = self.village(lat, lon, within=area)
        if part == name:
            part = None
        if village in (name, part):
            village = None
        return {"province": places_ca.shown("province", province, province),
                "city": places_ca.shown("city", name, province),
                "district": places_ca.shown("district", district, province),
                "township": places_ca.shown("township", part, province), "village": village,
                "city_en": places_ca.fold(name), "country": "CA", "place_source": "boundary"}


class Atlas:
    """One file per country, each read when the first photo from there needs it."""

    def __init__(self):
        self._loaded: dict[Path, Places] = {}

    def lookup(self, lat: float, lon: float) -> dict | None:
        south, north, west, east = CANADA_BOX
        kind, path = ((CanadaPlaces, CANADA_FILE) if south <= lat <= north and west <= lon <= east
                      else (Places, DATA_FILE))
        if path not in self._loaded:
            if not path.is_file():
                return None
            self._loaded[path] = kind(path)
        return self._loaded[path].lookup(lat, lon)


_lock = threading.Lock()
_places: Atlas | None = None


def get_places() -> Atlas | None:
    """Shared instance; ``None`` if the data file is missing (then the old city lookup is used)."""
    global _places
    with _lock:
        if _places is None and DATA_FILE.is_file():
            _places = Atlas()
        return _places


def release_places() -> None:
    global _places
    with _lock:
        _places = None


def resolve(lat: float | None, lon: float | None, embedded: dict | None, gaz) -> dict:
    """Database columns for one photo. Borders first, then the photo's own address, then the nearest town."""
    out = dict.fromkeys(COLUMNS)
    out["place_source"] = "none"
    embedded = embedded or {}
    if lat is not None and lon is not None:
        places = get_places()
        found = places.lookup(lat, lon) if places is not None else None
        if found:
            out.update(found)
        else:
            city, km = gaz.nearest(lat, lon)
            out.update(city=city.display, city_en=city.name_en, country=city.country,
                       place_source="city" if km <= NEAR_KM else "near")
    if embedded and out["place_source"] != "boundary":
        if out["place_source"] in ("none", "near") and any(embedded.get(k) for k in ("province", "city", "village")):
            out.update(province=embedded.get("province"), city=embedded.get("city") or embedded.get("province"),
                       district=None, city_en=None, country=embedded.get("country") or out["country"],
                       place_source="embedded")
        out["village"] = embedded.get("village") or out["village"]
    return out


# ------------------------------------------------------------------ names for search
_SUFFIX = re.compile(r"(特别行政区|(?:壮族|回族|维吾尔)?自治区|省|市|县|區|縣)$")
_AMBIGUOUS = {"和平", "平安", "长寿", "永安", "太平", "新城", "城关", "郊区", "市中", "高新"}


def aliases(field: str, name: str) -> set[str]:
    """Ways people type a place. Short forms that are ordinary words are left out on purpose:
    「朝阳的照片」 usually means sunrise, 「朝阳区」 always means the district."""
    canadian = places_ca.aliases(field, name)
    if canadian is not None:
        return canadian
    names = {name}
    if field in ("province", "city", "district"):
        stem = _SUFFIX.sub("", name)
        if name.endswith("区") and stem == name and len(name) >= 4:
            stem = name[:-1]
        if len(stem) >= 2 and stem not in _AMBIGUOUS:
            names.add(stem)
        if field == "city" and _drops_city_suffix(name):
            names.add(name + "市")
    elif field == "township" and len(name) >= 3 and name[-2:] in ("镇镇", "乡乡"):
        names.add(name[:-1])
    elif field == "village" and (len(name) < 3 or not name.endswith(("村", "社区", "屯", "寨", "庄"))):
        return set()
    return {n for n in names if len(n) >= 2}


def index_names(media) -> dict[str, dict[str, set[str]]]:
    """``{typed name: {field: {stored names}}}`` for every place that occurs in the library."""
    seen = {(f, m.get(f)) for m in media for f in FIELDS if m.get(f)}
    out: dict[str, dict[str, set[str]]] = {}
    for field, name in seen:
        for alias in aliases(field, name):
            out.setdefault(alias.lower(), {}).setdefault(field, set()).add(name)
    return out


def _canadian_address(rec) -> str:
    """「加拿大安大略省密西沙加（Port Credit附近）」. The region above the city is not part of an address."""
    text = "加拿大"
    for value in (rec["province"], rec["city"], rec["township"]):
        if value:
            latin_before, latin = text[-1].isascii(), value[0].isascii() or value[0].isalpha() and value[0] < "\u0250"
            text += (", " if latin_before and latin else " " if latin_before or latin else "") + value
    return f"{text}（{rec['village']}附近）" if rec["village"] else text


def full_address(rec) -> str:
    """「江苏省镇江市丹阳市吕城镇（化龙村附近）」 without repeating a level."""
    if rec["country"] == "CA" and rec["place_source"] == "boundary":
        return _canadian_address(rec)
    parts: list[str] = []
    for field in ("province", "city", "district", "township"):
        value = rec[field] or ""
        if field == "city" and rec["place_source"] == "boundary" and rec["country"] in ("CN", "TW") \
                and _drops_city_suffix(value):
            value += "市"
        if value and short_city(value) not in {short_city(p) for p in parts}:
            parts.append(value)
    han = all(re.search(r"[\u3400-\u9fff]", p) for p in parts)
    text = ("" if han else ", ").join(parts if han else reversed(parts))
    if rec["place_source"] == "near" and text:
        text += "附近"
    village = rec["village"]
    if village and village not in parts:
        note = village if rec["place_source"] == "embedded" else f"{village}附近"
        text = f"{text}（{note}）" if text else note
    return text

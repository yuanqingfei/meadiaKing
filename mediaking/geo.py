"""Offline reverse geocoding + place-name lookup using the GeoNames cities15000 dataset.

The dataset (~2.5 MB zip, CC-BY) is downloaded once into the local data dir; after that all
geocoding happens on-device. GeoNames 'alternatenames' contain Chinese names (杭州, 杭州市 ...),
so Chinese place names in queries can be resolved without any online service.
"""
from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GEONAMES_URL = "https://download.geonames.org/export/dump/cities15000.zip"
_HAN = re.compile(r"^[\u4e00-\u9fff]+$")
EARTH_R = 6371.0


@dataclass
class City:
    idx: int
    name_en: str
    name_zh: str | None
    country: str
    lat: float
    lon: float
    population: int

    @property
    def display(self) -> str:
        return self.name_zh or self.name_en

    @property
    def radius_km(self) -> float:
        """How far from the city centre a photo still counts as 'in' this city."""
        if self.population >= 3_000_000:
            return 50.0
        if self.population >= 500_000:
            return 30.0
        return 15.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _pick_zh(alts: list[str]) -> str | None:
    han = [a for a in alts if _HAN.match(a) and len(a) >= 2]
    if not han:
        return None
    # The official form "成都市" is the most reliable signal; display it without the suffix.
    shi = sorted((a for a in han if a.endswith("市") and len(a) >= 3), key=len)
    if shi:
        return shi[0][:-1]
    # Otherwise prefer the most frequently repeated spelling, then the shortest.
    han.sort(key=lambda s: (-han.count(s), len(s), s))
    return han[0]


class Gazetteer:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.cities: list[City] = []
        self.name_index: dict[str, list[int]] = {}
        self._load()
        self.lats = np.array([c.lat for c in self.cities])
        self.lons = np.array([c.lon for c in self.cities])
        self._pops = np.array([c.population for c in self.cities], dtype=float)

    # ------------------------------------------------------------------ loading
    def _ensure_file(self) -> Path:
        path = self.data_dir / "cities15000.txt"
        if path.exists():
            return path
        self.data_dir.mkdir(parents=True, exist_ok=True)
        print(f"[geo] downloading offline gazetteer from {GEONAMES_URL} (one-time, ~2.5MB)…")
        req = urllib.request.Request(GEONAMES_URL, headers={"User-Agent": "mediaking/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extract("cities15000.txt", self.data_dir)
        return path

    def _add_name(self, name: str, idx: int):
        key = name.strip().lower()
        if len(key) < 2:
            return
        lst = self.name_index.setdefault(key, [])
        if idx not in lst:
            lst.append(idx)

    def _load(self):
        path = self._ensure_file()
        with open(path, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 15:
                    continue
                alts = [a for a in p[3].split(",") if a]
                idx = len(self.cities)
                city = City(
                    idx=idx, name_en=p[1], name_zh=_pick_zh(alts), country=p[8],
                    lat=float(p[4]), lon=float(p[5]), population=int(p[14] or 0),
                )
                self.cities.append(city)
                self._add_name(p[1], idx)
                self._add_name(p[2], idx)
                for a in alts:
                    if _HAN.match(a):
                        self._add_name(a, idx)
                        if a.endswith("市") and len(a) >= 3:
                            self._add_name(a[:-1], idx)

    # ------------------------------------------------------------------ queries
    def nearest(self, lat: float, lon: float) -> tuple[City, float]:
        d = haversine_km(lat, lon, self.lats, self.lons)
        # Bias towards larger cities: a photo 8 km from a big city centre should be labelled
        # with the big city, not with the small suburb that happens to be 5 km away.
        score = d - 4.0 * np.log10(np.maximum(self._pops, 1) / 15000.0)
        i = int(np.argmin(score))
        return self.cities[i], float(d[i])

    def lookup(self, name: str) -> list[City]:
        return [self.cities[i] for i in self.name_index.get(name.strip().lower(), [])]

    def find_in_text(self, text: str) -> list[tuple[str, list[City]]]:
        """Greedy longest-match of known place names inside free text (Chinese or English)."""
        found: list[tuple[str, list[City]]] = []
        lower = text.lower()
        i = 0
        while i < len(lower):
            hit = None
            for L in range(min(12, len(lower) - i), 1, -1):
                sub = lower[i:i + L]
                if sub in self.name_index:
                    # English names must sit on word boundaries.
                    if sub.isascii():
                        before = lower[i - 1] if i > 0 else " "
                        after = lower[i + L] if i + L < len(lower) else " "
                        if before.isalnum() or after.isalnum():
                            continue
                    hit = (text[i:i + L], [self.cities[j] for j in self.name_index[sub]])
                    break
            if hit:
                found.append(hit)
                i += len(hit[0])
            else:
                i += 1
        return found

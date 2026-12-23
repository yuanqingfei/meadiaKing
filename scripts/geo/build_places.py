#!/usr/bin/env python3
"""Condense the raw Overture divisions into the small offline file MediaKing ships.

    python -m pip install pyarrow shapely numpy opencc-python-reimplemented
    python scripts/geo/build_places.py [raw_dir] [output]

Output: mediaking/geodata/places_cn.bin, an ODbL derivative database (see the notice next to it).
Layout: b"MKPL1\\n" + xz( u32 header length, JSON header, raw little-endian arrays in header order ).
"""
from __future__ import annotations

import json
import lzma
import re
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import shapely
from opencc import OpenCC
from shapely import from_wkb

SCALE = 10_000                              # 1e-4 degree, about 10 m
# Districts carry the names of their parents, so provinces and cities are only a coarse fallback.
TOLERANCE = {1: 0.004, 2: 0.003, 3: 0.0012, 4: 0.0009}     # degrees, per level
HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U0003ffff（）()·、0-9]+")
TOWNSHIP = re.compile(r"(镇|乡|街道|鎮|鄉|苏木|地区|办事处|民族乡)$")
SIMPLIFY = OpenCC("t2s").convert
SETTLEMENT = re.compile(r"(村|社区|屯|庄|寨|里|嘎查|社區|莊)$")


def clean(names: dict) -> str:
    """Simplified Chinese name without the Tibetan / Uyghur / English parts OSM appends."""
    common = dict(names.get("common") or [])
    for text in (common.get("zh-Hans"), common.get("zh"), names["primary"], common.get("zh-Hant")):
        found = HAN.search(text or "")
        if found and re.search(r"[\u3400-\u9fff]", found.group()):
            return SIMPLIFY(found.group().strip("（）()·、"))
    return ""


def english(names: dict) -> str:
    text = dict(names.get("common") or []).get("en") or ""
    return re.sub(r"\s+(City|Prefecture|Province|Municipality)$", "", text)


def polygons(geom):
    for part in getattr(geom, "geoms", [geom]):
        if part.geom_type == "Polygon" and not part.is_empty:
            yield part


def outline(geom, rings: list) -> int:
    """Append the integer rings of one simplified area; returns how many."""
    count = 0
    for poly in polygons(geom):
        for ring in (poly.exterior, *poly.interiors):
            xy = np.round(np.asarray(ring.coords)[:, :2] * SCALE).astype(np.int32)
            xy = xy[np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]]
            if len(xy) >= 4:
                rings.append(xy)
                count += 1
    return count


def write_places(out: Path, version: str, meta: list, rings: list, spots: list) -> None:
    """``meta``: (level, country, name, province, city, district, english, ring count) per area;
    ``spots``: (x, y, name) in 1/SCALE degrees."""
    spots.sort(key=lambda s: (s[1] // 1000, s[0]))
    points = np.concatenate(rings)
    ring_len = [len(r) for r in rings]
    print(f"rings {len(rings)}  points {len(points)}  settlements {len(spots)}")

    spot_xy = np.array([s[:2] for s in spots], np.int32)
    delta = points.copy()
    delta[1:] -= points[:-1]
    spot_delta = spot_xy.copy()
    spot_delta[1:] -= spot_xy[:-1]
    header = {
        "version": version, "scale": SCALE,
        "areas": [list(c) for c in zip(*meta)],
        "arrays": [["ring_len", "<i4", [len(ring_len)]], ["x", "<i4", [len(delta)]], ["y", "<i4", [len(delta)]],
                   ["spot_x", "<i4", [len(spots)]], ["spot_y", "<i4", [len(spots)]]],
    }
    names = "\n".join(s[2] for s in spots).encode("utf-8")
    header["spot_names_bytes"] = len(names)
    head = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def planes(a):          # byte planes compress much better than interleaved integers
        return np.ascontiguousarray(a, "<i4").view(np.uint8).reshape(-1, 4).T.tobytes()

    payload = (struct.pack("<I", len(head)) + head + planes(ring_len) + planes(delta[:, 0]) + planes(delta[:, 1])
               + planes(spot_delta[:, 0]) + planes(spot_delta[:, 1]) + names)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"MKPL1\n" + lzma.compress(payload, preset=7))
    print(f"{out}  {out.stat().st_size / 1e6:.1f} MB (unpacked {len(payload) / 1e6:.0f} MB)")


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "build_assets" / "geo" / "raw"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "mediaking" / "geodata" / "places_cn.bin"

    div = pq.read_table(raw / "division.parquet",
                        columns=["id", "names", "subtype", "class", "country", "hierarchies", "bbox"]).to_pylist()
    subtype = {d["id"]: d["subtype"] for d in div}
    chain = {d["id"]: [h["division_id"] for h in (d["hierarchies"] or [[]])[0]] for d in div}
    label = {d["id"]: clean(d["names"]) for d in div}
    eng = {d["id"]: english(d["names"]) for d in div if d["subtype"] in ("region", "county")}

    def level(did: str, country: str) -> int | None:
        """1 province, 2 prefecture city, 3 county / district, 4 township / street."""
        kind = subtype.get(did)
        parents = [subtype.get(p) for p in chain.get(did, []) if p != did]
        parent = parents[-1] if parents else None
        if country == "CN":
            if kind in ("region", "county", "localadmin"):
                return {"region": 1, "county": 2, "localadmin": 3}[kind]
            if (kind in ("locality", "neighborhood", "macrohood", "microhood")
                    and parent in ("localadmin", "county", "region") and TOWNSHIP.search(label[did])):
                return 4
        elif country in ("HK", "MO"):
            return 3 if kind == "region" else None
        elif country == "TW":
            if kind == "region":
                return 2
            if kind == "locality" and parent == "region":
                return 3
        return None

    area = pq.read_table(raw / "division_area.parquet",
                         columns=["geometry", "names", "class", "country", "division_id"]).to_pylist()
    picked = []
    for a in area:
        if a["class"] != "land":
            continue
        lv = level(a["division_id"], a["country"])
        name = clean(a["names"])
        if lv and name:
            up = {level(p, a["country"]): p for p in chain[a["division_id"]] if p != a["division_id"]}
            parents = [label.get(up.get(k), "") for k in (1, 2, 3)]
            picked.append((lv, a["country"], name, parents, eng.get(up.get(2) or a["division_id"], ""), a["geometry"]))
    del area
    picked.sort(key=lambda p: p[0])
    print("areas per level", Counter((p[1], p[0]) for p in picked))

    meta, rings = [], []
    for lv in (1, 2, 3, 4):
        group = [p for p in picked if p[0] == lv]
        geoms = shapely.make_valid(from_wkb([p[5] for p in group]))
        flat = [shapely.MultiPolygon(list(polygons(g))) for g in geoms]
        before = sum(shapely.get_num_coordinates(flat))
        if lv == 3:         # neighbours keep sharing one simplified border, so no gaps open
            flat = shapely.coverage_simplify(flat, TOLERANCE[lv])
        else:
            flat = [shapely.MultiPolygon(list(polygons(shapely.make_valid(shapely.simplify(g, TOLERANCE[lv]))))) for g in flat]
        print(f"level {lv}: {before} -> {sum(shapely.get_num_coordinates(flat))} points")
        for (_, country, name, parents, en, _), geom in zip(group, flat):
            meta.append((lv, country, name, *parents, en, outline(geom, rings)))
    spots = []
    for d in div:
        name = label[d["id"]]
        if not name or d["subtype"] not in ("locality", "neighborhood", "microhood", "macrohood"):
            continue
        if level(d["id"], d["country"]) is not None:
            continue
        if d["class"] in ("village", "hamlet") or SETTLEMENT.search(name):
            b = d["bbox"]
            spots.append((round((b["xmin"] + b["xmax"]) / 2 * SCALE), round((b["ymin"] + b["ymax"]) / 2 * SCALE), name))
    write_places(out, (raw / "overture_release.txt").read_text().strip(), meta, rings, spots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

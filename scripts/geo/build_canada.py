#!/usr/bin/env python3
"""Condense the raw Overture divisions of Canada into mediaking/geodata/places_ca.bin.

    python scripts/geo/fetch_sources.py CA
    python scripts/geo/build_canada.py [raw_dir] [output]

Same layout as places_cn.bin (see build_places.py), with English / French names; Chinese names are
added when the file is used (mediaking/places_ca.py). Levels:

    1  province / territory
    2  county, region or regional district that is divided into municipalities (Peel Region)
    3  municipality (Mississauga, Toronto, London)
    4  part of a municipality (Etobicoke, Montréal's boroughs, communities of Halifax)

Overture's "county" is the municipality itself in most provinces and the level above it in Ontario,
Quebec and British Columbia, so the two have to be told apart here.
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import shapely
from build_places import SCALE, outline, polygons, write_places
from shapely import from_wkb

TOLERANCE = {1: 0.0015, 2: 0.004, 3: 0.0008, 4: 0.0012}
PROVINCES = {"AB": "Alberta", "BC": "British Columbia", "MB": "Manitoba", "NB": "New Brunswick",
             "NL": "Newfoundland and Labrador", "NS": "Nova Scotia", "NT": "Northwest Territories", "NU": "Nunavut",
             "ON": "Ontario", "PE": "Prince Edward Island", "QC": "Quebec", "SK": "Saskatchewan", "YT": "Yukon"}
DIVIDED = ("ON", "QC", "BC")            # provinces with a level between province and municipality
UPPER_COVER = 0.8                       # such a county is (nearly) filled by its municipalities
SINGLE = {"Toronto"}                    # filled by its former boroughs, but one city
PARTS = ("neighborhood", "macrohood", "microhood")
OTHER_SCRIPT = re.compile(r"[\u1200-\u1fff\u2c00-\ud7ff]+")      # Inuktitut / Cree syllabics and the like
PREFIX = re.compile(r"^(?:The )?(?:Corporation of the )?(?:City|Town|Village|Hamlet|Resort Village|Summer Village|"
                    r"Resort Municipality|Municipality|Township|Region|Regional Municipality|Corporation) of (?:the )?"
                    r"|^(?:Ville|Village|Municipalité régionale|Communauté régionale|Communauté rurale|Municipalité)"
                    r" (?:de la |de l['’]|des |du |de |d['’])(?=[A-ZÉÀ])", re.I)
SUFFIX = re.compile(r"\s+(?:Regional Municipality|District Municipality)$", re.I)
SQUARE = re.compile(r"\b(?:Square|Plaza|Place|Parkette)$|^(?:Place|Carré|Square|Parc) ", re.I)
SKIP = re.compile(r"^District Municipality of ")    # Muskoka once more, over its own towns
WARD = re.compile(r"—")                 # federal ridings are tagged as neighbourhoods


def clean(name: str, municipal: bool = True) -> str:
    """The everyday name: "City of Fredericton" -> "Fredericton", "Iqaluit ᐃᖃᓗᐃᑦ" -> "Iqaluit"."""
    text = OTHER_SCRIPT.sub("", name or "")
    text = re.sub(r"\s*\((?:MRC|ville|City|Town)\)", "", text)
    parts = [p.strip(" -–·") for p in text.split(" / ")]
    text = next((p for p in parts if re.search(r"[A-Za-z]", p)), "")
    if municipal:
        short = SUFFIX.sub("", PREFIX.sub("", text)).strip()
        text = short if len(short) > 1 else text
    return re.sub(r"\s+", " ", text)


def flat(geom) -> shapely.MultiPolygon:
    return shapely.MultiPolygon(list(polygons(shapely.make_valid(geom))))


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "build_assets" / "geo" / "raw" / "ca"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "mediaking" / "geodata" / "places_ca.bin"

    div = {d["id"]: d for d in pq.read_table(raw / "division.parquet", columns=[
        "id", "names", "subtype", "class", "region", "parent_division_id", "geometry"]).to_pylist()}
    area = [a for a in pq.read_table(raw / "division_area.parquet", columns=[
        "geometry", "names", "subtype", "class", "region", "division_id"]).to_pylist() if a["class"] == "land"]
    for a, geom in zip(area, shapely.make_valid(from_wkb([a.pop("geometry") for a in area]))):
        a["geom"], a["prov"] = flat(geom), (a["region"] or "")[3:]
        a["raw"] = a["names"]["primary"]

    def parent(a) -> dict:
        return div.get(div[a["division_id"]]["parent_division_id"]) or {"subtype": None, "id": None}

    counties = {a["division_id"]: a for a in area if a["subtype"] == "county"}
    localities = [a for a in area if a["subtype"] == "locality"]
    tree = shapely.STRtree([a["geom"] for a in localities])
    upper = set()
    for did, c in counties.items():
        if c["prov"] not in DIVIDED or clean(c["raw"]) in SINGLE:
            continue
        inside = [localities[i]["geom"] for i in tree.query(c["geom"], predicate="intersects")]
        if inside and shapely.union_all(inside).intersection(c["geom"]).area >= UPPER_COVER * c["geom"].area:
            upper.add(did)

    county_tree = shapely.STRtree([c["geom"] for c in counties.values()])
    county_list = list(counties.values())

    def county_at(geom) -> dict | None:
        """The county that holds most of an area; coastal communities reach out into the water."""
        shares = [(county_list[i]["geom"].intersection(geom).area, i) for i in county_tree.query(geom)]
        share, i = max(shares, default=(0, None))
        return county_list[i] if share > 0.02 * geom.area else None

    picked = []         # level, name, province, city, district, geometry
    for a in area:
        prov = PROVINCES.get(a["prov"])
        if a["subtype"] == "region":
            picked.append((1, prov, "", "", "", a["geom"]))
        elif a["subtype"] == "county":
            level = 2 if a["division_id"] in upper else 3
            name = clean(a["raw"], level == 3)
            if name:
                picked.append((level, name, prov, "", "", a["geom"]))
        elif a["subtype"] == "locality":
            county = county_at(a["geom"])
            name = clean(a["raw"])
            if not name or SKIP.search(a["raw"]):
                continue
            divided = county is not None and county["division_id"] in upper
            # A place inside another municipality is a part of it; Saskatchewan's villages and towns sit
            # in holes of the rural municipality around them and are municipalities themselves.
            if parent(a)["subtype"] == "locality" and parent(a)["class"] is not None and not divided:
                level = 4
            elif divided or county is None or (parent(a)["subtype"] == "region" and a["prov"] == "SK"):
                level = 3
            else:
                level = 4
                if a["prov"] == "NB" and name.endswith(" Parish"):      # historic, not in use
                    continue
            district = clean(county["raw"], False) if divided else ""
            if district.startswith("Agglomération"):                    # Montréal around Montréal
                district = ""
            picked.append((level, name, prov, "", district, a["geom"]))
        elif a["subtype"] == "macrohood" and not WARD.search(a["raw"]):
            picked.append((4, clean(a["raw"], False), prov, "", "", a["geom"]))
    # The first area found wins, so a town comes before the larger municipality around it.
    picked.sort(key=lambda p: (p[0], p[5].area))
    print("areas per level", Counter(p[0] for p in picked), " upper counties", len(upper))

    meta, rings = [], []
    for level in (1, 2, 3, 4):
        group = [p for p in picked if p[0] == level]
        geoms = [p[5] for p in group]
        before = sum(shapely.get_num_coordinates(geoms))
        if level == 3:      # neighbours keep sharing one simplified border, so no gaps open
            geoms = shapely.coverage_simplify(geoms, TOLERANCE[level])
        else:
            geoms = [flat(shapely.simplify(g, TOLERANCE[level])) for g in geoms]
        print(f"level {level}: {before} -> {sum(shapely.get_num_coordinates(geoms))} points")
        for (_, name, prov, city, district, _), geom in zip(group, geoms):
            count = outline(geom, rings)
            if count:
                meta.append((level, "CA", name, prov, city, district, "", count))

    spots, seen = [], defaultdict(list)
    for d in div.values():
        raw_name = d["names"]["primary"]
        if WARD.search(raw_name) or SQUARE.search(raw_name) or not (d["subtype"] in PARTS or d["class"] in ("village", "hamlet", "town")):
            continue
        name = clean(raw_name, d["subtype"] == "locality")
        point = from_wkb(d["geometry"])
        if not name or name.isdigit():
            continue
        x, y = round(point.x * SCALE), round(point.y * SCALE)
        if any(abs(x - a) < 200 and abs(y - b) < 200 for a, b in seen[name]):       # tagged twice
            continue
        seen[name].append((x, y))
        spots.append((x, y, name))
    write_places(out, (raw / "overture_release.txt").read_text().strip(), meta, rings, spots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

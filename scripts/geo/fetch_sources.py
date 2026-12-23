#!/usr/bin/env python3
"""Download the raw open data behind MediaKing's offline place names (developer tool, run rarely).

    python -m pip install duckdb
    python scripts/geo/fetch_sources.py            # China, into build_assets/geo/raw
    python scripts/geo/fetch_sources.py CA         # Canada, into build_assets/geo/raw/ca

Sources (both allow redistribution with attribution):
    Overture Maps divisions   ODbL   (c) OpenStreetMap contributors, Overture Maps Foundation
    GeoNames                  CC BY 4.0

Only public data is read; nothing is uploaded. Files land in build_assets/geo (git-ignored).
Finished files are kept, so an interrupted run can simply be started again.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

FALLBACK_RELEASE = "2026-12-16.0"
STAC = "https://stac.overturemaps.org/catalog.json"
BUCKET = "s3://overturemaps-us-west-2/release"
COUNTRIES = ("CN", "TW", "HK", "MO")
# Countries and a box around them, which lets DuckDB skip the rest of the world.
REGIONS = {"CN": (COUNTRIES, (73.0, 3.0, 136.0, 54.0)), "CA": (("CA",), (-142.0, 41.0, -52.0, 84.0))}
GEONAMES = "https://download.geonames.org/export/dump/"
GEONAMES_FILES = (*(f"{c}.zip" for c in COUNTRIES), *(f"alternatenames/{c}.zip" for c in COUNTRIES),
                  "admin1CodesASCII.txt", "admin2Codes.txt")


def root() -> Path:
    here = Path(__file__).resolve()
    return next((p for p in here.parents if (p / "pyproject.toml").is_file()), Path.cwd())


def download(url: str, target: Path) -> None:
    if target.is_file():
        print(f"  已有 {target.name}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "mediaking-geo-build"})
    with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    os.replace(part, target)
    print(f"  完成 {target.name}  {target.stat().st_size / 1e6:.1f} MB")


def latest_release() -> str:
    try:
        with urllib.request.urlopen(STAC, timeout=30) as resp:
            value = json.loads(resp.read()).get("latest")
        if isinstance(value, str) and value:
            return value
    except (OSError, ValueError):
        pass
    return FALLBACK_RELEASE


def fetch_overture(out: Path, release: str, source: str | None = None, region: str = "CN") -> None:
    import duckdb

    con = duckdb.connect()
    if source is None:
        con.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'")
    con.execute("SET preserve_insertion_order=false")
    base = source or f"{BUCKET}/{release}/theme=divisions"
    codes, (x0, y0, x1, y1) = REGIONS[region]
    countries = ",".join(f"'{c}'" for c in codes)
    for kind in ("division", "division_area"):
        target = out / f"{kind}.parquet"
        if target.is_file():
            print(f"  已有 {target.name}")
            continue
        print(f"  正在读取 {kind}（几分钟，期间可能没有输出）…", flush=True)
        start = time.time()
        part = out / f"{kind}.part"
        part.unlink(missing_ok=True)
        con.execute(f"""
            COPY (SELECT * FROM read_parquet('{base}/type={kind}/*')
                  WHERE bbox.xmin <= {x1} AND bbox.xmax >= {x0} AND bbox.ymin <= {y1} AND bbox.ymax >= {y0}
                    AND country IN ({countries}))
            TO '{part.as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
        n = con.execute(f"SELECT count(*) FROM read_parquet('{part.as_posix()}')").fetchone()[0]
        if not n:
            raise SystemExit(f"{kind} 没有取到数据，请把这行发给开发者")
        os.replace(part, target)
        print(f"  完成 {target.name}  {n} 行  {target.stat().st_size / 1e6:.1f} MB  {time.time() - start:.0f} 秒")
    con.close()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    region = sys.argv[1].upper() if len(sys.argv) > 1 else "CN"
    if region not in REGIONS:
        raise SystemExit(f"用法：python {Path(__file__).name} [{' | '.join(REGIONS)}]")
    raw = root() / "build_assets" / "geo" / "raw"
    out = raw if region == "CN" else raw / region.lower()
    out.mkdir(parents=True, exist_ok=True)
    print(f"保存到 {out}")
    if region == "CN":
        print("GeoNames 村镇地名")
        for name in GEONAMES_FILES:
            download(GEONAMES + name, out / "geonames" / name)
    release_file = out / "overture_release.txt"
    release = release_file.read_text().strip() if release_file.is_file() else latest_release()
    release_file.write_text(release)
    print(f"Overture 行政区划 {region} {release}")
    fetch_overture(out, release, region=region)
    print("全部完成，可以告诉 Claude 了。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

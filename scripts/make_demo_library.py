"""Build a small *synthetic* personal library for demos/tests.

Downloads freely-licensed photos from Wikimedia Commons and stamps them with fake EXIF
capture times and GPS coordinates so they look like a phone camera roll spanning several
years and trips. Two short videos are generated with ffmpeg (with QuickTime-style
location/creation_time metadata).

    python scripts/make_demo_library.py demo_library
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import piexif
from PIL import Image

UA = {"User-Agent": "mediaking-demo/0.1 (https://github.com/yuanqingfei/meadiaKing)"}

SH = (31.2304, 121.4737)   # 上海 (home)
HZ = (30.2460, 120.1500)   # 杭州
HRB = (45.7560, 126.6420)  # 哈尔滨
SY = (18.2300, 109.5100)   # 三亚
CD = (30.6600, 104.0630)   # 成都
BJ = (39.9050, 116.3970)   # 北京

# (search term, how many, [capture datetimes], (lat, lon))
SCENES = [
    # home life in Shanghai
    ("Shiba Inu dog portrait", 2, ["2022-04-10 10:12", "2024-09-03 17:40"], SH),
    ("birthday cake with candles", 1, ["2023-11-20 20:05"], SH),
    ("latte art coffee cup", 1, ["2025-03-02 15:20"], SH),
    ("The Bund Shanghai night skyline", 2, ["2026-11-08 21:10", "2026-11-08 21:25"], SH),
    ("fireworks night sky", 2, ["2024-02-10 00:05", "2024-02-10 00:12"], SH),  # 春节 2024
    # May-day trip to Hangzhou (2023)
    ("West Lake Hangzhou", 3, ["2023-05-01 09:30", "2023-05-01 11:05", "2023-05-02 08:50"], HZ),
    ("Chinese hot pot restaurant", 2, ["2023-05-01 19:20", "2023-05-01 19:45"], HZ),
    ("Lingyin Temple Hangzhou", 1, ["2023-05-02 14:00"], HZ),
    # Harbin ice festival (winter 2024)
    ("Harbin Ice and Snow World", 2, ["2024-01-20 18:30", "2024-01-20 19:10"], HRB),
    ("snow covered trees winter forest", 1, ["2024-01-21 10:00"], HRB),
    # Sanya beach holiday (summer 2025)
    ("Yalong Bay beach Sanya", 2, ["2025-08-15 09:10", "2025-08-15 10:30"], SY),
    ("seafood platter crab shrimp", 1, ["2025-08-15 19:00"], SY),
    # Chengdu (Feb 2026) — also hot pot, to show time+place disambiguation
    ("Sichuan hotpot spicy", 2, ["2026-02-10 19:30", "2026-02-10 20:00"], CD),
    ("giant panda Chengdu research base", 2, ["2026-02-11 10:00", "2026-02-11 10:20"], CD),
    # National Day in Beijing (2024)
    ("Tiananmen Square", 1, ["2024-10-02 09:00"], BJ),
    ("Great Wall Badaling", 2, ["2024-10-03 11:00", "2024-10-03 11:30"], BJ),
]

VIDEOS = [  # (output name, scene term to borrow frames from, datetime, location)
    ("VID_20250815_beach.mp4", "Yalong Bay beach Sanya", "2025-08-15 11:00", SY),
    ("VID_20240120_ice.mp4", "Harbin Ice and Snow World", "2024-01-20 19:30", HRB),
]


def commons_search(term: str, n: int) -> list[str]:
    params = {
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
        "gsrsearch": term, "gsrlimit": max(10, n * 5), "prop": "imageinfo", "iiprop": "mime|size",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            data = json.load(r)
        if "error" not in data:
            break
        time.sleep(2 + 3 * attempt)  # "cirrussearch-too-busy-error" is transient
    else:
        raise RuntimeError(data["error"].get("code"))
    pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    urls = []
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("mime") == "image/jpeg" and ii.get("width", 0) >= 800:
            title = p["title"].split(":", 1)[1]
            urls.append("https://commons.wikimedia.org/wiki/Special:FilePath/"
                        + urllib.parse.quote(title) + "?width=1024")
        if len(urls) >= n:
            break
    return urls


def to_dms(x: float):
    x = abs(x)
    d = int(x); m = int((x - d) * 60); s = round(((x - d) * 60 - m) * 60 * 100)
    return ((d, 1), (m, 1), (s, 100))


def stamp(path: Path, when: datetime, lat: float, lon: float):
    ts = when.strftime("%Y:%m:%d %H:%M:%S").encode()
    exif = {
        "0th": {piexif.ImageIFD.Make: b"DemoPhone", piexif.ImageIFD.Model: b"MK-1", piexif.ImageIFD.DateTime: ts},
        "Exif": {piexif.ExifIFD.DateTimeOriginal: ts, piexif.ExifIFD.DateTimeDigitized: ts},
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S", piexif.GPSIFD.GPSLatitude: to_dms(lat),
            piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W", piexif.GPSIFD.GPSLongitude: to_dms(lon),
        },
    }
    piexif.insert(piexif.dump(exif), str(path))


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    borrowed: dict[str, list[Path]] = {}
    for term, n, times, (lat, lon) in SCENES:
        try:
            urls = commons_search(term, n)
        except Exception as e:
            print(f"! search failed for {term}: {e}"); continue
        for url, t in zip(urls, times):
            when = datetime.strptime(t, "%Y-%m-%d %H:%M")
            dst = out / f"IMG_{when:%Y%m%d_%H%M%S}.jpg"
            if not dst.exists():
                for attempt in range(4):
                    try:
                        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                            dst.write_bytes(r.read())
                        break
                    except Exception as e:
                        if attempt == 3:
                            raise
                        time.sleep(3 * (attempt + 1))
                Image.open(dst).convert("RGB").save(dst, quality=90)  # drop original metadata
                stamp(dst, when, lat, lon)
                time.sleep(1.0)  # be polite to Wikimedia
            borrowed.setdefault(term, []).append(dst)
            print(f"  {dst.name}  ← {term}")

    for name, term, t, (lat, lon) in VIDEOS:
        srcs = borrowed.get(term) or []
        dst = out / name
        if not srcs or dst.exists():
            continue
        when = datetime.strptime(t, "%Y-%m-%d %H:%M")
        inputs = []
        for s in srcs:
            inputs += ["-loop", "1", "-t", "4", "-i", str(s)]
        n = len(srcs)
        filt = "".join(f"[{i}:v]scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,setsar=1[v{i}];" for i in range(n))
        filt += "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0,format=yuv420p[out]"
        cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", filt, "-map", "[out]", "-r", "24",
               "-metadata", f"creation_time={when:%Y-%m-%dT%H:%M:%S}Z",
               "-metadata", f"location={lat:+.4f}{lon:+.4f}/",
               "-movflags", "+use_metadata_tags", str(dst)]
        subprocess.run(cmd, check=True)
        print(f"  {dst.name}  (video)")
    print(f"done → {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "demo_library"))

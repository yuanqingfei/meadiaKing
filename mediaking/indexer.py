"""Walk a folder, extract metadata, embed photos and sampled video frames, store locally."""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path

from . import config
from .db import DB
from .embed import get_embedder
from .geo import Gazetteer
from .metadata import (
    MediaMeta, file_mtime_dt, have_ffmpeg, load_image, read_image_meta, read_video_meta,
)


def iter_media(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            if fn.startswith("."):
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext in config.IMAGE_EXT:
                yield Path(dirpath) / fn, "photo"
            elif ext in config.VIDEO_EXT:
                yield Path(dirpath) / fn, "video"


def _record(path: Path, kind: str, meta: MediaMeta, gaz: Gazetteer) -> dict:
    st = path.stat()
    if meta.taken_at is None:
        meta.taken_at, meta.time_source = file_mtime_dt(path), "mtime"
    city = city_en = country = None
    if meta.lat is not None and meta.lon is not None:
        c, _ = gaz.nearest(meta.lat, meta.lon)
        city, city_en, country = c.display, c.name_en, c.country
    return dict(
        path=str(path.resolve()), kind=kind, mtime=st.st_mtime, size=st.st_size,
        taken_at=meta.taken_at.isoformat(timespec="seconds"), time_source=meta.time_source,
        lat=meta.lat, lon=meta.lon, city=city, city_en=city_en, country=country,
        width=meta.width, height=meta.height, duration=meta.duration, camera=meta.camera,
    )


def extract_frames(path: Path, duration: float | None):
    """Sample frames from a video with ffmpeg. Returns [(t_seconds, PIL.Image)]."""
    interval = config.VIDEO_MIN_INTERVAL
    if duration:
        interval = max(interval, duration / config.VIDEO_MAX_FRAMES)
    frames = []
    with tempfile.TemporaryDirectory() as td:
        cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps=1/{interval:.3f},scale=448:-2",
               "-frames:v", str(config.VIDEO_MAX_FRAMES), f"{td}/f_%04d.jpg"]
        subprocess.run(cmd, check=False)
        files = sorted(Path(td).glob("f_*.jpg"))
        if not files:  # very short clip: grab the first frame
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", f"{td}/f_0001.jpg"], check=False)
            files = sorted(Path(td).glob("f_*.jpg"))
        for i, f in enumerate(files):
            frames.append((i * interval, load_image(f)))
    return frames


def index_folder(root: Path, db: DB, model_name: str = config.MODEL_NAME, batch_size: int = 16,
                 prune: bool = True) -> dict:
    root = Path(root).expanduser()
    stored_model = db.get_kv("model")
    if stored_model and stored_model != model_name:
        raise SystemExit(f"Index was built with {stored_model}; use the same model or a new --db.")
    gaz = Gazetteer(config.DATA_DIR)
    existing = db.existing()
    seen: set[str] = set()
    todo: list[tuple[Path, str]] = []
    for path, kind in iter_media(root):
        rp = str(path.resolve())
        seen.add(rp)
        st = path.stat()
        old = existing.get(rp)
        if old and old[1] == st.st_mtime and old[2] == st.st_size:
            continue
        todo.append((path, kind))

    stats = {"scanned": len(seen), "new_or_changed": len(todo), "photos": 0, "videos": 0,
             "skipped": 0, "removed": 0}
    if prune:
        root_s = str(root.resolve())
        gone = [p for p in existing if p.startswith(root_s) and p not in seen]
        if gone:
            db.delete_paths(gone)
            stats["removed"] = len(gone)
    if not todo:
        db.commit()
        return stats

    emb = get_embedder(model_name)
    db.set_kv("model", model_name)
    ffmpeg_ok = have_ffmpeg()
    t0 = time.time()

    photos = [p for p, k in todo if k == "photo"]
    videos = [p for p, k in todo if k == "video"]

    for i in range(0, len(photos), batch_size):
        batch = photos[i:i + batch_size]
        recs, imgs = [], []
        for p in batch:
            try:
                meta = read_image_meta(p)
                imgs.append(load_image(p))
                recs.append(_record(p, "photo", meta, gaz))
            except Exception as e:  # corrupt / unsupported file
                print(f"  ! skip {p.name}: {e}")
                stats["skipped"] += 1
        if imgs:
            vecs = emb.images(imgs)
            for rec, v in zip(recs, vecs):
                db.upsert_media(rec, [(0.0, v)])
            db.commit()
            stats["photos"] += len(imgs)
        done = min(i + batch_size, len(photos))
        print(f"  photos {done}/{len(photos)}  ({time.time() - t0:.0f}s)", flush=True)

    for j, p in enumerate(videos, 1):
        if not ffmpeg_ok:
            print("  ! ffmpeg not found, skipping videos")
            stats["skipped"] += len(videos)
            break
        try:
            meta = read_video_meta(p)
            frames = extract_frames(p, meta.duration)
            if not frames:
                raise RuntimeError("no frames decoded")
            vecs = emb.images([im for _, im in frames])
            db.upsert_media(_record(p, "video", meta, gaz), [(t, v) for (t, _), v in zip(frames, vecs)])
            db.commit()
            stats["videos"] += 1
        except Exception as e:
            print(f"  ! skip {p.name}: {e}")
            stats["skipped"] += 1
        print(f"  videos {j}/{len(videos)}  ({time.time() - t0:.0f}s)", flush=True)

    db.commit()
    return stats

"""Walk a folder, extract metadata, embed photos and sampled video frames, store locally."""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import config
from .db import DB
from .embed import get_embedder
from .geo import Gazetteer
from .metadata import (
    MediaMeta, file_mtime_dt, find_ffmpeg, have_ffmpeg, load_image, read_image_meta,
    read_audio_meta, read_video_meta,
)
from .ocr import backfill as ocr_backfill, pending_count as ocr_pending_count
from .screen import ScreenDetector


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
            elif ext in config.AUDIO_EXT:
                yield Path(dirpath) / fn, "audio"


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
        title=meta.title, artist=meta.artist, album=meta.album,
    )


def extract_frames(path: Path, duration: float | None):
    """Sample frames from a video with ffmpeg. Returns [(t_seconds, PIL.Image)]."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("未找到 ffmpeg，无法抽取视频帧")
    interval = config.VIDEO_MIN_INTERVAL
    if duration:
        interval = max(interval, duration / config.VIDEO_MAX_FRAMES)
    frames = []
    with tempfile.TemporaryDirectory() as td:
        cmd = [ffmpeg, "-v", "error", "-i", str(path), "-vf", f"fps=1/{interval:.3f},scale=448:-2",
               "-frames:v", str(config.VIDEO_MAX_FRAMES), f"{td}/f_%04d.jpg"]
        subprocess.run(cmd, check=False)
        files = sorted(Path(td).glob("f_*.jpg"))
        if not files:  # very short clip: grab the first frame
            subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-frames:v", "1", f"{td}/f_0001.jpg"], check=False)
            files = sorted(Path(td).glob("f_*.jpg"))
        for i, f in enumerate(files):
            frames.append((i * interval, load_image(f)))
    return frames


def _backfill_screen(db: DB, detector: ScreenDetector) -> int:
    """Classify media created before the screen filter existed, reusing stored vectors.

    This avoids re-running the image tower over the whole existing library; only text
    prompt encodings are needed. Screen media lose their vectors afterwards.
    """
    rows = db.conn.execute(
        "SELECT m.id, v.vec FROM media m JOIN vectors v ON v.media_id=m.id "
        "WHERE m.screen_score IS NULL ORDER BY m.id, v.t").fetchall()
    if not rows:
        return 0
    grouped: dict[int, list[np.ndarray]] = {}
    for r in rows:
        grouped.setdefault(int(r[0]), []).append(np.frombuffer(r[1], dtype=np.float32))
    mids = list(grouped)
    vecs = np.vstack([np.mean(grouped[mid], axis=0) for mid in mids]).astype(np.float32)
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
    scores, masks = detector.evaluate(vecs)
    for mid, score, blocked in zip(mids, scores, masks):
        db.conn.execute("UPDATE media SET is_screen=?, screen_score=? WHERE id=?",
                        (int(bool(blocked)), float(score), mid))
        if blocked:
            db.conn.execute("DELETE FROM vectors WHERE media_id=?", (mid,))
    db.commit()
    return len(mids)


def _run_ocr(db: DB, stats: dict, emit: Callable[[dict], None]) -> None:
    """OCR newly classified / previously unprocessed screen photos (optional extra)."""
    pending = ocr_pending_count(db)
    if not pending:
        return
    if not config.AUTO_OCR:
        print(f"  OCR skipped for {pending} pending screen/document images "
              "(MEDIAKING_AUTO_OCR=0); rerun index later to OCR them", flush=True)
        return
    result = ocr_backfill(db, progress=emit)
    stats["ocr_processed"] = result.get("processed", 0)
    stats["ocr_with_text"] = result.get("with_text", 0)
    if not result.get("available", True):
        print("  ! OCR 未安装：屏幕/文档照片暂不能按文字搜索（pip install -e '.[ocr]'）", flush=True)
    elif result.get("processed"):
        print(f"  OCR {result['processed']} screen/document images, "
              f"{result['with_text']} with text", flush=True)


def index_folder(root: Path, db: DB, model_name: str = config.MODEL_NAME, batch_size: int = 32,
                 prune: bool = True, progress: Callable[[dict], None] | None = None) -> dict:
    """Index a folder incrementally.

    ``progress`` is an optional UI-facing hook. It receives small JSON-safe event dicts
    (``scan`` / ``photos`` / ``videos``) and is never allowed to break an index run.
    """
    root = Path(root).expanduser()
    stored_model = db.get_kv("model")
    if stored_model and stored_model != model_name:
        raise SystemExit(f"Index was built with {stored_model}; use the same model or a new --db.")

    def emit(event: dict):
        if progress is not None:
            try:
                progress(event)
            except Exception:
                pass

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

    stats = {"scanned": len(seen), "new_or_changed": len(todo), "photos": 0, "videos": 0, "audios": 0,
             "skipped": 0, "removed": 0, "excluded_screen": 0, "reclassified": 0,
             "ocr_processed": 0, "ocr_with_text": 0}
    if prune:
        root_resolved = root.resolve()
        gone = []
        for p in existing:
            if p in seen:
                continue
            try:
                # Path-aware check: C:\Photos must NOT swallow C:\Photos2.
                if Path(p).resolve().is_relative_to(root_resolved):
                    gone.append(p)
            except (OSError, ValueError):
                continue
        if gone:
            db.delete_paths(gone)
            stats["removed"] = len(gone)
    emit({"stage": "scan", "scanned": len(seen), "pending": len(todo), "removed": stats["removed"]})
    unscored = db.conn.execute("SELECT COUNT(*) FROM media WHERE screen_score IS NULL").fetchone()[0]
    ocr_pending = ocr_pending_count(db)
    if not todo and not unscored and not ocr_pending:
        db.commit()
        return stats
    if not todo and not unscored:
        _run_ocr(db, stats, emit)
        db.commit()
        return stats

    # Audio needs only ffmpeg metadata, not the CLIP model. Avoid loading the model
    # for an audio-only import (or when the only pending work is OCR/filter backfill).
    emb = detector = None
    if unscored or any(kind != "audio" for _, kind in todo):
        emb = get_embedder(model_name)
        detector = ScreenDetector(emb)
        if unscored:
            stats["reclassified"] = _backfill_screen(db, detector)
            if stats["reclassified"]:
                print(f"  reclassified {stats['reclassified']} existing items (screen/document filter)", flush=True)
    if not todo:
        _run_ocr(db, stats, emit)
        db.commit()
        return stats
    db.set_kv("model", model_name)
    ffmpeg_ok = have_ffmpeg()
    t0 = time.time()

    photos = [p for p, k in todo if k == "photo"]
    videos = [p for p, k in todo if k == "video"]
    audios = [p for p, k in todo if k == "audio"]
    if videos and not ffmpeg_ok:
        print("  ! 未找到 ffmpeg：视频会被跳过。请安装 FFmpeg，或安装 imageio-ffmpeg 后重试。", flush=True)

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
            scores, blocked = detector.evaluate(vecs)
            for rec, v, score, is_screen in zip(recs, vecs, scores, blocked):
                rec["screen_score"] = float(score)
                rec["is_screen"] = int(bool(is_screen))
                if is_screen:
                    db.upsert_media(rec, [])
                    stats["excluded_screen"] += 1
                else:
                    db.upsert_media(rec, [(0.0, v)])
                    stats["photos"] += 1
            db.commit()
        done = min(i + batch_size, len(photos))
        print(f"  photos {done}/{len(photos)}  ({time.time() - t0:.0f}s)", flush=True)
        emit({"stage": "photos", "done": done, "total": len(photos)})

    for j, p in enumerate(videos, 1):
        if not ffmpeg_ok:
            print("  ! 未找到 ffmpeg，跳过视频（照片不受影响；安装 ffmpeg 后再次索引即可补上）")
            stats["skipped"] += len(videos)
            break
        try:
            meta = read_video_meta(p)
            frames = extract_frames(p, meta.duration)
            if not frames:
                raise RuntimeError("no frames decoded")
            vecs = emb.images([im for _, im in frames])
            rec = _record(p, "video", meta, gaz)
            mean_vec = np.mean(vecs, axis=0)
            mean_vec = mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-8)
            scores, blocked = detector.evaluate(mean_vec)
            rec["screen_score"] = float(scores[0])
            rec["is_screen"] = int(bool(blocked[0]))
            if blocked[0]:
                db.upsert_media(rec, [])
                stats["excluded_screen"] += 1
            else:
                db.upsert_media(rec, [(t, v) for (t, _), v in zip(frames, vecs)])
                stats["videos"] += 1
            db.commit()
        except Exception as e:
            print(f"  ! skip {p.name}: {e}")
            stats["skipped"] += 1
        print(f"  videos {j}/{len(videos)}  ({time.time() - t0:.0f}s)", flush=True)
        emit({"stage": "videos", "done": j, "total": len(videos)})

    for k, p in enumerate(audios, 1):
        try:
            meta = read_audio_meta(p)
            rec = _record(p, "audio", meta, gaz)
            db.upsert_media(rec, [])
            stats["audios"] += 1
            db.commit()
        except Exception as e:
            print(f"  ! skip {p.name}: {e}")
            stats["skipped"] += 1
        print(f"  audios {k}/{len(audios)}  ({time.time() - t0:.0f}s)", flush=True)
        emit({"stage": "audio", "done": k, "total": len(audios)})

    _run_ocr(db, stats, emit)
    db.commit()
    return stats

"""Walk a folder, extract metadata, embed photos and sampled video frames, store locally."""
from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import config
from .acceleration import IndexDevice
from .db import DB
from .embed import get_embedder
from .geo import Gazetteer
from .metadata import (
    MediaMeta, file_mtime_dt, find_ffmpeg, have_ffmpeg, jpeg_frame_filter, load_image, read_image_meta,
    read_audio_meta, read_video_meta,
)
from .ocr import backfill as ocr_backfill, pending_count as ocr_pending_count
from .places import resolve as resolve_place
from .proc import HIDDEN
from .screen import ScreenDetector


def _is_link(entry) -> bool:
    if entry.is_symlink():
        return True
    # A Windows junction (Python < 3.12 does not report it as a link).
    return (sys.platform == "win32"
            and entry.stat(follow_symlinks=False).st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT)


def scan_media(root: Path, onerror=None):
    """Yield ``(path, kind, directory entry)``. Links to other folders are not followed.

    On Windows the entry already carries size and time, so an unchanged file need not be opened."""
    folders = [os.fspath(root)]
    while folders:
        folder = folders.pop()
        try:
            with os.scandir(folder) as it:
                entries = list(it)
        except OSError as exc:
            if onerror is not None:
                onerror(exc)
            continue
        below = []
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    if not _is_link(entry):
                        below.append(entry.path)
                    continue
            except OSError as exc:
                if onerror is not None:
                    onerror(exc)
                continue
            ext = os.path.splitext(entry.name)[1].lower()
            kind = ("photo" if ext in config.IMAGE_EXT else "video" if ext in config.VIDEO_EXT
                    else "audio" if ext in config.AUDIO_EXT else None)
            if kind:
                yield entry.path, kind, entry
        folders.extend(reversed(below))


def iter_media(root: Path, onerror=None):
    for path, kind, _ in scan_media(root, onerror):
        yield Path(path), kind


def _file_key(st):
    # Never match by name or timestamp alone. Some network filesystems lack IDs.
    if not st.st_ino or st.st_nlink != 1:
        return None
    return f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"


def _record(path: Path, kind: str, meta: MediaMeta, gaz: Gazetteer) -> dict:
    st = path.stat()
    if meta.taken_at is None:
        meta.taken_at, meta.time_source = file_mtime_dt(path), "mtime"
    place = resolve_place(meta.lat, meta.lon, meta.place, gaz) if kind != "audio" else {}
    return dict(
        path=str(path.resolve()), kind=kind, file_key=_file_key(st), mtime=st.st_mtime, size=st.st_size,
        taken_at=meta.taken_at.isoformat(timespec="seconds"), time_source=meta.time_source,
        lat=meta.lat, lon=meta.lon, alt=meta.alt, alt_read=1, **place,
        width=meta.width, height=meta.height, duration=meta.duration, camera=meta.camera,
        title=meta.title, artist=meta.artist, album=meta.album,
    )


def extract_frames(path: Path, duration: float | None, *, width: int = 448,
                   max_frames: int = config.VIDEO_MAX_FRAMES):
    """Sample frames from a video with ffmpeg. Returns [(t_seconds, PIL.Image)]."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("未找到 ffmpeg，无法抽取视频帧")
    interval = config.VIDEO_MIN_INTERVAL
    if duration:
        interval = max(interval, duration / max_frames)
    frames = []
    with tempfile.TemporaryDirectory() as td:
        convert = jpeg_frame_filter(width)
        cmd = [ffmpeg, "-v", "error", "-i", str(path), "-vf", f"fps=1/{interval:.3f},{convert}",
               "-frames:v", str(max_frames), f"{td}/f_%04d.jpg"]
        subprocess.run(cmd, check=True, timeout=120, stdin=subprocess.DEVNULL, **HIDDEN)
        files = sorted(Path(td).glob("f_*.jpg"))
        if not files:  # very short clip: grab the first frame
            subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(path), "-vf", convert,
                 "-frames:v", "1", f"{td}/f_0001.jpg"],
                check=True, timeout=120, stdin=subprocess.DEVNULL, **HIDDEN,
            )
            files = sorted(Path(td).glob("f_*.jpg"))
        for i, f in enumerate(files):
            frames.append((i * interval, load_image(f, max(512, width))))
    return frames


def _index_frames(path, duration):
    """Use real keyframe timestamps only when they cover the whole clip."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg or not duration or duration < 2 * config.VIDEO_MIN_INTERVAL:
        return extract_frames(path, duration)
    limit = config.VIDEO_MAX_FRAMES
    step = max(config.VIDEO_MIN_INTERVAL, duration / limit)
    with tempfile.TemporaryDirectory() as td:
        # Select the first keyframe in each time bucket. Do not duplicate frames.
        vf = (f"select='isnan(prev_selected_t)+gt(floor(t/{step}),floor(prev_selected_t/{step}))',"
              f"{jpeg_frame_filter(448)},showinfo")
        cmd = [ffmpeg, "-hide_banner", "-nostats", "-skip_frame", "nokey", "-i", str(path),
               "-vf", vf, "-fps_mode", "passthrough", "-frames:v", str(limit), f"{td}/k_%04d.jpg"]
        try:
            result = subprocess.run(cmd, check=True, timeout=120, stdin=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE, **HIDDEN)
            stamps = [float(t) for t in re.findall(rb"Parsed_showinfo[^\n]*?pts_time:\s*([^\s]+)", result.stderr)]
            files = sorted(Path(td).glob("k_*.jpg"))
            if (len(files) == len(stamps) >= 2 and 0 <= stamps[0] <= step
                    and 0 <= duration - stamps[-1] <= 1.5 * step
                    and all(0 < b - a <= 1.5 * step for a, b in zip(stamps, stamps[1:]))):
                return [(t, load_image(f, 512)) for t, f in zip(stamps, files)]
        except (subprocess.CalledProcessError, OSError, ValueError):
            pass
    return extract_frames(path, duration)


def _prefetch(batches, prepare, wanted, checkpoint):
    """One decode ahead. Only the caller checks SQLite and records completion."""
    def read(paths):
        ready = []
        for path in paths:
            try:
                ready.append((path, prepare(path), None))
            except Exception as exc:
                ready.append((path, None, exc))
        return ready

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="media-read") as pool:
        pending = None
        for batch in batches:
            checkpoint()
            paths = [p for p in batch if wanted(p)]
            previous = pending
            pending = (batch, pool.submit(read, paths))
            if previous:
                yield previous[0], previous[1].result()
        if pending:
            yield pending[0], pending[1].result()


def _embed_frames(emb, images, device=None):
    """Retry smaller batches, keeping frame order and the whole video atomic."""
    try:
        result = device.images(emb, images) if device else emb.images(images)
        if len(result) != len(images):
            raise ValueError("Video frame result length mismatch")
        return result
    except Exception:
        if len(images) <= 1:
            raise
    mid = len(images) // 2
    return np.concatenate((_embed_frames(emb, images[:mid], device), _embed_frames(emb, images[mid:], device)))


def _backfill_screen(db: DB, detector: ScreenDetector, checkpoint=lambda: None) -> int:
    """Reclassify legacy media in bounded groups without splitting a video's frames."""
    last = -1
    total = 0
    while True:
        checkpoint()
        rows = db.conn.execute(
            "WITH batch AS (SELECT id FROM media WHERE id>? AND screen_score IS NULL AND screen_user IS NULL "
            "AND EXISTS (SELECT 1 FROM vectors WHERE media_id=media.id) ORDER BY id LIMIT 256) "
            "SELECT v.media_id, v.vec FROM batch JOIN vectors v ON v.media_id=batch.id "
            "ORDER BY v.media_id, v.t", (last,))
        grouped: dict[int, list[np.ndarray]] = {}
        for mid, blob in rows:
            grouped.setdefault(mid, []).append(np.frombuffer(blob, dtype=np.float32))
        if not grouped:
            return total
        vecs = np.vstack([np.mean(group, axis=0) for group in grouped.values()])
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
        scores, masks = detector.evaluate(vecs)
        with db.conn:
            for mid, score, blocked in zip(grouped, scores, masks, strict=True):
                db.conn.execute("UPDATE media SET is_screen=?, screen_score=? WHERE id=?",
                                (int(bool(blocked)), float(score), mid))
                if blocked:
                    db.conn.execute("DELETE FROM vectors WHERE media_id=?", (mid,))
        total += len(grouped)
        last = max(grouped)


def _run_ocr(db: DB, stats: dict, emit: Callable[[dict], None]) -> None:
    """OCR newly classified / previously unprocessed screen photos (optional extra)."""
    pending = ocr_pending_count(db)
    if not pending:
        return
    if not config.AUTO_OCR:
        print(f"  OCR skipped for {pending} pending screen/document images "
              "(MEDIAKING_AUTO_OCR=0); rerun index later to OCR them", flush=True)
        return
    with db.conn:
        result = ocr_backfill(db, progress=emit)
    stats["ocr_processed"] = result.get("processed", 0)
    stats["ocr_with_text"] = result.get("with_text", 0)
    if not result.get("available", True):
        print("  ! OCR 未安装：屏幕/文档照片暂不能按文字搜索（pip install -e '.[ocr]'）", flush=True)
    elif result.get("processed"):
        print(f"  OCR {result['processed']} screen/document images, "
              f"{result['with_text']} with text", flush=True)


def restore_textless(db: DB, model_name: str, checkpoint: Callable[[], None] = lambda: None) -> int:
    """Return photos to normal search that looked like a screenshot or document but contain no text.

    The visual filter is a guess; OCR is the evidence. Such photos have no stored vector, so they
    are embedded again here.
    """
    rows = db.conn.execute(
        "SELECT m.id, m.path FROM media m JOIN ocr_text o ON o.media_id=m.id "
        "WHERE m.is_screen=1 AND m.screen_user IS NULL AND m.kind='photo' AND length(trim(o.text)) < 4 ORDER BY m.id").fetchall()
    restored = 0
    for start in range(0, len(rows), 16):
        checkpoint()
        items = []
        for row in rows[start:start + 16]:
            try:
                items.append((row["id"], load_image(Path(row["path"]))))
            except Exception:  # noqa: BLE001 - missing or unreadable: leave as it is
                continue
        if not items:
            continue
        vecs = get_embedder(model_name).images([im for _, im in items])
        with db.conn:
            for (mid, _), vec in zip(items, vecs, strict=True):
                db.conn.execute("UPDATE media SET is_screen=0 WHERE id=?", (mid,))
                db.conn.execute("DELETE FROM vectors WHERE media_id=?", (mid,))
                db.conn.execute("INSERT INTO vectors(media_id,t,vec) VALUES(?,0,?)",
                                (mid, np.asarray(vec, dtype=np.float32).tobytes()))
        restored += len(items)
    return restored


def restore_media(db: DB, model_name: str, ids: list[int]) -> tuple[list[int], list[int]]:
    """The user says these are normal photos or videos. Returns ``(restored, unreadable)`` ids."""
    done, failed = [], []
    for mid in ids:
        row = db.conn.execute("SELECT path, kind, is_screen FROM media WHERE id=?", (mid,)).fetchone()
        if row is None or row["kind"] not in ("photo", "video"):
            failed.append(mid)
            continue
        vectors = None
        if row["is_screen"]:                        # hidden media have no stored vector
            path = Path(row["path"])
            try:
                if row["kind"] == "video":
                    frames = extract_frames(path, read_video_meta(path).duration)
                else:
                    frames = [(0.0, load_image(path))]
                if not frames:
                    raise RuntimeError("no frames decoded")
            except Exception as exc:  # noqa: BLE001 - moved away, drive not connected, damaged
                print(f"  ! restore {path}: {exc}", flush=True)
                failed.append(mid)
                continue
            vecs = _embed_frames(get_embedder(model_name), [im for _, im in frames])
            vectors = [(mid, float(t), np.asarray(v, dtype=np.float32).tobytes())
                       for (t, _), v in zip(frames, vecs, strict=True)]
        with db.conn:
            db.conn.execute("UPDATE media SET is_screen=0, screen_user=0 WHERE id=?", (mid,))
            if vectors is not None:
                db.conn.execute("DELETE FROM vectors WHERE media_id=?", (mid,))
                db.conn.executemany("INSERT INTO vectors(media_id,t,vec) VALUES(?,?,?)", vectors)
        done.append(mid)
    return done, failed


def hide_media(db: DB, ids: list[int]) -> list[int]:
    """Undo ``restore_media``: treat these as screenshots/documents, whatever the filter says."""
    done = []
    with db.conn:
        for mid in ids:
            if db.conn.execute("UPDATE media SET is_screen=1, screen_user=1 WHERE id=? "
                               "AND kind IN ('photo','video')", (mid,)).rowcount:
                db.conn.execute("DELETE FROM vectors WHERE media_id=?", (mid,))
                done.append(mid)
    return done


_NO_WORK = dict.fromkeys(("scanned", "new_or_changed", "photos", "videos", "audios", "skipped", "removed",
                          "excluded_screen", "reclassified", "ocr_processed", "ocr_with_text", "deferred", "moved",
                          "protected", "scan_errors"), 0)


def index_folder(root: Path, db: DB, model_name: str = config.MODEL_NAME, batch_size: int = 32,
                 prune: bool = True, progress: Callable[[dict], None] | None = None,
                 *, allow_large_prune: bool = False, defer_ocr: bool = False,
                 min_file_age: float = 0.0,
                 checkpoint: Callable[[], None] = lambda: None,
                 device=None, scanned: Callable[[], None] = lambda: None) -> dict:
    """Index a folder incrementally: list its files, then process what is new or changed.

    The list of files to process is stored before the work starts, so an interrupted run can go on
    with ``finish_todo`` instead of listing everything again. ``scanned`` is called at that point.

    ``progress`` is an optional UI-facing hook. It receives small JSON-safe event dicts
    (``scan`` / ``photos`` / ``videos``) and is never allowed to break an index run.
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(root)
    initial_root = root.stat()
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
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
    checkpoint()
    existing = db.existing()
    key_updates = []
    candidates = []
    seen: set[str] = set()
    todo: list[tuple[Path, str]] = []
    scan_errors = 0
    scan_now = time.time()
    deferred = 0

    def scan_error(exc):
        nonlocal scan_errors
        scan_errors += 1
        print(f"  ! scan: {exc}", flush=True)

    base, real_base = os.fspath(root), str(root.resolve())
    for path, kind, entry in scan_media(root, onerror=scan_error):
        checkpoint()
        try:
            # Links are not followed, so only the root itself can have another real name.
            linked = entry.is_symlink()
            rp = os.path.realpath(path) if linked else os.path.join(real_base, os.path.relpath(path, base)) \
                if base != real_base else path
            st = entry.stat()
            old = existing.get(rp)
            if st.st_nlink == 0 and not linked:
                # Windows: this came with the folder listing. Opening the file as well is slow on hard
                # disks and network drives, and needed only for its identity (hard links, moved files).
                if old and old[4] and old[1] == st.st_mtime and old[2] == st.st_size:
                    seen.add(rp)
                    if len(seen) % 1000 == 0:
                        emit({"stage": "scanning", "scanned": len(seen)})
                    continue
                if existing:
                    st = os.stat(path)
        except (OSError, RuntimeError) as exc:
            scan_error(exc)
            continue
        path = Path(path)
        seen.add(rp)
        if len(seen) % 1000 == 0:
            emit({"stage": "scanning", "scanned": len(seen)})
        key = _file_key(st)
        if old and old[1] == st.st_mtime and old[2] == st.st_size and old[4] in (None, key):
            if key and old[4] is None:
                key_updates.append((key, old[0]))
            continue
        if min_file_age > 0 and 0 <= (scan_now - st.st_mtime) < min_file_age:
            deferred += 1
            continue
        if not old and key and existing:
            candidates.append((path, kind, rp, key))
        else:
            todo.append((path, kind))

    checkpoint()
    root_resolved = root.resolve()
    moved = 0
    for start in range(0, len(key_updates), 1000):
        checkpoint()
        with db.conn:
            db.conn.executemany("UPDATE media SET file_key=? WHERE id=?", key_updates[start:start + 1000])
    for path, kind, rp, key in candidates:
        checkpoint()
        matches = db.conn.execute(
            "SELECT path FROM media WHERE file_key=? AND kind=? LIMIT 2", (key, kind)
        ).fetchall()
        old_path = matches[0][0] if len(matches) == 1 else None
        if old_path and old_path not in seen and not scan_errors:
            try:
                Path(old_path).stat()
            except FileNotFoundError:
                # Recheck the destination and avoid mistaking an offline drive for a move.
                try:
                    if _file_key(path.stat()) == key and Path(old_path).anchor == path.resolve().anchor:
                        with db.conn:
                            db.conn.execute("UPDATE media SET path=? WHERE path=?", (rp, old_path))
                        existing.pop(old_path, None)
                        moved += 1
                        continue
                except OSError as exc:
                    scan_error(exc)
            except OSError as exc:
                scan_error(exc)
        todo.append((path, kind))
    candidates.clear()
    key_updates.clear()

    stats = {**_NO_WORK, "scanned": len(seen), "new_or_changed": len(todo), "deferred": deferred, "moved": moved}
    if prune:
        gone = []
        in_root = 0
        for p in existing:
            checkpoint()
            # Stored paths are already resolved. Avoid resolving an offline tree.
            if not Path(p).is_relative_to(root_resolved):
                continue
            in_root += 1
            if p not in seen:
                gone.append(p)
        large = len(gone) >= 100 or (len(gone) >= 5 and len(gone) * 5 >= in_root)
        if gone and not scan_errors and (allow_large_prune or not large):
            # Recheck missing paths and root availability before committing deletes.
            missing = []
            for p in gone:
                checkpoint()
                try:
                    Path(p).stat()
                except FileNotFoundError:
                    missing.append(p)
                except OSError as exc:
                    scan_error(exc)
                    break
            try:
                if not os.path.samestat(initial_root, root.stat()):
                    scan_error(OSError(f"Directory changed while scanning: {root}"))
            except OSError as exc:
                scan_error(exc)
            if not scan_errors:
                with db.conn:
                    db.delete_paths(missing)
                stats["removed"] = len(missing)
        stats["protected"] = len(gone) - stats["removed"]
        if stats["protected"]:
            print(f"  ! retained {stats['protected']} unseen records under {root}", flush=True)
    stats["scan_errors"] = scan_errors
    del existing, seen
    db.save_todo(real_base, todo)
    scanned()
    emit({"stage": "scan", "scanned": stats["scanned"], "pending": len(todo), "removed": stats["removed"]})
    return _process(root, db, todo, stats, device=device, model_name=model_name, batch_size=batch_size, emit=emit,
                    checkpoint=checkpoint, defer_ocr=defer_ocr, gaz=gaz)


def finish_todo(root: Path, db: DB, model_name: str = config.MODEL_NAME, batch_size: int = 32,
                progress: Callable[[dict], None] | None = None, *, min_file_age: float = 0.0,
                checkpoint: Callable[[], None] = lambda: None, device=None) -> dict | None:
    """Process what an interrupted run left over, without listing the folder. ``None``: nothing left.

    The list may be old, so every file is looked at again first: one that is gone, already done or
    just being written is left to the next scan."""
    root = Path(root).expanduser()
    todo = db.todo(str(root.resolve()))
    if not todo:
        return None

    def emit(event: dict):
        if progress is not None:
            try:
                progress(event)
            except Exception:
                pass

    def wanted(path: Path) -> bool:
        try:
            st = path.stat()
        except OSError:
            _require_root(root)
            return False
        if min_file_age > 0 and 0 <= (time.time() - st.st_mtime) < min_file_age:
            return False
        row = db.conn.execute("SELECT mtime,size FROM media WHERE path=?", (str(path),)).fetchone()
        return row is None or (row[0], row[1]) != (st.st_mtime, st.st_size)

    emit({"stage": "leftover", "pending": len(todo)})
    stats = {**_NO_WORK, "new_or_changed": len(todo)}
    return _process(root, db, todo, stats, device=device, model_name=model_name, batch_size=batch_size, emit=emit,
                    checkpoint=checkpoint, defer_ocr=True, gaz=Gazetteer(config.DATA_DIR), wanted=wanted)


def _require_root(root: Path) -> None:
    """A drive unplugged during the run must stop it, not mark every remaining file as unreadable."""
    if not root.is_dir():
        raise NotADirectoryError(f"文件夹已断开：{root}。重新连接后再次开始索引，会接着完成剩下的文件。")


def _process(root: Path, db: DB, todo: list[tuple[Path, str]], stats: dict, *, model_name: str, batch_size: int,
             emit: Callable[[dict], None], checkpoint: Callable[[], None], defer_ocr: bool, gaz: Gazetteer,
             device=None, wanted: Callable[[Path], bool] = lambda path: True) -> dict:
    real_root = str(root.resolve())
    device = device or IndexDevice(db.get_kv("index_gpu") != "off")
    # Audio never receives a screen score. Only stored visual vectors can be rescored.
    unscored = db.conn.execute(
        "SELECT 1 FROM media m JOIN vectors v ON v.media_id=m.id "
        "WHERE m.screen_score IS NULL AND m.screen_user IS NULL LIMIT 1").fetchone()
    ocr_pending = 0 if defer_ocr else ocr_pending_count(db)
    if not todo and not unscored and not ocr_pending:
        db.commit()
        return stats
    if not todo and not unscored:
        if not defer_ocr:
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
            stats["reclassified"] = _backfill_screen(db, detector, checkpoint)
            if stats["reclassified"]:
                print(f"  reclassified {stats['reclassified']} existing items (screen/document filter)", flush=True)
    if not todo:
        if not defer_ocr:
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

    def skip(path, exc):
        _require_root(root)
        print(f"  ! skip {path}: {exc}", flush=True)
        stats["skipped"] += 1
        emit({"stage": "skip", "path": str(path), "error": str(exc)})

    def store_photos(items):
        checkpoint()
        # Keep each record paired with its image even when metadata extraction fails.
        try:
            vecs = device.images(emb, [im for _, im in items])
            scores, blocked = detector.evaluate(vecs)
            if not len(items) == len(vecs) == len(scores) == len(blocked):
                raise ValueError("Image batch result length mismatch")
        except Exception as exc:
            if len(items) == 1:
                skip(items[0][0]["path"], exc)
                return
            print(f"  ! retrying {len(items)} photos in smaller batches: {exc}", flush=True)
        else:
            # Storage failures must roll back and propagate, never retry as bad images.
            with db.conn:
                for (rec, _), v, score, is_screen in zip(items, vecs, scores, blocked):
                    rec["screen_score"] = float(score)
                    choice = db.screen_choice(rec["path"])
                    is_screen = is_screen if choice is None else choice
                    rec["is_screen"] = int(bool(is_screen))
                    db.upsert_media(rec, [] if is_screen else [(0.0, v)])
                    stats["excluded_screen" if is_screen else "photos"] += 1
            return
        # Leave the exception scope before retrying to release inference buffers.
        mid = len(items) // 2
        store_photos(items[:mid])
        store_photos(items[mid:])

    def prepare_photo(p):
        return _record(p, "photo", read_image_meta(p), gaz), load_image(p)

    batches = (photos[i:i + batch_size] for i in range(0, len(photos), batch_size))
    for i, (batch, ready) in enumerate(_prefetch(batches, prepare_photo, wanted, checkpoint)):
        checkpoint()
        items = []
        for p, pair, error in ready:
            if error:
                skip(p, error)
            else:
                items.append(pair)
        if items:
            store_photos(items)
        db.todo_done(real_root, batch)
        done = min((i + 1) * batch_size, len(photos))
        print(f"  photos {done}/{len(photos)}  ({time.time() - t0:.0f}s)", flush=True)
        emit({"stage": "photos", "done": done, "total": len(photos)})

    def prepare_video(p):
        meta = read_video_meta(p)
        return meta, _index_frames(p, meta.duration)

    if videos and not ffmpeg_ok:
        stats["skipped"] += len(videos)
        db.todo_done(real_root, videos)
        videos = []
    clips = _prefetch(([p] for p in videos), prepare_video, wanted, checkpoint)
    for j, ([p], ready) in enumerate(clips, 1):
        checkpoint()
        if not ready:
            db.todo_done(real_root, [p])
            continue
        try:
            _, pair, error = ready[0]
            if error:
                raise error
            meta, frames = pair
            if not frames:
                raise RuntimeError("no frames decoded")
            vecs = _embed_frames(emb, [im for _, im in frames], device)
            rec = _record(p, "video", meta, gaz)
            mean_vec = np.mean(vecs, axis=0)
            mean_vec = mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-8)
            scores, mask = detector.evaluate(mean_vec)
            choice = db.screen_choice(rec["path"])
            blocked = bool(mask[0]) if choice is None else bool(choice)
            rec["screen_score"] = float(scores[0])
            rec["is_screen"] = int(blocked)
            vectors = [] if blocked else [(t, v) for (t, _), v in zip(frames, vecs)]
        except Exception as exc:
            skip(p, exc)
        else:
            with db.conn:
                db.upsert_media(rec, vectors)
            stats["excluded_screen" if blocked else "videos"] += 1
        db.todo_done(real_root, [p])
        print(f"  videos {j}/{len(videos)}  ({time.time() - t0:.0f}s)", flush=True)
        emit({"stage": "videos", "done": j, "total": len(videos)})

    for k, p in enumerate(audios, 1):
        checkpoint()
        if not wanted(p):
            db.todo_done(real_root, [p])
            continue
        try:
            meta = read_audio_meta(p)
            rec = _record(p, "audio", meta, gaz)
        except Exception as exc:
            skip(p, exc)
        else:
            with db.conn:
                db.upsert_media(rec, [])
            stats["audios"] += 1
        db.todo_done(real_root, [p])
        print(f"  audios {k}/{len(audios)}  ({time.time() - t0:.0f}s)", flush=True)
        emit({"stage": "audio", "done": k, "total": len(audios)})

    if not defer_ocr:
        _run_ocr(db, stats, emit)
    db.commit()
    return stats

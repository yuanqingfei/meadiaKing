"""Service layer: JSON-safe API + background index jobs.

The HTTP server (``server.py``) is a thin adapter over this class. Keeping serialization
and job state here means a future desktop/mobile client can reuse the same contract.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import time
import threading
import traceback
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, fields as dataclass_fields
from datetime import datetime
from pathlib import Path

import psutil

from . import config, ocr, place_report
from .db import DB
from .engine import MediaEngine
from .indexer import hide_media, restore_media, restore_textless
from .places import COLUMNS, full_address, release_places
from .search import search_confidence, search_confidence_for_page

_BAD_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_MEDIA_EXT = config.IMAGE_EXT | config.VIDEO_EXT | config.AUDIO_EXT


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(256 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _place_fields(rec) -> dict:
    return {"district": rec.get("district"), "address": full_address({k: rec.get(k) for k in COLUMNS}),
            "place_near": rec.get("place_source") == "near"}


class ServiceError(Exception):
    """An expected, user-facing error with an HTTP-ish status and stable code."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class _Stopped(Exception):
    pass


_TERMINAL = {"done", "cancelled", "error"}


@dataclass
class Job:
    id: str
    state: str
    folders: list[str]
    created_at: str
    updated_at: str
    kind: str = "index"
    model: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    progress: dict = field(default_factory=dict)
    stats: dict | None = None
    error: str | None = None
    auto: bool = False
    min_file_age: float = 0.0
    held: bool = False          # was only waiting when the app stopped; follows the interrupted task

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "model": self.model,
            "state": self.state,
            "folders": list(self.folders),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "progress": dict(self.progress),
            "stats": self.stats,
            "error": self.error,
            "auto": bool(self.auto),
            "min_file_age": float(self.min_file_age),
            "held": bool(self.held),
        }


_JOB_FIELDS = {f.name for f in dataclass_fields(Job)}


class MediaService:
    """Application service used by HTTP (and any other future client)."""

    def __init__(self, db_path: str | Path | None = None, model_name: str | None = None,
                 *, auto_index_minutes: int | None = None):
        self.engine = MediaEngine(db_path)
        self.model_name = model_name
        self._lock = threading.RLock()
        self._process = psutil.Process()
        self._peak_rss = 0
        self._jobs: dict[str, Job] = {}
        self._active_job_id: str | None = None
        self._hold = False                  # no task may start while the index is saved or replaced
        self._stop_event = threading.Event()
        self._auto_wake = threading.Event()
        self._auto_thread: threading.Thread | None = None
        self._last_auto_check: str | None = None
        self._auto_index_minutes = self._init_auto_index_minutes(auto_index_minutes)
        if self.engine.db_path.exists():
            db = DB(self.engine.db_path)
            try:
                self.engine.index_device.configure(db.get_kv("index_gpu") != "off")
            finally:
                db.conn.close()

        self._queue_file = self.engine.db_path.with_name(self.engine.db_path.name + ".jobs.json")
        if self._queue_file.exists():
            with self._lock:
                interrupted = False
                for raw in json.loads(self._queue_file.read_text(encoding="utf-8")):
                    data = {k: v for k, v in raw.items() if k in _JOB_FIELDS}
                    job = Job(**data)
                    if job.state in ("running", "pausing"):
                        job.state = "paused"
                        interrupted = True
                    elif job.state == "cancelling":
                        job.state = "cancelled"
                    self._jobs[job.id] = job
                if interrupted:
                    # Do not jump to another folder while the interrupted one waits for the user.
                    for job in self._jobs.values():
                        if job.state == "queued":
                            job.state, job.held = "paused", True
                self._dispatch()
        if self._auto_index_minutes > 0:
            self._ensure_auto_thread()

    @staticmethod
    def _validate_auto_minutes(minutes) -> int:
        if isinstance(minutes, bool):
            raise ServiceError("invalid_interval", "自动索引间隔必须是 0 到 1440 之间的整数分钟")
        try:
            value = int(minutes)
        except (TypeError, ValueError):
            raise ServiceError("invalid_interval", "自动索引间隔必须是 0 到 1440 之间的整数分钟") from None
        if not (0 <= value <= 1440):
            raise ServiceError("invalid_interval", "自动索引间隔必须是 0 到 1440 之间的整数分钟")
        return value

    def _init_auto_index_minutes(self, override: int | None) -> int:
        if override is not None:
            value = self._validate_auto_minutes(override)
            db = DB(self.engine.db_path)
            try:
                db.set_kv("auto_index_minutes", str(value))
            finally:
                db.conn.close()
            return value
        if self.engine.db_path.exists():
            db = DB(self.engine.db_path)
            try:
                stored = db.get_kv("auto_index_minutes")
            finally:
                db.conn.close()
            if stored is not None:
                try:
                    value = int(stored)
                    if 0 <= value <= 1440:
                        return value
                except ValueError:
                    pass
        return max(0, min(1440, int(config.AUTO_INDEX_MINUTES)))

    def close(self) -> None:
        self._stop_event.set()
        self._auto_wake.set()
        t = self._auto_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    def pause_active(self) -> None:
        """Ask the running job to stop at its next checkpoint (used on quit); it stays resumable."""
        with self._lock:
            if self._active_job_id is not None:
                try:
                    self.control_job(self._active_job_id, "pause")
                except (ServiceError, OSError):
                    pass

    def _ensure_auto_thread(self) -> None:
        with self._lock:
            if self._stop_event.is_set():
                return
            if self._auto_thread is None or not self._auto_thread.is_alive():
                self._auto_thread = threading.Thread(
                    target=self._auto_loop, name="mediaking-auto-index", daemon=True,
                )
                self._auto_thread.start()

    def auto_index_status(self) -> dict:
        with self._lock:
            return {
                "minutes": self._auto_index_minutes,
                "last_check_at": self._last_auto_check,
            }

    def set_index_gpu(self, enabled):
        if not isinstance(enabled, bool):
            raise ServiceError("invalid_gpu", "显卡开关必须是布尔值")
        db = DB(self.engine.db_path)
        try:
            db.set_kv("index_gpu", "auto" if enabled else "off")
        finally:
            db.conn.close()
        self.engine.index_device.configure(enabled)
        return self.engine.index_device.status()

    def set_auto_index(self, minutes) -> dict:
        value = self._validate_auto_minutes(minutes)
        db = DB(self.engine.db_path)
        try:
            db.set_kv("auto_index_minutes", str(value))
        finally:
            db.conn.close()
        with self._lock:
            self._auto_index_minutes = value
        if value > 0:
            self._ensure_auto_thread()
        self._auto_wake.set()
        return self.auto_index_status()

    def configured_folders(self) -> list[str]:
        if not self.engine.db_path.exists():
            return []
        db = DB(self.engine.db_path)
        try:
            raw = db.get_kv("indexed_folders") or "[]"
        finally:
            db.conn.close()
        try:
            folders = json.loads(raw)
        except (TypeError, ValueError):
            return []
        if not isinstance(folders, list):
            return []
        out: list[str] = []
        for f in folders:
            if isinstance(f, str):
                p = Path(f)
                if p.is_dir():
                    resolved = str(p.resolve())
                    if resolved not in out:
                        out.append(resolved)
        return out

    def run_auto_index_once(self, *, min_file_age: float | None = None) -> dict | None:
        with self._lock:
            self._last_auto_check = _now_iso()
            if self._active_job_id is not None or self.outstanding_jobs():
                return None
            folders = self.configured_folders()
            if not folders:
                return None
            age = config.AUTO_INDEX_MIN_FILE_AGE if min_file_age is None else float(min_file_age)
            return self._enqueue("index", folders, auto=True, min_file_age=age)

    def _auto_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                mins = self._auto_index_minutes
            if mins <= 0:
                self._auto_wake.wait(timeout=60)
                self._auto_wake.clear()
                continue
            woken = self._auto_wake.wait(timeout=mins * 60)
            if self._stop_event.is_set():
                break
            if woken:
                self._auto_wake.clear()
                continue
            try:
                self.run_auto_index_once()
            except Exception:  # noqa: BLE001
                traceback.print_exc()

    # ------------------------------------------------------------------ read API
    def stats(self) -> dict:
        data = self.engine.stats()
        data["auto_index"] = self.auto_index_status()
        data["index_gpu"] = self.engine.index_device.status()
        data["last_folders"] = self._last_folders() or data["folders"]
        return data

    def _last_folders(self) -> list[str]:
        """Folders of the most recent request, finished or not."""
        db = DB(self.engine.db_path)
        try:
            folders = json.loads(db.get_kv("last_folders") or "[]")
        except ValueError:
            folders = []
        finally:
            db.conn.close()
        if folders:
            return folders
        # Index made by an older version: use its latest unfinished task.
        return next((j["folders"] for j in self.outstanding_jobs()
                     if j["kind"] == "index" and not j["auto"]), [])

    @staticmethod
    def _validate_offset(offset) -> int:
        if isinstance(offset, bool):
            raise ServiceError("invalid_offset", "offset 必须是非负整数")
        try:
            value = int(offset)
        except (TypeError, ValueError):
            raise ServiceError("invalid_offset", "offset 必须是非负整数") from None
        if value < 0:
            raise ServiceError("invalid_offset", "offset 必须是非负整数")
        return value

    def search(self, query: str, top_k: int = 20, min_score: float | None = None,
               now: str | datetime | None = None, *, offset: int = 0,
               collapse_bursts: bool = False) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise ServiceError("invalid_query", "请输入要搜索的内容")
        try:
            top_k = int(top_k)
        except (TypeError, ValueError):
            raise ServiceError("invalid_top_k", "top_k 必须是整数") from None
        top_k = max(1, min(top_k, 200))
        offset = self._validate_offset(offset)
        collapse_bursts = bool(collapse_bursts)

        now_dt: datetime | None = None
        if isinstance(now, datetime):
            now_dt = now
        elif isinstance(now, str) and now.strip():
            try:
                now_dt = datetime.fromisoformat(now.strip().replace("Z", "+00:00"))
            except ValueError:
                raise ServiceError("invalid_now", "now 需要是 ISO 时间") from None
        if now_dt is not None and now_dt.tzinfo is not None:
            # Photo EXIF times are stored as local wall-clock (naive) datetimes.
            now_dt = now_dt.astimezone().replace(tzinfo=None)

        if min_score is not None:
            try:
                min_score = float(min_score)
            except (TypeError, ValueError):
                raise ServiceError("invalid_min_score", "min_score 必须是数字") from None

        page = self.engine.search_page(
            query.strip(), offset=offset, limit=top_k, min_score=min_score,
            now=now_dt, collapse_bursts=collapse_bursts,
        )
        q = page.query
        confidence = search_confidence_for_page(page)
        out_hits = []
        for rank, h in enumerate(page.hits, page.offset + 1):
            rec = h.rec
            score_val = round(float(h.score), 4) if h.score is not None else None
            item = {
                "rank": rank,
                "id": rec["id"],
                "name": Path(rec["path"]).name,
                "kind": rec["kind"],
                "taken_at": rec["taken_at"].isoformat(timespec="seconds") if rec.get("taken_at") else None,
                "city": rec.get("city"),
                **_place_fields(rec),
                "country": rec.get("country"),
                "width": rec.get("width"),
                "height": rec.get("height"),
                "duration": rec.get("duration"),
                "title": rec.get("title"),
                "artist": rec.get("artist"),
                "album": rec.get("album"),
                "score": score_val,
                "best_t": round(float(h.best_t), 2) if h.best_t is not None else None,
                "low_relevance": bool(
                    page.relevance_floor is not None
                    and score_val is not None
                    and score_val < page.relevance_floor
                ),
                "burst_count": h.burst_count,
            }
            if h.burst_count > 1 and h.burst:
                item["burst_items"] = [
                    {
                        "id": m.rec["id"],
                        "name": Path(m.rec["path"]).name,
                        "kind": m.rec["kind"],
                        "taken_at": m.rec["taken_at"].isoformat(timespec="seconds")
                        if m.rec.get("taken_at") else None,
                        "city": m.rec.get("city"),
                        **_place_fields(m.rec),
                        "country": m.rec.get("country"),
                        "width": m.rec.get("width"),
                        "height": m.rec.get("height"),
                        "duration": m.rec.get("duration"),
                        "score": round(float(m.score), 4) if m.score is not None else None,
                        "best_t": round(float(m.best_t), 2) if m.best_t is not None else None,
                    }
                    for m in h.burst
                ]
            out_hits.append(item)
        return {
            "query": query.strip(),
            "explain": list(q.explain),
            "semantic": q.semantic,
            "kind": q.kind,
            "count": len(out_hits),
            "offset": page.offset,
            "limit": page.limit,
            "has_more": page.has_more,
            "next_offset": page.offset + len(out_hits) if page.has_more else None,
            "total_matched": page.total_matched,
            "total_groups": page.total_groups,
            "candidate_count": page.candidate_count,
            "collapsed_items": page.collapsed_items,
            "collapse_bursts": collapse_bursts,
            "relevance_floor": page.relevance_floor,
            "confidence": confidence,
            "hits": out_hits,
        }

    def search_text(self, query: str, top_k: int = 20, *, offset: int = 0) -> dict:
        """Search text recognised in screen/document photos (separate from photo search)."""
        if not isinstance(query, str) or not query.strip():
            raise ServiceError("invalid_query", "请输入要搜索的图片文字")
        try:
            top_k = int(top_k)
        except (TypeError, ValueError):
            raise ServiceError("invalid_top_k", "top_k 必须是整数") from None
        top_k = max(1, min(top_k, 200))
        offset = self._validate_offset(offset)
        pool_k = min(5000, offset + top_k + 1)
        all_hits = self.engine.search_text(query.strip(), top_k=pool_k)
        hits = all_hits[offset:offset + top_k]
        has_more = len(all_hits) > offset + len(hits)
        return {
            "query": query.strip(),
            "count": len(hits),
            "offset": offset,
            "limit": top_k,
            "has_more": has_more,
            "next_offset": offset + len(hits) if has_more else None,
            "hits": hits,
        }

    # ------------------------------------------------------------------ index jobs
    def start_index(self, folders: str | list[str]) -> dict:
        raw_folders = folders.splitlines() if isinstance(folders, str) else folders
        if not isinstance(raw_folders, (list, tuple)):
            raise ServiceError("invalid_folders", "folders 必须是路径数组或每行一个路径的文本")
        cleaned: list[str] = []
        for raw in raw_folders:
            if not isinstance(raw, str):
                raise ServiceError("invalid_folders", "文件夹路径必须是文本")
            text = raw.strip().strip('"')
            if not text:
                continue
            p = Path(text).expanduser()
            if not p.exists():
                raise ServiceError("folder_not_found", f"文件夹不存在：{p}")
            if not p.is_dir():
                raise ServiceError("not_a_folder", f"不是文件夹：{p}")
            resolved = str(p.resolve())
            if resolved not in cleaned:
                cleaned.append(resolved)
        if not cleaned:
            raise ServiceError("no_folders", "请至少填写一个照片文件夹")

        db = DB(self.engine.db_path)
        try:
            # Remembered right away: ``indexed_folders`` only lists folders that were finished.
            db.set_kv("last_folders", json.dumps(cleaned, ensure_ascii=False))
        finally:
            db.conn.close()
        with self._lock:
            return self._enqueue("index", cleaned, resume=True)

    def start_ocr(self):
        if not ocr.is_available():
            raise ServiceError("ocr_unavailable", "当前版本没有安装图片文字识别组件", 409)
        with self._lock:
            return self._enqueue("ocr", [], resume=True)

    def start_faces(self):
        """Opt in to people recognition and scan everything not scanned yet."""
        self.engine.people.enable()
        with self._lock:
            return self._enqueue("faces", [], resume=True)

    def excluded(self, view: str = "hidden", offset: int = 0, limit: int = 60) -> dict:
        """Media kept out of normal search, the likeliest mistakes first; or what the user put back."""
        where = {"hidden": "m.is_screen=1", "restored": "m.is_screen=0 AND m.screen_user=0"}.get(view)
        if where is None:
            raise ServiceError("invalid_view", "未知的查看方式", 400)
        db = DB(self.engine.db_path)
        try:
            total = db.conn.execute(f"SELECT count(*) FROM media m WHERE {where}").fetchone()[0]
            rows = db.conn.execute(
                "SELECT m.*, o.text AS ocr FROM media m LEFT JOIN ocr_text o ON o.media_id=m.id "
                f"WHERE {where} ORDER BY m.screen_score, m.id LIMIT ? OFFSET ?", (limit, offset)).fetchall()
        finally:
            db.conn.close()
        items = []
        for row in map(dict, rows):
            text = " ".join((row["ocr"] or "").split())
            items.append({"id": row["id"], "name": Path(row["path"]).name, "kind": row["kind"],
                          "taken_at": row["taken_at"], "city": row["city"], "score": None, "best_t": None,
                          "text": text[:80], **_place_fields(row)})
        return {"view": view, "total": total, "offset": offset, "items": items}

    def set_excluded(self, ids, hidden: bool) -> dict:
        """Put media back into normal search, or take them out again. Small batches: the UI waits."""
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 16
                or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids)):
            raise ServiceError("invalid_ids", "每次请选择 1–16 张", 400)
        db = DB(self.engine.db_path)
        try:
            if hidden:
                done, failed = hide_media(db, ids), []
            else:
                done, failed = restore_media(db, db.get_kv("model") or self.model_name or config.MODEL_NAME, ids)
        finally:
            db.conn.close()
        if done:
            self.engine.invalidate()
        if done and not hidden and self.engine.people.wants_scan():
            with self._lock:
                self._enqueue("faces", [])
        return {"done": done, "failed": failed}

    def fill_places(self) -> dict | None:
        """Work out addresses for media indexed by an older version (no-op when nothing is pending)."""
        if not self.engine.db_path.exists():
            return None
        db = DB(self.engine.db_path)
        try:
            pending = place_report.pending_count(db) + place_report.canada_pending(db) \
                + place_report.altitude_pending(db)
        finally:
            db.conn.close()
        if not pending:
            return None
        with self._lock:
            return self._enqueue("places", [])

    def clear_faces(self) -> dict:
        with self._lock:
            if any(j.kind == "faces" and j.state not in _TERMINAL for j in self._jobs.values()):
                raise ServiceError("job_in_progress", "人物识别正在进行，请先取消任务再清除", 409)
            self.engine.people.clear()
        return {"ok": True}

    def upload_media(self, filename: str, stream, content_length: int,
                     *, mtime: float | None = None, trigger_index: bool = True,
                     subfolder: str = "手机上传") -> dict:
        if isinstance(content_length, bool):
            raise ServiceError("invalid_length", "无效的文件大小", 400)
        try:
            total_bytes = int(content_length)
        except (TypeError, ValueError):
            raise ServiceError("invalid_length", "无效的文件大小", 400) from None
        if total_bytes <= 0:
            raise ServiceError("empty_upload", "上传文件为空", 400)
        if total_bytes > config.MAX_UPLOAD_BYTES:
            raise ServiceError("payload_too_large", "上传文件超过大小限制", 413)

        raw_name = Path(str(filename or "").replace("\\", "/")).name.strip().lstrip(".")
        clean_name = _BAD_FILENAME_CHARS.sub("_", raw_name).strip()
        if not clean_name:
            raise ServiceError("invalid_filename", "无效的文件名", 400)
        ext = os.path.splitext(clean_name)[1].lower()
        if ext not in _MEDIA_EXT:
            raise ServiceError(
                "unsupported_media",
                f"不支持的文件格式：{ext or '无扩展名'}（仅支持照片、视频、音频）",
                400,
            )

        folders = self.configured_folders()
        if not folders:
            raise ServiceError(
                "no_folders",
                "请先在「相册与索引」中添加至少一个相册文件夹，导入的文件会保存在里面。",
                400,
            )
        root_dir = Path(folders[0]).resolve()
        raw_sub = Path(str(subfolder or "手机上传").replace("\\", "/")).name.strip().lstrip(".")
        sub = _BAD_FILENAME_CHARS.sub("_", raw_sub).strip() or "手机上传"
        target_dir = (root_dir / sub).resolve()
        if target_dir.parent != root_dir:
            raise ServiceError("invalid_subfolder", "无效的保存目录", 400)
        target_dir.mkdir(parents=True, exist_ok=True)

        tmp_path = target_dir / f".uploading_{uuid.uuid4().hex}.tmp"
        digest = hashlib.sha256()
        remaining = total_bytes
        try:
            with tmp_path.open("wb") as out:
                while remaining > 0:
                    chunk = stream.read(min(256 * 1024, remaining))
                    if not chunk:
                        raise ServiceError("incomplete_upload", "文件上传中断，未保存不完整文件", 400)
                    out.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
                out.flush()
                os.fsync(out.fileno())
            if mtime is not None:
                try:
                    mt = float(mtime)
                    if 0 < mt <= time.time() + 86400:
                        os.utime(tmp_path, (mt, mt))
                except (TypeError, ValueError, OSError):
                    pass

            file_hash = digest.hexdigest()
            stem, suffix = os.path.splitext(clean_name)
            with self._lock:
                n = 0
                while True:
                    cand_name = clean_name if n == 0 else f"{stem}_{n}{suffix}"
                    candidate = target_dir / cand_name
                    if not candidate.exists():
                        os.replace(tmp_path, candidate)
                        duplicate = False
                        break
                    try:
                        if candidate.stat().st_size == total_bytes and _sha256_file(candidate) == file_hash:
                            tmp_path.unlink(missing_ok=True)
                            duplicate = True
                            break
                    except OSError:
                        pass
                    n += 1
                job = self._enqueue("index", folders) if trigger_index else None
            return {
                "ok": True,
                "name": candidate.name,
                "path": str(candidate),
                "bytes": total_bytes,
                "duplicate": duplicate,
                "job": job,
            }
        finally:
            tmp_path.unlink(missing_ok=True)

    def _enqueue(self, kind, folders, *, auto: bool = False, min_file_age: float = 0.0,
                 resume: bool = False):
        """Queue a job once. ``resume``: the user pressed start, so continue a paused twin."""
        for old in self._jobs.values():
            if (old.kind == kind and old.folders == folders and old.state not in _TERMINAL
                    and old.state != "cancelling"):
                if resume and old.state == "paused":
                    return self.control_job(old.id, "resume")
                return old.to_dict()
        if resume:
            for old in self._jobs.values():             # the new task does this work anyway
                if (kind == "index" and old.kind == kind and old.state == "paused"
                        and set(old.folders) <= set(folders)):
                    old.state = "cancelled"
                    old.finished_at = old.updated_at = _now_iso()
        now = _now_iso()
        job = Job(uuid.uuid4().hex[:12], "queued", folders, now, now,
                  kind=kind, model=self.model_name, auto=auto, min_file_age=min_file_age)
        self._jobs[job.id] = job
        try:
            self._save()
        except OSError:
            self._jobs.pop(job.id)
            raise
        self._dispatch()
        return job.to_dict()

    def _save(self):
        # Store beside the index, independently of potentially long SQLite writes.
        finished = [j.id for j in self._jobs.values() if j.state in _TERMINAL]
        for key in finished[:-20]:
            self._jobs.pop(key)
        path = self._queue_file
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, filename = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump([j.to_dict() for j in self._jobs.values()], f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(filename, path)
        finally:
            Path(filename).unlink(missing_ok=True)

    def require_idle(self) -> None:
        with self._lock:
            if self._active_job_id or self._hold:
                raise ServiceError("job_in_progress", "后台任务正在运行。请先在「相册与索引」里暂停它，再备份或恢复。", 409)

    @contextmanager
    def exclusive(self):
        """Keep background tasks away from the index; paused and new ones wait until this is over."""
        with self._lock:
            self.require_idle()
            self._hold = True
        try:
            yield
        finally:
            with self._lock:
                self._hold = False
                self._dispatch()

    def replace_index(self, source: Path) -> None:
        """Copy another index over the current one, in one transaction. Call within ``exclusive``."""
        with self.engine._index_lock:
            self.engine.invalidate()
            with (closing(sqlite3.connect(str(source))) as src,
                  closing(sqlite3.connect(str(self.engine.db_path), timeout=30)) as dst):
                src.backup(dst)
            self.engine.invalidate()
        with self._lock:
            for job in self._jobs.values():     # they were about the index that is gone
                if job.state not in _TERMINAL:
                    job.state = "cancelled"
                    job.finished_at = job.updated_at = _now_iso()
            self._save()
            self._auto_index_minutes = self._init_auto_index_minutes(None)
        if self._auto_index_minutes > 0:
            self._ensure_auto_thread()
        self._auto_wake.set()

    def _dispatch(self):
        if self._active_job_id or self._hold:
            return
        job = next((j for j in self._jobs.values() if j.state == "queued"), None)
        if not job:
            return
        job.state = "running"
        job.updated_at = job.started_at = _now_iso()
        job.progress = {}
        try:
            self._save()
        except OSError:
            job.state = "queued"
            raise
        self._active_job_id = job.id
        threading.Thread(target=self._run_index_job, args=(job,),
                         name=f"mediaking-{job.id}", daemon=True).start()

    def _release_held(self):
        for job in self._jobs.values():
            if job.held and job.state == "paused":
                job.state = "queued"
            job.held = False

    def control_job(self, job_id, action):
        with self._lock:
            job = self._job(job_id)
            if action == "pause" and job.state in ("running", "queued"):
                job.state = "pausing" if job.state == "running" else "paused"
            elif action == "resume" and job.state == "paused":
                job.state, job.held = "queued", False
                self._release_held()
            elif action == "cancel" and job.state not in _TERMINAL:
                job.state = "cancelling" if job.id == self._active_job_id else "cancelled"
                if job.state == "cancelled":
                    job.finished_at = _now_iso()
                    if not any(j.state == "paused" and not j.held for j in self._jobs.values()):
                        self._release_held()
            else:
                raise ServiceError("invalid_transition", "当前任务状态不支持该操作", 409)
            job.updated_at = _now_iso()
            self._save()
            self._dispatch()
            return job.to_dict()

    def _run_index_job(self, job):
        last_save = time.monotonic()
        stage_start = last_save
        initial_done = 0

        def checkpoint():
            if job.state in ("pausing", "cancelling"):
                raise _Stopped()

        def on_progress(event):
            nonlocal last_save, stage_start, initial_done
            with self._lock:
                now = time.monotonic()
                if event.get("stage") != job.progress.get("stage"):
                    stage_start = now
                    initial_done = event.get("done", 0)
                job.progress = dict(event)
                if now > stage_start and event.get("done", 0) > initial_done:
                    job.progress["items_per_second"] = (event["done"] - initial_done) / (now - stage_start)
                job.updated_at = _now_iso()
                if time.monotonic() - last_save >= 2:
                    self._save()
                    last_save = now

        pending = False
        faces_pending = False
        result = None
        error = None
        try:
            checkpoint()
            if job.kind == "index":
                result = self.engine.index(job.folders, model_name=job.model, progress=on_progress,
                                           checkpoint=checkpoint, defer_ocr=True,
                                           min_file_age=job.min_file_age)
            elif job.kind == "places":
                try:
                    result = place_report.backfill(self.engine.db_path, on_progress, checkpoint)
                finally:
                    self.engine.invalidate()
            elif job.kind == "faces":
                result = self.engine.people.scan(progress=on_progress, checkpoint=checkpoint)
            db = DB(self.engine.db_path)
            try:
                if job.kind == "ocr":
                    result = ocr.backfill(db, progress=on_progress, checkpoint=checkpoint)
                    if result.get("error"):
                        raise RuntimeError("无法加载图片文字识别组件：" + result["error"])
                    result["restored"] = restore_textless(
                        db, db.get_kv("model") or config.MODEL_NAME, checkpoint) if result["available"] else 0
                    if result["restored"]:
                        self.engine.invalidate()
                        faces_pending = self.engine.people.wants_scan()
                elif job.kind == "index":
                    pending = config.AUTO_OCR and ocr.is_available() and ocr.pending_count(db) > 0
            finally:
                db.conn.close()
            if job.kind == "index":
                faces_pending = self.engine.people.wants_scan()
        except _Stopped:
            pass
        except BaseException as exc:
            traceback.print_exc()
            error = f"{type(exc).__name__}: {exc}"

        if job.kind in ("index", "places"):
            release_places()
        with self._lock:
            self._active_job_id = None
            if error:
                job.state, job.error = "error", error
            elif job.state == "cancelling":
                job.state = "cancelled"
            elif job.state == "pausing":
                job.state = "paused"
            else:
                job.state, job.stats = "done", result
                job.progress = {"stage": "done"}
            job.updated_at = _now_iso()
            if job.state in _TERMINAL:
                job.finished_at = job.updated_at
                # Keep the last completion visible even when an older job was resumed.
                self._jobs[job.id] = self._jobs.pop(job.id)
            if pending and job.state == "done":
                self._enqueue("ocr", [])
            if faces_pending and job.state == "done":
                self._enqueue("faces", [])
            self._save()
            self._dispatch()

    def _job(self, job_id):
        if not isinstance(job_id, str) or job_id not in self._jobs:
            raise ServiceError("job_not_found", "索引任务不存在", 404)
        return self._jobs[job_id]

    def job_status(self, job_id: str) -> dict:
        with self._lock:
            return self._job(job_id).to_dict()

    def outstanding_jobs(self):
        with self._lock:
            """Unfinished jobs: running, then waiting in order, then paused with the latest first."""
            jobs = [j for j in self._jobs.values() if j.state not in _TERMINAL]
            active = [j for j in jobs if j.id == self._active_job_id]
            waiting = [j for j in jobs if j.state != "paused" and j not in active]
            paused = [j for j in jobs if j.state == "paused" and j not in active]
            latest = sorted((j for j in paused[::-1] if not j.held), key=lambda j: j.updated_at, reverse=True)
            return [j.to_dict() for j in (*active, *waiting, *latest, *(j for j in paused if j.held))]

    def queue_status(self):
        """Take one consistent snapshot for the UI, without persisting live metrics."""
        with self._lock:
            result = {
                "job": self.current_job(),
                "jobs": self.outstanding_jobs(),
                "auto_index": self.auto_index_status(),
            }
            result["index_gpu"] = self.engine.index_device.status()
            try:
                mem = self._process.memory_info()
            except psutil.Error:
                return result
            self._peak_rss = max(self._peak_rss, mem.rss, getattr(mem, "peak_wset", 0))
            result["memory"] = {"rss": mem.rss, "peak": self._peak_rss}
            return result

    def job_history(self) -> list[dict]:
        """Every remembered job, finished and failed ones included."""
        with self._lock:
            return [j.to_dict() for j in self._jobs.values()]

    def current_job(self) -> dict | None:
        with self._lock:
            if self._active_job_id:
                return self._jobs[self._active_job_id].to_dict()
            jobs = self.outstanding_jobs()
            if jobs:
                return jobs[0]
            last = next(reversed(self._jobs.values()), None)
            return last.to_dict() if last else None

    def has_active_job(self) -> bool:
        """True when an indexing, OCR, or face scan job is queued or actively running."""
        with self._lock:
            return any(j.state in ("running", "queued", "pausing") for j in self._jobs.values())

    def active_status_summary(self) -> dict:
        """Compact JSON-safe summary for tray tooltip, menu, and close-protection dialogs."""
        with self._lock:
            job = None
            if self._active_job_id and self._active_job_id in self._jobs:
                job = self._jobs[self._active_job_id]
            if job is None:
                job = next((j for j in self._jobs.values() if j.state not in _TERMINAL), None)
            if job is None:
                return {"active": False, "paused": False, "job_id": None, "state": "idle", "text": "后台运行中"}
            p = job.progress or {}
            stage = p.get("stage")
            if job.state == "paused":
                text = "任务已暂停（可继续）"
            elif job.state == "queued":
                text = "排队等待索引…"
            elif job.state == "pausing":
                text = "正在暂停…"
            elif job.state == "cancelling":
                text = "正在取消…"
            elif stage == "photos":
                text = f"正在索引照片 {p.get('done', 0)}/{p.get('total', 0)}"
            elif stage == "videos":
                text = f"正在索引视频 {p.get('done', 0)}/{p.get('total', 0)}"
            elif stage == "audio":
                text = f"正在索引音频 {p.get('done', 0)}/{p.get('total', 0)}"
            elif stage == "ocr":
                text = f"正在识别文字 {p.get('done', 0)}/{p.get('total', 0)}"
            elif stage == "faces":
                text = f"正在识别人物 {p.get('done', 0)}/{p.get('total', 0)}"
            elif stage == "places":
                text = f"正在整理照片地点 {p.get('done', 0)}/{p.get('total', 0)}"
            elif stage == "face_model":
                text = "正在下载人脸模型…"
            elif stage == "scanning":
                text = f"正在清点文件，已发现 {p.get('scanned', 0)} 个（尚未索引）"
            else:
                text = "后台索引进行中…"
            return {
                "active": job.state in ("running", "queued", "pausing"),
                "paused": job.state == "paused",
                "job_id": job.id,
                "state": job.state,
                "text": text,
            }

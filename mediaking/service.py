"""Service layer: JSON-safe API + background index jobs.

The HTTP server (``server.py``) is a thin adapter over this class. Keeping serialization
and job state here means a future desktop/mobile client can reuse the same contract.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import psutil

from . import config, ocr
from .db import DB
from .engine import MediaEngine
from .search import search_confidence, search_confidence_for_page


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
        }


class MediaService:
    """Application service used by HTTP (and any other future client)."""

    def __init__(self, db_path: str | Path | None = None, model_name: str | None = None):
        self.engine = MediaEngine(db_path)
        self.model_name = model_name
        self._lock = threading.RLock()
        self._process = psutil.Process()
        self._peak_rss = 0
        self._jobs: dict[str, Job] = {}
        self._active_job_id: str | None = None
        self._queue_file = self.engine.db_path.with_name(self.engine.db_path.name + ".jobs.json")
        if self._queue_file.exists():
            with self._lock:
                for data in json.loads(self._queue_file.read_text(encoding="utf-8")):
                    job = Job(**data)
                    if job.state in ("running", "pausing"):
                        job.state = "paused"
                    elif job.state == "cancelling":
                        job.state = "cancelled"
                    self._jobs[job.id] = job
                self._dispatch()

    # ------------------------------------------------------------------ read API
    def stats(self) -> dict:
        return self.engine.stats()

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

        with self._lock:
            return self._enqueue("index", cleaned)

    def start_ocr(self):
        with self._lock:
            return self._enqueue("ocr", [])

    def _enqueue(self, kind, folders):
        for old in self._jobs.values():
            if (old.kind == kind and old.folders == folders and old.state not in _TERMINAL
                    and old.state != "cancelling"):
                return old.to_dict()
        now = _now_iso()
        job = Job(uuid.uuid4().hex[:12], "queued", folders, now, now,
                  kind=kind, model=self.model_name)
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

    def _dispatch(self):
        if self._active_job_id:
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

    def control_job(self, job_id, action):
        with self._lock:
            job = self._job(job_id)
            if action == "pause" and job.state in ("running", "queued"):
                job.state = "pausing" if job.state == "running" else "paused"
            elif action == "resume" and job.state == "paused":
                job.state = "queued"
            elif action == "cancel" and job.state not in _TERMINAL:
                job.state = "cancelling" if job.id == self._active_job_id else "cancelled"
                if job.state == "cancelled":
                    job.finished_at = _now_iso()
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
        result = None
        error = None
        try:
            checkpoint()
            if job.kind == "index":
                result = self.engine.index(job.folders, model_name=job.model, progress=on_progress,
                                           checkpoint=checkpoint, defer_ocr=True)
            db = DB(self.engine.db_path)
            try:
                if job.kind == "ocr":
                    with db.conn:
                        result = ocr.backfill(db, progress=on_progress, checkpoint=checkpoint)
                    if result.get("error"):
                        raise RuntimeError("无法加载 OCR，请检查可选依赖和模型。" + result["error"])
                else:
                    pending = config.AUTO_OCR and ocr.pending_count(db) > 0
            finally:
                db.conn.close()
        except _Stopped:
            pass
        except BaseException as exc:
            traceback.print_exc()
            error = f"{type(exc).__name__}: {exc}"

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
            return [j.to_dict() for j in self._jobs.values() if j.state not in _TERMINAL]

    def queue_status(self):
        """Take one consistent snapshot for the UI, without persisting live metrics."""
        with self._lock:
            result = {"job": self.current_job(), "jobs": self.outstanding_jobs()}
            try:
                mem = self._process.memory_info()
            except psutil.Error:
                return result
            self._peak_rss = max(self._peak_rss, mem.rss, getattr(mem, "peak_wset", 0))
            result["memory"] = {"rss": mem.rss, "peak": self._peak_rss}
            return result

    def current_job(self) -> dict | None:
        with self._lock:
            if self._active_job_id:
                return self._jobs[self._active_job_id].to_dict()
            jobs = self.outstanding_jobs()
            if jobs:
                return jobs[0]
            last = next(reversed(self._jobs.values()), None)
            return last.to_dict() if last else None

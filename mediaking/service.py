"""Service layer: JSON-safe API + background index jobs.

The HTTP server (``server.py``) is a thin adapter over this class. Keeping serialization
and job state here means a future desktop/mobile client can reuse the same contract.
"""
from __future__ import annotations

import threading
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .engine import MediaEngine
from .search import search_confidence


class ServiceError(Exception):
    """An expected, user-facing error with an HTTP-ish status and stable code."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class Job:
    id: str
    state: str                       # queued | running | done | error
    folders: list[str]
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    progress: dict = field(default_factory=dict)
    stats: dict | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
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
        self._jobs: dict[str, Job] = {}
        self._active_job_id: str | None = None
        self._last_job_id: str | None = None

    # ------------------------------------------------------------------ read API
    def stats(self) -> dict:
        return self.engine.stats()

    def search(self, query: str, top_k: int = 20, min_score: float | None = None,
               now: str | datetime | None = None) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise ServiceError("invalid_query", "请输入要搜索的内容")
        try:
            top_k = int(top_k)
        except (TypeError, ValueError):
            raise ServiceError("invalid_top_k", "top_k 必须是整数") from None
        top_k = max(1, min(top_k, 200))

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

        q, hits = self.engine.search(query.strip(), top_k=top_k, min_score=min_score, now=now_dt)
        confidence = search_confidence(q, hits)
        out_hits = []
        for rank, h in enumerate(hits, 1):
            rec = h.rec
            out_hits.append({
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
                "score": round(float(h.score), 4) if h.score is not None else None,
                "best_t": round(float(h.best_t), 2) if h.best_t is not None else None,
            })
        return {
            "query": query.strip(),
            "explain": list(q.explain),
            "semantic": q.semantic,
            "kind": q.kind,
            "count": len(out_hits),
            "confidence": confidence,
            "hits": out_hits,
        }

    def search_text(self, query: str, top_k: int = 20) -> dict:
        """Search text recognised in screen/document photos (separate from photo search)."""
        if not isinstance(query, str) or not query.strip():
            raise ServiceError("invalid_query", "请输入要搜索的图片文字")
        try:
            top_k = int(top_k)
        except (TypeError, ValueError):
            raise ServiceError("invalid_top_k", "top_k 必须是整数") from None
        top_k = max(1, min(top_k, 100))
        hits = self.engine.search_text(query.strip(), top_k=top_k)
        return {"query": query.strip(), "count": len(hits), "hits": hits}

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
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.state in ("queued", "running"):
                    raise ServiceError("index_busy", "已有索引任务正在进行，请等待完成", 409)
            now = _now_iso()
            job = Job(id=uuid.uuid4().hex[:12], state="queued", folders=cleaned,
                      created_at=now, updated_at=now)
            self._jobs[job.id] = job
            self._active_job_id = job.id
            self._last_job_id = job.id
            # Keep a short history; jobs are tiny.
            if len(self._jobs) > 20:
                for old in list(self._jobs)[:-20]:
                    if old != self._active_job_id:
                        self._jobs.pop(old, None)
            snapshot = job.to_dict()

        thread = threading.Thread(target=self._run_index_job, args=(job.id,),
                                  name=f"mediaking-index-{job.id}", daemon=True)
        thread.start()
        return snapshot

    def _run_index_job(self, job_id: str):
        with self._lock:
            job = self._jobs[job_id]
            job.state = "running"
            job.started_at = _now_iso()
            job.updated_at = job.started_at

        def on_progress(event: dict):
            with self._lock:
                j = self._jobs.get(job_id)
                if j is not None:
                    j.progress = dict(event)
                    j.updated_at = _now_iso()

        try:
            result = self.engine.index(job.folders, model_name=self.model_name, progress=on_progress)
            with self._lock:
                job.stats = result
                job.progress = {"stage": "done"}
                job.state = "done"
                job.finished_at = _now_iso()
                job.updated_at = job.finished_at
        except BaseException as exc:  # worker thread: always leave a visible final state
            traceback.print_exc()
            with self._lock:
                job.error = f"{type(exc).__name__}: {exc}"
                job.state = "error"
                job.finished_at = _now_iso()
                job.updated_at = job.finished_at
        finally:
            with self._lock:
                if self._active_job_id == job_id:
                    self._active_job_id = None

    def job_status(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ServiceError("job_not_found", "索引任务不存在", 404)
            return job.to_dict()

    def current_job(self) -> dict | None:
        """The running job if any, otherwise the most recent finished job."""
        with self._lock:
            job_id = self._active_job_id or self._last_job_id
            if job_id is None:
                return None
            job = self._jobs.get(job_id)
            return job.to_dict() if job is not None else None

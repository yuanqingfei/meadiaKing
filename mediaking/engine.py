"""Engine layer: local indexing + search orchestration.

This is the only module that knows how to combine the database, the indexer and the
in-memory search library. It is transport-agnostic: the CLI, the JSON service and the
local HTTP server all sit on top of it. No network or UI concerns belong here.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

from . import config
from .acceleration import IndexDevice
from .db import DB
from .indexer import finish_todo, index_folder
from .metadata import video_capabilities
from .ocr import is_available as ocr_available
from .people import PeopleStore
from .places import index_names
from .search import Hit, Library, SearchPage

_STAT_KEYS = ("scanned", "new_or_changed", "photos", "videos", "audios", "skipped", "removed", "scan_errors", "protected", "moved",
              "excluded_screen", "reclassified", "ocr_processed", "ocr_with_text", "deferred")


class MediaEngine:
    """Local media engine with a cached in-memory search library.

    The engine may live for a long time (server process). ``Library`` is loaded lazily
    and dropped after every successful (or partial) index run, so the next search sees
    the new index.
    """

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path if db_path is not None else config.DEFAULT_DB).expanduser()
        self._lib_lock = threading.RLock()
        self.index_device = IndexDevice()
        self._index_lock = threading.Lock()
        self._library: Library | None = None
        self.people = PeopleStore(self.db_path)

    # ------------------------------------------------------------------ library
    def _library_locked(self) -> Library:
        if self._library is None:
            self._library = Library(DB(self.db_path))
        return self._library

    def library(self) -> Library:
        """The cached in-memory search view (blocking on a concurrent invalidate)."""
        with self._lib_lock:
            return self._library_locked()

    def invalidate(self):
        with self._lib_lock:
            if self._library is not None:
                try:
                    self._library.db.conn.close()
                except Exception:
                    pass
                self._library = None

    # ------------------------------------------------------------------ read API
    def search(self, text: str, top_k: int = 20, min_score: float | None = None,
               now: datetime | None = None) -> tuple[object, list[Hit]]:
        """Parse + filter + rank. Returns the same ``(Query, hits)`` contract as Library.search."""
        people = self.people.named_in(text)
        with self._lib_lock:
            lib = self._library_locked()
            return lib.search(text, top_k=top_k, min_score=min_score, now=now, people=people)

    def search_page(self, text: str, *, offset: int = 0, limit: int = 60,
                    min_score: float | None = None, now: datetime | None = None,
                    collapse_bursts: bool = False) -> SearchPage:
        """Paginated search with optional burst folding and match counts."""
        people = self.people.named_in(text)
        with self._lib_lock:
            lib = self._library_locked()
            return lib.search_page(
                text, offset=offset, limit=limit, min_score=min_score,
                now=now, collapse_bursts=collapse_bursts, people=people,
            )

    def stats(self) -> dict:
        """JSON-safe description of the local index (also works for an empty/missing DB)."""
        db = DB(self.db_path)
        try:
            conn = db.conn
            visible = "COALESCE(is_screen, 0)=0"
            kinds = {r["kind"]: r["n"] for r in conn.execute(
                f"SELECT kind, COUNT(*) AS n FROM media WHERE {visible} GROUP BY kind")}
            total = sum(kinds.values())
            excluded_screen = conn.execute(
                "SELECT COUNT(*) FROM media WHERE COALESCE(is_screen, 0)=1").fetchone()[0]
            restored_by_user = conn.execute(
                "SELECT COUNT(*) FROM media WHERE screen_user=0 AND is_screen=0").fetchone()[0]
            geo = conn.execute(
                f"SELECT COUNT(*) FROM media WHERE lat IS NOT NULL AND {visible}").fetchone()[0]
            vectors = conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
            lo, hi = conn.execute(
                f"SELECT MIN(taken_at), MAX(taken_at) FROM media WHERE {visible}").fetchone()
            cities = [{"name": r["city"], "count": r["n"]} for r in conn.execute(
                f"SELECT city, COUNT(*) AS n FROM media WHERE city IS NOT NULL AND {visible} "
                "GROUP BY city ORDER BY n DESC LIMIT 20")]
            last_indexed = conn.execute("SELECT MAX(indexed_at) FROM media").fetchone()[0]
            ocr_indexed = conn.execute("SELECT COUNT(*) FROM ocr_text").fetchone()[0]
            ocr_with_text = conn.execute(
                "SELECT COUNT(*) FROM ocr_text WHERE text != ''").fetchone()[0]
            try:
                folders = json.loads(db.get_kv("indexed_folders") or "[]")
            except (TypeError, ValueError):
                folders = []
            return {
                "db_path": str(self.db_path),
                "db_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
                "model": db.get_kv("model"),
                "total": total,
                "photos": kinds.get("photo", 0),
                "videos": kinds.get("video", 0),
                "audios": kinds.get("audio", 0),
                "excluded_screen": excluded_screen,
                "restored_by_user": restored_by_user,
                "ocr_available": ocr_available(),
                "ocr_indexed": ocr_indexed,
                "ocr_with_text": ocr_with_text,
                "geotagged": geo,
                "vectors": vectors,
                "range": {"min": lo, "max": hi} if lo else None,
                "cities": cities,
                "last_indexed": last_indexed,
                "folders": folders if isinstance(folders, list) else [],
                "capabilities": video_capabilities(),
            }
        finally:
            db.conn.close()

    def search_text(self, query: str, top_k: int = 20, now: datetime | None = None) -> list[dict]:
        """Search OCR text with the same time/place/type parser as photo search.

        The NLP query parser strips phrases like “三年前”“杭州的照片” and leaves the
        content word(s). Exact OCR lookup is tried first; if it has no hit, jieba
        search-mode terms are OR-ed, kept only when they cover at least 60% of the cleaned
        content characters, then ranked by coverage and matched-term count.
        """
        from .geo import Gazetteer
        from .ocr import (TOKEN_COVERAGE_THRESHOLD, all_ocr_hits, content_text, search_ocr,
                          split_terms, terms_coverage)
        from .query import parse_query

        db = DB(self.db_path)
        try:
            years = db.conn.execute(
                "SELECT min(taken_at), max(taken_at) FROM media WHERE taken_at IS NOT NULL"
            ).fetchone()
            q = parse_query(
                query, Gazetteer(config.DATA_DIR), now=now,
                known_points=[tuple(r) for r in db.conn.execute(
                    "SELECT DISTINCT round(lat,2),round(lon,2) FROM media WHERE lat IS NOT NULL")],
                year_span=(int(years[0][:4]), int(years[1][:4]) + 1) if years[0] else None,
                known_countries={r[0] for r in db.conn.execute(
                    "SELECT DISTINCT country FROM media WHERE country IS NOT NULL")},
                place_names=index_names(map(dict, db.conn.execute(
                    "SELECT DISTINCT province,city,district,township,village FROM media WHERE is_screen=1"))),
            )
            semantic = q.semantic.strip()
            pool = 5000
            has_filter = bool(q.ranges or q.months or q.hours or q.weekdays or q.places or q.local_places or q.kind)
            if not semantic:
                if not has_filter:
                    return []
                hits = all_ocr_hits(db, top_k=pool)
            else:
                hits = search_ocr(db, semantic, top_k=pool)
                if not hits:
                    terms = split_terms(semantic)
                    if terms:
                        hits = search_ocr(db, " ".join(terms), top_k=pool, require_all=False)
                        kept = []
                        for hit in hits:
                            coverage = terms_coverage(content_text(semantic),
                                                       hit.get("matched_terms", []))
                            if coverage >= TOKEN_COVERAGE_THRESHOLD:
                                hit["match_type"] = "tokens"
                                hit["coverage"] = round(coverage, 3)
                                kept.append(hit)
                        kept.sort(key=lambda h: (-h["coverage"], -h["terms_matched"],
                                                 -h["match_count"], -h["mean_score"],
                                                 h["taken_at"] or ""))
                        hits = kept
            if has_filter and hits:
                by_id = {}
                for start in range(0, len(hits), 500):
                    ids = [h["id"] for h in hits[start:start + 500]]
                    sql = "SELECT * FROM media WHERE id IN (" + ",".join("?" * len(ids)) + ")"
                    for row in db.conn.execute(sql, ids):
                        m = dict(row)
                        if m["taken_at"]:
                            m["taken_at"] = datetime.fromisoformat(m["taken_at"])
                        by_id[m["id"]] = m
                hits = [h for h in hits if h["id"] in by_id and q.match(by_id[h["id"]])]
            return hits[:top_k]
        finally:
            db.conn.close()

    def media_record(self, media_id: int) -> dict | None:
        """Raw media row for thumbnail/original delivery; ``None`` when absent."""
        db = DB(self.db_path)
        try:
            row = db.conn.execute("SELECT * FROM media WHERE id=?", (int(media_id),)).fetchone()
            return dict(row) if row is not None else None
        finally:
            db.conn.close()

    def memories(self, gap_hours: float = 4.0):
        """Return the existing Memories helper bound to the (cached) library.

        Kept out of the first Web UI slice; available for the next phase (events/recap).
        """
        from .memories import Memories

        return Memories(self.library(), gap_hours=gap_hours)

    # ------------------------------------------------------------------ write API
    @staticmethod
    def _index_model(db: DB, wanted: str | None) -> str:
        stored = db.get_kv("model")
        if stored and wanted and stored != wanted:
            raise ValueError(f"索引使用的模型是 {stored}，与请求的 {wanted} 不一致")
        return wanted or stored or config.MODEL_NAME

    def _rounds(self, change: Callable[[dict], None] = lambda rounds: None) -> dict:
        """Unfinished runs: folders of the run -> those whose files were listed already."""
        db = DB(self.db_path)
        try:
            try:
                rounds = json.loads(db.get_kv("index_rounds") or "{}")
            except ValueError:
                rounds = {}
            before = json.dumps(rounds)
            change(rounds)
            if json.dumps(rounds) != before:
                db.set_kv("index_rounds", json.dumps(rounds, ensure_ascii=False))
            return rounds
        finally:
            db.conn.close()

    def _index_round(self, roots: list[Path]) -> tuple[str, list[str]]:
        key = "\n".join(sorted(map(str, roots)))
        return key, self._rounds().get(key, [])

    def _mark_listed(self, key: str, root: str | None) -> None:
        """``None``: the whole run is finished."""
        def change(rounds: dict):
            if root is None:
                rounds.pop(key, None)
            elif root not in rounds.setdefault(key, []):
                rounds[key].append(root)

        self._rounds(change)

    def index(self, folders: Iterable[str | Path], *, model_name: str | None = None,
              batch_size: int = 32, progress: Callable[[dict], None] | None = None,
              checkpoint: Callable[[], None] = lambda: None, defer_ocr: bool = False,
              min_file_age: float = 0.0) -> dict:
        """Run a full/incremental index over one or more folders.

        Returns ``{"folders": {resolved_path: stats}, "totals": {...}}``.
        ``progress`` receives JSON-safe event dicts; exceptions from it are swallowed.
        """
        roots: list[Path] = []
        for raw in ([folders] if isinstance(folders, (str, Path)) else folders):
            p = Path(raw).expanduser()
            if not p.exists():
                raise FileNotFoundError(f"文件夹不存在: {p}")
            if not p.is_dir():
                raise NotADirectoryError(f"不是文件夹: {p}")
            roots.append(p.resolve())
        if not roots:
            raise ValueError("至少需要一个照片文件夹")

        def emit(event: dict):
            if progress is not None:
                try:
                    progress(event)
                except Exception:
                    pass

        per_folder: dict[str, dict] = {}
        mutated = True
        with self._index_lock:
            try:
                # An interrupted run goes on where it stopped: first the files it had already found,
                # then the folders it had not looked at, and only at the end a new look at the others.
                round_key, listed = self._index_round(roots)
                resumed = bool(listed)
                for root in roots:
                    db = DB(self.db_path)
                    try:
                        def on_leftover(event: dict, _root=str(root)):
                            emit({"folder": _root, "leftover": True, **event})

                        stats = finish_todo(root, db, model_name=self._index_model(db, model_name), batch_size=batch_size,
                                            progress=on_leftover, checkpoint=checkpoint, min_file_age=min_file_age,
                                            device=self.index_device)
                    finally:
                        db.conn.close()
                    if stats is not None:
                        per_folder[str(root)] = stats
                        resumed = True
                for root in sorted(roots, key=lambda r: str(r) in listed):
                    db = DB(self.db_path)
                    try:
                        model = self._index_model(db, model_name)

                        def on_event(event: dict, _root=str(root)):
                            payload = dict(event)
                            payload.setdefault("folder", _root)
                            if resumed and payload.get("stage") in ("scanning", "scan"):
                                payload["recheck"] = True
                            emit(payload)

                        emit({"stage": "folder", "folder": str(root)})
                        stats = index_folder(root, db, model_name=model, batch_size=batch_size,
                                             progress=on_event, checkpoint=checkpoint, device=self.index_device,
                                             defer_ocr=defer_ocr, min_file_age=min_file_age,
                                             scanned=lambda r=str(root): self._mark_listed(round_key, r))
                        before = per_folder.get(str(root), {})
                        stats = {k: v + before.get(k, 0) for k, v in stats.items()}
                    finally:
                        db.conn.close()
                    per_folder[str(root)] = stats
                    emit({"stage": "folder_done", "folder": str(root), "stats": stats})
                self._mark_listed(round_key, None)
                mutated = any(
                    s.get(k, 0)
                    for s in per_folder.values()
                    for k in ("photos", "videos", "audios", "removed", "moved", "reclassified")
                )
            finally:
                self.index_device.reset()
                # Even a failed/partial run may have changed the DB; keep warm cache on no-op scans.
                if mutated:
                    self.invalidate()
        totals = {k: sum(s.get(k, 0) for s in per_folder.values()) for k in _STAT_KEYS}
        # Remember successful folders so the UI can offer a one-click incremental update later.
        if per_folder:
            db = DB(self.db_path)
            try:
                try:
                    known = json.loads(db.get_kv("indexed_folders") or "[]")
                except (TypeError, ValueError):
                    known = []
                if not isinstance(known, list):
                    known = []
                for folder in per_folder:
                    if folder not in known:
                        known.append(folder)
                db.set_kv("indexed_folders", json.dumps(known, ensure_ascii=False))
            finally:
                db.conn.close()
        return {"folders": per_folder, "totals": totals}

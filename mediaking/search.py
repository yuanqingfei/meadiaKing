"""Hybrid search: structured filters (time / place / type) + CLIP semantic ranking."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import islice
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .db import DB
from .embed import get_embedder
from .geo import Gazetteer
from .query import Query, parse_query, semantic_prompts


@dataclass
class Hit:
    rec: dict
    score: float | None = None
    best_t: float | None = None  # best-matching second for videos


class Library:
    """In-memory view of the index (metadata + vectors) for fast repeated queries."""

    def __init__(self, db: DB, model_name: str | None = None):
        self.db = db
        self.model_name = model_name or db.get_kv("model") or config.MODEL_NAME
        # Screen captures / document photos are kept for metadata/audit but never enter
        # search, events, covers or recaps (see mediaking.screen).
        db.conn.execute("SAVEPOINT search_snapshot")
        try:
            self.media = db.all_media(visible_only=True)
            self.vec_ids, self.vec_ts, self.vecs = db.load_vectors(visible_only=True)
        finally:
            db.conn.execute("RELEASE search_snapshot")
        self.by_id = {m["id"]: m for m in self.media}
        self.audio = [m for m in self.media if m["kind"] == "audio"]
        # Group frames once. Preserve first-seen media order for equal scores.
        unique, first, groups = np.unique(self.vec_ids, return_index=True, return_inverse=True)
        self._group_count = len(unique)
        if self._group_count < len(self.vec_ids):
            self._frame_groups = groups.ravel()
            self._media_order = np.argsort(first)
        self.gaz = Gazetteer(config.DATA_DIR)
        self.points = list({(round(m["lat"], 2), round(m["lon"], 2)) for m in self.media if m["lat"] is not None})
        self.countries = {m["country"] for m in self.media if m.get("country")}
        years = [m["taken_at"].year for m in self.media if m["taken_at"]]
        self.year_span = (min(years), max(years) + 1) if years else None

    @property
    def embedder(self):
        return get_embedder(self.model_name)

    def text_vector(self, prompts: list[str]) -> np.ndarray:
        return self.embedder.text(prompts)

    def media_scores(self, qvec: np.ndarray, ids: set[int] | None = None,
                     top_k: int | None = None) -> dict[int, tuple[float, float]]:
        """Rank by best frame, materializing only the requested media as Python objects."""
        if not self.vecs.size or top_k == 0:
            return {}
        scores = np.empty(len(self.vecs), dtype=np.result_type(self.vecs, qvec))
        for start in range(0, len(scores), 16384):
            part = slice(start, start + 16384)
            scores[part] = self.vecs[part] @ qvec
        np.nan_to_num(scores, copy=False, nan=-np.inf)
        if self._group_count == len(scores):
            best = scores
            winners = np.arange(len(scores))
        else:
            best = np.full(self._group_count, -np.inf, dtype=scores.dtype)
            np.maximum.at(best, self._frame_groups, scores)
            tied = np.flatnonzero(scores == best[self._frame_groups])
            first = np.full(len(best), len(scores), dtype=np.intp)
            np.minimum.at(first, self._frame_groups[tied], tied)
            winners = first[self._media_order]
            best = best[self._media_order]
        if ids is not None:
            keep = np.isin(self.vec_ids[winners], np.fromiter(ids, dtype=np.int64))
            winners, best = winners[keep], best[keep]
        if top_k and 0 < top_k < len(best):
            # Include cutoff ties in original order before the stable final sort.
            cutoff = np.partition(best, len(best) - top_k)[-top_k]
            keep = best >= cutoff
            winners, best = winners[keep], best[keep]
        ranked = np.argsort(-best, kind="stable")[:top_k]
        return {int(self.vec_ids[i]): (float(scores[i]), float(self.vec_ts[i]))
                for i in winners[ranked]}

    def search(self, text: str, top_k: int = 20, min_score: float | None = None,
               now: datetime | None = None) -> tuple[Query, list[Hit]]:
        q = parse_query(text, self.gaz, now=now, known_points=self.points, year_span=self.year_span,
                        known_countries=self.countries)
        filtered = bool(q.kind or q.ranges or q.months or q.hours or q.weekdays or q.places)
        source = self.audio if q.kind == "audio" else self.media
        lo, hi = 0, len(source)
        if q.ranges:
            # The snapshot is ordered by ISO wall time, with null dates first.
            def date(rec):
                return rec["taken_at"] or datetime.min

            lo = bisect_left(source, min(a for a, _ in q.ranges), key=date)
            hi = bisect_left(source, max(b for _, b in q.ranges), key=date)
        cands = (source[i] for i in range(lo, hi) if q.match(source[i]))
        if not q.semantic:
            return q, [Hit(m) for m in islice(cands, max(0, top_k))]
        hits: list[Hit] = []
        visual_ids = None
        if filtered:
            visual_ids = set() if q.kind == "audio" else {m["id"] for m in cands if m["kind"] != "audio"}
        if visual_ids or (not filtered and len(self.vec_ids)):
            qvec = self.text_vector(semantic_prompts(q.semantic))
            scores = self.media_scores(qvec, visual_ids, top_k)
            hits = [Hit(self.by_id[mid], sc, t) for mid, (sc, t) in scores.items()]
        if hits and min_score is not None:
            # An explicit absolute threshold is respected, but the default is "return the full
            # ranking". The old automatic `top1 - 0.06` cut-off silently hid relevant photos
            # (e.g. 10 relevant restaurant photos were cut down to 5 on the real album).
            hits = [h for h in hits if h.score >= min_score]
        # Audio has no CLIP image vector. It is still searchable by filename and tags
        # (title / artist / album) when the query has content words.
        if min_score is None:
            keyword = q.semantic.strip().casefold()
            terms = keyword.split()
            exact, partial = [], []
            for m in self.audio:
                if filtered and not q.match(m):
                    continue
                path = Path(m["path"])
                fields = [str(x or "").casefold() for x in (
                    path.name, m.get("title"), m.get("artist"), m.get("album"))]
                hay = " ".join(fields)
                if keyword and (keyword == path.stem.casefold() or keyword in fields):
                    exact.append(Hit(m))
                elif terms and all(term in hay for term in terms):
                    partial.append(Hit(m))
            # Lead with exact matches, then alternate visual and partial audio hits
            # without assigning artificial cosine scores to audio.
            if exact or partial:
                merged = exact
                for i in range(max(len(hits), len(partial))):
                    if len(merged) >= top_k:
                        break
                    if i < len(hits):
                        merged.append(hits[i])
                    if i < len(partial):
                        merged.append(partial[i])
                hits = merged
        return q, hits[:top_k]


def search_confidence(q: Query, hits: list[Hit]) -> dict | None:
    """Human-readable confidence for a semantic query (never used to hide hits).

    CLIP cosine scores are only loosely calibrated: absolute top-1 scores for positive and
    absent topics overlap, so this is a *warning* signal, not a reliable "no answer" oracle.
    Queries without a semantic component (pure time/kind filters) return ``None``.
    """
    if not q.semantic:
        return None
    threshold = config.LOW_CONFIDENCE_SCORE
    if not hits:
        return {"level": "none", "top_score": None, "threshold": threshold,
                "message": "没有找到匹配的媒体"}
    top = float(hits[0].score) if hits[0].score is not None else None
    if top is not None and top < threshold:
        return {"level": "low", "top_score": round(top, 4), "threshold": threshold,
                "message": "没有找到足够确定的结果，下面这些可能不相关；可以换个说法或减少条件再试。"}
    return {"level": "ok", "top_score": round(top, 4) if top is not None else None,
            "threshold": threshold, "message": ""}

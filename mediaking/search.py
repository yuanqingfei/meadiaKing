"""Hybrid search: structured filters (time / place / type) + CLIP semantic ranking."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path

import numpy as np

from . import config
from .db import DB
from .embed import get_embedder
from .geo import Gazetteer
from .places import index_names
from .query import Query, parse_query, semantic_prompts

# Naive epoch subtraction avoids Windows OSError from datetime.timestamp() on 1970-01 dates.
_EPOCH = datetime(1970, 1, 1)


@dataclass
class Hit:
    rec: dict
    score: float | None = None
    best_t: float | None = None  # best-matching second for videos
    burst: list[Hit] | None = None  # all hits in the burst (rep first) when grouped (>1)
    vec_idx: int | None = None  # row index in Library.vecs (internal)

    @property
    def burst_count(self) -> int:
        return len(self.burst) if self.burst else 1


@dataclass
class SearchPage:
    query: Query
    hits: list[Hit]
    offset: int
    limit: int
    has_more: bool
    total_matched: int | None
    total_groups: int | None
    candidate_count: int
    collapsed_items: int
    top_score: float | None
    relevance_floor: float | None


def _person_time(q: Query, rec: dict) -> float | None:
    """Second at which the first person asked for appears in a video."""
    if rec["kind"] != "video" or not q.people:
        return None
    return q.people[0][1].get(rec["id"])


def _normalized_vec(vecs: np.ndarray, idx: int | None) -> np.ndarray | None:
    if idx is None or not vecs.size or idx < 0 or idx >= len(vecs):
        return None
    v = np.asarray(vecs[idx], dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-8:
        return None
    return v / norm


def collapse_burst_hits(hits: list[Hit], vecs: np.ndarray) -> list[Hit]:
    """Greedily fold same-kind near-duplicate bursts into their first (best) hit.

    Uses time buckets sized to ``BURST_WINDOW_SECONDS`` for near-linear runtime.
    Audio items and items without usable embeddings are never merged.
    """
    groups: list[Hit] = []
    dated_buckets: dict[int, list[tuple[Hit, float, np.ndarray]]] = {}
    undated_reps: list[tuple[Hit, np.ndarray]] = []
    window = config.BURST_WINDOW_SECONDS
    fast_window = config.BURST_FAST_SECONDS

    for h in hits:
        kind = h.rec["kind"]
        if kind == "audio":
            groups.append(h)
            continue
        vn = _normalized_vec(vecs, h.vec_idx)
        if vn is None:
            groups.append(h)
            continue

        dt_obj = h.rec.get("taken_at")
        best_rep: Hit | None = None
        best_sim = -1.0

        if dt_obj is not None:
            sec = (dt_obj - _EPOCH).total_seconds()
            bucket = int(sec // window)
            for b in (bucket - 1, bucket, bucket + 1):
                for rep, rep_sec, rep_v in dated_buckets.get(b, ()):
                    if rep.rec["kind"] != kind:
                        continue
                    dt = abs(sec - rep_sec)
                    if dt > window:
                        continue
                    sim = float(vn @ rep_v)
                    matched = (
                        (dt <= fast_window and sim >= config.BURST_FAST_SIM)
                        or (dt <= window and sim >= config.BURST_WINDOW_SIM)
                    )
                    if matched and sim > best_sim:
                        best_sim = sim
                        best_rep = rep
            if best_rep is not None:
                if best_rep.burst is None:
                    best_rep.burst = [Hit(best_rep.rec, best_rep.score, best_rep.best_t)]
                best_rep.burst.append(Hit(h.rec, h.score, h.best_t))
            else:
                groups.append(h)
                dated_buckets.setdefault(bucket, []).append((h, sec, vn))
        else:
            for rep, rep_v in undated_reps:
                if rep.rec["kind"] != kind:
                    continue
                sim = float(vn @ rep_v)
                if sim >= config.BURST_NODATE_SIM and sim > best_sim:
                    best_sim = sim
                    best_rep = rep
            if best_rep is not None:
                if best_rep.burst is None:
                    best_rep.burst = [Hit(best_rep.rec, best_rep.score, best_rep.best_t)]
                best_rep.burst.append(Hit(h.rec, h.score, h.best_t))
            else:
                groups.append(h)
                undated_reps.append((h, vn))

    return groups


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
        self._unique_vec_ids = unique
        self._first_vec_idx = first
        self._group_count = len(unique)
        if self._group_count < len(self.vec_ids):
            self._frame_groups = groups.ravel()
            self._media_order = np.argsort(first)
        self.gaz = Gazetteer(config.DATA_DIR)
        self.points = list({(round(m["lat"], 2), round(m["lon"], 2)) for m in self.media if m["lat"] is not None})
        self.place_names = index_names(self.media)
        self.countries = {m["country"] for m in self.media if m.get("country")}
        years = [m["taken_at"].year for m in self.media if m["taken_at"]]
        self.year_span = (min(years), max(years) + 1) if years else None

    @property
    def embedder(self):
        return get_embedder(self.model_name)

    def text_vector(self, prompts: list[str]) -> np.ndarray:
        return self.embedder.text(prompts)

    def _default_vec_idx(self, media_id: int) -> int | None:
        if not len(self._unique_vec_ids):
            return None
        pos = int(np.searchsorted(self._unique_vec_ids, media_id))
        if pos < len(self._unique_vec_ids) and int(self._unique_vec_ids[pos]) == media_id:
            return int(self._first_vec_idx[pos])
        return None

    def _media_scores_with_vec(self, qvec: np.ndarray, ids: set[int] | None = None,
                               top_k: int | None = None) -> list[tuple[int, float, float, int]]:
        """Rank by best frame, returning ``(media_id, score, best_t, vec_idx)``."""
        if not self.vecs.size or top_k == 0:
            return []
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
        return [(int(self.vec_ids[i]), float(scores[i]), float(self.vec_ts[i]), int(i))
                for i in winners[ranked]]

    def media_scores(self, qvec: np.ndarray, ids: set[int] | None = None,
                     top_k: int | None = None) -> dict[int, tuple[float, float]]:
        """Rank by best frame, materializing only the requested media as Python objects."""
        return {mid: (sc, t) for mid, sc, t, _ in self._media_scores_with_vec(qvec, ids, top_k)}

    def _filter_source(self, q: Query):
        filtered = bool(q.kind or q.ranges or q.months or q.hours or q.weekdays or q.places or q.local_places or q.people)
        source = self.audio if q.kind == "audio" else self.media
        lo, hi = 0, len(source)
        if q.ranges:
            # The snapshot is ordered by ISO wall time, with null dates first.
            def date(rec):
                return rec["taken_at"] or datetime.min

            lo = bisect_left(source, min(a for a, _ in q.ranges), key=date)
            hi = bisect_left(source, max(b for _, b in q.ranges), key=date)
        return filtered, source, lo, hi

    def _match_audio_keywords(self, q: Query, filtered: bool) -> tuple[list[Hit], list[Hit]]:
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
        return exact, partial

    def search_page(self, text: str, *, offset: int = 0, limit: int = 60,
                    min_score: float | None = None, now: datetime | None = None,
                    collapse_bursts: bool = False, people: dict | None = None) -> SearchPage:
        """Paginated search with exact totals for filter-only queries and optional burst folding."""
        q = parse_query(text, self.gaz, now=now, known_points=self.points, year_span=self.year_span,
                        known_countries=self.countries, people=people, place_names=self.place_names)
        offset = max(0, int(offset))
        limit = max(0, int(limit))
        filtered, source, lo, hi = self._filter_source(q)

        if not q.semantic:
            matched = [source[i] for i in range(lo, hi) if q.match(source[i])]
            raw_total = len(matched)
            if not collapse_bursts:
                page_hits = [Hit(m, best_t=_person_time(q, m)) for m in matched[offset:offset + limit]]
                has_more = (offset + len(page_hits)) < raw_total
                total_groups = None
                collapsed_items = len(page_hits)
            else:
                raw_hits = [Hit(m, best_t=_person_time(q, m), vec_idx=self._default_vec_idx(m["id"]))
                            for m in matched]
                groups = collapse_burst_hits(raw_hits, self.vecs)
                page_hits = groups[offset:offset + limit]
                has_more = (offset + len(page_hits)) < len(groups)
                total_groups = len(groups)
                collapsed_items = sum(h.burst_count for h in page_hits)
            return SearchPage(
                query=q, hits=page_hits, offset=offset, limit=limit, has_more=has_more,
                total_matched=raw_total, total_groups=total_groups,
                candidate_count=raw_total, collapsed_items=collapsed_items,
                top_score=None, relevance_floor=None,
            )

        hits: list[Hit] = []
        visual_ids = None
        if filtered:
            if q.kind == "audio":
                visual_ids = set()
            else:
                visual_ids = {
                    m["id"] for i in range(lo, hi)
                    if q.match(m := source[i]) and m["kind"] != "audio"
                }
        visual_candidates = len(visual_ids) if visual_ids is not None else self._group_count
        max_results = config.SEMANTIC_MAX_RESULTS
        if collapse_bursts:
            raw_pool_k = max(config.SEMANTIC_COLLAPSE_POOL, max_results)
        elif min_score is not None:
            raw_pool_k = max_results
        else:
            raw_pool_k = min(max_results, offset + limit) + 1

        if visual_ids or (not filtered and len(self.vec_ids)):
            qvec = self.text_vector(semantic_prompts(q.semantic))
            scored = self._media_scores_with_vec(qvec, visual_ids, raw_pool_k)
            hits = [Hit(self.by_id[mid], sc, t, vec_idx=vidx) for mid, sc, t, vidx in scored]
        if hits and min_score is not None:
            hits = [h for h in hits if h.score >= min_score]

        audio_count = 0
        if min_score is None:
            exact, partial = self._match_audio_keywords(q, filtered)
            audio_count = len(exact) + len(partial)
            if exact or partial:
                merged = exact
                for i in range(max(len(hits), len(partial))):
                    if len(merged) >= raw_pool_k:
                        break
                    if i < len(hits):
                        merged.append(hits[i])
                    if i < len(partial):
                        merged.append(partial[i])
                hits = merged[:raw_pool_k]

        candidate_count = (0 if q.kind == "audio" else visual_candidates) + audio_count
        top_score = next((float(h.score) for h in hits if h.score is not None), None)
        relevance_floor = None
        if top_score is not None and top_score >= config.LOW_CONFIDENCE_SCORE:
            relevance_floor = round(
                max(0.0, min(config.LOW_CONFIDENCE_SCORE - 0.02, top_score - config.LOW_RELEVANCE_DROP)),
                4,
            )

        if collapse_bursts:
            exhausted = len(hits) < raw_pool_k
            groups = collapse_burst_hits(hits, self.vecs)[:max_results]
            page_hits = groups[offset:offset + limit] if offset < max_results else []
            has_more = (offset + len(page_hits)) < len(groups)
            total_groups = len(groups) if (exhausted or min_score is not None) else None
            total_matched = len(hits) if min_score is not None else None
        else:
            capped = hits[:max_results]
            page_hits = capped[offset:offset + limit] if offset < max_results else []
            has_more = (offset + len(page_hits)) < len(capped)
            total_groups = None
            total_matched = len(capped) if min_score is not None else None

        return SearchPage(
            query=q, hits=page_hits, offset=offset, limit=limit, has_more=has_more,
            total_matched=total_matched, total_groups=total_groups,
            candidate_count=candidate_count,
            collapsed_items=sum(h.burst_count for h in page_hits),
            top_score=top_score, relevance_floor=relevance_floor,
        )

    def search(self, text: str, top_k: int = 20, min_score: float | None = None,
               now: datetime | None = None, people: dict | None = None) -> tuple[Query, list[Hit]]:
        q = parse_query(text, self.gaz, now=now, known_points=self.points, year_span=self.year_span,
                        known_countries=self.countries, people=people, place_names=self.place_names)
        filtered, source, lo, hi = self._filter_source(q)
        cands = (source[i] for i in range(lo, hi) if q.match(source[i]))
        if not q.semantic:
            return q, [Hit(m, best_t=_person_time(q, m)) for m in islice(cands, max(0, top_k))]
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
            exact, partial = self._match_audio_keywords(q, filtered)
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


def search_confidence_for_page(page: SearchPage) -> dict | None:
    """Confidence computed from the query's global top score (stable across pages)."""
    if not page.query.semantic:
        return None
    threshold = config.LOW_CONFIDENCE_SCORE
    has_any = bool(page.hits) or (
        page.offset > 0 and (page.top_score is not None or bool(page.total_matched))
    )
    if not has_any:
        return {"level": "none", "top_score": None, "threshold": threshold,
                "message": "没有找到匹配的媒体"}
    top = float(page.top_score) if page.top_score is not None else None
    if top is not None and top < threshold:
        return {"level": "low", "top_score": round(top, 4), "threshold": threshold,
                "message": "没有找到足够确定的结果，下面这些可能不相关；可以换个说法或减少条件再试。"}
    return {"level": "ok", "top_score": round(top, 4) if top is not None else None,
            "threshold": threshold, "message": ""}


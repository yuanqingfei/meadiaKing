"""Local OCR text index for screen/document photos (optional RapidOCR dependency).

Only media flagged ``is_screen=1`` are OCR'd; their text is stored in ``ocr_text`` and
searched separately from normal photo search. Screenshots with readable text become
findable without mixing them back into the photo/CLIP results.
"""
from __future__ import annotations

import importlib.util
import re
import threading
from datetime import datetime
from pathlib import Path

from . import config

_engine = None
_engine_lock = threading.Lock()


def is_available() -> bool:
    return importlib.util.find_spec("rapidocr") is not None


def get_engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            from rapidocr import RapidOCR

            _engine = RapidOCR()
        return _engine


def recognize(path: str | Path) -> dict:
    """Return {"text", "line_count", "mean_score"} for one image; never raises on decode."""
    try:
        engine = get_engine()
        from .raw_image import is_raw_path

        try:
            if is_raw_path(Path(path)):       # would otherwise read the tiny thumbnail inside NEF / DNG
                raise ValueError("camera RAW")
            res = engine(str(path))
        except Exception:
            # RAW, HEIC and other formats RapidOCR cannot open directly.
            from .metadata import load_image

            res = engine(load_image(Path(path), 2200))
        txts = getattr(res, "txts", None) or ()
        scores = getattr(res, "scores", None) or ()
        kept = []
        for text, score in zip(txts, scores):
            value = str(text).strip()
            confidence = float(score) if score is not None else 0.0
            if value and confidence >= config.OCR_MIN_SCORE:
                kept.append((value, confidence))
        if not kept:
            return {"text": "", "line_count": 0, "mean_score": 0.0}
        text = "\n".join(value for value, _ in kept)
        return {"text": text, "line_count": len(kept),
                "mean_score": round(sum(s for _, s in kept) / len(kept), 4)}
    except Exception:
        return {"text": "", "line_count": 0, "mean_score": 0.0}


def pending_count(db) -> int:
    return db.conn.execute(
        "SELECT COUNT(*) FROM media m LEFT JOIN ocr_text o ON o.media_id=m.id "
        "WHERE COALESCE(m.is_screen, 0)=1 AND o.media_id IS NULL"
    ).fetchone()[0]


def backfill(db, limit: int | None = None, progress=None, checkpoint=lambda: None) -> dict:
    """OCR screen photos that have no ocr_text row yet; safe to call repeatedly."""
    total = pending_count(db)
    if limit is not None:
        total = min(total, limit)
    if total <= 0:
        return {"available": is_available(), "processed": 0, "with_text": 0}
    try:
        get_engine()
    except Exception as exc:  # optional dependency missing
        return {"available": False, "processed": 0, "with_text": 0, "error": str(exc)}
    processed = with_text = 0

    def batches():
        last = -1
        while processed < total:
            rows = db.conn.execute(
                "SELECT m.id, m.path FROM media m LEFT JOIN ocr_text o ON o.media_id=m.id "
                "WHERE m.is_screen=1 AND o.media_id IS NULL AND m.id>? ORDER BY m.id LIMIT ?",
                (last, min(100, total - processed))).fetchall()
            if not rows:
                return
            yield from rows
            last = rows[-1]["id"]

    for row in batches():
        checkpoint()
        result = recognize(row["path"])
        db.conn.execute(
            "INSERT OR REPLACE INTO ocr_text(media_id, text, line_count, mean_score, ocr_at) "
            "VALUES(?,?,?,?,?)",
            (int(row["id"]), result["text"], result["line_count"], result["mean_score"],
             datetime.now().isoformat(timespec="seconds")),
        )
        processed += 1
        with_text += int(bool(result["text"]))
        db.commit()      # never hold the write lock while the next image is recognised
        if progress is not None:
            try:
                progress({"stage": "ocr", "done": processed, "total": total,
                          "with_text": with_text})
            except Exception:
                pass
    db.commit()
    return {"available": True, "processed": processed, "with_text": with_text}


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _snippet(text: str, terms: list[str], radius: int = 42) -> str:
    lower = text.lower()
    hits = [lower.find(t.lower()) for t in terms]
    hits = [i for i in hits if i >= 0]
    pos = min(hits) if hits else 0
    start, end = max(0, pos - radius), min(len(text), pos + radius * 2)
    piece = text[start:end].replace("\n", " ")
    return ("…" if start > 0 else "") + piece + ("…" if end < len(text) else "")


def _bigrams(text: str) -> set[str]:
    text = re.sub(r"\s+", "", text.lower())
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _fuzzy_hits(db, terms: list[str], top_k: int) -> list[dict]:
    """Fallback for OCR errors/line breaks: character-bigram overlap with the query.

    Example: OCR reads "上海市商业统\\n发票" for the real title "上海市商业统一发票".
    7 of 8 query bigrams still match, while exact substring search returns nothing.
    """
    query = re.sub(r"\s+", "", "".join(terms)).lower()
    qb = _bigrams(query)
    if len(query) < 4 or not qb:
        return []
    rows = db.conn.execute(
        "SELECT m.id, m.path, m.taken_at, m.city, m.kind, o.text, o.mean_score, o.line_count "
        "FROM ocr_text o JOIN media m ON m.id=o.media_id "
        "WHERE COALESCE(m.is_screen, 0)=1 AND o.text != ''"
    )
    scored = []
    for row in rows:
        overlap = len(qb & _bigrams(row["text"])) / len(qb)
        if overlap >= 0.65:
            scored.append((overlap, row))
    if not scored:
        return []
    best = max(score for score, _ in scored)
    # Keep only results close to the best coverage, so a broad long word does not
    # pull in unrelated documents; short 4-character queries rarely qualify.
    hits = []
    for overlap, row in scored:
        if overlap < best - 0.15:
            continue
        text = row["text"]
        hits.append({
            "id": int(row["id"]), "name": Path(row["path"]).name, "kind": row["kind"],
            "taken_at": row["taken_at"], "city": row["city"],
            "snippet": _snippet(text, [], radius=42), "match_count": 0,
            "mean_score": round(float(row["mean_score"] or 0.0), 4),
            "line_count": int(row["line_count"] or 0), "match_type": "fuzzy",
            "coverage": round(overlap, 3),
        })
    hits.sort(key=lambda h: (-h["coverage"], -h["mean_score"], h["taken_at"] or ""))
    return hits[:top_k]


def all_ocr_hits(db, top_k: int = 5000) -> list[dict]:
    """All non-empty OCR rows (used when the query has filters but no content words)."""
    rows = db.conn.execute(
        "SELECT m.id, m.path, m.taken_at, m.city, m.kind, o.text, o.mean_score, o.line_count "
        "FROM ocr_text o JOIN media m ON m.id=o.media_id "
        "WHERE COALESCE(m.is_screen, 0)=1 AND o.text != '' ORDER BY m.taken_at LIMIT ?", (top_k,)
    )
    return [{
        "id": int(row["id"]), "name": Path(row["path"]).name, "kind": row["kind"],
        "taken_at": row["taken_at"], "city": row["city"],
        "snippet": _snippet(row["text"], [], radius=42), "match_count": 0, "terms_matched": 0,
        "mean_score": round(float(row["mean_score"] or 0.0), 4),
        "line_count": int(row["line_count"] or 0), "match_type": "filter",
    } for row in rows]


_OCR_STOPWORDS = {"的", "了", "和", "与", "是", "在"}
# User-intent words that describe the medium, not likely content on the screenshot.
_OCR_INTENT_WORDS = {"截图", "扫描件", "扫描"}


def split_terms(semantic: str) -> list[str]:
    """Split parsed content into OCR lookup terms using jieba search-mode if available."""
    semantic = (semantic or "").strip()
    if not semantic:
        return []
    try:
        import jieba

        pieces = list(jieba.cut_for_search(semantic))
    except Exception:
        pieces = semantic.split()
    out = []
    for piece in pieces:
        term = piece.strip()
        if (not term or term in _OCR_STOPWORDS or term in _OCR_INTENT_WORDS
                or re.fullmatch(r"[\W_]+", term)):
            continue
        if term not in out:
            out.append(term)
    # jieba search-mode emits single-character fragments such as “买”“交”“拍”;
    # for multi-character queries these dominate OR matching with noise.
    if any(len(term) > 1 for term in out):
        out = [term for term in out if len(term) > 1]
    return out


TOKEN_COVERAGE_THRESHOLD = 0.60


def content_text(semantic: str) -> str:
    """Remove intent words (截图/扫描件) before measuring term coverage."""
    compact = re.sub(r"\s+", "", semantic or "")
    for word in sorted(_OCR_INTENT_WORDS, key=len, reverse=True):
        compact = compact.replace(word, "")
    return compact


def terms_coverage(query: str, matched_terms: list[str]) -> float:
    """Fraction of non-whitespace query characters covered by matched terms."""
    compact = re.sub(r"\s+", "", query).lower()
    if not compact:
        return 0.0
    covered = [False] * len(compact)
    for term in matched_terms:
        token = term.lower()
        start = 0
        while token:
            pos = compact.find(token, start)
            if pos < 0:
                break
            for i in range(pos, pos + len(token)):
                covered[i] = True
            start = pos + 1
    return sum(covered) / len(compact)


def search_ocr(db, query: str, top_k: int = 20, require_all: bool = True) -> list[dict]:
    """Substring search over OCR text.

    Whitespace-separated terms are AND-ed by default. ``require_all=False`` is used by
    the query-aware fallback: rank by the number of distinct terms matched, then count.
    """
    terms = [t for t in (query or "").strip().split() if t]
    if not terms:
        return []
    joiner = " AND " if require_all else " OR "
    where = joiner.join(["replace(lower(o.text),' ','') LIKE ? ESCAPE '\\'"] * len(terms))
    params = ["%" + _escape_like(t.lower()) + "%" for t in terms]
    rows = db.conn.execute(
        "SELECT m.id, m.path, m.taken_at, m.city, m.kind, o.text, o.mean_score, o.line_count "
        "FROM ocr_text o JOIN media m ON m.id=o.media_id "
        "WHERE COALESCE(m.is_screen, 0)=1 AND o.text != '' AND " + where,
        params,
    )
    hits = []
    for row in rows:
        text = row["text"]
        lower = text.lower().replace(" ", "")      # OCR puts spaces between label and value
        counts = [lower.count(t.lower()) for t in terms]
        if require_all and any(c <= 0 for c in counts):
            continue
        if not any(c > 0 for c in counts):
            continue
        hits.append({
            "id": int(row["id"]), "name": Path(row["path"]).name, "kind": row["kind"],
            "taken_at": row["taken_at"], "city": row["city"],
            "snippet": _snippet(text, terms), "match_count": sum(counts),
            "mean_score": round(float(row["mean_score"] or 0.0), 4),
            "line_count": int(row["line_count"] or 0),
            "match_type": "exact",
            "terms_matched": sum(1 for c in counts if c > 0),
            "terms_total": len(terms),
            "matched_terms": [t for t, c in zip(terms, counts) if c > 0],
        })
    hits.sort(key=lambda h: (-h["terms_matched"], -h["match_count"], -h["mean_score"],
                             h["taken_at"] or ""))
    if hits:
        return hits[:top_k]
    return _fuzzy_hits(db, terms, top_k) if require_all else []

"""OCR text index: storage, search and backfill (RapidOCR itself is monkeypatched)."""
from __future__ import annotations

import pytest

from mediaking import ocr
from mediaking.db import DB


def _add(db, name: str, is_screen: int):
    db.upsert_media(
        dict(path=f"C:/photos/{name}", kind="photo", mtime=1.0, size=1,
             taken_at="2014-05-24T14:00:00", time_source="exif", lat=None, lon=None,
             city=None, city_en=None, country=None, width=100, height=80,
             duration=None, camera=None, is_screen=is_screen,
             screen_score=0.04 if is_screen else -0.03),
        [],
    )


def test_search_ocr_requires_all_terms_and_only_searches_screen_text(tmp_path):
    db = DB(tmp_path / "index.db")
    _add(db, "receipt.jpg", 1)
    _add(db, "holiday.jpg", 0)
    db.conn.execute("INSERT INTO ocr_text(media_id,text,line_count,mean_score) SELECT id,?,2,0.93 FROM media WHERE path=?",
                    ("发票号码 12345\n金额 100.00", "C:/photos/receipt.jpg"))
    db.conn.commit()
    hits = ocr.search_ocr(db, "发票 12345")
    assert len(hits) == 1
    assert hits[0]["name"] == "receipt.jpg"
    assert "发票号码" in hits[0]["snippet"]
    assert ocr.search_ocr(db, "发票 不存在") == []
    # LIKE wildcards must not act as wildcards.
    assert ocr.search_ocr(db, "%") == []
    db.conn.close()


def test_backfill_only_ocrads_screen_media_and_is_idempotent(monkeypatch, tmp_path):
    db = DB(tmp_path / "index.db")
    _add(db, "screen.jpg", 1)
    _add(db, "normal.jpg", 0)
    db.commit()
    monkeypatch.setattr(ocr, "get_engine", lambda: object())
    calls = []

    def fake_recognize(path):
        calls.append(path)
        return {"text": "截图里的文字", "line_count": 1, "mean_score": 0.9}

    monkeypatch.setattr(ocr, "recognize", fake_recognize)
    result = ocr.backfill(db)
    assert result["processed"] == 1 and result["with_text"] == 1
    assert len(calls) == 1 and calls[0].endswith("screen.jpg")
    rows = db.conn.execute("SELECT text FROM ocr_text").fetchall()
    assert [r[0] for r in rows] == ["截图里的文字"]
    assert ocr.pending_count(db) == 0
    assert ocr.backfill(db)["processed"] == 0
    db.conn.close()

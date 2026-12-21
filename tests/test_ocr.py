"""OCR text index: storage, search and backfill (RapidOCR itself is monkeypatched)."""
from __future__ import annotations

import pytest

from mediaking import ocr
from mediaking.db import DB


def _add(db, name: str, is_screen: int, taken_at: str = "2014-05-24T14:00:00"):
    db.upsert_media(
        dict(path=f"C:/photos/{name}", kind="photo", mtime=1.0, size=1,
             taken_at=taken_at, time_source="exif", lat=None, lon=None,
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


def test_fuzzy_fallback_survives_one_missing_ocr_character(tmp_path):
    db = DB(tmp_path / "index.db")
    _add(db, "invoice.jpg", 1)
    db.conn.execute(
        "INSERT INTO ocr_text(media_id,text,line_count,mean_score) SELECT id,?,5,0.95 FROM media",
        ("发票\n上海市商业统\n发票代码：131000921351\n发票联\n发票号码：02699025",),
    )
    db.conn.commit()
    hits = ocr.search_ocr(db, "上海市商业统一发票")
    assert len(hits) == 1 and hits[0]["name"] == "invoice.jpg"
    assert hits[0]["match_type"] == "fuzzy"
    assert hits[0]["coverage"] >= 0.7
    assert ocr.search_ocr(db, "完全不存在的一段长句子") == []
    db.conn.close()


def test_engine_ocr_search_uses_query_parser_filters_and_token_fallback(tmp_path):
    db = DB(tmp_path / "index.db")
    _add(db, "insurance.jpg", 1, "2014-06-09T15:50:06")
    _add(db, "invoice2017.jpg", 1, "2017-02-18T08:53:16")
    db.conn.execute(
        "INSERT INTO ocr_text(media_id,text,line_count,mean_score) "
        "SELECT id,?,2,0.95 FROM media WHERE path LIKE ?",
        ("员工在保险公司的说明", "%insurance.jpg"),
    )
    db.conn.execute(
        "INSERT INTO ocr_text(media_id,text,line_count,mean_score) "
        "SELECT id,?,2,0.95 FROM media WHERE path LIKE ?",
        ("发票号码 02699025", "%invoice2017.jpg"),
    )
    db.commit()
    db.conn.close()
    from mediaking.engine import MediaEngine

    engine = MediaEngine(tmp_path / "index.db")
    # “员工保险”: OCR has 员工 and 保险 but not the contiguous phrase -> OR fallback.
    hits = engine.search_text("员工保险", top_k=5)
    assert [h["name"] for h in hits] == ["insurance.jpg"]
    # 时间限制沿用 AI 照片搜索的解析器，不会返回 2017 的发票。
    hits = engine.search_text("2014年的发票", top_k=5)
    assert hits == []
    hits = engine.search_text("2017年的发票", top_k=5)
    assert [h["name"] for h in hits] == ["invoice2017.jpg"]
    # Filter-only queries (e.g. just “照片” / a year) still list matching OCR media.
    hits = engine.search_text("照片", top_k=5)
    assert {h["name"] for h in hits} == {"insurance.jpg", "invoice2017.jpg"}
    assert all(h["match_type"] == "filter" for h in hits)
    # A single incidental token (“力学” in a transcript) must not pass the 60% coverage gate.
    more = DB(tmp_path / "index.db")
    _add(more, "physics.jpg", 1)
    more.conn.execute(
        "INSERT OR REPLACE INTO ocr_text(media_id,text,line_count,mean_score) "
        "SELECT id,?,3,0.95 FROM media WHERE path LIKE ?",
        ("环境流体力学 成绩 81", "%physics.jpg"),
    )
    more.commit()
    more.conn.close()
    assert engine.search_text("量子力学教科书", top_k=5) == []


def test_auto_ocr_can_be_disabled_for_first_large_library_pass(monkeypatch, tmp_path):
    from mediaking import indexer

    db = DB(tmp_path / "index.db")
    _add(db, "screen.jpg", 1)
    db.commit()
    monkeypatch.setattr(indexer.config, "AUTO_OCR", False)
    monkeypatch.setattr(indexer, "ocr_backfill",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("OCR should be skipped")))
    stats = {}
    indexer._run_ocr(db, stats, lambda event: None)
    assert "ocr_processed" not in stats
    assert ocr.pending_count(db) == 1
    db.conn.close()

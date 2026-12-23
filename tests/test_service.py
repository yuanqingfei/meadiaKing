"""Tests for the local Service/Engine boundary and the loopback HTTP adapter.

These tests use a fake text embedder: no Chinese-CLIP download and no network required.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from mediaking.db import DB
from mediaking.memories import Event, Trip
from mediaking.query import Query
from mediaking.search import Hit, search_confidence
from mediaking.service import MediaService, ServiceError


# ------------------------------------------------------------------ helpers
class _DummyGazetteer:
    def __init__(self, *args, **kwargs):
        pass

    def find_in_text(self, text):
        return []


class _FakeEmbedder:
    """Two-dimensional toy embedding: anything mentioning 海 → [1, 0], else [0, 1]."""

    def text(self, prompts):
        if any("海" in p for p in prompts):
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)


def _isolate(monkeypatch):
    import mediaking.indexer as indexer
    import mediaking.search as search

    monkeypatch.setattr(search, "Gazetteer", _DummyGazetteer)
    monkeypatch.setattr(search, "get_embedder", lambda model_name: _FakeEmbedder())
    monkeypatch.setattr(indexer, "Gazetteer", _DummyGazetteer)


def _seed_db(db_path: Path, tmp_path: Path) -> None:
    db = DB(db_path)

    def rec(name: str, taken_at: str, vec: list[float]) -> None:
        db.upsert_media(
            dict(path=str(tmp_path / name), kind="photo", mtime=1.0, size=1,
                 taken_at=taken_at, time_source="exif", lat=None, lon=None,
                 city=None, city_en=None, country=None, width=100, height=80,
                 duration=None, camera=None),
            [(0.0, np.array(vec, dtype=np.float32))],
        )

    rec("sea.jpg", "2014-05-24T14:00:00", [1.0, 0.0])
    rec("cake.jpg", "2014-08-02T20:00:00", [0.0, 1.0])
    db.commit()
    db.conn.close()


# ------------------------------------------------------------------ pure helpers
def test_memories_titles_are_cross_platform():
    """The old %-m/%-d strftime flags crash on Windows."""
    e1 = Event(items=[], start=datetime(2014, 5, 24, 14, 0),
               end=datetime(2014, 5, 24, 14, 30), city="杭州", country="CN",
               label="湖光山色")
    assert e1.title == "2014年5月24日 · 杭州 · 湖光山色"

    e2 = Event(items=[], start=datetime(2014, 5, 25, 9, 0),
               end=datetime(2014, 5, 25, 10, 0), city="杭州", country="CN", label="日常")
    trip = Trip(events=[e1, e2], cities=["杭州"])
    assert trip.title == "杭州之旅 · 2014年5月24日–5月25日"


# ------------------------------------------------------------------ service
def test_service_search_and_stats_json(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    db_path = tmp_path / "index.db"
    _seed_db(db_path, tmp_path)
    service = MediaService(db_path=db_path)

    stats = service.stats()
    assert stats["total"] == 2
    assert stats["photos"] == 2
    assert stats["videos"] == 0
    assert stats["geotagged"] == 0
    assert stats["range"] == {"min": "2014-05-24T14:00:00", "max": "2014-08-02T20:00:00"}
    assert stats["db_path"] == str(db_path)
    assert "video_ready" in stats["capabilities"]

    # A semantic query returns the full ranking (the old top1-0.06 floor used to hide results).
    result = service.search("海边的照片", top_k=5)
    assert result["query"] == "海边的照片"
    assert result["semantic"] == "海边"
    assert result["kind"] == "photo"
    assert result["count"] == 2
    hit = result["hits"][0]
    assert hit["name"] == "sea.jpg"
    assert hit["taken_at"] == "2014-05-24T14:00:00"
    assert hit["score"] == 1.0
    assert hit["rank"] == 1
    assert result["hits"][1]["name"] == "cake.jpg"
    assert result["confidence"]["level"] == "ok"
    assert result["confidence"]["top_score"] == 1.0
    # JSON-safe (no datetimes / numpy scalars).
    json.dumps(result, ensure_ascii=False)

    # Structural kind filter excludes the only candidate.
    none = service.search("海边的视频", top_k=5)
    assert none["count"] == 0 and none["hits"] == []

    weeks = service.search("2014年5月的照片", top_k=5)
    assert weeks["count"] == 1 and weeks["hits"][0]["name"] == "sea.jpg"
    assert weeks["hits"][0]["score"] is None


def test_search_confidence_levels():
    semantic = Query(raw="x", semantic="x")
    assert search_confidence(Query(raw="2014年5月"), []) is None
    assert search_confidence(semantic, [])["level"] == "none"
    assert search_confidence(semantic, [Hit({}, score=0.30)])["level"] == "low"
    assert search_confidence(semantic, [Hit({}, score=0.50)])["level"] == "ok"


def test_service_search_validation(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    service = MediaService(db_path=tmp_path / "index.db")
    with pytest.raises(ServiceError) as ei:
        service.search("   ")
    assert ei.value.code == "invalid_query"
    with pytest.raises(ServiceError) as ei:
        service.search("x", now="not-a-date")
    assert ei.value.code == "invalid_now"
    with pytest.raises(ServiceError) as ei:
        service.start_index([str(tmp_path / "missing")])
    assert ei.value.code == "folder_not_found"


def test_screen_media_is_excluded_from_search_and_stats(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    db_path = tmp_path / "index.db"
    db = DB(db_path)
    for name, is_screen in (("screen.jpg", 1), ("sea.jpg", 0)):
        db.upsert_media(
            dict(path=str(tmp_path / name), kind="photo", mtime=1.0, size=1,
                 taken_at="2014-05-24T14:00:00", time_source="exif", lat=None, lon=None,
                 city=None, city_en=None, country=None, width=100, height=80,
                 duration=None, camera=None, is_screen=is_screen,
                 screen_score=0.05 if is_screen else -0.03),
            [(0.0, np.array([1.0, 0.0], dtype=np.float32))],
        )
    db.commit()
    db.conn.close()

    service = MediaService(db_path=db_path)
    stats = service.stats()
    assert stats["total"] == 1 and stats["photos"] == 1
    assert stats["excluded_screen"] == 1
    result = service.search("海边的照片", top_k=5)
    assert [h["name"] for h in result["hits"]] == ["sea.jpg"]


def test_background_index_job_and_indexed_folders(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    service = MediaService(db_path=tmp_path / "index.db")
    folder = tmp_path / "empty_album"
    folder.mkdir()

    job = service.start_index([str(folder)])
    assert job["state"] in ("queued", "running")

    status = job
    deadline = time.time() + 10
    while time.time() < deadline:
        status = service.job_status(job["id"])
        if status["state"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert status["state"] == "done", status.get("error")
    assert status["stats"]["totals"]["scanned"] == 0
    assert status["stats"]["folders"][str(folder.resolve())]["new_or_changed"] == 0

    stats = service.stats()
    assert stats["total"] == 0
    assert stats["folders"] == [str(folder.resolve())]
    assert service.current_job()["id"] == job["id"]

    with pytest.raises(ServiceError) as ei:
        service.job_status("does-not-exist")
    assert ei.value.code == "job_not_found"


# ------------------------------------------------------------------ HTTP adapter
def _start_server(service: MediaService):
    from mediaking.server import create_server

    server = create_server(service=service, port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


def test_http_ui_stats_search_and_thumbnail(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    db_path = tmp_path / "index.db"
    _seed_db(db_path, tmp_path)
    service = MediaService(db_path=db_path)
    server, thread, base = _start_server(service)
    try:
        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "MediaKing" in html
            assert "script-src 'self'" in resp.headers.get("Content-Security-Policy", "")
        with urllib.request.urlopen(base + "/static/app.js", timeout=5) as resp:
            assert resp.status == 200
            assert "application/javascript" in resp.headers["Content-Type"]

        with urllib.request.urlopen(base + "/api/stats", timeout=5) as resp:
            stats = json.load(resp)
        assert stats["total"] == 2

        req = urllib.request.Request(
            base + "/api/search",
            data=json.dumps({"query": "海边的照片", "top_k": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            result = json.load(resp)
        assert result["count"] == 2
        hit = result["hits"][0]

        with urllib.request.urlopen(f"{base}/api/thumb/{hit['id']}?size=120", timeout=5) as resp:
            assert resp.headers["Content-Type"] == "image/jpeg"
            assert resp.read(2) == b"\xff\xd8"  # JPEG SOI; the fake path falls back to a placeholder

        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(base + "/api/does-not-exist", timeout=5)
        assert ei.value.code == 404
        body = json.loads(ei.value.read().decode("utf-8"))
        assert body["error"]["code"] == "not_found"

        # POST must be JSON (also blocks simple cross-site form posts).
        req = urllib.request.Request(base + "/api/search", data=b"{}", method="POST")
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=5)
        assert ei.value.code == 415
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_http_search_text(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    db_path = tmp_path / "index.db"
    db = DB(db_path)
    db.upsert_media(
        dict(path=str(tmp_path / "receipt.jpg"), kind="photo", mtime=1.0, size=1,
             taken_at="2014-05-24T14:00:00", time_source="exif", lat=None, lon=None,
             city=None, city_en=None, country=None, width=100, height=80,
             duration=None, camera=None, is_screen=1, screen_score=0.04), [])
    mid = db.conn.execute("SELECT id FROM media").fetchone()[0]
    db.conn.execute("INSERT INTO ocr_text(media_id,text,line_count,mean_score) VALUES(?,?,?,?)",
                    (mid, "发票号码 12345\n金额 100.00", 2, 0.93))
    db.commit()
    db.conn.close()

    service = MediaService(db_path=db_path)
    server, thread, base = _start_server(service)
    try:
        req = urllib.request.Request(
            base + "/api/search-text",
            data=json.dumps({"query": "发票 12345", "top_k": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            result = json.load(resp)
        assert result["count"] == 1
        assert result["hits"][0]["name"] == "receipt.jpg"
        assert "发票号码" in result["hits"][0]["snippet"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_pressing_start_continues_a_paused_job_but_uploads_do_not(tmp_path, monkeypatch):
    """After a crash the job is paused; 「开始索引」 used to silently do nothing."""
    folder = tmp_path / "photos"
    folder.mkdir()
    service = MediaService(tmp_path / "index.db")
    calls = []
    monkeypatch.setattr(service.engine, "index", lambda folders, **kw: calls.append(folders) or {"totals": {}})
    service._active_job_id = "busy"                       # hold the queue
    job = service.start_index(str(folder))
    service.control_job(job["id"], "pause")
    service._active_job_id = None

    assert service._enqueue("index", job["folders"])["state"] == "paused"   # e.g. upload / auto index
    assert service.start_index(str(folder))["id"] == job["id"]
    deadline = time.time() + 5
    while service.outstanding_jobs() and time.time() < deadline:
        time.sleep(0.02)
    assert calls == [job["folders"]]
    assert service.job_status(job["id"])["state"] == "done"

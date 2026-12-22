"""Tests for pagination, total match counts, low-relevance divider, and burst collapsing."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from mediaking import config
from mediaking.db import DB
from mediaking.server import create_server
from mediaking.service import MediaService, ServiceError


class _DummyGazetteer:
    def __init__(self, *args, **kwargs):
        pass

    def find_in_text(self, text):
        return []


class _AxisEmbedder:
    def text(self, prompts):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _isolate(monkeypatch):
    import mediaking.indexer as indexer
    import mediaking.search as search

    monkeypatch.setattr(search, "Gazetteer", _DummyGazetteer)
    monkeypatch.setattr(search, "get_embedder", lambda model_name: _AxisEmbedder())
    monkeypatch.setattr(indexer, "Gazetteer", _DummyGazetteer)


def _insert(db: DB, tmp_path: Path, name: str, taken_at: str | None, vec: list[float] | None,
            kind: str = "photo") -> None:
    vectors = [(0.0, np.array(vec, dtype=np.float32))] if vec is not None else []
    db.upsert_media(
        dict(path=str(tmp_path / name), kind=kind, mtime=1.0, size=1,
             taken_at=taken_at, time_source="exif", lat=None, lon=None,
             city=None, city_en=None, country=None, width=100, height=80,
             duration=None, camera=None),
        vectors,
    )


def _unit(theta: float, z: float = 0.0) -> list[float]:
    r = float(np.sqrt(max(0.0, 1.0 - z * z)))
    return [r * float(np.cos(theta)), r * float(np.sin(theta)), z, 0.0]


def test_filter_only_pagination_beyond_200_and_epoch_safe(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    db_path = tmp_path / "index.db"
    db = DB(db_path)
    base = datetime(2023, 1, 1, 10, 0, 0)
    # Include a 1970-01-01 photo to ensure naive epoch math never crashes on Windows.
    _insert(db, tmp_path, "epoch.jpg", "1970-01-01T00:00:00", _unit(0.1))
    for i in range(259):
        dt = (base + timedelta(minutes=i * 10)).isoformat(timespec="seconds")
        _insert(db, tmp_path, f"p_{i:03d}.jpg", dt, _unit(0.2 + (i % 10) * 0.05))
    db.commit()
    db.conn.close()

    service = MediaService(db_path=db_path)
    seen_names: list[str] = []
    seen_ranks: list[int] = []
    offset = 0
    pages = []
    while True:
        res = service.search("照片", top_k=100, offset=offset)
        pages.append(res)
        assert res["total_matched"] == 260
        seen_names.extend(h["name"] for h in res["hits"])
        seen_ranks.extend(h["rank"] for h in res["hits"])
        if not res["has_more"]:
            assert res["next_offset"] is None
            break
        offset = res["next_offset"]

    assert [p["count"] for p in pages] == [100, 100, 60]
    assert len(seen_names) == len(set(seen_names)) == 260
    assert seen_ranks == list(range(1, 261))
    assert seen_names[0] == "epoch.jpg"

    # Burst collapse on filter-only query with 1970-01-01 item must not crash.
    collapsed = service.search("照片", top_k=100, offset=0, collapse_bursts=True)
    assert collapsed["total_matched"] == 260
    assert collapsed["total_groups"] is not None


def test_semantic_pagination_and_low_relevance_divider(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    db_path = tmp_path / "index.db"
    db = DB(db_path)
    # 130 visible photos: top 80 have score >= 0.45, bottom 50 have score <= 0.35.
    for i in range(80):
        score = 0.90 - i * 0.005  # 0.90 .. 0.505
        y = float(np.sqrt(1.0 - score * score))
        _insert(db, tmp_path, f"high_{i:03d}.jpg", f"2024-06-01T10:{i % 60:02d}:00", [score, y, 0.0, 0.0])
    for i in range(50):
        score = 0.35 - i * 0.004  # 0.35 .. 0.154
        y = float(np.sqrt(1.0 - score * score))
        _insert(db, tmp_path, f"low_{i:03d}.jpg", f"2024-07-01T10:{i % 60:02d}:00", [score, y, 0.0, 0.0])
    db.commit()
    db.conn.close()

    service = MediaService(db_path=db_path)
    p1 = service.search("海边", top_k=60, offset=0)
    p2 = service.search("海边", top_k=60, offset=p1["next_offset"])
    p3 = service.search("海边", top_k=60, offset=p2["next_offset"])

    assert [p["count"] for p in (p1, p2, p3)] == [60, 60, 10]
    assert p1["has_more"] and p2["has_more"] and not p3["has_more"]
    assert p1["candidate_count"] == 130
    assert p1["confidence"]["level"] == "ok"
    assert p2["confidence"]["level"] == "ok"
    assert p3["confidence"]["level"] == "ok"
    assert p1["confidence"]["top_score"] == p2["confidence"]["top_score"] == p3["confidence"]["top_score"]
    assert p1["relevance_floor"] == p2["relevance_floor"] == p3["relevance_floor"]
    assert p1["relevance_floor"] == round(min(config.LOW_CONFIDENCE_SCORE - 0.02, 0.90 - config.LOW_RELEVANCE_DROP), 4)

    all_hits = p1["hits"] + p2["hits"] + p3["hits"]
    assert [h["rank"] for h in all_hits] == list(range(1, 131))
    assert all(not h["low_relevance"] for h in all_hits[:80])
    assert all(h["low_relevance"] for h in all_hits[80:])


def test_burst_collapsing_rules_and_pagination(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    db_path = tmp_path / "index.db"
    db = DB(db_path)

    # Burst A: 3 nearly identical shots within 2 minutes (fast window, sim >= 0.98).
    _insert(db, tmp_path, "burstA_1.jpg", "2024-05-01T10:00:00", [0.95, 0.3122, 0.0, 0.0])
    _insert(db, tmp_path, "burstA_2.jpg", "2024-05-01T10:00:30", [0.94, 0.3412, 0.0, 0.0])
    _insert(db, tmp_path, "burstA_3.jpg", "2024-05-01T10:01:40", [0.93, 0.3676, 0.0, 0.0])

    # Burst B: 2 very similar shots 15 minutes apart (window, sim >= 0.90).
    _insert(db, tmp_path, "burstB_1.jpg", "2024-05-01T11:00:00", [0.88, 0.0, 0.4750, 0.0])
    _insert(db, tmp_path, "burstB_2.jpg", "2024-05-01T11:15:00", [0.87, 0.0, 0.4931, 0.0])

    # Visually identical to Burst A, but taken 3 years later -> MUST NOT collapse with A.
    _insert(db, tmp_path, "later_year.jpg", "2027-05-01T10:00:00", [0.945, 0.3271, 0.0, 0.0])

    # Taken 1 minute after Burst A, but orthogonal visual content -> MUST NOT collapse with A.
    _insert(db, tmp_path, "different_scene.jpg", "2024-05-01T10:01:00", [0.20, 0.0, 0.0, 0.9798])

    # Audio item mentioning the query term -> never collapses with photos and never crashes.
    _insert(db, tmp_path, "海边录音.wav", "2024-05-01T10:00:10", None, kind="audio")

    db.commit()
    db.conn.close()

    service = MediaService(db_path=db_path)
    p1 = service.search("海边", top_k=2, offset=0, collapse_bursts=True)
    p2 = service.search("海边", top_k=2, offset=p1["next_offset"], collapse_bursts=True)
    p3 = service.search("海边", top_k=2, offset=p2["next_offset"], collapse_bursts=True)

    assert p1["total_groups"] == 5  # audio + Burst A + later_year + Burst B + different_scene
    all_groups = p1["hits"] + p2["hits"] + p3["hits"]
    assert len(all_groups) == 5
    assert not p3["has_more"]
    assert [g["rank"] for g in all_groups] == [1, 2, 3, 4, 5]

    by_name = {g["name"]: g for g in all_groups}
    assert by_name["burstA_1.jpg"]["burst_count"] == 3
    assert [m["name"] for m in by_name["burstA_1.jpg"]["burst_items"]] == [
        "burstA_1.jpg", "burstA_2.jpg", "burstA_3.jpg"
    ]
    assert by_name["burstB_1.jpg"]["burst_count"] == 2
    assert [m["name"] for m in by_name["burstB_1.jpg"]["burst_items"]] == [
        "burstB_1.jpg", "burstB_2.jpg"
    ]
    assert by_name["later_year.jpg"]["burst_count"] == 1
    assert "burst_items" not in by_name["later_year.jpg"]
    assert by_name["different_scene.jpg"]["burst_count"] == 1
    assert by_name["海边录音.wav"]["burst_count"] == 1


def test_http_search_pagination_bursts_and_invalid_offset(monkeypatch, tmp_path):
    _isolate(monkeypatch)
    db_path = tmp_path / "index.db"
    db = DB(db_path)
    _insert(db, tmp_path, "a1.jpg", "2024-05-01T10:00:00", [0.95, 0.3122, 0.0, 0.0])
    _insert(db, tmp_path, "a2.jpg", "2024-05-01T10:00:20", [0.94, 0.3412, 0.0, 0.0])
    _insert(db, tmp_path, "b1.jpg", "2024-05-02T10:00:00", [0.80, 0.0, 0.6, 0.0])
    db.commit()
    db.conn.close()

    service = MediaService(db_path=db_path)
    server = create_server(service=service, port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(payload):
        req = urllib.request.Request(
            base + "/api/search",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.load(resp)

    try:
        res = post({"query": "海边", "top_k": 1, "offset": 0, "collapse_bursts": True})
        assert res["count"] == 1
        assert res["has_more"] is True
        assert res["next_offset"] == 1
        assert res["hits"][0]["burst_count"] == 2
        assert len(res["hits"][0]["burst_items"]) == 2

        res2 = post({"query": "海边", "top_k": 1, "offset": 1, "collapse_bursts": True})
        assert res2["count"] == 1
        assert res2["has_more"] is False
        assert res2["hits"][0]["name"] == "b1.jpg"
        assert res2["hits"][0]["rank"] == 2

        with pytest.raises(urllib.error.HTTPError) as ei:
            post({"query": "海边", "top_k": 10, "offset": -1})
        assert ei.value.code == 400
        err_body = json.loads(ei.value.read().decode("utf-8"))
        assert err_body["error"]["code"] == "invalid_offset"

        with pytest.raises(ServiceError) as sei:
            service.search("海边", top_k=10, offset=True)
        assert sei.value.code == "invalid_offset"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

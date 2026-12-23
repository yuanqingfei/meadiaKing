"""Photos wrongly taken for screenshots: see them, put them back, and keep it that way."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image

from mediaking import indexer
from mediaking.db import DB
from mediaking.server import create_server
from mediaking.service import MediaService, ServiceError


class Emb:
    variant = "fp32"

    def images(self, images):
        return np.tile(np.array([[1.0, 0.0]], np.float32), (len(images), 1))

    def texts(self, texts):                 # every picture looks like a screenshot
        return np.array([[1.0, 0.0] if len(texts) == 9 else [0.0, 1.0]] * len(texts), np.float32)


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "get_embedder", lambda name: Emb())
    monkeypatch.setattr(indexer.config, "AUTO_OCR", False)
    photos = tmp_path / "photos"
    photos.mkdir()
    for i in range(3):
        Image.new("RGB", (64, 48), (i * 60, 90, 90)).save(photos / f"p{i}.jpg")
    path = tmp_path / "index.db"

    def index():
        db = DB(path)
        try:
            return indexer.index_folder(photos, db)
        finally:
            db.conn.close()

    index()
    return photos, path, index, MediaService(path)


def rows(path, sql):
    db = DB(path)
    try:
        return [tuple(r) for r in db.conn.execute(sql)]
    finally:
        db.conn.close()


def test_restored_photo_stays_after_the_file_changes(lib):
    photos, path, index, service = lib
    page = service.excluded()
    assert page["total"] == 3 and len(page["items"]) == 3
    ids = {i["name"]: i["id"] for i in page["items"]}
    assert service.set_excluded([ids["p0.jpg"]], False) == {"done": [ids["p0.jpg"]], "failed": []}
    assert rows(path, "SELECT count(*) FROM vectors") == [(1,)]
    assert service.stats()["restored_by_user"] == 1 and service.stats()["excluded_screen"] == 2
    assert [i["name"] for i in service.excluded("restored")["items"]] == ["p0.jpg"]

    for name in ("p0.jpg", "p1.jpg"):       # edited later: read again, the filter says "screenshot" to both
        Image.new("RGB", (80, 48), "red").save(photos / name)
    index()
    assert rows(path, "SELECT is_screen FROM media WHERE path LIKE '%p0.jpg'") == [(0,)]
    assert rows(path, "SELECT is_screen FROM media WHERE path LIKE '%p1.jpg'") == [(1,)]
    assert rows(path, "SELECT count(*) FROM vectors") == [(1,)]


def test_hidden_again_is_not_brought_back_by_ocr(lib):
    _, path, _, service = lib
    mid = service.excluded()["items"][0]["id"]
    service.set_excluded([mid], False)
    service.set_excluded([mid], True)
    assert rows(path, "SELECT count(*) FROM vectors") == [(0,)]
    db = DB(path)
    with db.conn:
        db.conn.execute("INSERT INTO ocr_text(media_id,text) VALUES(?, '')", (mid,))
    assert indexer.restore_textless(db, "m") == 0
    db.conn.close()
    assert service.excluded()["total"] == 3 and service.excluded("restored")["total"] == 0


def test_missing_original_is_reported_and_left_alone(lib):
    photos, path, _, service = lib
    item = service.excluded()["items"][0]
    (photos / item["name"]).unlink()
    assert service.set_excluded([item["id"]], False) == {"done": [], "failed": [item["id"]]}
    assert service.excluded()["total"] == 3


def test_likeliest_mistakes_first_and_http(lib):
    _, path, _, service = lib
    db = DB(path)
    with db.conn:
        for i, score in enumerate((0.05, 0.013, 0.03)):
            db.conn.execute("UPDATE media SET screen_score=? WHERE path LIKE ?", (score, f"%p{i}.jpg"))
    db.conn.close()
    server = create_server(service=service, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/api/excluded"

    def call(url, body=None):
        req = urllib.request.Request(url, json.dumps(body).encode() if body else None,
                                     {"Content-Type": "application/json"} if body else {})
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())
    try:
        first = call(base + "?limit=2")
        assert [i["name"] for i in first["items"]] == ["p1.jpg", "p2.jpg"]
        assert call(base, {"ids": [first["items"][0]["id"]]})["done"] == [first["items"][0]["id"]]
        assert call(base)["total"] == 2
        for bad in ({"ids": []}, {"ids": ["1"]}, {"ids": list(range(17))}):
            with pytest.raises(urllib.error.HTTPError) as err:
                call(base, bad)
            assert err.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(ServiceError):
        service.excluded("x")


def test_video_is_restored_with_all_frames(lib, monkeypatch, tmp_path):
    _, path, _, service = lib
    db = DB(path)
    mid = db.upsert_media(dict(path=str(tmp_path / "v.mp4"), kind="video", mtime=1, size=1, is_screen=1,
                               screen_score=.02, taken_at="2024-01-01T10:00:00"), [])
    db.commit()
    db.conn.close()
    monkeypatch.setattr(indexer, "read_video_meta", lambda p: type("M", (), {"duration": 6.0}))
    monkeypatch.setattr(indexer, "extract_frames", lambda p, d: [(t, Image.new("RGB", (9, 9))) for t in (0.0, 2.0, 4.0)])
    assert service.set_excluded([mid], False)["done"] == [mid]
    assert rows(path, f"SELECT t FROM vectors WHERE media_id={mid} ORDER BY t") == [(0.0,), (2.0,), (4.0,)]

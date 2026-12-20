"""Regression: pruning one indexed folder must not remove a sibling with a shared prefix."""
from __future__ import annotations

import sqlite3

import numpy as np

from mediaking.db import DB
from mediaking.indexer import index_folder


class _DummyGazetteer:
    def __init__(self, *args, **kwargs):
        pass


def _add(db: DB, path: str):
    db.upsert_media(
        dict(path=path, kind="photo", mtime=1.0, size=1, taken_at="2014-05-24T14:00:00",
             time_source="exif", lat=None, lon=None, city=None, city_en=None, country=None,
             width=100, height=80, duration=None, camera=None,
             is_screen=0, screen_score=0.0),
        [(0.0, np.array([1.0, 0.0], dtype=np.float32))],
    )


def test_prune_does_not_delete_same_prefix_sibling(monkeypatch, tmp_path):
    import mediaking.indexer as indexer

    monkeypatch.setattr(indexer, "Gazetteer", _DummyGazetteer)
    root = tmp_path / "Photos"
    sibling = tmp_path / "Photos2"
    root.mkdir()
    sibling.mkdir()
    db_path = tmp_path / "index.db"

    db = DB(db_path)
    a = str(root / "gone.jpg")
    b = str(sibling / "keep.jpg")
    _add(db, a)
    _add(db, b)
    db.commit()

    stats = index_folder(root, db, model_name="fake-model", prune=True)
    db.commit()
    db.conn.close()

    # The deleted file inside Photos is pruned; the sibling Photos2 entry must survive.
    assert stats["removed"] == 1
    conn = sqlite3.connect(db_path)
    paths = [r[0] for r in conn.execute("SELECT path FROM media")]
    conn.close()
    assert paths == [b]

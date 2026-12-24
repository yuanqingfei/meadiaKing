"""Index failure isolation and recovery, without a real CLIP download."""
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mediaking import cli, indexer
from mediaking.db import DB, copy_index


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "media"
    root.mkdir()
    db = DB(tmp_path / "index.db")
    monkeypatch.setattr(indexer, "Gazetteer", lambda *_: None)
    try:
        yield root, db
    finally:
        db.conn.close()


def seed(db, path):
    with db.conn:
        mid = db.upsert_media(dict(path=str(path), kind="photo", screen_score=1),
                              [(0, np.array([1, 2]))])
        db.conn.execute("INSERT INTO ocr_text(media_id,text) VALUES(?, 'old')", (mid,))


def test_incomplete_walk_blocks_prune_even_with_override(library, monkeypatch):
    root, db = library
    seed(db, root / "gone.jpg")

    def scandir(folder):
        raise PermissionError("offline")

    monkeypatch.setattr(indexer.os, "scandir", scandir)
    stats = indexer.index_folder(root, db, allow_large_prune=True)
    assert stats["protected"] == stats["scan_errors"] == len(db.existing()) == 1
    assert stats["removed"] == 0


def test_stat_error_blocks_prune(library, monkeypatch):
    root, db = library
    seed(db, root / "old.jpg")

    class Vanished:
        def is_symlink(self):
            return False

        def stat(self):
            raise FileNotFoundError("missing.jpg")

    monkeypatch.setattr(indexer, "scan_media", lambda *a, **kw: [(str(root / "missing.jpg"), "photo", Vanished())])
    stats = indexer.index_folder(root, db)
    assert stats["scan_errors"] == stats["protected"] == 1


def test_mass_prune_needs_explicit_override(library):
    root, db = library
    for i in range(6):
        seed(db, root / f"{i}.jpg")
    assert indexer.index_folder(root, db)["protected"] == 6
    assert len(db.existing()) == 6
    assert indexer.index_folder(root, db, allow_large_prune=True)["removed"] == 6
    assert not db.existing()


def test_snapshot_roundtrip_and_refuse_overwrite(library, tmp_path):
    root, db = library
    seed(db, root / "a.jpg")
    db.set_kv("model", "original")
    backup = tmp_path / "备份 #1.db"
    restored = tmp_path / "restored.db"
    cli.main(["--db", str(db.path), "backup", str(backup)])
    db.set_kv("model", "changed")
    cli.main(["--db", str(restored), "restore", str(backup)])
    with pytest.raises(FileExistsError):
        copy_index(backup, db.path)
    assert db.get_kv("model") == "changed"
    other = DB(restored)
    try:
        assert other.get_kv("model") == "original"
        assert other.existing() == db.existing()
        assert other.load_vectors()[2].tolist() == [[1, 2]]
        assert other.conn.execute("SELECT text FROM ocr_text").fetchone()[0] == "old"
    finally:
        other.conn.close()


def test_invalid_snapshot_rejected(tmp_path):
    source, dest = tmp_path / "bad.db", tmp_path / "new.db"
    source.write_bytes(b"invalid SQLite")
    with pytest.raises(sqlite3.DatabaseError):
        copy_index(source, dest)
    assert not dest.exists()


def test_failed_replace_rolls_back_old_media_vectors_and_ocr(library, monkeypatch):
    root, db = library
    path = root / "a.wav"
    path.touch()
    seed(db, path)
    before = db.existing()
    db.conn.execute("CREATE TRIGGER fail BEFORE INSERT ON media BEGIN SELECT RAISE(ABORT,'full'); END")
    monkeypatch.setattr(indexer, "read_audio_meta", lambda _: indexer.MediaMeta())
    with pytest.raises(sqlite3.IntegrityError, match="full"):
        indexer.index_folder(root, db)
    assert not db.conn.in_transaction
    assert db.existing() == before
    assert db.load_vectors()[2].tolist() == [[1, 2]]
    assert db.conn.execute("SELECT text FROM ocr_text").fetchone()[0] == "old"


class FakeModel:
    def images(self, images):
        if len(images) > 1:
            raise MemoryError("batch too large")
        if images[0] == 3:
            raise ValueError("bad input")
        return np.array([images], dtype=np.float32)

    def evaluate(self, vectors):
        return np.zeros(len(vectors)), np.zeros(len(vectors), dtype=bool)


def test_retry_batches_and_skip_bad_inputs(library, monkeypatch):
    root, db = library
    for i in range(5):
        (root / f"{i}.jpg").touch()
    monkeypatch.setattr(indexer, "get_embedder", lambda _: FakeModel())
    monkeypatch.setattr(indexer, "ScreenDetector", lambda model: model)
    monkeypatch.setattr(indexer, "load_image", lambda p: int(p.stem))

    def metadata(path):
        if path.stem == "2":
            raise OSError("bad metadata")
        return indexer.MediaMeta()

    monkeypatch.setattr(indexer, "read_image_meta", metadata)
    stats = indexer.index_folder(root, db)
    assert stats["photos"] == 3 and stats["skipped"] == 2
    rows = db.conn.execute("SELECT path,vec FROM media JOIN vectors ON media.id=vectors.media_id")
    assert {Path(p).stem: np.frombuffer(v, np.float32)[0] for p, v in rows} == {"0": 0, "1": 1, "4": 4}


def test_timeout_skips_video_and_continues_audio(library, monkeypatch):
    root, db = library
    (root / "slow.mp4").touch()
    (root / "good.wav").touch()
    monkeypatch.setattr(indexer, "get_embedder", lambda _: FakeModel())
    monkeypatch.setattr(indexer, "ScreenDetector", lambda model: model)
    monkeypatch.setattr(indexer, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(indexer, "have_ffmpeg", lambda: True)
    monkeypatch.setattr(indexer, "read_video_meta", lambda _: indexer.MediaMeta())
    monkeypatch.setattr(indexer, "read_audio_meta", lambda _: indexer.MediaMeta())
    calls = []

    def run(cmd, **kwargs):
        calls.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(indexer.subprocess, "run", run)
    stats = indexer.index_folder(root, db)
    assert calls == [120]
    assert stats["skipped"] == stats["audios"] == 1


def test_video_batch_retry_preserves_order_and_rejects_bad_frame():
    assert indexer._embed_frames(FakeModel(), [4, 1, 2]).tolist() == [[4], [1], [2]]
    with pytest.raises(ValueError, match="bad input"):
        indexer._embed_frames(FakeModel(), [1, 3])

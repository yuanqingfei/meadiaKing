"""Recursive media scan and audio metadata/index/search support."""
from __future__ import annotations

import wave

from mediaking.db import DB
from mediaking.engine import MediaEngine
from mediaking.indexer import index_folder, iter_media
from mediaking.metadata import read_audio_meta
from mediaking.search import Library


def _write_wav(path, seconds: float = 1.0, rate: int = 8000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))


def test_iter_media_walks_all_subdirectories_and_recognises_audio(tmp_path):
    root = tmp_path / "library"
    (root / "sub" / "deep").mkdir(parents=True)
    (root / ".hidden").mkdir()
    for name in ("a.jpg", "sub/b.mp4", "sub/deep/c.mp3", "sub/deep/d.flac",
                 ".hidden/ignored.jpg", "sub/notes.txt"):
        p = root / name
        p.write_bytes(b"x")
    got = sorted((p.relative_to(root).as_posix(), kind) for p, kind in iter_media(root))
    assert got == [
        ("a.jpg", "photo"),
        ("sub/b.mp4", "video"),
        ("sub/deep/c.mp3", "audio"),
        ("sub/deep/d.flac", "audio"),
    ]


def test_audio_metadata_index_and_keyword_search_without_loading_clip(tmp_path):
    root = tmp_path / "library"
    wav = root / "sub" / "会议录音.wav"
    _write_wav(wav, 1.0)
    meta = read_audio_meta(wav)
    assert 0.9 <= meta.duration <= 1.1

    db_path = tmp_path / "index.db"
    db = DB(db_path)
    # A dummy model name would fail if indexing audio tried to load CLIP.
    stats = index_folder(root, db, model_name="dummy-audio-only-model")
    assert stats["audios"] == 1 and stats["photos"] == 0 and stats["videos"] == 0
    row = db.conn.execute("SELECT kind, duration FROM media").fetchone()
    assert row["kind"] == "audio" and 0.9 <= row["duration"] <= 1.1
    db.conn.close()

    lib = Library(DB(db_path), model_name="dummy-audio-only-model")
    q, hits = lib.search("会议录音", top_k=5)
    assert q.kind == "audio"
    assert [h.rec["kind"] for h in hits] == ["audio"]
    assert hits[0].score is None
    q2, all_audio = lib.search("音频", top_k=5)
    assert q2.kind == "audio" and len(all_audio) == 1

    st = MediaEngine(db_path).stats()
    assert st["audios"] == 1 and st["total"] == 1 and st["photos"] == 0

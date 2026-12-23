"""Integration checks for durable jobs, incremental identity and streamed reads."""
import json
import threading
import time
from urllib.request import Request, urlopen

import numpy as np
import pytest

from mediaking import config, indexer, ocr
from mediaking.db import DB
from mediaking.server import create_server
from mediaking.service import MediaService


def wait_for(service, job, state):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        current = service.job_status(job["id"])
        if current["state"] == state:
            return current
        assert current["state"] != "error", current
        time.sleep(0.03)
    pytest.fail(str(current))


def test_pause_restart_resume_skips_committed_files(tmp_path, monkeypatch):
    root = tmp_path / "album"
    root.mkdir()
    for i in range(3):
        (root / f"{i}.wav").touch()
    started, release = threading.Event(), threading.Event()
    calls = []

    def read(path):
        calls.append(path)
        started.set()
        assert release.wait(5)
        return indexer.MediaMeta()

    monkeypatch.setattr(indexer, "read_audio_meta", read)
    monkeypatch.setattr(indexer, "Gazetteer", lambda *_: None)
    db = tmp_path / "test.db"
    service = MediaService(db)
    job = service.start_index(str(root))
    assert started.wait(5)
    assert service.start_index(str(root))["id"] == job["id"]
    service.control_job(job["id"], "pause")
    release.set()
    wait_for(service, job, "paused")
    assert len(calls) == 1
    restored = MediaService(db)
    assert restored.current_job()["state"] == "paused"
    restored.control_job(job["id"], "resume")
    result = wait_for(restored, job, "done")
    assert result["stats"]["totals"]["audios"] == 2
    assert len(set(calls)) == len(calls) == 3


def test_interrupted_worker_recovers_as_paused(tmp_path):
    db = tmp_path / "library.db"
    data = dict(id="past", kind="index", state="running", folders=[str(tmp_path)],
                created_at="then", updated_at="then", progress={"done": 22})
    (tmp_path / "library.db.jobs.json").write_text(json.dumps([data]))
    service = MediaService(db)
    assert service.current_job()["state"] == "paused"
    assert service.current_job()["progress"]["done"] == 22
    assert service.control_job("past", "cancel")["state"] == "cancelled"
    assert not MediaService(db).outstanding_jobs()


def test_http_queue_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "is_available", lambda: True)
    service = MediaService(tmp_path / "library.db")
    entered, release = threading.Event(), threading.Event()

    def run(*args, checkpoint, **kwargs):
        entered.set()
        assert release.wait(8)
        checkpoint()

    monkeypatch.setattr(service.engine, "index", run)
    server = create_server(service=service, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def api(route, body=None):
        req = Request(f"http://127.0.0.1:{server.server_port}/api/" + route,
                      data=json.dumps(body).encode() if body is not None else None,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=4) as response:
            return json.load(response)

    try:
        first = api("index", {"folders": [str(tmp_path)]})["job"]
        assert entered.wait(4)
        second = api("ocr", {})["job"]
        assert second["state"] == "queued"
        snapshot = api("jobs/current")
        assert len(snapshot["jobs"]) == 2
        assert snapshot["memory"]["peak"] >= snapshot["memory"]["rss"] > 0
        for job, state in [(second, "cancelled"), (first, "cancelling")]:
            assert api("jobs/control", {"id": job["id"], "action": "cancel"})["job"]["state"] == state
        release.set()
        wait_for(service, first, "cancelled")
        assert not api("jobs/current")["jobs"]
    finally:
        release.set()
        server.shutdown()
        thread.join()
        server.server_close()


def test_independent_ocr_and_automatic_followup(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "Gazetteer", lambda *_: None)
    monkeypatch.setattr(config, "AUTO_OCR", True)
    monkeypatch.setattr(ocr, "is_available", lambda: True)
    monkeypatch.setattr(ocr, "get_engine", lambda: object())
    monkeypatch.setattr(ocr, "recognize", lambda p: dict(text="文字", line_count=1, mean_score=1))
    root = tmp_path / "empty"
    root.mkdir()
    db = DB(tmp_path / "db")
    with db.conn:
        for i in range(102):
            db.upsert_media(dict(path=str(i), kind="photo", is_screen=1, screen_score=1), [])
    service = MediaService(db.path)
    job = service.start_index(str(root))
    assert wait_for(service, job, "done")["stats"]["totals"]["ocr_processed"] == 0
    auto = service.current_job()
    assert auto["kind"] == "ocr"
    assert wait_for(service, auto, "done")["stats"]["processed"] == 102
    assert ocr.pending_count(db) == 0
    manual = service.start_ocr()
    assert wait_for(service, manual, "done")["stats"]["processed"] == 0
    db.conn.close()


def test_move_retains_id_vectors_and_text_without_inference(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "Gazetteer", lambda *_: None)
    monkeypatch.setattr(indexer, "get_embedder", lambda *_: pytest.fail("unexpected model load"))
    root = tmp_path / "album"
    root.mkdir()
    old = root / "old.jpg"
    old.write_bytes(b"demo")
    db = DB(tmp_path / "db")
    with db.conn:
        mid = db.upsert_media(dict(path=str(old), kind="photo", mtime=old.stat().st_mtime,
                                   size=4, screen_score=0), [(0, np.ones(2))])
        db.conn.execute("INSERT INTO ocr_text(media_id,text) VALUES(?, 'ok')", (mid,))
    indexer.index_folder(root, db)  # populate identity for an older index
    new = old.rename(root / "new.jpg")
    result = indexer.index_folder(root, db)
    assert result["moved"] == 1 and result["removed"] == result["new_or_changed"] == 0
    assert db.existing()[str(new)][0] == mid
    assert db.load_vectors()[2].tolist() == [[1, 1]]
    assert db.conn.execute("SELECT text FROM ocr_text").fetchone()[0] == "ok"
    db.conn.close()


def test_mapped_vectors_and_bounded_screen_backfill(tmp_path):
    db = DB(tmp_path / "db")
    with db.conn:
        for i in range(555):
            db.upsert_media(dict(path=str(i), kind="photo"), [(0, np.array([i, 1]))])
    sizes = []

    class Detector:
        def evaluate(self, vecs):
            sizes.append(len(vecs))
            return np.ones(len(vecs)), np.zeros(len(vecs))

    assert indexer._backfill_screen(db, Detector()) == 555
    assert sizes == [256, 256, 43]
    ids, times, matrix = db.load_vectors(visible_only=True)
    db.conn.close()
    assert isinstance(matrix, np.memmap) and not matrix.flags.writeable
    assert len(ids) == len(times) == len(matrix) == 555
    assert matrix[-1].tolist() == [554, 1]


def test_copy_with_equal_time_and_size_is_not_a_move(tmp_path, monkeypatch):
    import shutil

    root = tmp_path / "album"
    root.mkdir()
    old = root / "original.wav"
    old.write_bytes(b"demo")
    monkeypatch.setattr(indexer, "Gazetteer", lambda *_: None)
    monkeypatch.setattr(indexer, "read_audio_meta", lambda _: indexer.MediaMeta())
    db = DB(tmp_path / "index.db")
    indexer.index_folder(root, db)
    shutil.copy2(old, root / "copy.wav")
    result = indexer.index_folder(root, db)
    assert result["moved"] == 0 and result["audios"] == 1
    assert len(db.existing()) == 2
    db.conn.close()

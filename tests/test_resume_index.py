"""An interrupted index goes on with the files it had found; the folder is listed again only at the end."""
from __future__ import annotations

import os
import shutil
import sys
import time

import numpy as np
import pytest
from PIL import Image

from mediaking import indexer
from mediaking.db import DB
from mediaking.engine import MediaEngine
from mediaking.service import MediaService


class Stop(BaseException):
    pass


class Emb:
    variant = "fp32"

    def images(self, images):
        return np.tile(np.array([[1.0, 0.0]], np.float32), (len(images), 1))

    def texts(self, texts):
        return np.tile(np.array([[0.0, 1.0]], np.float32), (len(texts), 1))


def photo(path, size=(40, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (hash(path.name) % 255, 90, 20)).save(path)


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "get_embedder", lambda name: Emb())
    monkeypatch.setattr(indexer, "ScreenDetector", lambda emb: type("D", (), {
        "evaluate": staticmethod(lambda v: (np.zeros(len(np.atleast_2d(v))), np.zeros(len(np.atleast_2d(v)), bool)))})())
    monkeypatch.setattr(indexer, "Gazetteer", lambda *_: None)
    listed = []
    real = indexer.scan_media
    monkeypatch.setattr(indexer, "scan_media", lambda root, onerror=None: listed.append(root.name) or real(root, onerror))
    root = tmp_path / "A"
    for i in range(10):
        photo(root / f"{i}.jpg")
    return tmp_path, MediaEngine(tmp_path / "index.db"), listed


def names(engine):
    db = DB(engine.db_path)
    try:
        assert db.conn.execute("SELECT count(*) FROM media").fetchone()[0] == db.conn.execute(
            "SELECT count(DISTINCT media_id) FROM vectors").fetchone()[0]
        return sorted(os.path.basename(r[0]) for r in db.conn.execute("SELECT path FROM media"))
    finally:
        db.conn.close()


def left(engine):
    db = DB(engine.db_path)
    try:
        return db.conn.execute("SELECT count(*) FROM index_todo").fetchone()[0], db.get_kv("index_rounds")
    finally:
        db.conn.close()


def run(engine, folders, stop_at=None, **kw):
    """``stop_at(event)`` true: interrupt like pause, quit or power off."""
    events = []
    stopping = []

    def progress(event):
        events.append(event)
        if stop_at and stop_at(event):
            stopping.append(1)

    def checkpoint():
        if stopping:
            raise Stop

    try:
        result = engine.index(folders, progress=progress, checkpoint=checkpoint, batch_size=2, **kw)
    except Stop:
        result = None
    return result, events


def after(n):
    return lambda e: e.get("stage") == "photos" and e["done"] >= n


def test_continues_without_listing_and_checks_for_changes_last(lib):
    tmp, engine, listed = lib
    run(engine, [tmp / "A"], after(4))
    assert listed == ["A"] and len(names(engine)) == 4 and left(engine)[0] == 6

    # While the computer was off: one new, one already indexed changed, one waiting and one indexed deleted.
    done = names(engine)
    waiting = sorted({f"{i}.jpg" for i in range(10)} - set(done))
    photo(tmp / "A" / "new.jpg")
    photo(tmp / "A" / done[0], (80, 60))
    (tmp / "A" / waiting[0]).unlink()
    (tmp / "A" / done[1]).unlink()

    result, events = run(engine, [tmp / "A"])
    stages = [e["stage"] for e in events]
    assert stages[0] == "leftover"
    # The leftovers are finished before the folder is listed.
    assert max(i for i, e in enumerate(events) if e.get("leftover")) < stages.index("scan")
    assert listed == ["A", "A"]
    assert names(engine) == sorted((set(f"{i}.jpg" for i in range(10)) - {waiting[0], done[1]}) | {"new.jpg"})
    assert result["totals"]["photos"] == 5 + 2 and result["totals"]["removed"] == 1 and result["totals"]["skipped"] == 0
    assert left(engine) == (0, "{}")

    listed.clear()
    result, events = run(engine, [tmp / "A"])           # nothing interrupted: listed once, nothing to do
    assert listed == ["A"] and result["totals"]["new_or_changed"] == 0
    assert not any(e.get("recheck") for e in events)


def test_many_interruptions_lose_and_repeat_nothing(lib, monkeypatch):
    tmp, engine, listed = lib
    seen = []
    real = Emb.images
    monkeypatch.setattr(Emb, "images", lambda self, ims: seen.extend(ims) or real(self, ims))
    for _ in range(4):
        run(engine, [tmp / "A"], after(2))
    assert listed == ["A"]
    run(engine, [tmp / "A"])
    assert len(names(engine)) == 10 and len(seen) == 10 and left(engine)[0] == 0


def test_folders_not_reached_come_before_a_new_look_at_finished_ones(lib):
    tmp, engine, listed = lib
    for folder in ("B", "C"):
        for i in range(6):
            photo(tmp / folder / f"{folder}{i}.jpg")
    folders = [tmp / f for f in "ABC"]
    run(engine, folders, lambda e: e.get("folder", "").endswith("B") and e["stage"] == "photos" and e["done"] >= 2)
    assert listed == ["A", "B"]
    listed.clear()
    result, _ = run(engine, folders)
    assert listed[0] == "C" and sorted(listed) == ["A", "B", "C"]
    assert len(names(engine)) == 22 and result["totals"]["photos"] == 10
    assert left(engine) == (0, "{}")


def test_interrupted_listing_starts_over(lib):
    tmp, engine, listed = lib
    result, _ = run(engine, [tmp / "A"], lambda e: e["stage"] == "folder")
    assert result is None and left(engine)[0] == 0
    run(engine, [tmp / "A"])
    assert len(names(engine)) == 10


def test_unplugged_drive_keeps_the_list(lib, monkeypatch):
    tmp, engine, _ = lib
    run(engine, [tmp / "A"], after(4))
    real = indexer.finish_todo

    def unplug(root, db, **kw):
        shutil.move(root, tmp / "away")
        return real(root, db, **kw)

    import mediaking.engine as module
    monkeypatch.setattr(module, "finish_todo", unplug)
    with pytest.raises(NotADirectoryError, match="断开"):
        run(engine, [tmp / "A"])
    assert left(engine)[0] == 6 and len(names(engine)) == 4
    shutil.move(tmp / "away", tmp / "A")
    monkeypatch.setattr(module, "finish_todo", real)
    run(engine, [tmp / "A"])
    assert len(names(engine)) == 10


def test_unreadable_file_does_not_stay_on_the_list(lib):
    tmp, engine, _ = lib
    (tmp / "A" / "bad.jpg").write_bytes(b"no image")
    result, _ = run(engine, [tmp / "A"])
    assert result["totals"]["skipped"] == 1 and left(engine)[0] == 0


def test_unchanged_files_are_not_opened_by_the_scan(lib, monkeypatch):
    tmp, engine, _ = lib
    photo(tmp / "A" / "sub 夹" / "x.jpg")
    run(engine, [tmp / "A"])
    opened = []
    real = os.stat
    monkeypatch.setattr(indexer.os, "stat", lambda p, *a, **k: opened.append(str(p)) or real(p, *a, **k))
    result, _ = run(engine, [tmp / "A"])
    assert result["totals"]["scanned"] == 11 and result["totals"]["new_or_changed"] == 0
    if sys.platform == "win32":
        assert not [p for p in opened if p.endswith(".jpg")]
    # A moved file is still recognised as the same one.
    os.rename(tmp / "A" / "3.jpg", tmp / "A" / "sub 夹" / "3 moved.jpg")
    result, _ = run(engine, [tmp / "A"])
    assert (result["totals"]["moved"], result["totals"]["photos"], result["totals"]["removed"]) == (1, 0, 0)


def test_through_the_service_pause_and_restart(lib):
    tmp, engine, listed = lib
    for i in range(10, 200):
        photo(tmp / "A" / f"{i}.jpg")
    service = MediaService(engine.db_path)
    slow = Emb.images
    Emb.images = lambda self, ims: time.sleep(.1) or slow(self, ims)
    try:
        job = service.start_index([str(tmp / "A")])
        deadline = time.time() + 20
        while service.job_status(job["id"])["progress"].get("stage") != "photos" and time.time() < deadline:
            time.sleep(.01)
        service.control_job(job["id"], "pause")
        while service.job_status(job["id"])["state"] != "paused" and time.time() < deadline:
            time.sleep(.01)
        assert 0 < len(names(engine)) < 200
        again = MediaService(engine.db_path)                # the app was started again
        again.control_job(job["id"], "resume")
        stages = set()
        while again.job_status(job["id"])["state"] != "done" and time.time() < deadline:
            stages.add((again.job_status(job["id"])["progress"].get("stage"), len(listed)))
            time.sleep(.005)
        assert again.job_status(job["id"])["state"] == "done"
        assert ("photos", 1) in stages                      # worked before a second listing
        assert len(names(engine)) == 200 and len(listed) == 2
    finally:
        Emb.images = slow

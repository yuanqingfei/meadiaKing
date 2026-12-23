"""An interrupted index must come back to the folder the user was working on, not to older ones."""
from __future__ import annotations

import time

import pytest

from mediaking.db import DB
from mediaking.service import MediaService


@pytest.fixture
def app(tmp_path, monkeypatch):
    """Service whose index jobs succeed at once, except for folders listed in ``slow``."""
    folders = {n: tmp_path / n for n in "ABCD"}
    for f in folders.values():
        f.mkdir()
    slow: set[str] = set()
    ran: list[list[str]] = []
    services = []

    def start():
        service = MediaService(tmp_path / "index.db")

        def index(paths, checkpoint=lambda: None, **kwargs):
            if service is services[-1]:                      # a "killed" instance no longer counts
                ran.append(list(paths))
            while any(p in slow for p in paths):
                checkpoint()
                time.sleep(0.01)
            db = DB(service.engine.db_path)
            known = service.configured_folders()
            db.set_kv("indexed_folders", __import__("json").dumps(known + [p for p in paths if p not in known]))
            db.conn.close()
            return {"totals": {}}

        monkeypatch.setattr(service.engine, "index", index)
        services.append(service)
        return service

    yield start, {k: str(v.resolve()) for k, v in folders.items()}, slow, ran
    slow.clear()
    for s in services:
        s.close()


def _until(check):
    deadline = time.time() + 5
    while not check():
        assert time.time() < deadline
        time.sleep(0.01)


def _crash(service, f):
    """Leave the queue file as a killed process would: the job is still marked running."""
    _until(lambda: service.current_job()["state"] == "running")
    saved = service._queue_file.read_text(encoding="utf-8")
    service._save = lambda: None
    return saved


def test_folder_box_returns_to_the_interrupted_folder(app):
    start, f, slow, ran = app
    s = start()
    for name in "AB":
        s.start_index(f[name])
        _until(lambda: not s.outstanding_jobs())
    slow.add(f["C"])
    s.start_index(f["C"])
    saved = _crash(s, f)
    s._queue_file.write_text(saved, encoding="utf-8")
    again = start()
    assert again.stats()["last_folders"] == [f["C"]]
    assert again.current_job()["folders"] == [f["C"]]
    # Pausing or cancelling must not forget it either.
    again.control_job(again.current_job()["id"], "cancel")
    assert again.stats()["last_folders"] == [f["C"]]
    assert f["C"] not in again.configured_folders()          # cancelled: automatic checks leave it alone


def test_newest_unfinished_task_is_shown_and_nothing_older_starts_by_itself(app):
    start, f, slow, ran = app
    s = start()
    slow.update(f.values())
    for name in "AB":                                         # two older interrupted tasks
        job = s.start_index(f[name])
        _until(lambda: s.job_status(job["id"])["state"] == "running")
        s.control_job(job["id"], "pause")
        _until(lambda: s.job_status(job["id"])["state"] == "paused")
    s.start_index(f["C"])
    s.start_index(f["D"])                                     # waits behind C
    saved = _crash(s, f)
    s._queue_file.write_text(saved, encoding="utf-8")
    ran.clear()
    again = start()
    time.sleep(0.1)
    assert ran == []                                          # used to start D and leave C behind
    assert again.current_job()["folders"] == [f["C"]]
    assert [j["folders"][0] for j in again.outstanding_jobs()][0] == f["C"]
    slow.clear()
    again.control_job(again.current_job()["id"], "resume")
    _until(lambda: [f["D"]] in ran)
    assert ran == [[f["C"]], [f["D"]]]                        # C first, then what was waiting; not A and B


def test_new_task_replaces_paused_tasks_it_already_covers(app):
    start, f, slow, ran = app
    s = start()
    slow.add(f["A"])
    job = s.start_index(f["A"])
    _until(lambda: s.job_status(job["id"])["state"] == "running")
    s.control_job(job["id"], "pause")
    _until(lambda: s.job_status(job["id"])["state"] == "paused")
    slow.clear()
    s.start_index([f["A"], f["B"]])
    _until(lambda: not s.outstanding_jobs())
    assert ran[-1] == [f["A"], f["B"]]
    assert s.job_status(job["id"])["state"] == "cancelled"

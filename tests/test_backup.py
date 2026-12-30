"""The index goes into one file and comes back, also when the photos have moved meanwhile."""
from __future__ import annotations

import json
import os
import shutil
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from mediaking import backup as B
from mediaking.db import DB
from mediaking.indexer import index_folder
from mediaking.server import create_server
from mediaking.service import Job, MediaService, ServiceError


def _index(path, files, people=("小明",)):
    db = DB(path)
    ids = []
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
        st = f.stat()
        ids.append(db.upsert_media(dict(path=str(f), kind="photo", mtime=st.st_mtime, size=st.st_size, file_key="9:9", screen_score=0.0,
                                        taken_at="2024-01-01T00:00:00"), [(0.0, np.ones(4, np.float32) / 2)]))
    with db.conn:
        for name in people:
            pid = db.conn.execute("INSERT INTO persons(name) VALUES(?)", (name,)).lastrowid
            db.conn.execute("INSERT INTO faces(media_id,x,y,w,h,score,vec,person_id) VALUES(?,0,0,1,1,1,?,?)",
                            (ids[0], np.zeros(128, np.float32).tobytes(), pid))
    db.set_kv("model", "m")
    return db


@pytest.fixture
def lib(tmp_path):
    root = tmp_path / "D" / "照片"
    db = _index(tmp_path / "old" / "index.db", [root / "2019" / "a.jpg", root / "b.jpg", tmp_path / "phone" / "c.jpg"])
    db.set_kv("indexed_folders", json.dumps([str(root), str(root / "2019")]))
    db.set_kv("last_folders", json.dumps([str(root)]))
    db.set_kv("index_rounds", "{}")
    db.set_kv("auto_index_minutes", "15")
    db.save_todo(str(root), [(root / "new.jpg", "photo")])
    db.conn.close()
    picks = []
    service = MediaService(tmp_path / "old" / "index.db", auto_index_minutes=0)
    yield tmp_path, root, service, B.Backup(service, lambda t: picks.pop(0), lambda t: picks.pop(0)), picks
    service.close()


def _new_computer(tmp_path, picks):
    service = MediaService(tmp_path / "new" / "index.db")
    return service, B.Backup(service, lambda t: picks.pop(0), lambda t: picks.pop(0))


def test_backup_restores_on_another_computer_with_moved_folders(lib):
    tmp_path, root, old, backup, picks = lib
    (tmp_path / "usb").mkdir()
    picks.append(str(tmp_path / "usb"))
    saved = backup.save()
    assert saved["saved"] and [p.name for p in (tmp_path / "usb").iterdir()] == [os.path.basename(saved["path"])]

    shutil.move(tmp_path / "D", tmp_path / "E")
    service, restore = _new_computer(tmp_path, picks)
    picks.append(saved["path"])
    info = restore.open()
    assert (info["photos"], info["people"], info["replaces"]) == (3, 1, 0)
    # The folder inside another one is not asked about again, and loose files have a folder too.
    assert [(f["path"], f["count"], f["found"]) for f in info["folders"]] == [
        (str(root), 2, 0), (str(tmp_path / "phone"), 1, 1)]

    picks.append(str(tmp_path / "usb"))
    with pytest.raises(ServiceError) as err:
        restore.locate(0)
    assert err.value.code == "not_here"
    picks.append(str(tmp_path / "E"))               # the folder around it: understood as well
    new_root = tmp_path / "E" / "照片"
    assert restore.locate(0)["folders"][0]["now"] == str(new_root)
    assert restore.restore() == {"total": 3, "kept": None}

    db = DB(tmp_path / "new" / "index.db")
    try:
        paths = [r[0] for r in db.conn.execute("SELECT path FROM media ORDER BY id")]
        assert paths == [str(new_root / "2019" / "a.jpg"), str(new_root / "b.jpg"), str(tmp_path / "phone" / "c.jpg")]
        assert json.loads(db.get_kv("indexed_folders")) == [str(new_root), str(new_root / "2019")]
        assert db.todo(str(new_root)) == [(new_root / "new.jpg", "photo")]
        assert db.get_kv("index_rounds") is None
        ids = [r[0] for r in db.conn.execute("SELECT id FROM media ORDER BY id")]
        # Nothing has to be read again, so names and corrections stay.
        stats = index_folder(new_root, db, model_name="m")
        assert stats["new_or_changed"] == stats["removed"] == stats["moved"] == 0 and stats["scanned"] == 2
        assert [r[0] for r in db.conn.execute("SELECT id FROM media ORDER BY id")] == ids
    finally:
        db.conn.close()
    assert service.engine.people.overview()["people"][0]["name"] == "小明"
    assert not list((tmp_path / "new").glob("*.restore*"))
    service.close()


def test_restore_keeps_the_replaced_index_and_ends_its_tasks(lib):
    tmp_path, root, service, backup, picks = lib
    (tmp_path / "usb").mkdir()
    picks.append(str(tmp_path / "usb"))
    path = backup.save()["path"]
    db = DB(service.engine.db_path)
    db.delete_paths([str(root / "b.jpg")])
    db.commit()
    db.conn.close()
    assert service.engine.library().media and len(service.engine.library().media) == 2
    service._jobs["p"] = Job("p", "paused", [str(root)], "", "")
    picks.append(path)
    assert backup.open()["replaces"] == 2
    result = backup.restore()
    assert result["kept"].endswith("index.before-restore.db")
    kept = DB(result["kept"])
    assert kept.conn.execute("SELECT COUNT(*) FROM media").fetchone()[0] == 2
    kept.conn.close()
    assert len(service.engine.library().media) == 3
    assert service._jobs["p"].state == "cancelled"
    with pytest.raises(ServiceError):
        backup.restore()


def test_nothing_happens_during_indexing_or_with_a_wrong_file(lib):
    tmp_path, _, service, backup, picks = lib
    before = service.engine.db_path.read_bytes()
    wrong = tmp_path / "photo.db"
    wrong.write_bytes(b"not a database" * 100)
    picks.append(str(wrong))
    with pytest.raises(ServiceError) as err:
        backup.open()
    assert err.value.code == "not_a_backup"
    service._active_job_id = "running"
    with pytest.raises(ServiceError) as err:
        backup.save()
    assert err.value.code == "job_in_progress"
    service._active_job_id = None
    with service.exclusive():
        service._jobs["q"] = Job("q", "queued", [], "", "", kind="faces")
        service._dispatch()
        assert service._active_job_id is None
        service._jobs.pop("q")
    assert service.engine.db_path.read_bytes() == before
    assert not list(tmp_path.glob("old/*.restore*"))


def test_two_folders_cannot_become_one_and_may_swap(tmp_path):
    db = _index(tmp_path / "i.db", [tmp_path / "a" / "1.jpg", tmp_path / "b" / "1.jpg"], ())
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    with pytest.raises(ServiceError):
        B.remap(db, {a: b})
    B.remap(db, {a: b, b: a})
    assert [r[0] for r in db.conn.execute("SELECT path FROM media ORDER BY id")] == [
        str(tmp_path / "b" / "1.jpg"), str(tmp_path / "a" / "1.jpg")]
    db.conn.close()


@pytest.mark.parametrize("path,root,inside", [
    (r"D:\照片\a.jpg", "D:\\照片", True), (r"D:\照片2\a.jpg", "D:\\照片", False), (r"d:\照片\A.jpg", "D:\\照片", True),
    (r"D:\a.jpg", "D:\\", True), (r"\\nas\p\a.jpg", r"\\nas\p", True), ("/p/a.jpg", "/p", True), ("/P/a.jpg", "/p", False)])
def test_folder_membership(path, root, inside):
    assert B.is_under(path, root) is inside


def test_windows_paths_move_between_drives(tmp_path):
    assert B.moved_path(r"D:\照片\2019\a.jpg", "D:\\照片", str(tmp_path)) == str(tmp_path / "2019" / "a.jpg")
    assert B.moved_path(r"D:\a.jpg", "D:\\", str(tmp_path)) == str(tmp_path / "a.jpg")


def test_http_flow_and_phones_are_refused(lib, monkeypatch):
    tmp_path, _, service, _, picks = lib
    (tmp_path / "usb").mkdir()
    server = create_server(service=service, port=0)
    server.backup._pick_folder = server.backup._pick_file = lambda title: picks.pop(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(action, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/api/backup/{action}",
                                     json.dumps(body or {}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read()), resp.headers
    try:
        picks.append(None)
        assert call("save")[0] == {"saved": False}
        picks.append(str(tmp_path / "usb"))
        picks.append(call("save")[0]["path"])
        assert call("open")[0]["photos"] == 3
        assert call("restore")[1]["Clear-Site-Data"] == '"cache"'
        handler = server.RequestHandlerClass
        monkeypatch.setattr(handler, "_is_loopback_client", lambda self: False)
        with pytest.raises(urllib.error.HTTPError) as err:
            call("open")
        assert err.value.code in (401, 403)
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(os.name != "nt", reason="Windows dialog")
def test_windows_dialog_script_is_valid():
    import subprocess

    from mediaking.fs_browser import _WINDOWS_PICKER
    check = ("Add-Type -AssemblyName System.Windows.Forms; $e = $null; "
             "[void][Management.Automation.Language.Parser]::ParseInput($env:SCRIPT, [ref]$null, [ref]$e); "
             "$d = New-Object System.Windows.Forms.OpenFileDialog; $d.Filter = 'MediaKing (*.db)|*.db|*.*|*.*'; "
             "[Console]::Out.Write($e.Count)")
    done = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-Command", check],
                          env={**os.environ, "SCRIPT": _WINDOWS_PICKER}, capture_output=True, text=True, timeout=120)
    assert done.stdout == "0" and not done.stderr, done

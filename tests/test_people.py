"""People recognition: grouping rules, user corrections, search, jobs and HTTP API (no model needed)."""
from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mediaking import faces as F
from mediaking.db import DB, copy_index
from mediaking.people import PeopleError, PeopleStore, group_faces, pending_count
from mediaking.query import parse_query
from mediaking.server import create_server
from mediaking.service import MediaService


def _person_vec(who: int, seed: int, noise: float = 0.35) -> np.ndarray:
    base = np.zeros(128, np.float32)
    base[who] = 1.0
    n = np.random.default_rng(seed).normal(size=128)
    v = base + noise * n / np.linalg.norm(n)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _media(db: DB, path: Path, kind: str = "photo", taken: str = "2024-05-01T10:00:00", **extra) -> int:
    return db.upsert_media(dict(path=str(path), kind=kind, mtime=1.0, size=1, taken_at=taken,
                                time_source="exif", **extra), [(0.0, np.array([1, 0], np.float32))])


def _face(db: DB, media_id: int, vec: np.ndarray, t: float = 0.0) -> int:
    return db.conn.execute("INSERT INTO faces(media_id,t,x,y,w,h,score,vec) VALUES(?,?,.2,.2,.3,.3,.9,?)",
                           (media_id, t, vec.tobytes())).lastrowid


@pytest.fixture
def album(tmp_path):
    """Persons 0 and 1 together in 6 photos, plus one stranger in one photo."""
    path = tmp_path / "index.db"
    db = DB(path)
    faces = {0: [], 1: []}
    for i in range(6):
        mid = _media(db, tmp_path / f"{i}.jpg", taken=f"2024-05-0{i + 1}T10:00:00")
        for who in (0, 1):
            faces[who].append(_face(db, mid, _person_vec(who, 10 * i + who)))
    faces["stranger"] = _face(db, _media(db, tmp_path / "x.jpg"), _person_vec(9, 99))
    db.commit()
    group_faces(db)
    db.conn.close()
    return path, faces


def _owner(path: Path, face_id: int):
    db = DB(path)
    try:
        return db.conn.execute("SELECT person_id FROM faces WHERE id=?", (face_id,)).fetchone()[0]
    finally:
        db.conn.close()


def test_groups_separate_people_and_leaves_one_off_strangers_out(album):
    path, faces = album
    a, b = {_owner(path, f) for f in faces[0]}, {_owner(path, f) for f in faces[1]}
    assert len(a) == len(b) == 1 and a != b and None not in a | b
    assert _owner(path, faces["stranger"]) is None
    assert [p["count"] for p in PeopleStore(path).overview()["people"]] == [6, 6]


def test_new_faces_join_known_person_and_one_photo_never_has_them_twice(album, tmp_path):
    path, faces = album
    pid = _owner(path, faces[0][0])
    db = DB(path)
    mid = _media(db, tmp_path / "new.jpg")
    first, twin = _face(db, mid, _person_vec(0, 500, 0.1)), _face(db, mid, _person_vec(0, 501, 0.6))
    db.commit()
    group_faces(db)
    db.conn.close()
    assert _owner(path, first) == pid
    assert _owner(path, twin) is None


def test_naming_merging_and_corrections_survive_regrouping(album):
    path, faces = album
    store = PeopleStore(path)
    a, b = _owner(path, faces[0][0]), _owner(path, faces[1][0])
    assert store.update(a, name="  小 明 ")["name"] == "小 明"
    with pytest.raises(PeopleError) as err:
        store.update(b, name="小 明")
    assert err.value.code == "name_exists" and err.value.status == 409

    moved = store.assign([faces[0][0]], name="小红")["person_id"]
    ignored = faces[0][1]
    store.assign([ignored], ignore=True)
    db = DB(path)
    group_faces(db)
    db.conn.close()
    assert _owner(path, faces[0][0]) == moved
    assert _owner(path, ignored) is None

    store.merge(b, "小 明")
    assert _owner(path, faces[1][3]) == a
    with pytest.raises(PeopleError):
        store.media_of(b)
    with pytest.raises(PeopleError):
        store.merge(a, a)


def test_clear_removes_every_biometric_record_but_keeps_media(album):
    path, faces = album
    store = PeopleStore(path)
    store.enable()
    store.update(_owner(path, faces[0][0]), name="小明")
    store.clear()
    db = DB(path)
    try:
        for table in ("faces", "persons", "face_scan"):
            assert db.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM media").fetchone()[0] == 7
    finally:
        db.conn.close()
    assert not store.is_enabled()


def test_backup_keeps_people_and_reindexed_photo_drops_old_faces(album, tmp_path):
    path, faces = album
    PeopleStore(path).update(_owner(path, faces[0][0]), name="小明")
    copy_index(path, tmp_path / "copy.db")
    assert "小明" in [p["name"] for p in PeopleStore(tmp_path / "copy.db").overview()["people"]]
    db = DB(path)
    before = db.conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    _media(db, tmp_path / "0.jpg")
    assert db.conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0] == before - 2
    db.conn.close()


@pytest.mark.parametrize("text,names,semantic", [
    ("妈妈在海边", ["妈妈"], "海边"),
    ("我和妈妈", ["妈妈"], ""),
    ("妈妈和小夏天一起吃火锅", ["小夏天", "妈妈"], "吃火锅"),
    ("小夏天的照片", ["小夏天"], ""),
    ("妈妈在和平饭店", ["妈妈"], "和平饭店"),
    ("Tom and 妈妈 at the beach", ["Tom", "妈妈"], "beach"),
    ("tomato", [], "tomato"),
])
def test_query_reads_names_before_seasons_and_drops_connectors(text, names, semantic):
    q = parse_query(text, people={"妈妈": {1: 0.0}, "小夏天": {1: 0.0}, "Tom": {1: 0.0}})
    assert [n for n, _ in q.people] == names
    assert q.semantic == semantic
    assert q.months is None


class _FakeEngine:
    """One face per image; identity comes from the image's dominant colour channel."""

    def analyse(self, im):
        r, g, b = np.asarray(im, np.float32).mean(axis=(0, 1))
        if max(r, g, b) < 40:
            return []
        who = int(np.argmax([r, g, b]))
        f = F.Face((im.width * .25, im.height * .25, im.width * .5, im.height * .5), np.zeros((5, 2)), 0.95)
        f.vec = _person_vec(who, int(r + g + b), 0.1)
        return [f]


def _dummy_search(monkeypatch):
    import mediaking.search as search

    class Gaz:
        def __init__(self, *a, **k):
            pass

        def find_in_text(self, text):
            return []

    class Emb:
        def text(self, prompts):
            return np.array([1.0, 0.0], np.float32)

    monkeypatch.setattr(search, "Gazetteer", Gaz)
    monkeypatch.setattr(search, "get_embedder", lambda name: Emb())


def _wait(service: MediaService):
    deadline = time.time() + 20
    while service.outstanding_jobs():
        assert time.time() < deadline
        time.sleep(0.02)


def test_scan_job_http_flow(tmp_path, monkeypatch):
    _dummy_search(monkeypatch)
    db = DB(tmp_path / "index.db")
    for i in range(4):
        for name, colour in (("red", (200 + i, 0, 0)), ("blue", (0, 0, 200 + i))):
            p = tmp_path / f"{name}{i}.png"
            Image.new("RGB", (400, 300), colour).save(p)
            _media(db, p)
    _media(db, tmp_path / "unplugged.jpg")
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"nope")
    _media(db, broken)
    _media(db, tmp_path / "screenshot.png", is_screen=1)
    db.commit()
    db.conn.close()

    srv = create_server(db_path=tmp_path / "index.db", port=0)
    srv.service.engine.people._engine = _FakeEngine()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def req(path, body=None):
        r = urllib.request.Request(base + path, json.dumps(body).encode() if body is not None else None,
                                   {"Content-Type": "application/json"} if body is not None else {})
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                raw = resp.read()
                return resp.status, raw if resp.headers["Content-Type"] == "image/jpeg" else json.loads(raw)
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        assert req("/api/people")[1]["enabled"] is False
        assert srv.service.engine.people.wants_scan() is False      # opt-in only
        status, data = req("/api/people/scan", {})
        assert status == 202 and data["job"]["kind"] == "faces"
        _wait(srv.service)
        job = req("/api/jobs/current")[1]["job"]
        assert job["state"] == "done", job
        assert job["stats"] == {"processed": 9, "faces": 8, "failed": 1, "missing": 1, "people": 2}

        people = req("/api/people")[1]
        assert [p["count"] for p in people["people"]] == [4, 4]
        assert people["pending"] == 1                               # the unplugged file is retried later
        pid, cover = people["people"][0]["id"], people["people"][0]["cover"]
        status, jpeg = req(f"/api/face-thumb/{cover}")
        assert status == 200 and Image.open(io.BytesIO(jpeg)).size == (160, 160)

        assert req("/api/people/update", {"id": pid, "name": "小明"})[0] == 200
        found = req("/api/search", {"query": "小明的照片"})[1]
        assert found["total_matched"] == 4 and "人物: 小明" in found["explain"]
        page = req(f"/api/people/{pid}?limit=3")[1]
        assert (len(page["hits"]), page["total"], page["next_offset"]) == (3, 4, 3)
        hit = page["hits"][0]
        assert req(f"/api/media-faces/{hit['id']}")[1]["faces"][0]["name"] == "小明"
        assert req("/api/faces/assign", {"face_ids": [hit["face_id"]], "name": "小红"})[0] == 200
        assert req("/api/search", {"query": "小明"})[1]["total_matched"] == 3
        assert req("/api/faces/assign", {"face_ids": ["1"]})[0] == 400
        assert req("/api/people/update", {"id": 999, "name": "x"})[0] == 404
        assert req("/api/people/clear", {})[0] == 200
        assert req("/api/people")[1]["people"] == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_scan_can_be_paused_and_resumes_where_it_stopped(tmp_path):
    db = DB(tmp_path / "index.db")
    for i in range(6):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (100, 100), (200 + i, 0, 0)).save(p)
        _media(db, p)
    db.commit()
    store = PeopleStore(tmp_path / "index.db")
    store._engine = _FakeEngine()
    seen = []

    class Stop(Exception):
        pass

    def checkpoint():
        if len(seen) == 5:
            raise Stop

    with pytest.raises(Stop):
        store.scan(progress=seen.append, checkpoint=checkpoint)
    assert pending_count(db) == 2
    assert [p["count"] for p in store.overview()["people"]] == [4]   # grouped so far
    assert store.scan()["processed"] == 2
    assert [p["count"] for p in store.overview()["people"]] == [6]
    db.conn.close()


def test_model_download_rejects_wrong_checksum(tmp_path, monkeypatch):
    source = tmp_path / "evil.onnx"
    source.write_bytes(b"tampered")
    monkeypatch.setattr(F, "MODELS", {"m.onnx": (source.as_uri(), "0" * 64)})
    with pytest.raises(RuntimeError, match="校验失败"):
        F.download_models(tmp_path / "dest")
    assert list((tmp_path / "dest").iterdir()) == []


def test_alignment_maps_landmarks_to_template():
    angle = np.deg2rad(25)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = F._TEMPLATE @ rot.T * 2.5 + [300, 200]
    m = F._similarity(points, F._TEMPLATE)
    assert np.allclose(points @ m[:2, :2].T + m[:2, 2], F._TEMPLATE, atol=1e-6)


def test_background_start_detects_running_instance_without_opening_ui(tmp_path):
    from mediaking.tray import SingleInstanceFile

    srv = create_server(db_path=tmp_path / "index.db", port=0)
    opened = threading.Event()
    srv.on_open_ui = opened.set
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        SingleInstanceFile(tmp_path).write(srv.server_address[1])
        assert SingleInstanceFile.try_wake_existing(tmp_path, open_ui=False)
        assert not opened.wait(0.3)
        assert SingleInstanceFile.try_wake_existing(tmp_path)
        assert opened.wait(3)
    finally:
        srv.shutdown()
        srv.server_close()


def _state(path: Path):
    db = DB(path)
    try:
        return ([tuple(r) for r in db.conn.execute("SELECT id,name,hidden FROM persons ORDER BY id")],
                [tuple(r) for r in db.conn.execute("SELECT id,person_id,manual FROM faces ORDER BY id")])
    finally:
        db.conn.close()


def test_every_correction_can_be_undone_in_order(album):
    path, faces = album
    store = PeopleStore(path)
    a, b = _owner(path, faces[0][0]), _owner(path, faces[1][0])
    states, steps = [_state(path)], []

    def do(result):
        steps.append(result["undo"]["id"])
        states.append(_state(path))
        return result

    do(store.update(a, name="小明"))
    do(store.hide([a, b]))
    do(store.assign([faces[0][0]], name="小红"))
    do(store.assign([faces[0][1]], ignore=True))
    merged = do(store.merge([b], a))
    assert merged["name"] == "小明" and merged["undo"]["label"] == "把 1 组合并到「小明」"
    do(store.assign([f for f in faces[1][:2]]))
    assert store.update(a, name="小明")["undo"] is None         # nothing changed
    with pytest.raises(PeopleError) as err:
        store.undo(steps[0])
    assert err.value.status == 409
    while steps:
        assert _state(path) == states.pop()
        assert store.overview()["undo"]["id"] == steps[-1]
        store.undo(steps.pop())
    assert _state(path) == states.pop() and store.overview()["undo"] is None


def test_undo_survives_reused_numbers_and_keeps_later_faces(album):
    path, faces = album
    store = PeopleStore(path)
    a, b = sorted((_owner(path, faces[0][0]), _owner(path, faces[1][0])))
    ours = faces[0] if _owner(path, faces[0][0]) == b else faces[1]
    first = store.update(b, name="小明")["undo"]["id"]
    step = store.merge(b, a)["undo"]["id"]
    db = DB(path)
    with db.conn:           # recognition creates somebody new, who gets the freed number
        fresh = db.conn.execute("INSERT INTO persons(name,created_at) VALUES('新来的','2030-01-01')").lastrowid
        late = _face(db, db.conn.execute("SELECT MIN(id) FROM media").fetchone()[0], _person_vec(5, 1), t=9.0)
        db.conn.execute("UPDATE faces SET person_id=? WHERE id=?", (a, late))
    db.conn.close()
    assert fresh == b
    store.undo(step)
    back = _owner(path, ours[0])
    assert back not in (a, b) and _owner(path, late) == a
    names = {p["id"]: p["name"] for p in store.overview()["people"]}
    assert names[back] == "小明" and names[b] == "新来的"
    store.undo(first)
    names = {p["id"]: p["name"] for p in store.overview()["people"]}
    assert names[back] is None and names[b] == "新来的"


def test_merge_warns_about_people_seen_together_and_history_is_private(album):
    path, faces = album
    store = PeopleStore(path)
    result = store.merge(_owner(path, faces[1][0]), _owner(path, faces[0][0]))
    db = DB(path)
    shared = db.conn.execute("SELECT COUNT(*) FROM (SELECT 1 FROM faces WHERE person_id=? "
                             "GROUP BY media_id,t HAVING COUNT(*)>1)", (result["id"],)).fetchone()[0]
    db.conn.close()
    assert result["together"] == shared > 0
    store.clear()
    db = DB(path)
    assert db.conn.execute("SELECT COUNT(*) FROM people_undo").fetchone()[0] == 0
    db.conn.close()
    with pytest.raises(PeopleError):
        store.undo(result["undo"]["id"])


def test_recycle_bin_puts_faces_back_where_they_came_from(album):
    path, faces = album
    store = PeopleStore(path)
    a, b = _owner(path, faces[0][0]), _owner(path, faces[1][0])
    store.update(a, name="小明")
    one, two, other = faces[0][0], faces[0][1], faces[1][0]
    store.assign([one, two, other], ignore=True)
    db = DB(path)
    group_faces(db)                                 # they stay in the bin
    db.conn.close()
    bin_ = store.removed()
    assert store.overview()["removed"] == 3 and {h["face_id"] for h in bin_["hits"]} == {one, two, other}
    assert {h["face_id"]: h["from"] for h in bin_["hits"]} == {one: "小明", two: "小明", other: "未命名"}
    page = store.removed(limit=2)
    assert len(page["hits"]) == 2 and page["next_offset"] == 2 and store.removed(offset=2)["next_offset"] is None

    before = _state(path)
    result = store.put_back([one, other])
    assert sorted(result["restored"]) == sorted([one, other]) and result["left"] == 0
    assert (_owner(path, one), _owner(path, other)) == (a, b) and store.overview()["removed"] == 1
    store.undo(result["undo"]["id"])
    assert _state(path) == before
    assert {h["face_id"]: h["from"] for h in store.removed()["hits"]}[other] == "未命名"

    # A merged group takes its removed faces along; undoing the merge gives them back.
    merge = store.merge(b, a)
    assert {h["from"] for h in store.removed()["hits"]} == {"小明"}
    store.undo(merge["undo"]["id"])
    store.put_back([other])
    assert _owner(path, other) == b


def test_faces_of_a_vanished_group_need_a_name(album):
    path, faces = album
    store = PeopleStore(path)
    everybody = list(faces[0])
    store.assign(everybody, ignore=True)            # the whole unnamed group is gone
    assert all(h["from"] is None for h in store.removed()["hits"])
    with pytest.raises(PeopleError) as err:
        store.put_back(everybody)
    assert err.value.code == "group_gone"
    store.assign(everybody, name="小明")
    assert store.overview()["removed"] == 0

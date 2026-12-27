"""The viewer shows where a file is kept and opens that folder, on this computer only."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from mediaking import exports
from mediaking.db import DB
from mediaking.server import MediaKingRequestHandler, create_server
from mediaking.service import MediaService


@pytest.fixture
def api(tmp_path, monkeypatch):
    folder = tmp_path / "2019 相册"
    folder.mkdir()
    (folder / "小明.jpg").write_bytes(b"x")
    db = DB(tmp_path / "index.db")
    ids = [db.upsert_media(dict(path=str(p), kind="photo", mtime=1, size=1, taken_at="2024-01-01T00:00:00"), [])
           for p in (folder / "小明.jpg", folder / "gone.jpg", tmp_path / "unplugged" / "b.jpg")]
    db.commit()
    db.conn.close()
    opened = []
    monkeypatch.setattr(exports.subprocess, "Popen", opened.append)
    server = create_server(service=MediaService(tmp_path / "index.db"), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(route, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{route}",
                                     None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json"} if body is not None else {})
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())
    yield folder, ids, opened, call
    server.shutdown()
    server.server_close()


def test_folder_is_shown_and_opened(api):
    folder, ids, opened, call = api
    assert call(f"/api/location/{ids[0]}") == {"folder": str(folder), "path": str(folder / "小明.jpg")}
    assert call("/api/location/open", {"id": ids[0]}) == {"ok": True, "found": True}
    assert call("/api/location/open", {"id": ids[1]}) == {"ok": True, "found": False}
    assert len(opened) == 2 and str(folder) in str(opened[0])


def test_missing_folder_unknown_id_and_other_paths(api):
    _, ids, opened, call = api
    for body, code in (({"id": ids[2]}, 404), ({"id": 9999}, 404), ({"id": "../x"}, 404), ({"path": "C:\\"}, 404)):
        with pytest.raises(urllib.error.HTTPError) as err:
            call("/api/location/open", body)
        assert err.value.code == code
    assert not opened


def test_a_phone_cannot_open_folders_on_the_computer(api, monkeypatch):
    _, ids, opened, call = api
    monkeypatch.setattr(MediaKingRequestHandler, "_is_loopback_client", lambda self: False)
    with pytest.raises(urllib.error.HTTPError) as err:
        call("/api/location/open", {"id": ids[0]})
    assert err.value.code in (401, 403) and not opened

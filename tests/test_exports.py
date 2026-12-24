"""Exports go where the user chose, and "open folder" opens that folder, not the default downloads."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from mediaking import exports
from mediaking.app_window import DesktopWindowController
from mediaking.db import DB
from mediaking.exports import Exporter
from mediaking.server import create_server
from mediaking.service import MediaService, ServiceError


@pytest.fixture
def service(tmp_path):
    db = DB(tmp_path / "index.db")
    db.upsert_media(dict(path="/p/a.jpg", kind="photo", mtime=1, size=1, taken_at="2024-01-01T00:00:00",
                         lat=1.0, lon=2.0, city="X", place_source="city", alt_read=1), [])
    db.commit()
    db.conn.close()
    return MediaService(tmp_path / "index.db")


def test_saves_and_opens_the_chosen_folder_and_starts_there_next_time(service, tmp_path, monkeypatch):
    chosen = tmp_path / "别的 位置"
    chosen.mkdir()
    asked, opened = [], []

    def choose(folder, name, file_type):
        asked.append((folder, name))
        return str(chosen / name)

    monkeypatch.setattr(exports.subprocess, "Popen", opened.append)
    exporter = Exporter(service, choose)
    with pytest.raises(ServiceError):
        exporter.reveal()                                   # nothing saved yet
    result = exporter.save("places")
    assert result["folder"] == str(chosen) and (chosen / result["name"]).read_bytes()[:2] == b"PK"
    exporter.reveal()
    assert str(chosen) in str(opened[0])
    exporter.save("diagnostics")
    assert asked[1][0] == str(chosen) and asked[1][1].endswith(".txt")
    assert len(list(chosen.iterdir())) == 2                 # no temporary files left


def test_cancel_missing_extension_and_locked_file(service, tmp_path, monkeypatch):
    answers = iter([None, str(tmp_path / "表格"), str(tmp_path / "表格"), str(tmp_path / "open.xlsx")])
    exporter = Exporter(service, lambda *a: next(answers))
    assert exporter.save("places") == {"saved": False}
    assert exporter.save("places")["name"] == "表格.xlsx"
    with pytest.raises(ServiceError, match="已经存在"):
        exporter.save("places")

    def locked(*args):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(exports.os, "replace", locked)
    with pytest.raises(ServiceError, match="Excel"):
        exporter.save("places")
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob(".*.tmp"))
    with pytest.raises(ServiceError):
        exporter.save("../x")


def test_http_and_no_window(service):
    server = create_server(service=service, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(route, body):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{route}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())
    try:
        for exporter in (None, Exporter(service, DesktopWindowController("http://x").choose_save_path)):
            server.exporter = exporter
            with pytest.raises(urllib.error.HTTPError) as err:
                call("/api/export/save", {"what": "places"})
            assert json.loads(err.value.read())["error"]["code"] == "no_window"
        server.exporter = Exporter(service, lambda *a: None)
        assert call("/api/export/save", {"what": "places"}) == {"saved": False}
    finally:
        server.shutdown()
        server.server_close()

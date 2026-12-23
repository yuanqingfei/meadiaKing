"""Tests for the novice-friendly folder picker API (roots, dir listing, native picker guards)."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest.mock import patch

from mediaking import fs_browser
from mediaking.server import create_server


def _req(base: str, method: str, path: str, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_list_directory_and_roots(tmp_path: Path):
    root = tmp_path / "照片合集"
    (root / "2024杭州").mkdir(parents=True)
    (root / "旅行视频").mkdir()
    (root / ".hidden_dir").mkdir()
    (root / "a.jpg").write_bytes(b"jpg")
    (root / "b.mp4").write_bytes(b"mp4")
    (root / "notes.txt").write_text("hi", encoding="utf-8")

    info = fs_browser.list_directory(str(root))
    assert Path(info["current"]) == root.resolve()
    assert Path(info["parent"]) == tmp_path.resolve()
    assert [d["name"] for d in info["dirs"]] == ["2024杭州", "旅行视频"]
    assert info["direct_media_count"] == 2

    roots = fs_browser.list_roots()
    assert isinstance(roots, list) and len(roots) >= 1
    assert all("label" in r and "path" in r for r in roots)


def test_folder_picker_http_routes_and_auth(tmp_path: Path):
    import threading

    photos = tmp_path / "相册"
    (photos / "子目录").mkdir(parents=True)
    (photos / "sample.png").write_bytes(b"png")

    srv = create_server(db_path=tmp_path / "index.db", port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        code, roots_data = _req(base, "GET", "/api/fs/roots")
        assert code == 200
        assert isinstance(roots_data["roots"], list)

        qs = urllib.parse.urlencode({"path": str(photos)})
        code, listed = _req(base, "GET", f"/api/fs/list?{qs}")
        assert code == 200
        assert [d["name"] for d in listed["dirs"]] == ["子目录"]
        assert listed["direct_media_count"] == 1

        code, err = _req(base, "GET", "/api/fs/list?path=/definitely/missing/folder/xyz")
        assert code == 400
        assert err["error"]["code"] == "not_a_directory"

        with patch("mediaking.fs_browser._run_windows_picker", return_value=str(photos)), \
             patch("mediaking.fs_browser._run_macos_picker", return_value=str(photos)), \
             patch("mediaking.fs_browser._run_linux_picker", return_value=str(photos)):
            code, picked = _req(base, "POST", "/api/fs/pick-native", {"initial_dir": str(tmp_path)})
        assert code == 200
        assert picked == {"path": str(photos), "cancelled": False}
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_folder_picker_remote_blocks_native_dialog(tmp_path: Path):
    import threading

    srv = create_server(db_path=tmp_path / "index.db", port=0, password="secret")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        code, _ = _req(base, "GET", "/api/fs/roots")
        assert code == 401
        code, _ = _req(base, "GET", f"/api/fs/list?path={urllib.parse.quote(str(tmp_path))}")
        assert code == 401
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)

"""Tests for LAN/Tailscale access, password auth, HTTP Range streaming, uploads, and auto-indexing."""
from __future__ import annotations

import io
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import numpy as np
import pytest

from mediaking import indexer
from mediaking.db import DB
from mediaking.server import create_server
from mediaking.service import MediaService, ServiceError


def _wav_bytes(seconds: float = 0.5, rate: int = 8000, fill: bytes = b"\x00\x00") -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(fill * int(rate * seconds))
    return buf.getvalue()


def _start(server):
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return thread, f"http://127.0.0.1:{server.server_address[1]}"


def _req(url: str, *, method: str = "GET", data: bytes | None = None,
         headers: dict[str, str] | None = None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    return urllib.request.urlopen(req, timeout=5)


def test_non_loopback_requires_password_unless_explicit(tmp_path):
    svc = MediaService(db_path=tmp_path / "index.db")
    try:
        with pytest.raises(ValueError):
            create_server(service=svc, host="0.0.0.0", port=0)
        srv = create_server(service=svc, host="0.0.0.0", port=0, allow_no_auth=True)
        srv.server_close()
    finally:
        svc.close()

    svc2 = MediaService(db_path=tmp_path / "index2.db")
    srv2 = create_server(service=svc2, host="0.0.0.0", port=0, password="secret")
    srv2.server_close()


def test_auth_cookie_bearer_host_guard_and_rate_limit(tmp_path):
    db_path = tmp_path / "index.db"
    media_file = tmp_path / "clip.bin"
    media_file.write_bytes(b"0123456789ABCDEF")
    db = DB(db_path)
    mid = db.upsert_media(
        dict(path=str(media_file), kind="photo", mtime=1.0, size=16,
             taken_at="2024-05-01T10:00:00", time_source="exif", is_screen=0),
        [(0.0, np.array([1.0, 0.0], dtype=np.float32))],
    )
    db.commit()
    db.conn.close()

    server = create_server(db_path=db_path, host="0.0.0.0", port=0, password="s3cret")
    thread, base = _start(server)
    port = server.server_address[1]
    try:
        # Public HTML & health
        with _req(base + "/") as resp:
            assert resp.status == 200
        with _req(base + "/api/health") as resp:
            h = json.load(resp)
            assert h["auth_required"] is True and h["authenticated"] is False

        # Protected endpoints reject unauthenticated calls
        for route, method, body, hdrs in [
            ("/api/stats", "GET", None, {}),
            ("/api/search", "POST", b'{"query":"x"}', {"Content-Type": "application/json"}),
            (f"/api/thumb/{mid}", "GET", None, {}),
            (f"/api/media/{mid}", "GET", None, {}),
        ]:
            with pytest.raises(urllib.error.HTTPError) as ei:
                _req(base + route, method=method, data=body, headers=hdrs)
            assert ei.value.code == 401

        # Bearer token grants access
        with _req(base + "/api/stats", headers={"Authorization": "Bearer s3cret"}) as resp:
            assert resp.status == 200

        # Host guard accepts Tailscale IP & MagicDNS, rejects arbitrary domains
        for allowed in (f"100.88.1.2:{port}", f"home-pc.tail1234.ts.net:{port}"):
            with _req(base + "/api/health", headers={"Host": allowed}) as resp:
                assert resp.status == 200
        with pytest.raises(urllib.error.HTTPError) as ei:
            _req(base + "/api/health", headers={"Host": f"evil.example.com:{port}"})
        assert ei.value.code == 403

        # 5 wrong logins -> 401, 6th -> 429 rate limited
        for i in range(6):
            with pytest.raises(urllib.error.HTTPError) as ei:
                _req(
                    base + "/api/login", method="POST",
                    data=b'{"password":"wrong"}',
                    headers={"Content-Type": "application/json"},
                )
            assert ei.value.code == (401 if i < 5 else 429)

        # Fresh server: valid login sets cookie; logout clears access
        server2 = create_server(db_path=db_path, host="0.0.0.0", port=0, password="s3cret")
        t2, base2 = _start(server2)
        try:
            with _req(
                base2 + "/api/login", method="POST",
                data=b'{"password":"s3cret"}',
                headers={"Content-Type": "application/json"},
            ) as resp:
                assert resp.status == 200
                cookie = resp.headers["Set-Cookie"].split(";", 1)[0]
                assert "mediaking_session=" in cookie
            with _req(base2 + "/api/stats", headers={"Cookie": cookie}) as resp:
                assert resp.status == 200
            with _req(base2 + "/api/health", headers={"Cookie": cookie}) as resp:
                assert json.load(resp)["authenticated"] is True
            with _req(
                base2 + "/api/logout", method="POST", data=b"{}",
                headers={"Content-Type": "application/json", "Cookie": cookie},
            ) as resp:
                assert "Max-Age=0" in resp.headers["Set-Cookie"]
        finally:
            server2.shutdown()
            server2.server_close()
            t2.join(timeout=3)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_http_range_streaming(tmp_path):
    db_path = tmp_path / "index.db"
    media_file = tmp_path / "video.bin"
    payload = b"0123456789ABCDEF"
    media_file.write_bytes(payload)
    db = DB(db_path)
    mid = db.upsert_media(
        dict(path=str(media_file), kind="video", mtime=1.0, size=len(payload),
             taken_at="2024-05-01T10:00:00", time_source="video", is_screen=0),
        [],
    )
    db.commit()
    db.conn.close()

    server = create_server(db_path=db_path, port=0)
    thread, base = _start(server)
    try:
        with _req(base + f"/api/media/{mid}", headers={"Range": "bytes=4-9"}) as resp:
            assert resp.status == 206
            assert resp.headers["Accept-Ranges"] == "bytes"
            assert resp.headers["Content-Range"] == f"bytes 4-9/{len(payload)}"
            assert resp.read() == b"456789"
        with _req(base + f"/api/media/{mid}", headers={"Range": "bytes=-4"}) as resp:
            assert resp.status == 206
            assert resp.read() == b"CDEF"
        with pytest.raises(urllib.error.HTTPError) as ei:
            _req(base + f"/api/media/{mid}", headers={"Range": "bytes=100-200"})
        assert ei.value.code == 416
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_streaming_upload_dedup_collision_and_indexing(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "Gazetteer", lambda *_: None)
    album = tmp_path / "album"
    album.mkdir()
    db_path = tmp_path / "index.db"
    db = DB(db_path)
    db.set_kv("indexed_folders", json.dumps([str(album.resolve())]))
    db.conn.close()

    server = create_server(db_path=db_path, port=0)
    thread, base = _start(server)
    wav1 = _wav_bytes(fill=b"\x00\x00")
    wav2 = _wav_bytes(fill=b"\x01\x00")
    try:
        # Missing safety header -> 400
        with pytest.raises(urllib.error.HTTPError) as ei:
            _req(base + "/api/upload?name=test.wav", method="POST", data=wav1)
        assert ei.value.code == 400

        # Unsupported extension -> 400
        with pytest.raises(urllib.error.HTTPError) as ei:
            _req(
                base + "/api/upload?name=evil.exe", method="POST", data=b"abc",
                headers={"X-MediaKing-Upload": "1"},
            )
        assert ei.value.code == 400

        # Path traversal sanitized; mtime preserved
        name = urllib.parse.quote("../../会议录音.wav")
        mt = 1700000000
        with _req(
            base + f"/api/upload?name={name}&mtime={mt}&index=0",
            method="POST", data=wav1,
            headers={"X-MediaKing-Upload": "1", "Content-Type": "application/octet-stream"},
        ) as resp:
            assert resp.status == 201
            r1 = json.load(resp)
        assert r1["duplicate"] is False
        assert r1["name"] == "会议录音.wav"
        saved = Path(r1["path"])
        assert saved.parent == (album / "手机上传").resolve()
        assert abs(saved.stat().st_mtime - mt) <= 2

        # Identical re-upload -> duplicate=True
        with _req(
            base + "/api/upload?name=" + urllib.parse.quote("会议录音.wav") + "&index=0",
            method="POST", data=wav1,
            headers={"X-MediaKing-Upload": "1"},
        ) as resp:
            r_dup = json.load(resp)
        assert r_dup["duplicate"] is True and r_dup["name"] == "会议录音.wav"

        # Different bytes with same name -> suffixed _1 and triggers background indexing
        with _req(
            base + "/api/upload?name=" + urllib.parse.quote("会议录音.wav") + "&index=1",
            method="POST", data=wav2,
            headers={"X-MediaKing-Upload": "1"},
        ) as resp:
            r2 = json.load(resp)
        assert r2["duplicate"] is False and r2["name"] == "会议录音_1.wav"
        assert r2["job"] is not None

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            st = server.service.job_status(r2["job"]["id"])
            if st["state"] == "done":
                break
            assert st["state"] != "error", st
            time.sleep(0.05)
        assert server.service.stats()["audios"] == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_auto_index_persistence_min_file_age_and_warm_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "Gazetteer", lambda *_: None)
    album = tmp_path / "album"
    album.mkdir()
    old_wav = album / "old.wav"
    old_wav.write_bytes(_wav_bytes())
    past = time.time() - 60
    os.utime(old_wav, (past, past))

    db_path = tmp_path / "index.db"
    svc = MediaService(db_path=db_path)
    try:
        assert svc.set_auto_index(15)["minutes"] == 15
        with pytest.raises(ServiceError) as ei:
            svc.set_auto_index(True)
        assert ei.value.code == "invalid_interval"
        with pytest.raises(ServiceError) as ei:
            svc.set_auto_index(2000)
        assert ei.value.code == "invalid_interval"

        job = svc.start_index([str(album)])
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            st = svc.job_status(job["id"])
            if st["state"] == "done":
                break
            time.sleep(0.05)
        assert svc.stats()["audios"] == 1

        # Warm the library cache, then run a no-op auto-index scan with a fresh in-flight file.
        lib_before = svc.engine.library()
        fresh_wav = album / "writing.wav"
        fresh_wav.write_bytes(_wav_bytes())

        auto_job = svc.run_auto_index_once(min_file_age=30.0)
        assert auto_job is not None and auto_job["auto"] is True
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            st = svc.job_status(auto_job["id"])
            if st["state"] == "done":
                break
            assert st["state"] != "error", st
            time.sleep(0.05)
        assert st["stats"]["totals"]["deferred"] == 1
        assert st["stats"]["totals"]["audios"] == 0
        # Zero DB mutations must preserve the warm in-memory library instance.
        assert svc.engine.library() is lib_before
        assert svc.stats()["audios"] == 1

        # Back-date writing.wav and re-run auto-index -> now indexed.
        os.utime(fresh_wav, (past, past))
        auto_job2 = svc.run_auto_index_once(min_file_age=10.0)
        assert auto_job2 is not None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            st2 = svc.job_status(auto_job2["id"])
            if st2["state"] == "done":
                break
            time.sleep(0.05)
        assert st2["stats"]["totals"]["audios"] == 1
        assert svc.stats()["audios"] == 2
    finally:
        svc.close()

    # Persisted auto_index_minutes survives service restart.
    svc_reloaded = MediaService(db_path=db_path)
    try:
        assert svc_reloaded.auto_index_status()["minutes"] == 15
    finally:
        svc_reloaded.close()

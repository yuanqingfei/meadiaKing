"""Tests for background resident tray controller, single-instance wake, and shutdown guard."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from mediaking.server import create_server
from mediaking.service import Job
from mediaking.tray import SingleInstanceFile, create_tray_icon_image


def _req(base: str, method: str, path: str, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_tray_icon_and_active_status_summary(tmp_path: Path):
    im_idle = create_tray_icon_image(active=False, size=64)
    im_active = create_tray_icon_image(active=True, size=64)
    assert im_idle.size == (64, 64) and im_idle.mode == "RGBA"
    assert im_active.tobytes() != im_idle.tobytes()

    srv = create_server(db_path=tmp_path / "index.db", port=0)
    try:
        assert srv.service.has_active_job() is False
        assert srv.service.active_status_summary()["active"] is False

        with srv.service._lock:
            job = Job(
                id="j1", state="running", folders=["/photos"],
                created_at="2026-12-22T00:00:00", updated_at="2026-12-22T00:00:00",
                kind="index",
            )
            job.progress = {"stage": "photos", "done": 12, "total": 50}
            srv.service._jobs["j1"] = job
            srv.service._active_job_id = "j1"
        assert srv.service.has_active_job() is True
        summary = srv.service.active_status_summary()
        assert summary["active"] is True
        assert "12/50" in summary["text"]

        with srv.service._lock:
            srv.service._jobs["j1"].state = "paused"
        assert srv.service.has_active_job() is False
        assert srv.service.active_status_summary()["paused"] is True
    finally:
        srv.server_close()


def test_shutdown_guard_blocks_during_active_job(tmp_path: Path):
    srv = create_server(db_path=tmp_path / "index.db", port=0)
    srv.resident_mode = True
    woken = threading.Event()
    srv.on_open_ui = woken.set
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with srv.service._lock:
            srv.service._jobs["j1"] = Job(
                id="j1", state="running", folders=["/p"],
                created_at="2026-12-22T00:00:00", updated_at="2026-12-22T00:00:00",
                kind="index",
            )
            srv.service._active_job_id = "j1"

        code, health = _req(base, "GET", "/api/health")
        assert code == 200
        assert health["resident"] is True
        assert health["active_job"] is True

        # Without force=True, /api/shutdown refuses with 409 so active indexing is protected.
        code, err = _req(base, "POST", "/api/shutdown", {"confirm": True})
        assert code == 409
        assert err["error"]["code"] == "job_in_progress"

        # Single-instance wake hits /api/ui/open and triggers the callback.
        inst = SingleInstanceFile(tmp_path)
        inst.write(srv.server_address[1], "127.0.0.1")
        assert SingleInstanceFile.try_wake_existing(tmp_path) is True
        assert woken.wait(timeout=2.0)
        inst.clear()
        assert not inst.path.exists()

        # With force=True, shutdown is allowed.
        code, res = _req(base, "POST", "/api/shutdown", {"confirm": True, "force": True})
        assert code == 200 and res["ok"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)

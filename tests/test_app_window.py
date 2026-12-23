"""Tests for standalone desktop window controller & persistent remote-access settings."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from mediaking.app_window import (
    DesktopWindowController,
    build_app_mode_command,
    load_server_config,
    save_server_config,
)
from mediaking.server import MediaKingRequestHandler, create_server


class _FakeWindow:
    def __init__(self):
        self.hidden = False
        self.shown = False
        self.restored = False
        self.destroyed = False

    def hide(self):
        self.hidden = True

    def show(self):
        self.shown = True

    def restore(self):
        self.restored = True

    def destroy(self):
        self.destroyed = True


def _http_json(base: str, method: str, path: str, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_server_config_defaults_and_roundtrip(tmp_path: Path):
    assert load_server_config(tmp_path) == {"remote_enabled": False, "port": 8765, "password": ""}
    saved = save_server_config(tmp_path, remote_enabled=True, password="  secret123  ", port=9001)
    assert saved == {"remote_enabled": True, "port": 9001, "password": "secret123"}
    assert load_server_config(tmp_path) == {"remote_enabled": True, "port": 9001, "password": "secret123"}

    # Corrupt file falls back gracefully to defaults.
    (tmp_path / "server_config.json").write_text("{bad json", encoding="utf-8")
    assert load_server_config(tmp_path) == {"remote_enabled": False, "port": 8765, "password": ""}


def test_build_app_mode_command():
    cmd = build_app_mode_command(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "http://127.0.0.1:8765/")
    assert cmd == [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "--app=http://127.0.0.1:8765/",
    ]


def test_close_to_tray_keeps_server_alive(tmp_path: Path):
    server = create_server(db_path=tmp_path / "index.db", port=0)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        notified: list[str] = []
        win = _FakeWindow()
        ctrl = DesktopWindowController(
            base + "/",
            resident_getter=lambda: True,
            notify_minimized=notified.append,
        )
        ctrl._window = win

        # Closing while resident hides to tray and vetoes close (returns False).
        assert ctrl._on_closing() is False
        assert win.hidden is True
        assert len(notified) == 1
        # Second close still hides, notification only fires once.
        assert ctrl._on_closing() is False
        assert len(notified) == 1

        # HTTP server keeps serving normally for mobile browsers.
        code, data = _http_json(base, "GET", "/api/health")
        assert code == 200 and data["ok"] is True

        # Re-opening wakes/shows the native window.
        assert ctrl.open_or_focus() == "pywebview"
        assert win.shown is True and win.restored is True

        # Explicit quit sets allow_close and destroys window.
        ctrl.request_close()
        assert ctrl.allow_close is True
        assert win.destroyed is True
        assert ctrl._on_closing() is True
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)


def test_remote_settings_api_and_loopback_guard(tmp_path: Path, monkeypatch):
    server = create_server(db_path=tmp_path / "index.db", port=0)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        code, info = _http_json(base, "GET", "/api/settings/remote")
        assert code == 200
        assert info["active_remote"] is False
        assert info["configured_remote"] is False
        assert info["restart_required"] is False

        # Enabling remote without password returns 400.
        code, err = _http_json(base, "POST", "/api/settings/remote", {"remote_enabled": True, "password": ""})
        assert code == 400
        assert err["error"]["code"] == "password_required"

        # Enabling remote with password persists config and requests restart to rebind 0.0.0.0.
        code, saved = _http_json(base, "POST", "/api/settings/remote", {"remote_enabled": True, "password": "pw123"})
        assert code == 200
        assert saved["configured_remote"] is True
        assert saved["has_password"] is True
        assert saved["restart_required"] is True
        assert load_server_config(tmp_path)["password"] == "pw123"

        # Non-loopback clients are rejected with 403.
        monkeypatch.setattr(MediaKingRequestHandler, "_is_loopback_client", lambda self: False)
        code, err = _http_json(base, "GET", "/api/settings/remote")
        assert code == 403
        code, err = _http_json(base, "POST", "/api/settings/remote", {"remote_enabled": False})
        assert code == 403
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)

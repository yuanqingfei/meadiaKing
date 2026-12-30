"""Local HTTP adapter and static Web UI for MediaKing.

Only binds 127.0.0.1 (House rules: photos and metadata never leave this machine).
The HTTP layer is intentionally thin: it validates/serializes and delegates to
``MediaService``; retrieval, indexing and model work all stay in the engine.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import mimetypes
import os
import re
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from collections.abc import Iterable
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from . import __version__, config, place_report
from .backup import Backup
from .exports import Exporter, diagnostics_bytes, file_name, open_with_default, show_in_folder
from .fs_browser import pick_file_native, pick_folder_native
from .people import PeopleError
from .proc import end_process
from .report import BROWSER_IMAGES, thumb_jpeg, view_jpeg
from .service import MediaService, ServiceError

WEB_DIR = Path(__file__).resolve().with_name("web")
MAX_BODY = 256 * 1024
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_SESSION_COOKIE = "mediaking_session"
_LOGIN_WINDOW_SECONDS = 60.0
_LOGIN_MAX_FAILURES = 5
_BACKUP_ACTIONS = {f"/api/backup/{a}": a for a in ("save", "reveal", "open", "locate", "restore", "cancel")}
QUIT_LIMIT_SECONDS = 4.0      # a confirmed quit never takes longer than this
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}
CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
       "script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")


class MediaKingRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "MediaKing"
    sys_version = ""

    # Quiet the default per-request access log; this is a single-user local app.
    def log_message(self, fmt, *args):
        return

    def handle_one_request(self):
        # A browser closing a tab / cancelling an image request can abort the socket while
        # the next request line is being read. That is normal on the local Web UI and must
        # not print a full traceback for every cancelled thumbnail or media request.
        try:
            super().handle_one_request()
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    # ------------------------------------------------------------------ plumbing
    def _send_bytes(self, status: int, data: bytes, content_type: str,
                    cache_control: str = "no-store", extra_headers: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", cache_control)
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def _send_json(self, status: int, payload, extra_headers: dict | None = None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", extra_headers=extra_headers)

    def _send_error_json(self, status: int, code: str, message: str):
        self._send_json(status, {"error": {"code": code, "message": message}})

    def _safe_error(self, status: int, code: str, message: str):
        try:
            self._send_error_json(status, code, message)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _guard_host(self):
        host = self.headers.get("Host", "")
        try:
            hostname = (urlsplit("//" + host).hostname or "").lower()
        except ValueError:
            hostname = ""
        if not hostname:
            raise ServiceError("forbidden_host", "已拒绝未授权的 Host 访问", 403)
        if hostname in LOOPBACK_HOSTS or hostname in self.server.allowed_hosts:
            return
        if not self.server.is_loopback_bind:
            bind = self.server.bind_host.lower()
            if hostname == bind:
                return
            if bind in ("0.0.0.0", "::"):
                try:
                    ipaddress.ip_address(hostname)
                    return
                except ValueError:
                    pass
                if hostname.endswith(".ts.net") or hostname.endswith(".local"):
                    return
                if hostname == self.server.hostname:
                    return
        raise ServiceError("forbidden_host", "已拒绝未授权的 Host 访问", 403)

    def _guard_origin(self):
        origin = self.headers.get("Origin")
        if not origin:
            return
        host = self.headers.get("Host", "")
        o = urlsplit(origin)
        if o.scheme not in ("http", "https") or o.netloc.lower() != host.lower():
            raise ServiceError("forbidden_origin", "已拒绝跨站请求", 403)

    def _is_loopback_client(self) -> bool:
        return self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def _is_authenticated(self) -> bool:
        if not self.server.auth_enabled:
            return True
        pwd_bytes = self.server.password.encode("utf-8")
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            if hmac.compare_digest(token.encode("utf-8"), pwd_bytes):
                return True
        hdr_token = (self.headers.get("X-MediaKing-Token") or "").strip()
        if hdr_token and hmac.compare_digest(hdr_token.encode("utf-8"), pwd_bytes):
            return True
        raw_cookie = self.headers.get("Cookie")
        if raw_cookie:
            try:
                jar = SimpleCookie()
                jar.load(raw_cookie)
                morsel = jar.get(_SESSION_COOKIE)
                if morsel and hmac.compare_digest(morsel.value, self.server.session_token):
                    return True
            except Exception:  # noqa: BLE001
                return False
        return False

    def _require_auth(self):
        if not self._is_authenticated():
            raise ServiceError("unauthorized", "请输入访问口令", 401)

    def _read_json(self) -> dict:
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise ServiceError("unsupported_media_type", "Content-Type 必须是 application/json", 415)
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            raise ServiceError("bad_request", "无效的 Content-Length", 400) from None
        if length <= 0:
            raise ServiceError("bad_request", "请求体为空", 400)
        if length > MAX_BODY:
            raise ServiceError("payload_too_large", "请求体过大", 413)
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ServiceError("invalid_json", "请求体不是有效的 JSON", 400) from None
        if not isinstance(data, dict):
            raise ServiceError("invalid_json", "请求体必须是 JSON 对象", 400)
        return data

    def _int_query(self, qs: dict, key: str, default: int, lo: int, hi: int) -> int:
        try:
            value = int((qs.get(key) or [str(default)])[0])
        except (TypeError, ValueError):
            value = default
        return max(lo, min(hi, value))

    def _float_query(self, qs: dict, key: str, default: float) -> float:
        try:
            return float((qs.get(key) or [str(default)])[0])
        except (TypeError, ValueError):
            return default

    # ------------------------------------------------------------------ dispatch
    def do_GET(self):
        try:
            self._guard_host()
            self._route_get()
        except (ServiceError, PeopleError) as exc:
            self._safe_error(exc.status, exc.code, exc.message)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:  # noqa: BLE001 - keep the local UI alive and show the error
            traceback.print_exc()
            self._safe_error(500, "internal_error", f"{type(exc).__name__}: {exc}")

    def do_HEAD(self):
        self.do_GET()

    def _handle_login(self, body: dict):
        if not self.server.auth_enabled:
            self._send_json(200, {"ok": True})
            return
        ip = self.client_address[0]
        now = time.monotonic()
        with self.server._auth_lock:
            failures = [t for t in self.server._login_failures.get(ip, ()) if now - t < _LOGIN_WINDOW_SECONDS]
            if len(failures) >= _LOGIN_MAX_FAILURES:
                self.server._login_failures[ip] = failures
                raise ServiceError("too_many_attempts", "口令尝试过于频繁，请 1 分钟后再试", 429)
            submitted = body.get("password")
            ok = isinstance(submitted, str) and hmac.compare_digest(
                submitted.encode("utf-8"), self.server.password.encode("utf-8")
            )
            if not ok:
                failures.append(now)
                self.server._login_failures[ip] = failures
                raise ServiceError("invalid_password", "访问口令不正确", 401)
            self.server._login_failures.pop(ip, None)
        cookie = f"{_SESSION_COOKIE}={self.server.session_token}; HttpOnly; SameSite=Lax; Path=/; Max-Age=2592000"
        self._send_json(200, {"ok": True}, extra_headers={"Set-Cookie": cookie})

    def _handle_upload(self, parsed):
        self._require_auth()
        if self.headers.get("X-MediaKing-Upload") != "1":
            raise ServiceError("missing_upload_header", "缺少上传安全校验头 X-MediaKing-Upload", 400)
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            raise ServiceError("invalid_length", "无效的 Content-Length", 400) from None
        qs = parse_qs(parsed.query)
        raw_name = (qs.get("name") or [None])[0]
        if raw_name is None:
            raw_name = unquote(self.headers.get("X-Filename") or "")
        mtime_raw = (qs.get("mtime") or [None])[0]
        mtime = None
        if mtime_raw is not None:
            try:
                mtime = float(mtime_raw)
            except ValueError:
                mtime = None
        trigger_index = ((qs.get("index") or ["1"])[0]) != "0"
        res = self.server.service.upload_media(
            filename=raw_name, stream=self.rfile, content_length=length,
            mtime=mtime, trigger_index=trigger_index,
        )
        self._send_json(201, res)

    def do_POST(self):
        try:
            self._guard_host()
            self._guard_origin()
            parsed = urlsplit(self.path)
            path = parsed.path
            routes = (
                "/api/login", "/api/logout", "/api/upload",
                "/api/search", "/api/search-text", "/api/index", "/api/ocr",
                "/api/jobs/control", "/api/settings/index-gpu", "/api/settings/auto-index", "/api/settings/remote",
                "/api/fs/pick-native", "/api/ui/open", "/api/shutdown",
                "/api/people/scan", "/api/people/update", "/api/people/merge", "/api/people/clear",
                "/api/people/hide", "/api/people/undo", "/api/faces/restore", *_BACKUP_ACTIONS,
                "/api/faces/assign", "/api/excluded", "/api/export/save", "/api/export/reveal", "/api/location/open", "/api/original/open",
            )
            if path not in routes:
                raise ServiceError("not_found", "接口不存在", 404)
            if path == "/api/upload":
                self._handle_upload(parsed)
                return
            if path == "/api/logout":
                cookie = f"{_SESSION_COOKIE}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0"
                self._send_json(200, {"ok": True}, extra_headers={"Set-Cookie": cookie})
                return
            if path == "/api/login":
                self._handle_login(self._read_json())
                return

            if path == "/api/ui/open":
                if not self._is_loopback_client():
                    raise ServiceError("forbidden", "仅允许本机唤醒桌面界面", 403)
                _ = self._read_json()
                cb = getattr(self.server, "on_open_ui", None)
                if callable(cb):
                    threading.Thread(target=cb, daemon=True).start()
                self._send_json(200, {"ok": True})
                return

            self._require_auth()
            body = self._read_json()
            service: MediaService = self.server.service
            if path == "/api/search":
                result = service.search(
                    query=body.get("query", body.get("q", "")),
                    top_k=body.get("top_k", body.get("top", 20)),
                    min_score=body.get("min_score"),
                    now=body.get("now"),
                    offset=body.get("offset", 0),
                    collapse_bursts=bool(body.get("collapse_bursts", False)),
                )
                self._send_json(200, result)
            elif path == "/api/search-text":
                result = service.search_text(
                    query=body.get("query", body.get("q", "")),
                    top_k=body.get("top_k", body.get("top", 20)),
                    offset=body.get("offset", 0),
                )
                self._send_json(200, result)
            elif path == "/api/ocr":
                self._send_json(202, {"job": service.start_ocr()})
            elif path == "/api/people/scan":
                self._send_json(202, {"job": service.start_faces()})
            elif path == "/api/people/update":
                fields = {k: body[k] for k in ("name", "hidden") if k in body}
                self._send_json(200, {"person": service.engine.people.update(body.get("id"), **fields)})
            elif path == "/api/people/merge":
                self._send_json(200, {"person": service.engine.people.merge(
                    body.get("ids", body.get("id")), body.get("into"))})
            elif path == "/api/people/hide":
                self._send_json(200, service.engine.people.hide(body.get("ids"), body.get("hidden") is not False))
            elif path == "/api/people/undo":
                self._send_json(200, service.engine.people.undo(body.get("id")))
            elif path == "/api/people/clear":
                if not self._is_loopback_client():
                    raise ServiceError("forbidden_remote_clear", "仅允许在本机清除人物数据", 403)
                self._send_json(200, service.clear_faces())
            elif path == "/api/faces/assign":
                self._send_json(200, service.engine.people.assign(
                    body.get("face_ids"), name=body.get("name"), ignore=bool(body.get("ignore"))))
            elif path == "/api/faces/restore":
                self._send_json(200, service.engine.people.put_back(body.get("face_ids")))
            elif path == "/api/excluded":
                self._send_json(200, service.set_excluded(body.get("ids"), body.get("hidden") is True))
            elif path == "/api/jobs/control":
                job = service.control_job(body.get("id"), body.get("action"))
                self._send_json(200, {"job": job})
            elif path == "/api/settings/index-gpu":
                if not self._is_loopback_client():
                    raise ServiceError("local_only", "请在本机修改索引设备", 403)
                self._send_json(200, {"index_gpu": service.set_index_gpu(body.get("enabled"))})
            elif path == "/api/settings/auto-index":
                self._send_json(200, {"auto_index": service.set_auto_index(body.get("minutes"))})
            elif path == "/api/settings/remote":
                if not self._is_loopback_client():
                    raise ServiceError("forbidden_remote_settings", "仅允许在本机修改远程访问设置", 403)
                from .app_window import load_server_config, save_server_config

                data_home = service.engine.db_path.parent
                cfg = load_server_config(data_home)
                remote_enabled = bool(body.get("remote_enabled", False))
                raw_pwd = body.get("password")
                if isinstance(raw_pwd, str) and raw_pwd.strip():
                    effective_pwd = raw_pwd.strip()
                else:
                    effective_pwd = cfg.get("password") or self.server.password or ""
                if remote_enabled and not effective_pwd:
                    raise ServiceError("password_required", "开启手机浏览器访问时请设置访问口令", 400)
                save_server_config(
                    data_home,
                    remote_enabled=remote_enabled,
                    password=effective_pwd,
                    port=cfg.get("port") or self.server.server_address[1],
                )
                extra = None
                if not self.server.is_loopback_bind and remote_enabled:
                    self.server.update_password(effective_pwd)
                    extra = {
                        "Set-Cookie": (
                            f"{_SESSION_COOKIE}={self.server.session_token}; "
                            "HttpOnly; SameSite=Lax; Path=/; Max-Age=2592000"
                        )
                    }
                self._send_json(200, self.server.remote_settings_payload(), extra_headers=extra)
            elif path == "/api/index":
                folders = body.get("folders", body.get("folder"))
                job = service.start_index(folders)
                self._send_json(202, {"job": job})
            elif path in ("/api/location/open", "/api/original/open"):
                if not self._is_loopback_client():
                    raise ServiceError("forbidden_remote_folder", "只能在这台电脑上打开", 403)
                original = self._original_path(body.get("id"))
                if path == "/api/original/open":
                    open_with_default(original)
                    self._send_json(200, {"ok": True})
                    return
                if not original.parent.is_dir():
                    raise ServiceError("folder_missing", "打不开这个文件夹：它可能已被移动或删除，或者移动硬盘、网络盘没有连接。", 404)
                show_in_folder(original)
                self._send_json(200, {"ok": True, "found": original.exists()})
            elif path in ("/api/export/save", "/api/export/reveal"):
                if not self._is_loopback_client():
                    raise ServiceError("forbidden_remote_export", "仅允许在本机选择保存位置", 403)
                exporter = self.server.exporter
                if exporter is None:
                    raise ServiceError("no_window", "应用窗口没有打开", 409)
                self._send_json(200, exporter.reveal() if path.endswith("reveal") else
                                exporter.save(body.get("what"), body.get("located") is not False))
            elif path in _BACKUP_ACTIONS:
                if not self._is_loopback_client():
                    raise ServiceError("forbidden_remote_backup", "只能在装有 MediaKing 的电脑上备份和恢复", 403)
                backup = self.server.backup
                action = _BACKUP_ACTIONS[path]
                result = backup.locate(body.get("folder")) if action == "locate" else getattr(backup, action)()
                # Thumbnails are cached by number, and the restored index numbers its files differently.
                self._send_json(200, result, extra_headers={"Clear-Site-Data": '"cache"'} if action == "restore" else None)
            elif path == "/api/fs/pick-native":
                if not self._is_loopback_client():
                    raise ServiceError("forbidden_remote_picker", "远程访问不支持弹出本机系统选择框，请在列表点选或直接输入路径", 403)
                self._send_json(200, pick_folder_native(body.get("initial_dir")))
            else:  # /api/shutdown — lets the local windowed app be stopped from its own UI
                if not self._is_loopback_client():
                    raise ServiceError("forbidden_remote_shutdown", "远程连接时不允许关闭主机服务", 403)
                if service.has_active_job() and not body.get("force"):
                    raise ServiceError(
                        "job_in_progress",
                        "后台正在建立索引，已防止误关闭。请先暂停任务，或在确认后强制退出后台服务。",
                        409,
                    )
                self._send_json(200, {"ok": True, "message": "MediaKing 已退出，可以关闭此页面。"})
                self.close_connection = True
                quit_cb = getattr(self.server, "on_quit_request", None)
                if callable(quit_cb):
                    threading.Timer(0.08, quit_cb).start()
                else:
                    threading.Timer(0.08, self.server.shutdown).start()
        except (ServiceError, PeopleError) as exc:
            self._safe_error(exc.status, exc.code, exc.message)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._safe_error(500, "internal_error", f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ GET routes
    def _route_get(self):
        parsed = urlsplit(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        service: MediaService = self.server.service

        if path in ("/", "/index.html"):
            self._serve_static("index.html")
        elif path.startswith("/static/"):
            self._serve_static(unquote(path[len("/static/"):]))
        elif path == "/api/health":
            self._send_json(200, {
                "ok": True,
                "app": "MediaKing",
                "version": __version__,
                "auth_required": self.server.auth_enabled,
                "authenticated": self._is_authenticated(),
                "remote": not self._is_loopback_client(),
                "resident": bool(getattr(self.server, "resident_mode", False)),
                "active_job": service.has_active_job(),
            })
        elif path == "/api/stats":
            self._require_auth()
            self._send_json(200, service.stats())
        elif path == "/api/settings/remote":
            if not self._is_loopback_client():
                raise ServiceError("forbidden_remote_settings", "仅允许在本机查看或修改远程访问设置", 403)
            self._require_auth()
            self._send_json(200, self.server.remote_settings_payload())
        elif path == "/api/fs/roots":
            self._require_auth()
            from .fs_browser import list_roots

            self._send_json(200, {
                "roots": list_roots(),
                "native_picker": self._is_loopback_client() and sys.platform in ("win32", "darwin"),
            })
        elif path == "/api/fs/list":
            self._require_auth()
            from .fs_browser import list_directory

            target = (qs.get("path") or [None])[0]
            self._send_json(200, list_directory(target))
        elif path == "/api/people":
            self._require_auth()
            self._send_json(200, service.engine.people.overview())
        elif path == "/api/people/removed":
            self._require_auth()
            self._send_json(200, service.engine.people.removed(
                offset=self._int_query(qs, "offset", 0, 0, 10**9), limit=self._int_query(qs, "limit", 60, 1, 200)))
        elif path.startswith("/api/people/"):
            self._require_auth()
            self._send_json(200, service.engine.people.media_of(
                self._parse_id(path[len("/api/people/"):]),
                offset=self._int_query(qs, "offset", 0, 0, 10**9), limit=self._int_query(qs, "limit", 60, 1, 200)))
        elif path.startswith("/api/location/"):
            self._require_auth()
            original = self._original_path(self._parse_id(path[len("/api/location/"):]))
            self._send_json(200, {"folder": str(original.parent), "path": str(original)})
        elif path.startswith("/api/media-faces/"):
            self._require_auth()
            self._send_json(200, {"faces": service.engine.people.in_media(
                self._parse_id(path[len("/api/media-faces/"):]))})
        elif path.startswith("/api/face-thumb/"):
            self._require_auth()
            self._send_bytes(200, service.engine.people.face_thumb(self._parse_id(path[len("/api/face-thumb/"):])),
                             "image/jpeg", cache_control="private, max-age=3600")
        elif path == "/api/places":
            self._require_auth()
            self._send_json(200, place_report.summary(service.engine.db_path))
        elif path == "/api/places/export.xlsx":
            self._require_auth()
            self._serve_places_export(located_only=(qs.get("located") or ["0"])[0] == "1")
        elif path == "/api/excluded":
            self._require_auth()
            self._send_json(200, service.excluded(
                qs.get("view", ["hidden"])[0], self._int_query(qs, "offset", 0, 0, 10**9),
                self._int_query(qs, "limit", 60, 1, 200)))
        elif path == "/api/diagnostics.txt":
            self._require_auth()
            name = file_name("diagnostics")
            self._send_bytes(200, b"" if self.command == "HEAD" else diagnostics_bytes(service), "text/plain; charset=utf-8",
                             extra_headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})
        elif path == "/api/jobs/current":
            self._require_auth()
            self._send_json(200, service.queue_status())
        elif path.startswith("/api/jobs/"):
            self._require_auth()
            job_id = unquote(path[len("/api/jobs/"):]).strip("/")
            self._send_json(200, {"job": service.job_status(job_id)})
        elif path.startswith("/api/thumb/"):
            self._require_auth()
            media_id = self._parse_id(path[len("/api/thumb/"):])
            self._serve_thumb(media_id, qs)
        elif path.startswith("/api/view/"):
            self._require_auth()
            self._serve_view(self._parse_id(path[len("/api/view/"):]))
        elif path.startswith("/api/media/"):
            self._require_auth()
            media_id = self._parse_id(path[len("/api/media/"):])
            self._serve_media(media_id)
        else:
            raise ServiceError("not_found", "资源不存在", 404)

    @staticmethod
    def _parse_id(text: str) -> int:
        try:
            media_id = int(text.strip("/"))
        except ValueError:
            raise ServiceError("invalid_id", "无效的媒体编号", 400) from None
        if media_id < 1:
            raise ServiceError("invalid_id", "无效的媒体编号", 400)
        return media_id

    def _serve_static(self, name: str):
        if not name or "/" in name or "\\" in name or name.startswith(".") or "\x00" in name:
            raise ServiceError("not_found", "资源不存在", 404)
        base = WEB_DIR.resolve()
        candidate = (base / name).resolve()
        if candidate.parent != base or not candidate.is_file():
            raise ServiceError("not_found", "资源不存在", 404)
        data = candidate.read_bytes()
        ctype = STATIC_TYPES.get(candidate.suffix.lower()) or "application/octet-stream"
        extra = {"Content-Security-Policy": CSP} if candidate.suffix.lower() == ".html" else None
        self._send_bytes(200, data, ctype, cache_control="no-cache", extra_headers=extra)

    def _serve_thumb(self, media_id: int, qs: dict):
        rec = self.server.service.engine.media_record(media_id)
        if rec is None:
            raise ServiceError("not_found", "媒体不存在", 404)
        size = self._int_query(qs, "size", 480, 64, 2048)
        t = self._float_query(qs, "t", 0.0)
        data = thumb_jpeg(rec, t=t, size=size)
        self._send_bytes(200, data, "image/jpeg", cache_control="private, max-age=3600",
                         extra_headers={"Content-Disposition": "inline"})

    def _original_path(self, media_id) -> Path:
        rec = self.server.service.engine.media_record(media_id) if type(media_id) is int else None
        if rec is None:
            raise ServiceError("not_found", "找不到这个文件的记录", 404)
        return Path(rec["path"])

    def _serve_view(self, media_id: int):
        """The original, in a form a browser can display instead of offering it as a download."""
        rec = self.server.service.engine.media_record(media_id)
        if rec is None or rec["kind"] != "photo" or Path(rec["path"]).suffix.lower() in BROWSER_IMAGES:
            self._serve_media(media_id)
            return
        path = Path(rec["path"])
        if not path.is_file():
            raise ServiceError("not_found", "原始文件不在原位置（可能已移动）", 404)
        try:
            data = view_jpeg(path)
        except Exception as exc:  # noqa: BLE001
            raise ServiceError("unreadable_image", f"无法显示这张图片：{path.name}", 422) from exc
        self._send_bytes(200, data, "image/jpeg", cache_control="private, max-age=3600", extra_headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(path.stem)}.jpg"})

    def _serve_places_export(self, located_only: bool):
        name = file_name("places")
        with tempfile.TemporaryFile() as f:
            place_report.export(self.server.service.engine.db_path, f, located_only=located_only)
            size = f.tell()
            f.seek(0)
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(name)}")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                shutil.copyfileobj(f, self.wfile)

    def _parse_range(self, header: str, size: int) -> tuple[int, int] | None:
        m = _RANGE_RE.match(header.strip())
        if not m or (not m.group(1) and not m.group(2)):
            return None
        if not m.group(1):
            suffix = int(m.group(2))
            if suffix <= 0:
                return None
            return max(0, size - suffix), size - 1
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else size - 1
        if start >= size or end < start:
            return None
        return start, min(end, size - 1)

    def _serve_media(self, media_id: int):
        rec = self.server.service.engine.media_record(media_id)
        if rec is None:
            raise ServiceError("not_found", "媒体不存在", 404)
        path = Path(rec["path"])
        if not path.is_file():
            raise ServiceError("not_found", "原始文件不在原位置（可能已移动）", 404)
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        size = path.stat().st_size
        filename = quote(path.name)
        range_header = self.headers.get("Range")
        start, end, status = 0, size - 1, 200
        if range_header and size > 0:
            byte_range = self._parse_range(range_header, size)
            if byte_range is None:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", "0")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                return
            start, end = byte_range
            status = 206
        content_length = (end - start + 1) if size > 0 else 0

        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(content_length))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "private, max-age=300")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Disposition", f"inline; filename*=UTF-8''{filename}")
        self.end_headers()
        if self.command == "HEAD" or content_length == 0:
            return
        remaining = content_length
        try:
            with path.open("rb") as f:
                if start:
                    f.seek(start)
                while remaining > 0:
                    chunk = f.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


class MediaKingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, service: MediaService,
                 *, password: str | None = None, allow_no_auth: bool = False,
                 allowed_hosts: Iterable[str] = ()):
        self.service = service
        self.bind_host = address[0]
        self.is_loopback_bind = self.bind_host.lower() in LOOPBACK_HOSTS
        pwd = (password or "").strip()
        if not self.is_loopback_bind and not pwd and not allow_no_auth:
            raise ValueError(
                f"绑定非本机地址 ({self.bind_host}) 时必须设置访问口令（--password 或环境变量 "
                "MEDIAKING_PASSWORD）；若确认处于私有网络可显式传 --allow-no-auth"
            )
        self.allow_no_auth = bool(allow_no_auth)
        self.password = pwd
        self.auth_enabled = bool(pwd)
        self._cookie_secret = secrets.token_bytes(32) if self.auth_enabled else b""
        self.session_token = (
            hmac.new(self._cookie_secret, pwd.encode("utf-8"), hashlib.sha256).hexdigest()
            if self.auth_enabled else ""
        )
        self.allowed_hosts = {h.strip().lower() for h in allowed_hosts if h and h.strip()} | set(config.ALLOWED_HOSTS)
        self.hostname = socket.gethostname().lower()
        self._auth_lock = threading.Lock()
        self._login_failures: dict[str, list[float]] = {}
        self.resident_mode = False
        self.on_open_ui = None
        self.exporter: Exporter | None = None       # only with the app window
        self.backup = Backup(service, lambda title: pick_folder_native(title=title)["path"], pick_file_native)
        self.on_quit_request = None
        super().__init__(address, handler)
        self.backup.clean_up()      # only now it is certain that no other MediaKing uses this index

    def update_password(self, new_password: str | None) -> None:
        """Thread-safely rotate the access password and session signing secret."""
        pwd = (new_password or "").strip()
        if not self.is_loopback_bind and not pwd and not self.allow_no_auth:
            raise ServiceError("password_required", "开启手机远程访问时必须设置访问口令", 400)
        with self._auth_lock:
            self.password = pwd
            self.auth_enabled = bool(pwd)
            self._cookie_secret = secrets.token_bytes(32) if self.auth_enabled else b""
            self.session_token = (
                hmac.new(self._cookie_secret, pwd.encode("utf-8"), hashlib.sha256).hexdigest()
                if self.auth_enabled else ""
            )
            self._login_failures.clear()

    def remote_settings_payload(self) -> dict:
        """JSON-safe summary of current and saved mobile remote-access settings."""
        from .app_window import load_server_config

        data_home = self.service.engine.db_path.parent
        cfg = load_server_config(data_home)
        actual_port = self.server_address[1]
        active_remote = not self.is_loopback_bind
        configured_remote = bool(cfg.get("remote_enabled"))
        lan_urls = [f"http://{ip}:{actual_port}/" for ip in _local_ipv4_addresses()]
        return {
            "active_remote": active_remote,
            "configured_remote": configured_remote,
            "remote_enabled": configured_remote or active_remote,
            "bind_host": self.bind_host,
            "port": actual_port,
            "has_password": bool(self.password or cfg.get("password")),
            "lan_urls": lan_urls,
            "restart_required": configured_remote != active_remote,
        }

    def server_close(self):
        try:
            self.service.close()
        finally:
            super().server_close()

    def handle_error(self, request, client_address):
        # ThreadingHTTPServer prints tracebacks for escaped exceptions, including benign
        # client disconnects during request parsing. Keep genuine errors, drop those.
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def _local_ipv4_addresses() -> list[str]:
    found: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and not ip.startswith("169.254."):
                found.add(ip)
    except OSError:
        pass
    return sorted(found)


def create_server(*, service: MediaService | None = None, db_path: str | Path | None = None,
                  model_name: str | None = None, port: int = 8765, host: str = "127.0.0.1",
                  password: str | None = None, allow_no_auth: bool = False,
                  allowed_hosts: Iterable[str] = (),
                  auto_index_minutes: int | None = None) -> MediaKingHTTPServer:
    """Build a MediaKing HTTP server (loopback-only by default; useful for tests with port=0)."""
    if service is None:
        service = MediaService(db_path=db_path, model_name=model_name,
                               auto_index_minutes=auto_index_minutes)
    return MediaKingHTTPServer(
        (host, int(port)), MediaKingRequestHandler, service,
        password=password, allow_no_auth=allow_no_auth, allowed_hosts=allowed_hosts,
    )


def serve_app(*, db_path: str | Path | None = None, port: int = 8765,
              open_browser: bool = False, model_name: str | None = None,
              host: str = "127.0.0.1", password: str | None = None,
              allow_no_auth: bool = False, allowed_hosts: Iterable[str] = (),
              auto_index_minutes: int | None = None, tray: bool = False,
              ui_mode: str = "browser") -> int:
    """Run the local/private-network Web App until Ctrl+C or tray quit."""
    from .app_window import DesktopWindowController
    from .tray import SingleInstanceFile, TrayController

    server = create_server(
        db_path=db_path, model_name=model_name, port=port, host=host,
        password=password, allow_no_auth=allow_no_auth, allowed_hosts=allowed_hosts,
        auto_index_minutes=auto_index_minutes,
    )
    actual_port = server.server_address[1]
    local_url = f"http://127.0.0.1:{actual_port}/"
    print(f"MediaKing 本地应用：{local_url}")
    if server.is_loopback_bind:
        print("仅监听本机回环地址 (127.0.0.1)，不会把照片或索引发送到网络。Ctrl+C 退出。")
    else:
        print(f"监听地址：{host}:{actual_port}（{'已开启口令保护' if server.auth_enabled else '未开启口令保护'}）")
        if host in ("0.0.0.0", "::"):
            for ip in _local_ipv4_addresses():
                print(f"局域网 / Tailscale 可访问：http://{ip}:{actual_port}/")
        else:
            print(f"远程访问地址：http://{host}:{actual_port}/")
        print("照片与索引仍只保存在本机。Ctrl+C 退出。")
    auto_mins = server.service.auto_index_status()["minutes"]
    if auto_mins > 0:
        print(f"后台自动增量索引：每 {auto_mins} 分钟巡检一次", flush=True)
    else:
        print("后台自动增量索引：已关闭（可在「相册与索引」中开启）", flush=True)

    server.service.fill_places()
    data_home = server.service.engine.db_path.parent
    inst = SingleInstanceFile(data_home)
    inst.write(actual_port, host)

    tray_ctrl = None
    win_ctrl = DesktopWindowController(
        local_url,
        resident_getter=lambda: bool(server.resident_mode),
        notify_minimized=lambda msg: tray_ctrl.notify(msg) if tray_ctrl is not None else None,
        on_closed_exit=lambda: window_closed_exit(),
        ui_mode=ui_mode,
        storage_dir=data_home / "webview",
    )
    server.on_open_ui = win_ctrl.open_or_focus
    server.exporter = Exporter(server.service, win_ctrl.choose_save_path)

    quitting = threading.Event()

    def exit_process() -> None:
        # Skip interpreter shutdown: it waits for native model threads that are mid-image. Everything
        # is already committed to SQLite per batch, and an interrupted job is resumable.
        inst.clear()
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001
                pass
        end_process()

    def begin_exit() -> None:
        if quitting.is_set():
            return
        quitting.set()
        limit = threading.Timer(QUIT_LIMIT_SECONDS, exit_process)
        limit.daemon = True
        limit.start()
        print("[quit] stopping", flush=True)

    def quit_all() -> None:
        begin_exit()
        if tray_ctrl is not None:
            tray_ctrl.notify("正在退出，进度已保存。")
        win_ctrl.request_close()
        server.service.pause_active()
        if tray_ctrl is not None:
            tray_ctrl.stop()
        server.shutdown()

    def window_closed_exit() -> None:
        begin_exit()
        server.service.pause_active()
        server.shutdown()

    server.on_quit_request = quit_all
    if tray and TrayController.is_available():
        server.resident_mode = True
        tray_ctrl = TrayController(
            server,
            data_home=data_home,
            open_ui=lambda: server.on_open_ui(),
            request_quit=quit_all,
        )
        try:
            started = tray_ctrl.start_background()
        except Exception:  # noqa: BLE001 - the app is still usable without a tray icon
            traceback.print_exc()
            started = False
        if started:
            print("系统托盘驻留已开启：关闭窗口或浏览器不会中断后台索引。", flush=True)
        else:
            server.resident_mode = False    # without an icon a hidden window could never come back

    try:
        if open_browser and win_ctrl.can_run_native_window():
            server_thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.3},
                name="mediaking-http",
                daemon=True,
            )
            server_thread.start()
            try:
                win_ctrl.run_main_loop()
            except Exception:  # noqa: BLE001 - e.g. broken .NET / WebView2: use the browser instead
                traceback.print_exc()
                win_ctrl.window_failed()
                server_thread.join()
            if server.resident_mode and not win_ctrl.allow_close:
                server_thread.join()
        else:
            if open_browser:
                threading.Timer(0.4, lambda: server.on_open_ui()).start()
            server.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        pass
    finally:
        win_ctrl.request_close()
        if tray_ctrl is not None:
            tray_ctrl.stop()
        inst.clear()
        server.server_close()
    if quitting.is_set():
        exit_process()
    return 0

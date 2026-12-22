"""Local HTTP adapter and static Web UI for MediaKing.

Only binds 127.0.0.1 (House rules: photos and metadata never leave this machine).
The HTTP layer is intentionally thin: it validates/serializes and delegates to
``MediaService``; retrieval, indexing and model work all stay in the engine.
"""
from __future__ import annotations

import json
import mimetypes
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from . import __version__
from .report import thumb_jpeg
from .service import MediaService, ServiceError

WEB_DIR = Path(__file__).resolve().with_name("web")
MAX_BODY = 256 * 1024
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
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

    def _send_json(self, status: int, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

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
            hostname = urlsplit("//" + host).hostname
        except ValueError:
            hostname = None
        if hostname not in LOOPBACK_HOSTS:
            raise ServiceError("forbidden_host", "只允许通过本机回环地址访问 MediaKing", 403)

    def _guard_origin(self):
        origin = self.headers.get("Origin")
        if not origin:
            return
        host = self.headers.get("Host", "")
        o = urlsplit(origin)
        if o.scheme != "http" or o.netloc.lower() != host.lower():
            raise ServiceError("forbidden_origin", "已拒绝跨站请求", 403)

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
        except ServiceError as exc:
            self._safe_error(exc.status, exc.code, exc.message)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:  # noqa: BLE001 - keep the local UI alive and show the error
            traceback.print_exc()
            self._safe_error(500, "internal_error", f"{type(exc).__name__}: {exc}")

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        try:
            self._guard_host()
            self._guard_origin()
            path = urlsplit(self.path).path
            if path not in ("/api/search", "/api/search-text", "/api/index", "/api/ocr", "/api/jobs/control", "/api/shutdown"):
                raise ServiceError("not_found", "接口不存在", 404)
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
            elif path == "/api/jobs/control":
                job = service.control_job(body.get("id"), body.get("action"))
                self._send_json(200, {"job": job})
            elif path == "/api/index":
                folders = body.get("folders", body.get("folder"))
                job = service.start_index(folders)
                self._send_json(202, {"job": job})
            else:  # /api/shutdown — lets the windowed app be stopped from its own UI
                self._send_json(200, {"ok": True, "message": "MediaKing 已退出，可以关闭此页面。"})
                self.close_connection = True
                threading.Timer(0.08, self.server.shutdown).start()
        except ServiceError as exc:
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
            self._send_json(200, {"ok": True, "app": "MediaKing", "version": __version__})
        elif path == "/api/stats":
            self._send_json(200, service.stats())
        elif path == "/api/jobs/current":
            self._send_json(200, service.queue_status())
        elif path.startswith("/api/jobs/"):
            job_id = unquote(path[len("/api/jobs/"):]).strip("/")
            self._send_json(200, {"job": service.job_status(job_id)})
        elif path.startswith("/api/thumb/"):
            media_id = self._parse_id(path[len("/api/thumb/"):])
            self._serve_thumb(media_id, qs)
        elif path.startswith("/api/media/"):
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
        size = self._int_query(qs, "size", 480, 64, 1024)
        t = self._float_query(qs, "t", 0.0)
        data = thumb_jpeg(rec, t=t, size=size)
        self._send_bytes(200, data, "image/jpeg", cache_control="private, max-age=3600",
                         extra_headers={"Content-Disposition": "inline"})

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
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "private, max-age=300")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Disposition", f"inline; filename*=UTF-8''{filename}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with path.open("rb") as f:
                while chunk := f.read(256 * 1024):
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


class MediaKingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, service: MediaService):
        self.service = service
        super().__init__(address, handler)

    def handle_error(self, request, client_address):
        # ThreadingHTTPServer prints tracebacks for escaped exceptions, including benign
        # client disconnects during request parsing. Keep genuine errors, drop those.
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def create_server(*, service: MediaService | None = None, db_path: str | Path | None = None,
                  model_name: str | None = None, port: int = 8765) -> MediaKingHTTPServer:
    """Build a loopback-only server (useful for tests with port=0)."""
    if service is None:
        service = MediaService(db_path=db_path, model_name=model_name)
    return MediaKingHTTPServer(("127.0.0.1", int(port)), MediaKingRequestHandler, service)


def serve_app(*, db_path: str | Path | None = None, port: int = 8765,
              open_browser: bool = False, model_name: str | None = None) -> int:
    """Run the local Web App until Ctrl+C."""
    server = create_server(db_path=db_path, model_name=model_name, port=port)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"MediaKing 本地应用：{url}")
    print(f"索引数据库：{server.service.engine.db_path}")
    print("仅监听本机回环地址 (127.0.0.1)，不会把照片或索引发送到网络。Ctrl+C 退出。", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0

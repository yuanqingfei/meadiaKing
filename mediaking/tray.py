"""Background resident system tray controller, single-instance guard & Windows autostart."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw

_RUN_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
_RUN_REG_NAME = "MediaKing"


def create_tray_icon_image(active: bool = False, size: int = 64) -> Image.Image:
    """Render MediaKing's dark rounded-square icon with amber 'M' and status dot."""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    pad = max(2, size // 16)
    radius = max(6, size // 4)
    draw.rounded_rectangle(
        (pad, pad, size - pad, size - pad),
        radius=radius,
        fill=(24, 30, 44, 255),
        outline=(245, 176, 65, 220) if active else (58, 70, 94, 255),
        width=max(2, size // 24),
    )
    # Stylized geometric "M" in MediaKing amber.
    x0, x1 = int(size * 0.24), int(size * 0.76)
    y0, y1 = int(size * 0.26), int(size * 0.74)
    xm = size // 2
    ym = int(size * 0.54)
    stroke = max(4, size // 10)
    amber = (245, 176, 65, 255)
    draw.line([(x0, y1), (x0, y0), (xm, ym), (x1, y0), (x1, y1)], fill=amber, width=stroke, joint="curve")
    # Small live status badge in bottom-right corner.
    dot_r = max(5, size // 8)
    cx, cy = size - pad - dot_r, size - pad - dot_r
    dot_color = (255, 198, 92, 255) if active else (86, 211, 148, 255)
    draw.ellipse((cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r), fill=dot_color, outline=(12, 16, 23, 255), width=2)
    return im


def is_autostart_enabled() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_REG_PATH, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, _RUN_REG_NAME)
            return bool(str(val).strip())
    except OSError:
        return False


def set_autostart(enabled: bool, command: str | None = None) -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _RUN_REG_PATH) as key:
            if enabled:
                if not command:
                    if getattr(sys, "frozen", False):
                        command = f'"{sys.executable}" --background'
                    else:
                        command = f'"{sys.executable}" -m mediaking.desktop --background'
                winreg.SetValueEx(key, _RUN_REG_NAME, 0, winreg.REG_SZ, command)
            else:
                try:
                    winreg.DeleteValue(key, _RUN_REG_NAME)
                except FileNotFoundError:
                    pass
        return True
    except OSError:
        return False


def _open_folder_in_os(path: Path) -> None:
    target = str(path)
    try:
        if sys.platform == "win32":
            os.startfile(target)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", target])
        else:
            subprocess.Popen(["xdg-open", target])
    except Exception:
        pass


def confirm_force_quit_native(message: str, title: str = "MediaKing 正在后台运行") -> bool:
    """Native confirmation dialog defaulting to No so active indexing is not killed by mistake."""
    if sys.platform == "win32":
        try:
            import ctypes

            # MB_YESNO (0x4) | MB_ICONWARNING (0x30) | MB_DEFBUTTON2 (0x100) | MB_TOPMOST (0x40000)
            res = ctypes.windll.user32.MessageBoxW(None, message, title, 0x4 | 0x30 | 0x100 | 0x40000)
            return res == 6  # IDYES
        except Exception:
            return False
    return True


class SingleInstanceFile:
    """Tracks the running resident MediaKing server under ``<MEDIAKING_HOME>/instance.json``."""

    def __init__(self, data_home: Path):
        self.path = Path(data_home) / "instance.json"

    def write(self, port: int, host: str = "127.0.0.1") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"pid": os.getpid(), "port": int(port), "host": host}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self.path)

    def read(self) -> dict | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def clear(self) -> None:
        try:
            info = self.read()
            if info and info.get("pid") not in (None, os.getpid()):
                return
            self.path.unlink(missing_ok=True)
        except OSError:
            pass

    @classmethod
    def try_wake_existing(cls, data_home: Path, timeout: float = 1.5, *, open_ui: bool = True) -> bool:
        """True if another instance is alive for ``data_home``; also shows its UI by default."""
        info = cls(data_home).read()
        if not info:
            return False
        port = info.get("port")
        if not isinstance(port, int) or port <= 0:
            return False
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(base + "/api/health", timeout=timeout) as resp:
                if resp.status != 200:
                    return False
                health = json.loads(resp.read().decode("utf-8"))
                if health.get("app") != "MediaKing":
                    return False
        except Exception:
            return False
        if not open_ui:
            return True
        try:
            req = urllib.request.Request(
                base + "/api/ui/open",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout):
                pass
        except Exception:
            pass
        return True


class TrayController:
    """Optional system tray icon controlling the resident MediaKing server."""

    def __init__(
        self,
        server,
        *,
        data_home: Path,
        open_ui: Callable[[], None],
        request_quit: Callable[[], None],
    ):
        self.server = server
        self.data_home = Path(data_home)
        self._open_ui = open_ui
        self._request_quit = request_quit
        self._icon = None
        self._stop_evt = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._last_active: bool | None = None
        self._last_title: str = ""

    @staticmethod
    def is_available() -> bool:
        try:
            import pystray  # noqa: F401

            return True
        except Exception:
            return False

    def _status_text(self) -> str:
        return self.server.service.active_status_summary()["text"]

    def _toggle_pause_resume(self, _icon=None, _item=None) -> None:
        info = self.server.service.active_status_summary()
        jid = info.get("job_id")
        if not jid:
            return
        try:
            action = "resume" if info.get("paused") else "pause"
            self.server.service.control_job(jid, action)
        except Exception:
            pass

    def _toggle_autostart(self, _icon=None, _item=None) -> None:
        set_autostart(not is_autostart_enabled())

    def _on_quit(self, _icon=None, _item=None) -> None:
        if self.server.service.has_active_job():
            summary = self._status_text()
            ok = confirm_force_quit_native(
                f"MediaKing {summary}。\n\n"
                "是（Yes）：立即退出。已完成的部分已经保存，下次启动后点「继续」接着做，不需要先暂停。\n\n"
                "否（No）：继续在后台运行。直接关闭窗口也不会中断索引或手机访问。"
            )
            if not ok:
                return
        self._request_quit()

    def notify(self, message: str, title: str = "MediaKing") -> None:
        icon = self._icon
        if icon is not None:
            try:
                icon.notify(message, title)
            except Exception:
                pass

    def _build_menu(self):
        import pystray

        def pause_label(_item):
            info = self.server.service.active_status_summary()
            return "继续后台索引" if info.get("paused") else "暂停后台索引"

        def pause_visible(_item):
            info = self.server.service.active_status_summary()
            return bool(info.get("job_id")) and (info.get("active") or info.get("paused"))

        items = [
            pystray.MenuItem("打开 MediaKing 界面", lambda _i, _m: self._open_ui(), default=True),
            pystray.MenuItem(lambda _item: f"状态：{self._status_text()}", None, enabled=False),
            pystray.MenuItem(pause_label, self._toggle_pause_resume, visible=pause_visible),
            pystray.Menu.SEPARATOR,
        ]
        if sys.platform == "win32":
            items.append(
                pystray.MenuItem(
                    "开机自动后台驻留",
                    self._toggle_autostart,
                    checked=lambda _item: is_autostart_enabled(),
                )
            )
        items.extend([
            pystray.MenuItem("打开数据与日志目录", lambda _i, _m: _open_folder_in_os(self.data_home)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("退出 MediaKing 后台服务", self._on_quit),
        ])
        return pystray.Menu(*items)

    def _poll_loop(self) -> None:
        while not self._stop_evt.wait(2.0):
            icon = self._icon
            if icon is None:
                continue
            try:
                summary = self.server.service.active_status_summary()
                active = bool(summary.get("active"))
                title = f"MediaKing · {summary['text']}"
                if active != self._last_active:
                    icon.icon = create_tray_icon_image(active=active)
                    self._last_active = active
                if title != self._last_title:
                    icon.title = title[:127]
                    self._last_title = title
                icon.update_menu()
            except Exception:
                pass

    def start_background(self) -> bool:
        """Start the tray icon on a background daemon thread."""
        if not self.is_available():
            return False
        import pystray

        summary = self.server.service.active_status_summary()
        active = bool(summary.get("active"))
        self._last_active = active
        self._last_title = f"MediaKing · {summary['text']}"
        self._icon = pystray.Icon(
            "MediaKing",
            create_tray_icon_image(active=active),
            self._last_title[:127],
            menu=self._build_menu(),
        )
        self._stop_evt.clear()
        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()
        if hasattr(self._icon, "run_detached"):
            self._icon.run_detached()
        else:
            threading.Thread(target=self._icon.run, daemon=True).start()
        return True

    def run_blocking(self) -> None:
        """Run the tray event loop on the current thread."""
        import pystray

        summary = self.server.service.active_status_summary()
        active = bool(summary.get("active"))
        self._last_active = active
        self._last_title = f"MediaKing · {summary['text']}"
        self._icon = pystray.Icon(
            "MediaKing",
            create_tray_icon_image(active=active),
            self._last_title[:127],
            menu=self._build_menu(),
        )
        self._stop_evt.clear()
        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()
        self._icon.run()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass
            self._icon = None
